"""
06_train_lora_medgemma.py — Step 6 of v2 (multimodal) implementation.

LoRA fine-tuning per v2.md §9.  Two training modes:

  --mode ft     plain SFT, no KG block in prompt          → runs/<m>/ft/<ts>/
  --mode raft   RAFT: KG block + distractors in prompt    → runs/<m>/raft/<ts>/

The RAFT mode teaches the model to attend to relevant KG facts (Tier 1/2 per
§6.1) while ignoring distractor facts (irrelevant abbreviations and — once
Chest ImaGenome is downloaded — RadLex findings absent from this CXR).  This
is the central mechanism for the ablation rung "+RAFT beats bolt-on KG-RAG"
in v2.md §12.

Inputs:
  data/multimodal_train_preprocessed.jsonl   (from step 4)
  data/multimodal_val_preprocessed.jsonl

Outputs (per run):
  runs/<short_name>/<mode>/<timestamp>/
    ├── adapter_config.json          (LoRA adapters)
    ├── adapter_model.safetensors
    ├── trainer_state.json
    ├── training_args.bin
    └── run_summary.json             (mode, distractor count, ...)

Honest caveats:
  • Text distractors use the COMMON_ABBREVS pool from 07_kg_retrieval.py until
    scispaCy+UMLS is installed (then expand to full UMLS facts).
  • Image distractors are empty until Chest ImaGenome is downloaded into
    Data/chest-imagenome/ (then sample RadLex findings absent from this CXR).
  • The KG block is masked out of labels (it is part of the prompt, so the
    model attends to it but doesn't have to generate it).

Usage:
  # Smoke ft  (current baseline)
  python3 06_train_lora_medgemma.py --pilot 100 --epochs 1 --mode ft

  # Smoke raft (with KG block + 2 distractors)
  python3 06_train_lora_medgemma.py --pilot 100 --epochs 1 --mode raft

  # Full ft / raft runs
  python3 06_train_lora_medgemma.py --epochs 3 --mode ft
  python3 06_train_lora_medgemma.py --epochs 3 --mode raft
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

# NOTE: we deliberately do NOT import unsloth here.  unsloth's import-time patch
# of the Gemma3 processor rejects our batched apply_chat_template output
# ("inconsistently sized batches of images (1) and text (2)").  We use plain
# transformers Trainer + peft LoRA, which doesn't need unsloth at all.

import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd

from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from models_config import get_model       # single source of truth (per-model folders)

# ---- paths ----
HERE      = Path(__file__).resolve().parent
DATA_DIR  = HERE / "data"


# ---- import KGRetriever + abbreviation pool from 07_kg_retrieval.py ----
def _import_local(name: str, filename: str):
    """Import a same-folder module whose filename starts with a digit."""
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod    # required so @dataclass can resolve cls.__module__
    spec.loader.exec_module(mod)
    return mod

_kg_mod        = _import_local("kg_retrieval", "07_kg_retrieval.py")
KGRetriever    = _kg_mod.KGRetriever
COMMON_ABBREVS = _kg_mod.COMMON_ABBREVS    # used as text-distractor pool (until UMLS)

# default to MedGemma 1.5; overridable via --model
DEFAULT_MODEL = "medgemma_27b"
LORA_CONFIG = dict(r=64, lora_alpha=128, lora_dropout=0.05,
                   bias="none", task_type="CAUSAL_LM",
                   target_modules=["q_proj","k_proj","v_proj","o_proj",
                                   "gate_proj","up_proj","down_proj"])

SYSTEM_PROMPT = (
    "You are a clinical summarizer. Generate the Brief Hospital Course (BHC) "
    "narrative from the patient's clinical note, chest X-ray, and paired "
    "radiology report.  The narrative should cover, in order: "
    "(1) Patient and Service; (2) Chief Complaint / Admission Context; "
    "(3) History of Present Illness; (4) Past Medical / Surgical History; "
    "(5) Medications on Admission; (6) Medications (Discharge / Ongoing); "
    "(7) Physical Examination; (8) Investigations / Labs / Imaging; "
    "(9) Assessment / Impression; (10) Hospital Course; "
    "(11) Discharge Condition; (12) Radiology Findings; "
    "(13) Radiology Impression; (14) Procedures Performed; "
    "(15) Discharge Disposition; "
    "(16) Follow-Up & Recommendations — composed of conditional subsections "
    "rendered ONLY when the input supports them: "
    "(16.1) Consultations; (16.2) Safety Flags (drug interactions, allergies, "
    "contraindications); (16.3) Medication Changes; (16.4) Post-operative Care; "
    "(16.5) Activity; (16.6) Appointments; (16.7) Follow-up Tests / Imaging; "
    "(16.8) Call Doctor If; (16.9) Other Instructions.  "
    "Use ONLY information present in the note, image, and report; do not "
    "introduce facts that are not supported.  Be concise, accurate, and "
    "clinically faithful.  Empty sections and subsections may be omitted."
)
# NOTE on prompt history (do not silently change):
#   • Adapters trained BEFORE 2026-06-24 used a simpler 2-line prompt that
#     only mentioned note + image (no radiology report, no 16-section list).
#     The current MedGemma RAFT adapter (started 2026-06-23) is in that
#     regime; pair it with the OLD inference prompt in 08_generate.py.
#   • Adapters trained AFTER 2026-06-24 — LLaVA-Med, CheXagent, Qwen3-VL,
#     Phi-4-MM, PaliGemma 2, reserves — use the SYSTEM_PROMPT above
#     (3 sources + 16 sections explicit).  Pair with the matching
#     inference prompt.


# ============================================================ Dataset
class MMTrainDataset(Dataset):
    """Lazy-loading dataset returning raw fields for the collator."""

    def __init__(self, jsonl_path: Path, pilot: int | None = None):
        self._records: list[dict] = []
        for i, line in enumerate(jsonl_path.open()):
            if pilot is not None and i >= pilot:
                break
            self._records.append(json.loads(line))

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> dict:
        r = self._records[idx]
        # Remap stale absolute paths from the preprocessing machine to the
        # current DATA_DIR — only the filename matters, not the old prefix.
        img_path = DATA_DIR / "preprocessed" / "images" / Path(r["cxr_image_path"]).name
        img = Image.open(img_path).convert("RGB")
        # Chest ImaGenome scene-graph files are keyed on dicom_id (= JPG stem),
        # NOT MIMIC study_id.  Derive once here.
        dicom_id = Path(r["cxr_image_path"]).stem
        return {
            "image":    img,
            "note":     r["input_note"],
            "study_id": str(r["study_id"]),       # kept for record-keeping
            "dicom_id": dicom_id,                  # used for image-side KG lookup
            "report":   r.get("radiology_report", ""),   # mimic-cxr-reports — §13 source
            "target":   r["target_bhc"],
        }


# ============================================================ Collator
class MedGemmaCollator:
    """Builds chat-format messages → processor → labels (mask the prompt).

    Modes (per v2.md §9):
      mode = "ft"    plain SFT — no KG block in prompt.
      mode = "raft"  KG block (Tier 1/2 facts) + N distractor facts injected
                     into the user text.  Distractors teach the model to
                     ignore irrelevant facts and ground in the relevant ones.
    """

    def __init__(self, processor,
                 max_length:    int = 4096,
                 mode:          str = "ft",
                 kg:            KGRetriever | None = None,
                 n_distractors: int = 2,
                 rng_seed:      int = 42):
        if mode not in ("ft", "raft"):
            raise ValueError(f"mode must be 'ft' or 'raft', got {mode!r}")
        if mode == "raft" and kg is None:
            raise ValueError("RAFT mode requires a KGRetriever instance.")
        self.processor     = processor
        self.max_length    = max_length
        self.mode          = mode
        self.kg            = kg
        self.n_distractors = n_distractors
        self._rng          = random.Random(rng_seed)

    # ---- RAFT prompt helpers ---------------------------------------------
    def _text_distractors(self, note: str) -> list[str]:
        """§9 RAFT — sample N distractor facts NOT present in the note.
        Uses KGRetriever's UMLS_DISTRACTOR_POOL + COMMON_ABBREVS (real
        UMLS-derived noise the model must learn to ignore)."""
        if self.kg is None:
            return []
        distractors = self.kg.text_distractors(note, n=self.n_distractors)
        return [f"- {d['head']}  --{d['relation']}-->  {d['tail']}  [DISTRACTOR]"
                for d in distractors]

    def _kg_text_for(self, note: str, dicom_id: str) -> str:
        """Build the KG block: real Tier 1/2 facts + distractor facts.
        Returns '' if there is nothing to add (Self-RAG skip + no distractors)."""
        # Real Tier 1/2 facts (from KGRetriever — graceful-degrades to empty
        # when scispaCy/Chest ImaGenome are absent).
        real_block = self.kg.build_kg_block(
            note_text=note, dicom_id=str(dicom_id), section="hospital_course")
        distractor_lines = self._text_distractors(note)

        if real_block and distractor_lines:
            return real_block + "\n" + "\n".join(distractor_lines)
        if real_block:
            return real_block
        if distractor_lines:
            return ("KNOWN RELATIONS (general medical knowledge — do NOT "
                    "introduce patient facts not in the note):\n"
                    + "\n".join(distractor_lines))
        return ""

    # ---- chat-format messages --------------------------------------------
    def _user_text(self, note: str, dicom_id: str | None,
                   report: str | None = None,
                   report_char_cap: int = 1500) -> str:
        parts = [f"Patient note:\n{note}"]
        # §13 source #3 — paired radiology report (mimic-cxr-reports).
        # Included in RAFT training so the model learns to attend to it;
        # gracefully skipped if empty (e.g., the FT-only baseline rung).
        # Cap at ~p99 length so the budget stays under max_length=2048
        # when combined with note (≤ 5000 chars) + KG block + target.
        if report and report.strip():
            rep = report.strip()
            if len(rep) > report_char_cap:
                rep = rep[:report_char_cap].rstrip()
            parts.append(f"Paired radiology report:\n{rep}")
        if self.mode == "raft":
            kg_text = self._kg_text_for(note, dicom_id or "")
            if kg_text:
                parts.append(kg_text)
        parts.append("Generate the Brief Hospital Course:")
        return "\n\n".join(parts)

    def _messages(self, image, note: str, dicom_id: str | None,
                  report: str | None = None,
                  target: str | None = None):
        """Build chat-format messages.
        Per v2.md §9:
          ft   → no image, no KG    (text-only, the baseline rung)
          raft → image + KG block   (the trained-to-use multimodal rung)
        """
        user_content: list[dict] = []
        if self.mode == "raft":
            user_content.append({"type": "image", "image": image})
        user_content.append({"type": "text",
                             "text": self._user_text(note, dicom_id, report)})
        msgs = [
            {"role": "system",
             "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user",
             "content": user_content},
        ]
        if target is not None:
            msgs.append({"role": "assistant",
                         "content": [{"type": "text", "text": target}]})
        return msgs

    def __call__(self, batch: list[dict]):
        # Build prompts (with assistant response for SFT) and "no-answer" prompts
        # so we can mask the prompt portion in labels
        full_msgs    = [self._messages(b["image"], b["note"],
                                       b.get("dicom_id"),
                                       report=b.get("report", ""),
                                       target=b["target"])
                        for b in batch]
        prompt_msgs  = [self._messages(b["image"], b["note"],
                                       b.get("dicom_id"),
                                       report=b.get("report", ""),
                                       target=None)
                        for b in batch]

        # Apply chat template per-conversation so each entry is exactly one
        # string per image.  Some processors return a list of turn-strings
        # rather than one joined string; coalesce defensively.
        def _one_str(out):
            if isinstance(out, str):
                return out
            if isinstance(out, list) and all(isinstance(x, str) for x in out):
                return "".join(out)
            raise TypeError(f"apply_chat_template returned {type(out)}: {out!r}")

        full_text = [_one_str(self.processor.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=False))
                     for msgs in full_msgs]
        prompt_text = [_one_str(self.processor.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True))
                       for msgs in prompt_msgs]

        # Tokenize (+ optionally process images) for the FULL sequence.
        # ft mode  → text-only (no image passed)
        # raft mode → nested-list image per batch item (so the processor treats
        #             it as N batches each with 1 image; a flat list would be
        #             interpreted as 1 batch with N images).
        proc_kwargs = dict(
            text=full_text,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        if self.mode == "raft":
            proc_kwargs["images"] = [[b["image"]] for b in batch]
        encoded = self.processor(**proc_kwargs)

        # Build labels: clone input_ids, then mask out the prompt portion.
        # IMPORTANT: tokenize each prompt via the SAME processor pathway as the
        # full sequence (not the bare tokenizer) so the boundary aligns to the
        # token positions actually present in encoded["input_ids"].  Using the
        # bare tokenizer drops/adds special tokens differently and produces a
        # 1+ token off-by-one drift that miscounts the response prefix.
        labels = encoded["input_ids"].clone()
        for i, p_text in enumerate(prompt_text):
            prompt_proc_kwargs = dict(text=[p_text], padding=False,
                                       truncation=True,
                                       max_length=self.max_length,
                                       return_tensors="pt")
            if self.mode == "raft":
                # In RAFT the prompt is paired with the image as well, so the
                # processor inserts the image-token block; mirror that.
                prompt_proc_kwargs["images"] = [[batch[i]["image"]]]
            enc_prompt = self.processor(**prompt_proc_kwargs)
            prompt_len = enc_prompt["input_ids"].shape[-1]
            labels[i, :prompt_len] = -100
        # also mask padding tokens
        labels[encoded["input_ids"] == self.processor.tokenizer.pad_token_id] = -100

        # SAFETY: if a sample has zero unmasked labels (prompt filled the whole
        # max_length window so the target got fully truncated), force at least
        # one supervised token by un-masking the very last non-pad token.  This
        # avoids NaN loss on bad samples while still flagging them upstream as
        # too-long prompts.  A clean run shouldn't trigger this often — if it
        # does, the data cleaner (04b_clean_text.py) needs a smaller note cap.
        pad_id = self.processor.tokenizer.pad_token_id
        for i in range(labels.shape[0]):
            if (labels[i] != -100).sum() == 0:
                # find the last non-pad token in the input
                non_pad = (encoded["input_ids"][i] != pad_id).nonzero(as_tuple=True)[0]
                if len(non_pad) > 0:
                    labels[i, non_pad[-1].item()] = encoded["input_ids"][i, non_pad[-1].item()].item()

        encoded["labels"] = labels
        return encoded


# ============================================================ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=None,
                    help="If set, use only the first N records (smoke test).")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--learning-rate", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL,
                    help="short_name from models_config.py "
                         "(e.g. medgemma_1.5_4b, llava_med_v1.5_7b, ...)")
    ap.add_argument("--mode", choices=["ft", "raft"], default="ft",
                    help="ft = plain SFT (no KG block); "
                         "raft = KG block + N distractor facts in prompt.")
    ap.add_argument("--distractors", type=int, default=2,
                    help="(raft mode only) number of distractor facts per sample.")
    ap.add_argument("--resume", type=str, default=None,
                    help="Path to a specific checkpoint dir to resume from.")
    ap.add_argument("--auto-resume", action="store_true",
                    help="Automatically find and resume from the latest checkpoint "
                         "for this model+mode combination.")
    ap.add_argument("--fsdp", action="store_true",
                    help="Use FSDP (true parallel, launch with torchrun). "
                         "Default off = device_map=auto single-process pipeline.")
    ap.add_argument("--eval-steps", type=int, default=None,
                    help="If set, run evaluation on the val split every N steps "
                         "(eval_strategy='steps'). Default None = no eval.")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="If set, stop after N optimizer steps (overrides epochs). "
                         "Use with a small --pilot for a quick loss probe.")
    ap.add_argument("--logging-steps", type=int, default=50,
                    help="Log training loss every N steps (default 50).")
    args = ap.parse_args()

    # FSDP full_shard + gradient accumulation (no_sync) forces each GCD to hold
    # FULL (unsharded) gradient buffers for every FSDP unit simultaneously.
    # For a 27B model with 62 FSDP units in bf16: 62 × 0.87 GB = 53.9 GB gradient
    # buffers + 6.75 GB sharded params = 60.65 GB → OOM on 64 GB MI250X GCDs.
    # Solution: grad_accum=1 eliminates no_sync; FSDP reduce-scatters each unit's
    # gradient immediately → peak gradient memory = 0.87 GB (one unit).
    if args.fsdp and args.grad_accum > 1:
        print(f"[fsdp] WARNING: grad_accum={args.grad_accum} OOMs with FSDP "
              f"full_shard on 64 GB GCDs: no_sync accumulates full (unsharded) "
              f"gradient buffers for all ~62 FSDP units simultaneously "
              f"(~54 GB bf16). Overriding to grad_accum=1.")
        args.grad_accum = 1

    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA not available. Submit this script to a GPU node "
                 "via SLURM (sbatch submit_train.sh).")

    spec = get_model(args.model)
    print(f"[model] {spec.short_name}  ({spec.kind})  hf_id={spec.hf_id}")
    print(f"[mode]  {args.mode}"
          + (f"  (distractors={args.distractors})" if args.mode == "raft" else ""))

    # ------- run directory -------
    # Keep FSDP and single-process checkpoints in SEPARATE folders so each mode's
    # --auto-resume only ever finds its own checkpoints (cross-mode resume — e.g.
    # FSDP resuming a device_map checkpoint — has incompatible optimizer state).
    run_base = (spec.run_dir / args.mode / "fsdp") if args.fsdp else (spec.run_dir / args.mode)
    if args.auto_resume and args.resume is None:
        # Walk run_base newest-first; pick the latest checkpoint.
        if run_base.exists():
            for ts_dir in sorted(run_base.iterdir(), reverse=True):
                if not ts_dir.is_dir():
                    continue
                ckpts = sorted(
                    ts_dir.glob("checkpoint-*"),
                    key=lambda p: int(p.name.split("-")[-1]),
                )
                if ckpts:
                    args.resume = str(ckpts[-1])
                    print(f"[auto-resume] found checkpoint: {args.resume}")
                    break
        if args.resume is None:
            print("[auto-resume] no checkpoint found — starting fresh.")

    if args.resume:
        out_dir = Path(args.resume).parent
        ts = out_dir.name
        # Show where we are in training so the user can verify the resume point.
        state_file = Path(args.resume) / "trainer_state.json"
        if state_file.exists():
            state = json.loads(state_file.read_text())
            print(f"[resume] epoch {state.get('epoch', '?'):.2f}  "
                  f"global_step {state.get('global_step', '?')}  "
                  f"best_loss {state.get('best_metric', '?')}")
        print(f"[resume] output dir → {out_dir}")
    else:
        # Rank 0 generates the timestamp and broadcasts so all ranks use the same dir.
        if dist.is_initialized():
            if dist.get_rank() == 0:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                ts_tensor = torch.tensor([ord(c) for c in ts], dtype=torch.long,
                                         device=torch.cuda.current_device())
            else:
                ts_tensor = torch.zeros(15, dtype=torch.long,
                                        device=torch.cuda.current_device())
            dist.broadcast(ts_tensor, src=0)
            ts = "".join(chr(c) for c in ts_tensor.tolist())
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = run_base / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run] output → {out_dir}")

    # Redirect stdout+stderr to a log file (rank 0 only) so errors are captured
    # even when running interactively without tee.
    if int(os.environ.get("RANK", "0")) == 0:
        log_path = out_dir / "train.log"
        _log_fh = open(log_path, "w", buffering=1)
        import sys as _sys
        _tee_out = _sys.stdout
        _tee_err = _sys.stderr
        class _Tee:
            def __init__(self, *streams): self._s = streams
            def write(self, d):
                for s in self._s: s.write(d)
            def flush(self):
                for s in self._s: s.flush()
        _sys.stdout = _Tee(_tee_out, _log_fh)
        _sys.stderr = _Tee(_tee_err, _log_fh)
        print(f"[log] saving output to {log_path}")
    print(f"[gpu] {torch.cuda.get_device_name(0)}, "
          f"{torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")

    # FSDP CPU-RAM-efficient (meta) loading — DEFAULT OFF.
    #   When ON: only rank 0 loads real weights; ranks 1..N load on `meta`, and
    #   FSDP's sync_module_states is supposed to broadcast rank 0's weights. In
    #   this environment that materialization FAILED silently — ranks 1..N kept
    #   garbage weights, so 7/8 GPUs computed nonsense and training loss came out
    #   ABOVE random (~21) while single-process measured ~2.7. Until that is
    #   understood, default to full-weight loading on EVERY rank (correct, but
    #   needs ~58 GB host RAM per rank → fits ~4 ranks on a 480 GB node, not 8).
    #   Re-enable the meta path only for debugging with VERA_CPU_RAM_EFFICIENT=1.
    _meta_load = os.environ.get("VERA_CPU_RAM_EFFICIENT", "0") == "1"
    if args.fsdp:
        os.environ["ACCELERATE_USE_FSDP"] = "true"
        if _meta_load:
            os.environ["FSDP_CPU_RAM_EFFICIENT_LOADING"] = "true"
        # PEFT's fsdp_auto_wrap_policy (the one that actually shards a LoRA model)
        # reads FSDP_TRANSFORMER_CLS_TO_WRAP. We set it to the real, resolvable
        # class names so it skips its broken auto-detection from _no_split_modules
        # (which raises "Could not find the transformer layer class to wrap" on
        # this Gemma3 multimodal model). Without a working policy, FSDP falls back
        # to NO_WRAP — the whole 27B stays one unit, never shards, and every GCD
        # OOMs at ~62 GB regardless of rank count.
        os.environ["FSDP_TRANSFORMER_CLS_TO_WRAP"] = "Gemma3DecoderLayer,SiglipEncoderLayer"
        # transformers only routes non-rank-0 to the meta device when
        # is_fsdp_enabled() is true, which additionally requires the process
        # group to be initialized at from_pretrained time. torchrun sets the
        # RANK/WORLD_SIZE/MASTER_* env but doesn't init the group until the
        # Trainer does (too late). Init it here; accelerate reuses an existing
        # group rather than re-initializing.
        if not torch.distributed.is_initialized():
            # Raise the NCCL collective-watchdog timeout from the 10-min default
            # to 60 min. The RAFT collator runs scispaCy/UMLS KG retrieval and
            # loads CXR images from Lustre per batch; an occasional slow batch on
            # one rank stalls everyone at the next FSDP all-gather, and 10 min is
            # not enough headroom on the full 30k-sample dataset across 8 ranks.
            import datetime as _dt
            torch.distributed.init_process_group(
                backend="nccl", timeout=_dt.timedelta(minutes=60))
        _local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(_local_rank)

    # ------- processor + model -------
    print(f"[load] processor for {spec.hf_id} ...")
    processor = AutoProcessor.from_pretrained(spec.hf_id, trust_remote_code=True)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # Two execution modes:
    #   --fsdp  : true parallel (torchrun). Load to CPU; FSDP shards across GCDs.
    #   default : device_map=auto single-process pipeline parallel (no RCCL).
    # NOTE: prepare_model_for_kbit_training omitted — only for INT4/INT8 models.
    # attn_implementation:
    #   eager → materializes the full [B, heads, seq, seq] attention matrix in
    #           fp32 (modeling_gemma3.eager_attention_forward). For the 27B at
    #           seq=2048 this is the dominant activation and OOMs a 64 GB GCD on
    #           the backward pass.
    #   sdpa  → fused scaled-dot-product kernel; never materializes that matrix
    #           (O(seq) memory). The big memory win that lets 27B FSDP fit.
    # Override with VERA_ATTN=eager if a model truly needs the eager path.
    load_kwargs = dict(
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation=os.environ.get("VERA_ATTN", "sdpa"),
        trust_remote_code=True,
    )
    if not args.fsdp:
        load_kwargs["device_map"] = "auto"
    print(f"[load] model in bf16 ({'FSDP' if args.fsdp else 'device_map=auto'}) ...")
    model = AutoModelForImageTextToText.from_pretrained(spec.hf_id, **load_kwargs)
    # Disable KV cache. Gemma3 is multimodal, so the text decoder reads
    # config.text_config.use_cache — setting only the top-level config leaves the
    # decoder building a HybridCache during EVAL, which accelerate's autocast
    # output-upcast (convert_to_fp32) then crashes on:
    #   AttributeError: 'HybridCache' object has no attribute 'float'
    # Set it on every (sub)config so no cache object is ever returned.
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = False
    # Gemma3 checks cache_implementation BEFORE use_cache and instantiates
    # HybridCache unconditionally when it is set to "hybrid" (the default).
    # accelerate's convert_to_fp32 then calls .float() on the returned cache
    # object → AttributeError. Setting to None forces the standard path that
    # respects use_cache=False and never constructs a cache object.
    for _cfg in [model.config, getattr(model.config, "text_config", None)]:
        if _cfg is not None and hasattr(_cfg, "cache_implementation"):
            _cfg.cache_implementation = None
    # accelerate's convert_to_fp32 recursively calls .float() on every value in
    # the model output dict during eval. Gemma3 always includes past_key_values
    # in its output dataclass (even when use_cache=False), so HybridCache ends up
    # in the dict. HybridCache has no .float() → AttributeError. Patch the base
    # Cache class so any cache object safely passes through convert_to_fp32.
    try:
        from transformers.cache_utils import Cache as _Cache
        if not hasattr(_Cache, "float"):
            _Cache.float = lambda self: self
        if not hasattr(_Cache, "to"):
            _Cache.to = lambda self, *a, **kw: self
    except ImportError:
        pass

    # FSDP + tied embeddings are incompatible: Gemma3 ties lm_head.weight to
    # embed_tokens.weight (one shared tensor). FSDP assigns a shared tensor to a
    # single owner (embed_tokens), so lm_head never gets its own all-gather and
    # sees the sharded 1-D flat weight at forward → "size mismatch ... vec(...)".
    # Untie by giving lm_head an independent copy so FSDP wraps/gathers it.
    if args.fsdp:
        out_emb = model.get_output_embeddings()
        in_emb = model.get_input_embeddings()
        if out_emb is not None and in_emb is not None:
            # Untie UNCONDITIONALLY on every rank — do NOT gate on
            # `out_emb.weight is in_emb.weight`. Under FSDP_CPU_RAM_EFFICIENT_LOADING
            # ranks 1..N load on `meta`, where the tied-weight identity is NOT
            # preserved, so the `is` check was True on rank 0 but False elsewhere.
            # That left ranks structurally inconsistent (rank 0 untied; others
            # still tied), so sync_module_states could not place lm_head correctly
            # -> the output head was corrupted on the non-zero ranks -> training
            # loss ABOVE random (~17) even though single-process measured ~3.
            # Forcing the same untie on all ranks makes the module structure
            # identical; sync_module_states then broadcasts rank 0's real lm_head
            # to every rank. (clone() on a meta tensor stays meta; it is
            # materialised by the broadcast at FSDP init.)
            out_emb.weight = torch.nn.Parameter(out_emb.weight.data.clone())
            model.config.tie_word_embeddings = False
            if hasattr(model.config, "text_config"):
                model.config.text_config.tie_word_embeddings = False
            print(f"[fsdp] untied lm_head (rank {os.environ.get('RANK','?')}) "
                  "for FSDP compatibility")

    # ------- LoRA -------
    print(f"[lora] r={LORA_CONFIG['r']}, alpha={LORA_CONFIG['lora_alpha']}")
    model = get_peft_model(model, LoraConfig(**LORA_CONFIG))
    model.print_trainable_parameters()
    # Required for gradient checkpointing + PEFT: ensures the embedding inputs
    # retain a grad_fn so the backward pass through checkpointed layers works.
    model.enable_input_require_grads()

    # FSDP flattens frozen base weights (bf16) and trainable LoRA weights into a
    # single FlatParameter, which requires a uniform dtype. PEFT initializes LoRA
    # adapters in fp32, so cast them to bf16 to match the base and avoid:
    #   "Must flatten tensors with uniform dtype but got bfloat16 and float32".
    if args.fsdp:
        for p in model.parameters():
            if p.requires_grad and p.dtype == torch.float32:
                p.data = p.data.to(torch.bfloat16)

    # ------- data -------
    # Prefer the cleaned files (from 04b_clean_text.py) when they exist;
    # otherwise fall back to the raw preprocessed files.
    def _split_path(split: str) -> Path:
        cleaned = DATA_DIR / f"multimodal_{split}_cleaned.jsonl"
        return cleaned if cleaned.exists() else \
               DATA_DIR / f"multimodal_{split}_preprocessed.jsonl"
    print(f"[data] train file: {_split_path('train').name}")
    train_ds = MMTrainDataset(_split_path("train"), pilot=args.pilot)
    eval_ds  = MMTrainDataset(_split_path("val"),
                              pilot=(args.pilot // 5 if args.pilot else 200))
    print(f"[data] train: {len(train_ds):,}  val: {len(eval_ds):,}")
    kg = KGRetriever() if args.mode == "raft" else None
    collator = MedGemmaCollator(processor,
                                max_length=args.max_length,
                                mode=args.mode,
                                kg=kg,
                                n_distractors=args.distractors)

    # ------- trainer -------
    ta_kwargs = dict(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.005},
        warmup_ratio=0.03,
        weight_decay=0.0,
        bf16=True,
        logging_steps=args.logging_steps,
        **({"max_steps": args.max_steps} if args.max_steps else {}),
        eval_strategy=("steps" if args.eval_steps else "no"),
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=10,
        load_best_model_at_end=(args.eval_steps is not None),
        metric_for_best_model=("eval_loss" if args.eval_steps is not None else None),
        report_to="none",
        # Checkpointing strategy differs between FSDP and single-process:
        #
        # Single-process (device_map=auto):
        #   Use HF's gradient_checkpointing (non-reentrant).  Its non-reentrant path
        #   saves/restores the bf16 autocast context → recomputed activations stay
        #   bf16 → no dtype metadata mismatch.
        #
        # FSDP (full_shard):
        #   Use FSDP's own activation_checkpointing (set in fsdp_config below).
        #   HF's gradient_checkpointing + FSDP full_shard triggers a REDUNDANT
        #   AllGather in the backward: FSDP gathers layer params for the gradient
        #   step AND again for the gradient-checkpoint recompute, without resharding
        #   between layers.  All 46 decoder-layer parameter tensors accumulate in
        #   HBM simultaneously → ~46 GB stays live → OOM on 64 GB GCDs even with
        #   full_shard active.  FSDP's activation_checkpointing is FSDP-aware:
        #   it reshards after each unit's recompute, keeping peak HBM at
        #   (sharded model)/N + 1 gathered layer + activations.
        #   The old "bf16 autocast" objection no longer applies: PyTorch ≥ 2.0's
        #   non-reentrant checkpoint impl (used by FSDP internally) saves and
        #   restores all context managers, including autocast → recompute stays bf16.
        gradient_checkpointing=not args.fsdp,
        gradient_checkpointing_kwargs=({"use_reentrant": False} if not args.fsdp else {}),
        optim="adamw_torch_fused",
        seed=42,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        dataloader_num_workers=4,
        dataloader_prefetch_factor=2,
        max_grad_norm=0.3,
    )
    if args.fsdp:
        # Transformer-layer wrap: make each WHOLE Gemma3DecoderLayer (and vision
        # SiglipEncoderLayer) one FSDP unit. This is the standard HF FSDP-for-LLMs
        # policy — FSDP gathers one block, computes, then RESHARDS it before the
        # next, so peak memory ≈ (sharded model)/N + one block + activations.
        #
        # The previous size-based policy (min_num_params=1e7) wrapped each small
        # LoRA linear individually, which on this PEFT model failed to shard the
        # 27B effectively: every GCD held ~the full 54 GB model, so 2-way and
        # 4-way both OOM'd at ~62 GB with no memory reduction from more ranks.
        ta_kwargs["fsdp"] = "full_shard auto_wrap"
        ta_kwargs["fsdp_config"] = {
            "transformer_layer_cls_to_wrap": ["Gemma3DecoderLayer",
                                              "SiglipEncoderLayer"],
            # FSDP activation checkpointing — required to avoid OOM.
            # Do NOT combine with gradient_checkpointing=True (that path is disabled
            # for FSDP above). The two together would checkpoint twice and FSDP would
            # error "checkpointing twice".  Using FSDP's own implementation here means
            # the recompute respects FSDP's shard/unshard boundary so only ONE gathered
            # layer is ever live in HBM at a time during backward.
            "activation_checkpointing": True,
            # Only enable meta-load + cross-rank sync when explicitly requested
            # (VERA_CPU_RAM_EFFICIENT=1). Default OFF: every rank loads full real
            # weights, so there is nothing to materialize/broadcast and 8/8 GCDs
            # are correct from the start (see _meta_load note above).
            **({"fsdp_cpu_ram_efficient_loading": True,
                "fsdp_sync_module_states": True} if _meta_load else {}),
        }
    train_args = TrainingArguments(**ta_kwargs)

    # One-shot FSDP wrap probe: prints (rank 0) how many FSDP units exist after
    # accelerate.prepare() wraps the model, and what inner module type each wraps.
    # Expect ~46 Gemma3DecoderLayer units for the 27B text decoder; a count of 1-2
    # means the wrap policy failed and the whole model is one FSDP unit → no sharding.
    # NOTE: HF Trainer 4.x does NOT pass `model` to on_train_begin in the callback
    # handler; we use a mutable holder to get the Trainer reference after construction.
    from transformers import TrainerCallback as _TCB
    _probe_trainer_holder: list = []

    class _FSDPProbe(_TCB):
        def on_train_begin(self, _a, _s, _c, model=None, **_kw):
            if int(os.environ.get("RANK", "0")) != 0:
                return
            # prefer model kwarg (older HF); fall back to trainer.model (4.x+)
            _m = model
            if _m is None and _probe_trainer_holder:
                _m = _probe_trainer_holder[0].model
            if _m is None:
                print("[fsdp-probe] model unavailable at on_train_begin", flush=True)
                return
            try:
                from torch.distributed.fsdp import FullyShardedDataParallel as _F
                from collections import Counter as _Ctr
                units = [m for m in _m.modules() if isinstance(m, _F)]
                c = _Ctr()
                for u in units:
                    inner = getattr(u, "_fsdp_wrapped_module", None)
                    c[type(inner).__name__ if inner is not None else "?"] += 1
                print(f"[fsdp-probe] total FSDP units={len(units)} "
                      f"by-inner-type={dict(c)}", flush=True)
            except Exception as _e:
                print(f"[fsdp-probe] failed: {_e}", flush=True)

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        callbacks=[_FSDPProbe()],
    )
    _probe_trainer_holder.append(trainer)
    # NOTE: we deliberately do NOT patch out trainer._fsdp_qlora_plugin_updates.
    # That method calls peft.fsdp_auto_wrap_policy(model), which is what installs
    # the real LoRA-aware wrap policy (transformer layers + trainable LoRA leaves).
    # We make its layer-class detection succeed by setting FSDP_TRANSFORMER_CLS_TO_WRAP
    # above. Patching it out leaves the model at accelerate's default NO_WRAP — the
    # model never shards and OOMs at ~62 GB/GCD no matter how many ranks.

    # FSDP corruption fix attempt: keep embed_tokens + lm_head OUT of FSDP sharding
    # (replicated on every GCD, ~2.8 GB each). Gemma3 scales embeddings by
    # sqrt(hidden) and ties lm_head to embed_tokens; sharding those big shared
    # tensors corrupted the forward (training loss ~20 vs single-process ~2.7).
    # Toggle with VERA_FSDP_IGNORE_EMB=0 to disable this experiment.
    if args.fsdp and os.environ.get("VERA_FSDP_IGNORE_EMB", "1") == "1":
        try:
            ignored = []
            in_emb = model.get_input_embeddings()
            out_emb = model.get_output_embeddings()
            if in_emb is not None:
                ignored.append(in_emb)
            if out_emb is not None and out_emb is not in_emb:
                ignored.append(out_emb)
            trainer.accelerator.state.fsdp_plugin.ignored_modules = ignored
            # FSDP does NOT move ignored modules to GPU, so do it ourselves —
            # otherwise the embedding lookup hits "cpu and cuda" device mismatch.
            _ld = int(os.environ.get("LOCAL_RANK", 0))
            _dev = torch.device(f"cuda:{_ld}")
            for m in ignored:
                m.to(_dev)
            print(f"[fsdp] excluding {len(ignored)} module(s) "
                  f"(embed/lm_head) from sharding; moved to {_dev}")
        except Exception as e:
            print(f"[fsdp] could not set ignored_modules: {e}")

    # Final FSDP attempt: wrap ONLY whole Gemma3DecoderLayers. PEFT's default
    # policy also wraps each trainable LoRA adapter as its own FSDP unit, nesting
    # FSDP-inside-FSDP, which is the remaining suspect for the corrupted forward
    # (loss ~20). With decoder-only wrapping, each LoRA adapter shards WITH its
    # parent layer (no nesting). Toggle off with VERA_DECODER_ONLY_WRAP=0.
    if args.fsdp and os.environ.get("VERA_DECODER_ONLY_WRAP", "1") == "1":
        try:
            import functools as _ft
            from torch.distributed.fsdp.wrap import (
                transformer_auto_wrap_policy as _tap)
            from transformers.models.gemma3.modeling_gemma3 import (
                Gemma3DecoderLayer as _GDL)
            # stop PEFT from re-installing its (nesting) policy, then set ours
            trainer._fsdp_qlora_plugin_updates = lambda: None
            trainer.accelerator.state.fsdp_plugin.auto_wrap_policy = _ft.partial(
                _tap, transformer_layer_cls={_GDL})
            print("[fsdp] decoder-only wrap policy (Gemma3DecoderLayer only)")
        except Exception as e:
            print(f"[fsdp] could not set decoder-only policy: {e}")

    # ------- train -------
    print(f"[train] starting ...")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=args.resume)
    elapsed = time.time() - t0

    # ------- save -------
    print(f"[save] adapters → {out_dir}")
    trainer.save_model(str(out_dir))

    summary = {
        "model_short_name": spec.short_name,
        "model_hf_id":      spec.hf_id,
        "model_family":     spec.family,
        "model_kind":       spec.kind,
        "mode":             args.mode,
        "quantization":     "bf16",
        "n_distractors":    args.distractors if args.mode == "raft" else 0,
        "kg_block":         args.mode == "raft",
        "lora_config":      LORA_CONFIG,
        "epochs":           args.epochs,
        "batch_size":       args.batch_size,
        "grad_accum":       args.grad_accum,
        "learning_rate":    args.learning_rate,
        "max_length":       args.max_length,
        "pilot":            args.pilot,
        "train_size":       len(train_ds),
        "eval_size":        len(eval_ds),
        "elapsed_seconds":  round(elapsed, 1),
        "gpu":              torch.cuda.get_device_name(0),
        "timestamp":        ts,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"✅ Step 6 done in {elapsed/60:.1f} min.")
    return 0


if __name__ == "__main__":
    import traceback as _tb
    _rank = int(os.environ.get("RANK", "0"))
    _log_dir = Path(__file__).parent / "runs" / "crash_logs"
    _log_dir.mkdir(parents=True, exist_ok=True)
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as _e:
        _crash_log = _log_dir / f"crash_rank{_rank}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        _crash_log.write_text(_tb.format_exc())
        print(f"[rank{_rank}] CRASH → {_crash_log}", flush=True)
        raise
