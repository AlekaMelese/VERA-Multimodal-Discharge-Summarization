"""
08_generate.py — Step 8 of v2 (multimodal) implementation.

Inference: KGRetriever + multimodal LLM → BHC narrative.

Per Recommended Approach (v2).md §6, §6.1, §6.2, §17:
  • Build prompt = system + clinical note + image + KG block (Tier 1/2 only)
  • Run multimodal LLM generation
  • Save predictions to runs/<short_name>/generated/<split>_<timestamp>.jsonl

This is SINGLE-PASS BHC generation.  Per-section structured generation
(11 sections then narrative) is left as a v2 enhancement once the single-pass
baseline is verified; the verifier (step 9) does its own section-level pass.

Per-family chat template support:
  ✅ MedGemma-1.5-4B-IT  (primary, fully implemented)
  ⏳ LLaVA-Med-v1.5-7B   (NotImplementedError — TODO: add LLaVA chat template)
  ⏳ CheXagent-2          (NotImplementedError — TODO: add CheXagent template)
  ⏳ Qwen3-VL-8B          (NotImplementedError — TODO: add Qwen3-VL template)
  ⏳ Phi-4-multimodal     (NotImplementedError — TODO: add Phi-4-MM template)
  ⏳ PaliGemma 2-3B       (NotImplementedError — TODO: add PaliGemma template)

Each family's prompt-builder is a thin function added to PROMPT_BUILDERS;
swap MedGemma's pattern as the template when filling in the others.

Usage:
  # smoke test on 5 records, val split, base model (no adapter)
  python 08_generate.py --model medgemma_1.5_4b --split val --pilot 5

  # full test split with a trained LoRA adapter
  python 08_generate.py --model medgemma_1.5_4b --split test \
      --adapter runs/medgemma_1.5_4b/20260605-120000

Ablation configs (--no-image / --outdir added 2026-07-06):
  baseline    = --no-image (no --include-radiology/--include-vqa): text-only,
                note+report(+KG) → BHC, no CXR pixels reach the model at all.
  multimodal  = --include-radiology --include-vqa (--no-image NOT set):
                note+image+report(+KG) → BHC, plus appended Radiology
                Findings + Visual Interpretation sections.
  NOTE: the existing MedGemma-4B baseline runs (produced before this flag
  existed) still had the image passed into the main generate_one() call —
  --include-radiology/--include-vqa only ever controlled the EXTRA appended
  sections, not whether the main BHC call saw the image. Those older
  "baseline" numbers therefore reflect "FT/RAFT model + image, no extra
  sections", not a true text-only ablation — re-run with --no-image for a
  clean baseline.
"""

from __future__ import annotations

# Limit ROCm/CUDA to 2 GCDs BEFORE any torch import.
# With 8 GCDs, ROCm maps 8 × 64 GB = 512 GB HBM into the process address space
# at init time, exhausting the job's 480 GB RAM allocation before a single model
# byte loads (all malloc/pread then fail with ENOMEM). 2 GCDs (128 GB) is
# enough for the 54 GB 27B model and leaves ~350 GB free for loading.
import os as _os
if not any(k in _os.environ for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")):
    _os.environ["ROCR_VISIBLE_DEVICES"] = "0,1"
    _os.environ["HIP_VISIBLE_DEVICES"]  = "0,1"
    _os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

import argparse
import json
import logging
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import importlib.util

# ------------------------------------------------------------ local imports
HERE = Path(__file__).resolve().parent

def _import_local(stem: str, filename: str):
    """Import a same-folder module whose name starts with a digit (05_, 07_)."""
    spec = importlib.util.spec_from_file_location(stem, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[stem] = mod    # required so @dataclass can resolve cls.__module__
    spec.loader.exec_module(mod)
    return mod

_dataset_mod = _import_local("multimodal_dataset", "05_multimodal_dataset.py")
_kg_mod      = _import_local("kg_retrieval",       "07_kg_retrieval.py")

MultimodalDataset = _dataset_mod.MultimodalDataset
KGRetriever       = _kg_mod.KGRetriever
SECTIONS_11       = _kg_mod.SECTIONS_11

from models_config import get_model, ModelSpec

logger = logging.getLogger("generate")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")


# ============================================================ prompt-building

SYSTEM_PROMPT = (
    "You are a clinical writing assistant. Given a patient's discharge note, a "
    "chest X-ray image, and a paired radiology report, write the BRIEF HOSPITAL "
    "COURSE (BHC) section. Use ONLY information present in the note, image, and "
    "report. Do NOT introduce facts that are not supported by the sources."
)


def build_user_text(record: dict, kg_block: str) -> str:
    """Compose the textual half of the prompt — same for every model family."""
    parts = [
        "CLINICAL NOTE:",
        record["input_note"].strip(),
        "",
        "PAIRED RADIOLOGY REPORT:",
        record["report"].strip(),
    ]
    if kg_block:
        parts += ["", kg_block]
    parts += ["", "Write the Brief Hospital Course (BHC):"]
    return "\n".join(parts)


# Per-family prompt builders.  Each returns the kwargs that go straight into
# `processor(...)` for that model.  Only MedGemma is filled in for now.

def _build_medgemma(processor, record: dict, kg_block: str, no_image: bool = False):
    """MedGemma uses Gemma 3 chat format with `image` content blocks.

    no_image=True drops the image content block entirely (text-only baseline
    ablation) — note+report(+KG) still go in, just no CXR pixels."""
    user_text = build_user_text(record, kg_block)
    user_content = [{"type": "text", "text": user_text}]
    if not no_image:
        user_content.insert(0, {"type": "image", "image": record["image"]})
    messages = [
        {"role": "system",
         "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user",
         "content": user_content},
    ]
    return processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )


def _not_implemented(family: str):
    def _f(*args, **kwargs):
        raise NotImplementedError(
            f"Prompt builder for family={family!r} is not implemented yet. "
            "Add a `_build_<family>` function modelled on `_build_medgemma`.")
    return _f


PROMPT_BUILDERS = {
    "Gemma":                _build_medgemma,        # MedGemma 1.5
    "Gemma 2 + SigLIP":     _not_implemented("PaliGemma 2"),
    "Mistral/LLaVA":        _not_implemented("LLaVA-Med"),
    "LLaMA + CXR encoder":  _not_implemented("CheXagent-2"),
    "Qwen3":                _not_implemented("Qwen3-VL"),
    "Phi-4":                _not_implemented("Phi-4-MM"),
    "InternLM + InternViT": _not_implemented("InternVL 2.5"),
    "LLaMA + image encoder":_not_implemented("MAIRA-2"),
}


# ============================================================ model loading

def _find_best_checkpoint(run_base: Path) -> Path | None:
    """Find the best checkpoint from trainer_state.json in the latest FSDP run."""
    if not run_base.exists():
        return None
    for ts_dir in sorted(run_base.iterdir(), reverse=True):
        if not ts_dir.is_dir():
            continue
        ckpts = sorted(ts_dir.glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[-1]), reverse=True)
        for ckpt in ckpts:
            state_file = ckpt / "trainer_state.json"
            if not state_file.exists():
                continue
            state = json.load(state_file.open())
            best = state.get("best_model_checkpoint")
            if best and Path(best).exists():
                return Path(best)
            return ckpt
    return None


def _read_safetensors_header_metadata(path: str) -> dict:
    """Parse the __metadata__ block from a safetensors file header.

    The safetensors format stores a JSON header immediately after the first
    8 bytes (header length).  Reading just the header is a tiny sequential
    read — no mmap required.
    """
    import struct, json as _json
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = _json.loads(f.read(header_len).decode("utf-8"))
    return header.get("__metadata__", {})


def _patch_no_mmap_safe_open():
    """Replace safetensors safe_open with a header-only + lazy-load version.

    On the HPC Lustre filesystem, both mmap() and pread() fail with ENOMEM when loading
    4.7 GB shards because the strict overcommit budget is exhausted by the
    ROCm runtime.  The fix has two parts:

    1. First pass (load_state_dict builds meta state-dict): only reads the
       safetensors JSON header (a few KB) — NO tensor data loaded at all.
       shape/dtype info is served from the header dict.

    2. Second pass (_load_meta_state_dict_into_model dispatches to GPU):
       tensor data is read on demand via plain open()+read(), one tensor at
       a time, directly from the file.  Never allocates a 4.7 GB buffer.
    """
    import struct as _struct
    import json as _json_mod
    import torch as _torch

    _ST_DTYPE_MAP = {
        "F64":  _torch.float64,
        "F32":  _torch.float32,
        "F16":  _torch.float16,
        "BF16": _torch.bfloat16,
        "I64":  _torch.int64,
        "I32":  _torch.int32,
        "I16":  _torch.int16,
        "I8":   _torch.int8,
        "U8":   _torch.uint8,
        "BOOL": _torch.bool,
    }
    _DTYPE_BYTES = {
        "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
        "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
    }

    def _read_tensor(path: str, data_start: int,
                     dtype_str: str, shape: list,
                     start: int, end: int,
                     device: str) -> "_torch.Tensor":
        """Read one tensor from a safetensors file using plain read() — no mmap."""
        n_bytes = end - start
        with open(path, "rb") as fh:
            fh.seek(data_start + start)
            raw = fh.read(n_bytes)
        # Use frombuffer (zero-copy from the bytes object into a tensor)
        dtype = _ST_DTYPE_MAP[dtype_str]
        if dtype == _torch.bfloat16:
            # frombuffer doesn't support bfloat16 directly — reinterpret uint16
            t = _torch.frombuffer(bytearray(raw), dtype=_torch.int16).view(_torch.bfloat16)
        else:
            t = _torch.frombuffer(bytearray(raw), dtype=dtype)
        t = t.reshape(shape)
        if device != "cpu":
            t = t.to(device)
        return t.clone()  # make contiguous and own the storage

    class _LazySlice:
        """Stand-in for safetensors.PySafeSlice — serves dtype/shape from header,
        loads tensor bytes only when indexed."""
        def __init__(self, path, data_start, dtype_str, shape, start, end, device):
            self._path = path
            self._data_start = data_start
            self._dtype_str = dtype_str
            self._shape = shape
            self._start = start
            self._end = end
            self._device = device
            self._tensor = None

        def get_dtype(self) -> str:
            return self._dtype_str   # header-only, no file I/O

        def get_shape(self) -> list:
            return list(self._shape)  # header-only, no file I/O

        def __getitem__(self, idx):
            if self._tensor is None:
                self._tensor = _read_tensor(
                    self._path, self._data_start,
                    self._dtype_str, self._shape,
                    self._start, self._end, self._device)
            return self._tensor[idx]

    class _LustreSafeOpen:
        """Drop-in for safetensors.safe_open that works on Lustre.

        __init__ reads ONLY the JSON header (a few KB).  Tensor data is
        read lazily via plain read() only when actually needed.
        """
        def __init__(self, path, framework="pt", device="cpu"):
            self._path = path
            self._device = device
            with open(path, "rb") as fh:
                hdr_len = _struct.unpack("<Q", fh.read(8))[0]
                hdr = _json_mod.loads(fh.read(hdr_len))
                self._data_start = 8 + hdr_len
            self._meta = hdr.get("__metadata__", {"format": "pt"})
            self._index = {k: v for k, v in hdr.items() if k != "__metadata__"}

        def __enter__(self): return self
        def __exit__(self, *_): pass

        def metadata(self): return self._meta

        def keys(self): return list(self._index.keys())

        def get_slice(self, key) -> _LazySlice:
            info = self._index[key]
            return _LazySlice(
                self._path, self._data_start,
                info["dtype"], info["shape"],
                info["data_offsets"][0], info["data_offsets"][1],
                self._device,
            )

        def get_tensor(self, key) -> "_torch.Tensor":
            info = self._index[key]
            return _read_tensor(
                self._path, self._data_start,
                info["dtype"], info["shape"],
                info["data_offsets"][0], info["data_offsets"][1],
                self._device,
            )

        def get_tensors(self) -> dict:
            return {k: self.get_tensor(k) for k in self._index}

    import transformers.modeling_utils as _tmu
    _tmu.safe_open = _LustreSafeOpen
    try:
        import transformers.safetensors_utils as _stu
        _stu.safe_open = _LustreSafeOpen
    except ImportError:
        pass
    logger.info("Patched safetensors safe_open → Lustre-safe header-only + lazy read")


def load_model_and_processor(spec: ModelSpec,
                             adapter_path: Path | None,
                             quant_4bit: bool):
    """Load a multimodal model + processor.  Optionally apply a LoRA adapter."""
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText

    logger.info(f"Loading processor: {spec.hf_id}")
    processor = AutoProcessor.from_pretrained(spec.hf_id, trust_remote_code=True)

    kwargs = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if quant_4bit:
        try:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        except Exception as e:
            logger.warning(f"bitsandbytes 4-bit unavailable ({e}); using bf16.")

    # HPC nodes have vm.overcommit_memory=2 (strict) — large mmap() calls fail
    # with ENOMEM even when physical RAM is plentiful.  safetensors' safe_open
    # always mmaps; we patch it to use load_file (read into RAM) instead.
    _patch_no_mmap_safe_open()

    logger.info(f"Loading model: {spec.hf_id}  (4bit={quant_4bit})")
    model = AutoModelForImageTextToText.from_pretrained(spec.hf_id, **kwargs)

    # Gemma3 uses alternating global/local (sliding-window=1024) attention layers.
    # During decode, the local-layer forward slices the attention mask to
    # [batch, 1, 1, 1024] but DynamicCache keeps the full KV history → SDPA gets
    # mask [1,1,1,1024] vs K [1,heads,kv_len,dim] → broadcast error.
    # Fix: patch sdpa_attention_forward to also slice K/V when mask is narrower
    # (keeps local-RoPE in its trained range), and force DynamicCache.
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "cache_implementation"):
        cfg.cache_implementation = None
    # Gemma3 looks up attention_interface = ALL_ATTENTION_FUNCTIONS[impl] at
    # every forward call. Patching that dict entry is the only reliable hook.
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as _AAF
        if not getattr(_AAF, "_swa_kv_patched", False):
            _orig_sdpa_fwd = _AAF["sdpa"]
            def _swa_sdpa_fwd(module, query, key, value, attention_mask, **kw):
                # SWA layers (is_sliding=True) slice the mask to window width;
                # mirror that on K/V so SDPA dims agree and local-RoPE stays
                # in its trained relative-position range (0..sliding_window).
                if (attention_mask is not None
                        and attention_mask.shape[-1] < key.shape[-2]):
                    w = attention_mask.shape[-1]
                    key   = key  [:, :, -w:, :]
                    value = value[:, :, -w:, :]
                return _orig_sdpa_fwd(module, query, key, value, attention_mask, **kw)
            _AAF["sdpa"] = _swa_sdpa_fwd
            _AAF._swa_kv_patched = True
    except Exception as _e:
        logger.warning(f"SDPA SWA-KV patch failed: {_e}")
    logger.info("Set cache_implementation=None + patched ALL_ATTENTION_FUNCTIONS[sdpa] for SWA KV slice")
    # Also patch the Cache base class .float() so accelerate's convert_to_fp32
    # doesn't crash if it recurses into a cache object during eval.
    try:
        from transformers.cache_utils import Cache as _Cache
        if not hasattr(_Cache, "float"):
            _Cache.float = lambda self: self
        if not hasattr(_Cache, "to"):
            _Cache.to = lambda self, *a, **kw: self
    except ImportError:
        pass

    if adapter_path is not None:
        from peft import PeftModel
        logger.info(f"Attaching LoRA adapter from {adapter_path}")
        model = PeftModel.from_pretrained(model, str(adapter_path))
        # Reapply cache_implementation=None after PEFT wrapping
        base_cfg = getattr(getattr(model, "base_model", None), "config", None)
        if base_cfg is not None and hasattr(base_cfg, "cache_implementation"):
            base_cfg.cache_implementation = None
    model.eval()
    return model, processor


# ============================================================ generation

def already_done_ids(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    done = set()
    with out_path.open() as f:
        for line in f:
            try:
                done.add(json.loads(line)["note_id"])
            except Exception:
                pass
    return done


def _first_device(model):
    """Return first real device for device_map=auto models (no single .device)."""
    import torch
    try:
        # Works for un-sharded models
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def generate_one(model, processor, builder, record: dict, kg_block: str,
                 max_new_tokens: int, do_sample: bool,
                 repetition_penalty: float = 1.0,
                 no_repeat_ngram_size: int = 0,
                 min_new_tokens: int = 0,
                 no_image: bool = False) -> str:
    import torch
    inputs = builder(processor, record, kg_block, no_image=no_image)
    dev = _first_device(model)
    inputs = {k: (v.to(dev) if hasattr(v, "to") else v)
              for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[-1]
    # Force a minimum generation length so the model can't stop (EOS) after a
    # too-short narrative on simple-looking cases — the reference BHCs are
    # often much longer than the model's default stopping point.
    this_min_new = min(min_new_tokens, max(max_new_tokens - 1, 0))
    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=this_min_new,
            do_sample=do_sample,
            temperature=0.2 if do_sample else 1.0,
            top_p=0.9    if do_sample else 1.0,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
    gen_ids = out_ids[0, prompt_len:]
    return processor.decode(gen_ids, skip_special_tokens=True).strip()


def generate_visual_summary(model, processor, image,
                             max_new_tokens: int = 180) -> str:
    """Second-pass generation: ask the model to describe the CXR image itself
    in 2-3 sentences. Uses the IMAGE (not the radiology report) — gives a
    direct multimodal reading rather than a re-statement of the radiologist's
    text. Combines well with generate_radiology_summary() for cross-validation."""
    import torch
    if image is None:
        return ""
    prompt = ("Describe this chest X-ray in 2-3 concise sentences. "
              "Focus on clinically relevant findings only. "
              "Do not speculate beyond what is visible in the image.")
    messages = [
        {"role": "user",
         "content": [{"type": "image", "image": image},
                     {"type": "text",  "text": prompt}]},
    ]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True,
        return_tensors="pt", return_dict=True, tokenize=True,
    )
    dev = _first_device(model)
    inputs = {k: (v.to(dev) if hasattr(v, "to") else v)
              for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
        )
    gen_ids = out_ids[0, prompt_len:]
    return processor.decode(gen_ids, skip_special_tokens=True).strip()


def generate_radiology_summary(model, processor, report_text: str,
                                max_new_tokens: int = 180) -> str:
    """Second-pass generation: summarize the radiology report into 2-3 sentences
    of clinically relevant findings. Text-only prompt (no image)."""
    import torch
    report_text = (report_text or "").strip()
    if not report_text:
        return ""
    prompt = (
        "Summarize the following chest X-ray report in 2-3 concise sentences. "
        "Include only clinically relevant findings stated in the report (no "
        "speculation, no findings not present in the report).\n\n"
        f"REPORT:\n{report_text}\n\nSUMMARY:"
    )
    messages = [
        {"role": "user",
         "content": [{"type": "text", "text": prompt}]},
    ]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True,
        return_tensors="pt", return_dict=True, tokenize=True,
    )
    dev = _first_device(model)
    inputs = {k: (v.to(dev) if hasattr(v, "to") else v)
              for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
        )
    gen_ids = out_ids[0, prompt_len:]
    return processor.decode(gen_ids, skip_special_tokens=True).strip()


# ============================================================ main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",   default="medgemma_27b",
                    help="Short name from models_config.py")
    ap.add_argument("--mode",    default=None, choices=["ft", "raft"],
                    help="Training mode. Auto-finds the best checkpoint and sets "
                         "--no-kg correctly (FT=no KG, RAFT=with KG).")
    ap.add_argument("--split",   default="test", choices=["val", "test"])
    ap.add_argument("--adapter", default=None,
                    help="Path to a LoRA adapter dir (optional; overrides --mode)")
    ap.add_argument("--pilot",   type=int, default=0,
                    help="If >0, generate only the first N records (smoke test)")
    ap.add_argument("--start-idx", type=int, default=0,
                    help="Shard start index into the split (inclusive). "
                         "Combine with --end-idx to run disjoint shards on "
                         "separate nodes in parallel.")
    ap.add_argument("--end-idx", type=int, default=None,
                    help="Shard end index into the split (exclusive). "
                         "Default = len(dataset) (or --pilot cap if set).")
    ap.add_argument("--max-new-tokens", type=int, default=512,
                    help="Fixed token cap on generation. Overridden per-record "
                         "if --adaptive-length is set.")
    ap.add_argument("--adaptive-length", action="store_true",
                    help="Set max_new_tokens per record based on the total "
                         "evidence length (note + report + KG block). Formula: "
                         "max_new = clamp(evidence_tokens * 0.35, 384, 1024). "
                         "Avoids hallucination on simple cases and truncation "
                         "on complex cases.")
    ap.add_argument("--min-new-tokens", type=int, default=0,
                    help="Force generation to continue past EOS until at "
                         "least this many BHC tokens are produced (0 = off). "
                         "Reference BHCs run ~300-600+ words; without a floor "
                         "the model sometimes stops after ~50-100 words on "
                         "cases it treats as simple. Try 200-250.")
    ap.add_argument("--include-radiology", action="store_true",
                    help="After generating the BHC, do a second-pass generation "
                         "that summarizes the radiology report into 2-3 sentences "
                         "and appends as a '## Radiology Findings' section. "
                         "Increases inference time ~50%%.")
    ap.add_argument("--include-vqa", action="store_true",
                    help="After generating the BHC, do a vision-only second pass "
                         "asking the model to describe the CXR image itself in "
                         "2-3 sentences. Appends as '## Visual Interpretation of "
                         "CXR (model)'. Stronger multimodal claim than --include-"
                         "radiology (which only reads the report text). "
                         "Increases inference time ~50%%.")
    ap.add_argument("--no-image", action="store_true",
                    help="Text-only ablation baseline: drop the CXR pixels from "
                         "the main BHC generation call entirely (note+report(+KG) "
                         "only). Also skips --include-vqa's visual summary pass "
                         "since there's no image to describe. --include-radiology "
                         "still works normally (it's text-only: report → summary).")
    ap.add_argument("--outdir", type=str, default=None,
                    help="Explicit output directory for generated predictions "
                         "(e.g. runs/medgemma_27b/generated/ft_1000_baseline). "
                         "Default: auto-named spec.generated_dir path.")
    ap.add_argument("--no-4bit", action="store_true",
                    help="Disable 4-bit NF4 quantisation (uses bf16 only)")
    ap.add_argument("--kg-budget-parity", action="store_true",
                    help="Ablation aid: with --no-kg and --adaptive-length, still "
                         "size the generation budget as if the KG block were "
                         "present, so the no-KG arm differs from the KG arm only "
                         "in prompt content and not in tokens allowed. Costs the "
                         "same KG-building time as a normal RAFT run. No effect "
                         "unless both --no-kg and --adaptive-length are set.")
    ap.add_argument("--no-kg",   action="store_true",
                    help="Skip KG block (ablation)")
    ap.add_argument("--sample",  action="store_true",
                    help="Use sampling (temp=0.2, top_p=0.9). Default = greedy.")
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="Repetition penalty (1.0 = off). Try 1.15-1.3 to break "
                         "greedy decoding loops (e.g., 'metoprolol metoprolol...').")
    ap.add_argument("--no-repeat-ngram", type=int, default=0,
                    help="Block exact n-gram repeats during generation "
                         "(0 = off). Try 5 to forbid any 5-token sequence from "
                         "appearing twice — strongest anti-loop guard.")
    ap.add_argument("--resume", type=str, default=None,
                    help="Path to an existing (partial) output .jsonl from a "
                         "prior run of this exact command. Reuses that file "
                         "instead of creating a new timestamped one, and "
                         "already_done_ids() skips note_ids already present — "
                         "so a crashed/killed run can continue without "
                         "redoing finished records.")
    args = ap.parse_args()

    spec = get_model(args.model)

    # Auto-find best checkpoint and set KG flag based on --mode
    if args.mode is not None and args.adapter is None:
        run_base = spec.run_dir / args.mode / "fsdp"
        best = _find_best_checkpoint(run_base)
        if best:
            args.adapter = str(best)
            logger.info(f"[auto-adapter] mode={args.mode} → {args.adapter}")
        else:
            logger.warning(f"[auto-adapter] no checkpoint found in {run_base}")
        # FT was trained without KG; RAFT was trained with KG
        if args.mode == "ft" and not args.no_kg:
            args.no_kg = True
            logger.info("[auto] FT mode: KG disabled (FT trained without KG)")

    if spec.family not in PROMPT_BUILDERS:
        sys.exit(f"No prompt builder registered for family {spec.family!r}.")
    builder = PROMPT_BUILDERS[spec.family]

    # Dataset (loaded before the output path so shard bounds can be clamped
    # against its real length)
    ds = MultimodalDataset(args.split)
    ds_len = len(ds)
    hi = ds_len if args.end_idx is None else min(args.end_idx, ds_len)
    lo = max(0, args.start_idx)
    if args.pilot > 0:
        hi = min(hi, lo + args.pilot)
    indices = range(lo, hi)
    n_total = len(indices)
    is_shard = (lo != 0) or (args.end_idx is not None)

    # Output path — mode + shard range in the filename so two runs launched in
    # the same second (e.g. FT and RAFT started from separate terminals)
    # never collide and silently interleave into one file. Shard range also
    # lets parallel shard jobs be concatenated back together afterwards.
    # --resume reuses an existing partial file instead of minting a new one,
    # so already_done_ids() below actually has something to skip.
    out_dir = Path(args.outdir) if args.outdir else spec.generated_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        out_path = Path(args.resume)
        if not out_path.exists():
            sys.exit(f"--resume path does not exist: {out_path}")
        ts = out_path.stem.split("_")[-1]
        logger.info(f"Resuming into existing file → {out_path}")
    else:
        ts       = datetime.now().strftime("%Y%m%d-%H%M%S")
        mode_tag = f"_{args.mode}" if args.mode else ""
        shard_suffix = f"_shard{lo}-{hi}" if is_shard else ""
        out_path = out_dir / f"{args.split}{mode_tag}{shard_suffix}_{ts}.jsonl"
        logger.info(f"Writing predictions → {out_path}")

    # Build KG retriever (CRAG + Self-RAG)
    retriever = KGRetriever()

    # Load model
    model, processor = load_model_and_processor(
        spec,
        Path(args.adapter) if args.adapter else None,
        quant_4bit=not args.no_4bit,
    )

    logger.info(f"Generating on {n_total:,} records (split={args.split}, "
                f"indices [{lo}, {hi}))")

    done = already_done_ids(out_path)
    if done:
        logger.info(f"Resuming: {len(done):,} records already in output.")

    t0 = time.time()
    n_written = 0
    with out_path.open("a") as fout:
        for i in indices:
            rec = ds[i]
            if rec["note_id"] in done:
                continue

            # Single KG block keyed on the whole BHC (single-pass mode).
            # Per-section blocks are also supported via build_kg_block(...) if
            # you switch to structured generation later.
            # Build the real KG block when it will be injected, OR when the
            # --no-kg ablation arm needs its LENGTH for budget parity below.
            _kg_full = ""
            if (not args.no_kg) or args.kg_budget_parity:
                _kg_full = retriever.build_kg_block(
                    note_text=rec["input_note"],
                    dicom_id=str(rec.get("dicom_id") or
                                  __import__("pathlib").Path(rec["cxr_image_path"]).stem),
                    section="hospital_course",
                )
            kg_block = "" if args.no_kg else _kg_full

            # Adaptive max_new_tokens: scale by total evidence (note + report + KG)
            # so simple cases don't get pressure to over-generate (= hallucinate),
            # and complex cases don't get truncated. Formula:
            #     max_new = clamp(0.35 * (note + report + kg) tokens, 384, 1024)
            # ~4 chars per token estimator (standard rough conversion).
            if args.adaptive_length:
                note_chars   = len(rec.get("input_note", ""))
                report_chars = len(rec.get("radiology_report", "") or rec.get("report", ""))
                # BUDGET PARITY (--kg-budget-parity, added 2026-08-11 for the
                # RAFT-multimodal-noKG ablation). Dropping the KG block also
                # shrinks `evidence_tokens`, hence the generation budget -- so a
                # naive `--no-kg` arm would differ from the KG arm in TWO ways
                # (no KG guidance AND fewer tokens allowed), reintroducing the
                # very confound the ablation exists to remove. Measured on this
                # test split: 80.3% of records sit in the unclamped middle of
                # clamp(.,384,1024), i.e. the budget really would move for the
                # large majority. With parity on, the arms differ ONLY in prompt
                # content. Off by default so normal runs are bit-identical.
                kg_chars = len(_kg_full) if args.kg_budget_parity else len(kg_block)
                evidence_tokens = (note_chars + report_chars + kg_chars) // 4
                this_max_new = max(384, min(1024, int(evidence_tokens * 0.35)))
            else:
                this_max_new = args.max_new_tokens

            try:
                pred = generate_one(
                    model, processor, builder, rec, kg_block,
                    max_new_tokens=this_max_new,
                    do_sample=args.sample,
                    repetition_penalty=args.repetition_penalty,
                    no_repeat_ngram_size=args.no_repeat_ngram,
                    min_new_tokens=args.min_new_tokens,
                    no_image=args.no_image,
                )
                # Optional second pass: summarize the radiology report and
                # append as a separate section. Keeps the BHC unchanged for
                # metrics, adds explicit image evidence for clinical readers.
                if args.include_radiology:
                    rad_report = (rec.get("radiology_report") or
                                  rec.get("report") or "").strip()
                    if rad_report:
                        try:
                            rad_summary = generate_radiology_summary(
                                model, processor, rad_report,
                                max_new_tokens=180,
                            )
                            if rad_summary:
                                pred = (pred.rstrip()
                                        + "\n\n## Radiology Findings\n"
                                        + rad_summary)
                        except Exception as e:
                            logger.warning(
                                f"[{i}] radiology summary failed for "
                                f"{rec['note_id']}: {e}")

                # Optional vision pass: describe the CXR image directly
                # (separate from the radiology REPORT). Strongest multimodal
                # contribution — model interprets the image, not text.
                # Skipped entirely under --no-image (no image to describe).
                if args.include_vqa and not args.no_image:
                    img = rec.get("image")
                    if img is not None:
                        try:
                            vqa_summary = generate_visual_summary(
                                model, processor, img,
                                max_new_tokens=180,
                            )
                            if vqa_summary:
                                pred = (pred.rstrip()
                                        + "\n\n## Visual Interpretation of CXR (model)\n"
                                        + vqa_summary)
                        except Exception as e:
                            logger.warning(
                                f"[{i}] VQA summary failed for "
                                f"{rec['note_id']}: {e}")
            except Exception as e:
                logger.error(f"[{i}] note_id={rec['note_id']}: {e}\n{traceback.format_exc()}")
                continue

            fout.write(json.dumps({
                "note_id":        rec["note_id"],
                "subject_id":     rec["subject_id"],
                "study_id":       rec["study_id"],
                "cxr_image_path": rec.get("cxr_image_path", ""),
                "dicom_id":       rec.get("dicom_id", ""),
                "prediction":     pred,
                "target":         rec["target"],
                "kg_used":        bool(kg_block),
            }) + "\n")
            fout.flush()
            n_written += 1

            if n_written % 25 == 0:
                rate = n_written / (time.time() - t0)
                logger.info(f"  {n_written:>5d} / {n_total} done  "
                            f"({rate:.2f} rec/s)")

    elapsed = time.time() - t0
    logger.info(f"✅ Done. {n_written:,} new predictions in {elapsed:.1f}s "
                f"({n_written / max(elapsed, 1e-9):.2f} rec/s)")

    # Also write the same predictions to .json (array) and .txt (human-readable)
    # so the user has multiple formats without a separate post-processing step.
    json_path = out_path.with_suffix(".json")
    txt_path  = out_path.with_suffix(".txt")
    all_records: list[dict] = []
    with out_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))
    with json_path.open("w") as f:
        json.dump(all_records, f, indent=2, ensure_ascii=False)
    # Soft-wrap so the .txt is readable in IDEs that don't word-wrap by default.
    import textwrap
    def _wrap(text: str, width: int = 100) -> str:
        # Preserve any existing newlines (paragraphs), wrap inside each paragraph
        paras = (text or "").strip().split("\n")
        wrapped = []
        for p in paras:
            if not p.strip():
                wrapped.append("")
            else:
                wrapped.append(textwrap.fill(p, width=width,
                                             break_long_words=False,
                                             break_on_hyphens=False))
        return "\n".join(wrapped)

    with txt_path.open("w") as f:
        for i, r in enumerate(all_records, 1):
            f.write("=" * 100 + "\n")
            f.write(f"RECORD {i} / {len(all_records)}\n")
            f.write(f"note_id:        {r.get('note_id','')}\n")
            f.write(f"subject_id:     {r.get('subject_id','')}\n")
            f.write(f"study_id:       {r.get('study_id','')}\n")
            f.write(f"cxr_image_path: {r.get('cxr_image_path','')}\n")
            f.write(f"dicom_id:       {r.get('dicom_id','')}\n")
            f.write(f"kg_used:        {r.get('kg_used','')}\n")
            f.write("=" * 100 + "\n\n")
            f.write("--- REFERENCE BHC (target) ---\n")
            f.write(_wrap(r.get("target", "")) + "\n\n")
            f.write("--- GENERATED BHC (Generated Summary) ---\n")
            f.write(_wrap(r.get("prediction", "")) + "\n\n\n")
    logger.info(f"  also wrote: {json_path.name} and {txt_path.name}")

    # Auto-clean the predictions to paper-quality .cleaned.{jsonl,json,txt}.
    # Original .jsonl is preserved for metrics; .cleaned.* are display-ready.
    try:
        import importlib.util as _ilu
        cleaner_py = Path(__file__).resolve().parent / "clean_predictions.py"
        _spec = _ilu.spec_from_file_location("_cleaner", str(cleaner_py))
        _mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_mod)

        cleaned_records = []
        for r in all_records:
            out = dict(r)
            out["prediction_raw"] = r.get("prediction", "")
            out["prediction"]     = _mod.clean(r.get("prediction", ""))
            out["target_raw"]     = r.get("target", "")
            out["target"]         = _mod.clean(r.get("target", ""))
            cleaned_records.append(out)

        cl_jsonl = out_path.with_suffix(".cleaned.jsonl")
        cl_json  = out_path.with_suffix(".cleaned.json")
        cl_txt   = out_path.with_suffix(".cleaned.txt")
        with cl_jsonl.open("w") as f:
            for r in cleaned_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with cl_json.open("w") as f:
            json.dump(cleaned_records, f, indent=2, ensure_ascii=False)
        with cl_txt.open("w") as f:
            for i, r in enumerate(cleaned_records, 1):
                f.write("=" * 100 + "\n")
                f.write(f"RECORD {i} / {len(cleaned_records)}\n")
                f.write(f"note_id:        {r.get('note_id','')}\n")
                f.write(f"subject_id:     {r.get('subject_id','')}\n")
                f.write(f"study_id:       {r.get('study_id','')}\n")
                f.write(f"cxr_image_path: {r.get('cxr_image_path','')}\n")
                f.write(f"dicom_id:       {r.get('dicom_id','')}\n")
                f.write(f"kg_used:        {r.get('kg_used','')}\n")
                f.write("=" * 100 + "\n\n")
                f.write("--- REFERENCE BHC ---\n")
                f.write(_wrap(r["target"]) + "\n\n")
                f.write("--- GENERATED BHC (Generated Summary) ---\n")
                f.write(_wrap(r["prediction"]) + "\n\n\n")
        logger.info(f"  also wrote cleaned: {cl_jsonl.name} / {cl_json.name} / {cl_txt.name}")
    except Exception as _e:
        logger.warning(f"Auto-clean failed ({_e}); raw .jsonl is unaffected.")

    # Run-summary manifest
    manifest = {
        "model_short_name": spec.short_name,
        "model_hf_id":      spec.hf_id,
        "split":            args.split,
        "adapter":          args.adapter,
        "pilot":            args.pilot,
        "no_kg":            args.no_kg,
        "kg_budget_parity": args.kg_budget_parity,
        "no_4bit":          args.no_4bit,
        "no_image":         args.no_image,
        "include_radiology": args.include_radiology,
        "include_vqa":      args.include_vqa,
        "sample":           args.sample,
        "max_new_tokens":   args.max_new_tokens,
        "min_new_tokens":   args.min_new_tokens,
        "adaptive_length":  args.adaptive_length,
        "n_written":        n_written,
        "elapsed_seconds":  round(elapsed, 1),
        "output_jsonl":     str(out_path),
        "output_json":      str(json_path),
        "output_txt":       str(txt_path),
        "timestamp":        ts,
    }
    (out_dir / f"{out_path.stem}_manifest.json").write_text(
        json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
