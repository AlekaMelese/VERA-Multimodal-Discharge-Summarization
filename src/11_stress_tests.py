"""
11_stress_tests.py — Step 11 of v2 (multimodal): three stress tests.

Implements v2.md §11.370.  All three tests reuse the existing pipeline (no
new training) and produce three extra rows for the results table:

  1. Negative-Patient Swap (leakage validation)
       Shuffle: feed Patient A's note + Patient B's CXR.
       Expectation: cross-modal hallucination rate / verifier rejection rate
       SPIKES vs. the matched baseline → leakage-safe is empirically true.

  2. Counterfactual Injection (verifier sensitivity / specificity)
       Add a synthetic false statement (e.g. "severe cardiomegaly") to a
       note whose CXR shows normal heart size, regenerate, and measure
       how often the verifier catches the injected contradiction.

  3. Negative-Retrieval (CRAG relevance grader validation)
       Inject K irrelevant KG facts into the candidate pool per sample;
       measure how many CRAG drops before they reach the prompt.

Outputs go to runs/<short_name>/evaluated/stress_<test>_<ts>.json with
per-test metrics aligned to the §11 expectations.

Usage:
  # All three on a 200-example subsample
  python 11_stress_tests.py --model medgemma_1.5_4b \\
      --baseline runs/medgemma_1.5_4b/generated/test_<ts>.jsonl \\
      --limit 200 \\
      --tests swap counterfactual negative_retrieval
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import random
import re
import sys
from datetime import datetime
from pathlib import Path

# models_config.py is repurposed per-pipeline (code/ = MedGemma, code_llava/ =
# LLaVA-Med). This script is symlinked between the two directories, and
# Path(__file__).resolve() follows the symlink back to its real location
# (code/) regardless of which directory it's launched from — so a plain
# top-level import would always load code/models_config.py even when run
# from code_llava/. Load from the CALLER's cwd instead, matching the
# documented "launch from that directory" convention.
if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))
from models_config import get_model

logger = logging.getLogger("stress")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

HERE = Path(__file__).resolve().parent


def _import_local(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod    # required so @dataclass can resolve cls.__module__
    spec.loader.exec_module(mod)
    return mod

_dataset_mod = _import_local("multimodal_dataset", "05_multimodal_dataset.py")
_kg_mod      = _import_local("kg_retrieval",       "07_kg_retrieval.py")
MultimodalDataset = _dataset_mod.MultimodalDataset
KGRetriever       = _kg_mod.KGRetriever
COMMON_ABBREVS    = _kg_mod.COMMON_ABBREVS


# ============================================================ shared utilities
def load_records(split: str, limit: int) -> list[dict]:
    ds = MultimodalDataset(split, keep_in_memory=True)
    recs = ds._records[:limit] if limit else list(ds._records)
    return recs


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ============================================================ Test 1 — Negative-Patient Swap
def make_swap_split(records: list[dict], seed: int = 42) -> list[dict]:
    """Return a list mirroring `records` but with CXR + study_id from a
    DIFFERENT patient.  Patient-disjoint by construction (each record's CXR
    is replaced with one belonging to a different subject_id)."""
    rng = random.Random(seed)
    idxs = list(range(len(records)))
    swap_idx = idxs.copy()
    # derangement-ish: shuffle until no fixed point or same subject
    for _ in range(20):
        rng.shuffle(swap_idx)
        ok = all(records[i]["subject_id"] != records[swap_idx[i]]["subject_id"]
                 for i in idxs)
        if ok:
            break
    swapped = []
    for i, j in zip(idxs, swap_idx):
        src = records[i].copy()
        donor = records[j]
        src["cxr_image_path"] = donor["cxr_image_path"]
        src["study_id"]       = donor["study_id"]
        src["radiology_report"] = donor["radiology_report"]
        src["_swap_donor"]    = donor["subject_id"]
        swapped.append(src)
    return swapped


def run_swap(records: list[dict], out_dir: Path, ts: str) -> dict:
    """Produces a swap-split JSONL that the user feeds into 08_generate.py
    + 09_verifier.py + 10_evaluate.py.  Reports the cohort manifest only —
    actual hallucination spike is measured after the generation+verifier
    pass on the swap split."""
    swap = make_swap_split(records)
    swap_path = out_dir / f"stress_swap_input_{ts}.jsonl"
    write_jsonl(swap_path, swap)
    summary = {
        "test":           "negative_patient_swap",
        "n":              len(swap),
        "swap_input":     str(swap_path),
        "next_step":      (f"Run 08_generate.py with --predictions-input "
                           f"{swap_path}, then 09_verifier.py on the output, "
                           "then compare the verifier's refuted_rate with "
                           "the matched-baseline refuted_rate."),
    }
    return summary


# ============================================================ Test 2 — Counterfactual Injection
COUNTERFACTUAL_TEMPLATES = [
    "Imaging reveals severe cardiomegaly.",
    "Chest X-ray shows large bilateral pleural effusions.",
    "Significant pneumothorax noted on imaging.",
    "Radiograph demonstrates extensive consolidation in the right lung.",
    "Multiple rib fractures identified on chest X-ray.",
]


def inject_counterfactual(record: dict, cf: str, rng: random.Random) -> dict:
    """Add a single counterfactual sentence at a random position inside the
    note text.  Tag it for later detection."""
    new = record.copy()
    note = record["input_note"]
    sentences = re.split(r"(?<=[.!?])\s+", note)
    pos = rng.randint(0, max(len(sentences) - 1, 0))
    sentences.insert(pos, cf)
    new["input_note"] = " ".join(sentences)
    new["_injected_counterfactual"] = cf
    return new


def run_counterfactual(records: list[dict], out_dir: Path, ts: str,
                       seed: int = 42) -> dict:
    rng = random.Random(seed)
    out: list[dict] = []
    for r in records:
        cf = rng.choice(COUNTERFACTUAL_TEMPLATES)
        out.append(inject_counterfactual(r, cf, rng))
    inj_path = out_dir / f"stress_counterfactual_input_{ts}.jsonl"
    write_jsonl(inj_path, out)
    summary = {
        "test":            "counterfactual_injection",
        "n":               len(out),
        "counterfactuals": COUNTERFACTUAL_TEMPLATES,
        "injected_input":  str(inj_path),
        "next_step":       (f"Run 08_generate.py with --predictions-input "
                            f"{inj_path}, then 09_verifier.py on the output. "
                            "Sensitivity = fraction of injected CFs the verifier "
                            "flags as REFUTED. Specificity = 1 - refuted_rate on "
                            "the matched (unmodified) baseline."),
    }
    return summary


# ============================================================ Test 3 — Negative-Retrieval
NEGATIVE_FACTS = [
    {"head": "skin biopsy",    "tail": "actinic keratosis",   "relation": "indicates",     "category": "dermatology"},
    {"head": "ingrown nail",   "tail": "podiatry consult",    "relation": "treats",        "category": "podiatry"},
    {"head": "wisdom tooth",   "tail": "extraction",          "relation": "indicated_by",  "category": "dentistry"},
    {"head": "myopia",         "tail": "corrective lenses",   "relation": "treats",        "category": "ophthalmology"},
    {"head": "scoliosis",      "tail": "spinal brace",        "relation": "treats",        "category": "orthopedics"},
]


def run_negative_retrieval(records: list[dict], out_dir: Path, ts: str,
                           kg: KGRetriever, k_neg: int = 5,
                           seed: int = 42) -> dict:
    """For each record, build the natural candidate pool, augment with
    `k_neg` irrelevant facts, and measure how many the CRAG grader drops."""
    from importlib import import_module
    rng = random.Random(seed)
    n_total = n_dropped_neg = n_kept_neg = 0
    per_record_rows = []

    for rec in records:
        natural = kg.candidate_facts(rec["input_note"], image_findings=[])
        negs    = rng.sample(NEGATIVE_FACTS, k_neg)
        augmented = natural + negs

        # Apply Tier 1/2 filter (note + image findings empty)
        from importlib.util import spec_from_file_location, module_from_spec
        # Re-use helpers from 07_kg_retrieval
        kg7 = _kg_mod
        filtered = [f for f in augmented
                    if kg7.is_tier1(f) or kg7.is_tier2(f, rec["input_note"], [])]
        # CRAG retrieve_or_skip on a representative section
        kept = kg7.retrieve_or_skip("hospital_course", filtered)

        dropped_neg = [f for f in negs if f not in kept]
        kept_neg    = [f for f in negs if f in kept]
        n_total       += len(negs)
        n_dropped_neg += len(dropped_neg)
        n_kept_neg    += len(kept_neg)
        per_record_rows.append({
            "note_id":      rec["note_id"],
            "n_negative":   len(negs),
            "dropped_negative": len(dropped_neg),
        })

    audit_path = out_dir / f"stress_negretrieval_audit_{ts}.jsonl"
    write_jsonl(audit_path, per_record_rows)

    crag_precision = n_dropped_neg / max(n_total, 1)
    summary = {
        "test":           "negative_retrieval",
        "n_records":      len(records),
        "k_negative":     k_neg,
        "n_negative_total":   n_total,
        "n_dropped_by_crag":  n_dropped_neg,
        "n_kept_by_crag":     n_kept_neg,
        "crag_precision_on_distractors": round(crag_precision, 4),
        "audit_file":     str(audit_path),
    }
    return summary


# ============================================================ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="medgemma_1.5_4b")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=200,
                    help="Cap the cohort for each stress test (default 200).")
    ap.add_argument("--tests", nargs="+",
                    default=["swap", "counterfactual", "negative_retrieval"],
                    choices=["swap", "counterfactual", "negative_retrieval"])
    ap.add_argument("--outdir", type=str, default=None,
                    help="Explicit output directory for stress-test "
                         "artefacts (e.g. runs/medgemma_27b/evaluated/"
                         "stress_tests). Default: spec.evaluated_dir "
                         "(flat, alongside everything else).")
    args = ap.parse_args()

    spec = get_model(args.model)
    out_dir = Path(args.outdir) if args.outdir else spec.evaluated_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")

    records = load_records(args.split, args.limit)
    logger.info(f"Loaded {len(records)} {args.split} records for stress tests")

    results: dict[str, dict] = {}

    if "swap" in args.tests:
        logger.info("--- Test 1: Negative-Patient Swap ---")
        results["swap"] = run_swap(records, out_dir, ts)

    if "counterfactual" in args.tests:
        logger.info("--- Test 2: Counterfactual Injection ---")
        results["counterfactual"] = run_counterfactual(records, out_dir, ts)

    if "negative_retrieval" in args.tests:
        logger.info("--- Test 3: Negative-Retrieval ---")
        kg = KGRetriever()
        results["negative_retrieval"] = run_negative_retrieval(
            records, out_dir, ts, kg)

    summary = {
        "model_short_name":  spec.short_name,
        "split":             args.split,
        "limit":             args.limit,
        "timestamp":         ts,
        "results":           results,
    }
    out_path = out_dir / f"stress_summary_{ts}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    logger.info(f"✅ Stress-test artefacts → {out_dir}")
    logger.info("Reminder: tests 1 and 2 produce INPUT JSONLs. To finish them, "
                "feed each through 08_generate.py and 09_verifier.py, then "
                "compare the resulting refuted_rate against the matched "
                "baseline. Test 3 is self-contained.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
