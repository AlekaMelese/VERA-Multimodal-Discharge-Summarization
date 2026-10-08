"""10f_crossmodal_catch_rate.py — RQ2: how many hallucinations does cross-modal
verification catch that a text-only NLI verifier would have missed entirely?

This is the quantitative answer to RQ2 ("Does cross-modal KG verification catch
hallucinations that text-only NLI misses?") and to the paper's motivating
premise. Unlike the RQ1 analysis in 10e_image_relevant_analysis.py, it does not
depend on the baseline/multimodal ablation cells at all, so it is unaffected by
the train/inference mismatches documented in "Recommended Approach (v2).md"
§9.1.1 -- it only asks which SIGNAL fired on each refuted claim.

Definition (mirrors ClaimVerdict.label in 09_verifier.py):
  text-NLI catch  : text_nli == "contradiction"
  cross-modal     : visual == "contradiction"  OR  kg_flag
                    OR  (n_defeater > 0 AND n_defeater > n_pro)
  CROSS-MODAL ONLY: cross-modal fired AND text-NLI did not
                    -> exactly the claims a text-only pipeline would have
                       silently accepted as non-hallucinated.

Pure re-read of persisted verdicts -- no GPU, no model load, no regeneration.

Usage:
  # one config
  python 10f_crossmodal_catch_rate.py \\
      --verdicts "runs/<m>/evaluated/<CONFIG>/*_verdicts_*.jsonl"

  # several at once (label=glob), e.g. across models from Third/
  python 10f_crossmodal_catch_rate.py \\
      --named "MedGemma RAFT-mm=code/runs/medgemma_27b/evaluated/MedGemma_RAFT_multimodal/*_verdicts_*.jsonl" \\
      --named "Qwen3-VL RAFT-mm=code_Qwen3/runs/qwen3_vl_32b/evaluated/Qwen3_RAFT_multimodal/*_verdicts_*.jsonl" \\
      --out rq2_catch_rate.json

Symlinked into code_llava/, code_chexagent/, code_Qwen3/ alongside 09_verifier.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
from pathlib import Path

logger = logging.getLogger("crossmodal_catch_rate")
logging.basicConfig(level=logging.INFO,
                     format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _is_text_contradiction(v: dict) -> bool:
    return v["text_nli"] == "contradiction"


def _is_crossmodal_contradiction(v: dict) -> bool:
    """Any signal that only exists because we looked at the image / KG."""
    return bool(v["visual"] == "contradiction"
                or v["kg_flag"]
                or (v["n_defeater"] > 0 and v["n_defeater"] > v["n_pro"]))


def analyze(verdicts_path: str) -> dict:
    total = refuted = text_only_catch = crossmodal_only = both = 0
    for line in open(verdicts_path):
        for v in json.loads(line)["verdicts"]:
            total += 1
            t = _is_text_contradiction(v)
            x = _is_crossmodal_contradiction(v)
            if not (t or x):
                continue
            refuted += 1
            if t and x:
                both += 1
            elif t:
                text_only_catch += 1
            else:
                crossmodal_only += 1
    return {
        "verdicts_file": verdicts_path,
        "total_claims": total,
        "refuted": refuted,
        "caught_by_text_nli": text_only_catch + both,
        "caught_by_crossmodal": crossmodal_only + both,
        "crossmodal_only": crossmodal_only,
        "text_nli_only": text_only_catch,
        "both_signals": both,
        "crossmodal_only_pct_of_refuted": (
            round(100 * crossmodal_only / refuted, 2) if refuted else None),
        "crossmodal_only_pct_of_all_claims": (
            round(100 * crossmodal_only / total, 3) if total else None),
    }


def _resolve(pattern: str) -> str | None:
    matches = sorted(glob.glob(pattern))
    if not matches:
        logger.error(f"No files matched: {pattern!r}")
        return None
    return matches[-1]   # newest by timestamped filename


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verdicts", default=None,
                     help="Glob for one config's *_verdicts_*.jsonl (newest match used)")
    ap.add_argument("--named", action="append", default=[],
                     help="Repeatable 'Label=glob' for multi-config comparison")
    ap.add_argument("--out", default=None, help="Optional path to write JSON results")
    args = ap.parse_args()

    if not args.verdicts and not args.named:
        ap.error("provide --verdicts or at least one --named Label=glob")

    jobs: list[tuple[str, str]] = []
    if args.verdicts:
        jobs.append(("(single)", args.verdicts))
    for spec in args.named:
        if "=" not in spec:
            ap.error(f"--named expects 'Label=glob', got {spec!r}")
        label, pattern = spec.split("=", 1)
        jobs.append((label.strip(), pattern.strip()))

    results = {}
    hdr = (f"{'Config':<26}{'total':>9}{'REFUTED':>9}{'text-NLI':>10}"
           f"{'x-modal only':>14}{'% of REF':>10}")
    print(hdr)
    print("-" * len(hdr))
    for label, pattern in jobs:
        path = _resolve(pattern)
        if not path:
            continue
        r = analyze(path)
        results[label] = r
        print(f"{label:<26}{r['total_claims']:>9}{r['refuted']:>9}"
              f"{r['caught_by_text_nli']:>10}{r['crossmodal_only']:>14}"
              f"{r['crossmodal_only_pct_of_refuted']:>9.1f}%")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        logger.info(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
