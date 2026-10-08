#!/usr/bin/env python3
"""E -- negative-retrieval stress test, corrected.

    python3 12_negative_retrieval_test.py --limit 300

CORRECTION (2026-08-23). The first version of this script was invalid: it
injected the negatives AFTER the Tier-1/Tier-2 admissibility filter had already
run, so they bypassed the one stage that actually rejects them. Both arms then
scored identically (0.60) and the "drops" were pure `combined[:max_facts]`
truncation. It measured nothing.

This version injects into the RAW candidate pool, exactly where a real
retrieval failure would put them, and attributes rejection to each stage:

    raw candidates + injected negatives
        -> [stage 1] §6.1 Tier-1/Tier-2 admissibility  (endpoints must be in
                     THIS patient's note or THIS admission's CXR)
        -> [stage 2] CRAG grade_relevance >= threshold
        -> [stage 3] cap at max_facts
        -> prompt

Two negative types, same records, same protocol:
  * EASY -- the shipped cross-specialty pool (11_stress_tests.NEGATIVE_FACTS:
    dermatology / podiatry / dentistry). Needs no discrimination.
  * HARD -- CIGSemantics.hard_negatives(): same Chest ImaGenome vocabulary,
    plausible anatomy, verified ABSENT from this patient's scene graph.
    Formally indistinguishable from a true Tier-2 fact.

Retrieval-only. No generation, no GPU.
"""
import argparse, importlib.util, json, os, random, sys

T = os.path.dirname(os.path.abspath(__file__))   # the src/ folder of this repository
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, T)

def load(n, p):
    sp = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(sp); sys.modules[n] = m
    sp.loader.exec_module(m); return m

kg7 = load("kg7", T + "/07_kg_retrieval.py")
sem = load("kg7b", T + "/07b_kg_semantics.py")
st11 = load("st11", T + "/11_stress_tests.py")
ds5 = load("ds5", T + "/05_multimodal_dataset.py")


def trace(neg, base_raw, note_clean, img, section, thr, max_facts=8):
    """Push `neg` through all three stages with the real candidates around it.
    Returns the stage that rejected it, or 'REACHED PROMPT'."""
    pool = base_raw + [neg]
    survivors = [f for f in pool if kg7.is_tier1(f) or kg7.is_tier2(f, note_clean, img)]
    if neg not in survivors:
        return "tier_filter"
    if not kg7.is_tier1(neg) and kg7.grade_relevance(neg, section) < thr:
        return "crag"
    kept = kg7.retrieve_or_skip(section, survivors, crag_threshold=thr,
                                max_facts=max_facts)
    return "reached_prompt" if neg in kept else "truncation"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--k-neg", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--section", default="radiology_findings")
    ap.add_argument("--out", default="negative_retrieval_results.json")
    a = ap.parse_args()

    kg = kg7.KGRetriever(); cig = sem.CIGSemantics()
    recs = ds5.MultimodalDataset("test", keep_in_memory=True)._records[:a.limit]
    rng = random.Random(42)
    STAGES = ["tier_filter", "crag", "truncation", "reached_prompt"]
    tally = {"easy": {s: 0 for s in STAGES}, "hard": {s: 0 for s in STAGES}}
    audit, n_rec, no_hard = [], 0, 0

    for r in recs:
        did = os.path.basename(r["cxr_image_path"]).rsplit(".", 1)[0]
        img = kg.image_extractor.extract(did)
        note_clean = kg7.expand_abbreviations(r["input_note"])
        base_raw = kg.candidate_facts(r["input_note"], img)   # RAW, unfiltered
        n_rec += 1

        for neg in rng.sample(st11.NEGATIVE_FACTS,
                              min(a.k_neg, len(st11.NEGATIVE_FACTS))):
            tally["easy"][trace(dict(neg), base_raw, note_clean, img,
                                a.section, a.threshold)] += 1

        hard = cig.hard_negatives(img, a.k_neg, rng)
        if not hard:
            no_hard += 1
        for h in hard:
            neg = {"head": h.get("anatomy") or h.get("head"),
                   "tail": h.get("finding") or h.get("tail"),
                   "relation": "has_finding", "cui": h.get("cui", ""), "tier": 2}
            st = trace(neg, base_raw, note_clean, img, a.section, a.threshold)
            tally["hard"][st] += 1
            if st == "reached_prompt" and len(audit) < 8:
                audit.append({"note_id": r["note_id"],
                              "leaked": (neg["head"], neg["tail"]),
                              "score": round(kg7.grade_relevance(neg, a.section), 2)})
        if n_rec % 50 == 0:
            print(f"  {n_rec} records...", flush=True)

    def pct(d):
        t = sum(d.values()) or 1
        return {k: f"{v} ({100*v/t:.1f}%)" for k, v in d.items()}

    res = {"n_records": n_rec, "k_negative": a.k_neg, "section": a.section,
           "crag_threshold": a.threshold,
           "records_with_no_hard_negative": no_hard,
           "easy_cross_specialty": pct(tally["easy"]),
           "hard_cig_negatives": pct(tally["hard"]),
           "leaked_examples": audit,
           "_stages": "tier_filter = rejected by §6.1 admissibility (endpoints not "
                      "in this patient's note/CXR); crag = admitted but scored "
                      "below threshold; truncation = passed grading but cut by "
                      "max_facts; reached_prompt = LEAKED into the prompt.",
           "_supersedes": "The 2026-08-23 first run injected negatives after the "
                          "tier filter and is invalid."}
    print(json.dumps({k: v for k, v in res.items() if k != "leaked_examples"}, indent=1))
    json.dump(res, open(os.path.join(T, a.out), "w"), indent=1)
    print(f"\nwrote {a.out}")

if __name__ == "__main__":
    sys.exit(main())
