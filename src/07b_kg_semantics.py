#!/usr/bin/env python3
"""07b — Chest ImaGenome SEMANTIC relation layer (the missing KG edges).

WHY THIS EXISTS
---------------
`07_kg_retrieval.py` can emit exactly three relation types:

    canonical_form   (37%)  renames a note term to its UMLS canonical name
    abbreviation_of  (22%)  17-entry hardcoded dictionary
    has_finding      (41%)  Chest ImaGenome anatomy -> finding label

Two of the three are pure NORMALISATION -- they restate what the note already
says. No `is_a`, no UMLS/SNOMED relation, no UMLS<->RadLex link is ever
retrieved. A knowledge graph's value is its EDGES; this one has none, which is
why the KG block measurably changes nothing (Tier-1 null across 4 models;
ft_mm == raft on LLaVA).

The edges are already on disk, shipped with Chest ImaGenome, and were never
opened:

    Data/chest-imagenome/semantics/label_to_UMLS_mapping.json   (165 KB)
        CUI_info              422  label -> UMLS CUI   <- contribution #7's
                                                          joint UMLS<->RadLex link
        parent                261  is-a edges
        all_children           65  parent -> descendants
        possible_attribute_of 309  finding -> anatomies it MAY occupy
        must_be_attribute_of  294  finding -> anatomies it MUST occupy
        bilateral_abnormality 422  laterality flags

This module is STANDALONE and additive: it does not modify
`07_kg_retrieval.py`, which is symlinked into code_llava/, code_chexagent/
and code_Qwen3/ and is used by runs in flight.

TIER DISCIPLINE (plan §6.1)
---------------------------
  Tier 1  synonym / canonical                  -> prompt
  Tier 2  BOTH endpoints tied to this patient  -> prompt
  Tier 3  target NOT in note and NOT in CXR    -> VERIFIER ONLY

`is_a` edges over findings actually present in this patient's CXR are Tier 2:
the child endpoint is in the image, the parent is its ontological class. The
anatomy constraints (`must_be_attribute_of`) are Tier 3 defeaters -- they can
refute a claim but must never enter the prompt.

Usage
-----
    python3 07b_kg_semantics.py --demo          # show what it emits on real records
    python3 07b_kg_semantics.py --stats         # coverage over the finding vocabulary
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

_DEFAULT_SEMANTICS = (Path(__file__).resolve().parent.parent
                      / "Data" / "chest-imagenome" / "semantics"
                      / "label_to_UMLS_mapping.json")


class CIGSemantics:
    """Relation layer over Chest ImaGenome's label ontology."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or _DEFAULT_SEMANTICS)
        if not self.path.exists():
            raise FileNotFoundError(
                f"Chest ImaGenome semantics not found at {self.path}. "
                "Expected Data/chest-imagenome/semantics/label_to_UMLS_mapping.json")
        d = json.loads(self.path.read_text())
        self._cui      = d.get("CUI_info", {})            # label -> {cui: name}
        self._parent   = d.get("parent", {})              # label -> parent label
        self._children = d.get("all_children", {})        # label -> [descendants]
        self._may_be   = d.get("possible_attribute_of", {})
        self._must_be  = d.get("must_be_attribute_of", {})
        self._bilat    = d.get("bilateral_abnormality", {})

    # ---- primitives ------------------------------------------------------
    @lru_cache(maxsize=4096)
    def cui(self, label: str) -> tuple[str, str] | None:
        """(CUI, canonical name) for a CIG label — the UMLS<->image bridge."""
        e = self._cui.get((label or "").lower())
        if not e:
            return None
        # prefer a real C-prefixed CUI over an NCI CL- id
        for k in sorted(e, key=lambda x: (not x.startswith("C0"), x)):
            return k, e[k]
        return None

    def parent_of(self, label: str) -> str | None:
        p = self._parent.get((label or "").lower())
        return p if p and p != (label or "").lower() else None

    def ancestors(self, label: str, max_depth: int = 4) -> list[str]:
        out, cur, seen = [], (label or "").lower(), set()
        for _ in range(max_depth):
            p = self.parent_of(cur)
            if not p or p in seen:
                break
            out.append(p); seen.add(p); cur = p
        return out

    def descendants(self, label: str) -> list[str]:
        return list(self._children.get((label or "").lower(), []))

    def required_anatomy(self, finding: str) -> list[str]:
        """Anatomies a finding MUST occupy — Tier 3 defeater, verifier only."""
        return list(self._must_be.get((finding or "").lower(), []))

    def allowed_anatomy(self, finding: str) -> list[str]:
        return list(self._may_be.get((finding or "").lower(), []))

    def is_bilateral(self, finding: str) -> bool:
        return bool(self._bilat.get((finding or "").lower(), 0))

    # ---- fact emission ---------------------------------------------------
    def semantic_facts(self, image_findings: list[dict],
                       max_facts: int = 4) -> list[dict]:
        """Tier-2 relational facts for findings PRESENT in this patient's CXR.

        Emits, per present finding:
          <finding>  --is_a-->        <parent class>      (ontological edge)
          <finding>  --umls_cui-->    <CUI> (<name>)      (joint UMLS link)

        Absent findings are skipped: their parents are not grounded in this
        patient's image, so promoting them would be a Tier-3 leak.
        """
        facts: list[dict] = []
        seen: set[tuple] = set()
        for f in image_findings:
            if f.get("polarity") != "present":
                continue                      # Tier 3 — verifier only
            lab = (f.get("finding") or "").lower()
            if not lab:
                continue
            par = self.parent_of(lab)
            if par:
                key = (lab, "is_a", par)
                if key not in seen:
                    seen.add(key)
                    facts.append({"head": lab, "tail": par, "relation": "is_a",
                                  "tier": 2, "arg_role": "pro",
                                  "source": "chest_imagenome_ontology"})
            c = self.cui(lab)
            if c:
                key = (lab, "umls_cui", c[0])
                if key not in seen:
                    seen.add(key)
                    facts.append({"head": lab, "tail": f"{c[1]} ({c[0]})",
                                  "relation": "umls_cui", "cui": c[0],
                                  "tier": 2, "arg_role": "pro",
                                  "source": "chest_imagenome_umls_map"})
        return facts[:max_facts]

    # ---- HARD NEGATIVES for RAFT (plan §9.3 line 811, never implemented) ----
    def hard_negatives(self, image_findings: list[dict], n: int, rng) -> list[dict]:
        """Distractors that are genuinely confusable — the RAFT requirement.

        The shipped pool (`UMLS_DISTRACTOR_POOL`) is dermatology / podiatry /
        ophthalmology / dentistry / ENT: `ingrown toenail`, `myopia`,
        `dental caries`. For a cardiopulmonary admission those need no
        discrimination at all — any instruction-tuned model rejects them
        zero-shot, so training on them teaches nothing. Combined with the
        literal `[DISTRACTOR]` marker §9.3 appends, RAFT's distractor
        mechanism is a no-op by construction.

        A real hard negative here is a CXR finding that is:
          * drawn from the SAME Chest ImaGenome vocabulary as the true facts,
          * placed in an anatomy where it PLAUSIBLY could occur
            (`possible_attribute_of`), and
          * genuinely ABSENT from this patient's scene graph.

        It is then formally indistinguishable from a true Tier-2 fact, and the
        only way to reject it is to actually consult the image — which is
        exactly the skill RAFT is supposed to teach.
        """
        present = {(f.get("finding") or "").lower()
                   for f in image_findings if f.get("polarity") == "present"}
        # also treat explicitly-absent findings as unusable: the scene graph
        # asserts them, so calling them "distractors" is coherent but they are
        # not confusable in the same way.
        known = present | {(f.get("finding") or "").lower() for f in image_findings}
        cands = [lab for lab in self._must_be
                 if lab not in known and lab not in ("normal", "abnormal")
                 and self._may_be.get(lab)]
        if not cands:
            return []
        picks = rng.sample(cands, min(n, len(cands)))
        out = []
        for lab in picks:
            anas = [a for a in self._may_be.get(lab, []) if a]
            if not anas:
                continue
            out.append({"head": rng.choice(anas), "tail": lab,
                        "relation": "has_finding", "is_distractor": True,
                        "source": "cig_hard_negative"})
        return out

    def anatomy_violations(self, finding: str, claimed_anatomy: str) -> bool:
        """True if `finding` in `claimed_anatomy` violates must_be_attribute_of.

        Tier-3 defeater for the verifier, e.g. sternotomy wires claimed
        anywhere other than the sternum.
        """
        req = self.required_anatomy(finding)
        if not req:
            return False
        ca = (claimed_anatomy or "").lower()
        return not any(a and a.lower() in ca or ca in (a or "").lower()
                       for a in req)

    # ---- claim-level Tier-3 defeater -------------------------------------
    # Anatomy vocabulary the claim may name. Deliberately narrow: a miss costs
    # a defeater we never had; a false hit REFUTES a correct claim and corrupts
    # every faithfulness number in the paper. Conservative by construction.
    _ANATOMY_CUES = {
        "sternum": ["sternum", "sternal"],
        "cardiac silhouette": ["cardiac silhouette", "heart", "cardiac"],
        "left breast": ["left breast"],
        "right breast": ["right breast"],
        "left lung": ["left lung", "left lower lobe", "left upper lobe",
                      "left base", "left lung base"],
        "right lung": ["right lung", "right lower lobe", "right upper lobe",
                       "right middle lobe", "right base", "right lung base"],
        "spine": ["spine", "spinal", "vertebra", "vertebral"],
        "trachea": ["trachea", "tracheal"],
        "aortic arch": ["aortic arch"],
        "mediastinum": ["mediastinum", "mediastinal"],
        "abdomen": ["abdomen", "abdominal"],
    }
    # Hedges that make a claim non-assertive about location.
    _HEDGE = ("bilateral", "bilaterally", "both lungs", "diffuse", "diffusely",
              "throughout", "widespread", "multifocal", "scattered")

    def claim_anatomy_violation(self, claim: str,
                                present_findings: list[dict]) -> tuple | None:
        """Return (finding, claimed_anatomy, required) if the claim places a
        finding in an anatomically impossible location, else None.

        Fires ONLY when all of these hold, to keep precision high:
          * the finding has a must_be_attribute_of constraint
          * the finding is named in the claim
          * the claim is not negated and not hedged about laterality/extent
          * the claim names exactly ONE anatomy from the cue vocabulary
          * that anatomy is not among the required ones
        """
        c = (claim or "").lower()
        if len(c) > 300 or not c.strip():
            return None
        if any(h in c for h in self._HEDGE):
            return None
        # never fire on a negated claim -- "no sternotomy wires over the lung"
        if re.search(r"\b(no|without|free of|negative for|denies|absent|"
                     r"resolved|ruled out)\b", c):
            return None
        named = [canon for canon, cues in self._ANATOMY_CUES.items()
                 if any(re.search(rf"\b{re.escape(q)}\b", c) for q in cues)]
        if len(named) != 1:
            return None                      # 0 = no location; >1 = ambiguous
        claimed = named[0]
        for f in present_findings:
            fin = (f.get("finding") or "").lower()
            if fin in {"normal", "abnormal"} or not fin:
                continue
            req = self.required_anatomy(fin)
            if not req:
                continue
            if not re.search(rf"\b{re.escape(fin)}\b", c):
                continue
            req_l = [a.lower() for a in req if a]
            if claimed in req_l:
                continue
            if any(claimed in a or a in claimed for a in req_l):
                continue
            return (fin, claimed, req)
        return None


# ============================================================ CLI
def _demo(n: int) -> int:
    import importlib.util
    here = Path(__file__).resolve().parent

    def _imp(name, p):
        s = importlib.util.spec_from_file_location(name, p)
        m = importlib.util.module_from_spec(s); sys.modules[name] = m
        s.loader.exec_module(m); return m

    kgm = _imp("kg", here / "07_kg_retrieval.py")
    kg = kgm.KGRetriever()
    sem = CIGSemantics()

    recs = []
    with open(here / "data" / "multimodal_test_clean.jsonl") as f:
        for i, line in enumerate(f):
            if i >= n: break
            recs.append(json.loads(line))

    for r in recs:
        dicom = Path(r["cxr_image_path"]).stem
        img = kg.image_extractor.extract(dicom)
        present = [f for f in img if f.get("polarity") == "present"]
        new = sem.semantic_facts(img)
        print("=" * 72)
        print(f"{r['note_id']}   present findings: {len(present)}")
        print("-- CURRENT block emits only --")
        for f in present[:4]:
            print(f"   - {f['anatomy']}  --has_finding-->  {f['finding']}")
        print("-- 07b ADDS (Tier 2, relational) --")
        if not new:
            print("   (none)")
        for f in new:
            print(f"   - {f['head']}  --{f['relation']}-->  {f['tail']}")
        v = [(f["finding"], sem.required_anatomy(f["finding"]))
             for f in present if sem.required_anatomy(f["finding"])]
        if v:
            print("-- Tier 3 defeaters available to the VERIFIER (never in prompt) --")
            for fi, req in v[:3]:
                print(f"   {fi} must_be_attribute_of {req}")
    return 0


def _stats() -> int:
    sem = CIGSemantics()
    print(f"semantics file: {sem.path}")
    print(f"  CUI_info              {len(sem._cui):5d}")
    print(f"  parent (is-a)         {len(sem._parent):5d}")
    print(f"  all_children          {len(sem._children):5d}")
    print(f"  possible_attribute_of {len(sem._may_be):5d}")
    print(f"  must_be_attribute_of  {len(sem._must_be):5d}")
    print(f"  bilateral_abnormality {len(sem._bilat):5d}")
    print()
    print("resolution of the most-injected image labels:")
    for lab in ["lung opacity", "atelectasis", "low lung volumes", "enteric tube",
                "pleural effusion", "lung lesion", "vascular congestion",
                "pneumonia", "pulmonary edema/hazy opacity", "hyperaeration"]:
        c = sem.cui(lab); p = sem.parent_of(lab)
        kids = sem.descendants(lab)
        print(f"  {lab:30s} is_a={str(p):18s} cui={c[0] if c else '-':10s} "
              f"children={len(kids)}")
    print()
    print("'lung opacity' is 28.9% of all injected image facts. Its class:")
    print(f"   parent      : {sem.parent_of('lung opacity')}")
    print(f"   siblings via 'opacity': {sem.descendants('opacity')[:10]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", type=int, nargs="?", const=3, default=None,
                    help="show emitted facts on N real test records")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    if a.stats:
        return _stats()
    if a.demo is not None:
        return _demo(a.demo)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
