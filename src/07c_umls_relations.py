#!/usr/bin/env python3
"""07c — UMLS relational layer: the clinical edges the KG has never had.

WHY
---
`07_kg_retrieval.py` emits exactly three relation types:

    canonical_form   37%   renames a note term        (no new information)
    abbreviation_of  22%   17-entry dictionary        (no new information)
    has_finding      41%   Chest ImaGenome labels     (dominated by "lung opacity")

Measured consequences of having no edges: Tier-1 KG removal is null on all
four models (max 1.1pp); ft_mm == raft on LLaVA; RAFT's eval_loss is
marginally WORSE than ft_mm (1.4143 vs 1.4028). The Chest ImaGenome ontology
cannot fix this -- its hierarchy is only safe upward (`lung opacity is_a
opacity`), which LOSES information; the informative direction is Tier 3 and
correctly banned from the prompt by §6.1.

MRREL is the only source available to this project that asserts something the
note does not already say:

    may_treat            hypertension  ->  lisinopril
    causative_agent_of   S. pneumoniae ->  pneumonia
    has_finding_site     pneumonia     ->  lung structure
    associated_with      CHF           ->  pulmonary edema

TIER DISCIPLINE (§6.1) -- enforced by `facts_for_cuis()`
--------------------------------------------------------
    Tier 2  BOTH endpoints are concepts in this patient's note/CXR  -> prompt
    Tier 3  target NOT present in note and NOT in CXR               -> VERIFIER ONLY

Tier 3 is where the "HTN -> Lisinopril" hallucination risk (§18) lives: a
`may_treat` edge to a drug the patient was never given must never enter the
prompt, but is a legitimate defeater for the verifier.

This module is STANDALONE. It does not modify `07_kg_retrieval.py`, which is
symlinked into code_llava/, code_chexagent/ and code_Qwen3/.

Usage
-----
    python3 07c_umls_relations.py --build     # parse RRF -> compact index
    python3 07c_umls_relations.py --stats     # what the index contains
    python3 07c_umls_relations.py --lookup C0020538
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

UMLS_DIR = (Path(__file__).resolve().parent.parent / "Data" / "umls")
INDEX     = UMLS_DIR / "umls_relations.pkl"

# Source vocabularies worth keeping. The full MRREL spans 200+ SABs, most of
# which duplicate or contribute noise.
KEEP_SAB = {"SNOMEDCT_US", "RXNORM", "MSH", "NCI", "MED-RT"}

# Clinically CONTENTFUL relation attributes -- these assert something a note
# does not state. Deliberately excludes the bulk of MRREL, which is
# RB/RN (broader/narrower) hierarchy noise: we already measured that pure
# generalisation adds nothing (Chest ImaGenome `is_a`, 50.5% of records got
# only `lung opacity -> opacity`).
KEEP_RELA = {
    # therapy
    "may_treat", "may_be_treated_by", "may_prevent", "may_be_prevented_by",
    "has_contraindicated_drug", "contraindicated_with_disease",
    "induces", "induced_by",
    # causation / association
    "causative_agent_of", "has_causative_agent", "associated_with",
    "cause_of", "due_to", "has_associated_finding", "associated_finding_of",
    "manifestation_of", "has_manifestation",
    "has_pathological_process", "pathological_process_of",
    # anatomy / morphology
    "has_finding_site", "finding_site_of",
    "has_associated_morphology", "associated_morphology_of",
    # diagnosis
    "disease_has_finding", "is_finding_of_disease",
    "has_risk_factor", "is_risk_factor_of",
}

# RRF column indices (UMLS 2026AA)
MRREL_CUI1, MRREL_REL, MRREL_CUI2, MRREL_RELA, MRREL_SAB, MRREL_SUPPRESS = 0, 3, 4, 7, 10, 14
MRCONSO_CUI, MRCONSO_LAT, MRCONSO_TS, MRCONSO_STT, MRCONSO_ISPREF, MRCONSO_STR, MRCONSO_SUPPRESS = 0, 1, 2, 4, 6, 14, 16
MRSTY_CUI, MRSTY_STY = 0, 3


def _open(base: Path):
    """Open an RRF that may be plain, gzipped, or split into .aa/.ab parts."""
    cands = sorted(base.parent.glob(base.name + "*"))
    if not cands:
        raise FileNotFoundError(f"{base} (and no split/gz variants) not found")
    plain = [c for c in cands if c.name == base.name]
    if plain:
        p = plain[0]
        return gzip.open(p, "rt", encoding="utf-8", errors="replace") \
            if p.suffix == ".gz" else open(p, encoding="utf-8", errors="replace")

    import itertools, io
    parts = [c for c in cands if c.name.startswith(base.name)]
    def gen():
        for p in parts:
            op = gzip.open if p.suffix == ".gz" else open
            with op(p, "rt", encoding="utf-8", errors="replace") as fh:
                yield from fh
    return gen()


def build() -> int:
    mrrel   = UMLS_DIR / "MRREL.RRF"
    mrconso = UMLS_DIR / "MRCONSO.RRF"
    mrsty   = UMLS_DIR / "MRSTY.RRF"
    for f in (mrrel, mrconso, mrsty):
        if not sorted(f.parent.glob(f.name + "*")):
            sys.exit(f"missing {f} — run fetch_umls.sh first")

    print("[1/3] MRREL -> filtered relation index")
    rels: dict[str, list] = defaultdict(list)
    seen, kept = 0, 0
    rela_ct, sab_ct = Counter(), Counter()
    for line in _open(mrrel):
        seen += 1
        if seen % 5_000_000 == 0:
            print(f"      {seen:,} rows scanned, {kept:,} kept")
        f = line.rstrip("\n").split("|")
        if len(f) <= MRREL_SUPPRESS:
            continue
        if f[MRREL_SUPPRESS] in ("O", "E", "Y"):
            continue
        rela = f[MRREL_RELA]
        if rela not in KEEP_RELA:
            continue
        if f[MRREL_SAB] not in KEEP_SAB:
            continue
        c1, c2 = f[MRREL_CUI1], f[MRREL_CUI2]
        if not c1 or not c2 or c1 == c2:
            continue
        rels[c1].append((rela, c2))
        kept += 1
        rela_ct[rela] += 1
        sab_ct[f[MRREL_SAB]] += 1
    # dedup
    for k in rels:
        rels[k] = sorted(set(rels[k]))
    print(f"      scanned {seen:,} rows, kept {kept:,}, "
          f"{len(rels):,} source CUIs")

    print("[2/3] MRCONSO -> preferred English names (only CUIs we reference)")
    need = set(rels)
    for v in rels.values():
        need.update(c for _, c in v)
    names: dict[str, str] = {}
    seen = 0
    for line in _open(mrconso):
        seen += 1
        if seen % 5_000_000 == 0:
            print(f"      {seen:,} rows scanned, {len(names):,} names")
        f = line.rstrip("\n").split("|")
        if len(f) <= MRCONSO_SUPPRESS:
            continue
        cui = f[MRCONSO_CUI]
        if cui in names or cui not in need:
            continue
        if f[MRCONSO_LAT] != "ENG" or f[MRCONSO_SUPPRESS] not in ("N", ""):
            continue
        if f[MRCONSO_TS] == "P" and f[MRCONSO_STT] == "PF" and f[MRCONSO_ISPREF] == "Y":
            names[cui] = f[MRCONSO_STR]
    print(f"      {len(names):,} preferred names for {len(need):,} referenced CUIs")

    print("[3/3] MRSTY -> semantic types")
    sty: dict[str, str] = {}
    for line in _open(mrsty):
        f = line.rstrip("\n").split("|")
        if len(f) <= MRSTY_STY:
            continue
        if f[MRSTY_CUI] in need and f[MRSTY_CUI] not in sty:
            sty[f[MRSTY_CUI]] = f[MRSTY_STY]
    print(f"      {len(sty):,} semantic types")

    INDEX.parent.mkdir(parents=True, exist_ok=True)
    with open(INDEX, "wb") as fh:
        pickle.dump({"rels": dict(rels), "names": names, "sty": sty,
                     "rela_counts": dict(rela_ct), "sab_counts": dict(sab_ct)},
                    fh, protocol=4)
    print(f"\nwrote {INDEX}  ({INDEX.stat().st_size/1e6:.0f} MB)")
    print("\ntop RELA kept:")
    for r, n in rela_ct.most_common(15):
        print(f"   {r:34s} {n:>9,}")
    return 0


# Quality filters, added after the first audit showed ~half the raw yield was
# redundant or vacuous (100 records, median 18 Tier-2 facts):
#   * both directions of every edge are stored, so `Pain --may_treat--> X` and
#     `X --may_be_treated_by--> Pain` both surfaced;
#   * scispaCy over-links (median 159 CUIs/record), pulling junk anchors such
#     as `Feces --has_causative_agent--> Contact dermatitis caused by feces`;
#   * circular facts like `Spleen --has_finding_site--> Lesion of spleen`.

# Keep one canonical direction per edge. Value = the direction we drop.
_INVERSE = {
    "may_be_treated_by": "may_treat",
    "may_be_prevented_by": "may_prevent",
    "finding_site_of": "has_finding_site",
    "associated_morphology_of": "has_associated_morphology",
    "is_finding_of_disease": "disease_has_finding",
    "pathological_process_of": "has_pathological_process",
    "causative_agent_of": "has_causative_agent",
    "cause_of": "due_to",
    "associated_finding_of": "has_associated_finding",
    "is_risk_factor_of": "has_risk_factor",
    "induced_by": "induces",
    "contraindicated_with_disease": "has_contraindicated_drug",
}

# An edge is worth keeping only if at least one endpoint carries clinical
# content. Anatomy-only or substance-only edges are structural, not knowledge.
_CONTENTFUL_STY = {
    "Disease or Syndrome", "Neoplastic Process", "Sign or Symptom", "Finding",
    "Pathologic Function", "Injury or Poisoning", "Mental or Behavioral Dysfunction",
    "Pharmacologic Substance", "Clinical Drug", "Antibiotic",
    "Therapeutic or Preventive Procedure", "Congenital Abnormality",
    "Acquired Abnormality", "Anatomical Abnormality", "Organ or Tissue Function",
}
# Anchors that generate noise when scispaCy links them from incidental mentions.
_NOISE_STY = {
    "Body Substance", "Population Group", "Patient or Disabled Group",
    "Qualitative Concept", "Quantitative Concept", "Functional Concept",
    "Spatial Concept", "Temporal Concept", "Idea or Concept",
    "Intellectual Product", "Organism Attribute", "Group", "Age Group",
    "Geographic Area", "Professional or Occupational Group", "Language",
}


def _nested(a: str, b: str) -> bool:
    """Circular fact — one label contains the other ('Spleen' / 'Lesion of spleen')."""
    a, b = (a or "").lower(), (b or "").lower()
    return bool(a) and bool(b) and (a in b or b in a)


class UMLSRelations:
    def __init__(self, path: Path | None = None):
        p = Path(path or INDEX)
        if not p.exists():
            raise FileNotFoundError(f"{p} — run: python3 07c_umls_relations.py --build")
        d = pickle.load(open(p, "rb"))
        self.rels, self.names, self.sty = d["rels"], d["names"], d["sty"]
        self._meta = {k: d[k] for k in ("rela_counts", "sab_counts") if k in d}

    def name(self, cui: str) -> str:
        return self.names.get(cui, cui)

    def relations(self, cui: str) -> list[tuple[str, str]]:
        return self.rels.get(cui, [])

    def facts_for_cuis(self, present_cuis: set[str],
                       max_tier2: int = 4, max_tier3: int = 8,
                       raw: bool = False) -> dict:
        """Split this patient's UMLS relations by §6.1 tier.

        present_cuis = CUIs actually grounded in this patient's note/CXR.

        Tier 2 (BOTH endpoints present)  -> safe for the prompt: it links two
                 things the record already contains.
        Tier 3 (target NOT present)      -> verifier only. Putting these in the
                 prompt is exactly the "HTN -> Lisinopril" failure §18 warns of.
        """
        t2, t3 = [], []
        seen: set = set()
        for c1 in present_cuis:
            sty1 = self.sty.get(c1, "")
            if sty1 in _NOISE_STY:
                continue                       # bad anchor (Feces, Patient, ...)
            for rela, c2 in self.relations(c1):
                if raw is False and rela in _INVERSE:
                    continue                   # keep one canonical direction
                sty2 = self.sty.get(c2, "")
                if raw is False:
                    if sty2 in _NOISE_STY:
                        continue
                    if sty1 not in _CONTENTFUL_STY and sty2 not in _CONTENTFUL_STY:
                        continue               # structural, not knowledge
                n1, n2 = self.name(c1), self.name(c2)
                if raw is False and _nested(n1, n2):
                    continue                   # circular / vacuous
                key = tuple(sorted((c1, c2))) + (rela,)
                if key in seen:
                    continue
                seen.add(key)
                fact = {"head": n1, "tail": n2, "relation": rela,
                        "cui": c1, "cui2": c2, "sty": sty1, "sty2": sty2,
                        "source": "umls_mrrel"}
                if c2 in present_cuis:
                    fact["tier"] = 2; fact["arg_role"] = "pro"; t2.append(fact)
                else:
                    fact["tier"] = 3; fact["arg_role"] = "defeater"; t3.append(fact)
        return {"tier2": t2[:max_tier2], "tier3": t3[:max_tier3],
                "n_tier2_total": len(t2), "n_tier3_total": len(t3)}


# ============================================================ enriched block
_SEM = None
_UML = None


def _lazy():
    """Load the CIG semantics + UMLS index once per process."""
    global _SEM, _UML
    if _UML is None:
        import importlib.util
        here = Path(__file__).resolve().parent
        s = importlib.util.spec_from_file_location("sem07b", here / "07b_kg_semantics.py")
        m = importlib.util.module_from_spec(s); sys.modules["sem07b"] = m
        s.loader.exec_module(m)
        _SEM = m.CIGSemantics()
        _UML = UMLSRelations()
    return _SEM, _UML


def build_enriched_kg_block(kg, note_text: str, dicom_id: str,
                            section: str = "hospital_course",
                            max_umls: int = 6) -> str:
    """The existing KG block PLUS Tier-2 UMLS relational facts.

    Single entry point so the training collator and the generation script
    build byte-identical blocks -- a mismatch there is a train/inference
    regime break, the class of bug that made FT-multimodal uninterpretable
    (§9.1.1).

    Grounded CUIs = scispaCy UMLS entities in the note  UNION  UMLS CUIs of
    findings PRESENT in this patient's CXR (via Chest ImaGenome's
    label_to_UMLS_mapping). Only edges whose BOTH endpoints are in that set
    are emitted -- Tier 2 per §6.1. Tier-3 edges (target not present) are
    deliberately withheld: that is the "HTN -> Lisinopril" hallucination
    risk §18 names.
    """
    sem, uml = _lazy()

    base = kg.build_kg_block(note_text=note_text, dicom_id=str(dicom_id),
                             section=section)

    img = kg.image_extractor.extract(str(dicom_id))
    cuis = {e.cui for e in kg.text_extractor.extract(note_text) if e.cui}
    for f in img:
        if f.get("polarity") != "present":
            continue
        c = sem.cui((f.get("finding") or "").lower())
        if c and c[0].startswith("C"):
            cuis.add(c[0])
    if not cuis:
        return base

    out = uml.facts_for_cuis(cuis, max_tier2=max_umls, max_tier3=0)
    # one line per concept pair -- may_treat and may_prevent on the same pair
    # are near-duplicates and would waste prompt budget
    seen_pairs, lines = set(), []
    for f in out["tier2"]:
        key = tuple(sorted((f["cui"], f["cui2"])))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        lines.append(f"- {f['head']}  --{f['relation']}-->  {f['tail']}")
    if not lines:
        return base
    if base.strip():
        return base + "\n" + "\n".join(lines)
    return ("KNOWN RELATIONS (general medical knowledge — do NOT introduce "
            "patient facts not in the note):\n" + "\n".join(lines))


def stats() -> int:
    u = UMLSRelations()
    tot = sum(len(v) for v in u.rels.values())
    print(f"index      : {INDEX}")
    print(f"source CUIs: {len(u.rels):,}")
    print(f"relations  : {tot:,}")
    print(f"names      : {len(u.names):,}")
    print(f"sem types  : {len(u.sty):,}")
    for k, v in u._meta.items():
        print(f"\n{k}:")
        for a, b in sorted(v.items(), key=lambda x: -x[1])[:15]:
            print(f"   {a:34s} {b:>9,}")
    return 0


def lookup(cui: str) -> int:
    u = UMLSRelations()
    print(f"{cui}  =  {u.name(cui)}   [{u.sty.get(cui,'?')}]")
    r = u.relations(cui)
    print(f"{len(r)} relations")
    for rela, c2 in r[:40]:
        print(f"   --{rela}-->  {u.name(c2)}  ({c2})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--lookup")
    a = ap.parse_args()
    if a.build:  return build()
    if a.stats:  return stats()
    if a.lookup: return lookup(a.lookup)
    ap.print_help(); return 0


if __name__ == "__main__":
    raise SystemExit(main())
