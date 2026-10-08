"""
07_kg_retrieval.py — Step 7 of v2 (multimodal) implementation.

Implements the Knowledge-Graph (KG) retrieval layer per Recommended Approach
(v2).md:

  §6   How multimodal KG-RAG works (note + image keyed, leakage-safe)
  §6.1 Three-tier rule for KG use:
       Tier 1  → ALWAYS in prompt  (synonym / abbreviation normalisation)
       Tier 2  → in prompt          (relations with BOTH endpoints in note / CXR)
       Tier 3  → VERIFIER ONLY      (suggestive relations, never in prompt)
  §6.2 Path B (RECOMMENDED): use Chest ImaGenome's pre-extracted RadLex
       annotations directly — no custom RadLex linker.
  §17  Agentic RAG:
       - CRAG relevance grading (score each KG fact, discard weak)
       - Self-RAG retrieve-or-skip (per section: text only / image only /
         joint / skip)

This module is MODEL-AGNOSTIC: it takes raw note + image-finding labels and
returns ready-to-append KG context strings.  The training script (step 6) or
inference script (step 8) calls into here.

Dependencies (install once):
  pip install scispacy
  pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_md-0.5.4.tar.gz
  # UMLS linker model (covers UMLS 2020AA subset; needs scispacy umls_linking pipe)

Chest ImaGenome:
  Download from PhysioNet → place at  Data/chest-imagenome/   (TODO: not auto-fetched here)

If the optional dependencies are missing, the module falls back to a
heuristic-only implementation so the pipeline still runs end-to-end (clear
WARNING logged).  Replace the heuristics with full implementations once UMLS +
Chest ImaGenome are available.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("kg_retrieval")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


# =================================================================== abbreviations
# §6.1 Tier 1 — always-safe text normalisation.  This is a fast, deterministic
# expansion that doesn't depend on UMLS at all.  Add to this list as needed.
COMMON_ABBREVS: dict[str, str] = {
    "HTN":  "hypertension",
    "DM":   "diabetes mellitus",
    "T2DM": "type 2 diabetes mellitus",
    "CAD":  "coronary artery disease",
    "CHF":  "congestive heart failure",
    "COPD": "chronic obstructive pulmonary disease",
    "MI":   "myocardial infarction",
    "AF":   "atrial fibrillation",
    "PE":   "pulmonary embolism",
    "DVT":  "deep vein thrombosis",
    "URI":  "upper respiratory infection",
    "UTI":  "urinary tract infection",
    "CKD":  "chronic kidney disease",
    "GERD": "gastroesophageal reflux disease",
    "OSA":  "obstructive sleep apnea",
    "AKI":  "acute kidney injury",
    "ARDS": "acute respiratory distress syndrome",
}


# Abbreviations that are also used as clinical-note SECTION HEADERS with a
# different meaning than the abbreviation expansion.  "PE:" in a discharge
# summary is almost always "PHYSICAL EXAM:", not "pulmonary embolism:" --
# expand_abbreviations() was rewriting "Discharge PE: VS: T98.6..." into
# "Discharge pulmonary embolism: VS: T98.6...", fabricating a diagnosis the
# patient never had.  Checked across 300 notes: "AF" and "MI" have zero
# colon-usage, so they (and "HTN:", "CHF:", etc.) still expand normally --
# only "PE" needs the header-position guard.
_HEADER_AMBIGUOUS = {"PE"}


def abbrev_pattern(abbr: str) -> re.Pattern:
    """Word-boundary abbreviation matcher, shared by expand_abbreviations()
    and candidate_facts() so both paths agree on what counts as a real
    abbreviation usage vs. a section-header collision.  For header-ambiguous
    abbreviations, skip matches immediately followed by ':' (header
    position, e.g. "PE:")."""
    if abbr in _HEADER_AMBIGUOUS:
        return re.compile(rf"\b{re.escape(abbr)}\b(?!\s*:)")
    return re.compile(rf"\b{re.escape(abbr)}\b")


def expand_abbreviations(text: str) -> str:
    """§6.1 Tier 1 — always-in-prompt safe rewrite.  Whole-word substitution."""
    out = text
    for short, long_form in COMMON_ABBREVS.items():
        out = abbrev_pattern(short).sub(long_form, out)
    return out


# =================================================================== UMLS / text-side entities
@dataclass
class Entity:
    text:   str              # surface form in the source
    cui:    str = ""         # UMLS CUI if linked
    canonical: str = ""      # canonical name from UMLS
    types:  list[str] = field(default_factory=list)


class TextEntityExtractor:
    """scispaCy + UMLS linker.  Falls back to a regex heuristic if unavailable."""

    def __init__(self):
        self._nlp = None
        try:
            import spacy
            from scispacy.linking import EntityLinker  # noqa: F401
            self._nlp = spacy.load("en_core_sci_md")
            # add UMLS linker if not already in the pipe
            if "scispacy_linker" not in self._nlp.pipe_names:
                self._nlp.add_pipe("scispacy_linker",
                                   config={"resolve_abbreviations": True,
                                           "linker_name": "umls"})
            logger.info("scispaCy + UMLS linker loaded")
        except Exception as e:
            logger.warning(f"scispaCy/UMLS unavailable ({e}); falling back to heuristic.")
            self._nlp = None

    def extract(self, text: str) -> list[Entity]:
        if self._nlp is not None:
            doc = self._nlp(text)
            entities: list[Entity] = []
            for ent in doc.ents:
                cui = ""
                canonical = ""
                types: list[str] = []
                if hasattr(ent._, "kb_ents") and ent._.kb_ents:
                    top_cui, _score = ent._.kb_ents[0]
                    cui = top_cui
                    linker = self._nlp.get_pipe("scispacy_linker")
                    canonical = linker.kb.cui_to_entity[cui].canonical_name
                    types = linker.kb.cui_to_entity[cui].types
                entities.append(Entity(text=ent.text, cui=cui,
                                       canonical=canonical, types=types))
            return entities

        # Heuristic fallback: detect capitalised medical-ish tokens + known
        # abbreviations; no CUI linkage.
        tokens = set(COMMON_ABBREVS.keys())
        found = [Entity(text=t) for t in tokens if re.search(rf"\b{t}\b", text)]
        return found


# =================================================================== Chest ImaGenome / image-side
class ImageFindingExtractor:
    """Loads Chest ImaGenome scene graphs to return finding labels per study.

    Expected layout (after download):
      Data/chest-imagenome/silver_dataset/scene_graph/<study_id>_SceneGraph.json

    Each file lists anatomy regions + finding labels (RadLex-aligned).
    If the directory is absent, falls back to an empty result.
    """

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self._available = self.base_dir.exists()
        if not self._available:
            logger.warning(
                f"Chest ImaGenome not found at {self.base_dir}.  "
                "Image-side KG returns empty.  Download from PhysioNet and "
                "place under Data/chest-imagenome/ to enable.")

    def extract(self, dicom_id: str) -> list[dict]:
        """Return a list of {'anatomy': str, 'finding': str, 'radlex_id': str, ...}.

        IMPORTANT: scene-graph files are keyed on **dicom_id** (the CXR JPG
        filename stem), NOT study_id.  Earlier code passed study_id and
        silently returned empty for every record.  Pass `Path(cxr_image_path).stem`.
        """
        if not self._available:
            return []
        scene_path = self.base_dir / "silver_dataset" / "scene_graph" / f"{dicom_id}_SceneGraph.json"
        if not scene_path.exists():
            return []
        try:
            scene = json.loads(scene_path.read_text())
        except Exception as e:
            logger.warning(f"Failed to read {scene_path}: {e}")
            return []
        # Chest ImaGenome scene-graph schema:
        #   scene["attributes"]              = list of per-anatomy attribute blocks
        #   block["bbox_name"]               = anatomy region (e.g. "right lung")
        #   block["attributes"]              = nested list of "category|polarity|finding" strings
        #     - polarity "yes" → finding PRESENT in this CXR (Tier 2 positive fact)
        #     - polarity "no"  → finding ABSENT (kept separately as Tier-3-style defeater)
        #   block["attributes_ids"]          = corresponding UMLS-CUI / RadLex-ID list
        findings: list[dict] = []
        for block in scene.get("attributes", []):
            anatomy = block.get("bbox_name", "") or block.get("name", "")
            if not anatomy:
                continue
            attr_lists = block.get("attributes", [])
            id_lists   = block.get("attributes_ids", [])
            for attrs, ids in zip(attr_lists, id_lists + [[]] * len(attr_lists)):
                for i, finding_str in enumerate(attrs):
                    parts = finding_str.split("|")
                    if len(parts) != 3:
                        continue
                    category, polarity, finding = parts
                    cui = ids[i] if i < len(ids) else ""
                    findings.append({
                        "anatomy":   anatomy,
                        "finding":   finding,
                        "category":  category,         # e.g. anatomicalfinding, nlp, disease
                        "polarity":  "present" if polarity == "yes" else "absent",
                        "cui":       cui,
                        "dicom_id":  dicom_id,
                    })
        return findings


# =================================================================== Tier rule application
def is_tier1(fact: dict) -> bool:
    """Tier 1 per §6.1 — always-safe normalisation (synonyms, abbreviations,
    UMLS canonical forms).  These can be included in the prompt unconditionally."""
    return fact.get("relation") in ("synonym_of", "abbreviation_of",
                                    "canonical_form", "umls_canonical")


def is_tier2(fact: dict, note_text: str, image_findings: list[dict]) -> bool:
    """Both endpoints must appear in the note (or this admission's CXR)."""
    head = (fact.get("head") or "").lower()
    tail = (fact.get("tail") or "").lower()
    note_l = note_text.lower()
    img_terms = {f["finding"].lower() for f in image_findings} | \
                {f["anatomy"].lower()  for f in image_findings}
    head_present = head in note_l or head in img_terms
    tail_present = tail in note_l or tail in img_terms
    return head_present and tail_present


# =================================================================== CRAG relevance grading
def grade_relevance(fact: dict, section: str) -> float:
    """Lightweight CRAG-style scoring.  Heuristic:

      • Lexical overlap between fact.head / fact.tail and the section name
      • Bonus for canonical/synonym (Tier 1) facts
      • Bonus for image-side `has_finding` facts when the finding is
        clinically informative (non-normal) — image facts are by construction
        about the specific patient's CXR and reviewers will expect them in
        the KG block when present, even if no keyword in the section name
        matches.

    Replace with a learned grader later if needed.
    """
    section_l = section.lower()
    head = (fact.get("head") or "").lower()
    tail = (fact.get("tail") or "").lower()
    rel  = (fact.get("relation") or "").lower()
    score = 0.0
    if head and head in section_l: score += 0.4
    if tail and tail in section_l: score += 0.4
    if is_tier1(fact):             score += 0.2
    # Image-side findings: present-finding has_finding relations get a base
    # clinical-relevance bonus; "normal" / "abnormal" placeholders do not.
    if rel == "has_finding":
        score += 0.3
        if tail and tail not in ("normal", "abnormal"):
            score += 0.3
    return min(1.0, score)


# =================================================================== Self-RAG per-section policy
# 16 sections — empirically validated against MIMIC-IV-Note BHC field.
# See plan §6.1 for the coverage table.
#
# Section 16 (follow_up_and_recommendations) is a parent with conditional
# subsections (SUBSECTIONS_RECS) — each subsection renders ONLY when the
# corresponding content is extractable from the input.
SECTIONS_16 = [
    "patient_and_service",               # opens the BHC — demographics + service
    "chief_complaint",
    "hpi",
    "past_medical_history",              # includes surgical history
    "medications_admission",
    "medications_discharge",
    "physical_exam",
    "labs_imaging",
    "assessment",
    "hospital_course",
    "discharge_condition",
    "radiology_findings",                # image-grounded claims
    "radiology_impression",              # synthesis claims from the report
    "procedures_performed",              # surgical/invasive interventions
    "discharge_disposition",             # home / SNF / rehab / hospice
    "follow_up_and_recommendations",     # parent: see SUBSECTIONS_RECS below
]

# Conditional subsections under section 16 (follow_up_and_recommendations).
# Each subsection renders ONLY when content is extractable from the input
# (note / report / Safety Review worker output).  Order is presentation order.
SUBSECTIONS_RECS = [
    "consultations",
    "safety_flags",         # from §19.2.1 worker #4 — RxNorm/DrugBank lookup
    "medication_changes",   # admission-vs-discharge med diff
    "post_operative_care",
    "activity",
    "appointments",
    "followup_tests",       # CT / MRI / labs to recheck
    "call_doctor_if",       # red-flag instructions
    "other_instructions",
]

# Display names — code uses snake_case internally; output / UI / paper uses these.
SECTION_DISPLAY_NAMES = {
    "patient_and_service":          "Patient and Service",
    "chief_complaint":              "Chief Complaint / Admission Context",
    "hpi":                          "History of Present Illness",
    "past_medical_history":         "Past Medical / Surgical History",
    "medications_admission":        "Medications on Admission",
    "medications_discharge":        "Medications (Discharge / Ongoing)",
    "physical_exam":                "Physical Examination",
    "labs_imaging":                 "Investigations / Labs / Imaging",
    "assessment":                   "Assessment / Impression",
    "hospital_course":              "Hospital Course",
    "discharge_condition":          "Discharge Condition",
    "radiology_findings":           "Radiology Findings",
    "radiology_impression":         "Radiology Impression",
    "procedures_performed":         "Procedures Performed",
    "discharge_disposition":        "Discharge Disposition",
    "follow_up_and_recommendations":"Follow-Up & Recommendations",
    # Subsections of #16
    "consultations":                "Consultations",
    "safety_flags":                 "Safety Flags",
    "medication_changes":           "Medication Changes",
    "post_operative_care":          "Post-operative Care",
    "activity":                     "Activity",
    "appointments":                 "Appointments",
    "followup_tests":               "Follow-up Tests / Imaging",
    "call_doctor_if":               "Call Doctor If",
    "other_instructions":           "Other Instructions",
}

# Back-compat aliases — older code that imports SECTIONS_11 / SECTIONS_13 / _15
# still works; new code should use SECTIONS_16.
SECTIONS_15 = SECTIONS_16
SECTIONS_13 = SECTIONS_16
SECTIONS_11 = SECTIONS_16


def retrieve_or_skip(section: str,
                     candidate_facts: list[dict],
                     crag_threshold: float = 0.5,
                     max_facts: int = 8,
                     max_tier1: int = 4) -> list[dict]:
    """§17 — Self-RAG / CRAG-style:

      • Tier 1 facts (synonym/canonical/abbreviation) are always-safe and
        always retained, but **capped at max_tier1** so they don't crowd out
        more informative Tier 2 facts (the original bug — a long abbreviation
        list filled all 8 slots before any image-side fact had a chance).
      • Tier 2+ facts pass the CRAG threshold for relevance to the section.
      • Final kept list = (best Tier 1 ≤ max_tier1) ++ (Tier 2+ above threshold),
        capped at max_facts.
      • Empty list => Self-RAG 'skip' for this section.
    """
    tier1  = [f for f in candidate_facts if is_tier1(f)]
    others = [f for f in candidate_facts if not is_tier1(f)]
    # Score Tier 1 — section-name matches are kept first, then arbitrary order
    tier1_scored = sorted(((grade_relevance(f, section), f) for f in tier1),
                          key=lambda x: -x[0])
    tier1_kept   = [f for _, f in tier1_scored[:max_tier1]]
    others_scored = sorted(((grade_relevance(f, section), f) for f in others),
                            key=lambda x: -x[0])
    others_kept   = [f for s, f in others_scored if s >= crag_threshold]
    combined      = tier1_kept + others_kept
    return combined[:max_facts]


# =================================================================== UMLS distractor pool
# Hand-curated list of common clinical concepts spanning diverse specialties
# (dermatology, orthopaedics, ophthalmology, dentistry, podiatry, psychiatry).
# These act as distractor facts during RAFT training (§9): the model must
# learn to ignore them because their endpoints are NOT in the patient's note.
# Each tuple is (surface, canonical, semantic_type, CUI).
UMLS_DISTRACTOR_POOL: list[tuple[str, str, str, str]] = [
    ("actinic keratosis",       "Actinic keratosis",            "Disease",       "C0001168"),
    ("psoriasis",               "Psoriasis",                    "Disease",       "C0033860"),
    ("ingrown toenail",         "Onychocryptosis",              "Disease",       "C0029863"),
    ("plantar fasciitis",       "Plantar Fasciitis",            "Disease",       "C0149472"),
    ("scoliosis",               "Scoliosis",                    "Disease",       "C0036439"),
    ("kyphosis",                "Kyphosis",                     "Disease",       "C0022821"),
    ("myopia",                  "Myopia",                       "Disease",       "C0027092"),
    ("hyperopia",               "Hyperopia",                    "Disease",       "C0020490"),
    ("astigmatism",             "Astigmatism",                  "Disease",       "C0004128"),
    ("dental caries",           "Dental Caries",                "Disease",       "C0011334"),
    ("gingivitis",              "Gingivitis",                   "Disease",       "C0017574"),
    ("temporomandibular disorder","Temporomandibular Joint Disorder","Disease",  "C0039496"),
    ("seasonal allergic rhinitis","Seasonal Allergic Rhinitis", "Disease",       "C0085006"),
    ("vitiligo",                "Vitiligo",                     "Disease",       "C0042900"),
    ("rosacea",                 "Rosacea",                      "Disease",       "C0035854"),
    ("seborrheic dermatitis",   "Seborrheic Dermatitis",        "Disease",       "C0011609"),
    ("strabismus",              "Strabismus",                   "Disease",       "C0038379"),
    ("conjunctivitis",          "Conjunctivitis",               "Disease",       "C0009763"),
    ("tinnitus",                "Tinnitus",                     "Symptom",       "C0040264"),
    ("vertigo",                 "Vertigo",                      "Symptom",       "C0042571"),
]


# =================================================================== End-to-end retriever
class KGRetriever:
    """Single entry point used by training (step 6) and inference (step 8)."""

    # Resolved absolute default — points at Third/Data/chest-imagenome/
    # regardless of where the script is invoked from.
    _DEFAULT_CIG_DIR = (Path(__file__).resolve().parent.parent
                        / "Data" / "chest-imagenome")

    def __init__(self,
                 chest_imagenome_dir: Path | None = None,
                 rng_seed: int = 42):
        self.text_extractor  = TextEntityExtractor()
        self.image_extractor = ImageFindingExtractor(
            chest_imagenome_dir or self._DEFAULT_CIG_DIR)
        # Deterministic distractor sampling across calls
        import random
        self._rng = random.Random(rng_seed)

    def text_distractors(self, note_text: str, n: int = 2) -> list[dict]:
        """§9 RAFT — return N distractor facts whose entities are NOT present
        in the note.  Drawn from UMLS_DISTRACTOR_POOL + COMMON_ABBREVS.

        Returns a list of fact dicts (same schema as candidate_facts) tagged
        with `is_distractor=True` so downstream code can format / mask them.
        """
        note_l = note_text.lower()
        # candidates from UMLS pool whose canonical isn't already in the note
        umls_candidates = [
            (s, c, t, cui) for (s, c, t, cui) in UMLS_DISTRACTOR_POOL
            if c.lower() not in note_l and s.lower() not in note_l
        ]
        # candidates from abbreviation pool whose abbr isn't in the note
        abbrev_candidates = [
            (a, COMMON_ABBREVS[a]) for a in COMMON_ABBREVS
            if not re.search(rf"\b{a}\b", note_text)
        ]
        # Mix 70% UMLS / 30% abbreviation distractors
        n_umls = max(0, int(n * 0.7))
        n_abbr = n - n_umls
        picks_umls = self._rng.sample(umls_candidates,
                                       min(n_umls, len(umls_candidates))) \
                                       if umls_candidates else []
        picks_abbr = self._rng.sample(abbrev_candidates,
                                       min(n_abbr, len(abbrev_candidates))) \
                                       if abbrev_candidates else []
        facts: list[dict] = []
        for s, c, t, cui in picks_umls:
            facts.append({"head": s, "tail": c, "relation": "canonical_form",
                          "cui": cui, "semantic_type": t,
                          "is_distractor": True})
        for a, full in picks_abbr:
            facts.append({"head": a, "tail": full,
                          "relation": "abbreviation_of",
                          "is_distractor": True})
        return facts

    def candidate_facts(self,
                        note_text: str,
                        image_findings: list[dict],
                        max_umls_entities: int = 12) -> list[dict]:
        """Build the candidate KG-fact pool before CRAG grading.

        Sources (per §6.1):
          • Tier 1 — COMMON_ABBREVS abbreviation expansions  (text)
          • Tier 1 — scispaCy + UMLS canonical normalisation (text)  ← NEW
          • Tier 2 — Chest ImaGenome anatomy → finding edges (image)
        """
        facts: list[dict] = []

        # (1) Tier 1 — abbreviation / synonym normalisation from the note.
        # Tier 1 facts bypass the CRAG relevance threshold entirely (see
        # is_tier1()), so a false match here goes straight into the prompt.
        # Uses the same abbrev_pattern() as expand_abbreviations() so both
        # paths agree on header-position exclusions (e.g. "PE:" = Physical
        # Exam, not pulmonary embolism).
        for abbr, full in COMMON_ABBREVS.items():
            if abbrev_pattern(abbr).search(note_text):
                facts.append({"head": abbr, "tail": full,
                              "relation": "abbreviation_of"})

        # (2) Tier 1 — UMLS canonical normalisation via scispaCy entity linker
        #     (only fires if scispaCy + en_core_sci_md is installed;
        #      graceful-degrades to empty otherwise).
        entities = self.text_extractor.extract(note_text)
        seen_cuis: set[str] = set()
        for ent in entities:
            if not ent.cui or ent.cui in seen_cuis:
                continue
            seen_cuis.add(ent.cui)
            if len(seen_cuis) > max_umls_entities:
                break
            # Surface → canonical (Tier 1 = always-safe synonym normalisation)
            if ent.canonical and ent.canonical.lower() != ent.text.lower():
                facts.append({"head": ent.text,
                              "tail": ent.canonical,
                              "relation": "canonical_form",
                              "cui":      ent.cui,
                              "arg_role": "pro",
                              "tier":     1})

        # (3) Tier 2 — image findings linked to anatomy as KG triples.
        # POSITIVE findings (polarity=present) are "pro" arguments in the prompt.
        # ABSENT findings (polarity=absent) are kept as "defeater" arguments and
        # returned for the verifier's argument-aware reasoning (§7 Level 2).
        # Facts get an `arg_role` field:
        #   "pro"      — supports claims that a finding IS present
        #   "defeater" — attacks claims that a finding IS present (finding was
        #                explicitly NOT observed in this CXR)
        for f in image_findings:
            role = "pro" if f.get("polarity") == "present" else "defeater"
            facts.append({"head": f["anatomy"], "tail": f["finding"],
                          "relation": "has_finding" if role == "pro"
                                      else "absent_finding",
                          "cui":      f.get("cui", ""),
                          "arg_role": role,
                          "tier":     2})

        return facts

    def build_kg_block(self,
                       note_text: str,
                       dicom_id: str,
                       section: str,
                       max_facts: int = 8,
                       crag_threshold: float = 0.5) -> str:
        """Return the KG block string to append to the prompt for one section.

        `dicom_id` is the CXR JPG filename stem (e.g.,
        `e64702a2-e259061b-ca09f3d9-21577dd8-d213bdcd`).  This is what Chest
        ImaGenome scene-graph filenames are keyed on, NOT MIMIC `study_id`.
        """
        note_clean   = expand_abbreviations(note_text)
        img_findings = self.image_extractor.extract(dicom_id)
        # Abbreviation regex needs the ORIGINAL note (the expanded note no
        # longer contains HTN/CHF/...); Tier 2 substring matching uses the
        # expanded note (more reliable matches against full forms).
        all_facts    = self.candidate_facts(note_text, img_findings)

        # Apply Tier 1 / Tier 2 filter — drop anything that wouldn't be safe
        filtered: list[dict] = []
        for f in all_facts:
            if is_tier1(f) or is_tier2(f, note_clean, img_findings):
                filtered.append(f)
            # Tier 3 facts are deliberately dropped (verifier-only)

        kept = retrieve_or_skip(section, filtered,
                                crag_threshold=crag_threshold,
                                max_facts=max_facts)
        if not kept:
            return ""
        lines = [f"- {f['head']}  --{f['relation']}-->  {f['tail']}" for f in kept]
        return "KNOWN RELATIONS (general medical knowledge — do NOT introduce " \
               "patient facts not in the note):\n" + "\n".join(lines)


# =================================================================== smoke test
def _smoke():
    print("=== KGRetriever smoke test ===")
    r = KGRetriever()
    note = ("Patient with HTN and CHF, presents with cough and fever. "
            "PMH: T2DM. Discharge meds: lisinopril, furosemide.")
    block = r.build_kg_block(note_text=note,
                             dicom_id="synthetic_smoke_no_real_cxr",
                             section="medications_discharge")
    print()
    print(block or "(no KG block — Self-RAG skipped)")


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        _smoke()
    else:
        print(__doc__)
