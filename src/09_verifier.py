"""
09_verifier.py — Step 9 of v2 (multimodal): the verifier sub-pipeline.

Implements v2.md §11 (Verifier sub-pipeline, multimodal-extended).  Five
sub-steps over each generated BHC:

  1. Atomic claim decomposition  (FActScore-style sentence/claim splitting)
  2. Evidence retrieval          (BM25 over note + radiology report)
  3. Sentence-level NLI          (BioBERT-MedNLI on (claim, evidence))
  4. Visual verifier             (MedGemma zero-shot VQA on (claim, CXR))
  5. Joint KG fact-check         (Chest ImaGenome + UMLS contradictions)

Outputs per-claim verdicts:
  SUPPORTED      — both text NLI and visual verifier agree it's supported
  REFUTED        — at least one explicit contradiction
  NOT_ENOUGH_INFO — neither support nor refutation found

Graceful-degradation:
  • BioBERT-MedNLI missing → text NLI returns NEI
  • Visual verifier off → visual returns NEI (only text NLI used)
  • Chest ImaGenome / UMLS missing → KG fact-check is a no-op

Usage:
  python 09_verifier.py --model medgemma_1.5_4b --predictions \\
      runs/medgemma_1.5_4b/generated/test_20260605-120000.jsonl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# models_config.py is repurposed per-pipeline (code/ = MedGemma, code_llava/ =
# LLaVA-Med). This script is symlinked between the two directories, and
# Path(__file__).resolve() follows the symlink back to its real location
# (code/) regardless of which directory it's launched from — so a plain
# top-level import would always load code/models_config.py even when run
# from code_llava/. Load from the CALLER's cwd instead, matching the
# documented "launch from that directory" convention.
import sys as _sys
from pathlib import Path as _Path
_cwd = str(_Path.cwd())
if _cwd not in _sys.path:
    _sys.path.insert(0, _cwd)
from models_config import get_model, ModelSpec

logger = logging.getLogger("verifier")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

HERE = Path(__file__).resolve().parent

# Always-on file log at a FIXED, predictable path -- independent of shell
# redirection, tee, or which node's /tmp the caller happens to be on. Added
# 2026-08-08 after repeatedly losing a real exception (MedGemma's
# GatedRepoError, masked as a terse "MMHandle unavailable (...)": skipped
# through several rounds of `tee`/`/tmp` before landing on a fixed shared-
# scratch path solved it in one run. Overwritten each run (mode="w") so the
# file is always simply "the log from the last invocation" -- no timestamp
# hunting needed. DEBUG level so full tracebacks land here even though the
# console stays at INFO.
_LOG_PATH = HERE.parent / "verifier_debug.log"
_file_handler = logging.FileHandler(_LOG_PATH, mode="w")
_file_handler.setLevel(logging.DEBUG)
_file_handler.setFormatter(logging.Formatter(
    "%(asctime)s %(levelname)s %(name)s: %(message)s"))
logging.getLogger().addHandler(_file_handler)
logging.getLogger().setLevel(logging.DEBUG)
logger.info(f"Full debug log (incl. tracebacks) also written to {_LOG_PATH}")


def _import_local(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod    # required so @dataclass can resolve cls.__module__
    spec.loader.exec_module(mod)
    return mod

_kg_mod     = _import_local("kg_retrieval", "07_kg_retrieval.py")
KGRetriever = _kg_mod.KGRetriever


# ============================================================ Claim decomposition
# Plan §11 (line ~842): "Generated sentences carry multiple atomic claims...
# Without decomposition, partial grounding gets graded as fully grounded or
# fully ungrounded." The sentence-split below doesn't decompose compound
# claims within one sentence -- "There is no pneumothorax or pleural
# effusion." gets one verdict for two independent findings, so when only
# one half is wrong the whole sentence reads REFUTED even though the other
# half was correct. This is a scoped fix for that one common pattern (a
# negated "or"/comma list of clinical findings), not the full FActScore/SAFE
# LLM-based atomic decomposer the plan cites -- other compound-claim forms
# (e.g. "drug + dose, indication") are still a single atomic claim.
_FINDING_TERMS = re.compile(
    r"\b(pneumothorax|pleural effusion|pericardial effusion|effusion|"
    r"cardiomegaly|consolidation|infiltrate|opacity|opacities|edema|"
    r"atelectasis|nodule|mass|fracture|hemothorax|pneumonia)\b",
    re.IGNORECASE,
)
# A leading radiology section label ("FINDINGS: No focal consolidation, pleural
# effusion, ...") must be skipped or the negation list never matches, since the
# pattern is anchored on a leading "no".  Explicit label list rather than a
# generic "WORD:" prefix, which would over-match ordinary text containing a colon.
_NEG_LIST_PAT = re.compile(
    r"^(?:(?:findings|impression|conclusion|comparison|report|chest)\s*:\s*)?"
    r"(?P<prefix>(?:there\s+(?:is|are|was|were)\s+)?)no\s+(?P<body>.+?)\.?\s*$",
    re.IGNORECASE,
)
# Trailing verb phrase that belongs to the whole sentence, not the last
# listed finding -- "no X, Y, or Z is identified" would otherwise leave
# "is identified" stuck onto only the Z part after splitting.
_TRAILING_VERB_PAT = re.compile(
    r"\s+(?:is|are|was|were)\s+(?:seen|detected|identified|noted|present|"
    r"appreciated|demonstrated)\s*$",
    re.IGNORECASE,
)
# BUG FOUND AND FIXED: _NEG_LIST_PAT's body was anchored to end-of-sentence
# ($), so a trailing independent clause after the negated list -- "...,
# though mild atelectasis is noted" -- got swept into body, split by the
# same comma/or logic, and re-emitted as "There is no though mild
# atelectasis." That doesn't just garble text, it INVERTS a real positive
# finding into a fabricated negative claim the model never made -- checked
# against real evidence, this could wrongly REFUTE a correct generation for
# a bug-caused reason, not a real hallucination. Cut the body off at the
# first clause boundary before splitting.
_CLAUSE_BOUNDARY_PAT = re.compile(
    r"\s*;\s*|\s*,?\s+\b(though|however|but|although)\b|"
    r"\s*,?\s+(?=there\s+(?:is|are|was|were)\b)",
    re.IGNORECASE,
)


def _split_compound_negation(sent: str) -> list[str]:
    """Split 'No X, Y, or Z (is/are) seen/detected' into separate 'No X.' /
    'No Y.' / 'No Z.' claims. De Morgan's law makes this meaning-preserving
    for negated 'or' lists: NOT(X or Y) == (NOT X) AND (NOT Y).

    Whitelist-gated on `_FINDING_TERMS` so this only fires when every
    "or"/comma-joined part names a distinct clinical finding -- guards
    against mangling non-list negations like "no change in size or
    appearance of the heart", where "or" joins attributes of ONE finding,
    not two independent findings."""
    m = _NEG_LIST_PAT.match(sent.strip())
    if not m:
        return [sent]
    body = _CLAUSE_BOUNDARY_PAT.split(m.group("body"), maxsplit=1)[0]
    parts = [_TRAILING_VERB_PAT.sub("", p.strip()).strip() for p in
             re.split(r"\s*,\s*(?:or\s+)?|\s+or\s+", body) if p.strip()]
    parts = [p for p in parts if p]
    if len(parts) < 2 or not all(_FINDING_TERMS.search(p) for p in parts):
        return [sent]
    prefix = (m.group("prefix") or "There is ").strip()
    return [f"{prefix} no {p}." for p in parts]


# internal review notes, item 4 -- MIXED-POLARITY sentences. _split_compound_negation
# only handles pure negation lists ("No X, Y, or Z"). A sentence that asserts
# a positive AND denies something else --
#     "Mild pulmonary edema is seen, and there is no pleural effusion."
# -- stayed as ONE claim, so a verdict on either half was applied to both:
# the positive can be refuted while the negation is correct, or vice versa.
# Split at the clause boundary where the negation begins. Both halves must
# name a clinical finding, so ordinary prose containing "no" is untouched.
_MIXED_POLARITY_PAT = re.compile(
    r"^(?P<pos>.{8,}?)\s*[,;]\s*(?:and|but|though|although|however|while)?\s*"
    r"(?P<neg>(?:there\s+(?:is|are|was|were)\s+)?no\s+.+?)\.?\s*$",
    re.IGNORECASE)


def _split_mixed_polarity(sent: str) -> list[str]:
    """Split "<positive finding>, and there is no <finding>." into two claims."""
    m = _MIXED_POLARITY_PAT.match(sent.strip())
    if not m:
        return [sent]
    pos = m.group("pos").strip(" ,;")
    neg = m.group("neg").strip(" ,;")
    # The positive half must not itself be a negation (that is the pure-list
    # case _split_compound_negation already owns), and both halves must name a
    # finding or we are cutting ordinary narrative in half.
    if re.match(r"^\s*(there\s+(is|are|was|were)\s+)?no\b", pos, re.IGNORECASE):
        return [sent]
    if not (_FINDING_TERMS.search(pos) and _FINDING_TERMS.search(neg)):
        return [sent]
    if not neg.lower().startswith("there"):
        neg = "There is " + neg
    return [pos.rstrip(".") + ".", neg.rstrip(".") + "."]


def decompose_claims(bhc: str) -> list[str]:
    """FActScore-style atomic claim split.  Conservative heuristic:
    sentence-split + drop empties + drop sub-3-word fragments, then split
    negated finding lists (see `_split_compound_negation`).  A learned
    claim splitter can replace this later without touching downstream code."""
    sents = re.split(r"(?<=[.!?])\s+", bhc.strip())
    claims: list[str] = []
    for s in sents:
        s = s.strip()
        if len(s.split()) < 3:
            continue
        for part in _split_mixed_polarity(s):
            claims.extend(_split_compound_negation(part))
    return claims


def split_bhc_sections(pred_text: str) -> list[tuple[str, str]]:
    """Split a full prediction into (section_name, body) pairs on '## Header'
    markers. The text before the first header (the Brief Hospital Course
    itself) is returned as ("brief_hospital_course", ...). Mirrors the same
    split used by the webapp backend (summary.py::_split_sections) and
    10c_cig_overlay.py (_prediction_findings_text) -- kept independent here
    since 09_verifier.py doesn't import from either."""
    parts = re.split(r"\n\n(##\s[^\n]+)\n", pred_text)
    sections = [("brief_hospital_course", parts[0])]
    for i in range(1, len(parts), 2):
        header = parts[i].lstrip("# ").strip()
        body = parts[i + 1] if i + 1 < len(parts) else ""
        sections.append((header, body))
    return sections


# Keywords that suggest a claim is about the image -> invoke visual verifier.
# Hoisted to module level 2026-08-10 (was nested inside main()) so ad-hoc
# analysis scripts can import the real definition instead of copy-pasting it
# -- a copy drifted out of sync twice during the RQ1 image-relevant-claims
# analysis before this fix.
IMG_KWS = re.compile(
    r"\b(cxr|chest x-?ray|chest film|lung|lungs|pulmonary|pleural|"
    r"effusion|consolidation|infiltrate|opacity|opacities|edema|"
    r"cardiomegaly|mediastin\w*|aortic|hilar|pacemaker|picc|catheter|"
    r"endotracheal|ng tube|nasogastric|pneumothorax|atelectasis|"
    r"cardiac silhouet|radiograph|imaging|nodule|mass|fracture|"
    r"ribs?|clavicles?)\b",
    re.IGNORECASE,
)
# Under-routing fixes (mirror image of the over-routing bugs
# below): "mediastin" needed \b...\b on both sides, but that never
# matched "mediastin-UM" (no word boundary mid-word) -- the actual
# clinical term was never triggering at all. "rib"/"clavicle" were
# simply missing. And plain-English "heart is enlarged" doesn't
# contain the jargon term "cardiomegaly" the list already has, so
# it never routed either -- caught separately below since a bare
# "heart" keyword would over-trigger on "heart rate"/"heart
# failure"/"heart murmur" (not CXR-checkable claims).
HEART_ENLARGED_PAT = re.compile(
    r"\bheart\b.{0,40}\benlarg\w*|\benlarg\w*.{0,40}\bheart\b",
    re.IGNORECASE,
)
# "catheter" above is meant to catch PICC/central lines, which are
# CXR-visible -- but it also matches Foley (urinary) catheters,
# which are never visible on a chest X-ray.  A claim mentioning
# "foley" with no other genuinely chest-relevant line type is not
# an image claim; asking the visual verifier anyway produced
# spurious "contradiction" on ~46% of Foley-mentioning claims.
FOLEY_ONLY_PAT = re.compile(
    r"\bfoley\b(?!.*\b(picc|central (?:line|venous)|swan-ganz|"
    r"subclavian|internal jugular|ij catheter)\b)",
    re.IGNORECASE,
)
# Same problem, different word: "edema" above is meant to catch
# pulmonary edema (CXR-visible), but routine exam phrases like
# "no clubbing, cyanosis or edema" / "lower extremity edema"
# describe peripheral (leg/ankle) edema, which a chest X-ray
# cannot confirm or refute.  Only suppress when there's no
# separate, genuinely pulmonary edema mention in the same claim.
# Co-occurrence check (any order/distance), not distance-bound --
# a distance-bound version missed plural "EXTREMITIES:" and
# reversed phrasing ("edema ... considering the peripheral
# location"), letting residual peripheral-edema claims through.
PERIPHERAL_EDEMA_ONLY_PAT = re.compile(
    r"(?=.*\bedema\b)"
    r"(?=.*\b(extremit(?:y|ies)|peripheral|ankles?|legs?|pedal|clubbing,?\s*cyanosis)\b)"
    r"(?!.*\b(pulmonary edema|interstitial edema|pulmonary vascular congestion)\b)",
    re.IGNORECASE,
)
# Same problem again, third word: "aortic" above is meant to catch
# genuine CXR-visible aortic anatomy (arch widening, dilation,
# calcification, tortuosity), but "aortic regurgitation/stenosis/
# insufficiency" are echocardiogram/auscultation findings -- a
# plain chest X-ray cannot show valve function at all.  Routing
# these to the visual verifier produced a spurious "contradiction"
# on claims like "Trace aortic regurgitation is seen." Only
# suppress when there's no separate, genuinely CXR-relevant
# aortic-anatomy mention in the same claim.
AORTIC_VALVE_ONLY_PAT = re.compile(
    r"(?=.*\baortic\b)"
    r"(?=.*\b(regurgitation|stenosis|insufficiency|sclerosis)\b)"
    r"(?!.*\b(arch|knob|calcif|dilat|aneurysm|dissect|widen|"
    r"contour|tortuos|ectasia|unfold|knuckle)\b)",
    re.IGNORECASE,
)
# "mass" / "fracture" / "nodule" / "imaging" are broad enough that
# they constantly describe OTHER studies from the same admission
# (head CT, facial fracture, abdominal imaging, thyroid nodule) --
# the BHC narrates the whole hospital stay, not just the CXR, so
# these aren't confined to a "Radiology Findings" section (verified:
# offending claims like "hypodense mass in the left cerebellum"
# sit in the same free-text BHC as genuine CXR findings -- section
# scoping alone doesn't separate them). Consistent with the
# sentence-level radiology-hallucination literature, which requires
# a claim to unambiguously name the SAME anatomy as the target
# structure before grounding it against the image.
_NON_CHEST_ANATOMY_PAT = re.compile(
    r"\b(head|brain|cerebell\w*|cerebral|intracranial|skull|facial|"
    r"nasal|orbital|orbit|oral|blowout|mandib|maxill|dental|jaw|"
    r"eye socket|globe rupture|spine|spinal|vertebra|groin|scrotum|"
    r"scrotal|abdomen|abdominal|pelvis|pelvic|liver|gallbladder|"
    r"kidney|renal|extremity|extremities|wrist|hip|femur|ankle|"
    r"elbow|shoulder|knee|thyroid|colon|colonic|bowel|appendix|"
    r"appendiceal|sigmoid|stomach|gastric|pancreas|pancreatic|"
    r"spleen|splenic|bladder|prostate|cervical|subdural|epidural|"
    r"tibia\w*|fibula\w*|humer\w+|radius|ulna\w*|patella\w*|"
    r"calcaneus|metatarsal|phalan\w+|pubic|sacrum|sacral|coccyx|"
    r"subarachnoid|parafalcine|falcine|intraparenchymal|"
    r"c[1-7]\s+(?:anterior|posterior|vertebra|compression))\b",
    re.IGNORECASE,
)
# GI/GU terms were missing entirely, so an abdominal-imaging claim
# tripped IMG_KWS on the generic word "imaging" and was routed to
# the chest verifier ("CT imaging demonstrated wall thickening ...
# descending colon suggesting colitis." -> spurious CONTRADICTION).
# Affected 6 claims (RAFT-mm) / 5 (FT-mm) in the last full run.
# \bgastric\b deliberately does NOT match inside "nasogastric" (no
# word boundary before "gastric" there) -- an NG tube is genuinely
# chest-visible and must keep routing to the visual verifier.
# Esophagus is deliberately NOT in this list for the same reason:
# it's chest/mediastinal anatomy, not a non-chest exclusion.
_CHEST_SPECIFIC_PAT = re.compile(
    r"\b(chest|thoracic|lung|pulmonary|rib|clavicle|sternum|thorax|"
    r"pleural|cxr|cardiopulmonary)\b",
    re.IGNORECASE,
)
_GENERIC_IMG_TERM_PAT = re.compile(
    r"\b(mass|fracture|nodule|imaging)\b", re.IGNORECASE)

def _is_nonchest_generic_term(claim: str) -> bool:
    cl = claim.lower()
    if not _GENERIC_IMG_TERM_PAT.search(cl):
        return False
    if _CHEST_SPECIFIC_PAT.search(cl):
        return False
    return bool(_NON_CHEST_ANATOMY_PAT.search(cl))

# A single chest radiograph shows the CURRENT state of the chest.
# It cannot establish clinical HISTORY ("status post nodule removal",
# "history of CAD", "denies prior stroke") -- that is note content,
# not an image finding.  Asking the visual verifier anyway yielded a
# contradiction on 46 claims in the last full run.
_HISTORY_PAT = re.compile(
    r"\b(history of|h/o|hx of|status post|s/p|past medical|"
    r"presented\b|denies (any )?(prior|previous)|"
    r"known (history|case) of)\b",
    re.IGNORECASE,
)
# ...and it cannot establish CHANGE without a prior film.
# "unchanged", "has resolved", "interval removal", "decreasing" are
# comparative claims; a single image is not evidence either way.
# 38 claims in the last full run.
_TEMPORAL_PAT = re.compile(
    r"\b(unchanged|decreas\w+|increas\w+|improv\w+|worsen\w+|"
    r"resolv\w+|interval (change|removal|placement|development)|"
    r"compared (to|with)|since (the )?prior|previously|"
    r"re-?demonstrated|again (seen|noted|identified))\b",
    re.IGNORECASE,
)

# CARE-NARRATIVE OVER-ROUTING (found 2026-08-07 auditing LLaVA-Med
# FT-multimodal; NOT covered by the earlier routing fixes, which
# handled Foley / peripheral-edema / aortic-valve / non-chest
# anatomy). A BHC narrates the whole admission, so thoracic
# vocabulary constantly appears in sentences that assert NOTHING
# about the image:
#   "...discharged home with a follow-up appointment with the
#    PULMONARY clinic."            <- 18/67 contradictions, routed on "pulmonary"
#   "She was started on lasix and her PLEURAL fluid was drained."
#   "He underwent a bronchoscopy with biopsy of the MASS."
#   "The biopsy results showed adenocarcinoma of the LUNG."
#   "...evaluated with a chest CT which showed a left lower lobe mass."
# Measured: ~70-75% of all visual contradictions in a 50-record
# sample were this class, i.e. the image verifier was mostly
# adjudicating discharge plans and procedure notes.
_CARE_NARRATIVE_PAT = re.compile(
    r"\b(discharg\w+|follow[-\s]?up|appointment|clinic|outpatient|"
    r"referred|pcp|started\s+on|weaned|drained|tapped|underwent|"
    r"admitted\s+(?:to|for)|"
    r"bronchoscopy|biops\w+|thoracentesis|prescribed|"
    r"treated\s+with|cytology|patholog\w+|culture)\b",
    re.IGNORECASE,
)
# A finding attributed to a DIFFERENT study is not evidence about
# this chest radiograph.
_OTHER_MODALITY_PAT = re.compile(
    r"\b(ct|cta|ctu|mri|mr|ultrasound|us|echo|echocardiogram|"
    r"pet|ekg|ecg|angiogram|endoscopy)\b",
    re.IGNORECASE,
)
# ...unless the claim explicitly names THIS study, in which case a
# narrative verb is fine ("A chest X-ray was obtained which showed
# no evidence of pneumonia." is a legitimate image claim).
_EXPLICIT_CXR_PAT = re.compile(
    r"\b(chest\s+x-?ray|cxr|chest\s+film|chest\s+radiograph|"
    r"radiograph|plain\s+film)\b",
    re.IGNORECASE,
)

def _is_care_narrative(claim: str) -> bool:
    if _EXPLICIT_CXR_PAT.search(claim):
        return False        # explicitly about this CXR -> keep
    return bool(_CARE_NARRATIVE_PAT.search(claim)
                or _OTHER_MODALITY_PAT.search(claim))

def _unanswerable_from_single_cxr(claim: str) -> bool:
    return bool(_HISTORY_PAT.search(claim)
                or _TEMPORAL_PAT.search(claim)
                or _is_care_narrative(claim))

# Non-claim junk to skip
SKIP_PAT = re.compile(r"^\s*(#+\s|##|\*|\-|\d+\.)\s*")
# Boilerplate claims that add no clinical signal — auto-supported when
# they match common discharge phrases (they're the SAME on almost
# every record and always trivially true from the note).
BOILERPLATE = re.compile(
    r"^\s*(the\s+)?patient\s+(was\s+)?(tolerated\s+|discharged\s+home|"
    r"continued\s+on\s+(their|his|her)?\s*home|monitored|"
    r"seen\s+by|transferred\s+to|admitted)\b|"
    r"^\s*follow\s*up\b|"
    r"^\s*(will|please)\s+(follow|continue|monitor)\b",
    re.IGNORECASE,
)

def _is_image_claim(c: str) -> bool:
    """Is THIS claim an assertion about the chest radiograph?

    Deliberately claim-level, not section-level. LLaVA-Med writes
    whole clinical narratives under its own "## Radiology Findings"
    header -- verified on 10669695-DS-20, where that section holds
    "She was diuresed with IV lasix." and "She was discharged home
    on hospital day 3." Trusting the header fed radiology-report
    sentences to medication/discharge claims as evidence and cost
    34 previously-correct refutations.

    Same predicate gates BOTH report-first retrieval and the visual
    verifier, so the two can never disagree about what an image
    claim is."""
    if not (IMG_KWS.search(c) or HEART_ENLARGED_PAT.search(c)):
        return False
    return not (FOLEY_ONLY_PAT.search(c)
                or PERIPHERAL_EDEMA_ONLY_PAT.search(c)
                or AORTIC_VALVE_ONLY_PAT.search(c)
                or _is_nonchest_generic_term(c)
                or _unanswerable_from_single_cxr(c))


# ============================================================ Evidence retrieval
_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Punctuation-stripping tokenizer.

    The previous `text.lower().split()` left punctuation attached, so the
    claim "...a prescription for curcumin." produced the token "curcumin."
    which never matched the note's "Curcumin *NF* (turmeric...)" -> "curcumin".
    Measured on the full 1000-record FT-multimodal run: 47% of NEI claims had
    supporting evidence sitting in the corpus that retrieval never returned.
    """
    return _WORD_RE.findall(text.lower())


def _query_terms(text: str) -> list[str]:
    """Query-side terms: drop stopwords so one decisive rare term is not
    outvoted by several common ones. "He was discharged with a prescription
    for curcumin." carries seven common tokens and exactly one that
    identifies the evidence; without this the long generic sentences win."""
    return [w for w in _tokenize(text) if len(w) > 2 and w not in _STOPWORDS]


class BM25Retriever:
    """Okapi BM25 over a corpus of sentences.

    Implemented in pure python so there is no hard dependency. The previous
    version tried `rank_bm25` and, when absent, silently fell back to ranking
    by raw count of shared tokens -- no IDF, no length normalisation, no
    stopword handling. `rank_bm25` is NOT installed in this venv, so every
    verifier run to date used that degenerate scorer.
    """

    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self._corpus = corpus
        self._k1, self._b = k1, b
        self._docs   = [_tokenize(c) for c in corpus]
        self._N      = len(self._docs) or 1
        self._avgdl  = (sum(len(d) for d in self._docs) / self._N) or 1.0
        self._df: dict[str, int] = {}
        for d in self._docs:
            for w in set(d):
                self._df[w] = self._df.get(w, 0) + 1

    def top_k(self, query: str, k: int = 3) -> list[str]:
        return [self._corpus[i] for i in self._top_k_indices(query, k)]

    def _score(self, terms, doc: list[str]) -> float:
        s = 0.0
        dl = len(doc) or 1
        for w in terms:
            df = self._df.get(w)
            if not df:
                continue
            f = doc.count(w)
            if not f:
                continue
            idf = math.log(1 + (self._N - df + 0.5) / (df + 0.5))
            s += idf * f * (self._k1 + 1) / (
                f + self._k1 * (1 - self._b + self._b * dl / self._avgdl))
        return s

    def _top_k_indices(self, query: str, k: int) -> list[int]:
        terms = set(_query_terms(query)) or set(_tokenize(query))
        if not terms:
            return list(range(min(k, self._N)))
        return sorted(range(self._N),
                      key=lambda i: -self._score(terms, self._docs[i]))[:k]


class DenseRetriever:
    """Sentence-BERT dense retriever over the same corpus of sentences.
    Uses S-PubMedBERT for medical semantic matching — catches paraphrases and
    abbreviations BM25 misses ('SOB' vs 'shortness of breath')."""

    _MODEL: object | None = None   # class-level cache; load once per process

    def __init__(self, corpus: list[str],
                 hf_id: str = "pritamdeka/S-PubMedBert-MS-MARCO"):
        self._corpus = corpus
        if DenseRetriever._MODEL is None:
            from sentence_transformers import SentenceTransformer
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            DenseRetriever._MODEL = SentenceTransformer(hf_id, device=device)
            logger.info(f"DenseRetriever loaded: {hf_id} on {device}")
        # Pre-encode the corpus once
        self._emb = DenseRetriever._MODEL.encode(
            corpus, batch_size=32, normalize_embeddings=True, show_progress_bar=False,
        )

    def top_k(self, query: str, k: int = 3) -> list[str]:
        return [self._corpus[i] for i in self._top_k_indices(query, k)]

    def _top_k_indices(self, query: str, k: int) -> list[int]:
        import numpy as np
        q_emb = DenseRetriever._MODEL.encode(
            [query], normalize_embeddings=True, show_progress_bar=False,
        )[0]
        scores = self._emb @ q_emb
        return list(np.argsort(-scores)[:k])


class HybridRetriever:
    """Reciprocal Rank Fusion of BM25 (lexical) + DenseRetriever (semantic).
    Combines the strengths of both: BM25 for exact medical terminology,
    dense for paraphrases / abbreviations / synonyms."""

    def __init__(self, corpus: list[str], bm25=None, dense=None):
        self._corpus = corpus
        self._bm25  = bm25  or BM25Retriever(corpus)
        self._dense = dense or DenseRetriever(corpus)

    def top_k(self, query: str, k: int = 3, rrf_c: int = 60) -> list[str]:
        # Grab top-k from each; fuse by Reciprocal Rank Fusion (RRF)
        # RRF score for a doc = sum over rankers of 1 / (c + rank).
        n = max(k * 3, 10)  # over-fetch so RRF can pick up complementary hits
        bm_ranked = self._bm25._top_k_indices(query, n)
        dn_ranked = self._dense._top_k_indices(query, n)
        rrf: dict[int, float] = {}
        for r, i in enumerate(bm_ranked):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (rrf_c + r)
        for r, i in enumerate(dn_ranked):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (rrf_c + r)
        best = sorted(rrf.items(), key=lambda x: -x[1])[:k]
        return [self._corpus[i] for i, _ in best]


# Radiology-report scaffolding that is NOT an observation about the patient.
# INDICATION / TECHNIQUE / COMPARISON / the exam header state why the study was
# ordered and how it was taken.  Retrieved as evidence they produce nonsense
# refutations, because an ordering question reads to the NLI model like a
# finding:  model wrote "The lungs appear clear without evidence of pneumonia"
# and was REFUTED by the report's own indication line "Evaluate for evidence of
# pneumonia."  FINDINGS: / IMPRESSION: lines are real observations and are kept
# (note the prefix test below is deliberately anchored, so
# "FINDINGS: ...hyperexpanded lungs..." survives).
_REPORT_BOILERPLATE_PAT = re.compile(
    r"^\s*(final report\b|examination\s*:|indication\s*:|technique\s*:|"
    r"comparison\s*:|history\s*:|wet read\b|provisional findings\b|"
    r"reason for (exam|study)\b)",
    re.IGNORECASE,
)
# Imperative/interrogative indication phrasing that survives sentence-splitting
# without its "INDICATION:" prefix ("Evaluate for evidence of pneumonia.").
_INDICATION_PHRASE_PAT = re.compile(
    r"^\s*(please\s+)?(evaluate|assess|eval|rule out|r/o|correlate|exclude)\b",
    re.IGNORECASE,
)


def is_report_boilerplate(sent: str) -> bool:
    return bool(_REPORT_BOILERPLATE_PAT.match(sent)
                or _INDICATION_PHRASE_PAT.match(sent))


def split_sentences_filtered(text: str) -> list[str]:
    """Sentence-split and drop radiology-report scaffolding.

    Whitespace is collapsed because raw MIMIC reports wrap mid-sentence, so
    a premise reaches the NLI model as "No remnant scarring or\n pleural
    effusions." The embedded newline is ragged input for the tokenizer on
    exactly the sentences that decide a verdict."""
    return [" ".join(s.split()) for s in re.split(r"(?<=[.!?])\s+", text)
            if s.strip() and not is_report_boilerplate(s.strip())]


def sentence_corpus(note: str, report: str) -> list[str]:
    sents = []
    for src in (note, report):
        sents += split_sentences_filtered(src)
    return sents


# ============================================================ Evidence relevance gate
# CRAG-style lightweight relevance score (mirrors 07_kg_retrieval.py's
# grade_relevance() -- same heuristic-with-threshold pattern, applied to
# claim/evidence text instead of KG-fact/section-name).  Root cause this
# guards against: BM25/hybrid retrieval can return a syntactically-plausible
# top-8 even when the note never mentions the claim's topic at all (verified
# empirically -- "extubated ... PACU ... transferred to the floor" against a
# note containing zero occurrences of "PACU"/"extubat"/"floor"), and NLI then
# over-commits to CONTRADICTION on an unrelated premise instead of NEUTRAL.
# Calibrated against real pairs: genuinely irrelevant evidence scored
# 0.0-0.14, a loose paraphrase scored 0.25, exact/near-exact matches scored
# 1.0 -- 0.2 separates the two clusters.
_STOPWORDS = frozenset("""the a an is was were are of to in on and or with for at by this
that it as from be been no not there his her their you your yours had has have will
can may might shall should would could left right
she he him they them we us i me our its who whom patient""".split())
# Verified bug: "she" wasn't in the original list, so two unrelated clinical
# note sentences sharing only the pronoun "she" scored 0.2 relevance --
# exactly at threshold -- letting a spurious CONTRADICTION through the gate
# on a claim ("transferred to the PACU") whose actual evidence sentences
# (about appendicitis admission, incision care, nausea/zofran) had nothing
# to do with it. Pronouns and "patient" carry no topical content and must
# not count toward relevance overlap.
_RELEVANCE_THRESHOLD = 0.2


def _singular(w: str) -> str:
    """Crude but sufficient plural fold. Without it "effusions" does not match
    "effusion" and the relevance gate rejects the one report sentence that
    actually settles the claim -- measured on 17210225-DS-3, where the report
    says "No remnant scarring or pleural effusions." and the model claimed
    "a large right pleural effusion": relevance scored 0.125, below the 0.2
    gate, so a flat hallucination fell through to NEI instead of REFUTED."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _content_words(text: str) -> set[str]:
    return {_singular(w) for w in re.findall(r"[a-z]+", text.lower())
            if len(w) > 2 and w not in _STOPWORDS}


def evidence_relevance(claim: str, evidence: str) -> float:
    """Fraction of the claim's content words also present in the evidence
    sentence. 0 when the claim has no content words or shares none with
    the evidence -- i.e. the evidence is very likely about something else."""
    c_words = _content_words(claim)
    if not c_words:
        return 0.0
    e_words = _content_words(evidence)
    return len(c_words & e_words) / len(c_words)


# ---------------------------------------------------------- anatomy matching
# A claim about one thoracic structure cannot be contradicted by a finding
# about a DIFFERENT structure.  Same principle as the laterality check in
# kg_contradicts(), widened from side to structure, and consistent with the
# sentence-level radiology-verification literature, which requires cited
# evidence to name the same anatomy as the claim before it can ground it.
#
# Measured need: report-first retrieval (correctly) surfaces same-topic
# report sentences, which then clear the relevance gate on shared anatomy
# vocabulary -- and the NLI model labels compatible pairs as CONTRADICTION:
#   "The mediastinum is unremarkable."  vs "The lungs are now unremarkable."
#   "The heart size is within normal limits." vs "Linear opacities ... right
#    middle lobe likely reflect atelectasis."
# Both are compatible statements about different structures.  A same-anatomy
# pair such as "The lungs appear clear." vs "...hyperexpanded lungs..." is a
# real contradiction and is deliberately still allowed through.
_ANATOMY_GROUPS = {
    "lung":        re.compile(r"\b(lungs?|pulmonary|lobe|lobes|parenchyma|"
                              r"airspace|alveolar|bronchial|bronchovascular)\b", re.I),
    "pleura":      re.compile(r"\b(pleura|pleural|effusions?|pneumothorax|"
                              r"costophrenic|hemothorax)\b", re.I),
    "heart":       re.compile(r"\b(heart|cardiac|cardiomegaly|ventricle|ventricular|"
                              r"atri\w+|cardiac silhouette)\b", re.I),
    # "cardiomediastin*" needs its own alternative -- \bmediastin\w* cannot match
    # inside "cardiomediastinal" (no word boundary after "cardio").
    "mediastinum": re.compile(r"\b(mediastin\w*|cardiomediastin\w*|hilar|hilum|"
                              r"hila|aorta|aortic|trachea|tracheal|carina)\b", re.I),
    "bone":        re.compile(r"\b(ribs?|clavicles?|spine|spinal|vertebra\w*|"
                              r"osseous|sternum|scapula\w*)\b", re.I),
    "diaphragm":   re.compile(r"\b(diaphragm|hemidiaphragms?|subdiaphragmatic)\b", re.I),
}


def _anatomy_set(text: str) -> set[str]:
    return {name for name, pat in _ANATOMY_GROUPS.items() if pat.search(text)}


def anatomy_compatible(claim: str, evidence: str) -> bool:
    """False only when BOTH claim and evidence name thoracic anatomy and they
    share none.  When either names no anatomy we cannot tell, so we do not
    block -- this keeps narrative claims ("He was started on lasix") and all
    non-anatomical evidence completely unaffected."""
    c_anat = _anatomy_set(claim)
    if not c_anat:
        return True
    e_anat = _anatomy_set(evidence)
    if not e_anat:
        return True
    return bool(c_anat & e_anat)


# ============================================================ Text NLI (BioBERT-MedNLI)
class TextNLI:
    """PubMedBERT fine-tuned on MNLI + MedNLI (per plan §11.414).
    Returns one of: 'entailment' / 'contradiction' / 'neutral'."""

    LABELS = ["entailment", "contradiction", "neutral"]

    def __init__(self, hf_id: str = "pritamdeka/PubMedBERT-MNLI-MedNLI"):
        # The default checkpoint is PubMedBERT fine-tuned on MNLI + MedNLI,
        # publicly redistributable.  Earlier code used `monologg/biobert_v1.1_pubmed`
        # which is base BioBERT with an UNINITIALIZED classifier head — its NLI
        # predictions were effectively random.  Do not revert.
        self._pipe = None
        try:
            from transformers import pipeline
            import torch
            # Was hardcoded to CPU (device=-1) -- with up to 8-9 individual
            # forward passes per claim (one per evidence sentence, plus a
            # concat-fallback) and ~17-20 claims per multimodal record, that
            # was the dominant verifier bottleneck, not the GPU-resident
            # visual model. Use GPU when available; same model, same
            # outputs, just faster.
            device = 0 if torch.cuda.is_available() else -1
            self._pipe = pipeline("text-classification", model=hf_id,
                                  return_all_scores=True, device=device)
            logger.info(f"TextNLI loaded: {hf_id} (device={'cuda:0' if device==0 else 'cpu'})")
        except Exception as e:
            logger.warning(f"TextNLI unavailable ({e}); claims default to NEI.", exc_info=True)

    def _label_from_scores(self, scores: list[dict]) -> str:
        top = max(scores, key=lambda d: d["score"])
        label = top["label"].lower()
        for canon in self.LABELS:
            if canon in label or label.startswith(canon[:3]):
                return canon
        return "neutral"

    def __call__(self, claim: str, evidence: str) -> str:
        if self._pipe is None:
            return "neutral"
        prompt = f"{evidence} </s> {claim}"
        try:
            scores = self._pipe(prompt[:512])
            return self._label_from_scores(scores[0])
        except Exception as e:
            logger.warning(f"TextNLI call failed ({e}); returning NEI.", exc_info=True)
        return "neutral"

    def batch(self, claim: str, evidences: list[str]) -> list[str]:
        """Same as calling __call__ once per evidence sentence, but as one
        batched pipeline call instead of N sequential ones -- the actual
        fix for the 8-9-calls-per-claim bottleneck (device alone only
        helps if the calls are batched; HF pipelines batch automatically
        when given a list)."""
        if self._pipe is None or not evidences:
            return ["neutral"] * len(evidences)
        prompts = [f"{ev} </s> {claim}"[:512] for ev in evidences]
        try:
            all_scores = self._pipe(prompts)
            return [self._label_from_scores(s) for s in all_scores]
        except Exception as e:
            logger.warning(f"TextNLI batch call failed ({e}); returning NEI for all.", exc_info=True)
            return ["neutral"] * len(evidences)


# ============================================================ ROI retrieval (CIG bboxes)
ANATOMY_ALIASES = {
    # claim-text keyword → CIG anatomy region name(s)
    "right lung":   ["right lung"],
    "left lung":    ["left lung"],
    "lung":         ["right lung", "left lung"],
    "heart":        ["cardiac silhouette"],
    "cardiac":      ["cardiac silhouette"],
    "mediastinum":  ["mediastinum"],
    "pleural":      ["right pleural", "left pleural"],
    "diaphragm":    ["right hemidiaphragm", "left hemidiaphragm"],
    "rib":          ["right ribs", "left ribs"],
    "trachea":      ["trachea"],
    "spine":        ["spine"],
}


class ROIRetriever:
    """Per §11.353 image-evidence retrieval: given a claim and dicom_id, return
    the cropped CXR region most relevant to the claim using Chest ImaGenome's
    scene-graph bboxes.  Falls back to the whole image when CIG is absent or
    no anatomy keyword matches.

    NOTE: scene-graph files are keyed on dicom_id (the CXR JPG filename stem),
    NOT MIMIC study_id.  Callers must pass `Path(cxr_image_path).stem`.
    """

    # Resolved absolute default — points at Third/Data/chest-imagenome/
    # regardless of where the script is invoked from.  Mirrors the fix in
    # 07_kg_retrieval.py::KGRetriever._DEFAULT_CIG_DIR.
    _DEFAULT_CIG_DIR = (Path(__file__).resolve().parent.parent
                        / "Data" / "chest-imagenome")

    def __init__(self, base_dir: Path | None = None):
        self.base_dir = Path(base_dir) if base_dir else self._DEFAULT_CIG_DIR
        self._available = (self.base_dir / "silver_dataset" / "scene_graph").exists()
        if not self._available:
            logger.warning(
                f"ROIRetriever: Chest ImaGenome scene graphs not at "
                f"{self.base_dir} — falling back to whole image for every claim.")

    def _bboxes(self, dicom_id: str) -> dict[str, tuple[int, int, int, int]]:
        """Read one scene-graph JSON and return {anatomy_name: (x1,y1,x2,y2)}."""
        if not self._available:
            return {}
        sg = self.base_dir / "silver_dataset" / "scene_graph" / f"{dicom_id}_SceneGraph.json"
        if not sg.exists():
            return {}
        try:
            data = json.loads(sg.read_text())
        except Exception as e:
            logger.warning(f"ROIRetriever: bad scene-graph {sg}: {e}", exc_info=True)
            return {}
        out: dict[str, tuple[int, int, int, int]] = {}
        for obj in data.get("objects", []):
            name = obj.get("name", "").lower().strip()
            bb   = obj.get("original_x1"), obj.get("original_y1"), \
                   obj.get("original_x2"), obj.get("original_y2")
            if name and all(v is not None for v in bb):
                out[name] = tuple(int(v) for v in bb)
        return out

    def crop_for_claim(self, claim: str, dicom_id: str, image):
        """Return the PIL crop best matching the claim's anatomy keyword.
        Whole image when no match.  Image is a PIL.Image.

        Guards against invalid Chest ImaGenome bounding boxes (some scene
        graphs have degenerate or inverted coordinates — silently fall back
        to the whole image if the box has zero area after clamping)."""
        if image is None or not self._available:
            return image
        bboxes = self._bboxes(str(dicom_id))
        if not bboxes:
            return image
        claim_l = claim.lower()
        w, h = image.size
        pad = 16
        for kw, regions in ANATOMY_ALIASES.items():
            if kw in claim_l:
                for region in regions:
                    if region not in bboxes:
                        continue
                    x1, y1, x2, y2 = bboxes[region]
                    # Normalise inverted boxes so left <= right, top <= bottom
                    if x1 > x2: x1, x2 = x2, x1
                    if y1 > y2: y1, y2 = y2, y1
                    # Apply padding + clamp to image bounds
                    l = max(0, x1 - pad)
                    t = max(0, y1 - pad)
                    r = min(w, x2 + pad)
                    b = min(h, y2 + pad)
                    # Reject degenerate boxes; fall back to whole image
                    if r <= l or b <= t:
                        continue
                    return image.crop((l, t, r, b))
        return image


# ============================================================ Multimodal model handle
_INST_LEAK_RE = re.compile(r'^(?:\[/INST\]|/INST\]|INST\]|NST\]|ST\]|T\]|\])\s*')


def _strip_inst_leak(text: str) -> str:
    return _INST_LEAK_RE.sub('', text, count=1)


# CheXagent's " USER: <s>...ASSISTANT: <s>" prompt format can leak a
# fragment of the ASSISTANT: boundary onto the decoded text on long RAFT
# prompts, mirroring code_chexagent/08_generate_chexagent.py's own
# _strip_assistant_leak (same regex).
_ASSISTANT_LEAK_RE = re.compile(r'^(?:ASSISTANT:\s*<s>|ASSISTANT:|SISTANT:|ISTANT:|STANT:|TANT:|ANT:|NT:|T:)\s*')


def _strip_assistant_leak(text: str) -> str:
    return _ASSISTANT_LEAK_RE.sub('', text, count=1)


class MMHandle:
    """One shared multimodal model load — used both for visual verification
    AND re-grounding generation. Dispatches on spec.family: native HF models
    (Gemma, Qwen3-VL) load via AutoModelForImageTextToText + apply_chat_
    template; LLaVA-Med's custom llava_mistral architecture needs the llava
    library's own loading path + tokenizer_image_token, mirroring
    code_llava/08_generate_llava.py; CheXagent's custom
    CheXagentForConditionalGeneration architecture (trust_remote_code, Q-
    Former) is NOT recognized by AutoModelForImageTextToText at all
    (confirmed 2026-07-21: raises ValueError "Unrecognized configuration
    class ... for this kind of AutoModel") -- before this fix it silently
    fell through to _load_native(), failed, and disabled visual
    verification entirely for every CheXagent verifier run to date
    (confirmed: all 4 configs' smoke tests showed visual_enabled: false).
    Loads in 4-bit NF4."""

    def __init__(self, spec: ModelSpec, enabled: bool = True):
        self.spec      = spec
        self.enabled   = enabled
        self.is_llava  = (spec.family == "Mistral/LLaVA")
        self.is_chexagent = (spec.family == "LLaMA + CXR encoder")
        self._proc     = None
        self._model    = None
        self._tokenizer = None
        self._image_processor = None
        if not enabled:
            return
        try:
            if self.is_llava:
                self._load_llava(spec)
            elif self.is_chexagent:
                self._load_chexagent(spec)
            else:
                self._load_native(spec)
            logger.info(f"MMHandle loaded: {spec.hf_id}")
        except Exception as e:
            logger.warning(f"MMHandle unavailable ({e}); skipping all model use.",
                          exc_info=True)   # full traceback -> verifier_debug.log
            self.enabled = False

    def _load_native(self, spec: ModelSpec):
        import torch
        from transformers import (AutoProcessor,
                                  AutoModelForImageTextToText,
                                  BitsAndBytesConfig)
        bnb = BitsAndBytesConfig(load_in_4bit=True,
                                 bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        self._proc  = AutoProcessor.from_pretrained(spec.hf_id,
                                                    trust_remote_code=True)
        self._model = AutoModelForImageTextToText.from_pretrained(
            spec.hf_id, quantization_config=bnb,
            torch_dtype=torch.bfloat16, device_map={"": 0},
            trust_remote_code=True)
        self._model.eval()

    def _load_llava(self, spec: ModelSpec):
        import torch
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  CLIPImageProcessor, BitsAndBytesConfig)
        from llava.model.language_model.llava_mistral import LlavaMistralForCausalLM as _LLMC
        self._tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, use_fast=False)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.unk_token
        self._image_processor = CLIPImageProcessor.from_pretrained(
            "openai/clip-vit-large-patch14-336")
        # NO 4-bit quantization for LLaVA-Med. This mirrors the validated
        # generation path exactly: 08_generate_llava.py takes quant_4bit=not
        # args.no_4bit, and EVERY validated LLaVA run in this project has
        # no_4bit=True in its manifest -- i.e. all 1000-record generations ran
        # in plain bf16.
        #
        # 4-bit NF4 via bitsandbytes is broken for this model on the AMD ROCm stack
        # stack. It does not raise here; it silently produces degenerate
        # logits so generate() emits EOS after ONE token -- every visual
        # verifier call returned a bare 'The'/'This', matching neither YES_PAT
        # nor NO_PAT, so every claim scored "neutral" (confirmed 2026-08-07).
        # The same bitsandbytes/ROCm failure crashed 10c_gradcam_overlay.py
        # outright, which is why that script also gained a --no-4bit default.
        # 7B in bf16 is ~14 GB -- comfortable on a 64 GB MI250X GCD.
        self._model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, torch_dtype=torch.bfloat16, device_map="auto")
        self._model.get_vision_tower().load_model()
        _vt_dev = next(self._model.parameters()).device
        self._model.get_vision_tower().to(_vt_dev)
        # ROOT CAUSE FIX (see code_llava/08_generate_llava.py): stale
        # tokenizer_model_max_length=2048 silently truncates the merged
        # image+text embeddings, cutting off the instruction tail on any
        # non-trivial prompt. Real architecture supports 32768.
        self._model.config.tokenizer_model_max_length = None
        # transformers >= 4.38 passes cache_position= to model(**inputs) during
        # generate(). LLaVA's generate() override calls
        # super().generate(inputs_embeds=...) which eventually calls self(...)
        # on LlavaMistralForCausalLM directly, bypassing any instance-level
        # patch -- must patch the CLASS. Mirrors the identical patch in
        # code_llava/08_generate_llava.py (and the CheXagent one in
        # _load_chexagent below, which was ported while this one was missed).
        #
        # WITHOUT THIS PATCH generation silently halts after ONE token: every
        # visual-verifier call returned a bare 'The' / 'This', which matched
        # neither YES_PAT nor NO_PAT, so every claim scored "neutral".
        # Confirmed 2026-08-07 -- this is why LLaVA-Med visual verification
        # contributed NOTHING to any verifier run in this project's history,
        # despite summaries reporting visual_enabled: true.
        if not getattr(_LLMC, "_cache_pos_patched", False):
            import functools
            _orig_cls_fwd = _LLMC.forward
            # functools.wraps is REQUIRED, not cosmetic. transformers'
            # generate() decides whether to auto-build an attention_mask via
            #   accepts_attention_mask = "attention_mask" in
            #       inspect.signature(self.forward).parameters
            # A bare (self, *args, **kwargs) wrapper hides the real signature,
            # so transformers skips creating the mask, LLaVA's generate()
            # forwards attention_mask=None, and step 2 dies in
            # _update_model_kwargs_for_generation with
            #   AttributeError: 'NoneType' object has no attribute 'new_ones'
            # wraps() sets __wrapped__, which inspect.signature follows, so the
            # original signature stays visible. (08_generate_llava.py dodged
            # this because a PEFT wrapper sits on top of the patched class.)
            @functools.wraps(_orig_cls_fwd)
            def _cls_fwd_no_cache_pos(self, *args, **kwargs):
                kwargs.pop("cache_position", None)
                return _orig_cls_fwd(self, *args, **kwargs)
            _LLMC.forward = _cls_fwd_no_cache_pos
            _LLMC._cache_pos_patched = True
            logger.info("Patched LlavaMistralForCausalLM.forward to drop cache_position")
        self._model.eval()

    def _load_chexagent(self, spec: ModelSpec):
        """CheXagentForConditionalGeneration is a custom trust_remote_code
        architecture (BLIP-2-style Q-Former) -- AutoModelForImageTextToText
        does not recognize CheXagentConfig at all (confirmed via direct
        load attempt, 2026-07-21). Must use AutoModelForCausalLM +
        trust_remote_code, matching the validated pattern in
        code_chexagent/08_generate_chexagent.py's load_model_and_processor."""
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig
        processor = AutoProcessor.from_pretrained(spec.hf_id, trust_remote_code=True)
        self._tokenizer = processor.tokenizer
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.unk_token
        self._image_processor = processor.image_processor
        bnb = BitsAndBytesConfig(load_in_4bit=True,
                                 bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        # attn_implementation="eager" required: CheXagent's custom modeling
        # code does not implement SDPA attention hooks (confirmed in
        # 08_generate_chexagent.py -- ValueError at model load otherwise).
        self._model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, quantization_config=bnb,
            torch_dtype=torch.bfloat16, device_map={"": 0},
            trust_remote_code=True, attn_implementation="eager")
        # transformers >= 4.38 passes cache_position= to model(**inputs)
        # during generate(); CheXagent's forward() doesn't accept it. Patch
        # the CLASS (trust_remote_code registers it dynamically under
        # transformers_modules.*, not a fixed importable module).
        _CAC = type(self._model)
        if not getattr(_CAC, "_cache_pos_patched", False):
            import functools
            _orig_cls_fwd = _CAC.forward
            # functools.wraps preserves the real signature so transformers'
            # inspect.signature(self.forward) check still sees attention_mask
            # (see the detailed note on the same patch in _load_llava). This
            # path already passes an explicit attention_mask, so the flaw was
            # masked here -- kept consistent so it cannot resurface.
            @functools.wraps(_orig_cls_fwd)
            def _cls_fwd_no_cache_pos(self, *args, **kwargs):
                kwargs.pop("cache_position", None)
                return _orig_cls_fwd(self, *args, **kwargs)
            _CAC.forward = _cls_fwd_no_cache_pos
            _CAC._cache_pos_patched = True
        self._model.eval()

    def _generate_chexagent(self, prompt_text: str, image, max_new_tokens: int) -> str:
        """CheXagent path: ' USER: <s>{text} ASSISTANT: <s>' prompt, no image
        placeholder token -- pixel_values carries the image separately and
        the model's forward() prepends Q-Former query embeddings internally.
        Mirrors code_chexagent/08_generate_chexagent.py's generate_one().
        If image is None, runs text-only (no pixel_values)."""
        import torch
        device = next(self._model.parameters()).device
        prompt = f" USER: <s>{prompt_text} ASSISTANT: <s>"
        input_ids = self._tokenizer(
            prompt, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(device)
        attention_mask = torch.ones_like(input_ids)
        gen_kwargs = dict(
            input_ids=input_ids, attention_mask=attention_mask,
            max_new_tokens=max_new_tokens, do_sample=False)
        if image is not None:
            # CheXagentForConditionalGeneration.forward() expects pixel_values
            # shaped [batch, num_images, C, H, W] (5D) -- add the num_images=1
            # axis explicitly (confirmed via 08_generate_chexagent.py).
            pixel_values = self._image_processor(
                image, return_tensors="pt")["pixel_values"].unsqueeze(1)
            gen_kwargs["pixel_values"] = pixel_values.to(
                device=device, dtype=torch.bfloat16)
        with torch.inference_mode():
            out_ids = self._model.generate(**gen_kwargs)
        text = self._tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
        return _strip_assistant_leak(text)

    def _generate(self, messages: list[dict], max_new_tokens: int) -> str:
        """MedGemma path: `messages` is an apply_chat_template-style list with
        {"role", "content": [{"type": "image"/"text", ...}]} blocks."""
        import torch
        inputs = self._proc.apply_chat_template(
            messages, add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt")
        inputs = {k: (v.to(self._model.device) if hasattr(v, "to") else v)
                  for k, v in inputs.items()}
        with torch.inference_mode():
            out_ids = self._model.generate(**inputs,
                                           max_new_tokens=max_new_tokens,
                                           do_sample=False)
        prompt_len = inputs["input_ids"].shape[-1]
        return self._proc.decode(out_ids[0, prompt_len:],
                                 skip_special_tokens=True).strip()

    def _generate_llava(self, prompt_text: str, image, max_new_tokens: int) -> str:
        """LLaVA-Med path: hand-built [INST] <image>\\n{text} [/INST] prompt +
        tokenizer_image_token, mirroring code_llava/08_generate_llava.py.
        If image is None, runs text-only (no <image> token in the prompt)."""
        import torch
        from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
        from llava.mm_utils import tokenizer_image_token
        device = next(self._model.parameters()).device
        if image is not None:
            prompt = f"[INST] {DEFAULT_IMAGE_TOKEN}\n{prompt_text} [/INST]"
            input_ids = tokenizer_image_token(
                prompt, self._tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            ).unsqueeze(0).to(device)
            images = self._image_processor(
                image, return_tensors="pt")["pixel_values"].to(
                    device=device, dtype=torch.bfloat16)
        else:
            prompt = f"[INST] {prompt_text} [/INST]"
            input_ids = self._tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            images = None
        # Pass attention_mask explicitly rather than relying on transformers to
        # infer one (see the functools.wraps note in _load_llava). LLaVA's
        # prepare_inputs_labels_for_multimodal expands this mask alongside the
        # <image> placeholder -> 576 vision tokens, so a plain ones_like over
        # the pre-expansion input_ids is the correct input. Mirrors the
        # explicit attention_mask already used on the CheXagent path.
        attention_mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            out_ids = self._model.generate(
                input_ids, images=images,  # positional 'inputs' + images kwarg
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens, do_sample=False)
        text = self._tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
        return _strip_inst_leak(text)


# ============================================================ Visual verifier (VQA)
class VisualVerifier:
    """Wraps MMHandle to ask YES/NO/UNCERTAIN over a (claim, image-or-ROI).

    The prompt constrains the reply to YES / NO / UNCERTAIN, so the verdict is
    the LEADING token.  These are anchored with ^ for that reason.

    Previously both patterns were unanchored `search()`, and NO_PAT was tested
    first -- so any reply merely CONTAINING "no" was read as a contradiction,
    including the model agreeing with a negated claim:
        "Yes, there is no pneumothorax."   -> contradiction   (wrong)
        "YES. No pleural effusion is seen." -> contradiction   (wrong)
    This is why the visual verifier contradicted 28.0% of negated claims but
    only 2.2% of positive ones (13x) -- it was mostly a parsing artifact, not
    a disagreement with the image.  Order matters: longer alternatives first,
    so "not supported" is not shadowed by "no".
    """

    YES_PAT = re.compile(r"^\W*(yes|supported|consistent)\b", re.I)
    NO_PAT  = re.compile(r"^\W*(not supported|no|contradict\w*|inconsistent)\b", re.I)

    # ---- prose fallback (model-specific; see _ask) -----------------------
    # MedGemma obeys "Answer YES/NO/UNCERTAIN" and is handled by the anchored
    # patterns above. LLaVA-Med IGNORES that instruction and replies in prose:
    #     "The chest X-ray shows a pneumothorax."                    -> YES
    #     "The chest X-ray does not show any focal opacity..."       -> NO
    # Under the anchored parser both scored "unclear" -> neutral, i.e. the
    # visual verifier contributed nothing for LLaVA-Med even once generation
    # was working (confirmed 2026-08-07).
    #
    # ORDER IS LOAD-BEARING: negation is tested first, because "does not
    # show" also contains the affirmative token "show".
    #
    # Safe here specifically BECAUSE of the inverted-question strategy: we ask
    # "Does this chest X-ray show {concept}?" with the concept stated
    # POSITIVELY, so a "no"/"not" in the reply is the model's own assertion
    # rather than an echo of a negated claim. That echo is exactly what made
    # the original unanchored parser wrong ("Yes, there is no pneumothorax"),
    # and negated claims never reach the generic path -- _negated_concept()
    # and _implicit_neg_structure() intercept them first.
    _PROSE_NEG = re.compile(
        r"\b(?:does\s+not|doesn'?t|do\s+not|did\s+not|is\s+not|are\s+not|"
        r"was\s+not|were\s+not|there\s+is\s+no|there\s+are\s+no|no\s+evidence|"
        r"without|negative\s+for|free\s+of|absence\s+of|rules?\s+out)\b",
        re.IGNORECASE)
    _PROSE_POS = re.compile(
        r"\b(?:shows?|demonstrates?|reveals?|displays?|indicates?|"
        r"is\s+present|are\s+present|consistent\s+with|compatible\s+with|"
        r"suggestive\s+of|there\s+is|there\s+are)\b",
        re.IGNORECASE)
    # LLaVA-Med commonly hedges with "does not provide enough information to
    # support or refute ..." -- an honest UNCERTAIN, not a negative answer.
    # _PROSE_NEG's "does not" matched this every time (measured 2026-08-10:
    # 5 of 8 sampled default-path answers were this exact hedge, all
    # misparsed as "no" -> contradiction). Must be checked BEFORE _PROSE_NEG.
    _PROSE_UNCERTAIN = re.compile(
        r"\b(?:not\s+(?:provide\s+)?(?:enough|sufficient)\s+information|"
        r"insufficient\s+information|"
        r"cannot\s+(?:be\s+)?(?:determine[d]?|confirm(?:ed)?|assess(?:ed)?)|"
        r"unable\s+to\s+(?:determine|confirm|assess)|"
        r"not\s+possible\s+to\s+(?:determine|confirm|assess))\b",
        re.IGNORECASE)

    # Negated finding claim -> the concept being denied.
    # Measured problem: asking "Is this claim supported? Claim: There is no
    # pneumothorax." made MedGemma answer "No" on 33.3% of NEGATED claims but
    # only 2.5% of positive ones (13x).  Verified NOT a parsing artifact --
    # anchoring the parser changed 0 of 765 verdicts.  The question itself is
    # ambiguous: "No" can mean "no pneumothorax" (agreeing) or "not supported"
    # (disagreeing), and the model cannot signal which.  So for negated claims
    # we ask the POSITIVE question and invert, which removes the double
    # negative regardless of what was causing it.
    NEG_CONCEPT_PAT = re.compile(
        r"^\s*(?:there\s+(?:is|are|was|were)\s+)?no\s+"
        r"(?:evidence\s+of\s+|significant\s+|acute\s+|focal\s+)*"
        r"(?P<concept>[a-z][a-z\s/-]{2,45}?)"
        r"(?:\s+(?:is|are|was|were)\s+"
        r"(?:seen|noted|identified|present|detected|visualized|appreciated))?"
        r"\s*\.?\s*$",
        re.IGNORECASE,
    )

    # IMPLICIT negation: "<structure> is/are clear|unremarkable|normal" asserts
    # the ABSENCE of findings just as much as "no X" does, and hits the same VQA
    # ambiguity.  Verified case: 11539507-DS-19 "The lungs appear clear." stayed
    # REFUTED even though the radiology report's own FINDINGS section says
    # "The lungs appear clear." -- a radiologist's read of that exact image.
    IMPLICIT_NEG_PAT = re.compile(
        r"^\s*(?:otherwise[,\s]+)?(?:the\s+)?"
        r"(?P<structure>[a-z][a-z\s]{2,30}?)"
        r"\s+(?:is|are|appears?|remains?)\s+"
        r"(?:well\s+inflated\s+and\s+|grossly\s+|essentially\s+|otherwise\s+)*"
        r"(?:clear|unremarkable|normal|within\s+normal\s+limits)\s*\.?\s*$",
        re.IGNORECASE,
    )

    # What "clear" / "unremarkable" actually denies, per anatomical group.
    # Deliberately narrow: asking about "any abnormality" pulls in unrelated
    # findings and inverts the verdict (see __call__).
    # Most-specific first: a claim naming both is usually about the narrower
    # structure ("cardiomediastinal silhouette" -> ask about the heart, not
    # generic mediastinal widening).
    _STRUCTURE_PRIORITY = ["lung", "pleura", "heart", "mediastinum",
                           "bone", "diaphragm"]
    _FINDINGS_FOR_STRUCTURE = {
        "lung":        "focal opacity, consolidation, or infiltrate in the lungs",
        "pleura":      "a pleural effusion or pneumothorax",
        "heart":       "an enlarged cardiac silhouette",
        "mediastinum": "mediastinal widening or a mediastinal mass",
        "bone":        "a fracture",
        "diaphragm":   "an elevated hemidiaphragm or free air below the diaphragm",
    }

    def __init__(self, mm: MMHandle):
        self.mm = mm
        self.enabled = mm.enabled

    def _implicit_neg_structure(self, claim: str) -> str | None:
        m = self.IMPLICIT_NEG_PAT.match(claim.strip())
        if not m:
            return None
        s = " ".join(m.group("structure").split()).strip(" .-/")
        # Only anatomy we can actually ask a chest radiograph about.
        return s if s and _anatomy_set(s) else None

    def _negated_concept(self, claim: str) -> str | None:
        m = self.NEG_CONCEPT_PAT.match(claim.strip())
        if not m:
            return None
        concept = m.group("concept")
        # Drop any trailing predicate the fixed verb list above didn't catch:
        # "No focal opacity is concerning for infection." would otherwise ask
        # "Does this chest X-ray show opacity is concerning for infection?".
        concept = re.sub(r"\s+(?:is|are|was|were)\b.*$", "", concept,
                         flags=re.IGNORECASE)
        concept = " ".join(concept.split()).strip(" .-/")
        return concept or None

    def _ask(self, question: str, image) -> str:
        """One YES/NO/UNCERTAIN VQA call. Returns 'yes'/'no'/'unclear'.
        Dispatches on model family (LLaVA/CheXagent need a hand-built
        prompt_text; the native path takes apply_chat_template messages),
        mirroring the model-specific paths already in _generate_llava /
        _generate_chexagent / _generate."""
        system_text = "You are a radiology verifier. Answer YES/NO/UNCERTAIN only."
        # 8 tokens was too short to let a hedging answer ("...does not
        # provide enough information...") finish before truncation, which
        # fed _PROSE_UNCERTAIN a clipped string missing "information" and
        # left it to fall through to the "does not" -> "no" misparse anyway.
        try:
            if self.mm.is_llava:
                prompt_text = system_text + "\n\n" + question
                ans = self.mm._generate_llava(prompt_text, image, max_new_tokens=20)
            elif self.mm.is_chexagent:
                prompt_text = system_text + "\n\n" + question
                ans = self.mm._generate_chexagent(prompt_text, image, max_new_tokens=20)
            else:
                msgs = [
                    {"role": "system",
                     "content": [{"type": "text", "text": system_text}]},
                    {"role": "user",
                     "content": [
                         {"type": "image", "image": image},
                         {"type": "text",  "text": question}]},
                ]
                ans = self.mm._generate(msgs, max_new_tokens=20)
            ans = (ans or "").strip()
        except Exception as e:
            logger.warning(f"VisualVerifier call failed ({e}); returning NEI.", exc_info=True)
            return "unclear"
        # Compliant models (MedGemma) answer with a leading YES/NO -- keep the
        # anchored parse first so their validated behaviour is unchanged.
        if self.YES_PAT.match(ans): return "yes"
        if self.NO_PAT.match(ans):  return "no"
        # Hedging/refusal-to-answer ("does not provide enough information to
        # support or refute...") must be caught BEFORE _PROSE_NEG, which would
        # otherwise match "does not" and misparse an honest UNCERTAIN as "no".
        if self._PROSE_UNCERTAIN.search(ans):
            return "unclear"
        # Non-compliant models (LLaVA-Med) answer in prose. Checking NEG
        # unconditionally first (regardless of where either cue appears)
        # meant a normal, ACCURATE answer like "shows clear lungs without
        # pneumothorax" was parsed as "no" purely because "without" is
        # ordinary radiology phrasing for an absent finding, not because the
        # model meant "no" -- measured impact: LLaVA's image-relevant-claim
        # contradiction rate was 73.1% vs 11.8-22.9% for the other 3 models
        # (2026-08-09), i.e. this path was firing on the large majority of
        # LLaVA's visual-verifier calls. Whichever cue appears EARLIEST in
        # the text now wins -- a much better proxy for what the answer
        # actually asserts than "which pattern happens to be checked first".
        neg_m = self._PROSE_NEG.search(ans)
        pos_m = self._PROSE_POS.search(ans)
        if neg_m and pos_m:
            return "no" if neg_m.start() < pos_m.start() else "yes"
        if neg_m: return "no"
        if pos_m: return "yes"
        return "unclear"

    def __call__(self, claim: str, image) -> str:
        """Return 'entailment' / 'contradiction' / 'neutral'."""
        if not self.enabled:
            return "neutral"

        structure = self._implicit_neg_structure(claim)
        if structure:
            # Same inversion, phrased for an implicit negation.
            #
            # The findings asked about MUST be the ones the claim actually
            # denies.  A first attempt asked "...any abnormality in the
            # {structure}?" and REGRESSED this category (34 -> 90 contradictions
            # on RAFT-mm, 67 -> 87 on FT-mm): almost every CXR has *some*
            # abnormality -- an effusion, atelectasis, a device, low volumes --
            # so the model answered YES and the "clear" claim was contradicted.
            # Real case 11539507-DS-19: the report's small bilateral PLEURAL
            # effusions made "any abnormality" true even though the lung
            # PARENCHYMA is clear, which is what "the lungs appear clear"
            # asserts.  Ask structure-specific findings instead.
            # Deterministic pick: _anatomy_set returns an unordered set, so
            # next(iter(...)) would choose a different question run-to-run for a
            # structure matching two groups (e.g. "cardiomediastinal silhouette"
            # matches both heart and mediastinum). Fixed priority instead.
            groups = _anatomy_set(structure)
            key = next((g for g in self._STRUCTURE_PRIORITY if g in groups), None)
            findings = self._FINDINGS_FOR_STRUCTURE.get(key, "an abnormality")
            ans = self._ask(
                f"Does this chest X-ray show {findings}? "
                "Answer YES, NO, or UNCERTAIN.", image)
            if ans == "yes": return "contradiction"
            if ans == "no":  return "entailment"
            return "neutral"

        concept = self._negated_concept(claim)
        if concept:
            # Polarity inversion: ask whether the finding IS there, then flip.
            #   "There is no pneumothorax."  ->  "Does this chest X-ray show
            #    pneumothorax?"
            #   YES (finding visible)  -> the "no X" claim is CONTRADICTED
            #   NO  (finding absent)   -> the "no X" claim is SUPPORTED
            ans = self._ask(
                f"Does this chest X-ray show {concept}? "
                "Answer YES, NO, or UNCERTAIN.", image)
            if ans == "yes": return "contradiction"
            if ans == "no":  return "entailment"
            return "neutral"

        ans = self._ask(
            "Is this claim supported by the chest X-ray? "
            f"Claim: {claim}\nAnswer YES, NO, or UNCERTAIN.", image)
        if ans == "yes": return "entailment"
        if ans == "no":  return "contradiction"
        return "neutral"


# ============================================================ Re-grounding loop (§11.357)
REGROUND_SYSTEM = (
    "You are a clinical writing assistant. Rewrite the Brief Hospital Course "
    "so that NONE of the rejected claims appear in any form. Use ONLY "
    "information present in the note, image, and report."
)


class Regrounder:
    """v2.md §11.357 — 'If text or image attacker exists → re-ground (≤ M=2 rounds)'.

    Given a BHC with some REFUTED claims, regenerate it with a corrective
    instruction listing the rejected claims.  Caller re-runs verification
    after each round; loop terminates when no REFUTED remain or M rounds used.
    """

    def __init__(self, mm: MMHandle):
        self.mm = mm
        self.enabled = mm.enabled

    def regenerate(self, note: str, report: str, image,
                   rejected_claims: list[str],
                   max_new_tokens: int = 512) -> str:
        if not self.enabled or not rejected_claims:
            return ""
        rejected_block = "\n".join(f"- {c}" for c in rejected_claims)
        user_text = (
            f"CLINICAL NOTE:\n{note}\n\n"
            f"PAIRED RADIOLOGY REPORT:\n{report}\n\n"
            f"REJECTED CLAIMS (do NOT include these or any rephrasing of them):\n"
            f"{rejected_block}\n\n"
            f"Rewrite the Brief Hospital Course without the rejected claims:"
        )
        try:
            if self.mm.is_llava:
                prompt_text = REGROUND_SYSTEM + "\n\n" + user_text
                return self.mm._generate_llava(prompt_text, image, max_new_tokens)
            if self.mm.is_chexagent:
                prompt_text = REGROUND_SYSTEM + "\n\n" + user_text
                return self.mm._generate_chexagent(prompt_text, image, max_new_tokens)
            msgs = [
                {"role": "system",
                 "content": [{"type": "text", "text": REGROUND_SYSTEM}]},
                {"role": "user",
                 "content": [
                     {"type": "image", "image": image},
                     {"type": "text",  "text": user_text}]},
            ]
            return self.mm._generate(msgs, max_new_tokens=max_new_tokens)
        except Exception as e:
            logger.warning(f"Regrounder failed ({e}); keeping original BHC.", exc_info=True)
            return ""


# ============================================================ KG fact-check
def _side_of(text: str) -> str | None:
    """Return 'left'/'right' if the text unambiguously refers to one side,
    else None (bilateral, unspecified, or both sides mentioned)."""
    tl = text.lower()
    has_left  = bool(re.search(r"\bleft\b", tl))
    has_right = bool(re.search(r"\bright\b", tl))
    if has_left and not has_right:
        return "left"
    if has_right and not has_left:
        return "right"
    return None


def kg_contradicts(claim: str, kg: KGRetriever, note: str, dicom_id: str) -> bool:
    """Heuristic check: if a known image finding from this CXR contradicts the
    claim (e.g. claim says 'no cardiomegaly' but CXR finding says cardiomegaly
    present), flag as contradiction.  Empty when Chest ImaGenome absent.

    `dicom_id` is the CXR JPG filename stem (scene-graph key), NOT study_id.
    """
    if len(claim) > 300:
        # A real decomposed claim is one sentence.  Anything this long is a
        # claim-decomposition failure (e.g. a whole physical-exam block
        # passed through undivided) -- matching bare words out of it against
        # KG findings is unreliable, so skip.
        return False
    findings = kg.image_extractor.extract(str(dicom_id))
    if not findings:
        return False
    claim_l = claim.lower()
    claim_side = _side_of(claim_l)
    # "no X" / "no evidence of X" claims that contradict a finding.  Stop at
    # the next verb/clause boundary so neg_concept is the actual concept
    # ("osseous abnormality"), not the whole tail of the sentence
    # ("osseous abnormality is identified") — a wider capture risks the
    # word-boundary check below colliding with unrelated trailing words.
    neg_match = re.search(
        r"no\s+(?:evidence of\s+)?([\w\s]+?)(?:\s+(?:is|was|are|were|noted|"
        r"seen|identified|present)\b|[.,;]|$)", claim_l)
    if neg_match:
        neg_concept = neg_match.group(1).strip()
        if not neg_concept:
            return False
        for f in findings:
            if f.get("polarity") != "present":
                # Scene graph says this finding is ABSENT here — that AGREES
                # with a "no X" claim, it's not a contradiction. Missing this
                # check was the dominant cause of Qwen3-VL-32B FT-multimodal's
                # outlier kg_flag rate (1441 -> 173 once fixed, 88% reduction).
                continue
            finding_l = f["finding"].lower()
            if finding_l in {"normal", "abnormal"}:
                continue
            if claim_side is not None:
                finding_side = _side_of(f.get("anatomy", ""))
                if finding_side is not None and finding_side != claim_side:
                    continue
            if re.search(rf"\b{re.escape(finding_l)}\b", neg_concept) or \
               re.search(rf"\b{re.escape(neg_concept)}\b", finding_l):
                return True
    return False


# Negation cue immediately governing a concept in the claim.  A claim that
# DENIES a finding the KG says is present is not supported by it -- it is
# contradicted.  Window-bounded so "no fever ... pleural effusion noted" in one
# long sentence is not treated as negating the effusion.
_NEG_CUE = (r"\b(no|without|free of|negative for|denies|resolved|ruled out)"
            r"\b[^.;]{0,40}?\b")
# Trailing negation/resolution cues -- _NEG_CUE only catches "no X" (cue BEFORE
# concept). "X had resolved" / "X has cleared" / "X is no longer present"
# states the SAME thing with the cue AFTER the concept, which _negates missed
# entirely. Found 2026-08-08: "She had a repeat chest x-ray which showed that
# her pneumonia had resolved." was scored as affirming pneumonia (not negating
# it), letting a laterality/region-unrelated "pneumonia: absent" KG fact count
# as a defeater against a claim that was correctly denying pneumonia.
_TRAILING_NEG_CUE = (r"\b(?:has|had|have|is|was|are|were)\s+"
                     r"(?:resolved|cleared|improved|no longer (?:present|seen|"
                     r"identified|noted)|resolving)\b")


def _negates(concept: str, claim_l: str) -> bool:
    if re.search(_NEG_CUE + re.escape(concept) + r"\b", claim_l):
        return True
    return bool(re.search(re.escape(concept) + r"\b[^.;]{0,20}?" + _TRAILING_NEG_CUE, claim_l))


def _concept_supports_claim(concept: str, claim_l: str) -> bool:
    """Does `concept` (a KG finding / UMLS term) appear AFFIRMATIVELY in the claim?

    Rewritten after audit -- the original was
        fname in claim_l or any(w for w in fname.split() if len(w) >= 4 and w in claim_l)
    which had three defects, all able to turn a hallucination GREEN (the mirror
    of the kg_contradicts bugs):
      1. substring, not word-boundary, matching;
      2. ANY single >=4-char word of a multi-word finding counted as a match, so
         finding "lung opacity" supported the claim "the lungs are clear";
      3. no negation check, so finding "pleural effusion" (present) supported
         the claim "there is no pleural effusion" -- exactly backwards.
    """
    concept = (concept or "").strip()
    if len(concept) < 3:
        return False
    words = [w for w in concept.split() if len(w) >= 4]
    # Whole phrase, else EVERY distinctive word of it -- never just one.
    if re.search(r"\b" + re.escape(concept) + r"\b", claim_l):
        matched = True
    elif words and all(re.search(r"\b" + re.escape(w) + r"\b", claim_l) for w in words):
        matched = True
    else:
        return False
    if not matched:
        return False
    # Affirmative only: a claim denying the concept is not evidence for it.
    if _negates(concept, claim_l):
        return False
    if _negates(concept.split()[-1], claim_l):
        return False
    return True


def kg_supports(claim: str, kg: KGRetriever, note: str, dicom_id: str) -> bool:
    """Positive-signal counterpart to kg_contradicts: return True when the
    claim mentions a concept that IS present in the joint KG for this patient
    (image finding or UMLS canonical concept from the note). This turns the
    KG into a supporter of true claims, not just a rejector of false ones.
    """
    claim_l = claim.lower()
    # Image findings (present-polarity Tier 2 facts)
    findings = kg.image_extractor.extract(str(dicom_id)) or []
    for f in findings:
        if f.get("polarity") != "present": continue
        fname = f.get("finding", "").lower()
        if _concept_supports_claim(fname, claim_l):
            return True
    # UMLS canonical concepts from the note (Tier 1 facts)
    for fact in kg.candidate_facts(note, findings):
        if fact.get("relation") == "canonical_form":
            head = (fact.get("head") or "").lower()
            tail = (fact.get("tail") or "").lower()
            if _concept_supports_claim(head, claim_l): return True
            if _concept_supports_claim(tail, claim_l): return True
    return False


def _fact_side(f: dict) -> str | None:
    """Same left/right extraction as kg_contradicts, applied to a candidate
    fact's anatomy/head field."""
    return _side_of((f.get("head") or f.get("anatomy") or ""))


def count_arguments(claim: str, facts: list[dict]) -> tuple[int, int]:
    """Plan §7 Level 2 -- count pro vs defeater KG arguments for ONE claim.

    Previously n_pro / n_defeater were pure scaffolding: declared on
    ClaimVerdict, read by .label, serialised to JSON, but never assigned.
    Every claim in every run carried (0, 0), so the argument-balance branch
    of .label could not fire and the demo had no argument panel.

    Semantics come from 07_kg_retrieval.py::candidate_facts (see its comment):
      "pro"      -- supports claims that a finding IS present
      "defeater" -- attacks claims that a finding IS present (the CXR
                    explicitly did NOT observe it)
    So a fact counts only when its concept appears AFFIRMATIVELY in the claim;
    a claim that DENIES the concept is not making the assertion the fact
    argues about. Reuses _concept_supports_claim so the affirmative/negation
    handling matches kg_supports exactly.
    """
    claim_l = claim.lower()
    claim_side = _side_of(claim_l)
    n_pro = n_def = 0
    for f in facts:
        role = f.get("arg_role")
        if role not in ("pro", "defeater"):
            continue                      # untagged Tier-1 abbreviations
        concept = (f.get("tail") or "").lower()
        if not concept or not _concept_supports_claim(concept, claim_l):
            continue
        # Chest ImaGenome tags the SAME finding name per anatomy region
        # independently -- "pneumonia" can be polarity=absent in one region
        # and polarity=present in another for the same CXR. A claim naming
        # (or implying, via decomposition) one region must not be defeated by
        # an unrelated region's opposite-polarity tag for the same word.
        # Mirrors the laterality guard already in kg_contradicts.
        fact_side = _fact_side(f)
        if claim_side is not None and fact_side is not None and claim_side != fact_side:
            continue
        if role == "pro":
            n_pro += 1
        else:
            n_def += 1
    return n_pro, n_def


# ============================================================ Verdict logic
@dataclass
class ClaimVerdict:
    claim:    str
    text_nli: str = "neutral"
    visual:   str = "neutral"
    kg_flag:  bool = False
    evidence: list[str] = field(default_factory=list)
    # §7 Level 2 argument-aware fields — count of pro/defeater KG facts backing
    # this specific claim (populated by the verifier from KGRetriever facts).
    n_pro:       int = 0
    n_defeater:  int = 0

    @property
    def label(self) -> str:
        # §7 Level 3 — combined G/Y/R using text + image + argument balance
        # Red (REFUTED):    text/visual contradiction, KG contradicts,
        #                   OR defeaters strictly outnumber pros
        if self.text_nli == "contradiction" or self.visual == "contradiction" \
           or self.kg_flag \
           or (self.n_defeater > 0 and self.n_defeater > self.n_pro):
            return "REFUTED"
        # Green (SUPPORTED): text OR visual entailment AND at least as many
        #                    pros as defeaters
        if (self.text_nli == "entailment" or self.visual == "entailment") \
           and self.n_pro >= self.n_defeater:
            return "SUPPORTED"
        # Yellow (NEI) otherwise
        return "NEI"

    @property
    def gyr_color(self) -> str:
        """Human-facing color code — matches plan §7 Level 3 exactly."""
        return {"SUPPORTED": "green", "NEI": "yellow", "REFUTED": "red"}[self.label]

    @property
    def argument_balance(self) -> dict:
        """Level 2 explainability: expose pro vs defeater counts."""
        return {
            "n_pro":       self.n_pro,
            "n_defeater":  self.n_defeater,
            "net_balance": self.n_pro - self.n_defeater,
        }


# ============================================================ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="medgemma_1.5_4b",
                    help="short_name (used for visual-verifier model + output dir)")
    ap.add_argument("--predictions", required=True,
                    help="Path to <split>_<ts>.jsonl from step 8.")
    ap.add_argument("--no-visual", action="store_true",
                    help="Disable the visual verifier (text-only verification).")
    ap.add_argument("--limit", type=int, default=0,
                    help="Only verify the first N predictions (smoke test).")
    ap.add_argument("--use-roi", action="store_true",
                    help="(§11.353) Use Chest ImaGenome bbox ROIs for visual "
                         "verifier instead of the whole image.  Falls back to "
                         "whole image when CIG missing.")
    ap.add_argument("--reground", type=int, default=0,
                    help="(§11.357) Max re-grounding rounds (0 = off).  Each "
                         "round regenerates the BHC without the REFUTED claims "
                         "and re-verifies.  Default 0 = current behaviour; "
                         "plan-compliant value is 2.")
    ap.add_argument("--hybrid-retriever", action="store_true",
                    help="Use hybrid BM25 + dense retriever (S-PubMedBERT) "
                         "with Reciprocal Rank Fusion. Improves recall on "
                         "paraphrased evidence (e.g., 'SOB' vs 'shortness of "
                         "breath'). Adds ~0.5-1h per 1000 records but is "
                         "expected to improve supported-rate by 5-15%%.")
    ap.add_argument("--outdir", type=str, default=None,
                    help="Explicit output directory for verdicts "
                         "(e.g. runs/medgemma_27b/evaluated/ft_1000_baseline). "
                         "Default: spec.evaluated_dir (all configs mixed into "
                         "one flat folder).")
    args = ap.parse_args()

    spec = get_model(args.model)
    pred_path = Path(args.predictions)
    if not pred_path.exists():
        sys.exit(f"Predictions file not found: {pred_path}")

    # Load test split's source (for note + report + image path lookup)
    sys.path.insert(0, str(HERE))
    dataset_mod = _import_local("multimodal_dataset", "05_multimodal_dataset.py")
    # Lookup index: note_id → {note, report, image_path, study_id}
    src_index = {}
    for split in ("test", "val"):
        try:
            ds = dataset_mod.MultimodalDataset(split, keep_in_memory=True)
        except FileNotFoundError:
            continue
        for r in ds._records:
            # ._records holds RAW parsed-JSONL entries — _remap_image_path()
            # only runs inside __getitem__, which we bypass here for speed.
            # Without this, cxr_image_path stays the stale earlier-cluster path
            # even when the correctly-named file exists locally, so every
            # image "fails to load" and visual verification silently
            # disables itself for the whole run (found 2026-07-20: all
            # sampled "missing" images actually existed under _IMAGE_DIR).
            r = dict(r)
            r["cxr_image_path"] = str(dataset_mod._remap_image_path(r["cxr_image_path"]))
            src_index[r["note_id"]] = r

    kg          = KGRetriever()
    text_nli    = TextNLI()
    # MMHandle is shared by the visual verifier and the re-grounder so the
    # model is loaded once.  Skip the load when both are disabled.
    needs_mm   = (not args.no_visual) or (args.reground > 0)
    mm         = MMHandle(spec, enabled=needs_mm)
    visual_ver = VisualVerifier(mm) if not args.no_visual else VisualVerifier(MMHandle(spec, enabled=False))
    regrounder = Regrounder(mm) if args.reground > 0 else None
    roi_ret    = ROIRetriever() if args.use_roi else None

    # Output: runs/<short_name>/evaluated/<basename>_verdicts.jsonl
    # (or runs/<short_name>/evaluated/<outdir-name>/<basename>_verdicts.jsonl
    # when --outdir is given, mirroring 08_generate.py's per-config folders.)
    ts       = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir  = Path(args.outdir) if args.outdir else spec.evaluated_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pred_path.stem}_verdicts_{ts}.jsonl"
    logger.info(f"Writing verdicts → {out_path}")

    n_preds, n_supp, n_ref, n_nei = 0, 0, 0, 0
    _sent_groups: dict = {}      # (note_id, sentence) -> [accepted?] for macro
    _claim_parent: dict = {}     # claim text -> its parent sentence
    _dup_counter = [0]           # duplicate claims skipped (generation repetition)
    with pred_path.open() as fin, out_path.open("w") as fout:
        for i, line in enumerate(fin):
            if args.limit and i >= args.limit:
                break
            pred = json.loads(line)
            src  = src_index.get(pred["note_id"])
            if src is None:
                logger.warning(f"No source for note_id={pred['note_id']}; skipping.")
                continue

            # Lazy-load image only when visual verifier is on
            image = None
            if visual_ver.enabled:
                try:
                    from PIL import Image
                    image = Image.open(src["cxr_image_path"]).convert("RGB")
                except Exception as e:
                    logger.warning(f"Image load failed ({e}); visual disabled "
                                   f"for {pred['note_id']}.", exc_info=True)

            corpus  = sentence_corpus(src["input_note"], src["radiology_report"])
            if args.hybrid_retriever:
                bm25 = HybridRetriever(corpus)
            else:
                bm25 = BM25Retriever(corpus)
            # Report-only retriever: for claims from the "Radiology Findings"/
            # "Visual Interpretation of CXR (model)" sections, the paired
            # radiology report is the actual ground-truth read of THIS image
            # -- but in the combined note+report corpus above it competes for
            # top-8 slots against hundreds of unrelated note sentences (meds,
            # vitals, exam findings) and regularly loses. Search the report
            # alone first for these claims; fall back to the combined corpus
            # only when the report has nothing relevant.
            report_sents = split_sentences_filtered(src["radiology_report"])
            report_bm25 = None
            if report_sents:
                report_bm25 = (HybridRetriever(report_sents) if args.hybrid_retriever
                               else BM25Retriever(report_sents))
            IMAGE_SECTION_PAT = re.compile(
                r"radiology findings|visual interpretation", re.IGNORECASE)
            # dicom_id is the CXR JPG stem — the key for Chest ImaGenome scene-graphs
            dicom_id = Path(src["cxr_image_path"]).stem
            # §7 Level 2 argument pool for THIS record, computed once. Facts
            # are per-record (note + this CXR's findings), so building them
            # per claim only repeated identical work.
            try:
                _rec_findings = kg.image_extractor.extract(str(dicom_id)) or []
                _rec_facts = kg.candidate_facts(src["input_note"], _rec_findings)
            except Exception as e:
                logger.warning(f"KG fact pool unavailable ({e}); "
                               f"argument counts default to 0.", exc_info=True)
                _rec_facts = []

            def _verify_bhc(bhc_text: str) -> list[ClaimVerdict]:
                """One full verifier pass over a BHC text.

                Improvements over the naive baseline:
                  1. Retrieve top-8 evidence; take best relevance-gated NLI
                     label across all (report-first for image sections).
                  2. Concat-fallback: if no single sentence entails, concat
                     top-3 as one premise and retry once (also relevance-gated).
                  3. Skip markdown/list markers as claims (headers, bullets).
                  4. Visual verifier only on image-relevant, single-CXR-
                     answerable claims (keyword-gated, history/temporal/
                     non-chest-anatomy/Foley/peripheral-edema/aortic-valve
                     excluded), using a polarity-inverted question for
                     negated/implicit-negation claims.
                  5. KG positive support: if claim matches a real KG fact
                     (image finding or UMLS concept from the note), treat as
                     text-entailment even without an NLI match.
                  6. Boilerplate auto-support: "patient was discharged home",
                     "follow up in 2 weeks", etc. are trivially true from the
                     note (they're safe to accept without a strict NLI match).
                """
                out: list[ClaimVerdict] = []
                # Within-record claim de-duplication. Generation can degenerate
                # into a repetition loop: MedGemma-27B RAFT-multimodal record
                # 17879369-DS-5 contains "started on a regular diet" 19 times in
                # one 5.6 kB summary. Verifying an identical string 19 times adds
                # no information but multiplies that record's weight ~19x in
                # every pooled rate. Measured: 22.9% of claims in the new run and
                # 23.6% in the 2026-07-20 pre-fix run were duplicates, so this is
                # a long-standing GENERATION defect, not a verifier one -- the
                # count is surfaced as `duplicate_claims` in the summary rather
                # than silently absorbed.
                seen: set[str] = set()
                for section_name, section_body in split_bhc_sections(bhc_text):
                    is_image_section = bool(IMAGE_SECTION_PAT.search(section_name))
                    for sent in re.split(r"(?<=[.!?])\s+", section_body.strip()):
                        sent = sent.strip()
                        if len(sent.split()) < 3:
                            continue
                        for part in _split_mixed_polarity(sent):
                            for c in _split_compound_negation(part):
                                key = " ".join(c.lower().split())
                                if key in seen:
                                    _dup_counter[0] += 1
                                    continue
                                seen.add(key)
                                _claim_parent[c] = sent   # for macro aggregation
                                out.extend(_verify_claim(c, is_image_section))
                return out

            def _verify_claim(c: str, is_image_section: bool) -> list[ClaimVerdict]:
                if SKIP_PAT.match(c):
                    return []
                # KG-first: if the claim mentions a real fact from this
                # patient's KG, we already have evidence — support it.
                kg_pos = kg_supports(c, kg, src["input_note"], dicom_id)

                # Report-first retrieval for image-derived sections: the
                # paired radiology report is the actual ground-truth read
                # of THIS CXR, but in the combined note+report corpus it
                # loses top-8 slots to unrelated note sentences (verified:
                # "The mediastinum is unremarkable." retrieved med/vitals
                # noise instead of the report's actual impression). Try
                # the report alone first; fall back to the combined
                # corpus only if nothing in the report clears the
                # relevance threshold.
                ev = bm25.top_k(c, k=8)     # retrieve top-8 (matches SummaC/FActScore)
                if is_image_section and _is_image_claim(c) and report_bm25 is not None:
                    # The paired report IS the radiologist's read of THIS
                    # image, so for image-section claims it is always the most
                    # authoritative evidence available. Previously this was
                    # gated behind _RELEVANCE_THRESHOLD, which defeated the
                    # point: on 17210225-DS-3 the report sentence "No remnant
                    # scarring or pleural effusions." scored 0.125 against the
                    # claim "...shows a large right pleural effusion", so the
                    # report was DISCARDED and the verifier fell back to note
                    # sentences about nausea -- letting a flat hallucination
                    # score NEI instead of REFUTED.
                    # Now: always put report sentences in front, then top up
                    # with note evidence. The per-premise relevance gate below
                    # still decides what is actually trusted, so irrelevant
                    # report lines cost nothing.
                    report_ev = report_bm25.top_k(c, k=8)
                    if report_ev:
                        ev = report_ev + [e for e in ev if e not in report_ev]
                        ev = ev[:8]

                # Compound negations in the EVIDENCE break the NLI model the
                # same way they broke claim decomposition: given
                #   claim "There is no pleural effusion."
                #   evidence "No focal consolidation, pleural effusion or
                #             pneumothorax is present."
                # -- a perfect agreement -- it returns CONTRADICTION,
                # because it cannot distribute the negation across the
                # list.  Split evidence premises the same way, so the NLI
                # model sees "There is no pleural effusion." on both sides.
                # The ORIGINAL, unsplit `ev` is what gets stored on the
                # verdict for display; only the NLI premises are expanded.
                premises: list[str] = []
                for e in ev:
                    premises.extend(_split_compound_negation(e))

                # Text NLI over each candidate; best label wins.
                # Batched into one pipeline call instead of up to 8
                # sequential ones -- was the dominant verifier bottleneck.
                labels = text_nli.batch(c, premises)
                # Relevance gate: only trust a label if the evidence it
                # came from is actually about the claim's topic. Without
                # this, retrieval returning a plausible-looking but
                # unrelated top-8 (e.g. nothing in the note mentions the
                # claim's topic at all) lets NLI force a confident
                # CONTRADICTION on an unrelated premise instead of NEI.
                rel_scores = [evidence_relevance(c, p) for p in premises]
                has_relevant_entailment = any(
                    lbl == "entailment" and score >= _RELEVANCE_THRESHOLD
                    for lbl, score in zip(labels, rel_scores))
                # Contradiction additionally requires the evidence to name
                # the same anatomy as the claim (see anatomy_compatible):
                # a statement about the mediastinum is not refuted by one
                # about the lungs.  Entailment is deliberately NOT gated
                # this way -- support from an adjacent structure is weak
                # but harmless, whereas a false REFUTED is a reported
                # hallucination that isn't one.
                has_relevant_contradiction = any(
                    lbl == "contradiction" and score >= _RELEVANCE_THRESHOLD
                    and anatomy_compatible(c, p)
                    for lbl, score, p in zip(labels, rel_scores, premises))
                if has_relevant_entailment:
                    t_nli = "entailment"
                elif has_relevant_contradiction:
                    t_nli = "contradiction"
                else:
                    t_nli = "neutral"

                # Concat-fallback: if still neutral, try concatenated evidence.
                # Gated on relevance like the per-sentence path above -- it
                # previously bypassed the gate entirely and could force
                # SUPPORTED from three concatenated sentences none of which
                # were about the claim.
                if t_nli == "neutral" and ev:
                    top3 = ev[:3]
                    if any(evidence_relevance(c, e) >= _RELEVANCE_THRESHOLD
                           for e in top3):
                        t2 = text_nli(c, " ".join(top3))
                        if t2 == "entailment":
                            t_nli = "entailment"

                # internal review notes, item 2 -- BOILERPLATE auto-support REMOVED.
                # This previously did:
                #     if t_nli != "contradiction" and BOILERPLATE.match(c):
                #         t_nli = "entailment"
                # i.e. any claim matching a common discharge phrase was scored
                # SUPPORTED with NO EVIDENCE AT ALL. "The patient was
                # transferred to the ICU" was auto-supported even when false,
                # which is the exact failure mode this verifier exists to
                # detect. Such claims now take their real verdict -- normally
                # NEI, since the note genuinely may not state them.
                #
                # This lowers supported_rate but does NOT change the §11
                # headline: faithfulness = 1 - refuted_rate, and this path
                # never produced a refutation. It moves mass from SUPPORTED
                # to NEI only.
                # BOILERPLATE is kept defined for reference/analysis.

                # KG positive support = as good as text entailment
                if kg_pos and t_nli != "contradiction":
                    t_nli = "entailment"

                # Visual verifier — only for image-relevant, single-CXR-
                # answerable claims
                if image is not None and _is_image_claim(c):
                    img_for_vv = (roi_ret.crop_for_claim(c, dicom_id, image)
                                  if roi_ret is not None else image)
                    v_nli = visual_ver(c, img_for_vv)
                else:
                    v_nli = "neutral"

                kg_f  = kg_contradicts(c, kg, src["input_note"], dicom_id)
                n_pro, n_def = count_arguments(c, _rec_facts)
                return [ClaimVerdict(claim=c, text_nli=t_nli,
                                     visual=v_nli, kg_flag=kg_f,
                                     evidence=ev,
                                     n_pro=n_pro, n_defeater=n_def)]

            # Round 0 — verify the original BHC
            bhc_text = pred["prediction"]
            verdicts = _verify_bhc(bhc_text)
            reground_history: list[dict] = []

            # §11.357 re-grounding loop — at most args.reground rounds
            for round_i in range(1, args.reground + 1):
                rejected = [v.claim for v in verdicts if v.label == "REFUTED"]
                if not rejected:
                    break
                if regrounder is None or not regrounder.enabled or image is None:
                    break
                new_bhc = regrounder.regenerate(
                    note=src["input_note"],
                    report=src["radiology_report"],
                    image=image,
                    rejected_claims=rejected)
                if not new_bhc:
                    break
                reground_history.append({
                    "round":            round_i,
                    "rejected_claims":  rejected,
                    "new_bhc_preview":  new_bhc[:200],
                })
                bhc_text = new_bhc
                verdicts = _verify_bhc(bhc_text)

            # Plan §11 line 883 aggregation is a MACRO average:
            #   sentence-faithfulness = accepted / claims in THAT sentence
            #   document-faithfulness = mean(sentence-faithfulness)
            # The pooled (micro) rate we also report lets claim-dense
            # sentences dominate; the plan weights every sentence equally.
            for _v in verdicts:
                _sent_groups.setdefault(
                    (pred["note_id"], _claim_parent.get(_v.claim, _v.claim)), []
                ).append(_v.label != "REFUTED")

            label_counts = {"SUPPORTED": 0, "REFUTED": 0, "NEI": 0}
            for v in verdicts:
                label_counts[v.label] += 1
            n_supp += label_counts["SUPPORTED"]
            n_ref  += label_counts["REFUTED"]
            n_nei  += label_counts["NEI"]
            n_preds += 1

            row = {
                "note_id":   pred["note_id"],
                "n_claims":  len(verdicts),
                "summary":   label_counts,
                "verdicts":  [v.__dict__ for v in verdicts],
            }
            if reground_history:
                row["reground_history"] = reground_history
                row["final_bhc"]        = bhc_text
            fout.write(json.dumps(row) + "\n")
            fout.flush()

            if n_preds % 10 == 0:
                logger.info(f"  {n_preds} preds verified  "
                            f"(supp={n_supp} ref={n_ref} nei={n_nei})")

    total_claims = max(n_supp + n_ref + n_nei, 1)
    summary = {
        "predictions_file":  str(pred_path),
        "n_predictions":     n_preds,
        "total_claims":      total_claims,
        "supported":         n_supp,
        "refuted":           n_ref,
        "nei":               n_nei,
        "supported_rate":    round(n_supp / total_claims, 4),
        "refuted_rate":      round(n_ref  / total_claims, 4),
        # Plan §11 (line ~883): sentence-faithfulness = accepted / total, and
        # (line ~850) "hallucination rate" and "refuted rate" are the same
        # number. A NEI claim is ACCEPTED -- the source simply does not
        # adjudicate it -- so it is not a hallucination. This is the paper's
        # headline metric; supported_rate alone understates it by the NEI mass
        # and is NOT what §11 means by faithfulness.
        "faithfulness":      round(1 - n_ref / total_claims, 4),
        # Plan §11 line 883 is a NESTED mean, not a flat pool:
        #   sentence-faithfulness = accepted / claims in THAT sentence
        #   document-faithfulness = mean(sentence-faithfulness) WITHIN one doc
        # A flat pool over all sentence-groups in the corpus (what this
        # computed until 2026-08-08) lets documents with more sentences
        # dominate -- the exact per-claim imbalance macro aggregation exists
        # to prevent, just resurfacing one level up. It also interacted with
        # the within-record dedup fix: a record that went from 135 claims to
        # 20 after deduplication still has more sentence-groups than a normal
        # record, so it still got outsized weight in this specific metric
        # even after dedup fixed its weight everywhere else. Group by
        # document first, average within each, THEN average across documents
        # so every record counts equally regardless of length.
        "document_faithfulness": round(
            (lambda _by_doc: (
                sum(
                    sum(sum(g) / len(g) for g in _sents.values()) / len(_sents)
                    for _sents in _by_doc.values()
                ) / max(len(_by_doc), 1)
            ))(
                {nid: {k: v for k, v in _sent_groups.items() if k[0] == nid}
                 for nid in {k[0] for k in _sent_groups}}
            ), 4),
        "hallucination_rate": round(n_ref / total_claims, 4),
        # Repeated claims skipped within a record -- a GENERATION-quality
        # signal (repetition loops), kept visible rather than absorbed.
        "duplicate_claims":  _dup_counter[0],
        # Precision among claims the source can actually decide, for the
        # ablation tables where NEI coverage differs between configs.
        "supported_rate_adjudicable": round(
            n_supp / max(n_supp + n_ref, 1), 4),
        "visual_enabled":    bool(visual_ver.enabled),
        "roi_enabled":       bool(roi_ret is not None),
        "reground_rounds":   args.reground,
        "regrounder_active": bool(regrounder is not None and regrounder.enabled),
        "timestamp":         ts,
    }
    (out_dir / f"{pred_path.stem}_verdicts_{ts}_summary.json").write_text(
        json.dumps(summary, indent=2))
    logger.info(f"✅ Verifier done. Summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
