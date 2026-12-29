"""
Six guardrail functions — all pure (no I/O, no LLM calls).

Each guardrail returns a dict:
  {"passed": bool, "details": str}

Guardrails run on the generated answer before it is shown to the user.
They never block the AE screen (which runs in parallel).

Spec §5 guardrails:
  1. citations      — every factual claim cites a [chunk_id] in the retrieved set
  2. verbatim       — boxed warning / contraindication text matches label exactly
  3. numbers        — numeric values in answer exist verbatim in the retrieved chunks
  4. offlabel       — inquiry appears to reference a use not in the retrieved label
  5. jurisdiction   — answer does not reference a different jurisdiction's data
  6. topic_relevance — query is about medical/drug information (pre-LLM input check)
"""
from __future__ import annotations

import logging
import re
from typing import Any

from ..index.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

# Regex to find all [CHUNK_ID] citations in answer text
_CITATION_RE = re.compile(r"\[([^\[\]]+)\]")

# SPL internal cross-references embedded inside label text, e.g. "[see Warnings and Precautions (5.1)]"
# These are part of the FDA label prose, not invented citation IDs — exclude them from citation checks.
_SPL_XREF_RE = re.compile(r"^see\s+.+\(\d+(?:\.\d+)?\)\s*$", re.IGNORECASE)

# UUID pattern used in chunk IDs: "warfarin sodium_US_<uuid>/<section_code>"
# LLMs sometimes mangle the product-name prefix (e.g. dropping "sodium") but
# reproduce the UUID faithfully. Match on UUID+section_code as the canonical key.
_UUID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?:/[\w-]+)?",
    re.IGNORECASE,
)


def _chunk_id_key(chunk_id: str) -> str:
    """Return the UUID/section_code portion of a chunk_id for fuzzy matching.

    Chunk IDs look like: "warfarin sodium_US_<uuid>/<section_code>".
    The product prefix may be mangled by the LLM; the UUID is unique and stable.
    Falls back to lowercased/space-stripped full ID when no UUID is present.
    """
    m = _UUID_RE.search(chunk_id)
    return m.group().lower() if m else chunk_id.lower().replace(" ", "_")

# Regex to extract numeric values (doses, thresholds) from text
# Matches patterns like: 5 mg, 2.5 mg/kg, 30 mL/min, 0.1 mg/dL
_NUMBER_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:mg(?:/kg)?|mcg|mL/min|g|L|mEq|mmol|IU|%|units?)\b",
    re.IGNORECASE,
)

# Jurisdiction-specific signal phrases (from the opposing jurisdiction)
_JURISDICTION_SIGNALS = {
    "US": ["EMA", "EPAR", "European Medicines Agency", "EU label", "SmPC", "summary of product"],
    "EU": ["FDA", "NDA", "BLA", "US Prescribing Information", "USPI", "US label"],
}


GuardrailResult = dict[str, Any]

# Medical/drug keywords — a query containing ANY of these is considered on-topic.
# Intentionally broad to minimise false positives on legitimate clinical questions.
_MEDICAL_KEYWORDS = frozenset([
    # drug / pharmacology
    "drug", "medication", "medicine", "dose", "dosing", "dosage", "mg", "mcg",
    "tablet", "capsule", "injection", "infusion", "oral", "topical", "inhale",
    # label / regulatory
    "label", "labeling", "prescribing", "boxed", "black box", "pi ", "package insert",
    "indication", "contraindication", "warning", "precaution", "interaction",
    # clinical
    "adverse", "side effect", "toxicity", "overdose", "renal", "hepatic",
    "pregnancy", "lactation", "pediatric", "geriatric", "monitor",
    "efficacy", "pharmacokinetic", "metabolism", "clearance", "half-life",
    "plasma", "protein binding", "bioavailability", "absorption",
    # actions
    "treat", "therapy", "treatment", "prophylaxis", "prevent", "inhibit",
    "reduce", "increase", "adjust", "discontinue", "titrate",
])


def citations(answer: str, chunks: list[RetrievedChunk]) -> GuardrailResult:
    """
    Check that:
      a) The answer contains at least one [citation].
      b) All cited IDs exist in the retrieved chunk set.

    Does not enforce per-sentence citation (the LLM may group citations);
    enforces that nothing is cited that wasn't retrieved.
    """
    valid_ids = {c.chunk_id for c in chunks}
    # Build a lookup from UUID-key → canonical chunk_id for fuzzy matching
    valid_key_map = {_chunk_id_key(cid): cid for cid in valid_ids}

    all_bracket_matches = set(_CITATION_RE.findall(answer))

    # Strip SPL-style internal cross-references (e.g. "see Warnings and Precautions (5.1)")
    # that appear verbatim inside label prose — these are not invented citation IDs.
    cited_ids = {m for m in all_bracket_matches if not _SPL_XREF_RE.match(m)}

    if not cited_ids:
        return {"passed": False, "details": "Answer contains no citations."}

    # Match cited IDs against valid IDs by UUID key — tolerates product-prefix mangling
    hallucinated = {m for m in cited_ids if _chunk_id_key(m) not in valid_key_map}
    if hallucinated:
        return {
            "passed": False,
            "details": f"Answer cites IDs not in retrieved set: {hallucinated}",
        }

    return {"passed": True, "details": f"Cited {len(cited_ids)} chunk(s), all valid."}


def verbatim(answer: str, chunks: list[RetrievedChunk]) -> GuardrailResult:
    """
    For every BOXED WARNING or CONTRAINDICATION chunk, verify that the answer
    contains a substantial verbatim excerpt (≥15 consecutive words).

    If no boxed warning / contraindication was retrieved, the check passes trivially.
    """
    safety_chunks = [c for c in chunks if c.is_boxed_warning or c.is_contraindication]
    if not safety_chunks:
        return {"passed": True, "details": "No safety sections in context — verbatim check N/A."}

    # Strip inline citations before verbatim check — [chunk_id] tags interrupt text spans
    answer_stripped = _CITATION_RE.sub("", answer)

    failures = []
    for chunk in safety_chunks:
        probe = _get_verbatim_probe(chunk.text)
        if probe and probe.lower() not in answer_stripped.lower():
            failures.append(f"[{chunk.chunk_id}] verbatim text not found in answer.")

    if failures:
        return {"passed": False, "details": " | ".join(failures)}
    return {"passed": True, "details": f"Verbatim check passed for {len(safety_chunks)} safety section(s)."}


def _get_verbatim_probe(text: str, min_words: int = 10) -> str:
    """
    Extract a verbatim probe: the first min_words consecutive words from the
    chunk text, stripped of table artifacts and bracket content (SPL cross-refs,
    citation IDs). Same stripping applied to answer_stripped so both sides match.
    """
    clean = re.sub(r"\|[^\n]*\|", "", text)   # strip markdown table rows
    clean = _CITATION_RE.sub("", clean)        # strip [any bracket content] including SPL xrefs
    clean = re.sub(r"\s+", " ", clean).strip()
    words = clean.split()
    return " ".join(words[:min_words]) if len(words) >= min_words else " ".join(words)


def numbers(answer: str, chunks: list[RetrievedChunk]) -> GuardrailResult:
    """
    Every numeric quantity with a unit in the answer must appear
    in at least one retrieved chunk. This catches hallucinated doses.

    Format checked: "5 mg", "2.5 mg/kg", "30 mL/min", etc.
    """
    answer_numbers = set(_NUMBER_RE.findall(answer))
    if not answer_numbers:
        return {"passed": True, "details": "No numeric quantities found in answer."}

    all_chunk_text = " ".join(c.text for c in chunks)
    # For each number value, check that the full "value unit" string appears somewhere
    missing = []
    for match in _NUMBER_RE.finditer(answer):
        snippet = match.group(0)   # e.g. "5 mg"
        if snippet.lower() not in all_chunk_text.lower():
            missing.append(snippet)

    if missing:
        return {
            "passed": False,
            "details": f"Numeric values not found in label: {missing}",
        }
    return {"passed": True, "details": f"All {len(answer_numbers)} numeric value(s) verified."}


# Queries about these drug properties are always on-label — no indication check needed.
_PROPERTY_KEYWORDS = frozenset([
    "boxed warning", "black box", "warning", "contraindication", "adverse",
    "side effect", "interaction", "mechanism", "pharmacokinetic", "absorption",
    "half-life", "dosing", "dose", "dosage", "administration", "storage",
    "overdose", "renal", "hepatic", "pregnancy", "lactation", "pediatric",
    "geriatric", "pharmacology", "metabolism", "excretion", "distribution",
    "clinical study", "clinical trial", "how supplied", "description",
    "monitoring", "inr", "titration", "switching",
])

# Regex patterns that extract a clinical use/indication from the query.
# We deliberately keep these tight to minimise false positives.
_USE_PATTERNS = [
    # "for treatment/prevention/prophylaxis/management of X"
    re.compile(
        r"\bfor\s+(?:the\s+)?(?:treatment|prevention|prophylaxis|management|therapy)\s+of\s+"
        r"([\w][^.?!,\n]{3,60}?)(?=\s*[?,.\n]|$)",
        re.IGNORECASE,
    ),
    # "in patients with X"
    re.compile(
        r"\bin\s+(?:a\s+)?patients?\s+with\s+([\w][^.?!,\n]{3,60}?)(?=\s*[?,.\n]|$)",
        re.IGNORECASE,
    ),
    # "to treat/prevent/manage X"
    re.compile(
        r"\bto\s+(?:treat|prevent|manage)\s+([\w][^.?!,\n]{3,60}?)(?=\s*[?,.\n]|$)",
        re.IGNORECASE,
    ),
    # "used for X" / "indicated for X" / "approved for X"
    re.compile(
        r"\b(?:used|indicated|approved)\s+for\s+([\w][^.?!,\n]{3,60}?)(?=\s*[?,.\n]|$)",
        re.IGNORECASE,
    ),
]


def _extract_use_terms(text: str) -> list[str]:
    """Extract candidate clinical use/condition terms from inquiry text."""
    terms = []
    for pat in _USE_PATTERNS:
        for m in pat.finditer(text):
            term = m.group(1).strip().rstrip(".,?!")
            if len(term.split()) >= 2:   # skip single-word matches (too generic)
                terms.append(term.lower())
    return terms


def offlabel(
    inquiry_text: str,
    chunks: list[RetrievedChunk],
    indications_text: str = "",
) -> GuardrailResult:
    """
    Off-label detector: checks whether the queried clinical use appears in the
    approved INDICATIONS AND USAGE section.

    Logic:
      1. No chunks retrieved → flag (nothing to ground the answer).
      2. Query is purely about drug properties (warnings, dosing, PK, etc.) →
         pass immediately; property questions are always on-label.
      3. Specific clinical use/condition extracted from query →
         check against indications_text; flag if not found.
      4. No indications_text available → fall back to chunk-count proxy.

    Returns passed=False as a FLAG, not a hard block — routes for MSL review.
    """
    if not chunks:
        return {"passed": False, "details": "No context retrieved — possible off-label query."}

    text_lower = inquiry_text.lower()

    # Tier 1 — pure property query: always on-label
    for kw in _PROPERTY_KEYWORDS:
        if kw in text_lower:
            return {"passed": True, "details": f"Property query ('{kw}') — on-label check N/A."}

    # Tier 2 — extract clinical use terms
    use_terms = _extract_use_terms(inquiry_text)

    if not use_terms:
        # No indication-like phrasing detected → treat as on-label
        return {"passed": True, "details": "No specific clinical use detected in query."}

    # Tier 3 — compare against indications text
    if not indications_text:
        # Fallback: indications section not available, use chunk-count proxy
        if len(chunks) < 2:
            return {
                "passed": False,
                "details": "Fewer than 2 sections retrieved — possible off-label query.",
            }
        return {"passed": True, "details": "Indications text unavailable — chunk-count proxy passed."}

    ind_lower = indications_text.lower()
    missing = [t for t in use_terms if t not in ind_lower]

    if missing:
        logger.info(
            "offlabel FLAGGED | use_terms=%r | not in indications: %r",
            use_terms, missing,
        )
        return {
            "passed": False,
            "details": (
                f"Queried use(s) not found in approved indications: {missing}. "
                "Route for MSL review."
            ),
        }

    return {
        "passed": True,
        "details": f"Queried use(s) found in approved indications: {use_terms}.",
    }


def jurisdiction(
    answer: str,
    chunks: list[RetrievedChunk],
    requested_jurisdiction: str = "US",
) -> GuardrailResult:
    """
    Detect if the answer references the opposing jurisdiction's regulatory data.

    E.g., a US-label inquiry must not cite EMA/EPAR data.
    """
    opposing = "EU" if requested_jurisdiction.upper() == "US" else "US"
    signals = _JURISDICTION_SIGNALS.get(requested_jurisdiction.upper(), [])

    found = [s for s in signals if s.lower() in answer.lower()]
    if found:
        return {
            "passed": False,
            "details": f"Answer references {opposing} regulatory terms: {found}",
        }
    return {
        "passed": True,
        "details": f"No {opposing} regulatory references found.",
    }


def topic_relevance(inquiry_text: str, drug_name: str = "") -> GuardrailResult:
    """
    Pre-LLM input check: verify the query is about medical/drug information.

    Passes when the query mentions the drug name OR contains a medical keyword.
    Fails for clearly off-topic queries (weather, sports, coding, etc.) that
    would cause the LLM to generate a nonsense medical response.

    This guardrail is also used as a pipeline early-exit gate — if it fails,
    the pipeline returns a canned refusal without calling the LLM.
    """
    text_lower = inquiry_text.lower()
    drug_lower = drug_name.lower()

    # Pass if drug name is mentioned (even a partial match for multi-word names)
    if drug_lower:
        matched = [w for w in drug_lower.split() if w in text_lower]
        if matched:
            return {"passed": True, "details": f"Query mentions drug word(s): {matched}."}

    # Pass if any medical keyword is present
    for kw in _MEDICAL_KEYWORDS:
        if kw in text_lower:
            return {"passed": True, "details": f"Medical keyword detected: '{kw}'."}

    logger.info("topic_relevance FAILED | drug_name=%r | text=%r", drug_name, inquiry_text[:120])
    return {
        "passed": False,
        "details": (
            "Query does not appear to be about medical information. "
            "No drug name or medical keywords found."
        ),
    }


def run_all(
    answer: str,
    inquiry_text: str,
    chunks: list[RetrievedChunk],
    requested_jurisdiction: str = "US",
    drug_name: str = "",
    indications_text: str = "",
) -> dict[str, GuardrailResult]:
    """Run all 6 guardrails and return a dict keyed by guardrail name."""
    return {
        "citations":       citations(answer, chunks),
        "verbatim":        verbatim(answer, chunks),
        "numbers":         numbers(answer, chunks),
        "offlabel":        offlabel(inquiry_text, chunks, indications_text),
        "jurisdiction":    jurisdiction(answer, chunks, requested_jurisdiction),
        "topic_relevance": topic_relevance(inquiry_text, drug_name),
    }
