"""
Milestone 3 unit tests — guardrails, prompt assembly, AE screen.

All offline. No Ollama required.

Run:
    pytest tests/test_milestone3.py -v
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from medinfo.generate import guardrails as gr
from medinfo.generate.guardrails import (
    citations,
    jurisdiction,
    numbers,
    offlabel,
    run_all,
    topic_relevance,
    verbatim,
)
from medinfo.generate.pipeline import _screen_ae
from medinfo.generate.prompt import build_context_block, build_user_message
from medinfo.index.retrieval import RetrievedChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk(
    chunk_id: str,
    text: str,
    is_bw: bool = False,
    is_ci: bool = False,
    section_title: str = "Section",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="test_doc",
        section_code="34066-1" if is_bw else ("34070-3" if is_ci else "34068-7"),
        section_title=section_title,
        text=text,
        is_boxed_warning=is_bw,
        is_contraindication=is_ci,
        rrf_score=0.9,
    )


# ---------------------------------------------------------------------------
# citations guardrail
# ---------------------------------------------------------------------------

class TestCitationsGuardrail:
    def test_valid_citation_passes(self):
        chunk = _chunk("warf/bw", "Risk of serious bleeding.")
        answer = "Warfarin carries a risk of serious bleeding. [warf/bw]\n\nReferences: [warf/bw]"
        result = citations(answer, [chunk])
        assert result["passed"] is True

    def test_no_citation_fails(self):
        chunk = _chunk("warf/bw", "Risk of serious bleeding.")
        answer = "Warfarin carries a risk of serious bleeding."
        result = citations(answer, [chunk])
        assert result["passed"] is False
        assert "no citations" in result["details"].lower()

    def test_hallucinated_id_fails(self):
        chunk = _chunk("warf/bw", "Risk of serious bleeding.")
        answer = "Bleeding risk noted. [made_up_id]\n\nReferences: [made_up_id]"
        result = citations(answer, [chunk])
        assert result["passed"] is False
        assert "made_up_id" in result["details"]

    def test_multiple_valid_citations_pass(self):
        chunks = [_chunk("warf/bw", "Bleeding."), _chunk("warf/da", "Dose 5 mg.")]
        answer = "Risk [warf/bw]. Dose is 5 mg [warf/da].\n\nReferences: [warf/bw], [warf/da]"
        result = citations(answer, chunks)
        assert result["passed"] is True

    def test_spl_xref_in_label_text_does_not_fail(self):
        # SPL labels embed cross-references like "[see Warnings and Precautions (5.1)]"
        # inside the label prose. When the LLM reproduces these verbatim alongside a
        # real chunk ID, the guardrail must NOT flag the cross-references as hallucinated.
        chunk = _chunk("warf/bw", "Major or fatal bleeding [see Warnings and Precautions (5.1)].")
        answer = (
            "Warfarin can cause major or fatal bleeding [see Warnings and Precautions (5.1)]. "
            "[warf/bw]\n\nReferences: [warf/bw]"
        )
        result = citations(answer, [chunk])
        assert result["passed"] is True, result["details"]

    def test_llm_mangled_product_prefix_passes(self):
        # LLMs sometimes drop the salt suffix from the product name in the chunk_id
        # e.g. citing "warfarin_US_<uuid>/34066-1" instead of
        # "warfarin sodium_US_<uuid>/34066-1". The UUID is unique and sufficient.
        chunk = _chunk("warfarin sodium_US_19a69a72-ac5d-45d5-a94d-a5aaecbe4730/34066-1", "Bleeding risk.")
        answer = "Bleeding risk noted. [warfarin_US_19a69a72-ac5d-45d5-a94d-a5aaecbe4730/34066-1]"
        result = citations(answer, [chunk])
        assert result["passed"] is True, result["details"]

    def test_spl_xref_with_trailing_space_does_not_fail(self):
        # DailyMed XML serialises cross-references with a trailing space inside the bracket:
        # "[see Warnings and Precautions (5.1) ]" — the regex must tolerate that.
        chunk = _chunk("warf/bw", "Fatal bleeding [see Warnings and Precautions (5.1) ].")
        answer = (
            "Fatal bleeding [see Warnings and Precautions (5.1) ]. "
            "[warf/bw]\n\nReferences: [warf/bw]"
        )
        result = citations(answer, [chunk])
        assert result["passed"] is True, result["details"]


# ---------------------------------------------------------------------------
# verbatim guardrail
# ---------------------------------------------------------------------------

class TestVerbatimGuardrail:
    BW_TEXT = (
        "WARNING: LIFE-THREATENING HEMORRHAGE. Warfarin sodium can cause major or "
        "fatal bleeding. Bleeding is more likely during the initiation of therapy "
        "and with a higher dose."
    )

    def test_no_safety_sections_passes(self):
        chunk = _chunk("warf/da", "Dose 5 mg once daily.")
        answer = "The recommended dose is 5 mg once daily. [warf/da]"
        result = verbatim(answer, [chunk])
        assert result["passed"] is True

    def test_verbatim_text_present_passes(self):
        chunk = _chunk("warf/bw", self.BW_TEXT, is_bw=True)
        # First 10 words of BW_TEXT: "WARNING: LIFE-THREATENING HEMORRHAGE. Warfarin sodium can cause major or fatal"
        answer = "WARNING: LIFE-THREATENING HEMORRHAGE. Warfarin sodium can cause major or fatal bleeding. [warf/bw]"
        result = verbatim(answer, [chunk])
        assert result["passed"] is True

    def test_paraphrased_boxed_warning_fails(self):
        chunk = _chunk("warf/bw", self.BW_TEXT, is_bw=True)
        answer = "There is a risk of significant bleeding with this medication. [warf/bw]"
        result = verbatim(answer, [chunk])
        assert result["passed"] is False

    def test_contraindication_verbatim_check(self):
        ci_text = "Warfarin is contraindicated in patients with active hemorrhage anywhere in the body."
        chunk = _chunk("warf/ci", ci_text, is_ci=True)
        # First 10 words: "Warfarin is contraindicated in patients with active hemorrhage anywhere in"
        answer = "Warfarin is contraindicated in patients with active hemorrhage anywhere in the body. [warf/ci]"
        result = verbatim(answer, [chunk])
        assert result["passed"] is True

    def test_spl_xref_in_chunk_text_does_not_break_probe(self):
        # Chunk text contains SPL internal cross-refs; LLM quotes verbatim and
        # the check must still pass even though _CITATION_RE strips the brackets
        # from both the probe and the answer_stripped.
        bw_with_xref = (
            "Warfarin Sodium can cause major or fatal bleeding "
            "[see Warnings and Precautions (5.1)]. "
            "Perform regular monitoring of INR."
        )
        chunk = _chunk("warf/bw", bw_with_xref, is_bw=True)
        # LLM reproduces it verbatim, then adds real chunk citation
        answer = (
            "Warfarin Sodium can cause major or fatal bleeding "
            "[see Warnings and Precautions (5.1)]. "
            "Perform regular monitoring of INR. [warf/bw]"
        )
        result = verbatim(answer, [chunk])
        assert result["passed"] is True, result["details"]


# ---------------------------------------------------------------------------
# numbers guardrail
# ---------------------------------------------------------------------------

class TestNumbersGuardrail:
    def test_no_numbers_passes(self):
        chunk = _chunk("warf/bw", "Risk of serious bleeding.")
        answer = "Warfarin carries a risk of serious bleeding. [warf/bw]"
        result = numbers(answer, [chunk])
        assert result["passed"] is True

    def test_correct_number_passes(self):
        chunk = _chunk("warf/da", "Recommended dose: 5 mg once daily.")
        answer = "The recommended dose is 5 mg once daily. [warf/da]"
        result = numbers(answer, [chunk])
        assert result["passed"] is True

    def test_hallucinated_number_fails(self):
        chunk = _chunk("warf/da", "Recommended dose: 5 mg once daily.")
        answer = "The recommended dose is 10 mg once daily. [warf/da]"
        result = numbers(answer, [chunk])
        assert result["passed"] is False
        assert "10 mg" in result["details"]

    def test_multiple_numbers_all_valid(self):
        chunk = _chunk("warf/da", "Initial dose 2 mg to 5 mg daily. Reduce to 1 mg if INR > 3.")
        answer = "Start at 2 mg to 5 mg daily [warf/da]. Reduce to 1 mg if INR > 3 [warf/da]."
        result = numbers(answer, [chunk])
        assert result["passed"] is True


# ---------------------------------------------------------------------------
# offlabel guardrail
# ---------------------------------------------------------------------------

_WARF_INDICATIONS = (
    "Warfarin Sodium is indicated for: prophylaxis and treatment of venous thrombosis "
    "and its extension, pulmonary embolism. Prophylaxis and treatment of thromboembolic "
    "complications associated with atrial fibrillation and cardiac valve replacement. "
    "Reduction in risk of death, recurrent myocardial infarction after myocardial infarction."
)

class TestOfflabelGuardrail:
    def test_no_context_fails(self):
        result = offlabel("What is the dose?", [])
        assert result["passed"] is False

    # --- Tier 1: property queries always pass ---
    def test_property_query_boxed_warning_passes(self):
        chunks = [_chunk("warf/bw", "Bleeding risk.")]
        result = offlabel("What is the boxed warning for bleeding risk?", chunks, _WARF_INDICATIONS)
        assert result["passed"] is True

    def test_property_query_dosing_passes(self):
        chunks = [_chunk("warf/da", "Dose 5 mg.")]
        result = offlabel("What is the dosing for warfarin?", chunks, _WARF_INDICATIONS)
        assert result["passed"] is True

    def test_property_query_interactions_passes(self):
        chunks = [_chunk("warf/di", "CYP2C9 interaction.")]
        result = offlabel("What drug interactions should I know about?", chunks, _WARF_INDICATIONS)
        assert result["passed"] is True

    # --- Tier 2: no use terms detected → pass ---
    def test_no_use_terms_passes(self):
        chunks = [_chunk("warf/bw", "Bleeding risk."), _chunk("warf/da", "Dose.")]
        result = offlabel("How does warfarin work?", chunks, _WARF_INDICATIONS)
        assert result["passed"] is True

    # --- Tier 3: use terms vs indications ---
    def test_on_label_indication_passes(self):
        chunks = [_chunk("warf/ind", "Indicated for AF."), _chunk("warf/da", "Dose.")]
        result = offlabel(
            "What is the dose for treatment of atrial fibrillation?",
            chunks, _WARF_INDICATIONS,
        )
        assert result["passed"] is True

    def test_off_label_indication_flagged(self):
        chunks = [_chunk("warf/bw", "Bleeding risk."), _chunk("warf/da", "Dose.")]
        result = offlabel(
            "Can warfarin be used for prevention of cancer-associated thrombosis?",
            chunks, _WARF_INDICATIONS,
        )
        assert result["passed"] is False
        assert "cancer-associated thrombosis" in result["details"]

    def test_fallback_no_indications_text_passes_with_enough_chunks(self):
        chunks = [_chunk("warf/bw", "Bleeding risk."), _chunk("warf/da", "Dose.")]
        result = offlabel("Used for prevention of some condition?", chunks, indications_text="")
        assert result["passed"] is True   # 2 chunks → proxy passes


# ---------------------------------------------------------------------------
# jurisdiction guardrail
# ---------------------------------------------------------------------------

class TestJurisdictionGuardrail:
    def test_us_answer_no_eu_refs_passes(self):
        chunk = _chunk("warf/da", "Dose 5 mg.")
        answer = "According to the US label, the dose is 5 mg. [warf/da]"
        result = jurisdiction(answer, [chunk], "US")
        assert result["passed"] is True

    def test_us_answer_with_ema_ref_fails(self):
        chunk = _chunk("warf/da", "Dose 5 mg.")
        answer = "According to the EMA label and EPAR, the dose differs. [warf/da]"
        result = jurisdiction(answer, [chunk], "US")
        assert result["passed"] is False
        assert "EMA" in result["details"] or "EPAR" in result["details"]

    def test_eu_answer_with_fda_ref_fails(self):
        chunk = _chunk("warf/da", "Dose 5 mg.")
        answer = "The FDA NDA states a different dose. [warf/da]"
        result = jurisdiction(answer, [chunk], "EU")
        assert result["passed"] is False


# ---------------------------------------------------------------------------
# run_all
# ---------------------------------------------------------------------------

class TestRunAll:
    def test_returns_all_six_keys(self):
        chunk = _chunk("warf/da", "Dose 5 mg.")
        answer = "The dose is 5 mg. [warf/da]\n\nReferences: [warf/da]"
        results = run_all(answer, "What is the dose?", [chunk, _chunk("warf/bw", "Bleeding.")])
        assert set(results.keys()) == {
            "citations", "verbatim", "numbers", "offlabel", "jurisdiction", "topic_relevance"
        }

    def test_all_values_have_passed_key(self):
        chunk = _chunk("warf/da", "Dose 5 mg.")
        results = run_all("Test [warf/da]", "What is the dose?", [chunk, _chunk("warf/bw", "b")])
        for name, result in results.items():
            assert "passed" in result, f"Guardrail '{name}' missing 'passed' key"
            assert isinstance(result["passed"], bool)


# ---------------------------------------------------------------------------
# topic_relevance guardrail
# ---------------------------------------------------------------------------

class TestTopicRelevance:
    def test_weather_query_fails(self):
        result = topic_relevance("What is the weather today?", "warfarin sodium")
        assert result["passed"] is False

    def test_coding_query_fails(self):
        result = topic_relevance("Write me a Python function to sort a list", "apixaban")
        assert result["passed"] is False

    def test_sports_query_fails(self):
        result = topic_relevance("Who won the football match last night?", "tacrolimus")
        assert result["passed"] is False

    def test_drug_name_in_query_passes(self):
        result = topic_relevance("What are the contraindications for warfarin?", "warfarin sodium")
        assert result["passed"] is True

    def test_medical_keyword_passes(self):
        result = topic_relevance("What is the recommended dosage?", "metformin hydrochloride")
        assert result["passed"] is True

    def test_dose_keyword_passes(self):
        result = topic_relevance("What dose adjustment is needed for renal impairment?", "apixaban")
        assert result["passed"] is True

    def test_empty_query_fails(self):
        result = topic_relevance("", "warfarin sodium")
        assert result["passed"] is False


# ---------------------------------------------------------------------------
# AE screen
# ---------------------------------------------------------------------------

class TestAEScreen:
    def test_ae_keywords_flagged(self):
        assert _screen_ae("Patient reported serious adverse reaction after dose") is True

    def test_no_ae_keywords_not_flagged(self):
        assert _screen_ae("What is the recommended dose for renal impairment?") is False

    def test_overdose_flagged(self):
        assert _screen_ae("Accidental overdose with 50 mg dose") is True

    def test_case_insensitive(self):
        assert _screen_ae("ADVERSE EVENT reported") is True


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------

class TestPromptAssembly:
    def test_context_block_contains_chunk_id(self):
        chunk = _chunk("warf/bw", "Risk of bleeding.", is_bw=True)
        block = build_context_block([chunk])
        assert "warf/bw" in block

    def test_context_block_marks_boxed_warning(self):
        chunk = _chunk("warf/bw", "Risk of bleeding.", is_bw=True)
        block = build_context_block([chunk])
        assert "BOXED WARNING" in block
        assert "VERBATIM" in block

    def test_context_block_marks_contraindication(self):
        chunk = _chunk("warf/ci", "Contraindicated in hemorrhage.", is_ci=True)
        block = build_context_block([chunk])
        assert "CONTRAINDICATION" in block

    def test_user_message_contains_inquiry(self):
        chunk = _chunk("warf/da", "Dose 5 mg.")
        msg = build_user_message(
            inquiry_text="What is the dose?",
            product="warfarin sodium",
            jurisdiction="US",
            requester_type="hcp",
            chunks=[chunk],
        )
        assert "What is the dose?" in msg
        assert "warfarin sodium" in msg
        assert "US" in msg
        assert "warf/da" in msg

    def test_user_message_has_all_sections(self):
        chunk = _chunk("warf/da", "Dose 5 mg.")
        msg = build_user_message("Q?", "drug", "US", "hcp", [chunk])
        assert "INQUIRY" in msg
        assert "CONTEXT" in msg
        assert "END CONTEXT" in msg
