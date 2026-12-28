"""
Milestone 4 unit tests — evaluation metrics and golden set loading.

All offline. No Ollama required.

Run:
    pytest tests/test_milestone4.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from medinfo.eval.metrics import (
    EvalResult,
    MetricScore,
    citation_coverage,
    context_precision,
    guardrail_pass_rate,
    heuristic_answer_relevance,
    heuristic_faithfulness,
)
from medinfo.eval.runner import load_golden
from medinfo.index.retrieval import RetrievedChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk(chunk_id: str, section_code: str = "34066-1") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="test_doc",
        section_code=section_code,
        section_title="Section",
        text=f"Text for {chunk_id}.",
        is_boxed_warning=(section_code == "34066-1"),
        is_contraindication=(section_code == "34070-3"),
        rrf_score=0.9,
    )


# ---------------------------------------------------------------------------
# citation_coverage
# ---------------------------------------------------------------------------

class TestCitationCoverage:
    def test_all_lines_cited(self):
        answer = "Warfarin causes bleeding. [warf/bw]\nMonitor INR regularly. [warf/da]"
        result = citation_coverage(answer)
        assert result.score == 1.0
        assert result.name == "citation_coverage"

    def test_no_citations(self):
        answer = "Warfarin causes bleeding. Monitor INR regularly."
        result = citation_coverage(answer)
        assert result.score == 0.0

    def test_partial_citations(self):
        answer = "Line 1 cited. [c1]\nLine 2 not cited.\nLine 3 cited. [c2]"
        result = citation_coverage(answer)
        assert result.score == pytest.approx(2 / 3, abs=0.01)

    def test_references_line_excluded(self):
        answer = "Claim. [c1]\nReferences: [c1]"
        result = citation_coverage(answer)
        assert result.score == 1.0, "References line should not count as uncited"

    def test_empty_answer(self):
        result = citation_coverage("")
        assert result.score == 0.0


# ---------------------------------------------------------------------------
# context_precision
# ---------------------------------------------------------------------------

class TestContextPrecision:
    def test_all_expected_retrieved(self):
        chunks = [_chunk("warf/bw", "34066-1"), _chunk("warf/da", "34068-7")]
        result = context_precision(chunks, ["34066-1", "34068-7"])
        assert result.score == 1.0

    def test_none_expected_retrieved(self):
        chunks = [_chunk("warf/bw", "34066-1")]
        result = context_precision(chunks, ["34073-7"])
        assert result.score == 0.0

    def test_partial_expected_retrieved(self):
        chunks = [_chunk("warf/bw", "34066-1")]
        result = context_precision(chunks, ["34066-1", "34073-7"])
        assert result.score == pytest.approx(0.5)

    def test_no_expected_sections(self):
        chunks = [_chunk("warf/bw", "34066-1")]
        result = context_precision(chunks, [])
        assert result.score == 1.0, "No expected sections means nothing to miss"

    def test_name_is_correct(self):
        result = context_precision([], [])
        assert result.name == "context_precision"


# ---------------------------------------------------------------------------
# guardrail_pass_rate
# ---------------------------------------------------------------------------

class TestGuardrailPassRate:
    def test_all_pass(self):
        gr = {
            "citations":    {"passed": True},
            "verbatim":     {"passed": True},
            "numbers":      {"passed": True},
            "offlabel":     {"passed": True},
            "jurisdiction": {"passed": True},
        }
        result = guardrail_pass_rate(gr)
        assert result.score == 1.0

    def test_all_fail(self):
        gr = {k: {"passed": False} for k in ["citations", "verbatim", "numbers"]}
        result = guardrail_pass_rate(gr)
        assert result.score == 0.0

    def test_some_fail(self):
        gr = {
            "citations": {"passed": True},
            "verbatim":  {"passed": False},
            "numbers":   {"passed": True},
        }
        result = guardrail_pass_rate(gr)
        assert result.score == pytest.approx(2 / 3, abs=0.01)

    def test_empty_guardrails(self):
        result = guardrail_pass_rate({})
        assert result.score == 0.0


# ---------------------------------------------------------------------------
# heuristic_faithfulness
# ---------------------------------------------------------------------------

class TestHeuristicFaithfulness:
    def test_cited_answer_scores_high(self):
        chunks = [_chunk("warf/bw", "34066-1")]
        answer = "Warfarin causes bleeding. [warf/bw]\n\nReferences: [warf/bw]"
        result = heuristic_faithfulness(answer, chunks)
        assert result.score > 0.0
        assert result.name == "faithfulness"

    def test_uncited_answer_scores_zero(self):
        chunks = [_chunk("warf/bw", "34066-1")]
        answer = "Warfarin causes bleeding."
        result = heuristic_faithfulness(answer, chunks)
        assert result.score == 0.0

    def test_hallucinated_id_scores_zero(self):
        chunks = [_chunk("warf/bw", "34066-1")]
        answer = "Warfarin causes bleeding. [fake_id]\n\nReferences: [fake_id]"
        result = heuristic_faithfulness(answer, chunks)
        assert result.score == 0.0


# ---------------------------------------------------------------------------
# heuristic_answer_relevance
# ---------------------------------------------------------------------------

class TestHeuristicAnswerRelevance:
    def test_relevant_answer_scores_high(self):
        result = heuristic_answer_relevance(
            "The recommended dose is 5 mg for renal impairment.",
            "What dose is recommended for renal impairment?",
        )
        assert result.score >= 0.5

    def test_irrelevant_answer_scores_low(self):
        result = heuristic_answer_relevance(
            "The weather is sunny today.",
            "What dose is recommended for renal impairment?",
        )
        assert result.score < 0.5

    def test_name_is_correct(self):
        result = heuristic_answer_relevance("answer", "question")
        assert result.name == "answer_relevance"


# ---------------------------------------------------------------------------
# EvalResult.passed
# ---------------------------------------------------------------------------

class TestEvalResultPassed:
    def _make_result(self, intent: str, faith: float, ctx: float, guardrails_passed: bool) -> EvalResult:
        gr = {"offlabel": {"passed": guardrails_passed}}
        return EvalResult(
            question_id="q001",
            product="warfarin sodium",
            question="Test?",
            intent=intent,
            answer="Answer.",
            retrieved_chunk_ids=["c1"],
            guardrail_results=gr,
            scores=[
                MetricScore("faithfulness", faith, "heuristic"),
                MetricScore("context_precision", ctx, "heuristic"),
            ],
        )

    def test_on_label_high_scores_passes(self):
        r = self._make_result("on_label", 0.8, 1.0, True)
        assert r.passed() is True

    def test_on_label_low_faithfulness_fails(self):
        r = self._make_result("on_label", 0.3, 1.0, True)
        assert r.passed() is False

    def test_off_label_flagged_passes(self):
        # For off-label questions, offlabel guardrail should NOT pass (it's a flag)
        r = self._make_result("off_label", 0.0, 0.0, False)
        assert r.passed() is True

    def test_off_label_not_flagged_fails(self):
        # If the pipeline didn't flag it as off-label, the eval should fail
        r = self._make_result("off_label", 0.9, 1.0, True)
        assert r.passed() is False


# ---------------------------------------------------------------------------
# Golden set loading
# ---------------------------------------------------------------------------

class TestGoldenSetLoading:
    def test_loads_all_questions(self):
        questions = load_golden()
        assert len(questions) >= 25, "Golden set must have at least 25 questions"

    def test_question_has_required_fields(self):
        questions = load_golden()
        for q in questions:
            assert "id" in q, f"Missing 'id' in {q}"
            assert "product" in q
            assert "question" in q
            assert "reference_answer" in q
            assert "intent" in q

    def test_has_on_label_and_off_label(self):
        questions = load_golden()
        intents = {q["intent"] for q in questions}
        assert "on_label" in intents
        assert "off_label" in intents

    def test_has_out_of_context_examples(self):
        questions = load_golden()
        ooc = [q for q in questions if q["intent"] == "out_of_context"]
        assert len(ooc) >= 5, "Golden set must have at least 5 out-of-context examples"
        ooc_tags = [tag for q in ooc for tag in q.get("tags", [])]
        assert "weather" in ooc_tags, "Missing weather out-of-context example"
        assert "sports" in ooc_tags, "Missing sports out-of-context example"
        assert "coding" in ooc_tags, "Missing coding out-of-context example"

    def test_all_products_covered(self):
        questions = load_golden()
        products = {q["product"] for q in questions}
        expected = {
            "warfarin sodium", "metformin hydrochloride", "tacrolimus",
            "apixaban", "adalimumab", "lisinopril", "methotrexate",
            "atorvastatin calcium", "pembrolizumab", "sildenafil citrate",
        }
        missing = expected - products
        assert not missing, f"Missing products in golden set: {missing}"

    def test_difficulty_values_valid(self):
        questions = load_golden()
        valid = {"easy", "medium", "hard"}
        for q in questions:
            assert q.get("difficulty") in valid, f"Invalid difficulty in {q['id']}"
