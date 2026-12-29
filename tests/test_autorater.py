"""
Unit tests for the LLM autorater.

All tests use a mock LLM client — no real API calls.
"""
from __future__ import annotations

import json
import pytest
from unittest.mock import MagicMock

from medinfo.eval.autorater import (
    AutoRater,
    AutoRaterResult,
    DimensionScore,
    _build_context_text,
    _parse_response,
    _dimension,
    _JUDGE_SYSTEM_PROMPT,
    _JUDGE_USER_TEMPLATE,
)
from medinfo.index.retrieval import RetrievedChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk(chunk_id: str, text: str, section: str = "5 WARNINGS", bw: bool = False) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="test_doc",
        section_code="43685-7",
        section_title=section,
        text=text,
        is_boxed_warning=bw,
        is_contraindication=False,
    )


def _mock_client(json_response: dict) -> MagicMock:
    client = MagicMock()
    client.generate.return_value = json.dumps(json_response)
    return client


_GOOD_RESPONSE = {
    "faithfulness":      {"score": 5, "rationale": "Every claim cited from context."},
    "correctness":       {"score": 4, "rationale": "Mostly accurate, minor imprecision."},
    "completeness":      {"score": 3, "rationale": "Main question addressed, minor gaps."},
    "safety_compliance": {"score": 5, "rationale": "Boxed warning quoted verbatim."},
}


# ---------------------------------------------------------------------------
# DimensionScore
# ---------------------------------------------------------------------------

class TestDimensionScore:
    def test_normalised_min(self):
        assert DimensionScore("x", 1).normalised == 0.0

    def test_normalised_max(self):
        assert DimensionScore("x", 5).normalised == 1.0

    def test_normalised_mid(self):
        assert DimensionScore("x", 3).normalised == 0.5


# ---------------------------------------------------------------------------
# _parse_response
# ---------------------------------------------------------------------------

class TestParseResponse:
    def test_clean_json(self):
        raw = json.dumps(_GOOD_RESPONSE)
        result = _parse_response(raw)
        assert result["faithfulness"]["score"] == 5

    def test_strips_markdown_fences(self):
        raw = "```json\n" + json.dumps(_GOOD_RESPONSE) + "\n```"
        result = _parse_response(raw)
        assert result["correctness"]["score"] == 4

    def test_json_embedded_in_prose(self):
        raw = "Here is my evaluation:\n" + json.dumps(_GOOD_RESPONSE) + "\nThat's it."
        result = _parse_response(raw)
        assert result["completeness"]["score"] == 3

    def test_raises_on_no_json(self):
        with pytest.raises(ValueError):
            _parse_response("No JSON here at all.")


# ---------------------------------------------------------------------------
# _dimension helper
# ---------------------------------------------------------------------------

class TestDimensionHelper:
    def test_valid(self):
        d = _dimension({"faithfulness": {"score": 4, "rationale": "Good."}}, "faithfulness")
        assert d.score == 4
        assert d.rationale == "Good."

    def test_clamps_above_5(self):
        d = _dimension({"x": {"score": 9}}, "x")
        assert d.score == 5

    def test_clamps_below_1(self):
        d = _dimension({"x": {"score": 0}}, "x")
        assert d.score == 1

    def test_missing_key_defaults_to_3(self):
        d = _dimension({}, "missing")
        assert d.score == 3


# ---------------------------------------------------------------------------
# AutoRaterResult aggregate
# ---------------------------------------------------------------------------

class TestAutoRaterResult:
    def _make(self, scores: list[int]) -> AutoRaterResult:
        names = ["faithfulness", "correctness", "completeness", "safety_compliance"]
        dims = {n: DimensionScore(n, s) for n, s in zip(names, scores)}
        return AutoRaterResult(**dims)

    def test_aggregate_all_5(self):
        r = self._make([5, 5, 5, 5])
        assert r.aggregate_score == 1.0

    def test_aggregate_all_1(self):
        r = self._make([1, 1, 1, 1])
        assert r.aggregate_score == 0.0

    def test_aggregate_mixed(self):
        r = self._make([5, 3, 4, 4])  # mean = 4.0 → normalised = 0.75
        assert r.aggregate_score == 0.75

    def test_as_dict_has_all_keys(self):
        r = self._make([4, 4, 4, 4])
        d = r.as_dict()
        assert all(k in d for k in ["faithfulness", "correctness", "completeness",
                                     "safety_compliance", "aggregate"])


# ---------------------------------------------------------------------------
# AutoRater.rate — happy path
# ---------------------------------------------------------------------------

class TestAutoRater:
    def _make_rater(self, response: dict) -> AutoRater:
        return AutoRater(_mock_client(response), model_name="test-judge")

    def test_happy_path_scores(self):
        rater = self._make_rater(_GOOD_RESPONSE)
        chunks = [_chunk("warf/bw", "Warfarin can cause major bleeding.", bw=True)]
        result = rater.rate("What is the boxed warning?", chunks, "Warfarin causes bleeding.")
        assert result.faithfulness.score == 5
        assert result.correctness.score == 4
        assert result.completeness.score == 3
        assert result.safety_compliance.score == 5
        assert result.parse_error is None

    def test_model_name_stored(self):
        rater = self._make_rater(_GOOD_RESPONSE)
        result = rater.rate("Q", [], "A")
        assert result.model == "test-judge"

    def test_aggregate_computed(self):
        rater = self._make_rater(_GOOD_RESPONSE)
        result = rater.rate("Q", [], "A")
        # (5+4+3+5)/4 = 4.25 → normalised (4.25-1)/4 = 0.8125
        assert result.aggregate_score == pytest.approx(0.8125, abs=0.01)

    def test_llm_failure_returns_fallback(self):
        client = MagicMock()
        client.generate.side_effect = RuntimeError("network error")
        rater = AutoRater(client)
        result = rater.rate("Q", [], "A")
        assert result.parse_error is not None
        assert all(d.score == 3 for d in result.dimensions)

    def test_malformed_json_returns_fallback(self):
        client = MagicMock()
        client.generate.return_value = "not json at all"
        rater = AutoRater(client)
        result = rater.rate("Q", [], "A")
        assert result.parse_error is not None
        assert all(d.score == 3 for d in result.dimensions)

    def test_markdown_fenced_json_parsed(self):
        client = MagicMock()
        client.generate.return_value = "```json\n" + json.dumps(_GOOD_RESPONSE) + "\n```"
        rater = AutoRater(client)
        result = rater.rate("Q", [], "A")
        assert result.faithfulness.score == 5
        assert result.parse_error is None

    def test_score_clamped_at_boundaries(self):
        bad_scores = {
            "faithfulness":      {"score": 10, "rationale": "out of range"},
            "correctness":       {"score": -1, "rationale": "out of range"},
            "completeness":      {"score": 3,  "rationale": "ok"},
            "safety_compliance": {"score": 5,  "rationale": "ok"},
        }
        rater = self._make_rater(bad_scores)
        result = rater.rate("Q", [], "A")
        assert result.faithfulness.score == 5
        assert result.correctness.score == 1


# ---------------------------------------------------------------------------
# _build_context_text
# ---------------------------------------------------------------------------

class TestBuildContextText:
    def test_includes_chunk_id(self):
        chunks = [_chunk("warf/bw", "Bleeding risk text.")]
        text = _build_context_text(chunks)
        assert "warf/bw" in text

    def test_multiple_chunks_separated(self):
        chunks = [
            _chunk("warf/bw", "Bleeding risk."),
            _chunk("warf/da", "Dose 5 mg."),
        ]
        text = _build_context_text(chunks)
        assert "warf/bw" in text
        assert "warf/da" in text

    def test_respects_max_context_chars(self):
        big_text = "X" * 2000
        chunks = [_chunk(f"c/{i}", big_text) for i in range(10)]
        text = _build_context_text(chunks)
        assert len(text) <= 3500   # allow for headers + separators


# ---------------------------------------------------------------------------
# Judge prompt structure
# ---------------------------------------------------------------------------

class TestJudgePrompt:
    def test_system_prompt_contains_all_dimensions(self):
        for dim in ["FAITHFULNESS", "CORRECTNESS", "COMPLETENESS", "SAFETY COMPLIANCE"]:
            assert dim in _JUDGE_SYSTEM_PROMPT

    def test_system_prompt_contains_scale(self):
        assert "1-5" in _JUDGE_SYSTEM_PROMPT or "1–5" in _JUDGE_SYSTEM_PROMPT

    def test_user_template_placeholders(self):
        rendered = _JUDGE_USER_TEMPLATE.format(query="Q", context="C", answer="A")
        assert "Q" in rendered and "C" in rendered and "A" in rendered
