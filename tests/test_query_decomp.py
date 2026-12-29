"""
Tests for multi-agentic query decomposition (Milestone 6).
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from medinfo.index.query_decomp import decompose_query, _MAX_SUBQUERIES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _gen_client(response: str) -> MagicMock:
    client = MagicMock()
    client.generate.return_value = response
    return client


# ---------------------------------------------------------------------------
# decompose_query — happy paths
# ---------------------------------------------------------------------------

class TestDecomposeQueryHappyPath:
    def test_single_focused_query_returned_as_is(self):
        client = _gen_client('["What is the dosage of tacrolimus?"]')
        result = decompose_query("What is the dosage of tacrolimus?", "Tacrolimus", client)
        assert result == ["What is the dosage of tacrolimus?"]

    def test_multi_aspect_query_split(self):
        response = json.dumps([
            "What are the drug interactions with strong CYP3A4 inhibitors?",
            "What are the drug interactions with strong CYP3A4 inducers?",
        ])
        client = _gen_client(response)
        result = decompose_query(
            "What are the drug interactions with CYP3A4 inhibitors and inducers?",
            "Tacrolimus",
            client,
        )
        assert len(result) == 2
        assert all(isinstance(q, str) for q in result)

    def test_caps_at_max_subqueries(self):
        # LLM returns 5 items — should be capped at _MAX_SUBQUERIES
        many = [f"Sub-question {i}" for i in range(5)]
        client = _gen_client(json.dumps(many))
        result = decompose_query("Complex question", "Prograf", client)
        assert len(result) <= _MAX_SUBQUERIES

    def test_strips_markdown_fences(self):
        raw = '```json\n["Sub-Q A", "Sub-Q B"]\n```'
        client = _gen_client(raw)
        result = decompose_query("Multi-aspect query", "Tacrolimus", client)
        assert result == ["Sub-Q A", "Sub-Q B"]

    def test_strips_whitespace_from_subqueries(self):
        client = _gen_client('["  Q1  ", " Q2 "]')
        result = decompose_query("Question", "Drug", client)
        assert result == ["Q1", "Q2"]

    def test_empty_strings_filtered_out(self):
        client = _gen_client('["Q1", "", "Q3"]')
        result = decompose_query("Question", "Drug", client)
        assert "" not in result
        assert "Q1" in result
        assert "Q3" in result


# ---------------------------------------------------------------------------
# decompose_query — fallback on errors
# ---------------------------------------------------------------------------

class TestDecomposeQueryFallback:
    def test_fallback_on_invalid_json(self):
        client = _gen_client("not json at all")
        original = "What is the dosage?"
        result = decompose_query(original, "Drug", client)
        assert result == [original]

    def test_fallback_on_non_list_json(self):
        client = _gen_client('{"key": "value"}')
        original = "What is the dosage?"
        result = decompose_query(original, "Drug", client)
        assert result == [original]

    def test_fallback_on_list_of_non_strings(self):
        client = _gen_client('[1, 2, 3]')
        original = "What is the dosage?"
        result = decompose_query(original, "Drug", client)
        assert result == [original]

    def test_fallback_on_generate_exception(self):
        client = MagicMock()
        client.generate.side_effect = RuntimeError("network error")
        original = "What are the contraindications?"
        result = decompose_query(original, "Drug", client)
        assert result == [original]

    def test_fallback_on_empty_result_list(self):
        client = _gen_client('[]')
        original = "What is the dosage?"
        result = decompose_query(original, "Drug", client)
        assert result == [original]

    def test_fallback_on_all_whitespace_strings(self):
        client = _gen_client('["   ", "  "]')
        original = "What is the half-life?"
        result = decompose_query(original, "Drug", client)
        assert result == [original]


# ---------------------------------------------------------------------------
# decompose_query — LLM prompt construction
# ---------------------------------------------------------------------------

class TestDecomposeQueryPrompt:
    def test_product_name_in_prompt(self):
        client = _gen_client('["Q1"]')
        decompose_query("Question", "Tacrolimus", client)
        call_args = client.generate.call_args
        _, user_msg = call_args[0]
        assert "Tacrolimus" in user_msg

    def test_question_in_prompt(self):
        client = _gen_client('["Q1"]')
        question = "What are the renal dosing guidelines?"
        decompose_query(question, "Drug", client)
        call_args = client.generate.call_args
        _, user_msg = call_args[0]
        assert question in user_msg

    def test_max_subqueries_in_prompt(self):
        client = _gen_client('["Q1"]')
        decompose_query("Question", "Drug", client)
        call_args = client.generate.call_args
        _, user_msg = call_args[0]
        assert str(_MAX_SUBQUERIES) in user_msg
