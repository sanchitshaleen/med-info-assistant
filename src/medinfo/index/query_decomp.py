"""
Query decomposition for multi-aspect medical questions.

A lightweight LLM call splits a complex query into focused sub-queries.
Each sub-query is retrieved independently; results are merged and
deduplicated before the generation step.

Example:
    "What are the drug interactions and dosing adjustments for renal impairment?"
    →  ["What are the drug interactions for tacrolimus?",
        "What are the dosing adjustments for renal impairment for tacrolimus?"]

If the question is already focused, the LLM returns a single-element list
and retrieval proceeds as normal (no overhead beyond the small decomp call).
"""
from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..generate.llm import GenerationClient

logger = logging.getLogger(__name__)

_MAX_SUBQUERIES = 3

_DECOMP_SYSTEM = """\
You are a query decomposition assistant for a medical information RAG system.

Your job: given a medical question about a drug, split it into focused sub-questions
ONLY if it asks about multiple distinct aspects (e.g. drug interactions AND dosing).
If the question is already focused on one aspect, return it unchanged.

Output ONLY a valid JSON array of strings — no explanation, no markdown fences."""


def decompose_query(
    question: str,
    product: str,
    gen_client: "GenerationClient",
) -> list[str]:
    """
    Return a list of focused sub-queries for `question`.

    Returns [question] unchanged on any error or if the question is already focused.
    Never returns more than _MAX_SUBQUERIES elements.
    """
    prompt = (
        f"Drug: {product}\n"
        f"Question: {question}\n\n"
        f"Return up to {_MAX_SUBQUERIES} focused sub-questions as a JSON array. "
        "Single-element array if already focused."
    )
    try:
        raw = gen_client.generate(_DECOMP_SYSTEM, prompt)
        # Strip markdown fences the model might add
        cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        sub_qs = json.loads(cleaned)
        if isinstance(sub_qs, list) and all(isinstance(q, str) for q in sub_qs):
            result = [q.strip() for q in sub_qs if q.strip()][:_MAX_SUBQUERIES]
            if result:
                logger.info(
                    "Decomposed %r into %d sub-queries: %s",
                    question[:60], len(result), result,
                )
                return result
    except Exception as exc:
        logger.warning("Query decomposition failed (%s) — using original query", exc)
    return [question]
