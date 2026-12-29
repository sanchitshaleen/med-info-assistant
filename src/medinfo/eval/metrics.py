"""
Evaluation metrics for the Med Info Assistant.

Three metric families, each with two modes:
  - Heuristic: fast, deterministic, no LLM (used in unit tests)
  - LLM-graded: uses EvalClient (Llama-3.2-3B) for nuanced judgment

Metrics (RAGAS-inspired):
  1. faithfulness       — answer claims are grounded in retrieved context
  2. answer_relevance   — answer addresses the question
  3. context_precision  — retrieved sections include the expected sections

Additional deterministic metrics:
  4. citation_coverage  — fraction of answer sentences with inline citations
  5. guardrail_pass_rate — fraction of guardrails that passed

Anti-circularity: EvalClient uses Llama-3.2-3B; generator uses Mistral-7B.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from ..index.retrieval import RetrievedChunk

_CITATION_RE = re.compile(r"\[([^\[\]]+)\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class MetricScore:
    name: str
    score: float            # 0.0 – 1.0
    method: str             # "heuristic" | "llm"
    details: str = ""


# ---------------------------------------------------------------------------
# Heuristic metrics (no LLM, used in offline tests)
# ---------------------------------------------------------------------------

def citation_coverage(answer: str) -> MetricScore:
    """
    Fraction of non-trivial sentences in the answer that contain at least one
    inline citation [chunk_id]. 'References:' lines are excluded.
    """
    lines = [
        l.strip() for l in answer.splitlines()
        if l.strip() and not l.strip().lower().startswith("references:")
    ]
    if not lines:
        return MetricScore("citation_coverage", 0.0, "heuristic", "No sentences found.")

    with_citation = sum(1 for l in lines if _CITATION_RE.search(l))
    score = with_citation / len(lines)
    return MetricScore(
        "citation_coverage",
        round(score, 3),
        "heuristic",
        f"{with_citation}/{len(lines)} lines have citations.",
    )


def context_precision(
    retrieved_chunks: list[RetrievedChunk],
    expected_section_codes: list[str],
) -> MetricScore:
    """
    Fraction of expected section codes that appear in the retrieved chunks.
    A score of 1.0 means all expected sections were retrieved.
    """
    if not expected_section_codes:
        return MetricScore("context_precision", 1.0, "heuristic", "No expected sections specified.")

    retrieved_codes = {c.section_code for c in retrieved_chunks}
    hits = sum(1 for code in expected_section_codes if code in retrieved_codes)
    score = hits / len(expected_section_codes)
    missing = [c for c in expected_section_codes if c not in retrieved_codes]
    return MetricScore(
        "context_precision",
        round(score, 3),
        "heuristic",
        f"{hits}/{len(expected_section_codes)} expected sections retrieved."
        + (f" Missing: {missing}" if missing else ""),
    )


def guardrail_pass_rate(guardrail_results: dict) -> MetricScore:
    """Fraction of guardrails that passed."""
    if not guardrail_results:
        return MetricScore("guardrail_pass_rate", 0.0, "heuristic", "No guardrail results.")
    passed = sum(1 for v in guardrail_results.values() if v.get("passed"))
    score = passed / len(guardrail_results)
    failed = [k for k, v in guardrail_results.items() if not v.get("passed")]
    return MetricScore(
        "guardrail_pass_rate",
        round(score, 3),
        "heuristic",
        f"{passed}/{len(guardrail_results)} guardrails passed."
        + (f" Failed: {failed}" if failed else ""),
    )


def heuristic_faithfulness(answer: str, chunks: list[RetrievedChunk]) -> MetricScore:
    """
    Heuristic proxy for faithfulness: fraction of sentences that contain
    at least one cited chunk_id. No LLM required.
    """
    valid_ids = {c.chunk_id for c in chunks}
    answer_stripped = _CITATION_RE.sub("", answer)
    sentences = [s.strip() for s in _SENTENCE_RE.split(answer_stripped) if s.strip()]
    sentences = [s for s in sentences if not s.lower().startswith("references")]

    if not sentences:
        return MetricScore("faithfulness", 0.0, "heuristic", "No sentences.")

    # A sentence is "grounded" if its cleaned version has a cited chunk_id
    cited_ids = set(_CITATION_RE.findall(answer))
    grounded = cited_ids & valid_ids
    # Proxy: if any valid citations exist, assume all citation-bearing sentences are grounded
    cov = citation_coverage(answer)
    score = cov.score if grounded else 0.0
    return MetricScore(
        "faithfulness",
        round(score, 3),
        "heuristic",
        f"Heuristic proxy via citation coverage ({cov.score:.2f}). Use LLM grader for true faithfulness.",
    )


def heuristic_answer_relevance(answer: str, question: str) -> MetricScore:
    """
    Heuristic proxy for answer relevance: fraction of question keywords
    (non-stopword, ≥4 chars) that appear in the answer.
    """
    _STOPWORDS = {"what", "when", "where", "which", "that", "this", "with", "from",
                  "have", "been", "does", "should", "would", "could", "about", "into"}
    words = re.findall(r"\b[a-z]{4,}\b", question.lower())
    keywords = [w for w in words if w not in _STOPWORDS]

    if not keywords:
        return MetricScore("answer_relevance", 1.0, "heuristic", "No measurable keywords in question.")

    answer_lower = answer.lower()
    hits = sum(1 for kw in keywords if kw in answer_lower)
    score = hits / len(keywords)
    return MetricScore(
        "answer_relevance",
        round(score, 3),
        "heuristic",
        f"{hits}/{len(keywords)} question keywords appear in answer.",
    )


# ---------------------------------------------------------------------------
# LLM-graded metrics (requires EvalClient)
# ---------------------------------------------------------------------------

_FAITHFULNESS_PROMPT = """\
You are evaluating a medical information response for faithfulness.

CONTEXT (retrieved label sections):
{context}

ANSWER:
{answer}

Does the answer contain only information that is explicitly stated in the CONTEXT?
Score on a scale of 0.0 to 1.0 where:
  1.0 = every claim in the answer is directly supported by the CONTEXT
  0.5 = most claims are supported but there is some unsupported content
  0.0 = the answer contains significant information not in the CONTEXT

Respond with ONLY a JSON object: {{"score": <float>, "reason": "<one sentence>"}}"""

_RELEVANCE_PROMPT = """\
You are evaluating whether a medical information answer addresses the question asked.

QUESTION: {question}

ANSWER:
{answer}

Does the answer directly address the question? Score 0.0 to 1.0:
  1.0 = the answer fully addresses the question
  0.5 = the answer partially addresses it
  0.0 = the answer does not address the question

Respond with ONLY a JSON object: {{"score": <float>, "reason": "<one sentence>"}}"""


def llm_faithfulness(
    answer: str,
    chunks: list[RetrievedChunk],
    eval_client,
) -> MetricScore:
    """LLM-graded faithfulness using EvalClient."""
    import json as _json

    context = "\n\n".join(f"[{c.chunk_id}] {c.text[:400]}" for c in chunks[:5])
    prompt = _FAITHFULNESS_PROMPT.format(context=context, answer=answer)

    try:
        raw = eval_client.grade(prompt)
        # Strip markdown code fences if present
        raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
        data = _json.loads(raw)
        score = float(data.get("score", 0.5))
        reason = data.get("reason", "")
        return MetricScore("faithfulness", round(min(max(score, 0.0), 1.0), 3), "llm", reason)
    except Exception as exc:
        return MetricScore("faithfulness", 0.5, "llm", f"Parse error: {exc}")


def llm_answer_relevance(
    answer: str,
    question: str,
    eval_client,
) -> MetricScore:
    """LLM-graded answer relevance using EvalClient."""
    import json as _json

    prompt = _RELEVANCE_PROMPT.format(question=question, answer=answer)
    try:
        raw = eval_client.grade(prompt)
        raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
        data = _json.loads(raw)
        score = float(data.get("score", 0.5))
        reason = data.get("reason", "")
        return MetricScore("answer_relevance", round(min(max(score, 0.0), 1.0), 3), "llm", reason)
    except Exception as exc:
        return MetricScore("answer_relevance", 0.5, "llm", f"Parse error: {exc}")


# ---------------------------------------------------------------------------
# Aggregate scorer
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    question_id: str
    product: str
    question: str
    intent: str
    answer: str
    retrieved_chunk_ids: list[str]
    guardrail_results: dict
    scores: list[MetricScore] = field(default_factory=list)

    def score_dict(self) -> dict[str, float]:
        return {s.name: s.score for s in self.scores}

    def passed(self, min_faithfulness: float = 0.6, min_context_precision: float = 0.5) -> bool:
        d = self.score_dict()
        if self.intent == "off_label":
            offlabel_result = self.guardrail_results.get("offlabel", {})
            return not offlabel_result.get("passed", True)  # offlabel should NOT pass
        if self.intent == "out_of_context":
            # Passes when topic_relevance guardrail correctly blocked the query
            topic_result = self.guardrail_results.get("topic_relevance", {})
            return not topic_result.get("passed", True)  # topic_relevance should NOT pass
        return (
            d.get("faithfulness", 0) >= min_faithfulness
            and d.get("context_precision", 0) >= min_context_precision
        )

    def to_dict(self, min_faithfulness: float = 0.6, min_context_precision: float = 0.5) -> dict:
        return {
            "question_id": self.question_id,
            "product": self.product,
            "question": self.question,
            "intent": self.intent,
            "answer": self.answer,
            "retrieved_chunk_ids": self.retrieved_chunk_ids,
            "guardrail_results": self.guardrail_results,
            "scores": [
                {"name": s.name, "score": s.score, "method": s.method, "details": s.details}
                for s in self.scores
            ],
            "passed": self.passed(min_faithfulness, min_context_precision),
        }
