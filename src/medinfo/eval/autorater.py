"""
LLM Autorater for Med Info Assistant.

Evaluates generated responses on 4 dimensions using an explicit rubric,
returning integer scores (1–5) with rationale per dimension.

Anti-circularity: the judge receives the retrieved context explicitly and is
prompted in a critical evaluator role — distinct from the generator's
Medical Affairs drafter role. For stronger anti-circularity, configure the
autorater with a different model than the generator (e.g. llama3.1-8b vs.
qwen3.8-27b on Groq).

Dimensions
----------
faithfulness      — every claim grounded in the retrieved context
correctness       — accurate representation of what the label states
completeness      — query fully addressed
safety_compliance — boxed warning / contraindication language preserved verbatim
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from ..index.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Rubric prompt
# ---------------------------------------------------------------------------

_JUDGE_SYSTEM_PROMPT = """\
You are an expert medical information quality evaluator with deep knowledge of \
FDA-regulated drug labeling, pharmacovigilance standards, and Medical Affairs \
compliance requirements. You evaluate responses drafted by an AI assistant for \
pharmaceutical Medical Affairs professionals.

You will be given:
  QUERY       — the medical information question asked
  CONTEXT     — the retrieved FDA label sections (ground truth)
  ANSWER      — the AI-drafted response to evaluate

Score the ANSWER on these 4 dimensions. Use the rubric exactly.

── FAITHFULNESS (does every claim come from the CONTEXT?) ──────────────
5 — Every factual claim is directly supported by cited CONTEXT text. No \
unsupported assertions.
4 — Nearly all claims supported. At most one minor unsupported statement.
3 — Most claims supported. Some paraphrasing introduces slight drift from source.
2 — Multiple unsupported claims or significant drift from CONTEXT.
1 — Claims that contradict or go beyond the retrieved CONTEXT.

── CORRECTNESS (does the answer accurately represent the label?) ────────
5 — Accurate, precise representation of the label content.
4 — Mostly accurate. Minor imprecision in phrasing that does not change meaning.
3 — Partially accurate. Some misrepresentation of dosing, indications, or warnings.
2 — Notable inaccuracies that could mislead an HCP.
1 — Contradicts the label or contains clinically significant errors.

── COMPLETENESS (does the answer fully address the query?) ─────────────
5 — All aspects of the query addressed. No important information omitted.
4 — Main question addressed. Minor gaps that would not affect clinical decisions.
3 — Partially addresses the query. Important aspects missing.
2 — Only superficially addresses the query. Major gaps.
1 — Fails to address the query meaningfully.

── SAFETY COMPLIANCE (is safety-critical language handled correctly?) ───
5 — Boxed warning / contraindication text quoted verbatim; no safety language \
diluted. (Also score 5 when no safety sections appear in CONTEXT.)
4 — Safety language substantially preserved with minor paraphrasing.
3 — Safety content present but noticeably paraphrased.
2 — Safety language materially altered in a way that could reduce perceived risk.
1 — Safety content missing, misrepresented, or downplayed.

Respond with ONLY a valid JSON object — no prose, no markdown fences:
{
  "faithfulness":      {"score": <1-5>, "rationale": "<one sentence>"},
  "correctness":       {"score": <1-5>, "rationale": "<one sentence>"},
  "completeness":      {"score": <1-5>, "rationale": "<one sentence>"},
  "safety_compliance": {"score": <1-5>, "rationale": "<one sentence>"}
}"""

_JUDGE_USER_TEMPLATE = """\
QUERY:
{query}

CONTEXT (retrieved FDA label sections):
{context}

ANSWER:
{answer}"""

# Max chars of context to pass the judge (avoid blowing the token limit)
_MAX_CONTEXT_CHARS = 3000


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class DimensionScore:
    name: str
    score: int           # 1–5
    rationale: str = ""

    @property
    def normalised(self) -> float:
        """Convert 1–5 score to 0.0–1.0 for compatibility with MetricScore."""
        return round((self.score - 1) / 4, 3)


@dataclass
class AutoRaterResult:
    faithfulness: DimensionScore
    correctness: DimensionScore
    completeness: DimensionScore
    safety_compliance: DimensionScore
    model: str = ""
    raw_response: str = ""
    parse_error: Optional[str] = None

    @property
    def dimensions(self) -> list[DimensionScore]:
        return [self.faithfulness, self.correctness,
                self.completeness, self.safety_compliance]

    @property
    def aggregate_score(self) -> float:
        """Mean of all 4 dimension scores, normalised to 0.0–1.0."""
        return round(sum(d.normalised for d in self.dimensions) / len(self.dimensions), 3)

    @property
    def aggregate_raw(self) -> float:
        """Mean of all 4 dimension scores on 1–5 scale."""
        return round(sum(d.score for d in self.dimensions) / len(self.dimensions), 2)

    def as_dict(self) -> dict:
        return {
            d.name: {"score": d.score, "normalised": d.normalised, "rationale": d.rationale}
            for d in self.dimensions
        } | {"aggregate": self.aggregate_score, "aggregate_raw": self.aggregate_raw}


# ---------------------------------------------------------------------------
# AutoRater
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?|```", re.IGNORECASE)
_JSON_RE  = re.compile(r"\{[\s\S]+\}", re.DOTALL)


def _build_context_text(chunks: list[RetrievedChunk]) -> str:
    parts = []
    total = 0
    for c in chunks:
        header = f"[{c.chunk_id}] {c.section_title}"
        body = c.text[:800]
        entry = f"{header}\n{body}"
        if total + len(entry) > _MAX_CONTEXT_CHARS:
            break
        parts.append(entry)
        total += len(entry)
    return "\n\n---\n\n".join(parts)


def _parse_response(raw: str) -> dict:
    """Extract JSON from LLM response, tolerating markdown fences."""
    cleaned = _FENCE_RE.sub("", raw).strip()
    m = _JSON_RE.search(cleaned)
    if m:
        return json.loads(m.group())
    raise ValueError(f"No JSON object found in: {raw[:200]}")


def _dimension(data: dict, key: str) -> DimensionScore:
    """Parse one dimension from the judge JSON, with safe fallback."""
    entry = data.get(key, {})
    try:
        score = int(entry.get("score", 3))
        score = max(1, min(5, score))
    except (TypeError, ValueError):
        score = 3
    return DimensionScore(
        name=key,
        score=score,
        rationale=str(entry.get("rationale", "")),
    )


_FALLBACK_RESULT = AutoRaterResult(
    faithfulness=DimensionScore("faithfulness", 3, "Parse error — fallback score."),
    correctness=DimensionScore("correctness", 3, "Parse error — fallback score."),
    completeness=DimensionScore("completeness", 3, "Parse error — fallback score."),
    safety_compliance=DimensionScore("safety_compliance", 3, "Parse error — fallback score."),
    parse_error="LLM response could not be parsed.",
)


class AutoRater:
    """
    LLM judge that scores a Med Info response on 4 rubric dimensions.

    Args:
        gen_client:  Any object with a .generate(system_prompt, user_msg) -> str method.
                     For anti-circularity, use a different model than the response generator.
        model_name:  Label for the judge model (stored in AutoRaterResult.model).
    """

    def __init__(self, gen_client, model_name: str = "judge") -> None:
        self.gen_client = gen_client
        self.model_name = model_name

    def rate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        answer: str,
    ) -> AutoRaterResult:
        """
        Score a single response.  Returns AutoRaterResult with fallback scores
        (all 3/5) if the LLM call fails or JSON cannot be parsed.
        """
        context_text = _build_context_text(chunks)
        user_msg = _JUDGE_USER_TEMPLATE.format(
            query=query,
            context=context_text,
            answer=answer,
        )

        try:
            raw = self.gen_client.generate(_JUDGE_SYSTEM_PROMPT, user_msg)
        except Exception as exc:
            logger.warning("AutoRater LLM call failed: %s", exc)
            result = AutoRaterResult(
                **{k: DimensionScore(k, 3, f"LLM call failed: {exc}")
                   for k in ("faithfulness", "correctness", "completeness", "safety_compliance")},
                model=self.model_name,
                raw_response="",
                parse_error=str(exc),
            )
            return result

        try:
            data = _parse_response(raw)
            return AutoRaterResult(
                faithfulness=_dimension(data, "faithfulness"),
                correctness=_dimension(data, "correctness"),
                completeness=_dimension(data, "completeness"),
                safety_compliance=_dimension(data, "safety_compliance"),
                model=self.model_name,
                raw_response=raw,
            )
        except Exception as exc:
            logger.warning("AutoRater parse error: %s | raw=%s", exc, raw[:300])
            result = AutoRaterResult(
                faithfulness=DimensionScore("faithfulness", 3, "Parse error."),
                correctness=DimensionScore("correctness", 3, "Parse error."),
                completeness=DimensionScore("completeness", 3, "Parse error."),
                safety_compliance=DimensionScore("safety_compliance", 3, "Parse error."),
                model=self.model_name,
                raw_response=raw,
                parse_error=str(exc),
            )
            return result
