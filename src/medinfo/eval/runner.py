"""
Evaluation runner for Milestone 4.

Loads the golden Q&A set, runs the full pipeline on each question,
scores every answer with both heuristic and LLM-graded metrics,
and prints an acceptance report.

Offline mode (--heuristic-only):
  Uses only citation_coverage, context_precision, guardrail_pass_rate.
  No Ollama required.

Online mode (default):
  Also runs LLM-graded faithfulness and answer_relevance via EvalClient.
  Requires Ollama + mistral + llama3.2 + nomic-embed-text.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml

from ..generate.pipeline import AnswerResult, MedInfoPipeline
from ..index.retrieval import RetrievedChunk
from ..models import Inquiry, RequesterType
from .autorater import AutoRater, AutoRaterResult
from .metrics import (
    EvalResult,
    MetricScore,
    citation_coverage,
    context_precision,
    guardrail_pass_rate,
    heuristic_answer_relevance,
    heuristic_faithfulness,
    llm_answer_relevance,
    llm_faithfulness,
)

logger = logging.getLogger(__name__)

GOLDEN_PATH = Path(__file__).parents[3] / "data" / "golden" / "golden_qa.yaml"
PASS_THRESHOLD_FAITHFULNESS = 0.6
PASS_THRESHOLD_CONTEXT = 0.5
MILESTONE4_PASS_RATE = 0.75   # fraction of questions that must pass


def load_golden(path: Path = GOLDEN_PATH) -> list[dict]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return data.get("questions", [])


def _requester_type(raw: str) -> RequesterType:
    mapping = {"hcp": RequesterType.HCP, "consumer": RequesterType.CONSUMER}
    return mapping.get(raw.lower(), RequesterType.UNKNOWN)


def run_evaluation(
    pipeline: MedInfoPipeline,
    golden_path: Path = GOLDEN_PATH,
    heuristic_only: bool = False,
    eval_client=None,
    autorater: Optional[AutoRater] = None,
    limit: Optional[int] = None,
    intent_filter: Optional[str] = None,
) -> list[EvalResult]:
    """
    Run the evaluation on the golden set.

    Args:
        pipeline:       Configured MedInfoPipeline.
        heuristic_only: Skip LLM-graded metrics.
        eval_client:    EvalClient instance (required unless heuristic_only).
        limit:          Max questions to evaluate (None = all).
        intent_filter:  Only evaluate questions with this intent ("on_label" / "off_label").
    """
    questions = load_golden(golden_path)
    if intent_filter:
        questions = [q for q in questions if q.get("intent") == intent_filter]
    if limit:
        questions = questions[:limit]

    results: list[EvalResult] = []

    for q in questions:
        qid = q["id"]
        product = q["product"]
        question_text = q["question"]
        intent = q.get("intent", "on_label")
        expected_codes = q.get("expected_section_codes", [])
        requester = _requester_type(q.get("requester_type", "hcp"))

        logger.info("Evaluating %s — %s", qid, product)

        inquiry = Inquiry(
            inquiry_id=str(uuid.uuid4()),
            user_id="eval_runner",
            received_at=datetime.now(timezone.utc).isoformat(),
            text=question_text,
            requester_type=requester,
            unsolicited=False,
            product=product,
            jurisdiction=q.get("jurisdiction", "US"),
        )

        try:
            answer_result: AnswerResult = pipeline.answer(inquiry)
        except Exception as exc:
            logger.error("Pipeline error for %s: %s", qid, exc)
            continue

        # Collect scores
        scores: list[MetricScore] = [
            citation_coverage(answer_result.answer),
            context_precision(answer_result.chunks, expected_codes),
            guardrail_pass_rate(answer_result.guardrail_results),
            heuristic_faithfulness(answer_result.answer, answer_result.chunks),
            heuristic_answer_relevance(answer_result.answer, question_text),
        ]

        if not heuristic_only and eval_client is not None:
            scores.append(llm_faithfulness(answer_result.answer, answer_result.chunks, eval_client))
            scores.append(llm_answer_relevance(answer_result.answer, question_text, eval_client))

        # Autorater: 4-dimension rubric scoring (independent of eval_client)
        autorater_result: Optional[AutoRaterResult] = None
        if autorater is not None:
            autorater_result = autorater.rate(
                query=question_text,
                chunks=answer_result.chunks,
                answer=answer_result.answer,
            )
            # Add each dimension as a MetricScore for aggregation/reporting
            for dim in autorater_result.dimensions:
                scores.append(MetricScore(
                    name=f"ar_{dim.name}",
                    score=dim.normalised,
                    method="autorater",
                    details=f"{dim.score}/5 — {dim.rationale}",
                ))
            scores.append(MetricScore(
                name="ar_aggregate",
                score=autorater_result.aggregate_score,
                method="autorater",
                details=f"{autorater_result.aggregate_raw:.1f}/5 mean across 4 dimensions",
            ))

        # Use LLM scores when available, otherwise heuristic
        final_scores = {}
        for s in scores:
            # LLM score overrides heuristic for the same metric name
            if s.name not in final_scores or s.method == "llm":
                final_scores[s.name] = s

        eval_result = EvalResult(
            question_id=qid,
            product=product,
            question=question_text,
            intent=intent,
            answer=answer_result.answer,
            retrieved_chunk_ids=[c.chunk_id for c in answer_result.chunks],
            guardrail_results=answer_result.guardrail_results,
            scores=list(final_scores.values()),
        )
        results.append(eval_result)

    return results


def print_report(results: list[EvalResult], heuristic_only: bool = False) -> None:
    """Print the Milestone 4 acceptance report."""
    if not results:
        print("No results to report.")
        return

    total = len(results)
    passed = sum(1 for r in results if r.passed(
        PASS_THRESHOLD_FAITHFULNESS, PASS_THRESHOLD_CONTEXT
    ))

    # Aggregate scores
    metric_names = [s.name for s in results[0].scores] if results else []
    agg: dict[str, list[float]] = {m: [] for m in metric_names}
    for r in results:
        for s in r.scores:
            agg.setdefault(s.name, []).append(s.score)
    avg = {m: sum(v) / len(v) for m, v in agg.items() if v}

    print("\n" + "=" * 72)
    print("MILESTONE 4 — EVALUATION REPORT")
    mode = "(heuristic-only)" if heuristic_only else "(with LLM grading)"
    print(f"Mode: {mode}")
    print("=" * 72)

    print(f"\n{'ID':<8} {'Product':<24} {'Intent':<10} {'Faith':>6} {'CtxP':>6} {'GR':>6} {'Pass'}")
    print("-" * 72)
    for r in results:
        d = r.score_dict()
        faith = d.get("faithfulness", d.get("citation_coverage", 0))
        ctx   = d.get("context_precision", 0)
        gr    = d.get("guardrail_pass_rate", 0)
        ok    = "PASS" if r.passed(PASS_THRESHOLD_FAITHFULNESS, PASS_THRESHOLD_CONTEXT) else "FAIL"
        print(f"{r.question_id:<8} {r.product[:23]:<24} {r.intent[:9]:<10} "
              f"{faith:>6.2f} {ctx:>6.2f} {gr:>6.2f} {ok}")

    print("-" * 72)
    print(f"\nAggregate scores:")
    for m, v in sorted(avg.items()):
        print(f"  {m:<25} {v:.3f}")

    milestone_pass = passed / total >= MILESTONE4_PASS_RATE
    print(f"\nQuestions passed: {passed}/{total} ({100*passed/total:.0f}%)")
    print(f"Milestone 4 target: ≥{int(MILESTONE4_PASS_RATE*100)}% questions passing")
    print(f"Milestone 4 status: {'PASS ✓' if milestone_pass else 'FAIL ✗'}")
    print("=" * 72)
