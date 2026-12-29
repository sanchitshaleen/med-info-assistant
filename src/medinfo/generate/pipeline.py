"""
Generation pipeline — orchestrates retrieve → prompt → generate → guardrails → audit.

The AE screen runs in a background thread (never blocks the answer).
All retrieval filters are applied in SQL; nothing is filtered in the prompt or here.

Usage:
    pipeline = MedInfoPipeline(store, embed_client, gen_client)
    result = pipeline.answer(inquiry)
"""
from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from ..index.embed import EmbeddingClient
from ..index.query_decomp import decompose_query
from ..index.retrieval import HybridRetriever, RetrievedChunk
from ..index.store import Store
from ..models import AuditRecord, Inquiry
from .guardrails import run_all as run_guardrails, topic_relevance as _topic_guard
from .llm import GenerationClient
from .prompt import build_user_message, load_system_prompt

logger = logging.getLogger(__name__)

_AE_KEYWORDS = frozenset([
    "adverse", "side effect", "reaction", "toxicity", "poisoning",
    "overdose", "death", "fatal", "serious", "hospitali", "emergency",
])


@dataclass
class AnswerResult:
    inquiry_id: str
    answer: str
    chunks: list[RetrievedChunk]
    guardrail_results: dict
    ae_flagged: bool
    ae_future: Optional[Future] = field(default=None, repr=False)

    def all_guardrails_passed(self) -> bool:
        return all(v["passed"] for v in self.guardrail_results.values())


def _screen_ae(inquiry_text: str) -> bool:
    """
    Fast keyword-based AE screen (runs in background thread).
    Returns True if the inquiry should be escalated to pharmacovigilance.
    In production this would call a proper NLP classifier.
    """
    lower = inquiry_text.lower()
    hits = [kw for kw in _AE_KEYWORDS if kw in lower]
    if hits:
        logger.info("AE screen flagged: %s", hits)
        return True
    return False


class MedInfoPipeline:
    """
    End-to-end pipeline for a single medical information inquiry.

    Args:
        store:       Open Store with vec extension loaded.
        embed_client: EmbeddingClient (nomic-embed-text).
        gen_client:  GenerationClient (Mistral-7B).
        top_k:       Number of chunks to retrieve (default 8).
        prompt_version: Which system prompt to load.
    """

    def __init__(
        self,
        store: Store,
        embed_client: EmbeddingClient,
        gen_client: GenerationClient,
        top_k: int = 8,
        prompt_version: str = "1.0.0",
        use_decomposition: bool = True,
    ) -> None:
        self.retriever = HybridRetriever(store, embed_client, top_k=top_k)
        self.gen_client = gen_client
        self.system_prompt = load_system_prompt(prompt_version)
        self.prompt_version = prompt_version
        self.use_decomposition = use_decomposition
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ae-screen")

    def answer(self, inquiry: Inquiry) -> AnswerResult:
        """
        Process one inquiry end-to-end.

        1. Retrieve relevant chunks (hybrid search, filters in SQL).
        2. Fire AE screen in background (never blocks).
        3. Build prompt and call LLM.
        4. Run all 5 guardrails on the answer.
        5. Return AnswerResult (AE result available via ae_future.result()).
        """
        ts_received = datetime.now(timezone.utc)
        inquiry_id = inquiry.inquiry_id or str(uuid.uuid4())
        product = getattr(inquiry, "product", "")
        jurisdiction_val = getattr(inquiry, "jurisdiction", "US")

        # 0. Topic gate — refuse off-topic queries before retrieval or LLM call
        topic_check = _topic_guard(inquiry.text, drug_name=product)
        if not topic_check["passed"]:
            logger.info("Off-topic query blocked for inquiry %s: %s", inquiry_id, inquiry.text[:80])
            canned = (
                f"I can only answer medical information questions about "
                f"{product or 'the specified drug'} based on its approved labeling."
            )
            guardrail_results = {
                "citations":       {"passed": False, "details": "No answer generated — off-topic query."},
                "verbatim":        {"passed": True,  "details": "N/A"},
                "numbers":         {"passed": True,  "details": "N/A"},
                "offlabel":        {"passed": True,  "details": "N/A"},
                "jurisdiction":    {"passed": True,  "details": "N/A"},
                "topic_relevance": topic_check,
            }
            return AnswerResult(
                inquiry_id=inquiry_id,
                answer=canned,
                chunks=[],
                guardrail_results=guardrail_results,
                ae_flagged=False,
            )

        # 1. Retrieve — multi-product × multi-subquery decomposition
        products_list = inquiry.products if inquiry.products else [product]
        per_product_k = max(1, self.retriever.top_k // len(products_list))
        seen_ids: set[str] = set()
        chunks: list[RetrievedChunk] = []
        n_subqueries_total = 0

        for prod in products_list:
            if self.use_decomposition:
                sub_queries = decompose_query(inquiry.text, prod, self.gen_client)
            else:
                sub_queries = [inquiry.text]

            n_subqueries_total += len(sub_queries)
            per_query_k = max(1, per_product_k // len(sub_queries))

            for sq in sub_queries:
                for chunk in self.retriever.retrieve(sq, product=prod, jurisdiction=jurisdiction_val, top_k=per_query_k):
                    if chunk.chunk_id not in seen_ids:
                        seen_ids.add(chunk.chunk_id)
                        chunks.append(chunk)

        chunks = chunks[: self.retriever.top_k]

        if len(products_list) > 1 or n_subqueries_total > len(products_list):
            logger.info(
                "Retrieved for %d product(s) / %d sub-queries → %d unique chunks for inquiry %s",
                len(products_list), n_subqueries_total, len(chunks), inquiry_id,
            )
        if not chunks:
            logger.warning("No chunks retrieved for inquiry %s", inquiry_id)

        # 2. AE screen (background)
        ae_future = self._executor.submit(_screen_ae, inquiry.text)

        # 3. Generate
        user_msg = build_user_message(
            inquiry_text=inquiry.text,
            product=product,
            jurisdiction=jurisdiction_val,
            requester_type=inquiry.requester_type.value if hasattr(inquiry.requester_type, "value") else str(inquiry.requester_type),
            chunks=chunks,
            products=products_list if len(products_list) > 1 else None,
        )
        raw_answer = self.gen_client.generate(self.system_prompt, user_msg)

        # 4. Guardrails — fetch indications text for real off-label detection
        indications_text = self.retriever.fetch_indications_text(product, jurisdiction_val)
        guardrail_results = run_guardrails(
            answer=raw_answer,
            inquiry_text=inquiry.text,
            chunks=chunks,
            requested_jurisdiction=jurisdiction_val,
            drug_name=product,
            indications_text=indications_text,
        )

        # 5. Collect AE result (non-blocking: use future.result() with timeout)
        ae_flagged = False
        try:
            ae_flagged = ae_future.result(timeout=5.0)
        except Exception as exc:
            logger.warning("AE screen timed out or failed: %s", exc)

        ts_answered = datetime.now(timezone.utc)
        logger.info(
            "Inquiry %s answered in %.1fs | guardrails: %s | ae=%s",
            inquiry_id,
            (ts_answered - ts_received).total_seconds(),
            {k: v["passed"] for k, v in guardrail_results.items()},
            ae_flagged,
        )

        return AnswerResult(
            inquiry_id=inquiry_id,
            answer=raw_answer,
            chunks=chunks,
            guardrail_results=guardrail_results,
            ae_flagged=ae_flagged,
            ae_future=ae_future,
        )

    def close(self) -> None:
        self._executor.shutdown(wait=False)
