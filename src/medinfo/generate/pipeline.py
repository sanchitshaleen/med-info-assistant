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
from ..index.retrieval import HybridRetriever, RetrievedChunk
from ..index.store import Store
from ..models import AuditRecord, Inquiry
from .guardrails import run_all as run_guardrails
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
    ) -> None:
        self.retriever = HybridRetriever(store, embed_client, top_k=top_k)
        self.gen_client = gen_client
        self.system_prompt = load_system_prompt(prompt_version)
        self.prompt_version = prompt_version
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

        # 1. Retrieve
        chunks = self.retriever.retrieve(
            inquiry.text,
            product=inquiry.product if hasattr(inquiry, "product") else "",
            jurisdiction=inquiry.jurisdiction if hasattr(inquiry, "jurisdiction") else "US",
        )
        if not chunks:
            logger.warning("No chunks retrieved for inquiry %s", inquiry_id)

        # 2. AE screen (background)
        ae_future = self._executor.submit(_screen_ae, inquiry.text)

        # 3. Generate
        user_msg = build_user_message(
            inquiry_text=inquiry.text,
            product=getattr(inquiry, "product", ""),
            jurisdiction=getattr(inquiry, "jurisdiction", "US"),
            requester_type=inquiry.requester_type.value if hasattr(inquiry.requester_type, "value") else str(inquiry.requester_type),
            chunks=chunks,
        )
        raw_answer = self.gen_client.generate(self.system_prompt, user_msg)

        # 4. Guardrails
        guardrail_results = run_guardrails(
            answer=raw_answer,
            inquiry_text=inquiry.text,
            chunks=chunks,
            requested_jurisdiction=getattr(inquiry, "jurisdiction", "US"),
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
