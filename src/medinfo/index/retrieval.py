"""
Hybrid retrieval: FTS5 keyword search + sqlite-vec vector search, fused with RRF.

Reciprocal Rank Fusion (RRF):
  score(d) = Σ  1 / (k + rank_i(d))
where k=60 (standard) and rank_i is the 1-based position in each result list.

Design rules (from spec §4):
  - All filters (product, jurisdiction, status=current, audience) in SQL, never in prompt.
  - Return top_k chunks with chunk_id, text, section_title, section_code, scores.
  - Keyword weight and semantic weight are configurable (sum need not equal 1 — RRF handles it).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .embed import EmbeddingClient
from .store import Store

logger = logging.getLogger(__name__)

RRF_K = 60          # standard RRF constant
DEFAULT_TOP_K = 4   # default number of results to return
_CANDIDATE_MULTIPLIER = 3   # fetch 3× top_k from each source before fusion


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    section_code: str
    section_title: str
    text: str
    is_boxed_warning: bool
    is_contraindication: bool
    keyword_rank: int = 0       # 0 = not in keyword results
    semantic_rank: int = 0      # 0 = not in semantic results
    rrf_score: float = 0.0
    product: str = ""           # generic name of the drug this chunk belongs to


def _rrf_score(keyword_rank: int, semantic_rank: int, k: int = RRF_K) -> float:
    score = 0.0
    if keyword_rank > 0:
        score += 1.0 / (k + keyword_rank)
    if semantic_rank > 0:
        score += 1.0 / (k + semantic_rank)
    return score


class HybridRetriever:
    """
    Retrieves the most relevant chunks for a query using hybrid search.

    Args:
        store:      Open Store instance (must have vec extension loaded for semantic search).
        embed_client: EmbeddingClient for query embedding.
        top_k:      Number of final chunks to return after RRF fusion.
    """

    def __init__(
        self,
        store: Store,
        embed_client: EmbeddingClient,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self.store = store
        self.embed_client = embed_client
        self.top_k = top_k

    def retrieve(
        self,
        query: str,
        product: str,
        jurisdiction: str = "US",
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """
        Run hybrid retrieval for a query against a product's current label.

        Returns a ranked list of RetrievedChunk objects (best first).
        Falls back to keyword-only if vector search fails (e.g. no embeddings yet).

        Args:
            top_k: Override self.top_k for this call (used by query decomposition
                   to retrieve fewer chunks per sub-query).
        """
        effective_k = top_k if top_k is not None else self.top_k
        candidates: int = effective_k * _CANDIDATE_MULTIPLIER

        # --- Keyword search (FTS5 BM25) ---
        kw_rows = self.store.keyword_search(query, product, jurisdiction, limit=candidates)
        kw_map: dict[str, int] = {r["chunk_id"]: i + 1 for i, r in enumerate(kw_rows)}

        # --- Semantic search (sqlite-vec cosine) ---
        sem_map: dict[str, int] = {}
        try:
            query_vec = self.embed_client.embed_one(query)
            query_blob = self.embed_client.to_blob(query_vec)
            sem_rows = self.store.vector_search(query_blob, product, jurisdiction, limit=candidates)
            sem_map = {r["chunk_id"]: i + 1 for i, r in enumerate(sem_rows)}
        except Exception as exc:
            logger.warning("Vector search failed, using keyword-only: %s", exc)

        # --- RRF fusion ---
        all_ids = set(kw_map) | set(sem_map)
        all_rows_by_id: dict[str, dict] = {}
        for r in list(kw_rows) + (sem_rows if sem_map else []):
            cid = r["chunk_id"]
            if cid not in all_rows_by_id:
                all_rows_by_id[cid] = dict(r)

        fused: list[RetrievedChunk] = []
        for cid in all_ids:
            row = all_rows_by_id[cid]
            kr = kw_map.get(cid, 0)
            sr = sem_map.get(cid, 0)
            fused.append(RetrievedChunk(
                chunk_id=cid,
                doc_id=row["doc_id"],
                section_code=row["section_code"],
                section_title=row["section_title"],
                text=row["text"],
                is_boxed_warning=bool(row["is_boxed_warning"]),
                is_contraindication=bool(row["is_contraindication"]),
                keyword_rank=kr,
                semantic_rank=sr,
                rrf_score=_rrf_score(kr, sr),
                product=product,
            ))

        fused.sort(key=lambda c: c.rrf_score, reverse=True)
        return fused[:effective_k]

    # LOINC code for INDICATIONS AND USAGE section in FDA SPL labels
    _INDICATIONS_CODE = "34067-9"

    def fetch_indications_text(self, product: str, jurisdiction: str = "US") -> str:
        """Return the INDICATIONS AND USAGE section text for a product, or '' if not found."""
        doc = self.store.get_current_doc(product, jurisdiction)
        if doc is None:
            return ""
        return self.store.get_section_text(doc["doc_id"], self._INDICATIONS_CODE)
