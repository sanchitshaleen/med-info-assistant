"""
Milestone 2 unit tests — hybrid retrieval and vector store.

All tests are offline (no Ollama required).
The EmbeddingClient is not called — we use pre-computed stub vectors.

Run:
    pytest tests/test_milestone2.py -v
"""
from __future__ import annotations

import struct
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from medinfo.index.embed import EmbeddingClient
from medinfo.index.retrieval import HybridRetriever, RetrievedChunk, _rrf_score
from medinfo.index.store import Store
from medinfo.models import (
    Audience,
    Chunk,
    DocumentRegistry,
    DocumentStatus,
    DocType,
    Jurisdiction,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _blob(v: list[float]) -> bytes:
    return struct.pack(f"{len(v)}f", *v)


def _make_doc(doc_id: str, product: str) -> DocumentRegistry:
    return DocumentRegistry(
        doc_id=doc_id,
        product=product,
        jurisdiction=Jurisdiction.US,
        version="1",
        effective_date=date(2024, 1, 1),
        superseded_by=None,
        audience=Audience.HCP,
        status=DocumentStatus.CURRENT,
        doc_type=DocType.LABEL,
        synthetic=False,
        source_url=None,
        raw_path=None,
    )


def _make_chunk(doc_id: str, chunk_id: str, section_code: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        section_code=section_code,
        section_title=section_code,
        text=text,
        is_boxed_warning=(section_code == "34066-1"),
        is_contraindication=(section_code == "34070-3"),
    )


# ---------------------------------------------------------------------------
# RRF scoring
# ---------------------------------------------------------------------------

class TestRRFScore:
    def test_both_ranks(self):
        s = _rrf_score(1, 1)
        assert s == pytest.approx(2 / 61)

    def test_keyword_only(self):
        s = _rrf_score(1, 0)
        assert s == pytest.approx(1 / 61)

    def test_semantic_only(self):
        s = _rrf_score(0, 2)
        assert s == pytest.approx(1 / 62)

    def test_zero_both(self):
        assert _rrf_score(0, 0) == 0.0

    def test_higher_rank_means_lower_score(self):
        assert _rrf_score(1, 0) > _rrf_score(5, 0)


# ---------------------------------------------------------------------------
# EmbeddingClient helpers (no network)
# ---------------------------------------------------------------------------

class TestEmbeddingHelpers:
    def test_to_blob_roundtrip(self):
        v = [0.1, 0.2, 0.3, 0.4]
        blob = EmbeddingClient.to_blob(v)
        back = EmbeddingClient.from_blob(blob)
        for a, b in zip(v, back):
            assert abs(a - b) < 1e-6

    def test_blob_length(self):
        v = [1.0] * 768
        blob = EmbeddingClient.to_blob(v)
        assert len(blob) == 768 * 4


# ---------------------------------------------------------------------------
# Store vector table tests
# ---------------------------------------------------------------------------

class TestStoreVecTable:
    DIM = 4

    def _setup(self, fresh_db: Path) -> Store:
        store = Store(fresh_db)
        store.connect(load_vec=True)
        store.create_schema()
        store.create_vec_table(dimensions=self.DIM)
        return store

    def test_create_vec_table(self, fresh_db: Path):
        store = self._setup(fresh_db)
        tables = {r[0] for r in store.conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','shadow')"
        ).fetchall()}
        assert "chunk_embeddings" in tables
        store.close()

    def test_upsert_and_count(self, fresh_db: Path):
        store = self._setup(fresh_db)
        store.upsert_embeddings_batch([
            ("c1", _blob([1, 0, 0, 0])),
            ("c2", _blob([0, 1, 0, 0])),
        ])
        assert store.embedding_count() == 2
        store.close()

    def test_upsert_idempotent(self, fresh_db: Path):
        """Upserting the same chunk_id twice should result in exactly one row."""
        store = self._setup(fresh_db)
        b = _blob([1, 0, 0, 0])
        store.upsert_embeddings_batch([("cx", b)])
        store.upsert_embeddings_batch([("cx", b)])   # second upsert — should overwrite
        assert store.embedding_count() == 1
        store.close()

    def test_vector_search_filtered(self, fresh_db: Path):
        """Vector search must only return chunks from the requested product."""
        store = self._setup(fresh_db)

        doc_a = _make_doc("drugA_US_001", "drugA")
        doc_b = _make_doc("drugB_US_001", "drugB")
        chunk_a = _make_chunk("drugA_US_001", "drugA_US_001/34066-1", "34066-1", "bleeding")
        chunk_b = _make_chunk("drugB_US_001", "drugB_US_001/34066-1", "34066-1", "infection")

        store.upsert_document(doc_a)
        store.upsert_document(doc_b)
        store.insert_chunks([chunk_a, chunk_b])
        store.upsert_embeddings_batch([
            ("drugA_US_001/34066-1", _blob([1, 0, 0, 0])),
            ("drugB_US_001/34066-1", _blob([0, 1, 0, 0])),
        ])

        results = store.vector_search(_blob([1, 0, 0, 0]), product="drugA", limit=5)
        assert len(results) == 1
        assert results[0]["chunk_id"] == "drugA_US_001/34066-1"
        store.close()

    def test_chunks_without_embeddings(self, fresh_db: Path):
        store = self._setup(fresh_db)
        doc = _make_doc("drugC_US_001", "drugC")
        store.upsert_document(doc)
        c1 = _make_chunk("drugC_US_001", "drugC/c1", "34066-1", "text1")
        c2 = _make_chunk("drugC_US_001", "drugC/c2", "34068-7", "text2")
        store.insert_chunks([c1, c2])

        pending = store.chunks_without_embeddings()
        pending_ids = {r["chunk_id"] for r in pending}
        assert "drugC/c1" in pending_ids
        assert "drugC/c2" in pending_ids

        store.upsert_embeddings_batch([("drugC/c1", _blob([1, 0, 0, 0]))])
        pending2 = store.chunks_without_embeddings()
        pending2_ids = {r["chunk_id"] for r in pending2}
        assert "drugC/c1" not in pending2_ids
        assert "drugC/c2" in pending2_ids
        store.close()


# ---------------------------------------------------------------------------
# HybridRetriever (stub embed client, no Ollama)
# ---------------------------------------------------------------------------

class StubEmbeddingClient:
    """Returns a fixed vector for any input — for testing RRF fusion logic."""
    dimensions = 4

    def embed_one(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]

    @staticmethod
    def to_blob(v: list[float]) -> bytes:
        return EmbeddingClient.to_blob(v)


class TestHybridRetriever:
    DIM = 4

    def _build_store(self, fresh_db: Path) -> Store:
        store = Store(fresh_db)
        store.connect(load_vec=True)
        store.create_schema()
        store.create_vec_table(dimensions=self.DIM)

        doc = _make_doc("warf_US_001", "warfarin")
        chunks = [
            _make_chunk("warf_US_001", "warf/bw", "34066-1", "serious bleeding risk warfarin anticoagulant"),
            _make_chunk("warf_US_001", "warf/ci", "34070-3", "contraindicated active hemorrhage patients"),
            _make_chunk("warf_US_001", "warf/da", "34068-7", "initial dose warfarin 2 to 5 mg daily"),
        ]
        store.upsert_document(doc)
        store.insert_chunks(chunks)
        store.upsert_embeddings_batch([
            ("warf/bw", _blob([1, 0, 0, 0])),
            ("warf/ci", _blob([0, 1, 0, 0])),
            ("warf/da", _blob([0, 0, 1, 0])),
        ])
        return store

    def test_retrieve_returns_top_k(self, fresh_db: Path):
        store = self._build_store(fresh_db)
        retriever = HybridRetriever(store, StubEmbeddingClient(), top_k=2)
        results = retriever.retrieve("bleeding risk", "warfarin")
        assert len(results) == 2
        store.close()

    def test_retrieve_best_first(self, fresh_db: Path):
        store = self._build_store(fresh_db)
        retriever = HybridRetriever(store, StubEmbeddingClient(), top_k=3)
        results = retriever.retrieve("bleeding risk warfarin", "warfarin")
        scores = [r.rrf_score for r in results]
        assert scores == sorted(scores, reverse=True), "Results must be sorted best-first"
        store.close()

    def test_retrieve_has_rrf_scores(self, fresh_db: Path):
        store = self._build_store(fresh_db)
        retriever = HybridRetriever(store, StubEmbeddingClient(), top_k=3)
        results = retriever.retrieve("bleeding", "warfarin")
        for r in results:
            assert r.rrf_score > 0, "Every returned chunk must have a positive RRF score"
        store.close()

    def test_retrieve_no_cross_product_leakage(self, fresh_db: Path):
        """Chunks from other products must never appear in results."""
        store = self._build_store(fresh_db)
        doc2 = _make_doc("apix_US_001", "apixaban")
        c2 = _make_chunk("apix_US_001", "apix/bw", "34066-1", "serious bleeding risk apixaban")
        store.upsert_document(doc2)
        store.insert_chunks([c2])
        store.upsert_embeddings_batch([("apix/bw", _blob([1, 0, 0, 0]))])

        retriever = HybridRetriever(store, StubEmbeddingClient(), top_k=5)
        results = retriever.retrieve("bleeding risk", "warfarin")
        for r in results:
            assert r.doc_id.startswith("warf"), f"Got chunk from wrong product: {r.chunk_id}"
        store.close()
