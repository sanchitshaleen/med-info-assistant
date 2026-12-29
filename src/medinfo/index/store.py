"""
SQLite storage layer for the document registry and chunks.

Schema:
  document_registry  — one row per label version
  chunks             — one row per section chunk
  chunks_fts         — FTS5 virtual table for keyword search (Milestone 1)
  chunk_embeddings   — sqlite-vec vec0 table for vector search (Milestone 2)

Append-only rule: audit_log rows may never be updated or deleted.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import date
from pathlib import Path
from typing import List, Optional

from ..models import Chunk, DocumentRegistry

_VEC_LOADED = False   # module-level flag; extension loads once per process

logger = logging.getLogger(__name__)

DDL = """
CREATE TABLE IF NOT EXISTS document_registry (
    doc_id          TEXT PRIMARY KEY,
    product         TEXT NOT NULL,
    jurisdiction    TEXT NOT NULL,
    version         TEXT NOT NULL,
    effective_date  TEXT NOT NULL,
    superseded_by   TEXT,
    audience        TEXT NOT NULL CHECK(audience IN ('hcp','internal')),
    status          TEXT NOT NULL CHECK(status IN ('current','superseded','draft')),
    doc_type        TEXT NOT NULL CHECK(doc_type IN ('label','epar','srl','literature')),
    synthetic       INTEGER NOT NULL DEFAULT 0,
    source_url      TEXT,
    raw_path        TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id            TEXT PRIMARY KEY,
    doc_id              TEXT NOT NULL REFERENCES document_registry(doc_id),
    section_code        TEXT NOT NULL,
    section_title       TEXT NOT NULL,
    text                TEXT NOT NULL,
    is_boxed_warning    INTEGER NOT NULL DEFAULT 0,
    is_contraindication INTEGER NOT NULL DEFAULT 0,
    created_at          TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_registry_product_status
    ON document_registry(product, status, jurisdiction);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id    UNINDEXED,
    text,
    section_title,
    content     = chunks,
    content_rowid = rowid,
    tokenize    = 'porter unicode61'
);

-- Triggers to keep chunks_fts in sync with chunks
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, chunk_id, text, section_title)
    VALUES (new.rowid, new.chunk_id, new.text, new.section_title);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_id, text, section_title)
    VALUES ('delete', old.rowid, old.chunk_id, old.text, old.section_title);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_id, text, section_title)
    VALUES ('delete', old.rowid, old.chunk_id, old.text, old.section_title);
    INSERT INTO chunks_fts(rowid, chunk_id, text, section_title)
    VALUES (new.rowid, new.chunk_id, new.text, new.section_title);
END;

CREATE TABLE IF NOT EXISTS audit_log (
    inquiry_id          TEXT NOT NULL,
    user_id             TEXT NOT NULL,
    jurisdiction        TEXT NOT NULL,
    doc_ids_versions    TEXT NOT NULL,   -- JSON array
    chunk_ids_scores    TEXT NOT NULL,   -- JSON array of {chunk_id, score}
    prompt_version      TEXT NOT NULL,
    model_name          TEXT NOT NULL,
    embedding_model     TEXT NOT NULL,
    index_version       TEXT NOT NULL,
    raw_answer          TEXT NOT NULL,
    final_answer        TEXT NOT NULL,
    guardrail_results   TEXT NOT NULL,   -- JSON object
    ae_flagged          INTEGER NOT NULL DEFAULT 0,
    pv_ticket_id        TEXT,
    ts_received         TEXT NOT NULL,
    ts_answered         TEXT NOT NULL
    -- No PRIMARY KEY: append-only; row-level security enforced at app level
);
"""


class Store:
    """Thin wrapper around a SQLite connection for the medinfo corpus."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def connect(self, load_vec: bool = False) -> "Store":
        """
        Open the database. Pass load_vec=True to load the sqlite-vec extension
        (required for Milestone 2 vector operations; not needed for read-only use).
        """
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        if load_vec:
            self._load_vec_extension()
        return self

    def _load_vec_extension(self) -> None:
        """Load sqlite-vec as a SQLite extension (enables vec0 virtual tables)."""
        global _VEC_LOADED
        try:
            import sqlite_vec
            self._conn.enable_load_extension(True)
            sqlite_vec.load(self._conn)
            self._conn.enable_load_extension(False)
            _VEC_LOADED = True
            logger.debug("sqlite-vec extension loaded")
        except Exception as exc:
            logger.warning("sqlite-vec not available: %s — vector search disabled", exc)

    def __enter__(self) -> "Store":
        return self.connect()

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("Store is not connected. Use Store.connect() or a context manager.")
        return self._conn

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def create_schema(self) -> None:
        """Create all tables if they don't exist."""
        self.conn.executescript(DDL)
        self.conn.commit()
        logger.info("Schema ready: %s", self.db_path)

    # ------------------------------------------------------------------
    # Document registry
    # ------------------------------------------------------------------

    def upsert_document(self, doc: DocumentRegistry) -> None:
        """Insert or replace a registry row (use replace to handle re-ingest)."""
        self.conn.execute(
            """
            INSERT OR REPLACE INTO document_registry
                (doc_id, product, jurisdiction, version, effective_date,
                 superseded_by, audience, status, doc_type, synthetic, source_url, raw_path)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                doc.doc_id, doc.product, doc.jurisdiction, doc.version,
                doc.effective_date.isoformat(),
                doc.superseded_by,
                doc.audience.value, doc.status.value, doc.doc_type.value,
                int(doc.synthetic),
                doc.source_url, doc.raw_path,
            ),
        )
        self.conn.commit()

    def mark_superseded(self, doc_id: str, superseded_by: str) -> None:
        """Mark an existing registry row as superseded during label refresh."""
        self.conn.execute(
            "UPDATE document_registry SET status='superseded', superseded_by=? WHERE doc_id=?",
            (superseded_by, doc_id),
        )
        self.conn.commit()

    def get_current_doc(self, product: str, jurisdiction: str = "US") -> Optional[sqlite3.Row]:
        """Return the current registry row for a product+jurisdiction."""
        return self.conn.execute(
            "SELECT * FROM document_registry WHERE product=? AND jurisdiction=? AND status='current'",
            (product, jurisdiction),
        ).fetchone()

    def list_documents(self, status: str = "current") -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM document_registry WHERE status=? ORDER BY product, jurisdiction",
            (status,),
        ).fetchall()

    # ------------------------------------------------------------------
    # Chunks
    # ------------------------------------------------------------------

    def insert_chunk(self, chunk: Chunk) -> None:
        self.conn.execute(
            """
            INSERT OR IGNORE INTO chunks
                (chunk_id, doc_id, section_code, section_title, text,
                 is_boxed_warning, is_contraindication)
            VALUES (?,?,?,?,?,?,?)
            """,
            (
                chunk.chunk_id, chunk.doc_id, chunk.section_code,
                chunk.section_title, chunk.text,
                int(chunk.is_boxed_warning), int(chunk.is_contraindication),
            ),
        )

    def insert_chunks(self, chunks: List[Chunk]) -> None:
        """Batch insert chunks with a single commit."""
        for chunk in chunks:
            self.insert_chunk(chunk)
        self.conn.commit()

    def get_chunks_for_doc(self, doc_id: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM chunks WHERE doc_id=? ORDER BY rowid",
            (doc_id,),
        ).fetchall()

    def get_section_text(self, doc_id: str, section_code: str) -> str:
        """Return the text of a specific section for a document, or '' if absent."""
        row = self.conn.execute(
            "SELECT text FROM chunks WHERE doc_id=? AND section_code=? LIMIT 1",
            (doc_id, section_code),
        ).fetchone()
        return row[0] if row else ""

    @staticmethod
    def _sanitize_fts(query: str) -> str:
        """Strip characters that FTS5 interprets as query syntax."""
        import re as _re
        # Remove FTS5 special chars: ? / ( ) " * ^ - : .
        clean = _re.sub(r'[?/()"*^:\-.]', ' ', query)
        # Collapse whitespace and drop empty tokens
        tokens = [t for t in clean.split() if t]
        return ' '.join(tokens) if tokens else "the"

    def keyword_search(
        self,
        query: str,
        product: str,
        jurisdiction: str = "US",
        limit: int = 8,
    ) -> list[sqlite3.Row]:
        """
        FTS5 keyword search filtered by product + jurisdiction + current status.
        Filters are applied in the SQL query (never in the prompt).
        """
        query = self._sanitize_fts(query)
        return self.conn.execute(
            """
            SELECT c.chunk_id, c.doc_id, c.section_code, c.section_title, c.text,
                   c.is_boxed_warning, c.is_contraindication,
                   bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks c ON c.rowid = chunks_fts.rowid
            JOIN document_registry r ON r.doc_id = c.doc_id
            WHERE chunks_fts MATCH ?
              AND r.product     = ?
              AND r.jurisdiction = ?
              AND r.status       = 'current'
            ORDER BY score
            LIMIT ?
            """,
            (query, product, jurisdiction, limit),
        ).fetchall()

    # ------------------------------------------------------------------
    # Reporting helpers (Milestone 1 acceptance check)
    # ------------------------------------------------------------------

    def section_counts_report(self) -> list[dict]:
        """Return section counts per drug for the Milestone 1 report."""
        rows = self.conn.execute(
            """
            SELECT r.product, r.jurisdiction, r.version, r.effective_date,
                   COUNT(c.chunk_id) AS chunk_count
            FROM document_registry r
            LEFT JOIN chunks c ON c.doc_id = r.doc_id
            WHERE r.status = 'current'
            GROUP BY r.doc_id
            ORDER BY r.product, r.jurisdiction
            """
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Vector store (Milestone 2) — requires sqlite-vec extension loaded
    # ------------------------------------------------------------------

    def drop_vec_table(self) -> None:
        """Drop chunk_embeddings so it can be recreated with a different dimension."""
        self.conn.execute("DROP TABLE IF EXISTS chunk_embeddings")
        self.conn.commit()
        logger.info("chunk_embeddings dropped")

    def create_vec_table(self, dimensions: int = 384) -> None:
        """
        Create the vec0 virtual table for chunk embeddings.
        Must be called after connect(load_vec=True).
        """
        self.conn.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_embeddings
            USING vec0(
                chunk_id TEXT PRIMARY KEY,
                embedding float[{dimensions}]
            )
            """
        )
        self.conn.commit()
        logger.info("chunk_embeddings vec0 table ready (dim=%d)", dimensions)

    def upsert_embedding(self, chunk_id: str, vector_blob: bytes) -> None:
        """Insert or replace a chunk's embedding vector.

        vec0 does not support INSERT OR REPLACE, so we delete then insert.
        """
        self.conn.execute("DELETE FROM chunk_embeddings WHERE chunk_id = ?", (chunk_id,))
        self.conn.execute(
            "INSERT INTO chunk_embeddings(chunk_id, embedding) VALUES (?, ?)",
            (chunk_id, vector_blob),
        )

    def upsert_embeddings_batch(self, rows: list[tuple[str, bytes]]) -> None:
        """Batch upsert (chunk_id, vector_blob) pairs with one commit.

        vec0 does not support INSERT OR REPLACE; we delete existing rows first.
        """
        ids = [r[0] for r in rows]
        self.conn.executemany(
            "DELETE FROM chunk_embeddings WHERE chunk_id = ?",
            [(i,) for i in ids],
        )
        self.conn.executemany(
            "INSERT INTO chunk_embeddings(chunk_id, embedding) VALUES (?, ?)",
            rows,
        )
        self.conn.commit()

    def embedding_count(self) -> int:
        """Return number of embedded chunks."""
        try:
            row = self.conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()
            return row[0] if row else 0
        except Exception:
            return 0

    def chunks_without_embeddings(self, product: str = "", jurisdiction: str = "US") -> list[sqlite3.Row]:
        """Return chunks that have no embedding yet (for incremental embed runs)."""
        if product:
            return self.conn.execute(
                """
                SELECT c.chunk_id, c.text
                FROM chunks c
                JOIN document_registry r ON r.doc_id = c.doc_id
                WHERE r.product     = ?
                  AND r.jurisdiction = ?
                  AND r.status       = 'current'
                  AND c.chunk_id NOT IN (SELECT chunk_id FROM chunk_embeddings)
                """,
                (product, jurisdiction),
            ).fetchall()
        return self.conn.execute(
            """
            SELECT c.chunk_id, c.text
            FROM chunks c
            JOIN document_registry r ON r.doc_id = c.doc_id
            WHERE r.status = 'current'
              AND c.chunk_id NOT IN (SELECT chunk_id FROM chunk_embeddings)
            """
        ).fetchall()

    def vector_search(
        self,
        query_blob: bytes,
        product: str,
        jurisdiction: str = "US",
        limit: int = 8,
    ) -> list[sqlite3.Row]:
        """
        KNN vector search filtered by product + jurisdiction + current status.
        Returns rows with chunk_id, distance, and chunk metadata.
        Filters applied in SQL — never in the prompt.

        sqlite-vec note: the MATCH + k= constraint runs first (ANN), then the
        JOIN to chunks/registry applies product/jurisdiction filters. We fetch
        5× top_k so the ANN candidate set is large enough that filtered results
        still fill the requested limit.
        """
        return self.conn.execute(
            """
            SELECT c.chunk_id, c.doc_id, c.section_code, c.section_title, c.text,
                   c.is_boxed_warning, c.is_contraindication,
                   ve.distance
            FROM chunk_embeddings ve
            JOIN chunks c ON c.chunk_id = ve.chunk_id
            JOIN document_registry r ON r.doc_id = c.doc_id
            WHERE ve.embedding MATCH ?
              AND k = ?
              AND r.product      = ?
              AND r.jurisdiction  = ?
              AND r.status        = 'current'
            ORDER BY ve.distance
            LIMIT ?
            """,
            (query_blob, limit * 5, product, jurisdiction, limit),
        ).fetchall()
