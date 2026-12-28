"""
Embedding clients for the medinfo corpus.

Two backends are available:

  SentenceTransformerClient (default, recommended)
    Uses all-MiniLM-L6-v2 running in-process via the sentence-transformers
    library.  No API key, no external service — works identically on a
    developer laptop and on Streamlit Community Cloud.  Dimension: 384.

  EmbeddingClient (legacy, Ollama)
    Calls nomic-embed-text via Ollama's /v1/embeddings endpoint.
    Requires Ollama running locally.  Dimension: 768.

Use get_embedding_client() to obtain the right backend automatically.
"""
from __future__ import annotations

import logging
import struct
import time
from typing import List

logger = logging.getLogger(__name__)

# ── SentenceTransformer backend (portable, no API key) ───────────────────────
ST_MODEL = "all-MiniLM-L6-v2"
ST_DIM = 384

# ── Ollama backend (legacy local dev) ────────────────────────────────────────
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768
OLLAMA_BASE_URL = "http://localhost:11434/v1"
_BATCH_SIZE = 32
_RETRY_ATTEMPTS = 3


def _check_ollama() -> None:
    """Raise a clear error if Ollama is not reachable."""
    import urllib.request
    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/tags",
            headers={"User-Agent": "medinfo-assistant/0.1"},
        )
        with urllib.request.urlopen(req, timeout=5):
            pass
    except Exception:
        raise RuntimeError(
            "Ollama is not running. Start it with:\n"
            "  open /Applications/Ollama.app\n"
            "Then pull the required model:\n"
            "  ollama pull nomic-embed-text"
        )


class SentenceTransformerClient:
    """
    Embedding client backed by sentence-transformers/all-MiniLM-L6-v2.

    Runs fully in-process — no Ollama, no API key.  The ~90 MB model is
    downloaded from HuggingFace on first use and cached locally.
    Produces L2-normalised 384-dimensional vectors.
    """

    dimensions: int = ST_DIM

    def __init__(self) -> None:
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(ST_MODEL)
        return self._model

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    @staticmethod
    def to_blob(vector: list[float]) -> bytes:
        return struct.pack(f"{len(vector)}f", *vector)

    @staticmethod
    def from_blob(blob: bytes) -> list[float]:
        n = len(blob) // 4
        return list(struct.unpack(f"{n}f", blob))


class EmbeddingClient:
    """
    Thin wrapper around Ollama's /v1/embeddings endpoint (nomic-embed-text).
    Kept for backward compatibility with Milestone 2 tests and local dev.
    For new deployments prefer SentenceTransformerClient via get_embedding_client().
    """

    def __init__(
        self,
        model: str = EMBED_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        dimensions: int = EMBED_DIM,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.dimensions = dimensions
        self._client = None

    def _get_client(self):
        if self._client is None:
            _check_ollama()
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base_url, api_key="ollama")
        return self._client

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def embed(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        results: list[list[float]] = []
        for i in range(0, len(texts), _BATCH_SIZE):
            batch = texts[i : i + _BATCH_SIZE]
            for attempt in range(_RETRY_ATTEMPTS):
                try:
                    resp = client.embeddings.create(model=self.model, input=batch)
                    batch_vecs = [d.embedding for d in resp.data]
                    results.extend(batch_vecs)
                    break
                except Exception as exc:
                    if attempt == _RETRY_ATTEMPTS - 1:
                        raise
                    logger.warning("Embedding attempt %d failed: %s", attempt + 1, exc)
                    time.sleep(2 ** attempt)
        return results

    @staticmethod
    def to_blob(vector: list[float]) -> bytes:
        return struct.pack(f"{len(vector)}f", *vector)

    @staticmethod
    def from_blob(blob: bytes) -> list[float]:
        n = len(blob) // 4
        return list(struct.unpack(f"{n}f", blob))


def get_embedding_client() -> SentenceTransformerClient:
    """
    Return the portable SentenceTransformerClient.
    Works on a developer laptop and on Streamlit Community Cloud without
    any API key or running service.
    """
    return SentenceTransformerClient()
