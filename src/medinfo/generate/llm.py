"""
LLM generation client — auto-detects the available backend.

Backend priority:
  1. Groq       — if GROQ_API_KEY is set (env or Streamlit secrets).
                  Free-tier; llama-3.3-70b-versatile.
  2. HF Inference API — if HF_TOKEN is set (env or Streamlit secrets).
                  Free-tier; mistralai/Mistral-7B-Instruct-v0.3.
                  Token from huggingface.co/settings/tokens (read scope).
  3. Ollama     — if Ollama is reachable at localhost:11434 (local dev).

The eval/grading client (EvalClient) is Ollama-only: evaluation is a dev-time
activity that never runs in the cloud UI.
"""
from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger(__name__)

# Ollama defaults
GENERATION_MODEL = "mistral"
EVAL_MODEL = "llama3.2"
OLLAMA_BASE_URL = "http://localhost:11434/v1"

# Groq defaults
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "llama-3.3-70b-versatile"

# HuggingFace Inference API defaults (OpenAI-compatible serverless endpoint)
# router.huggingface.co is the current serverless inference endpoint (2025+);
# the old api-inference.huggingface.co hostname was retired.
HF_BASE_URL = "https://router.huggingface.co/hf-inference/models/mistralai/Mistral-7B-Instruct-v0.3/v1"
HF_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"

_RETRY_ATTEMPTS = 3
_HF_TIMEOUT = 60  # HF free-tier models cold-start; give them up to 60s


def _get_secret(name: str) -> str | None:
    """Read a key from env first, then Streamlit secrets."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get(name, "").strip() or None
    except Exception:
        return None


def _groq_api_key() -> str | None:
    return _get_secret("GROQ_API_KEY")


def _hf_token() -> str | None:
    return _get_secret("HF_TOKEN")


def _check_ollama() -> None:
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
            "No generation backend available.\n"
            "Option A — set GROQ_API_KEY in your environment or .streamlit/secrets.toml\n"
            "Option B — set HF_TOKEN (from huggingface.co/settings/tokens)\n"
            "Option C — start Ollama:  open /Applications/Ollama.app\n"
            "           then pull:     ollama pull mistral"
        )


class GenerationClient:
    """
    Wraps a chat-completions endpoint for answer generation.

    Backend is chosen automatically on first use:
      - Groq  when GROQ_API_KEY is set
      - Ollama otherwise (must be running locally)

    Explicit overrides are accepted for testing:
      GenerationClient(model="...", base_url="...", api_key="...")
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 600,
        temperature: float = 0.1,
    ) -> None:
        self._explicit_model = model
        self._explicit_base_url = base_url
        self._explicit_api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = None
        self.model = model or GENERATION_MODEL  # updated on first use

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            if self._explicit_base_url:
                # Caller provided explicit config (test or override)
                url = self._explicit_base_url.rstrip("/")
                key = self._explicit_api_key or "local"
                self.model = self._explicit_model or GENERATION_MODEL
            else:
                groq_key = _groq_api_key()
                hf_tok = _hf_token()
                if groq_key:
                    url = GROQ_BASE_URL
                    key = groq_key
                    self.model = self._explicit_model or GROQ_MODEL
                    logger.info("GenerationClient: using Groq (%s)", self.model)
                elif hf_tok:
                    url = HF_BASE_URL
                    key = hf_tok
                    self.model = self._explicit_model or HF_MODEL
                    logger.info("GenerationClient: using HF Inference API (%s)", self.model)
                else:
                    _check_ollama()
                    url = OLLAMA_BASE_URL
                    key = "ollama"
                    self.model = self._explicit_model or GENERATION_MODEL
                    logger.info("GenerationClient: using Ollama (%s)", self.model)
            timeout = _HF_TIMEOUT if "huggingface.co" in url else 30
            self._client = OpenAI(base_url=url, api_key=key, timeout=timeout)
        return self._client

    def generate(self, system_prompt: str, user_message: str) -> str:
        """
        Generate a response given a system prompt and user message.
        Returns the raw generated text string.
        """
        client = self._get_client()
        for attempt in range(_RETRY_ATTEMPTS):
            try:
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                    ],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:
                if attempt == _RETRY_ATTEMPTS - 1:
                    raise
                logger.warning("Generation attempt %d failed: %s", attempt + 1, exc)
                time.sleep(2 ** attempt)
        return ""


class EvalClient:
    """
    Grading/evaluation model (Llama-3.2-3B).
    Kept separate from GenerationClient to prevent eval circularity.
    """

    def __init__(
        self,
        model: str = EVAL_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        max_tokens: int = 200,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = None

    def _get_client(self):
        if self._client is None:
            _check_ollama()
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base_url, api_key="ollama")
        return self._client

    def grade(self, prompt: str) -> str:
        """Single-turn grading prompt. Returns the model's text response."""
        client = self._get_client()
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return resp.choices[0].message.content or ""
