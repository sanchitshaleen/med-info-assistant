"""
LLM generation client — auto-detects the available backend.

Backend priority:
  1. Groq  — if GROQ_API_KEY is set in the environment (or Streamlit secrets).
             Free-tier models: llama-3.3-70b-versatile (default), mixtral-8x7b-32768.
             Works on Streamlit Community Cloud with no local services.
  2. Ollama — if Groq key is absent and Ollama is reachable at localhost:11434.
             Developer laptop path; uses mistral model by default.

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

_RETRY_ATTEMPTS = 3


def _groq_api_key() -> str | None:
    """Return the Groq API key from env or Streamlit secrets, or None."""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets.get("GROQ_API_KEY", "").strip() or None
    except Exception:
        return None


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
            "Option B — start Ollama:  open /Applications/Ollama.app\n"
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
        max_tokens: int = 400,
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
                if groq_key:
                    url = GROQ_BASE_URL
                    key = groq_key
                    self.model = self._explicit_model or GROQ_MODEL
                    logger.info("GenerationClient: using Groq (%s)", self.model)
                else:
                    _check_ollama()
                    url = OLLAMA_BASE_URL
                    key = "ollama"
                    self.model = self._explicit_model or GENERATION_MODEL
                    logger.info("GenerationClient: using Ollama (%s)", self.model)
            self._client = OpenAI(base_url=url, api_key=key)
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
