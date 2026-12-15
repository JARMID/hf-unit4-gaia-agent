"""Pluggable LLM client adapters for Hugging Face, Anthropic, and Gemini."""

from __future__ import annotations

import importlib
import os
from typing import Any, Protocol

DEFAULT_HF_MODEL = "Qwen/Qwen2.5-72B-Instruct"
DEFAULT_ANTHROPIC_MODEL = "claude-3-5-sonnet-latest"
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"

_PLACEHOLDER_VALUES = frozenset(
    {
        "",
        "your_huggingface_token_here",
        "your_anthropic_key_here",
        "your_gemini_key_here",
    }
)


class LLMClient(Protocol):
    """Minimal chat completion interface required by the GAIA orchestrator."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a single text completion from system and user prompts."""


def _is_configured_secret(value: str | None) -> bool:
    """Return True when an environment variable holds a non-placeholder secret."""
    if value is None:
        return False
    return value.strip() not in _PLACEHOLDER_VALUES


class HuggingFaceLLMClient:
    """Adapter for Hugging Face Inference API via huggingface_hub.InferenceClient."""

    def __init__(
        self,
        model_id: str = DEFAULT_HF_MODEL,
        api_token: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.api_token = api_token
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            hf_hub = importlib.import_module("huggingface_hub")
            self._client = hf_hub.InferenceClient(
                model=self.model_id,
                token=self.api_token,
            )
        return self._client

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=512,
            temperature=0.0,
        )
        return str(response.choices[0].message.content or "").strip()


class AnthropicLLMClient:
    """Adapter for Anthropic Messages API."""

    def __init__(
        self,
        model_id: str = DEFAULT_ANTHROPIC_MODEL,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.api_key = api_key
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            anthropic_mod = importlib.import_module("anthropic")
            self._client = anthropic_mod.Anthropic(api_key=self.api_key)
        return self._client

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()
        response = client.messages.create(
            model=self.model_id,
            max_tokens=512,
            temperature=0.0,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        chunks = [getattr(block, "text", "") for block in getattr(response, "content", [])]
        return "\n".join(part for part in chunks if part).strip()


class GeminiLLMClient:
    """Adapter for Google GenAI Gemini models."""

    def __init__(
        self,
        model_id: str = DEFAULT_GEMINI_MODEL,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.api_key = api_key
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            genai_mod = importlib.import_module("google.genai")
            self._client = genai_mod.Client(api_key=self.api_key)
        return self._client

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()
        prompt = f"{system_prompt}\n\n{user_prompt}"
        response = client.models.generate_content(
            model=self.model_id,
            contents=prompt,
        )
        return str(getattr(response, "text", "") or "").strip()


def build_llm_client(provider: str = "auto") -> LLMClient | None:
    """Build a configured LLM client from environment variables or return None offline.

    Provider resolution order for ``auto``:
    1. ``HF_TOKEN`` -> ``HuggingFaceLLMClient``
    2. ``ANTHROPIC_API_KEY`` -> ``AnthropicLLMClient``
    3. ``GEMINI_API_KEY`` -> ``GeminiLLMClient``
    4. None -> deterministic offline tool router
    """
    selected = provider.strip().lower()
    if selected == "offline":
        return None

    hf_token = os.getenv("HF_TOKEN")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    if selected == "huggingface":
        if not _is_configured_secret(hf_token):
            raise ValueError("HF_TOKEN must be configured for provider='huggingface'.")
        return HuggingFaceLLMClient(
            model_id=os.getenv("HF_MODEL_ID", DEFAULT_HF_MODEL),
            api_token=hf_token,
        )

    if selected == "anthropic":
        if not _is_configured_secret(anthropic_key):
            raise ValueError("ANTHROPIC_API_KEY must be configured for provider='anthropic'.")
        return AnthropicLLMClient(
            model_id=os.getenv("ANTHROPIC_MODEL_ID", DEFAULT_ANTHROPIC_MODEL),
            api_key=anthropic_key,
        )

    if selected == "gemini":
        if not _is_configured_secret(gemini_key):
            raise ValueError("GEMINI_API_KEY must be configured for provider='gemini'.")
        return GeminiLLMClient(
            model_id=os.getenv("GEMINI_MODEL_ID", DEFAULT_GEMINI_MODEL),
            api_key=gemini_key,
        )

    if selected != "auto":
        raise ValueError(f"Unsupported LLM provider: {provider!r}")

    if _is_configured_secret(hf_token):
        return HuggingFaceLLMClient(
            model_id=os.getenv("HF_MODEL_ID", DEFAULT_HF_MODEL),
            api_token=hf_token,
        )
    if _is_configured_secret(anthropic_key):
        return AnthropicLLMClient(
            model_id=os.getenv("ANTHROPIC_MODEL_ID", DEFAULT_ANTHROPIC_MODEL),
            api_key=anthropic_key,
        )
    if _is_configured_secret(gemini_key):
        return GeminiLLMClient(
            model_id=os.getenv("GEMINI_MODEL_ID", DEFAULT_GEMINI_MODEL),
            api_key=gemini_key,
        )
    return None
