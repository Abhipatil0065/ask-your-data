"""Anthropic LLM implementation."""

from __future__ import annotations

from app.llm.base import LLMModel


class AnthropicLLM:
    """Anthropic Messages API backend."""

    def __init__(self, api_key: str, model: str = "claude-3-5-sonnet-20241022") -> None:
        from anthropic import Anthropic

        self._client = Anthropic(api_key=api_key)
        self._model = model

    # ------------------------------------------------------------------ LLMModel API

    @property
    def provider(self) -> str:
        return "anthropic"

    @property
    def model(self) -> str:
        return self._model

    def generate(self, system: str, user: str, temperature: float = 0.0) -> str:
        response = self._client.messages.create(
            model=self._model,
            system=system,
            messages=[{"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=1000,
        )
        return "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        # Anthropic does not publish a public tokenizer; approximate at ~4 chars/token,
        # which slightly overestimates cost (acceptable for observability).
        return max(1, len(text) // 4)
