"""OpenAI LLM implementation."""

from __future__ import annotations

from app.llm.base import LLMModel


class OpenAILLM:
    """OpenAI chat-completion backend."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._encoder = self._build_encoder()

    # ------------------------------------------------------------------ encoder

    def _build_encoder(self):
        """Return a tiktoken encoder, or a simple fallback if unavailable."""
        try:
            import tiktoken  # type: ignore

            return tiktoken.get_encoding("cl100k_base")
        except Exception:
            return None

    # ------------------------------------------------------------------ LLMModel API

    @property
    def provider(self) -> str:
        return "openai"

    @property
    def model(self) -> str:
        return self._model

    def generate(self, system: str, user: str, temperature: float = 0.0) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._encoder is not None:
            return len(self._encoder.encode(text))
        # Fallback: rough estimate (~4 chars per token).
        return max(1, len(text) // 4)
