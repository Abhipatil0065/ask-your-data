"""NVIDIA NIM LLM implementation.

NVIDIA NIM exposes an OpenAI-compatible chat-completions API, so this reuses
the OpenAI Python client with a custom base URL. Configured via:

* ``NVIDIA_API_KEY``  - your NVIDIA API key (starts with ``nvapi-``)
* ``NVIDIA_MODEL``    - model name, e.g. ``meta/llama-3.1-8b-instruct``
* ``NVIDIA_BASE_URL`` - base URL, defaults to
  ``https://integrate.api.nvidia.com/v1``
"""

from __future__ import annotations

from app.llm.base import LLMModel


class NVIDIALLM:
    """NVIDIA NIM chat-completion backend (OpenAI-compatible)."""

    def __init__(
        self,
        api_key: str,
        model: str = "meta/llama-3.1-8b-instruct",
        base_url: str = "https://integrate.api.nvidia.com/v1",
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url)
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
        return "nvidia"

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
