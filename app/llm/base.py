"""LLM interface: a single provider-agnostic abstraction over OpenAI and Anthropic.

The rest of the agent depends only on :class:`LLMModel` (a protocol), so the
SQL-generation and answer-summarization steps do not care which provider is
behind the ``LLM_PROVIDER`` environment variable.

Token counting and cost estimation live here because they are provider-specific
(tiktoken for OpenAI; a character-based approximation for Anthropic).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMModel(Protocol):
    """Protocol: chat completion plus token counting for cost estimation."""

    @property
    def provider(self) -> str:
        """Provider name, e.g. ``'openai'`` or ``'anthropic'``."""
        ...

    @property
    def model(self) -> str:
        """Model identifier."""
        ...

    def generate(self, system: str, user: str, temperature: float = 0.0) -> str:
        """Return the assistant's text response for the given system/user prompts."""
        ...

    def count_tokens(self, text: str) -> int:
        """Approximate number of tokens in ``text``."""
        ...
