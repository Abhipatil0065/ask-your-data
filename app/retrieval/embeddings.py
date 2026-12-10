"""Embedding providers for schema and few-shot retrieval.

Defines a small :class:`EmbeddingProvider` protocol so the retrieval layer can
be tested without calling the OpenAI API (a deterministic stub can be injected
in unit tests). The production implementation calls OpenAI's embedding API.
"""

from __future__ import annotations

from typing import List, Protocol, runtime_checkable


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol: turn a list of texts into a list of embedding vectors."""

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Return one embedding vector per input text (same order)."""
        ...


class OpenAIEmbeddingProvider:
    """OpenAI-backed embedding provider (production)."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        response = self._client.embeddings.create(input=texts, model=self._model)
        # OpenAI returns embeddings in the same order as the inputs.
        return [item.embedding for item in response.data]


class StubEmbeddingProvider:
    """Deterministic, dependency-free embedding provider for tests/demo.

    Hashes each text into a fixed-length pseudo-random vector so retrieval
    behaves consistently without any API key or network access. Not suitable
    for production semantic search.
    """

    def __init__(self, dim: int = 1536, seed: int = 42) -> None:
        self._dim = dim
        self._seed = seed

    def embed(self, texts: List[str]) -> List[List[float]]:
        import random

        vectors: List[List[float]] = []
        for text in texts:
            rng = random.Random(f"{self._seed}:{text}")
            vectors.append([rng.random() for _ in range(self._dim)])
        return vectors
