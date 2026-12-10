"""Few-shot example retrieval for the Ask Your Data agent.

Loads ``evals/few_shot_examples.json`` (~15 question->SQL pairs), embeds the
questions, and stores them in pgvector. Given a new user question, it returns
the most similar example pairs so the LLM can imitate the style and SQL
patterns of proven queries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.retrieval.embeddings import EmbeddingProvider, StubEmbeddingProvider
from app.retrieval.vector_store import PgVectorStore, format_vector

FEW_SHOT_PATH = Path("evals/few_shot_examples.json")
VECTOR_DIM = 1536


def load_few_shots(path: Path = FEW_SHOT_PATH) -> List[Dict[str, Any]]:
    """Load the few-shot examples JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class FewShotRetriever:
    """Embeds few-shot questions and retrieves similar examples for a query."""

    def __init__(
        self,
        store: PgVectorStore,
        provider: Optional[EmbeddingProvider] = None,
        table_name: str = "few_shot_examples",
    ) -> None:
        self._store = store
        self._provider = provider or StubEmbeddingProvider()
        self._table_name = table_name

    def build(self, few_shot_path: Path = FEW_SHOT_PATH, clear: bool = True) -> int:
        """Read few_shot_examples.json, embed questions, and upsert into pgvector.

        Returns the number of examples stored.
        """
        examples = load_few_shots(few_shot_path)
        texts = [ex["question"] for ex in examples]
        vectors = self._provider.embed(texts)

        rows = [
            {
                "content": ex["question"],
                "metadata": {
                    "id": ex.get("id"),
                    "question": ex["question"],
                    "sql": ex["sql"],
                    "difficulty": ex.get("difficulty"),
                },
                "embedding": vector,
            }
            for ex, vector in zip(examples, vectors)
        ]
        return self._store.upsert_rows(rows)

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Return the ``top_k`` most similar few-shot examples for ``question``."""
        query_vector = self._provider.embed([question])[0]
        results = self._store.query_similar(query_vector, top_k=top_k)

        examples: List[Dict[str, Any]] = []
        for r in results:
            meta = r.get("metadata") or {}
            examples.append(
                {
                    "question": meta.get("question", ""),
                    "sql": meta.get("sql", ""),
                    "difficulty": meta.get("difficulty"),
                    "similarity": r.get("similarity", 0.0),
                }
            )
        return examples

    def context_string(self, question: str, top_k: int = 5) -> str:
        """Render retrieved examples as a compact text block for the LLM prompt."""
        examples = self.retrieve(question, top_k=top_k)
        if not examples:
            return "No similar few-shot examples found."

        lines: List[str] = ["Similar example queries:"]
        for ex in examples:
            lines.append(
                f"- Q: {ex['question']}\n"
                f"  SQL: {ex['sql']}\n"
                f"  (difficulty: {ex['difficulty']}, similarity: {ex['similarity']:.2f})"
            )
        return "\n".join(lines)
