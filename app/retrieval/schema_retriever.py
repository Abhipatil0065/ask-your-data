"""Schema retrieval for the Ask Your Data agent.

Loads ``schema/schema.yaml``, splits it into searchable chunks (one per table
and one per column), embeds them, and stores them in pgvector. Given a user
question, it returns only the most relevant tables/columns so the LLM prompt
stays focused instead of dumping the entire schema.

Chunk types
-----------
* ``table``   - the whole table: description, business meaning, example row,
                join relationships.
* ``column``  - a single column: name, type, description, example value.

The retrieval output is a list of dicts plus a convenience method to render a
compact context string for the SQL-generation prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import yaml

from app.retrieval.embeddings import EmbeddingProvider, StubEmbeddingProvider
from app.retrieval.vector_store import PgVectorStore, format_vector


SCHEMA_PATH = "schema/schema.yaml"
VECTOR_DIM = 1536  # text-embedding-3-small


@dataclass(frozen=True)
class SchemaChunk:
    """A single embeddable piece of schema documentation."""

    content: str
    table_name: str
    column_name: Optional[str]
    chunk_type: str  # "table" or "column"
    metadata: Dict[str, Any]


def load_schema(path: str = SCHEMA_PATH) -> Dict[str, Any]:
    """Load the schema YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def chunk_schema(schema: Dict[str, Any]) -> List[SchemaChunk]:
    """Split the schema YAML into table-level and column-level chunks."""
    chunks: List[SchemaChunk] = []
    db = schema.get("database", "")
    schema_name = schema.get("schema", "")

    for table in schema.get("tables", []):
        table_name = table["name"]

        # --- table-level chunk -------------------------------------------
        example_row = table.get("example_row", {})
        example_bits = ", ".join(f"{k}={v}" for k, v in list(example_row.items())[:4])
        table_content = (
            f"Table {table_name} (schema {schema_name}, database {db}). "
            f"{table.get('description', '')} "
            f"Business meaning: {table.get('business_meaning', '')} "
            f"Joins: {'; '.join(table.get('join_relationships', []))} "
            f"Example row: {example_bits if example_bits else 'n/a'}."
        )
        chunks.append(
            SchemaChunk(
                content=table_content,
                table_name=table_name,
                column_name=None,
                chunk_type="table",
                metadata={
                    "table_name": table_name,
                    "chunk_type": "table",
                    "database": db,
                    "schema": schema_name,
                },
            )
        )

        # --- column-level chunks -----------------------------------------
        for column in table.get("columns", []):
            col_name = column["name"]
            fk = column.get("foreign_key")
            fk_bit = f"References {fk}." if fk else ""
            pk_bit = " Primary key." if column.get("primary_key") else ""
            column_content = (
                f"Column {table_name}.{col_name} ({column.get('type')}). "
                f"{column.get('description', '')}{pk_bit}{fk_bit} "
                f"Example value: {column.get('example', 'n/a')}."
            )
            chunks.append(
                SchemaChunk(
                    content=column_content,
                    table_name=table_name,
                    column_name=col_name,
                    chunk_type="column",
                    metadata={
                        "table_name": table_name,
                        "column_name": col_name,
                        "chunk_type": "column",
                        "type": column.get("type"),
                        "primary_key": column.get("primary_key", False),
                        "foreign_key": fk,
                    },
                )
            )

    return chunks


class SchemaRetriever:
    """Embeds schema chunks and retrieves the most relevant ones for a query."""

    def __init__(
        self,
        store: PgVectorStore,
        provider: Optional[EmbeddingProvider] = None,
        table_name: str = "schema_chunks",
    ) -> None:
        self._store = store
        self._provider = provider or StubEmbeddingProvider()
        self._table_name = table_name

    def build(self, schema_path: str = SCHEMA_PATH, clear: bool = True) -> int:
        """Read schema.yaml, embed all chunks, and upsert into pgvector.

        Returns the number of chunks stored.
        """
        schema = load_schema(schema_path)
        chunks = chunk_schema(schema)
        texts = [c.content for c in chunks]
        vectors = self._provider.embed(texts)

        rows = [
            {
                "content": c.content,
                "metadata": c.metadata,
                "embedding": vector,
            }
            for c, vector in zip(chunks, vectors)
        ]
        return self._store.upsert_rows(rows)

    def retrieve(
        self,
        question: str,
        top_k: int = 6,
        chunk_types: Optional[Tuple[str, ...]] = None,
    ) -> List[Dict[str, Any]]:
        """Return the ``top_k`` most relevant schema chunks for ``question``.

        If ``chunk_types`` is given (e.g. ``("table", "column")``), results are
        filtered in Python after the vector search.
        """
        query_vector = self._provider.embed([question])[0]
        results = self._store.query_similar(query_vector, top_k=top_k)

        if chunk_types:
            allowed = set(chunk_types)
            results = [
                r for r in results
                if (r.get("metadata") or {}).get("chunk_type") in allowed
            ]
        return results

    def context_string(self, question: str, top_k: int = 6) -> str:
        """Render retrieved chunks as a compact text block for the LLM prompt."""
        results = self.retrieve(question, top_k=top_k)
        if not results:
            return "No relevant schema found."

        lines: List[str] = ["Relevant schema:"]
        for r in results:
            meta = r.get("metadata", {}) or {}
            sim = r.get("similarity", 0.0)
            content = r.get("content", "")
            lines.append(
                f"- [{meta.get('chunk_type','?')}] {meta.get('table_name','')}"
                + (f".{meta.get('column_name','')}" if meta.get("column_name") else "")
                + f" (similarity {sim:.2f}): {content}"
            )
        return "\n".join(lines)
