"""pgvector-backed vector store for schema chunks and few-shot examples.

Uses a single generic table per collection. Each row holds:
- ``content``      - the text that is embedded and matched on
- ``metadata``     - JSONB with extra fields (table, column, sql, difficulty, ...)
- ``embedding``    - pgvector column

Cosine similarity is computed with pgvector's ``<=>`` operator (cosine
distance). ``1 - distance`` is returned as ``similarity``.

The store is deliberately small and procedural: it does not own the psycopg2
connection lifecycle, which keeps it easy to test with a real or faked
connection.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional

import psycopg2
from psycopg2.extras import RealDictCursor


def format_vector(values: Iterable[float]) -> str:
    """Format a list of floats as a pgvector literal, e.g. ``'[0.1,-0.2,0.3]'``."""
    return "[" + ",".join(f"{float(v):.8f}" for v in values) + "]"


class PgVectorStore:
    """Thin wrapper around a pgvector table.

    Parameters
    ----------
    conn:
        An open psycopg2 connection (caller commits/rolls back).
    table:
        Name of the table holding embeddings.
    vector_dim:
        Dimensionality of the embedding vectors.
    """

    def __init__(
        self,
        conn: psycopg2.extensions.connection,
        table: str,
        vector_dim: int,
    ) -> None:
        self._conn = conn
        self._table = table
        self._vector_dim = vector_dim

    # ------------------------------------------------------------------ DDL

    def ensure_extension(self) -> None:
        """Create the pgvector extension if missing (requires superuser)."""
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        self._conn.commit()

    def ensure_table(self) -> None:
        """Create the collection table if missing."""
        with self._conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._table} (
                    id SERIAL PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding vector({self._vector_dim})
                );
                CREATE INDEX IF NOT EXISTS idx_{self._table}_embedding
                    ON {self._table} USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 10);
                """
            )
        self._conn.commit()

    # ------------------------------------------------------------------ writes

    def upsert_rows(self, rows: List[Dict[str, Any]]) -> int:
        """Replace all rows in the collection with ``rows`` (idempotent rebuild).

        Each row must contain ``content`` and ``metadata`` (a dict). Embeddings
        are computed by the caller and passed under the ``embedding`` key as a
        list of floats.
        """
        if not rows:
            with self._conn.cursor() as cur:
                cur.execute(f"TRUNCATE TABLE {self._table};")
            self._conn.commit()
            return 0

        with self._conn.cursor() as cur:
            cur.execute(f"TRUNCATE TABLE {self._table};")
            for row in rows:
                content = row["content"]
                metadata_json = json.dumps(row.get("metadata", {}))
                embedding_lit = format_vector(row["embedding"])
                cur.execute(
                    f"""
                    INSERT INTO {self._table} (content, metadata, embedding)
                    VALUES (%s, %s::jsonb, %s::vector)
                    """,
                    (content, metadata_json, embedding_lit),
                )
        self._conn.commit()
        return len(rows)

    # ------------------------------------------------------------------ reads

    def query_similar(
        self,
        embedding: List[float],
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return the ``top_k`` most similar rows by cosine similarity.

        Returns a list of dicts with keys: id, content, metadata, similarity.
        """
        query_embedding = format_vector(embedding)

        where = ""
        params: List[Any] = [query_embedding, query_embedding, top_k]
        if metadata_filter:
            # Build a JSONB containment filter: metadata @> %s::jsonb
            filter_json = json.dumps(metadata_filter)
            where = "WHERE metadata @> %s::jsonb"
            params = [query_embedding, query_embedding, filter_json, top_k]

        sql = f"""
            SELECT id, content, metadata,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM {self._table}
            {where}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        with self._conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [dict(r) for r in rows]

    def count(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {self._table}")
            return cur.fetchone()[0]
