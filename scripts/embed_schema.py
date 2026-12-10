"""Build pgvector embeddings for schema documentation and few-shot examples.

Reads ``schema/schema.yaml`` and ``evals/few_shot_examples.json``, embeds the
text with OpenAI (or a deterministic stub when no API key is configured), and
upserts the vectors into PostgreSQL/pgvector tables:

* ``schema_chunks``    - one row per table/column description
* ``few_shot_examples`` - one row per question->SQL example

Usage::

    python -m scripts.embed_schema

Environment variables (see ``.env.example``): POSTGRES_* for the admin
connection, OPENAI_API_KEY / EMBEDDING_MODEL for embeddings. If OPENAI_API_KEY
is missing, a local stub provider is used so the script can run offline.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import psycopg2
from dotenv import load_dotenv

from app.db.connection import admin_connection  # noqa: E402  (import after path setup)
from app.retrieval.embeddings import OpenAIEmbeddingProvider, StubEmbeddingProvider
from app.retrieval.few_shot_retriever import FEW_SHOT_PATH, FewShotRetriever
from app.retrieval.schema_retriever import SCHEMA_PATH, SchemaRetriever
from app.retrieval.vector_store import PgVectorStore, format_vector

VECTOR_DIM = 1536  # text-embedding-3-small


def _build_provider() -> "EmbeddingProvider":
    from app.retrieval.embeddings import EmbeddingProvider

    api_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
    if api_key:
        return OpenAIEmbeddingProvider(api_key=api_key, model=model)
    print("WARNING: OPENAI_API_KEY not set; using StubEmbeddingProvider (offline).")
    return StubEmbeddingProvider(dim=VECTOR_DIM)


def _ensure_store(conn: psycopg2.extensions.connection, table: str) -> PgVectorStore:
    store = PgVectorStore(conn, table=table, vector_dim=VECTOR_DIM)
    store.ensure_extension()
    store.ensure_table()
    return store


def main() -> int:
    load_dotenv()

    provider = _build_provider()

    conn = admin_connection()
    try:
        # --- schema chunks ------------------------------------------------
        schema_store = _ensure_store(conn, "schema_chunks")
        schema_retriever = SchemaRetriever(schema_store, provider=provider)
        schema_count = schema_retriever.build(schema_path=SCHEMA_PATH)
        print(f"Stored {schema_count} schema chunks in 'schema_chunks'.")

        # --- few-shot examples -------------------------------------------
        few_shot_store = _ensure_store(conn, "few_shot_examples")
        few_shot_retriever = FewShotRetriever(few_shot_store, provider=provider)
        few_shot_count = few_shot_retriever.build(few_shot_path=FEW_SHOT_PATH)
        print(f"Stored {few_shot_count} few-shot examples in 'few_shot_examples'.")

        # --- sanity checks ------------------------------------------------
        print(f"schema_chunks row count:    {schema_store.count()}")
        print(f"few_shot_examples row count: {few_shot_store.count()}")
    finally:
        conn.close()

    print("\nEmbedding build complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
