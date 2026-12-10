"""Unit tests for schema retrieval (app/retrieval/).

Runs offline: no database or LLM API is required. Tests the YAML loading,
table/column chunking, and the deterministic stub embedding provider.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.retrieval.embeddings import StubEmbeddingProvider  # noqa: E402
from app.retrieval.schema_retriever import chunk_schema, load_schema  # noqa: E402


def test_load_schema():
    schema = load_schema("schema/schema.yaml")
    assert schema["database"] == "askdata"
    assert len(schema["tables"]) == 9
    table_names = {t["name"] for t in schema["tables"]}
    expected = {
        "customers", "orders", "order_items", "order_payments", "order_reviews",
        "products", "sellers", "geolocation", "product_category_name_translation",
    }
    assert table_names == expected


def test_chunk_schema_counts_and_types():
    schema = load_schema("schema/schema.yaml")
    chunks = chunk_schema(schema)
    # 9 table chunks + 53 column chunks
    assert len(chunks) == 62
    by_type = {}
    for c in chunks:
        by_type[c.chunk_type] = by_type.get(c.chunk_type, 0) + 1
    assert by_type == {"table": 9, "column": 53}

    # Every column chunk belongs to a known table and names its column.
    table_names = {t["name"] for t in schema["tables"]}
    for c in chunks:
        assert c.table_name in table_names
        if c.chunk_type == "column":
            assert c.column_name is not None
            assert c.content
        else:
            assert c.column_name is None


def test_stub_embedding_provider_deterministic():
    prov = StubEmbeddingProvider(dim=1536)
    vecs = prov.embed(["hello world", "hello world", "different"])
    assert len(vecs) == 3
    assert all(len(v) == 1536 for v in vecs)
    # Same text -> same vector; different text -> different vector.
    assert vecs[0] == vecs[1]
    assert vecs[0] != vecs[2]
