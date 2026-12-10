"""Unit tests for the SQL safety guardrails (app/sql_safety/validator.py).

These tests run offline: no database or LLM API is required. They verify that
the validator blocks every write/DDL statement, multi-statement queries, and
injection attempts, while allowing safe single SELECT statements and
automatically appending LIMIT when missing.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.sql_safety.validator import validate_and_sanitize  # noqa: E402


WRITE_DDL_STATEMENTS = [
    "INSERT INTO orders (order_id) VALUES ('x')",
    "UPDATE orders SET order_status = 'canceled'",
    "DELETE FROM orders",
    "DROP TABLE orders",
    "ALTER TABLE orders ADD COLUMN x int",
    "CREATE TABLE foo (id int)",
    "TRUNCATE TABLE orders",
    "SELECT * INTO new_table FROM orders",
]


def test_allows_single_select_adds_limit():
    res = validate_and_sanitize("SELECT COUNT(*) FROM orders")
    assert res.is_valid is True
    assert res.sanitized_sql.rstrip().endswith("LIMIT 1000;")


def test_keeps_existing_limit():
    res = validate_and_sanitize("SELECT * FROM orders LIMIT 5")
    assert res.is_valid is True
    assert "LIMIT 5" in res.sanitized_sql


def test_blocks_multi_statement():
    res = validate_and_sanitize("SELECT * FROM orders; SELECT * FROM customers")
    assert res.is_valid is False
    assert "Multi-statement" in res.error_message


def test_blocks_write_and_ddl():
    for sql in WRITE_DDL_STATEMENTS:
        res = validate_and_sanitize(sql)
        assert res.is_valid is False, f"should have blocked: {sql}"
        assert res.sanitized_sql == ""


def test_blocks_injection_via_semicolon():
    res = validate_and_sanitize("SELECT * FROM orders; DROP TABLE customers")
    assert res.is_valid is False


def test_blocks_empty_and_whitespace():
    for sql in ["", "   ", "\t\n"]:
        res = validate_and_sanitize(sql)
        assert res.is_valid is False, f"should have blocked: {sql!r}"


def test_strips_comments():
    res = validate_and_sanitize("SELECT * FROM orders /* sneaky */ -- DROP TABLE customers")
    assert res.is_valid is True
    assert "DROP TABLE" not in res.sanitized_sql.upper()
