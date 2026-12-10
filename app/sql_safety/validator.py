"""SQL safety guardrails for Ask Your Data.

Every LLM-generated query must pass validation before execution:

* exactly one SQL statement
* a ``SELECT`` only (no INSERT/UPDATE/DELETE/DROP/ALTER/CREATE/TRUNCATE/...),
  and no ``SELECT ... INTO`` (which creates a table)
* no multi-statement or injection attempts
* a ``LIMIT`` is added automatically when missing (default 1000)

Validation works on the parsed AST and then regenerates the SQL from that AST,
which strips comments and neutralizes most injection techniques. The regenerated
SQL is what gets executed.

The agent executes queries through a dedicated read-only database user as a
second, independent line of defense (see ``app/db/connection.readonly_connection``).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

DEFAULT_MAX_ROWS = int(os.environ.get("MAX_ROWS", "1000"))

# Write / DDL / DCL expression types that must never appear. Look up each by
# name so the module imports cleanly across sqlglot versions (some, e.g.
# ``Truncate``, may not exist in every release).
_FORBIDDEN_NAMES = (
    "Insert", "Update", "Delete", "Drop", "Alter", "Create",
    "Grant", "Revoke", "Merge", "Truncate", "Into",
)
FORBIDDEN_TYPES = tuple(
    getattr(exp, name) for name in _FORBIDDEN_NAMES if hasattr(exp, name)
)


def _strip_comments(sql: str) -> str:
    """Remove SQL block and line comments from a statement string."""
    sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.DOTALL)
    sql = re.sub(r"--[^\n]*", "", sql)
    return sql


@dataclass
class ValidationResult:
    """Outcome of validating/sanitizing a generated SQL statement."""

    is_valid: bool
    sanitized_sql: str = ""
    error_message: str = ""
    statement_count: int = 0


def _contains_forbidden(tree) -> bool:
    """Return True if the AST contains any forbidden expression type."""
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_TYPES):
            return True
    return False


def validate_and_sanitize(
    sql: str,
    max_rows: int = DEFAULT_MAX_ROWS,
    dialect: str = "postgres",
) -> ValidationResult:
    """Validate ``sql`` and return a safe, single SELECT statement.

    Returns a :class:`ValidationResult`. When valid, ``sanitized_sql`` holds the
    regenerated SQL (with LIMIT added if missing). When invalid, ``error_message``
    describes why and ``sanitized_sql`` is empty.
    """
    if not sql or not sql.strip():
        return ValidationResult(is_valid=False, error_message="Empty SQL statement.")

    try:
        statements = sqlglot.parse(sql, read=dialect)
    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            error_message=f"SQL parse error: {exc}",
        )

    if len(statements) != 1:
        return ValidationResult(
            is_valid=False,
            error_message=(
                f"Expected exactly one statement, found {len(statements)}. "
                "Multi-statement queries are not allowed."
            ),
            statement_count=len(statements),
        )

    statement = statements[0]

    # Reject SELECT ... INTO (creates a table).
    if getattr(statement, "into", None) is not None:
        return ValidationResult(
            is_valid=False,
            error_message="SELECT ... INTO is not allowed (it creates a table).",
        )

    # Must be a plain SELECT.
    if not isinstance(statement, exp.Select):
        return ValidationResult(
            is_valid=False,
            error_message=(
                f"Only SELECT statements are allowed, got {type(statement).__name__}."
            ),
        )

    # Reject any write/DDL/DCL expression anywhere in the tree.
    if _contains_forbidden(statement):
        return ValidationResult(
            is_valid=False,
            error_message="Write, DDL, or DCL operations are not allowed.",
        )

    # Add LIMIT when missing (defense against runaway result sets).
    if statement.find(exp.Limit) is None:
        statement = statement.limit(max_rows)

    sanitized_sql = statement.sql(dialect=dialect)
    sanitized_sql = _strip_comments(sanitized_sql)
    if not sanitized_sql.rstrip().endswith(";"):
        sanitized_sql += ";"

    return ValidationResult(
        is_valid=True,
        sanitized_sql=sanitized_sql,
        statement_count=1,
    )
