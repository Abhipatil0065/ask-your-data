"""Database connection helpers for Ask Your Data.

Provides two connections:

* :func:`admin_connection` - admin user, used by the data loader and embedding
  scripts (can create tables/extension/users).
* :func:`readonly_connection` - read-only user, used by the agent to execute
  generated SQL. This is the safety boundary: generated queries run as this
  user, which only has ``SELECT`` on public tables.

All configuration comes from environment variables (see ``.env.example``).
"""

from __future__ import annotations

import os
from typing import Optional

import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    return os.environ.get(key, default)


def admin_connection(
    cursor_factory=RealDictCursor,
) -> psycopg2.extensions.connection:
    """Connect as the Postgres admin user (DDL + data loading)."""
    load_dotenv()
    return psycopg2.connect(
        host=_env("POSTGRES_HOST", "localhost"),
        port=int(_env("POSTGRES_PORT", "5432")),
        dbname=_env("POSTGRES_DB", "askdata"),
        user=_env("POSTGRES_USER", "askdata"),
        password=_env("POSTGRES_PASSWORD", "askdata"),
        cursor_factory=cursor_factory,
    )


def readonly_connection(
    cursor_factory=RealDictCursor,
) -> psycopg2.extensions.connection:
    """Connect as the read-only user (safe for executing generated SQL)."""
    load_dotenv()
    return psycopg2.connect(
        host=_env("READONLY_DB_HOST", _env("POSTGRES_HOST", "localhost")),
        port=int(_env("READONLY_DB_PORT", _env("POSTGRES_PORT", "5432"))),
        dbname=_env("READONLY_DB_NAME", _env("POSTGRES_DB", "askdata")),
        user=_env("READONLY_DB_USER", "askdata_reader"),
        password=_env("READONLY_DB_PASSWORD", "askdata_reader"),
        cursor_factory=cursor_factory,
    )
