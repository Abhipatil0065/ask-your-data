"""Observability logging: every agent request is persisted to PostgreSQL.

Table ``query_logs`` stores one row per question with everything needed to
debug, evaluate, and compare runs:

* question, retrieved tables, generated/sanitized SQL
* attempts, success/failure, error message
* latency per step, input/output tokens, estimated cost
* timestamp

The admin connection is used (the log table is written by the app, not by the
read-only user).
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

import psycopg2
from psycopg2.extras import Json, RealDictCursor

from app.agent.orchestrator import AskResult
from app.db.connection import admin_connection

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS query_logs (
    id SERIAL PRIMARY KEY,
    asked_at timestamptz NOT NULL DEFAULT NOW(),
    question text NOT NULL,
    retrieved_tables text[],
    generated_sql text,
    sanitized_sql text,
    reasoning text,
    attempts integer NOT NULL DEFAULT 0,
    success boolean NOT NULL DEFAULT FALSE,
    error_message text,
    latency_ms numeric,
    input_tokens integer DEFAULT 0,
    output_tokens integer DEFAULT 0,
    estimated_cost_usd numeric DEFAULT 0,
    step_timings jsonb DEFAULT '[]'::jsonb
);
"""

INSERT_SQL = """
INSERT INTO query_logs
    (question, retrieved_tables, generated_sql, sanitized_sql, reasoning,
     attempts, success, error_message, latency_ms, input_tokens, output_tokens,
     estimated_cost_usd, step_timings)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
RETURNING id;
"""


def init_logs_table() -> None:
    """Create the query_logs table if missing (idempotent)."""
    conn = admin_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(CREATE_TABLE_SQL)
        print("query_logs table ready.")
    finally:
        conn.close()


def log_query(result: AskResult) -> int:
    """Persist an :class:`AskResult` and return the new log row id."""
    conn = admin_connection()
    try:
        with conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    INSERT_SQL,
                    (
                        result.question,
                        result.retrieved_tables,
                        result.sql,
                        result.sanitized_sql,
                        result.reasoning,
                        result.attempts,
                        result.success,
                        result.error_message,
                        round(result.latency_ms, 2),
                        result.input_tokens,
                        result.output_tokens,
                        round(result.estimated_cost_usd, 6),
                        Json(
                            [
                                {"name": s.name, "elapsed_ms": round(s.elapsed_ms, 2)}
                                for s in result.step_timings
                            ]
                        ),
                    ),
                )
                row = cur.fetchone()
                return int(row["id"])
    finally:
        conn.close()


def fetch_recent(limit: int = 50) -> List[Dict[str, Any]]:
    """Return the most recent query log rows (newest first)."""
    conn = admin_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT id, asked_at, question, retrieved_tables, generated_sql,
                       sanitized_sql, reasoning, attempts, success, error_message,
                       latency_ms, input_tokens, output_tokens,
                       estimated_cost_usd, step_timings
                FROM query_logs
                ORDER BY asked_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = [dict(r) for r in cur.fetchall()]
        return rows
    finally:
        conn.close()


def metrics() -> Dict[str, Any]:
    """Aggregate success rate, average latency/cost, and retry counts."""
    conn = admin_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    COUNT(*) FILTER (WHERE success) AS successful_queries,
                    ROUND(100.0 * COUNT(*) FILTER (WHERE success) / NULLIF(COUNT(*), 0), 2) AS success_rate_pct,
                    ROUND(AVG(latency_ms), 2) AS avg_latency_ms,
                    ROUND(AVG(attempts), 2) AS avg_attempts,
                    ROUND(AVG(estimated_cost_usd)::numeric, 6) AS avg_cost_usd,
                    ROUND(SUM(estimated_cost_usd)::numeric, 6) AS total_cost_usd
                FROM query_logs
                """
            )
            row = dict(cur.fetchone())
        return row
    finally:
        conn.close()
