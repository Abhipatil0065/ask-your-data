"""FastAPI application for Ask Your Data.

Endpoints:
* POST /ask     - ask a business question, get answer + SQL + chart
* GET  /health  - service + database health
* GET  /history - recent query logs
* GET  /metrics - aggregated query metrics

The agent and observability table are initialized once at startup via the
lifespan handler.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.agent.answer_generator import AnswerGenerator
from app.agent.orchestrator import AskYourDataAgent, build_agent
from app.api.models import (
    AskRequest,
    AskResponse,
    ChartSpec,
    HealthResponse,
    HistoryItem,
    HistoryResponse,
    MetricsResponse,
)
from app.charts.chart_generator import ChartGenerator
from app.logging.query_log import fetch_recent, init_logs_table, log_query, metrics

_agent: Optional[AskYourDataAgent] = None
_answer_generator: Optional[AnswerGenerator] = None
_chart_generator: Optional[ChartGenerator] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent, _answer_generator, _chart_generator
    # Ensure observability table exists.
    try:
        init_logs_table()
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: could not init query_logs table: {exc}")
    # Build the agent (uses env config; falls back to stubs offline).
    try:
        _agent = build_agent()
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: could not build agent: {exc}")
    _answer_generator = AnswerGenerator()
    _chart_generator = ChartGenerator()
    yield
    # Cleanup (none required for now).
    _agent = None


app = FastAPI(
    title="Ask Your Data",
    description="Natural-language SQL agent over the Olist e-commerce dataset.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_agent() -> Optional[AskYourDataAgent]:
    """Return the agent, building it lazily if needed.

    Returns None if the agent cannot be built (e.g. no database available).
    Callers should check for None and return a clear error.
    """
    global _agent
    if _agent is None:
        try:
            _agent = build_agent()
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: could not build agent lazily: {exc}")
            _agent = None
    return _agent


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    agent = _require_agent()
    if agent is None:
        # No database available — return a clear error so the frontend can
        # fall back to pandas/uploaded-file mode.
        return AskResponse(
            answer="Database is not available. Please use 'Uploaded file (pandas, in-memory)' mode and upload a CSV, or start PostgreSQL.",
            success=False,
            error_message="Agent not available: no database connection.",
            rows=[],
            columns=[],
            row_count=0,
            attempts=0,
            latency_ms=0.0,
            chart=ChartSpec(
                chart_type="table",
                title="Results",
                spec={},
            ),
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
        )
    result = agent.ask(req.question)

    # Summarize into a plain-language answer.
    answer = _answer_generator.summarize(
        result.question,
        result.columns,
        result.rows,
        reasoning=result.reasoning,
        sql=result.sanitized_sql,
    )

    # Pick + render a chart.
    chart = _chart_generator.build(result.columns, result.rows, result.question) if _chart_generator else {"chart_type": "table", "title": "Results", "spec": {}}
    try:
        spec = chart["spec"]
        if isinstance(spec, str):
            import json as _json
            spec = _json.loads(spec)
    except Exception:
        spec = {}

    # Persist to the observability log.
    try:
        log_query(result)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: failed to log query: {exc}")

    return AskResponse(
        answer=answer,
        sql=result.sql,
        sanitized_sql=result.sanitized_sql,
        reasoning=result.reasoning,
        rows=result.rows,
        columns=result.columns,
        row_count=result.row_count,
        attempts=result.attempts,
        success=result.success,
        error_message=result.error_message,
        latency_ms=result.latency_ms,
        chart=ChartSpec(
            chart_type=chart["chart_type"],
            title=chart["title"],
            spec=spec,
        ),
        retrieved_tables=result.retrieved_tables,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    db_ok = False
    try:
        from app.db.connection import readonly_connection

        conn = readonly_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            db_ok = True
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        db_ok = False
    return HealthResponse(status="ok" if db_ok else "degraded", database=db_ok)


@app.get("/history", response_model=HistoryResponse)
async def history(limit: int = 50):
    rows = fetch_recent(limit=min(max(limit, 1), 200))
    items = []
    for r in rows:
        # Normalize datetimes to ISO strings for JSON serialization.
        asked_at = r["asked_at"]
        if hasattr(asked_at, "isoformat"):
            asked_at = asked_at.isoformat()
        step_timings = r["step_timings"] or []
        if isinstance(step_timings, str):
            import json as _json
            step_timings = _json.loads(step_timings)
        items.append(
            HistoryItem(
                id=r["id"],
                asked_at=asked_at,
                question=r["question"],
                retrieved_tables=r["retrieved_tables"] or [],
                generated_sql=r["generated_sql"],
                sanitized_sql=r["sanitized_sql"],
                reasoning=r["reasoning"],
                attempts=r["attempts"],
                success=r["success"],
                error_message=r["error_message"],
                latency_ms=float(r["latency_ms"]) if r["latency_ms"] is not None else None,
                input_tokens=r["input_tokens"],
                output_tokens=r["output_tokens"],
                estimated_cost_usd=float(r["estimated_cost_usd"] or 0),
                step_timings=step_timings,
            )
        )
    return HistoryResponse(items=items)


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    m = metrics()
    return MetricsResponse(
        total_queries=int(m["total_queries"] or 0),
        successful_queries=int(m["successful_queries"] or 0),
        success_rate_pct=float(m["success_rate_pct"]) if m["success_rate_pct"] is not None else None,
        avg_latency_ms=float(m["avg_latency_ms"]) if m["avg_latency_ms"] is not None else None,
        avg_attempts=float(m["avg_attempts"]) if m["avg_attempts"] is not None else None,
        avg_cost_usd=float(m["avg_cost_usd"]) if m["avg_cost_usd"] is not None else None,
        total_cost_usd=float(m["total_cost_usd"]) if m["total_cost_usd"] is not None else None,
    )


if __name__ == "__main__":
    import uvicorn

    load_dotenv()
    port = int(os.environ.get("APP_PORT", "8000"))
    uvicorn.run("app.api.main:app", host="127.0.0.1", port=port, reload=True)
