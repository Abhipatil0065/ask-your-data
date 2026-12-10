"""Agent orchestrator: retrieval -> generation -> safety -> execution -> retry.

The :class:`AskYourDataAgent.ask` method runs the full pipeline for a single
user question and returns a rich result dict (SQL, reasoning, rows, latency,
attempts, success/failure, tokens, estimated cost). It is used by both the
FastAPI layer and the evaluation script.

Self-correction: when a query fails at validation or execution time, the error
is sent back to the LLM along with the failed SQL, and the pipeline retries up
to ``MAX_SQL_RETRIES`` times.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional

import psycopg2

from app.db.connection import readonly_connection
from app.agent.sql_generator import SQLGenerator, GenerationResult
from app.llm.base import LLMModel
from app.retrieval.few_shot_retriever import FewShotRetriever
from app.retrieval.schema_retriever import SchemaRetriever
from app.sql_safety.validator import DEFAULT_MAX_ROWS, validate_and_sanitize


@dataclass
class StepTiming:
    name: str
    start_ms: float
    end_ms: float = 0.0

    @property
    def elapsed_ms(self) -> float:
        return self.end_ms - self.start_ms


@dataclass
class AskResult:
    """Full result of processing one question."""

    question: str
    success: bool = False
    sql: Optional[str] = None
    sanitized_sql: Optional[str] = None
    reasoning: Optional[str] = None
    rows: List[Dict[str, Any]] = field(default_factory=list)
    columns: List[str] = field(default_factory=list)
    row_count: int = 0
    attempts: int = 0
    error_message: Optional[str] = None
    latency_ms: float = 0.0
    step_timings: List[StepTiming] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    retrieved_tables: List[str] = field(default_factory=list)


class AskYourDataAgent:
    """End-to-end agent: question -> SQL -> validated -> executed -> answer-ready."""

    def __init__(
        self,
        llm: LLMModel,
        schema_retriever: SchemaRetriever,
        few_shot_retriever: FewShotRetriever,
        max_retries: int = 3,
        max_rows: int = DEFAULT_MAX_ROWS,
        statement_timeout_ms: int = 10000,
    ) -> None:
        self._llm = llm
        self._schema_retriever = schema_retriever
        self._few_shot_retriever = few_shot_retriever
        self._generator = SQLGenerator(
            llm,
            schema_retriever,
            few_shot_retriever,
        )
        self._max_retries = max_retries
        self._max_rows = max_rows
        self._statement_timeout_ms = statement_timeout_ms

    # ------------------------------------------------------------------ entry point

    def ask(self, question: str) -> AskResult:
        """Run the full pipeline for ``question``.

        Returns an :class:`AskResult` regardless of success or failure.
        """
        total_start = time.perf_counter()
        result = AskResult(question=question)

        # --- retrieval timings -----------------------------------------
        t_retrieve = StepTiming("retrieval", time.perf_counter() * 1000)
        schema_ctx = self._schema_retriever.context_string(question)
        few_shot_ctx = self._few_shot_retriever.context_string(question)
        # Extract table names from retrieved schema chunks for the log.
        retrieved_tables: List[str] = []
        for chunk in self._schema_retriever.retrieve(question):
            meta = chunk.get("metadata") or {}
            tbl = meta.get("table_name")
            if tbl and tbl not in retrieved_tables:
                retrieved_tables.append(tbl)
        result.retrieved_tables = retrieved_tables
        t_retrieve.end_ms = time.perf_counter() * 1000
        result.step_timings.append(t_retrieve)

        error_context: Optional[str] = None

        for attempt in range(1, self._max_retries + 1):
            result.attempts = attempt

            # --- generation -------------------------------------------
            t_gen = StepTiming("generation", time.perf_counter() * 1000)
            gen_result = self._generator.generate(question, error_context=error_context)
            t_gen.end_ms = time.perf_counter() * 1000
            result.step_timings.append(t_gen)

            if not gen_result.success:
                error_context = (
                    f"Attempt {attempt}: SQL generation failed.\n"
                    f"Error: {gen_result.error_message}\n"
                    f"LLM raw response: {gen_result.raw_response}"
                )
                result.input_tokens += gen_result.input_tokens
                result.output_tokens += gen_result.output_tokens
                if attempt >= self._max_retries:
                    result.error_message = error_context
                    break
                continue

            result.input_tokens += gen_result.input_tokens
            result.output_tokens += gen_result.output_tokens
            result.sql = gen_result.sql
            result.reasoning = gen_result.reasoning

            # --- safety validation ------------------------------------
            t_val = StepTiming("validation", time.perf_counter() * 1000)
            validation = validate_and_sanitize(gen_result.sql, max_rows=self._max_rows)
            t_val.end_ms = time.perf_counter() * 1000
            result.step_timings.append(t_val)

            if not validation.is_valid:
                error_context = (
                    f"Attempt {attempt}: SQL failed safety validation.\n"
                    f"SQL: {gen_result.sql}\n"
                    f"Validation error: {validation.error_message}\n"
                    "Please output a corrected single SELECT statement as JSON."
                )
                if attempt >= self._max_retries:
                    result.error_message = error_context
                    break
                continue

            result.sanitized_sql = validation.sanitized_sql

            # --- execution --------------------------------------------
            t_exec = StepTiming("execution", time.perf_counter() * 1000)
            exec_result = self._execute_sql(validation.sanitized_sql)
            t_exec.end_ms = time.perf_counter() * 1000
            result.step_timings.append(t_exec)

            if exec_result["success"]:
                result.success = True
                result.rows = exec_result["rows"]
                result.columns = exec_result["columns"]
                result.row_count = exec_result["row_count"]
                break

            # Execution failed -> retry with the error fed back to the LLM.
            error_context = (
                f"Attempt {attempt}: SQL execution failed.\n"
                f"SQL: {validation.sanitized_sql}\n"
                f"Database error: {exec_result['error_message']}\n"
                "Please output a corrected single SELECT statement as JSON."
            )
            if attempt >= self._max_retries:
                result.error_message = error_context
                break

        total_end = time.perf_counter() * 1000
        result.latency_ms = total_end - total_start
        result.estimated_cost_usd = self._estimate_cost(
            result.input_tokens, result.output_tokens
        )
        return result

    # ------------------------------------------------------------------ execution

    def _execute_sql(self, sql: str) -> Dict[str, Any]:
        """Execute ``sql`` on the read-only connection with a statement timeout.

        Returns a dict with keys: success, rows, columns, row_count, error_message.
        """
        conn = readonly_connection()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"SET statement_timeout = {self._statement_timeout_ms}"
                    )
                    cur.execute(sql)
                    columns = [desc[0] for desc in cur.description] if cur.description else []
                    raw_rows = cur.fetchall() if columns else []
            rows = [_serialize_row(r) for r in raw_rows]
            return {
                "success": True,
                "rows": rows,
                "columns": columns,
                "row_count": len(rows),
                "error_message": None,
            }
        except psycopg2.Error as exc:
            return {
                "success": False,
                "rows": [],
                "columns": [],
                "row_count": 0,
                "error_message": str(exc),
            }
        finally:
            conn.close()

    # ------------------------------------------------------------------ cost

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        provider = self._llm.provider
        if provider == "openai":
            in_rate = 0.15  # USD per 1M tokens (gpt-4o-mini default placeholder)
            out_rate = 0.60
        elif provider == "nvidia":
            # NVIDIA NIM pricing varies by model; this is a placeholder.
            in_rate = 0.15
            out_rate = 0.60
        else:
            in_rate = 3.00
            out_rate = 15.00
        return (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate

    def to_dict(self, result: AskResult) -> Dict[str, Any]:
        return {
            "question": result.question,
            "success": result.success,
            "sql": result.sql,
            "sanitized_sql": result.sanitized_sql,
            "reasoning": result.reasoning,
            "rows": result.rows,
            "columns": result.columns,
            "row_count": result.row_count,
            "attempts": result.attempts,
            "error_message": result.error_message,
            "latency_ms": round(result.latency_ms, 2),
            "retrieved_tables": result.retrieved_tables,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "estimated_cost_usd": round(result.estimated_cost_usd, 6),
            "step_timings": [
                {"name": s.name, "elapsed_ms": round(s.elapsed_ms, 2)}
                for s in result.step_timings
            ],
        }


def _serialize_row(row) -> Dict[str, Any]:
    """Convert a DB row (dict or tuple) into a JSON-serializable dict."""
    if isinstance(row, dict):
        items = row.items()
    else:
        items = enumerate(row)

    out: Dict[str, Any] = {}
    for key, value in items:
        if isinstance(value, Decimal):
            out[str(key)] = float(value)
        elif isinstance(value, (datetime, date)):
            out[str(key)] = value.isoformat()
        else:
            out[str(key)] = value
    return out


# ------------------------------------------------------------------ convenience factory

def build_agent(
    llm: Optional[LLMModel] = None,
    max_retries: int = 3,
    max_rows: int = DEFAULT_MAX_ROWS,
    statement_timeout_ms: int = 10000,
) -> AskYourDataAgent:
    """Build a fully wired agent using environment configuration.

    Uses a stub embedding provider when no OpenAI key is present so the agent
    can be instantiated offline (tests/demos).
    """
    import os
    from app.retrieval.embeddings import OpenAIEmbeddingProvider, StubEmbeddingProvider
    from app.retrieval.few_shot_retriever import FewShotRetriever
    from app.retrieval.schema_retriever import SchemaRetriever
    from app.retrieval.vector_store import PgVectorStore

    if llm is None:
        from app.llm.factory import create_llm

        try:
            llm = create_llm()
        except ValueError:
            llm = _FallbackLLM()

    schema_store = PgVectorStore(readonly_connection(), "schema_chunks", 1536)
    few_shot_store = PgVectorStore(readonly_connection(), "few_shot_examples", 1536)

    api_key = os.environ.get("OPENAI_API_KEY")
    provider = (
        OpenAIEmbeddingProvider(api_key=api_key) if api_key else StubEmbeddingProvider(dim=1536)
    )

    schema_retriever = SchemaRetriever(schema_store, provider=provider)
    few_shot_retriever = FewShotRetriever(few_shot_store, provider=provider)

    return AskYourDataAgent(
        llm=llm,
        schema_retriever=schema_retriever,
        few_shot_retriever=few_shot_retriever,
        max_retries=max_retries,
        max_rows=max_rows,
        statement_timeout_ms=statement_timeout_ms,
    )


class _FallbackLLM:
    """Deterministic fallback LLM used when no provider is configured offline."""

    provider = "fallback"
    model = "stub"

    def generate(self, system: str, user: str, temperature: float = 0.0) -> str:
        return json.dumps(
            {
                "sql": "SELECT 1 AS placeholder;",
                "reasoning": "Fallback: no LLM provider configured.",
            }
        )

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)
