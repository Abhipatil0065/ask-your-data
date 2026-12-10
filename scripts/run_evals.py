"""Evaluation script for Ask Your Data.

Runs every question in ``evals/eval_set.json`` through the agent pipeline,
executes both the generated SQL and the ground-truth SQL, and compares the
result sets (execution accuracy, order-insensitive).

Reports:
  * overall accuracy
  * accuracy by difficulty (easy / medium / hard)
  * average latency, average cost, average retries

Results are saved to a timestamped JSON and CSV under ``evals/results/`` so you
can compare runs (e.g. with vs without RAG, with vs without few-shot, different
models).

Usage::

    python -m scripts.run_evals

Options:
  --no-rag        Disable schema retrieval (empty schema context).
  --no-few-shot   Disable few-shot example retrieval.
  --max-retries N Max self-correction attempts (default 3).

Requires a running PostgreSQL with the Olist data loaded and the vector tables
populated (see README.md).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psycopg2
from psycopg2.extras import RealDictCursor

from dotenv import load_dotenv

from app.agent.sql_generator import SQLGenerator
from app.db.connection import readonly_connection
from app.llm.base import LLMModel
from app.llm.factory import create_llm
from app.llm.openai_llm import OpenAILLM
from app.retrieval.embeddings import OpenAIEmbeddingProvider, StubEmbeddingProvider
from app.retrieval.few_shot_retriever import FEW_SHOT_PATH, FewShotRetriever
from app.retrieval.schema_retriever import SCHEMA_PATH, SchemaRetriever
from app.retrieval.vector_store import PgVectorStore
from app.sql_safety.validator import DEFAULT_MAX_ROWS, validate_and_sanitize

EVAL_SET_PATH = Path("evals/eval_set.json")
RESULTS_DIR = Path("evals/results")
VECTOR_DIM = 1536


def _normalize_value(v: Any) -> Any:
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    return v


def _rows_to_signature(rows: List[Dict[str, Any]], columns: List[str]) -> List[Tuple]:
    """Order-insensitive signature: sorted list of normalized row tuples."""
    sig = []
    for r in rows:
        sig.append(tuple(_normalize_value(r.get(c)) for c in columns))
    sig.sort()
    return sig


def exec_sql(sql: str, statement_timeout_ms: int = 10000) -> Tuple[bool, List[Dict[str, Any]], List[str], Optional[str]]:
    """Execute a SELECT on the read-only connection.

    Returns (success, rows, columns, error_message).
    """
    conn = readonly_connection()
    try:
        with conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(f"SET statement_timeout = {statement_timeout_ms}")
                cur.execute(sql)
                columns = [desc[0] for desc in cur.description] if cur.description else []
                raw_rows = cur.fetchall() if columns else []
        rows = [{k: _normalize_value(v) for k, v in dict(r).items()} for r in raw_rows]
        return True, rows, columns, None
    except psycopg2.Error as exc:
        return False, [], [], str(exc)
    finally:
        conn.close()


def _estimate_cost(provider: str, input_tokens: int, output_tokens: int) -> float:
    if provider == "openai":
        in_rate, out_rate = 0.15, 0.60
    else:
        in_rate, out_rate = 3.00, 15.00
    return (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate


def build_components(no_rag: bool, no_few_shot: bool) -> Tuple[LLMModel, SQLGenerator]:
    load_dotenv()
    try:
        llm = create_llm()
    except ValueError:
        # Offline fallback so evals can run without an LLM key.
        class _FallbackLLM:
            provider = "fallback"
            model = "stub"
            def generate(self, system, user, temperature=0.0):
                return json.dumps({"sql": "SELECT 1 AS placeholder;", "reasoning": "offline fallback"})
            def count_tokens(self, text):
                return max(1, len(text) // 4)
        llm = _FallbackLLM()

    api_key = os.environ.get("OPENAI_API_KEY")
    provider = OpenAIEmbeddingProvider(api_key=api_key) if api_key else StubEmbeddingProvider(dim=VECTOR_DIM)

    schema_store = PgVectorStore(readonly_connection(), "schema_chunks", VECTOR_DIM)
    few_shot_store = PgVectorStore(readonly_connection(), "few_shot_examples", VECTOR_DIM)

    schema_top_k = 0 if no_rag else 6
    few_shot_top_k = 0 if no_few_shot else 5

    schema_retriever = SchemaRetriever(schema_store, provider=provider)
    few_shot_retriever = FewShotRetriever(few_shot_store, provider=provider)
    generator = SQLGenerator(llm, schema_retriever, few_shot_retriever,
                             schema_top_k=schema_top_k, few_shot_top_k=few_shot_top_k)
    return llm, generator


def generate_with_retry(
    generator: SQLGenerator,
    question: str,
    max_retries: int,
) -> Tuple[Optional[str], Optional[str], int, int, int, Optional[str]]:
    """Generate + validate + (optionally) execute-repair SQL.

    Returns (sql, reasoning, attempts, input_tokens, output_tokens, error).
    Note: execution repair is handled by the caller; here we retry on
    generation/validation failure only.
    """
    error_context: Optional[str] = None
    input_tokens = 0
    output_tokens = 0
    for attempt in range(1, max_retries + 1):
        gen = generator.generate(question, error_context=error_context)
        input_tokens += gen.input_tokens
        output_tokens += gen.output_tokens
        if not gen.success:
            error_context = f"Attempt {attempt}: generation failed: {gen.error_message}"
            if attempt >= max_retries:
                return None, None, attempt, input_tokens, output_tokens, error_context
            continue
        validation = validate_and_sanitize(gen.sql, max_rows=DEFAULT_MAX_ROWS)
        if not validation.is_valid:
            error_context = (f"Attempt {attempt}: validation failed: {validation.error_message}\n"
                             f"SQL: {gen.sql}")
            if attempt >= max_retries:
                return gen.sql, gen.reasoning, attempt, input_tokens, output_tokens, error_context
            continue
        return validation.sanitized_sql, gen.reasoning, attempt, input_tokens, output_tokens, None
    return None, None, max_retries, input_tokens, output_tokens, error_context or "unknown failure"


def run_evals(no_rag: bool = False, no_few_shot: bool = False, max_retries: int = 3) -> Dict[str, Any]:
    load_dotenv()
    with open(EVAL_SET_PATH, "r", encoding="utf-8") as f:
        eval_set = json.load(f)

    llm, generator = build_components(no_rag=no_rag, no_few_shot=no_few_shot)

    results: List[Dict[str, Any]] = []
    total_latency = 0.0
    total_cost = 0.0
    total_attempts = 0

    for item in eval_set:
        question = item["question"]
        gt_sql = item["sql"]
        difficulty = item["difficulty"]

        t0 = time.perf_counter()
        sql, reasoning, attempts, in_tok, out_tok, gen_error = generate_with_retry(
            generator, question, max_retries
        )
        gen_latency = (time.perf_counter() - t0) * 1000

        correct = False
        gen_success = False
        exec_error: Optional[str] = None
        gt_rows: List[Dict[str, Any]] = []
        gen_rows: List[Dict[str, Any]] = []
        gen_columns: List[str] = []

        if sql is not None:
            ok, rows, columns, err = exec_sql(sql)
            gen_success = ok
            if ok:
                gen_rows = rows
                gen_columns = columns
                # Execute ground truth for comparison.
                gt_ok, gt_r, gt_c, gt_err = exec_sql(gt_sql)
                if gt_ok:
                    correct = _rows_to_signature(gen_rows, gen_columns) == _rows_to_signature(gt_r, gt_c)
                else:
                    exec_error = f"ground-truth execution failed: {gt_err}"
            else:
                exec_error = err
        else:
            exec_error = gen_error or "no SQL generated"

        cost = _estimate_cost(llm.provider, in_tok, out_tok)
        total_latency += gen_latency
        total_cost += cost
        total_attempts += attempts

        results.append({
            "id": item["id"],
            "question": question,
            "difficulty": difficulty,
            "ground_truth_sql": gt_sql,
            "generated_sql": sql,
            "reasoning": reasoning,
            "correct": correct,
            "gen_success": gen_success,
            "attempts": attempts,
            "latency_ms": round(gen_latency, 2),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "estimated_cost_usd": round(cost, 6),
            "error_message": exec_error,
        })

    n = len(results)
    overall = sum(1 for r in results if r["correct"]) / n if n else 0.0
    by_difficulty: Dict[str, Dict[str, Any]] = {}
    for diff in ("easy", "medium", "hard"):
        subset = [r for r in results if r["difficulty"] == diff]
        if subset:
            acc = sum(1 for r in subset if r["correct"]) / len(subset)
            by_difficulty[diff] = {
                "count": len(subset),
                "accuracy": round(acc, 4),
            }

    summary = {
        "total_questions": n,
        "overall_accuracy": round(overall, 4),
        "accuracy_by_difficulty": by_difficulty,
        "avg_latency_ms": round(total_latency / n, 2) if n else 0.0,
        "avg_cost_usd": round(total_cost / n, 6) if n else 0.0,
        "avg_attempts": round(total_attempts / n, 2) if n else 0.0,
        "total_cost_usd": round(total_cost, 6),
        "no_rag": no_rag,
        "no_few_shot": no_few_shot,
        "max_retries": max_retries,
        "llm_provider": llm.provider,
        "llm_model": llm.model,
    }

    return {"summary": summary, "results": results}


def save_results(out: Dict[str, Any]) -> Tuple[str, str]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    base = RESULTS_DIR / f"eval_{ts}"
    json_path = f"{base}.json"
    csv_path = f"{base}.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "question", "difficulty", "correct", "gen_success", "attempts",
            "latency_ms", "input_tokens", "output_tokens", "estimated_cost_usd", "error_message",
        ])
        for r in out["results"]:
            writer.writerow([
                r["id"], r["question"], r["difficulty"], r["correct"], r["gen_success"],
                r["attempts"], r["latency_ms"], r["input_tokens"], r["output_tokens"],
                r["estimated_cost_usd"], r["error_message"] or "",
            ])

    return json_path, csv_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Ask Your Data evaluation set.")
    parser.add_argument("--no-rag", action="store_true", help="Disable schema retrieval.")
    parser.add_argument("--no-few-shot", action="store_true", help="Disable few-shot retrieval.")
    parser.add_argument("--max-retries", type=int, default=3, help="Max self-correction attempts.")
    args = parser.parse_args()

    out = run_evals(no_rag=args.no_rag, no_few_shot=args.no_few_shot, max_retries=args.max_retries)
    s = out["summary"]

    print("\n=== Ask Your Data Eval Results ===")
    print(f"Provider/model : {s['llm_provider']} / {s['llm_model']}")
    print(f"RAG            : {'off' if s['no_rag'] else 'on'}   "
          f"Few-shot       : {'off' if s['no_few_shot'] else 'on'}")
    print(f"Max retries    : {s['max_retries']}")
    print(f"Questions      : {s['total_questions']}")
    print(f"Overall accuracy: {s['overall_accuracy']*100:.1f}%")
    for diff in ("easy", "medium", "hard"):
        d = s["accuracy_by_difficulty"].get(diff, {})
        print(f"  {diff:6s}: {d.get('accuracy',0)*100:5.1f}%  ({d.get('count',0)} questions)")
    print(f"Avg latency    : {s['avg_latency_ms']} ms")
    print(f"Avg cost       : ${s['avg_cost_usd']:.6f}  (total ${s['total_cost_usd']:.6f})")
    print(f"Avg attempts   : {s['avg_attempts']}")

    json_path, csv_path = save_results(out)
    print(f"\nSaved results: {json_path}")
    print(f"Saved results: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
