"""Unit tests for the self-correction retry loop (app/agent/orchestrator.py).

Runs offline with a fake LLM and a monkeypatched SQL executor: no database or
LLM API is required. Covers the happy path, a successful retry after an
execution failure, exhausted retries, and a safety-validation failure that is
repaired on the second attempt.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.agent.orchestrator import AskYourDataAgent  # noqa: E402


def _resp(sql, reasoning):
    return json.dumps({"sql": sql, "reasoning": reasoning})


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.provider = "fake"
        self.model = "fake"

    def generate(self, system, user, temperature=0.0):
        self.calls += 1
        return self.responses.pop(0)

    def count_tokens(self, text):
        return len(text) // 4


class FakeAgent(AskYourDataAgent):
    """AskYourDataAgent with fake LLM and fake SQL executor (no DB)."""

    def __init__(self, llm, exec_outcomes):
        self._llm = llm
        self._max_retries = 3
        self._max_rows = 1000
        self._statement_timeout_ms = 10000
        self._exec_outcomes = list(exec_outcomes)
        self._schema_retriever = _FakeRetriever("schema", [{"metadata": {"table_name": "orders"}}])
        self._few_shot_retriever = _FakeRetriever("fewshot", [])
        from app.agent.sql_generator import SQLGenerator
        self._generator = SQLGenerator(llm, self._schema_retriever, self._few_shot_retriever)

    def _execute_sql(self, sql):
        return self._exec_outcomes.pop(0)


class _FakeRetriever:
    def __init__(self, name, chunks):
        self.name = name
        self._chunks = chunks

    def context_string(self, question, top_k=6):
        return f"{self.name} context"

    def retrieve(self, question, top_k=6):
        return list(self._chunks)


def _outcome(success, rows=None, columns=None, error=None):
    return {
        "success": success,
        "rows": rows or [],
        "columns": columns or [],
        "row_count": len(rows or []),
        "error_message": error,
    }


def test_happy_path_one_attempt():
    llm = FakeLLM([_resp("SELECT COUNT(*) FROM orders", "count orders")])
    agent = FakeAgent(llm, [_outcome(True, [{"count": 5}], ["col1"])])
    res = agent.ask("How many orders?")
    assert res.success is True
    assert res.attempts == 1
    assert res.sanitized_sql == "SELECT COUNT(*) FROM orders LIMIT 1000;"
    assert res.rows == [{"count": 5}]
    assert res.error_message is None


def test_retry_after_execution_failure():
    llm = FakeLLM([
        _resp("SELECT * FROM nope", "bad table"),
        _resp("SELECT COUNT(*) FROM orders", "fixed"),
    ])
    agent = FakeAgent(llm, [
        _outcome(False, error="relation nope does not exist"),
        _outcome(True, [{"count": 5}], ["col1"]),
    ])
    res = agent.ask("How many orders?")
    assert res.success is True
    assert res.attempts == 2
    assert llm.calls == 2
    assert res.error_message is None


def test_exhausted_retries():
    llm = FakeLLM([_resp("SELECT * FROM bad", "bad")] * 3)
    agent = FakeAgent(llm, [
        _outcome(False, error="err1"),
        _outcome(False, error="err2"),
        _outcome(False, error="err3"),
    ])
    res = agent.ask("x")
    assert res.success is False
    assert res.attempts == 3
    assert res.error_message is not None


def test_validation_failure_then_repair():
    # First attempt emits an INSERT (blocked by validation), second is a valid SELECT.
    llm = FakeLLM([
        _resp("INSERT INTO orders VALUES (1)", "bad"),
        _resp("SELECT COUNT(*) FROM orders", "fixed"),
    ])
    agent = FakeAgent(llm, [_outcome(True, [{"count": 1}], ["col1"])])
    res = agent.ask("x")
    assert res.success is True
    assert res.attempts == 2
    assert llm.calls == 2
    assert res.sanitized_sql == "SELECT COUNT(*) FROM orders LIMIT 1000;"
