"""End-to-end test for the /ask endpoint logic (app/api/main.py).

Exercises the same code path the POST /ask handler runs: agent.ask() ->
answer summarization -> chart selection -> response. A mock agent is injected
so no database, LLM API, or running server is required.
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.api import main  # noqa: E402
from app.api.models import AskRequest  # noqa: E402
from app.agent.answer_generator import AnswerGenerator  # noqa: E402
from app.charts.chart_generator import ChartGenerator  # noqa: E402


class _MockAgent:
    class _Result:
        def __init__(self):
            self.question = "How many orders?"
            self.success = True
            self.sql = "SELECT COUNT(*) FROM orders"
            self.sanitized_sql = "SELECT COUNT(*) FROM orders LIMIT 1000;"
            self.reasoning = "Counts all rows in orders."
            self.rows = [{"count": 42}]
            self.columns = ["count"]
            self.row_count = 1
            self.attempts = 1
            self.error_message = None
            self.latency_ms = 123.45
            self.retrieved_tables = ["orders"]
            self.input_tokens = 100
            self.output_tokens = 50
            self.estimated_cost_usd = 0.000012

        def __iter__(self):
            return iter(())

    def ask(self, question):
        return self._Result()


def test_ask_endpoint_logic():
    main._agent = _MockAgent()
    main._answer_generator = AnswerGenerator()
    main._chart_generator = ChartGenerator()
    try:
        req = AskRequest(question="How many orders?")
        resp = asyncio.run(main.ask(req))
    finally:
        main._agent = None
        main._answer_generator = None
        main._chart_generator = None

    assert resp.success is True
    assert resp.answer
    assert resp.sanitized_sql == "SELECT COUNT(*) FROM orders LIMIT 1000;"
    assert resp.row_count == 1
    assert resp.rows == [{"count": 42}]
    assert resp.chart.chart_type in ("table", "bar", "line", "pie")
    assert resp.latency_ms == 123.45
    assert resp.attempts == 1
    assert resp.error_message is None
