"""Answer summarization: turns SQL results into plain-language business answers.

The LLM receives the question, the executed result rows (truncated), and the
SQL reasoning, and returns 2-4 sentences in plain business language. A
deterministic fallback is used when no LLM provider is configured, so the
component works offline for tests and demos.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.llm.base import LLMModel

_MAX_ROWS_DISPLAY = 10


class AnswerGenerator:
    """Summarizes query results into a short business-language answer."""

    def __init__(self, llm: Optional[LLMModel] = None) -> None:
        self._llm = llm

    def summarize(
        self,
        question: str,
        columns: List[str],
        rows: List[Dict[str, Any]],
        reasoning: Optional[str] = None,
        sql: Optional[str] = None,
    ) -> str:
        """Return a 2-4 sentence plain-language answer.

        Returns the LLM's summary, or a deterministic fallback summary when no
        LLM is configured.
        """
        if self._llm is not None:
            return self._llm_summarize(question, columns, rows, reasoning, sql)
        return self._fallback_summary(question, columns, rows)

    # ------------------------------------------------------------------ LLM path

    def _llm_summarize(
        self,
        question: str,
        columns: List[str],
        rows: List[Dict[str, Any]],
        reasoning: Optional[str],
        sql: Optional[str],
    ) -> str:
        system = (
            "You are a business analyst. Summarize the following SQL query "
            "results in 2-4 sentences of plain, non-technical business language. "
            "Do not mention SQL, tables, or columns unless helpful. Focus on the "
            "business meaning. If there are no rows, say so plainly. "
            "Output only the summary text, no labels, no bullet points."
        )
        rows_preview = rows[:_MAX_ROWS_DISPLAY]
        user = (
            f"Question: {question}\n"
            f"Result columns: {columns}\n"
            f"Number of rows returned: {len(rows)}\n"
            f"Result rows (first {_MAX_ROWS_DISPLAY}): {rows_preview}\n"
            f"SQL reasoning: {reasoning or 'n/a'}"
        )
        try:
            return self._llm.generate(system, user, temperature=0.2).strip()
        except Exception:  # noqa: BLE001
            return self._fallback_summary(question, columns, rows)

    # ------------------------------------------------------------------ fallback

    @staticmethod
    def _fallback_summary(question: str, columns: List[str], rows: List[Dict[str, Any]]) -> str:
        if not rows:
            return "No data was found for your question."
        if len(rows) == 1 and len(columns) == 1:
            col = columns[0]
            val = rows[0].get(col)
            return f"The answer is {val} for {col}."
        top = rows[0]
        bits = ", ".join(f"{c}={top.get(c)}" for c in columns[:3])
        return (
            f"The query returned {len(rows)} row(s). "
            f"The top result shows {bits}. "
            f"Review the full result table for the complete picture."
        )
