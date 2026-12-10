"""SQL generation: turns a business question into a safe SELECT + reasoning.

The generator builds a system prompt that includes:

* the retrieved schema subset (relevant tables/columns only),
* retrieved few-shot question->SQL examples,
* explicit rules (SELECT only, single statement, JSON output).

It asks the LLM for structured JSON output ``{"sql", "reasoning"}`` and parses
it back. Parse failures are surfaced so the caller (retry loop) can decide what
to do.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.llm.base import LLMModel
from app.retrieval.few_shot_retriever import FewShotRetriever
from app.retrieval.schema_retriever import SchemaRetriever

_SYSTEM_TEMPLATE = """You are an expert PostgreSQL SQL developer for an e-commerce
analytics assistant called "Ask Your Data".

Your task: convert the user's business question into a single, safe,
read-only PostgreSQL SELECT statement.

RULES:
1. Output ONLY a JSON object with exactly two keys: "sql" and "reasoning".
   No markdown fences, no extra text outside the JSON.
2. "sql": one PostgreSQL SELECT statement only. No INSERT/UPDATE/DELETE/
   DROP/ALTER/CREATE/TRUNCATE, no SELECT ... INTO, no multiple statements.
3. Use only tables and columns listed in the schema below. Do not invent
   columns or tables.
4. When a question mentions product categories, join through
   product_category_name_translation to use the English category names.
5. Prefer explicit column lists over SELECT * for analytical queries.
6. "reasoning": 1-3 sentences in plain language explaining how the SQL answers
   the question.
7. Do not put comments inside the SQL.

SCHEMA (relevant subset):
{schema_context}

FEW-SHOT EXAMPLES (similar questions and their SQL):
{few_shot_context}
"""


@dataclass
class GenerationResult:
    """Outcome of generating SQL for a question."""

    success: bool
    sql: Optional[str] = None
    reasoning: Optional[str] = None
    raw_response: Optional[str] = None
    error_message: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0


class SQLGenerator:
    """Generates a candidate SQL statement (and reasoning) for a question."""

    def __init__(
        self,
        llm: LLMModel,
        schema_retriever: SchemaRetriever,
        few_shot_retriever: FewShotRetriever,
        schema_top_k: int = 6,
        few_shot_top_k: int = 5,
    ) -> None:
        self._llm = llm
        self._schema_retriever = schema_retriever
        self._few_shot_retriever = few_shot_retriever
        self._schema_top_k = schema_top_k
        self._few_shot_top_k = few_shot_top_k

    def _build_system_prompt(self, question: str) -> str:
        schema_context = self._schema_retriever.context_string(
            question, top_k=self._schema_top_k
        )
        few_shot_context = self._few_shot_retriever.context_string(
            question, top_k=self._few_shot_top_k
        )
        return _SYSTEM_TEMPLATE.format(
            schema_context=schema_context,
            few_shot_context=few_shot_context,
        )

    @staticmethod
    def _parse_json_response(text: str) -> Dict[str, Any]:
        """Parse a JSON object from the LLM response.

        Tolerates markdown fences and extra surrounding text by locating the
        first balanced ``{...}`` block.
        """
        cleaned = text.strip()
        # Strip markdown fences if present.
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Fallback: find the first {...} block.
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"Could not parse JSON from LLM response: {text!r}")

    def generate(
        self,
        question: str,
        error_context: Optional[str] = None,
    ) -> GenerationResult:
        system_prompt = self._build_system_prompt(question)
        user_prompt = question
        if error_context:
            user_prompt = (
                f"{question}\n\n{error_context}\n"
                "Please correct the SQL and reply again with the same JSON format."
            )

        input_tokens = self._llm.count_tokens(system_prompt + user_prompt)

        try:
            raw_response = self._llm.generate(system_prompt, user_prompt, temperature=0.0)
        except Exception as exc:  # noqa: BLE001
            return GenerationResult(
                success=False,
                error_message=f"LLM generation error: {exc}",
                input_tokens=input_tokens,
            )

        output_tokens = self._llm.count_tokens(raw_response)

        try:
            parsed = self._parse_json_response(raw_response)
        except Exception as exc:
            return GenerationResult(
                success=False,
                error_message=f"Failed to parse LLM JSON output: {exc}",
                raw_response=raw_response,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        sql = parsed.get("sql")
        reasoning = parsed.get("reasoning")
        if not sql:
            return GenerationResult(
                success=False,
                error_message="LLM output did not include a 'sql' field.",
                raw_response=raw_response,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        return GenerationResult(
            success=True,
            sql=sql,
            reasoning=reasoning,
            raw_response=raw_response,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
