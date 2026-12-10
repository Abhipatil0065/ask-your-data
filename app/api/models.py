"""Pydantic request/response models for the Ask Your Data API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., description="Business question in plain English.")


class ChartSpec(BaseModel):
    chart_type: str = Field(..., description="One of: bar, line, pie, table.")
    title: str
    spec: Dict[str, Any] = Field(..., description="Plotly figure spec (parsed JSON).")


class AskResponse(BaseModel):
    answer: str
    sql: Optional[str] = None
    sanitized_sql: Optional[str] = None
    reasoning: Optional[str] = None
    rows: List[Dict[str, Any]] = []
    columns: List[str] = []
    row_count: int = 0
    attempts: int = 0
    success: bool = False
    error_message: Optional[str] = None
    latency_ms: float
    chart: ChartSpec
    retrieved_tables: List[str] = []
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class HealthResponse(BaseModel):
    status: str
    database: bool


class HistoryItem(BaseModel):
    id: int
    asked_at: str
    question: str
    retrieved_tables: List[str]
    generated_sql: Optional[str]
    sanitized_sql: Optional[str]
    reasoning: Optional[str]
    attempts: int
    success: bool
    error_message: Optional[str]
    latency_ms: Optional[float]
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    step_timings: List[Dict[str, Any]]


class HistoryResponse(BaseModel):
    items: List[HistoryItem]


class MetricsResponse(BaseModel):
    total_queries: int
    successful_queries: int
    success_rate_pct: Optional[float]
    avg_latency_ms: Optional[float]
    avg_attempts: Optional[float]
    avg_cost_usd: Optional[float]
    total_cost_usd: Optional[float]
