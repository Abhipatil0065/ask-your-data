"""Chart generation: pick a suitable chart type and render a Plotly spec.

Allowed chart types: bar, line, pie, table. The choice is driven purely by the
shape of the result set (column count, data types, cardinality), so the output
is deterministic and safe.

Returns a dict: ``{"chart_type", "title", "spec"}`` where ``spec`` is a Plotly
figure serialized to JSON (``fig.to_json()``). The frontend renders it with
Plotly. When the result is not chart-friendly, ``chart_type`` is ``"table"``
and the spec renders an HTML-ish table via Plotly's ``go.Table``.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

import plotly.graph_objects as go
import plotly.express as px


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_date_like(v: Any) -> bool:
    if isinstance(v, (datetime, date)):
        return True
    if isinstance(v, str):
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
            return True
        except Exception:
            return False
    return False


def _column_kind(values: List[Any]) -> str:
    """Classify a column's values as 'numeric', 'date', or 'categorical'."""
    if not values:
        return "categorical"
    numeric = sum(1 for v in values if _is_number(v))
    dates = sum(1 for v in values if _is_date_like(v))
    total = len(values)
    if numeric / total >= 0.8:
        return "numeric"
    if dates / total >= 0.8:
        return "date"
    return "categorical"


def _extract_column(rows: List[Dict[str, Any]], col: str) -> List[Any]:
    return [r.get(col) for r in rows]


class ChartGenerator:
    """Chooses a chart type and builds a Plotly spec from query results."""

    def build(
        self,
        columns: List[str],
        rows: List[Dict[str, Any]],
        question: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return ``{"chart_type", "title", "spec"}`` for the result set."""
        if not columns or not rows:
            return {
                "chart_type": "table",
                "title": question or "Results",
                "spec": self._table_spec(columns, rows),
            }

        kinds = {col: _column_kind(_extract_column(rows, col)) for col in columns}
        numeric_cols = [c for c, k in kinds.items() if k == "numeric"]
        date_cols = [c for c, k in kinds.items() if k == "date"]
        cat_cols = [c for c, k in kinds.items() if k == "categorical"]

        title = question or "Query results"

        # --- time series: one date + one numeric -> line
        if date_cols and len(numeric_cols) == 1:
            x_col = date_cols[0]
            y_col = numeric_cols[0]
            return {
                "chart_type": "line",
                "title": title,
                "spec": self._line_spec(rows, x_col, y_col, title),
            }

        # --- one categorical + one numeric -> bar (few categories) or table
        if len(numeric_cols) == 1 and len(cat_cols) == 1 and len(columns) == 2:
            cat_col = cat_cols[0]
            y_col = numeric_cols[0]
            unique = [r.get(cat_col) for r in rows]
            if len(set(unique)) <= 12:
                return {
                    "chart_type": "bar",
                    "title": title,
                    "spec": self._bar_spec(rows, cat_col, y_col, title),
                }
            return {
                "chart_type": "table",
                "title": title,
                "spec": self._table_spec(columns, rows),
            }

        # --- single numeric column distributed across a category -> pie
        if len(numeric_cols) == 1 and len(cat_cols) >= 1:
            y_col = numeric_cols[0]
            for cat_col in cat_cols:
                unique = [r.get(cat_col) for r in rows]
                if 2 <= len(set(unique)) <= 10:
                    return {
                        "chart_type": "pie",
                        "title": title,
                        "spec": self._pie_spec(rows, cat_col, y_col, title),
                    }

        # --- default: table
        return {
            "chart_type": "table",
            "title": title,
            "spec": self._table_spec(columns, rows),
        }

    # ------------------------------------------------------------------ specs

    @staticmethod
    def _line_spec(
        rows: List[Dict[str, Any]], x_col: str, y_col: str, title: str
    ) -> str:
        xs = [r.get(x_col) for r in rows]
        ys = [r.get(y_col) for r in rows]
        fig = px.line(x=xs, y=ys, title=title, labels={"x": x_col, "y": y_col})
        fig.update_layout(xaxis_title=x_col, yaxis_title=y_col)
        return fig.to_json()

    @staticmethod
    def _bar_spec(
        rows: List[Dict[str, Any]], x_col: str, y_col: str, title: str
    ) -> str:
        xs = [str(r.get(x_col)) for r in rows]
        ys = [r.get(y_col) for r in rows]
        fig = px.bar(x=xs, y=ys, title=title, labels={"x": x_col, "y": y_col})
        fig.update_layout(xaxis_title=x_col, yaxis_title=y_col)
        return fig.to_json()

    @staticmethod
    def _pie_spec(
        rows: List[Dict[str, Any]], names_col: str, values_col: str, title: str
    ) -> str:
        names = [str(r.get(names_col)) for r in rows]
        values = [r.get(values_col) for r in rows]
        fig = px.pie(names=names, values=values, title=title)
        return fig.to_json()

    @staticmethod
    def _table_spec(columns: List[str], rows: List[Dict[str, Any]]) -> str:
        header = list(columns)
        cells = [[r.get(c) for c in columns] for r in rows]
        fig = go.Figure(
            data=[
                go.Table(
                    header=dict(values=header, fill_color="#2c3e50", align="left"),
                    cells=dict(values=list(zip(*cells)) if cells else [[] for _ in columns]),
                )
            ]
        )
        fig.update_layout(title="Results")
        return fig.to_json()
