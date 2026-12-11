"""Ask Your Data - Streamlit frontend.

Run with::

    streamlit run frontend/streamlit_app.py

The app calls the FastAPI backend (default http://localhost:8001) for
database-backed questions, and can also analyze CSV files uploaded directly
in the sidebar using in-memory pandas (no database required).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pandas as pd
import plotly.io as pio
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8080")

EXAMPLE_QUESTIONS = [
    "How many orders are there in total?",
    "How many customers are in each state?",
    "What is the average review score?",
    "Which payment types are used most often?",
    "What is the total revenue per month?",
    "Which products generate the most revenue?",
    "What is the average delivery time in days?",
    "What is the monthly revenue growth rate?",
    "Which is the top seller in each state by revenue?",
    "Which customers have placed more than one order?",
]


# --------------------------------------------------------------------------- API helpers

def _api(path: str, method: str = "GET", json_body: Optional[dict] = None, timeout: float = 30.0) -> httpx.Response:
    url = f"{API_BASE_URL}{path}"
    if method == "GET":
        return httpx.get(url, timeout=timeout)
    return httpx.post(url, json=json_body, timeout=timeout)


def ask_api(question: str) -> Dict[str, Any]:
    resp = _api("/ask", method="POST", json_body={"question": question}, timeout=60.0)
    resp.raise_for_status()
    return resp.json()


def health_api() -> Dict[str, Any]:
    resp = _api("/health", timeout=10.0)
    resp.raise_for_status()
    return resp.json()


def history_api(limit: int = 50) -> List[Dict[str, Any]]:
    resp = _api(f"/history?limit={limit}", timeout=10.0)
    resp.raise_for_status()
    return resp.json().get("items", [])


def metrics_api() -> Dict[str, Any]:
    resp = _api("/metrics", timeout=10.0)
    resp.raise_for_status()
    return resp.json()


# --------------------------------------------------------------------------- uploaded-file (pandas) helpers

def _save_uploaded_file(uploaded) -> str:
    """Save an uploaded CSV to the data/ folder and return its path."""
    from pathlib import Path

    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    save_path = data_dir / uploaded.name
    save_path.write_bytes(uploaded.getbuffer())
    return str(save_path)


def _load_uploaded_files() -> Dict[str, pd.DataFrame]:
    """Load all CSVs currently in data/ into a dict of {name: DataFrame}."""
    from pathlib import Path

    data_dir = Path("data")
    frames: Dict[str, pd.DataFrame] = {}
    if not data_dir.exists():
        return frames
    for csv_path in sorted(data_dir.glob("*.csv")):
        try:
            frames[csv_path.name] = pd.read_csv(csv_path)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not load {csv_path.name}: {exc}")
    return frames


def _normalize_value(v: Any) -> Any:
    """Convert numpy / pandas scalar types to plain Python types."""
    import numpy as np

    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    return v


def _answer_with_pandas(
    question: str,
    df: pd.DataFrame,
    llm,
) -> Dict[str, Any]:
    """Answer a question about an in-memory DataFrame using the LLM.

    The LLM writes a short pandas expression operating on ``df``. We evaluate
    it in a restricted namespace (only ``df`` and ``pd`` available) and return
    the answer text, result rows, columns, and a chart spec.
    """
    import textwrap

    columns = list(df.columns)
    dtypes = {c: str(df[c].dtype) for c in columns}
    sample = df.head(3).to_dict(orient="records")

    system = textwrap.dedent(
        f"""
        You are a data analyst. You have a pandas DataFrame called ``df`` with
        these columns and dtypes: {dtypes}.
        Sample rows (first 3): {sample}.

        Task: Write ONE line of pandas code that answers the user's question
        using only ``df`` and ``pd``. The code must produce a result that can
        be turned into rows/columns (a DataFrame, Series, or scalar).

        RULES:
        - Output ONLY the pandas code expression, nothing else.
        - No markdown fences, no explanations, no imports.
        - The expression is evaluated as: result = <your code>
        - Use only df and pd. Do not import anything.
        - For aggregations return a DataFrame (e.g. df.groupby(...)).
        - Keep it simple and safe.
        """
    ).strip()

    user = question

    input_tokens = 0
    output_tokens = 0
    error_context: Optional[str] = None

    for attempt in range(1, 4):  # up to 3 retries, like the SQL retry loop
        input_tokens = llm.count_tokens(system + user)
        try:
            code = llm.generate(system, user, temperature=0.0).strip()
        except Exception as exc:  # noqa: BLE001
            return {
                "success": False,
                "answer": f"LLM error: {exc}",
                "rows": [],
                "columns": [],
                "code": "",
                "input_tokens": input_tokens,
                "output_tokens": 0,
            }
        output_tokens = llm.count_tokens(code)

        # Evaluate the generated pandas code in a restricted namespace.
        safe_globals: Dict[str, Any] = {"__builtins__": {}}
        safe_locals: Dict[str, Any] = {"df": df, "pd": pd}
        try:
            result = eval(code, safe_globals, safe_locals)  # noqa: S307 (portfolio tool)
        except Exception as exc:  # noqa: BLE001
            error_context = (
                f"Attempt {attempt}: Code execution failed.\n"
                f"Code tried: {code}\n"
                f"Error: {exc}\n"
                f"Available columns: {columns}\n"
                "Please correct the pandas expression using only the available column names."
            )
            if attempt >= 3:
                return {
                    "success": False,
                    "answer": f"Could not run generated code after 3 attempts.\nLast error: {exc}\nLast code tried: {code}",
                    "rows": [],
                    "columns": [],
                    "code": code,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                }
            user = f"{question}\n\n{error_context}"
            continue

        # Success - normalize result.
        break

    # Normalize result into rows + columns.
    rows: List[Dict[str, Any]] = []
    columns: List[str] = []

    if isinstance(result, pd.DataFrame):
        columns = list(result.columns)
        raw_rows = result.head(100).to_dict(orient="records")
        rows = [{c: _normalize_value(r.get(c)) for c in columns} for r in raw_rows]
    elif isinstance(result, pd.Series):
        columns = [result.name or "value", "count"] if result.name else ["value", "count"]
        s = result.reset_index()
        s.columns = columns
        raw_rows = s.head(100).to_dict(orient="records")
        rows = [{c: _normalize_value(r.get(c)) for c in columns} for r in raw_rows]
    else:
        # Scalar result.
        columns = ["answer"]
        rows = [{"answer": _normalize_value(result)}]

    # Build a plain-language answer summary.
    if len(rows) == 0:
        answer = "No data found for your question."
    elif len(rows) == 1 and len(columns) == 1:
        val = rows[0].get(columns[0])
        answer = f"The answer is {val}."
    else:
        top = rows[0]
        bits = ", ".join(f"{c}={top.get(c)}" for c in columns[:3])
        answer = f"The query returned {len(rows)} row(s). Top result: {bits}."

    return {
        "success": True,
        "answer": answer,
        "rows": rows,
        "columns": columns,
        "code": code,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def _render_chart_from_rows(columns: List[str], rows: List[Dict[str, Any]], title: str) -> None:
    """Pick and render the most suitable chart (bar/line/pie/table) for rows."""
    from app.charts.chart_generator import ChartGenerator

    cg = ChartGenerator()
    chart = cg.build(columns, rows, title)

    chart_type = chart.get("chart_type", "table")
    spec = chart.get("spec", {})

    # Show the chart unless it's a plain table (table shown separately).
    if chart_type and chart_type != "table":
        try:
            fig = pio.from_json(json.dumps(spec)) if spec else None
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No chart to render.")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not render chart: {exc}")
    else:
        st.info("Result shown as table below (not chart-friendly).")


def _render_result_table(columns: List[str], rows: List[Dict[str, Any]]) -> None:
    st.subheader("Result table")
    if not rows:
        st.info("No rows returned.")
        return
    st.dataframe(rows, use_container_width=True, hide_index=True)


def _display_answer(result: Dict[str, Any]) -> None:
    """Render a single assistant turn (answer + chart + details expander)."""
    st.markdown(result.get("answer", "No answer returned."))

    # Chart is nested inside result["chart"] from the API response.
    chart = result.get("chart") or {}
    chart_type = chart.get("chart_type") or result.get("chart_type")
    if chart_type and chart_type != "table":
        st.subheader("Chart")
        spec = chart.get("spec") or result.get("chart_spec", {})
        try:
            fig = pio.from_json(json.dumps(spec)) if spec else None
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not render chart: {exc}")

    with st.expander("Show details", expanded=False):
        st.markdown("**Generated code / query**")
        code = result.get("code") or result.get("sanitized_sql") or result.get("sql")
        if code:
            lang = "python" if result.get("source") == "pandas" else "sql"
            st.code(code, language=lang)
        else:
            st.info("No code generated.")
        st.markdown("**Reasoning / answer**")
        st.write(result.get("reasoning") or result.get("answer") or "n/a")
        st.markdown("**Result data**")
        _render_result_table(result.get("columns", []), result.get("rows", []))
        meta_bits = []
        if result.get("attempts") is not None:
            meta_bits.append(f"attempts={result.get('attempts')}")
        if result.get("latency_ms") is not None:
            meta_bits.append(f"latency={result.get('latency_ms')} ms")
        if result.get("estimated_cost_usd") is not None:
            meta_bits.append(f"cost≈${result.get('estimated_cost_usd'):.6f}")
        if meta_bits:
            st.caption(" | ".join(meta_bits))


# --------------------------------------------------------------------------- pages

def page_chat(llm) -> None:
    """Main chat page. Supports database (backend) or uploaded-file (pandas) mode."""
    st.header("Ask Your Data")
    st.caption("Ask a business question in plain English. I'll answer with text, a chart, and the result table.")

    # Mode selector.
    mode = st.radio(
        "Data source",
        ["Database (SQL via backend)", "Uploaded file (pandas, in-memory)"],
        index=0,
        horizontal=True,
    )
    use_pandas = mode.startswith("Uploaded")

    # Sidebar file upload (shown when pandas mode is selected).
    if use_pandas:
        with st.sidebar:
            st.divider()
            st.subheader("Add data file")
            uploaded = st.file_uploader("Upload CSV", type=["csv"], key="file_uploader")
            if uploaded is not None:
                try:
                    save_path = _save_uploaded_file(uploaded)
                    st.success(f"Saved {uploaded.name} to data/")
                    # Reload all CSVs into session state.
                    st.session_state["uploaded_frames"] = _load_uploaded_files()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Upload failed: {exc}")

            # Show uploaded file info.
            frames = st.session_state.get("uploaded_frames", {})
            if frames:
                st.divider()
                st.subheader("Loaded file(s)")
                for name, df_info in frames.items():
                    st.write(f"**{name}**: {len(df_info)} rows × {len(df_info.columns)} cols")
                    st.caption(f"Columns: {', '.join(df_info.columns.tolist())}")

    # Process a clicked example question immediately (uses current mode).
    pending = st.session_state.pop("pending_question", None)
    if pending:
        st.session_state.setdefault("messages", [])
        if not st.session_state.messages or st.session_state.messages[-1].get("content") != pending:
            _process_question(pending, use_pandas, llm)
        st.rerun()

    # Initialize chat history.
    if "messages" not in st.session_state:
        st.session_state.messages: List[Dict[str, Any]] = []

    # Display prior messages.
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _display_answer(msg["content"])

    # Chat input.
    if prompt := st.chat_input("e.g. What is the total revenue per month?"):
        _process_question(prompt, use_pandas, llm)
        st.rerun()


def _process_question(question: str, use_pandas: bool, llm) -> None:
    """Process a question through SQL backend or pandas, then append to chat."""
    st.session_state.setdefault("messages", [])
    st.session_state.messages.append({"role": "user", "content": question})

    if use_pandas:
        frames = st.session_state.get("uploaded_frames", {})
        if not frames:
            result = {
                "success": False,
                "answer": "Please upload a CSV file first (sidebar → Add data file).",
                "rows": [], "columns": [], "code": "",
                "source": "pandas",
            }
        else:
            df_name = list(frames.keys())[0]
            df = frames[df_name]
            result = _answer_with_pandas(question, df, llm)
            result["source"] = "pandas"
            from app.charts.chart_generator import ChartGenerator
            cg = ChartGenerator()
            chart = cg.build(result["columns"], result["rows"], question)
            result["chart_type"] = chart["chart_type"]
            result["chart_spec"] = chart["spec"]
    else:
        try:
            resp = ask_api(question)
        except httpx.HTTPError as exc:
            resp = {"answer": f"Backend request failed: {exc}", "success": False}
        except Exception as exc:  # noqa: BLE001
            resp = {"answer": f"Unexpected error: {exc}", "success": False}
        result = resp
        result["source"] = "sql"

    st.session_state.messages.append({"role": "assistant", "content": result})


def page_metrics() -> None:
    st.header("Metrics")
    try:
        m = metrics_api()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load metrics: {exc}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total queries", m.get("total_queries", 0))
    c2.metric("Success rate", f"{m.get('success_rate_pct') or 0}%")
    c3.metric("Avg latency", f"{m.get('avg_latency_ms') or 0} ms")
    c4.metric("Avg cost", f"${m.get('avg_cost_usd') or 0:.6f}")

    st.divider()
    st.subheader("Recent query log")
    try:
        items = history_api(limit=50)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load history: {exc}")
        items = []

    if not items:
        st.info("No queries logged yet.")
        return

    df = pd.DataFrame(
        [
            {
                "asked_at": it.get("asked_at"),
                "question": it.get("question"),
                "success": it.get("success"),
                "attempts": it.get("attempts"),
                "latency_ms": it.get("latency_ms"),
                "cost_usd": round(it.get("estimated_cost_usd") or 0, 6),
                "sql": (it.get("sanitized_sql") or "")[:80],
            }
            for it in items
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Ask Your Data", page_icon="📊", layout="wide")

    st.sidebar.title("Ask Your Data")
    page = st.sidebar.radio("Navigate", ["Chat", "Metrics"], index=0)

    st.sidebar.divider()
    st.sidebar.subheader("Example questions")
    for q in EXAMPLE_QUESTIONS:
        if st.sidebar.button(q, key=f"ex_{q}", use_container_width=True):
            st.session_state["pending_question"] = q
            st.rerun()

    # Build LLM for pandas mode (offline fallback available).
    llm = None
    try:
        from app.llm.factory import create_llm

        try:
            llm = create_llm()
        except ValueError:
            # Offline stub so pandas mode still works without an API key.
            class _FallbackLLM:
                provider = "fallback"
                model = "stub"

                def generate(self, system: str, user: str, temperature: float = 0.0) -> str:
                    # Return a safe default pandas expression.
                    return "df.head(10)"

                def count_tokens(self, text: str) -> int:
                    return max(1, len(text) // 4)

            llm = _FallbackLLM()
    except Exception:  # noqa: BLE001
        llm = None

    if page == "Chat":
        page_chat(llm)
    else:
        page_metrics()

    st.sidebar.divider()
    st.sidebar.subheader("Model")
    st.sidebar.selectbox("LLM provider", ["openai", "anthropic", "nvidia"], index=0)
    st.sidebar.caption("Provider is set via LLM_PROVIDER in the backend .env.")
    st.sidebar.caption(f"API base: {API_BASE_URL}")


if __name__ == "__main__":
    main()
