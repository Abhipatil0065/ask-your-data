# Ask Your Data

An AI agent that answers business questions in plain English by generating SQL,
running it on a real PostgreSQL database, and returning an answer with a chart
and explanation.

Built as a portfolio project to transition from data analyst to AI engineer.
Clean, production-style Python with type hints, docstrings, and comments
throughout — designed to be defensible in interviews.

## Tech stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.11+ |
| Database | PostgreSQL 16 + pgvector (Docker Compose) |
| LLM | OpenAI or Anthropic behind one interface (`LLM_PROVIDER` env var) |
| Backend | FastAPI |
| Frontend | Streamlit |
| SQL parsing/validation | sqlglot |
| Vector search | pgvector (cosine similarity) |
| Embeddings | OpenAI `text-embedding-3-small` |
| Charts | Plotly |
| Tests | pytest |
| Config | `.env` (see `.env.example`; never hardcode keys) |

## Dataset

Brazilian E-Commerce Public Dataset by Olist (Kaggle): 9 related tables
(customers, orders, order_items, order_payments, order_reviews, products,
sellers, geolocation, product_category_name_translation).

**The CSV files are NOT committed.** Download them from Kaggle and place them in
`data/` before loading:

https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

## Project structure

```
ask-your-data/
├── app/
│   ├── api/            # FastAPI app, models, routes (/ask, /health, /history, /metrics)
│   ├── agent/          # SQL generation, answer summarization, orchestrator + retry loop
│   ├── charts/         # Plotly chart type selection + rendering
│   ├── db/             # admin vs read-only connections
│   ├── llm/            # OpenAI / Anthropic interface + factory
│   ├── logging/        # observability: query_logs table + metrics
│   ├── retrieval/      # schema + few-shot embedding storage & pgvector search
│   └── __init__.py
├── scripts/            # load_data.py, embed_schema.py, run_evals.py
├── evals/              # eval_set.json (50 questions), few_shot_examples.json (15), results/
├── frontend/           # streamlit_app.py
├── schema/             # schema.yaml (table/column documentation)
├── tests/              # unit + endpoint tests
├── data/               # CSVs go here (gitignored)
├── docker-compose.yml  # Postgres + pgvector
├── Dockerfile
├── requirements.txt
├── .env.example        # copy to .env and fill in secrets
└── README.md
```

## Architecture (Mermaid)

```mermaid
flowchart TD
    U[User question] --> S[Streamlit frontend]
    S -->|HTTP POST /ask| F[FastAPI backend]
    F --> A[AskYourDataAgent]
    A --> R1[Schema retrieval<br/>pgvector]
    A --> R2[Few-shot retrieval<br/>pgvector]
    A --> G[SQL generation<br/>LLM: OpenAI or Anthropic]
    G --> V[SQL safety validator<br/>sqlglot: SELECT only, LIMIT, timeout]
    V -->|retry up to 3x on error| G
    V --> E[Execute SQL<br/>read-only DB user]
    E --> Ans[Answer summarization<br/>LLM, 2-4 sentences]
    E --> C[Chart generation<br/>Plotly: bar/line/pie/table]
    E --> L[Observability log<br/>query_logs: latency, tokens, cost]
    Ans --> F
    C --> F
    L --> F
    F --> S
    S -->|Render answer + chart + SQL expander| U
    D[(PostgreSQL + pgvector<br/>Olist dataset)]:::db
    E -.-> D
    R1 -.-> D
    R2 -.-> D
    L -.-> D
    classDef db fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
```

## Setup

### 1. Clone and configure

```bash
cp .env.example .env
# Edit .env: set LLM_PROVIDER, OPENAI_API_KEY / ANTHROPIC_API_KEY,
# and Postgres credentials.
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Start PostgreSQL with pgvector (Docker)

```bash
docker compose up -d postgres
```

This launches `pgvector/pgvector:pg16` on the configured port (default 5432)
with a persistent volume. Docker is required for this step.

### 4. Load the Olist data

Download the Kaggle CSVs into `data/` (see "Dataset" above), then:

```bash
python -m scripts.load_data
```

This creates all tables with primary keys, foreign keys, and indexes, bulk-loads
the CSVs, and configures the read-only user (`READONLY_DB_USER`) that the agent
uses to execute generated SQL.

### 5. Build the schema + few-shot embeddings

```bash
python -m scripts.embed_schema
```

This reads `schema/schema.yaml` and `evals/few_shot_examples.json`, embeds them
(OpenAI `text-embedding-3-small`, or a local stub if no API key is set), and
upserts the vectors into the `schema_chunks` and `few_shot_examples` pgvector
tables.

## How to run the app

### Backend (FastAPI)

```bash
python -m app.api.main
# or: uvicorn app.api.main:app --reload
```

The API listens on port 8000:
- `POST /ask` — question → answer + SQL + chart + rows
- `GET /health` — service + database health
- `GET /history` — recent query logs
- `GET /metrics` — success rate, avg latency/cost

### Frontend (Streamlit)

```bash
API_BASE_URL=http://localhost:8000 streamlit run frontend/streamlit_app.py
```

Chat-style interface with:
- Answer, chart, and an expandable SQL + result table
- Sidebar with example questions and model selector
- Metrics page (query logs, success rate, average latency/cost)

### With Docker

The `Dockerfile` builds a Python 3.11 image exposing ports 8000 (FastAPI) and
8501 (Streamlit). Run one container per service, linking to the Postgres
container.

## How to run evals

The eval set (`evals/eval_set.json`) has 50 questions with ground-truth SQL
(15 easy, 20 medium, 15 hard), covering single-table lookups through multi-join
aggregations and date logic.

```bash
python -m scripts.run_evals
```

For each question it runs the full pipeline (retrieval → generation → safety
validation → execution, with self-correction retries), executes the ground-truth
SQL, and compares result sets order-insensitively (execution accuracy).

Add flags to run ablations:
```bash
python -m scripts.run_evals --no-rag              # without schema retrieval
python -m scripts.run_evals --no-few-shot         # without few-shot examples
python -m scripts.run_evals --max-retries 1       # no self-correction
```

Results are saved to a timestamped `evals/results/eval_<ts>.json` and `.csv`
so you can compare runs (with vs without RAG, few-shot, different models).

## Eval results

Run your own evals to populate this table. The columns report execution accuracy
(and overall), plus average latency/cost/retries.

| Run | RAG | Few-shot | Model | Overall | Easy | Medium | Hard | Avg latency | Avg cost | Avg retries |
|-----|-----|----------|-------|---------|------|--------|------|-------------|----------|-------------|
|     |     |          |       |         |      |        |      |             |          |             |

## Testing

```bash
pytest
```

What's covered:
- `tests/test_sql_safety.py` — blocks all write/DDL queries, multi-statement
  queries, and injection attempts; allows single SELECT; appends LIMIT when
  missing; strips comments.
- `tests/test_retrieval.py` — schema loading, table/column chunk counts,
  deterministic stub embeddings (offline).
- `tests/test_retry_loop.py` — happy path, retry after execution failure,
  exhausted retries, validation failure repaired on retry (LLM mocked).
- `tests/test_ask_endpoint.py` — end-to-end /ask logic with a mock agent.

Tests run offline with stubs/mocks; no database or LLM API key required.

## Design decisions (interview talking points)

1. **Read-only execution user.** The agent runs generated SQL as a dedicated
   PostgreSQL user with only `SELECT` on public tables (`app/db/connection.py`).
   This is defense in depth: even if the sqlglot validator is bypassed, the
   database cannot be mutated.

2. **Validate on the AST, then regenerate.** `sqlglot` parses the LLM output,
   checks it is exactly one `SELECT` (rejecting INSERT/UPDATE/DELETE/DDL,
   `SELECT ... INTO`, and multi-statement), and appends `LIMIT` when missing.
   The SQL is regenerated from the AST, which strips comments and neutralizes
   most injection techniques.

3. **Statement timeout.** Every executed query runs with `statement_timeout`
   (default 10s) so a runaway LLM query cannot hang the app.

4. **Retrieval-augmented prompts.** Only the most relevant schema tables/
   columns and few-shot examples are embedded into the LLM prompt via pgvector
   cosine similarity, keeping prompts small, cheap, and focused instead of
   dumping the whole schema.

5. **Chunk per table AND per column.** Schema documentation is split into table
   chunks and column chunks so retrieval returns the specific columns a
   question needs, not just whole tables.

6. **Structured LLM output.** SQL generation returns JSON `{sql, reasoning}`,
   parsed defensively (tolerant of markdown fences), so the agent can log
   reasoning and the frontend can display it.

7. **Self-correction loop.** Failed queries (validation or execution errors) are
   fed back to the LLM with the failed SQL and error message, retried up to
   `MAX_SQL_RETRIES` times.

8. **Observability.** Every request is logged to `query_logs` (question,
   retrieved tables, generated/sanitized SQL, attempts, success/failure,
   per-step latency, input/output tokens, estimated cost), powering the
   `/history` and `/metrics` endpoints and the Streamlit metrics page.

9. **Offline capability.** A deterministic `StubEmbeddingProvider` and a
   fallback LLM let the retrieval and agent logic be instantiated and tested
   without API keys or network access.

## Limitations

- Chart type selection is heuristic (bar/line/pie/table based on result shape);
  it won't cover every analytical nuance.
- Cost estimates use placeholder per-1M-token rates; update them in `.env` to
  match current provider pricing.
- Embedding quality depends on OpenAI `text-embedding-3-small`; the stub
  provider is for offline/dev use only.
- The eval set is specific to the Olist schema; ground-truth SQL must be
  maintained if the schema changes.
- No authentication/rate limiting on the API (intended for a portfolio demo).

## Future improvements

- Query result caching for repeated questions.
- SQL execution plan analysis to warn about expensive queries before running.
- Multi-turn conversation context (remember previous questions in a session).
- Additional chart types (scatter, histogram) and interactive drill-down.
- User authentication, rate limiting, and query quotas on the API.
- CI/CD pipeline running tests and evals on every push.

## License

MIT. Built for educational / portfolio purposes.
