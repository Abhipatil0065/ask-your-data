# Multi-stage Dockerfile for Ask Your Data
# Build stage
FROM python:3.11-slim AS builder

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System deps needed to build some Python wheels (psycopg2).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --prefix=/install -r requirements.txt

# Runtime stage
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# libpq for psycopg2 at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local
COPY app ./app
COPY scripts ./scripts
COPY schema ./schema
COPY evals ./evals
COPY tests ./tests
COPY frontend ./frontend

# Create a non-root user for safety.
RUN useradd --create-home askdata && chown -R askdata:askdata /app
USER askdata

ENV PYTHONPATH=/app

# Expose ports for the two services (run one container per service).
EXPOSE 8000 8501

CMD ["python", "-m", "app.api.main"]
