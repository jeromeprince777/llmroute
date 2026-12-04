# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.5.14 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY benchmarks ./benchmarks

RUN uv sync --locked --no-dev --no-editable


FROM python:3.12-slim AS runtime

RUN groupadd --gid 10001 llmroute \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin llmroute \
    && mkdir -p /data \
    && chown -R llmroute:llmroute /data

WORKDIR /app

COPY --from=builder --chown=llmroute:llmroute /app/.venv /app/.venv
COPY --from=builder --chown=llmroute:llmroute /app/benchmarks /app/benchmarks
COPY --chown=llmroute:llmroute config.example.yaml /app/config.example.yaml
COPY --chown=llmroute:llmroute alembic.ini /app/alembic.ini
COPY --chown=llmroute:llmroute migrations /app/migrations

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LLMROUTE_HOST="0.0.0.0" \
    LLMROUTE_PORT="8000" \
    LLMROUTE_DATABASE_URL="sqlite:////data/llmroute.db" \
    LLMROUTE_CONFIG_PATH="/app/config.example.yaml" \
    LLMROUTE_LOG_RAW_PROMPTS="false" \
    LLMROUTE_ALLOW_PAID_BENCHMARKS="false"

USER llmroute
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "llmroute.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
