# LLMRoute Architecture

LLMRoute is layered so that deterministic routing policy, capability verification, persistence, and provider transport remain cleanly decoupled.

## High-Level Flow

```mermaid
flowchart TD
    Client["CLI / FastAPI Gateway"] --> Policy["Policy Engine (Stage 1 & 2 Filters)"]
    Registry["YAML Model Registry"] --> Policy
    Storage["SQLite / SQLAlchemy Evidence Store"] --> Registry
    Policy --> Ranker["Ranking Engine (Stage 3) & Trace Builder"]
    Ranker --> Exec["Execution & Fallback Controller (Stage 4 & 5)"]
    Exec --> Adapter["Unified Async Provider Interface"]
    Adapter --> LiteLLM["LiteLLM Adapter (Cloud / Ollama)"]
    Adapter --> Mock["Deterministic Mock Adapter (Offline)"]
    Bench["Benchmark & Probe Engine"] --> Adapter
    Bench --> Storage
```

## Module Responsibilities

- `src/llmroute/config.py`: Application settings (`pydantic-settings`), localhost-safe server defaults, logging privacy flags, and paid-benchmark authorization guards.
- `src/llmroute/core/registry.py` *(Issue #2)*: YAML model registry loader/validator keeping `declared_capabilities` separate from `verified_capabilities`.
- `src/llmroute/providers/` *(Issue #3)*: Unified async protocol, normalized error taxonomy, `LiteLLMAdapter`, and offline `MockProviderAdapter`.
- `src/llmroute/benchmarks/` *(Issues #4, #11)*: Deterministic capability evaluators, benchmark runner, and regression detector.
- `src/llmroute/core/policy.py`, `filters.py`, `ranking.py`, `router.py`, `fallback.py` *(Issues #6, #7, #8)*: Five-stage deterministic routing and explainable trace engine.
- `src/llmroute/storage/` *(Issue #5)*: SQLAlchemy 2.x + Alembic SQLite persistence for benchmark history and routing traces (no raw prompt storage by default).
- `src/llmroute/api/` *(Issue #9)*: Versioned FastAPI gateway and documented OpenAI-compatible `/v1/chat/completions` subset.
- `src/llmroute/cli.py` *(Issue #10)*: Typer + Rich CLI and credential-free offline `llmroute demo`.
- `src/llmroute/telemetry/` *(Issue #12)*: OpenTelemetry spans, operational `/metrics`, and secret-redacted structured logs.
