# LLMRoute Architecture

LLMRoute is layered so that deterministic routing policy, capability verification, persistence, telemetry, and provider transport remain cleanly decoupled.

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
    Telemetry["OpenTelemetry & Redacted Logging"] --> Client
```

## Module Map

- `src/llmroute/config.py`: `pydantic-settings` configuration with localhost-safe defaults (`127.0.0.1`), raw prompt logging disabled, and paid benchmarks disabled by default.
- `src/llmroute/schemas/`: Pydantic v2 contracts for registry profiles, policies, ranking traces, and API payloads.
- `src/llmroute/core/registry.py`: YAML model registry loader/validator separating `declared_capabilities` from `verified_capabilities`.
- `src/llmroute/core/policy.py` & `filters.py`: Policy catalog and two-stage deterministic filtering (Stage 1 hard constraints + Stage 2 quality/freshness/reliability thresholds).
- `src/llmroute/core/ranking.py` & `router.py`: Multi-strategy ranking (`lowest_cost`, `lowest_latency`, `highest_quality`, `balanced`), safe min-max normalization, deterministic tie-breaking, and `RoutingTrace` generation.
- `src/llmroute/core/fallback.py`: Capability-preserving Stage 5 fallback controller, error classification, budget guard, and structured JSON/Schema output validation.
- `src/llmroute/providers/`: Unified async `ProviderAdapter`, secret redaction (`redact_secrets`), `LiteLLMAdapter` (with SSRF URL guards), and deterministic `MockProviderAdapter`.
- `src/llmroute/benchmarks/`: Deterministic probe evaluators, suite loader, async `BenchmarkRunner`, regression detector, and 4-strategy baseline comparison harness.
- `src/llmroute/storage/` & `migrations/`: SQLAlchemy 2.x ORM, privacy-sanitized repository, and Alembic SQLite migrations.
- `src/llmroute/api/`: Versioned FastAPI gateway, bearer auth, payload size limits, and OpenAI-compatible `/v1/chat/completions` subset.
- `src/llmroute/telemetry/`: OpenTelemetry span manager, operational Prometheus/JSON metrics, and secret-redacted JSON log formatter.
- `src/llmroute/cli.py`: Typer + Rich CLI and offline deterministic `llmroute demo`.
