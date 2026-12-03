# LLMRoute

**Evidence-based LLM routing engine powered by LiteLLM.**

LLMRoute selects models using application-specific benchmarks, empirically verified capabilities, estimated inference cost, latency, and reliability—explaining *why* a model was selected, *why* alternatives were rejected, and *which* benchmark evidence supports the decision.

## Problem Statement

Teams integrating multiple LLM providers run into recurring reliability and cost problems:
- Provider APIs and capability behavior vary inconsistently across vendors and versions.
- Provider marketing claims (such as JSON Schema compliance or tool-calling reliability) do not always hold up on application-specific payloads.
- Expensive frontier models are often used for structured tasks that cheaper or local models handle reliably.
- Upstream model updates can introduce silent regressions.
- Generic proxy routers make selection and fallback behavior hard to inspect, reproduce, or audit—sometimes silently falling back to models that lack mandatory capabilities.

## How LLMRoute Differs

LLMRoute is **not** a generic LiteLLM Proxy clone or a black-box preference router like LMSYS RouteLLM.

| System | Primary Mechanism | LLMRoute Differentiation |
|---|---|---|
| **LiteLLM Proxy** | Multi-provider API translation, load balancing, static fallbacks | LLMRoute uses LiteLLM as its execution adapter while adding empirical capability verification, strict policy filtering, and per-candidate explanation traces. |
| **LMSYS RouteLLM** | Learned classifiers on Chatbot Arena preference pairs | LLMRoute uses deterministic, inspectable policies and application-specific probes (JSON Schema, tool arguments, budgets) instead of black-box chat preference scores. |
| **Gateway / Semantic Routers** | Static traffic splits or embedding intent routing | LLMRoute verifies actual model capabilities before routing and preserves mandatory capabilities during fallback. |

See [ADR-001](docs/decisions/ADR-001-differentiation-and-architecture.md) for the full comparative analysis.

## Architecture

```mermaid
flowchart LR
    Req["Request + Policy"] --> S1["Stage 1: Capability, Context & Budget Filter"]
    S1 --> S2["Stage 2: Quality, Reliability & Freshness Filter"]
    S2 --> S3["Stage 3: Deterministic Ranking & Trace"]
    S3 --> S4["Stage 4: LiteLLM / Mock Execution"]
    S4 -- "Failure" --> S5["Stage 5: Capability-Aware Fallback"]
    S5 --> S4
```

## Quick Start (Development)

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run llmroute --version
uv run pytest --cov=llmroute
```

> **Note:** LLMRoute v0.1.0 is currently under active sprint development. Core registry, provider adapters, benchmarking, routing engine, FastAPI gateway, and the offline `llmroute demo` are tracked in the [v0.1.0 milestone](https://github.com/jeromeprince777/llmroute/milestone/1).

## Security Model

- Credentials are referenced by environment variable name only (`api_key_env`), never committed or logged.
- Raw prompt and response logging is disabled by default.
- Benchmark evaluators are deterministic and never execute model-generated code.
- Paid provider benchmarks require explicit operator authorization.

See [docs/security.md](docs/security.md) and [SECURITY.md](SECURITY.md) for details.

## Roadmap

- **P0 (v0.1.0 Core MVP)**: Model registry, LiteLLM + deterministic mock adapters, capability probes, two-stage policy filtering, explainable ranking, capability-aware fallback, FastAPI gateway, Typer CLI, offline demo.
- **P1 (v0.1.0 Extended MVP)**: OpenAI-compatible chat completions subset, Ollama integration, SQLite benchmark/trace history, regression detection, Docker packaging, OpenTelemetry metrics.
- **P2 (Post-v0.1.0)**: Web dashboard, Redis distributed state, Prometheus/Grafana templates, adaptive feedback routing, streaming, MCP server.

## Contributing & License

Contributions are welcome—see [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under the [MIT License](LICENSE).
