# LLMRoute

[![PyPI version](https://img.shields.io/pypi/v/llmroute-ai)](https://pypi.org/project/llmroute-ai/)
[![CI](https://github.com/jeromeprince777/llmroute/actions/workflows/ci.yml/badge.svg)](https://github.com/jeromeprince777/llmroute/actions/workflows/ci.yml)
[![Security](https://github.com/jeromeprince777/llmroute/actions/workflows/security.yml/badge.svg)](https://github.com/jeromeprince777/llmroute/actions/workflows/security.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Evidence-based LLM routing engine powered by LiteLLM.**

LLMRoute selects models using application-specific benchmarks, empirically verified capabilities, estimated inference cost, latency, and reliability—explaining *why* a model was selected, *why* alternatives were rejected, and *which* benchmark evidence supports the decision.

- **PyPI package:** [`llmroute-ai`](https://pypi.org/project/llmroute-ai/) (`v0.1.0`)
- **Python module & CLI:** `import llmroute` / `llmroute`
- **Repository:** https://github.com/jeromeprince777/llmroute

## Problem Statement

Teams integrating multiple LLM providers run into recurring reliability and cost problems:
- Provider APIs and capability behavior vary inconsistently across vendors and model versions.
- Provider marketing claims (such as JSON Schema compliance or tool calling) do not always hold up on application payloads.
- Expensive frontier models are frequently used for structured tasks that cheaper or local models handle reliably.
- Upstream model updates can introduce silent capability or latency regressions.
- Generic proxy routers make selection difficult to inspect and can silently fall back to models that lack mandatory request capabilities.

## Project Differentiation

LLMRoute is **not** a generic LiteLLM Proxy clone or a black-box preference router like LMSYS RouteLLM.

| System | Primary Mechanism | LLMRoute Differentiation |
|---|---|---|
| **LiteLLM Proxy** | Multi-provider API translation, load balancing, static fallbacks | LLMRoute uses LiteLLM as its execution adapter while owning empirical capability verification, strict 2-stage policy filtering, and per-candidate explanation traces. |
| **LMSYS RouteLLM** | Learned classifiers on Chatbot Arena preference pairs | LLMRoute uses deterministic, inspectable policies and application-specific probes (JSON Schema, tool arguments, budgets) rather than black-box chat preference scores. |
| **Gateway / Semantic Routers** | Static traffic splits or embedding intent routing | LLMRoute verifies actual model capabilities before routing and preserves all mandatory constraints during fallback. |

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

See [docs/architecture.md](docs/architecture.md) and [docs/routing.md](docs/routing.md) for module responsibilities and the 5-stage pipeline specification.

## Installation & Quick Start

Requires Python 3.12+.

### From PyPI

```bash
pip install llmroute-ai
llmroute --version
llmroute demo
```

### With `uv` (From Source)

```bash
git clone https://github.com/jeromeprince777/llmroute.git
cd llmroute
uv sync --locked
uv run llmroute --version
uv run llmroute demo
```

### With Docker Compose

```bash
docker compose up --build
# Gateway binds to 127.0.0.1:8000 with SQLite persistence
```

## Offline Demo

Run a complete deterministic routing, fallback, and baseline comparison demo without any API keys or external network calls:

```text
$ llmroute demo
┌───────────────────────── [SIMULATED OFFLINE DEMO] ──────────────────────────┐
│ All inference and benchmark metrics below use deterministic                 │
│ MockProviderAdapter fixtures.                                               │
│ Simulated results do NOT represent live commercial LLM performance.         │
└─────────────────────────────────────────────────────────────────────────────┘
Stage 1-3 Winner: mock-fast-json
Explanation: Selected 'mock-fast-json' (mock/gpt-4o-mini); under policy
'structured_extraction' (strategy=balanced, score=0.6000);
estimated_cost=$0.000192; quality=0.950 (suite=structured_extraction);
median_latency=95.0ms; reliability=0.995 (n=25); out of 2 eligible and 2
rejected candidate(s). Note: benchmark scores reflect recorded suite
evaluations, not guaranteed correctness on unseen prompts.
                              Rejected Candidates
┌───────────────────┬───────────────────┬─────────────────────────────────────┐
│ Deployment ID     │ Stage             │ Reason                              │
├───────────────────┼───────────────────┼─────────────────────────────────────┤
│ openai-unverified │ stage_1_candidate │ missing_capability: Missing         │
│                   │                   │ required verified capabilities:     │
│                   │                   │ structured_output, json_schema.     │
│ mock-no-schema    │ stage_1_candidate │ missing_capability: Missing         │
│                   │                   │ required verified capabilities:     │
│                   │                   │ json_schema.                        │
└───────────────────┴───────────────────┴─────────────────────────────────────┘
Stage 5 Fallback Recovery: attempted ['mock-fast-json', 'mock-premium-json'] ->
succeeded on mock-premium-json with output {"invoice_id": "INV-402",
"total_usd": 199.5}
```

## CLI Commands

```bash
llmroute --help
llmroute --version

llmroute models list
llmroute models inspect mock-fast-json

llmroute benchmark run --suite structured-output
llmroute benchmark compare RUN_A RUN_B

llmroute route --policy structured_extraction --dry-run
llmroute route --policy structured_extraction

llmroute report export --format json
llmroute report export --format markdown

llmroute serve
llmroute demo
```

## Supported Providers

- **Cloud & Hosted Providers (via LiteLLM)**: OpenAI, Anthropic, Google Gemini, Azure OpenAI, and other LiteLLM-supported backends configured by environment variable name (`api_key_env`).
- **Local Models (Ollama)**: Configured with `provider: ollama` and `api_base_env: OLLAMA_API_BASE`.
- **Offline Mock Adapter (`MockProviderAdapter`)**: Deterministic scenario adapter used by `llmroute demo`, CI, and offline contract tests.

## Model Registry Example

```yaml
models:
  - model_id: gpt-4o-mini
    provider: mock
    deployment_id: mock-fast-json
    api_key_env: null
    context_window: 128000
    max_output_tokens: 16384
    pricing:
      input_per_1m_tokens_usd: 0.15
      output_per_1m_tokens_usd: 0.60
    declared_capabilities:
      structured_output: true
      json_schema: true
    verified_capabilities:
      structured_output: true
      json_schema: true
    benchmark_scores:
      structured_extraction: 0.94
    latency_stats:
      median_ms: 420.0
      p95_ms: 780.0
    reliability_stats:
      success_rate: 0.995
      sample_size: 25
    last_verified_at: "2026-12-01T00:00:00Z"
    enabled: true
```

See [config.example.yaml](config.example.yaml) for a multi-provider configuration with cloud and local Ollama examples.

## Routing Policy Example

```yaml
policies:
  structured_extraction:
    required_capabilities:
      - structured_output
      - json_schema
    minimum_quality: 0.90
    estimated_request_budget_usd: 0.02
    benchmark_max_age_hours: 168
    minimum_benchmark_samples: 10
    strategy: balanced
    weights:
      quality: 0.40
      cost: 0.30
      latency: 0.20
      reliability: 0.10
    max_attempts: 3
    timeout_seconds: 30
    allow_unverified_models: false
```

## Benchmark Methodology & Simulated Baseline Results

LLMRoute evaluates models with deterministic validators (JSON parsing, `jsonschema` validation, tool-call argument schemas, instruction constraints, normalized math, and labeled classification) without executing model-generated code. Results are labeled `simulated`, `estimated`, or `live`.

Observed **simulated** comparison from `llmroute demo` and [examples/offline_baseline_report.py](examples/offline_baseline_report.py) (`structured-output v1.0.0`, `MockProviderAdapter` fixtures):

| Strategy | Success Rate | JSON Validity | Est. Cost (USD) | Median Latency (ms) | Violations |
|---|---:|---:|---:|---:|---:|
| `cheapest_eligible` | 100.0% | 100.0% | $0.000135 | 95.0 | 0 |
| `highest_scoring_eligible` | 100.0% | 100.0% | $0.002250 | 340.0 | 0 |
| `fastest_eligible` | 100.0% | 100.0% | $0.000135 | 95.0 | 0 |
| `llmroute_balanced` | 100.0% | 100.0% | $0.000135 | 95.0 | 0 |

*(Note: Measured on synthetic mock fixtures to verify deterministic policy behavior; live model performance depends on target provider deployments and benchmark suites. See [docs/benchmarking.md](docs/benchmarking.md).)*

## API Examples

Start the local server (binds to `127.0.0.1:8000` by default):

```bash
llmroute serve
```

Preview a route and execute routed inference:

```bash
curl -s -X POST http://127.0.0.1:8000/v1/route \
  -H "Content-Type: application/json" \
  -d '{"policy": "structured_extraction"}'

curl -s -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "policy:structured_extraction",
    "messages": [{"role": "user", "content": "Extract invoice INV-402"}],
    "response_format": {"type": "json_object"}
  }'
```

See [docs/api.md](docs/api.md) for all endpoints and supported vs. rejected OpenAI parameters.

## Security Model

- **Credential Isolation**: API keys are referenced strictly by environment variable name (`api_key_env`) and rejected if literal secret prefixes are supplied.
- **Redaction & Privacy**: Authorization headers and secret patterns are redacted in errors/logs; raw prompts and responses are omitted from logs and SQLite traces by default.
- **SSRF & Input Guards**: Client-supplied `api_base`/`base_url` parameters and link-local/metadata hosts (`169.254.*`, `metadata.google.internal`) are blocked; payloads exceeding `LLMROUTE_MAX_REQUEST_BYTES` return HTTP `413`.
- **Paid Run Guard**: Live/billable benchmarks require explicit authorization flags (`--authorize-live`, `--authorize-paid`).
- **Safe Server Defaults**: Server binds to `127.0.0.1` by default and supports optional `LLMROUTE_API_KEY` bearer authentication.

See [docs/security.md](docs/security.md) and [SECURITY.md](SECURITY.md).

## Known Limitations

- Streaming SSE responses (`stream=true`) and `n > 1` are unsupported in `v0.1.0` and rejected with HTTP `422`.
- Provider billing and ambiguous network failures prevent an absolute spending guarantee; request budgets act as deterministic pre-attempt caps.
- Docker container builds are validated in GitHub Actions (`ubuntu-latest`); local Docker runtime testing requires Docker installed on the host.

## Roadmap

- **v0.1.0 (Released)**: Model registry, LiteLLM & mock adapters, deterministic capability benchmarks, SQLite + Alembic storage, 5-stage filtering/ranking/fallback, FastAPI gateway & OpenAI subset, Typer CLI & offline demo, regression detection & baselines, OpenTelemetry & redacted logging, Docker packaging, and PyPI release (`llmroute-ai`). See [CHANGELOG.md](CHANGELOG.md).
- **P2 (Planned)**: Web dashboard, Redis distributed routing state, Prometheus/Grafana templates, adaptive production feedback routing, SSE streaming, MCP server, custom benchmark plugins, multi-tenant gateway.

## Contributing & License

Contributions are welcome—see [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under the [MIT License](LICENSE).
