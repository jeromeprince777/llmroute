# HTTP API Reference & OpenAI Compatibility

The LLMRoute FastAPI gateway exposes versioned endpoints for health checks, model inspection, dry-run routing previews, OpenAI-compatible inference, authorized capability benchmarks, and routing traces.

Interactive OpenAPI documentation is served at `/docs` and `/redoc` when running `llmroute serve`.

## Endpoints

| Method | Endpoint | Auth Required | Purpose |
|---|---|---|---|
| `GET` | `/health` | No | Service liveness check |
| `GET` | `/ready` | No | Readiness check (registry + SQLite storage) |
| `GET` | `/metrics` | No | Operational gateway counters & routing overhead |
| `GET` | `/v1/models` | Optional | List deployments and declared vs. verified capabilities |
| `POST` | `/v1/route` | Optional | Dry-run routing decision and explanation trace |
| `POST` | `/v1/chat/completions` | Optional | Routed inference (OpenAI-compatible subset) |
| `GET` | `/api/v1/benchmarks` | Optional | List persisted benchmark run summaries |
| `POST` | `/api/v1/benchmarks` | Optional | Start authorized benchmark run (`202 Accepted` + `run_id`) |
| `GET` | `/api/v1/benchmarks/{run_id}` | Optional | Benchmark execution status and report |
| `GET` | `/api/v1/traces/{trace_id}` | Optional | Persisted routing explanation trace |

Authentication is enforced via `Authorization: Bearer <LLMROUTE_API_KEY>` whenever `LLMROUTE_API_KEY` is configured.

## OpenAI `/v1/chat/completions` Compatibility Subset

### Supported Parameters

- `model`: `"auto"` (uses default/requested policy), `"policy:<name>"`, or policy routing context
- `messages`: non-empty list of `{role, content}` messages
- `temperature`: float in `[0.0, 2.0]` (default `0.0`)
- `max_tokens`: positive integer
- `response_format`: `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {"schema": ...}}`
- `tools`: OpenAI function tool definitions
- LLMRoute extensions: `policy`, `required_capabilities`, `allowed_providers`, `budget_usd`

### Explicitly Rejected Parameters

- `stream=true`: Streaming SSE responses are deferred to P2 (rejected with HTTP `422`).
- `n != 1`: Multi-choice sampling is unsupported in `v0.1.0` (rejected with HTTP `422`).
- `api_base` / `base_url`: Arbitrary client-supplied provider URLs are blocked for SSRF protection (rejected with HTTP `422`).
