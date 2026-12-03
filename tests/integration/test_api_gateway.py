"""Integration tests for FastAPI gateway endpoints, auth, benchmarks, and traces."""

from pathlib import Path

from fastapi.testclient import TestClient

from llmroute.api import create_app
from llmroute.config import Settings
from llmroute.core.policy import PolicyCatalog
from llmroute.core.registry import ModelRegistry
from llmroute.providers import MockProviderAdapter, MockScenario, ProviderErrorCode
from llmroute.storage import StorageRepository, create_db_engine, init_db


def _build_test_client(
    tmp_path: Path,
    *,
    api_key: str | None = None,
    max_request_bytes: int = 1_048_576,
    scenarios: dict[str, MockScenario | list[MockScenario]] | None = None,
) -> TestClient:
    registry = ModelRegistry.from_yaml(
        """
models:
  - model_id: gpt-4o-mini
    provider: mock
    deployment_id: mock-fast
    context_window: 32000
    max_output_tokens: 4096
    pricing: {input_per_1m_tokens_usd: 0.15, output_per_1m_tokens_usd: 0.60}
    verified_capabilities:
      text_generation: true
      instruction_following: true
      structured_output: true
      json_schema: true
    benchmark_scores: {structured_extraction: 0.95}
    latency_stats: {median_ms: 80.0}
    reliability_stats: {success_rate: 0.99, sample_size: 20}
    last_verified_at: "2026-12-03T00:00:00Z"

  - model_id: gpt-4o
    provider: openai
    deployment_id: openai-paid
    api_key_env: OPENAI_API_KEY
    context_window: 128000
    max_output_tokens: 8192
    pricing: {input_per_1m_tokens_usd: 2.50, output_per_1m_tokens_usd: 10.00}
    declared_capabilities: {json_schema: true, structured_output: true}
"""
    )
    policies = PolicyCatalog.from_yaml(
        """
policies:
  structured_extraction:
    required_capabilities: [structured_output, json_schema]
    minimum_quality: 0.90
    estimated_request_budget_usd: 0.02
    strategy: balanced
    allow_unverified_models: false
"""
    )
    db_path = tmp_path / "api_test.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    storage = StorageRepository(engine)

    adapter = MockProviderAdapter(
        scenarios=scenarios
        or {
            "mock-fast": MockScenario(
                content='{"invoice_id": "INV-402", "total_usd": 199.5}',
                simulated_latency_ms=42.0,
            )
        }
    )
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        api_key=api_key,
        max_request_bytes=max_request_bytes,
    )
    app = create_app(
        settings=settings,
        registry=registry,
        policies=policies,
        storage=storage,
        mock_adapter=adapter,
    )
    return TestClient(app)


def test_health_ready_models_route_and_trace_persistence(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    assert client.get("/health").json()["status"] == "ok"
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["models_count"] == 2

    models = client.get("/v1/models")
    assert models.status_code == 200
    assert len(models.json()) == 2

    preview = client.post("/v1/route", json={"policy": "structured_extraction"})
    assert preview.status_code == 200
    trace_id = preview.json()["trace_id"]
    assert preview.json()["selected_deployment_id"] == "mock-fast"

    trace = client.get(f"/api/v1/traces/{trace_id}")
    assert trace.status_code == 200
    assert trace.json()["selected_deployment_id"] == "mock-fast"
    assert client.get("/api/v1/traces/does-not-exist").status_code == 404


def test_auth_payload_limit_and_benchmark_endpoints(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path, api_key="top-secret-api-key", max_request_bytes=2048)

    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401

    auth_headers = {"Authorization": "Bearer top-secret-api-key"}
    assert client.get("/v1/models", headers=auth_headers).status_code == 200

    # Paid benchmark blocked without authorization
    denied = client.post(
        "/api/v1/benchmarks",
        headers=auth_headers,
        json={"suite_id": "structured-output", "deployment_id": "openai-paid"},
    )
    assert denied.status_code == 403

    # Mock benchmark runs cleanly and exposes run_id + completed status
    started = client.post(
        "/api/v1/benchmarks",
        headers=auth_headers,
        json={"suite_id": "structured-output", "deployment_id": "mock-fast"},
    )
    assert started.status_code == 202
    run_id = started.json()["run_id"]

    status_resp = client.get(f"/api/v1/benchmarks/{run_id}", headers=auth_headers)
    assert status_resp.status_code == 200
    assert status_resp.json()["run_id"] == run_id

    listed = client.get("/api/v1/benchmarks", headers=auth_headers)
    assert len(listed.json()) == 1

    # Oversized payload rejected with 413
    oversized = client.post(
        "/v1/route",
        headers=auth_headers,
        json={"policy": "x" * 3000},
    )
    assert oversized.status_code == 413


def test_chat_completions_exhaustion_and_metrics(tmp_path: Path) -> None:
    client = _build_test_client(
        tmp_path,
        scenarios={
            "mock-fast": MockScenario(
                error_code=ProviderErrorCode.UNAVAILABLE,
                error_message="Service unavailable",
                retryable=True,
            )
        },
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "policy": "structured_extraction",
            "messages": [{"role": "user", "content": "Extract JSON"}],
        },
    )
    assert resp.status_code == 503
    assert "trace_id" in resp.json()

    metrics = client.get("/metrics").json()
    assert metrics["requests_total"] >= 2
    assert metrics["errors_total"] >= 1
