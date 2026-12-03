"""Contract tests for the OpenAI-compatible /v1/chat/completions subset."""

from pathlib import Path

from fastapi.testclient import TestClient

from llmroute.api import create_app
from llmroute.config import Settings
from llmroute.core.policy import PolicyCatalog
from llmroute.core.registry import ModelRegistry
from llmroute.providers import MockProviderAdapter, MockScenario
from llmroute.storage import StorageRepository, create_db_engine, init_db


def _build_client(tmp_path: Path) -> TestClient:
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
      structured_output: true
      json_schema: true
    benchmark_scores: {structured_extraction: 0.95}
    latency_stats: {median_ms: 80.0}
    reliability_stats: {success_rate: 0.99, sample_size: 20}
    last_verified_at: "2026-12-03T00:00:00Z"
"""
    )
    policies = PolicyCatalog.from_yaml(
        """
policies:
  structured_extraction:
    required_capabilities: [structured_output, json_schema]
    minimum_quality: 0.90
    allow_unverified_models: false
"""
    )
    db_path = tmp_path / "contract.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    return TestClient(
        create_app(
            settings=Settings(_env_file=None),  # type: ignore[call-arg]
            registry=registry,
            policies=policies,
            storage=StorageRepository(engine),
            mock_adapter=MockProviderAdapter(
                scenarios={
                    "mock-fast": MockScenario(
                        content='{"invoice_id": "INV-402", "total_usd": 199.5}',
                        simulated_latency_ms=42.0,
                    )
                }
            ),
        )
    )


def test_openai_compatible_chat_completions_subset_and_guards(tmp_path: Path) -> None:
    client = _build_client(tmp_path)

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "policy:structured_extraction",
            "messages": [{"role": "user", "content": "Extract invoice"}],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "max_tokens": 128,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert "INV-402" in data["choices"][0]["message"]["content"]
    assert data["usage"]["total_tokens"] > 0
    assert data["x_llmroute"]["deployment_id"] == "mock-fast"
    assert "X-LLMRoute-Trace-Id" in resp.headers

    # Unsupported streaming rejected explicitly
    stream_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        },
    )
    assert stream_resp.status_code == 422

    # User-supplied base_url rejected for SSRF protection
    ssrf_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hello"}],
            "base_url": "http://169.254.169.254/latest/meta-data",
        },
    )
    assert ssrf_resp.status_code == 422
