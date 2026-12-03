"""Unit tests for the YAML model registry and capability profile schemas."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from llmroute.core.registry import ModelRegistry, RegistryError
from llmroute.schemas.registry import (
    CapabilityStatus,
    LatencyStats,
    ReliabilityStats,
)


def test_load_example_config_separates_declared_and_verified() -> None:
    config_path = Path(__file__).resolve().parents[2] / "config.example.yaml"
    registry = ModelRegistry.from_file(config_path)

    deployments = registry.list_deployments()
    assert len(deployments) == 3

    mock_dep = registry.get_deployment("mock-fast-json")
    assert mock_dep.supports_capability("json_schema", require_verified=True) is True
    assert mock_dep.estimate_cost_usd(1_000_000, 1_000_000) == pytest.approx(0.75)

    openai_dep = registry.get_deployment("openai-gpt-4o-primary")
    assert openai_dep.get_declared_status("json_schema") == CapabilityStatus.VERIFIED
    assert openai_dep.get_verified_status("json_schema") == CapabilityStatus.UNKNOWN
    assert openai_dep.supports_capability("json_schema", require_verified=True) is False
    assert openai_dep.supports_capability("json_schema", require_verified=False) is True

    ollama_dep = registry.get_deployment("local-ollama-llama32")
    assert ollama_dep.get_declared_status("json_schema") == CapabilityStatus.UNSUPPORTED
    assert ollama_dep.supports_capability("json_schema", require_verified=False) is False


def test_multiple_deployments_of_same_model_are_supported() -> None:
    yaml_content = """
models:
  - model_id: gpt-4o-mini
    provider: openai
    deployment_id: openai-us-east
    api_key_env: OPENAI_API_KEY
    context_window: 128000
    max_output_tokens: 16384
    pricing:
      input_per_1m_tokens_usd: 0.15
      output_per_1m_tokens_usd: 0.60
  - model_id: gpt-4o-mini
    provider: azure
    deployment_id: azure-eu-west
    api_key_env: AZURE_API_KEY
    context_window: 128000
    max_output_tokens: 16384
    pricing:
      input_per_1m_tokens_usd: 0.165
      output_per_1m_tokens_usd: 0.66
    enabled: false
"""
    registry = ModelRegistry.from_yaml(yaml_content)
    all_gpt4o_mini = registry.list_deployments(model_id="gpt-4o-mini")
    assert len(all_gpt4o_mini) == 2
    enabled_only = registry.list_deployments(model_id="gpt-4o-mini", enabled_only=True)
    assert [d.deployment_id for d in enabled_only] == ["openai-us-east"]


def test_empirical_false_overrides_declared_true() -> None:
    yaml_content = """
models:
  - model_id: optimistic-model
    provider: mock
    deployment_id: optimistic-1
    context_window: 8192
    max_output_tokens: 2048
    pricing:
      input_per_1m_tokens_usd: 0.10
      output_per_1m_tokens_usd: 0.20
    declared_capabilities:
      json_schema: true
    verified_capabilities:
      json_schema: false
"""
    registry = ModelRegistry.from_yaml(yaml_content)
    dep = registry.get_deployment("optimistic-1")
    assert dep.supports_capability("json_schema", require_verified=True) is False
    assert dep.supports_capability("json_schema", require_verified=False) is False


def test_rejects_literal_secrets_and_duplicate_deployment_ids() -> None:
    secret_yaml = """
models:
  - model_id: bad
    provider: openai
    deployment_id: bad-1
    api_key_env: sk-proj-1234567890abcdef123456
    context_window: 8192
    max_output_tokens: 1024
    pricing:
      input_per_1m_tokens_usd: 1.0
      output_per_1m_tokens_usd: 2.0
"""
    with pytest.raises(RegistryError, match="literal secrets"):
        ModelRegistry.from_yaml(secret_yaml)

    dup_yaml = """
models:
  - model_id: m1
    provider: mock
    deployment_id: dup
    context_window: 8192
    max_output_tokens: 1024
    pricing:
      input_per_1m_tokens_usd: 0.1
      output_per_1m_tokens_usd: 0.2
  - model_id: m2
    provider: mock
    deployment_id: dup
    context_window: 8192
    max_output_tokens: 1024
    pricing:
      input_per_1m_tokens_usd: 0.1
      output_per_1m_tokens_usd: 0.2
"""
    with pytest.raises(RegistryError, match="Duplicate deployment_id"):
        ModelRegistry.from_yaml(dup_yaml)


def test_env_resolution_and_verification_update() -> None:
    yaml_content = """
models:
  - model_id: llama3.2
    provider: ollama
    deployment_id: ollama-local
    api_key_env: OLLAMA_API_KEY
    api_base_env: OLLAMA_API_BASE
    context_window: 32768
    max_output_tokens: 4096
    pricing:
      input_per_1m_tokens_usd: 0.0
      output_per_1m_tokens_usd: 0.0
"""
    registry = ModelRegistry.from_yaml(yaml_content)
    assert registry.resolve_api_key("ollama-local", environ={}) is None
    assert (
        registry.resolve_api_base(
            "ollama-local",
            environ={"OLLAMA_API_BASE": "http://127.0.0.1:11434"},
        )
        == "http://127.0.0.1:11434"
    )

    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    updated = registry.record_verification(
        "ollama-local",
        verified_capabilities={"json_schema": CapabilityStatus.VERIFIED},
        benchmark_scores={"structured_extraction": 0.91},
        latency_stats=LatencyStats(median_ms=310.0, p95_ms=520.0),
        reliability_stats=ReliabilityStats(success_rate=0.98, sample_size=15),
        verified_at=now,
    )
    assert updated.supports_capability("json_schema", require_verified=True) is True
    assert updated.benchmark_scores["structured_extraction"] == pytest.approx(0.91)
    assert updated.last_verified_at == now


def test_validation_error_edge_cases(tmp_path: Path) -> None:
    with pytest.raises(RegistryError, match="does not exist"):
        ModelRegistry.from_file(tmp_path / "missing.yaml")

    with pytest.raises(RegistryError, match="Invalid YAML syntax"):
        ModelRegistry.from_yaml("models: [unclosed")

    with pytest.raises(RegistryError, match="mapping"):
        ModelRegistry.from_yaml("- just a list")

    empty = ModelRegistry.from_yaml("")
    assert empty.list_deployments() == []

    bad_tokens = """
models:
  - model_id: broken
    provider: mock
    deployment_id: broken-1
    context_window: 1000
    max_output_tokens: 2000
    pricing:
      input_per_1m_tokens_usd: 0.1
      output_per_1m_tokens_usd: 0.1
"""
    with pytest.raises(RegistryError, match="max_output_tokens"):
        ModelRegistry.from_yaml(bad_tokens)
