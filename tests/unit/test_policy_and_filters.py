"""Unit tests for routing policy validation and Stage 1 / Stage 2 candidate filtering."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from llmroute.core.filters import RejectionStage, filter_candidates
from llmroute.core.policy import PolicyCatalog, PolicyError
from llmroute.core.registry import ModelRegistry
from llmroute.schemas.policy import RouteConstraints, RoutingPolicy


def test_policy_catalog_loads_example_config_and_rejects_invalid(tmp_path: Path) -> None:
    config_path = Path(__file__).resolve().parents[2] / "config.example.yaml"
    catalog = PolicyCatalog.from_file(config_path)

    policy = catalog.get_policy("structured_extraction")
    assert policy.minimum_quality == pytest.approx(0.90)
    assert policy.required_capabilities == ["structured_output", "json_schema"]
    assert "structured_extraction" in catalog.list_policies()

    with pytest.raises(PolicyError, match="Unknown routing policy"):
        catalog.get_policy("nonexistent")

    with pytest.raises(PolicyError, match="does not exist"):
        PolicyCatalog.from_file(tmp_path / "missing.yaml")

    with pytest.raises(PolicyError, match="Invalid YAML syntax"):
        PolicyCatalog.from_yaml("policies: [bad")

    with pytest.raises(PolicyError, match="mapping"):
        PolicyCatalog.from_yaml("- list")

    with pytest.raises(PolicyError, match="positive value"):
        PolicyCatalog.from_yaml(
            """
policies:
  zero_weights:
    weights:
      quality: 0
      cost: 0
      latency: 0
      reliability: 0
"""
        )

    assert PolicyCatalog.from_yaml("").list_policies() == {}


def test_filter_example_config_excludes_unverified_and_unsupported_models() -> None:
    config_path = Path(__file__).resolve().parents[2] / "config.example.yaml"
    registry = ModelRegistry.from_file(config_path)
    policy = PolicyCatalog.from_file(config_path).get_policy("structured_extraction")

    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    result = filter_candidates(
        registry.list_deployments(),
        "structured_extraction",
        policy,
        RouteConstraints(
            estimated_input_tokens=500,
            expected_output_tokens=300,
            now=now,
        ),
    )

    assert [c.deployment.deployment_id for c in result.eligible] == ["mock-fast-json"]
    reasons = {r.deployment_id: r for r in result.rejected}
    assert reasons["openai-gpt-4o-primary"].code == "missing_capability"
    assert reasons["openai-gpt-4o-primary"].stage == RejectionStage.STAGE_1_CANDIDATE
    assert reasons["local-ollama-llama32"].code == "missing_capability"


def test_stage_1_exclusions_cover_disabled_allowlists_context_and_budget() -> None:
    registry = ModelRegistry.from_yaml(
        """
models:
  - model_id: m1
    provider: mock
    deployment_id: disabled-dep
    context_window: 8192
    max_output_tokens: 2048
    pricing: {input_per_1m_tokens_usd: 0.1, output_per_1m_tokens_usd: 0.2}
    enabled: false
  - model_id: m2
    provider: openai
    deployment_id: blocked-provider
    context_window: 8192
    max_output_tokens: 2048
    pricing: {input_per_1m_tokens_usd: 0.1, output_per_1m_tokens_usd: 0.2}
  - model_id: m3
    provider: anthropic
    deployment_id: small-context
    context_window: 1000
    max_output_tokens: 500
    pricing: {input_per_1m_tokens_usd: 0.1, output_per_1m_tokens_usd: 0.2}
    data_residency: eu
  - model_id: m4
    provider: anthropic
    deployment_id: pricey-dep
    context_window: 16000
    max_output_tokens: 4000
    pricing: {input_per_1m_tokens_usd: 10.0, output_per_1m_tokens_usd: 20.0}
    data_residency: us
  - model_id: m5
    provider: anthropic
    deployment_id: excluded-dep
    context_window: 16000
    max_output_tokens: 4000
    pricing: {input_per_1m_tokens_usd: 0.1, output_per_1m_tokens_usd: 0.2}
    data_residency: us
  - model_id: m6
    provider: anthropic
    deployment_id: eligible-dep
    context_window: 16000
    max_output_tokens: 4000
    pricing: {input_per_1m_tokens_usd: 0.1, output_per_1m_tokens_usd: 0.2}
    data_residency: us
"""
    )
    policy = RoutingPolicy(
        blocked_providers=["openai"],
        allowed_data_residencies=["us"],
        estimated_request_budget_usd=0.01,
        allow_unverified_models=True,
    )
    constraints = RouteConstraints(
        estimated_input_tokens=1000,
        expected_output_tokens=500,
        excluded_deployment_ids={"excluded-dep"},
    )
    result = filter_candidates(registry.list_deployments(), "default", policy, constraints)

    assert [c.deployment.deployment_id for c in result.eligible] == ["eligible-dep"]
    codes = {r.deployment_id: r.code for r in result.rejected}
    assert codes["disabled-dep"] == "disabled"
    assert codes["blocked-provider"] == "provider_blocked"
    assert codes["small-context"] == "data_residency_mismatch"
    assert codes["pricey-dep"] == "budget_exceeded"
    assert codes["excluded-dep"] == "already_attempted"

    # Also verify context overflow and request allowlist
    ctx_policy = RoutingPolicy(allow_unverified_models=True)
    ctx_res = filter_candidates(
        [registry.get_deployment("small-context")],
        "ctx",
        ctx_policy,
        RouteConstraints(estimated_input_tokens=900, expected_output_tokens=200),
    )
    assert ctx_res.rejected[0].code == "context_window_exceeded"


def test_stage_2_exclusions_cover_freshness_samples_quality_and_reliability() -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    old_ts = (now - timedelta(hours=200)).isoformat()
    fresh_ts = (now - timedelta(hours=2)).isoformat()

    registry = ModelRegistry.from_yaml(
        f"""
models:
  - model_id: m
    provider: mock
    deployment_id: no-timestamp
    context_window: 8192
    max_output_tokens: 2048
    pricing: {{input_per_1m_tokens_usd: 0.1, output_per_1m_tokens_usd: 0.1}}
    verified_capabilities: {{json_schema: true}}
  - model_id: m
    provider: mock
    deployment_id: stale
    context_window: 8192
    max_output_tokens: 2048
    pricing: {{input_per_1m_tokens_usd: 0.1, output_per_1m_tokens_usd: 0.1}}
    verified_capabilities: {{json_schema: true}}
    last_verified_at: "{old_ts}"
  - model_id: m
    provider: mock
    deployment_id: low-samples
    context_window: 8192
    max_output_tokens: 2048
    pricing: {{input_per_1m_tokens_usd: 0.1, output_per_1m_tokens_usd: 0.1}}
    verified_capabilities: {{json_schema: true}}
    last_verified_at: "{fresh_ts}"
    reliability_stats: {{success_rate: 0.99, sample_size: 4}}
  - model_id: m
    provider: mock
    deployment_id: low-quality
    context_window: 8192
    max_output_tokens: 2048
    pricing: {{input_per_1m_tokens_usd: 0.1, output_per_1m_tokens_usd: 0.1}}
    verified_capabilities: {{json_schema: true}}
    last_verified_at: "{fresh_ts}"
    reliability_stats: {{success_rate: 0.99, sample_size: 20}}
    benchmark_scores: {{structured_extraction: 0.70}}
  - model_id: m
    provider: mock
    deployment_id: low-reliability
    context_window: 8192
    max_output_tokens: 2048
    pricing: {{input_per_1m_tokens_usd: 0.1, output_per_1m_tokens_usd: 0.1}}
    verified_capabilities: {{json_schema: true}}
    last_verified_at: "{fresh_ts}"
    reliability_stats: {{success_rate: 0.80, sample_size: 20}}
    benchmark_scores: {{structured_extraction: 0.95}}
  - model_id: m
    provider: mock
    deployment_id: winner
    context_window: 8192
    max_output_tokens: 2048
    pricing: {{input_per_1m_tokens_usd: 0.1, output_per_1m_tokens_usd: 0.1}}
    verified_capabilities: {{json_schema: true}}
    last_verified_at: "{fresh_ts}"
    reliability_stats: {{success_rate: 0.98, sample_size: 20}}
    benchmark_scores: {{structured_extraction: 0.95}}
"""
    )

    policy = RoutingPolicy(
        required_capabilities=["json_schema"],
        minimum_quality=0.90,
        minimum_reliability=0.95,
        benchmark_max_age_hours=168,
        minimum_benchmark_samples=10,
        allow_unverified_models=False,
    )
    result = filter_candidates(
        registry.list_deployments(),
        "structured_extraction",
        policy,
        RouteConstraints(now=now),
    )

    assert [c.deployment.deployment_id for c in result.eligible] == ["winner"]
    codes = {r.deployment_id: r.code for r in result.rejected}
    assert codes["no-timestamp"] == "missing_verification_timestamp"
    assert codes["stale"] == "stale_benchmark"
    assert codes["low-samples"] == "insufficient_samples"
    assert codes["low-quality"] == "below_minimum_quality"
    assert codes["low-reliability"] == "below_minimum_reliability"
