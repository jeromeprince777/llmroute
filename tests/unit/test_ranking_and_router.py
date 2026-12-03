"""Unit tests for Stage 3 ranking normalization, tie-breaking, and RouterEngine traces."""

from datetime import UTC, datetime

import pytest

from llmroute.core.filters import filter_candidates
from llmroute.core.policy import PolicyCatalog
from llmroute.core.ranking import rank_candidates
from llmroute.core.registry import ModelRegistry
from llmroute.core.router import NoEligibleModelError, RouterEngine
from llmroute.schemas.policy import PolicyWeights, RankingStrategy, RouteConstraints, RoutingPolicy


def _build_registry() -> ModelRegistry:
    return ModelRegistry.from_yaml(
        """
models:
  - model_id: fast-cheap
    provider: mock
    deployment_id: dep-fast-cheap
    context_window: 32000
    max_output_tokens: 4096
    pricing: {input_per_1m_tokens_usd: 0.10, output_per_1m_tokens_usd: 0.20}
    verified_capabilities: {json_schema: true, structured_output: true}
    benchmark_scores: {structured_extraction: 0.91}
    latency_stats: {median_ms: 120.0, p95_ms: 210.0}
    reliability_stats: {success_rate: 0.96, sample_size: 20}
    last_verified_at: "2026-12-03T00:00:00Z"

  - model_id: best-quality
    provider: mock
    deployment_id: dep-best-quality
    context_window: 128000
    max_output_tokens: 8192
    pricing: {input_per_1m_tokens_usd: 2.00, output_per_1m_tokens_usd: 6.00}
    verified_capabilities: {json_schema: true, structured_output: true}
    benchmark_scores: {structured_extraction: 0.99}
    latency_stats: {median_ms: 650.0, p95_ms: 1100.0}
    reliability_stats: {success_rate: 0.995, sample_size: 40}
    last_verified_at: "2026-12-03T00:00:00Z"

  - model_id: unverified-model
    provider: openai
    deployment_id: dep-unverified
    api_key_env: OPENAI_API_KEY
    context_window: 128000
    max_output_tokens: 8192
    pricing: {input_per_1m_tokens_usd: 0.50, output_per_1m_tokens_usd: 1.50}
    declared_capabilities: {json_schema: true, structured_output: true}
"""
    )


@pytest.mark.parametrize(
    ("strategy", "expected_winner"),
    [
        (RankingStrategy.LOWEST_COST, "dep-fast-cheap"),
        (RankingStrategy.LOWEST_LATENCY, "dep-fast-cheap"),
        (RankingStrategy.HIGHEST_QUALITY, "dep-best-quality"),
    ],
)
def test_ranking_strategies_pick_expected_winner(
    strategy: RankingStrategy, expected_winner: str
) -> None:
    registry = _build_registry()
    policy = RoutingPolicy(
        required_capabilities=["json_schema"],
        strategy=strategy,
        allow_unverified_models=False,
    )
    filtered = filter_candidates(registry.list_deployments(), "structured_extraction", policy)
    ranked = rank_candidates(filtered.eligible, "structured_extraction", policy)

    assert [r.rank for r in ranked] == [1, 2]
    assert ranked[0].deployment_id == expected_winner


def test_balanced_strategy_and_zero_range_and_missing_metrics_normalization() -> None:
    registry = ModelRegistry.from_yaml(
        """
models:
  - model_id: model-a
    provider: mock
    deployment_id: dep-b
    context_window: 8192
    max_output_tokens: 2048
    pricing: {input_per_1m_tokens_usd: 0.50, output_per_1m_tokens_usd: 0.50}
    verified_capabilities: {json_schema: true}
    benchmark_scores: {s1: 0.90}
    reliability_stats: {success_rate: 0.95, sample_size: 10}
    last_verified_at: "2026-12-03T00:00:00Z"
  - model_id: model-a
    provider: mock
    deployment_id: dep-a
    context_window: 8192
    max_output_tokens: 2048
    pricing: {input_per_1m_tokens_usd: 0.50, output_per_1m_tokens_usd: 0.50}
    verified_capabilities: {json_schema: true}
    benchmark_scores: {s1: 0.90}
    reliability_stats: {success_rate: 0.95, sample_size: 10}
    last_verified_at: "2026-12-03T00:00:00Z"
"""
    )
    policy = RoutingPolicy(
        required_capabilities=["json_schema"],
        strategy=RankingStrategy.BALANCED,
        weights=PolicyWeights(quality=0.4, cost=0.3, latency=0.2, reliability=0.1),
    )
    filtered = filter_candidates(registry.list_deployments(), "s1", policy)
    ranked = rank_candidates(filtered.eligible, "s1", policy)

    # Identical metrics -> zero-range quality/cost/reliability normalize to 1.0,
    # missing latencies normalize to 0.0, tie-breaker selects dep-a deterministically.
    assert [r.deployment_id for r in ranked] == ["dep-a", "dep-b"]
    assert ranked[0].normalized_metrics.quality == pytest.approx(1.0)
    assert ranked[0].normalized_metrics.cost == pytest.approx(1.0)
    assert ranked[0].normalized_metrics.latency == pytest.approx(0.0)
    assert ranked[0].score == pytest.approx(0.8)


def test_router_engine_preview_and_no_eligible_error_trace() -> None:
    registry = _build_registry()
    policies = PolicyCatalog(
        {
            "structured_extraction": RoutingPolicy(
                required_capabilities=["json_schema", "structured_output"],
                minimum_quality=0.90,
                strategy=RankingStrategy.BALANCED,
                weights=PolicyWeights(quality=0.70, cost=0.10, latency=0.10, reliability=0.10),
                allow_unverified_models=False,
            ),
            "impossible": RoutingPolicy(
                required_capabilities=["vision", "json_schema"],
                allow_unverified_models=False,
            ),
        }
    )
    engine = RouterEngine(registry, policies)
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)

    decision = engine.select_deployment(
        "structured_extraction",
        RouteConstraints(estimated_input_tokens=500, expected_output_tokens=200, now=now),
        trace_id="trace-test-1",
    )
    assert decision.selected_deployment_id == "dep-best-quality"
    assert decision.trace.trace_id == "trace-test-1"
    assert decision.trace.selected_model_id == "best-quality"
    assert len(decision.trace.ranked_candidates) == 2
    assert len(decision.trace.rejected_candidates) == 1
    assert decision.trace.rejected_candidates[0].deployment_id == "dep-unverified"
    assert "not guaranteed correctness" in decision.trace.selection_reason

    with pytest.raises(NoEligibleModelError) as exc_info:
        engine.select_deployment("impossible", RouteConstraints(now=now))
    assert exc_info.value.trace.selected_deployment_id is None
    assert len(exc_info.value.trace.rejected_candidates) == 3
