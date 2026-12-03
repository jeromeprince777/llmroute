"""Unit and failure-scenario tests for capability-aware Stage 5 fallback."""

import pytest

from llmroute.core.fallback import (
    FallbackErrorCategory,
    FallbackExecutor,
    FallbackExhaustedError,
)
from llmroute.core.policy import PolicyCatalog
from llmroute.core.registry import ModelRegistry
from llmroute.providers import (
    ChatMessage,
    MockProviderAdapter,
    MockScenario,
    ProviderErrorCode,
)
from llmroute.schemas.policy import PolicyWeights, RankingStrategy, RouteConstraints, RoutingPolicy


def _registry() -> ModelRegistry:
    return ModelRegistry.from_yaml(
        """
models:
  - model_id: primary-json
    provider: mock
    deployment_id: dep-primary
    context_window: 32000
    max_output_tokens: 4096
    pricing: {input_per_1m_tokens_usd: 1.00, output_per_1m_tokens_usd: 2.00}
    verified_capabilities: {json_schema: true, structured_output: true}
    benchmark_scores: {extract: 0.98}
    latency_stats: {median_ms: 150.0}
    reliability_stats: {success_rate: 0.99, sample_size: 30}
    last_verified_at: "2026-12-03T00:00:00Z"

  - model_id: secondary-json
    provider: mock
    deployment_id: dep-secondary
    context_window: 32000
    max_output_tokens: 4096
    pricing: {input_per_1m_tokens_usd: 0.50, output_per_1m_tokens_usd: 1.00}
    verified_capabilities: {json_schema: true, structured_output: true}
    benchmark_scores: {extract: 0.92}
    latency_stats: {median_ms: 250.0}
    reliability_stats: {success_rate: 0.97, sample_size: 20}
    last_verified_at: "2026-12-03T00:00:00Z"

  - model_id: incapable-cheap
    provider: mock
    deployment_id: dep-no-schema
    context_window: 32000
    max_output_tokens: 4096
    pricing: {input_per_1m_tokens_usd: 0.01, output_per_1m_tokens_usd: 0.01}
    verified_capabilities: {json_schema: false, structured_output: true}
    benchmark_scores: {extract: 0.99}
    latency_stats: {median_ms: 50.0}
    reliability_stats: {success_rate: 0.99, sample_size: 50}
    last_verified_at: "2026-12-03T00:00:00Z"
"""
    )


def _policies(*, max_attempts: int = 3, budget: float = 0.05) -> PolicyCatalog:
    return PolicyCatalog(
        {
            "extract": RoutingPolicy(
                required_capabilities=["json_schema", "structured_output"],
                minimum_quality=0.90,
                estimated_request_budget_usd=budget,
                strategy=RankingStrategy.BALANCED,
                weights=PolicyWeights(quality=0.80, cost=0.10, latency=0.05, reliability=0.05),
                max_attempts=max_attempts,
                allow_unverified_models=False,
            )
        }
    )


async def test_fallback_recovers_on_rate_limit_preserving_capabilities() -> None:
    adapter = MockProviderAdapter(
        scenarios={
            "dep-primary": MockScenario(
                error_code=ProviderErrorCode.RATE_LIMIT,
                error_message="429 rate limit exceeded",
                retryable=True,
                status_code=429,
            ),
            "dep-secondary": MockScenario(content='{"invoice": "INV-9"}'),
        }
    )
    executor = FallbackExecutor(_registry(), _policies(), adapter)
    result = await executor.execute(
        "extract",
        [ChatMessage(role="user", content="Extract invoice")],
        response_format={"type": "json_object"},
    )

    assert result.fallback_triggered is True
    assert result.response.deployment_id == "dep-secondary"
    assert len(result.attempts) == 2
    assert result.attempts[0].error_category == FallbackErrorCategory.RATE_LIMIT
    assert result.attempts[1].succeeded is True
    # Incapable model must NEVER be attempted even during fallback.
    assert adapter.call_history == ["dep-primary", "dep-secondary"]


async def test_fallback_triggers_on_invalid_json_schema_output() -> None:
    adapter = MockProviderAdapter(
        scenarios={
            "dep-primary": MockScenario(content="{broken-json"),
            "dep-secondary": MockScenario(content='{"invoice_id": "INV-10"}'),
        }
    )
    executor = FallbackExecutor(_registry(), _policies(), adapter)
    result = await executor.execute(
        "extract",
        [ChatMessage(role="user", content="Extract")],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "type": "object",
                    "required": ["invoice_id"],
                    "properties": {"invoice_id": {"type": "string"}},
                }
            },
        },
    )

    assert result.fallback_triggered is True
    assert result.attempts[0].error_category == FallbackErrorCategory.OUTPUT_VALIDATION
    assert result.response.deployment_id == "dep-secondary"


async def test_fallback_respects_budget_and_exhaustion() -> None:
    # Budget allows dep-primary ($0.0015 for 500 in / 500 out) once, leaving insufficient
    # budget or failing all candidates cleanly.
    adapter = MockProviderAdapter(
        scenarios={
            "dep-primary": MockScenario(
                error_code=ProviderErrorCode.TIMEOUT,
                error_message="Request timed out",
                retryable=True,
            ),
            "dep-secondary": MockScenario(
                error_code=ProviderErrorCode.UNAVAILABLE,
                error_message="Upstream 503",
                retryable=True,
            ),
        }
    )
    executor = FallbackExecutor(_registry(), _policies(max_attempts=3, budget=0.002), adapter)
    with pytest.raises(FallbackExhaustedError) as exc_info:
        await executor.execute(
            "extract",
            [ChatMessage(role="user", content="Extract")],
            constraints=RouteConstraints(estimated_input_tokens=500, expected_output_tokens=500),
        )

    assert len(exc_info.value.attempts) >= 1
    assert exc_info.value.attempts[0].error_category == FallbackErrorCategory.TIMEOUT
    assert len(adapter.call_history) == len(set(adapter.call_history))
