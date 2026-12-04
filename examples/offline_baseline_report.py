"""Reproducible offline baseline evaluation example using MockProviderAdapter."""

import asyncio
from datetime import UTC, datetime

from llmroute.benchmarks import load_benchmark_suite
from llmroute.benchmarks.regression import (
    evaluate_routing_baselines,
    format_baseline_report_markdown,
)
from llmroute.core.registry import ModelRegistry
from llmroute.providers import CostSource, ProviderRequest, ProviderResponse, TokenUsage
from llmroute.schemas.policy import PolicyWeights, RoutingPolicy


class _DeterministicExampleAdapter:
    """Offline simulated adapter returning deterministic suite responses."""

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        prompt_text = request.messages[-1].content
        if "invoice_id" in prompt_text:
            content = '{"invoice_id": "INV-402", "total_usd": 199.5}'
        elif "status='ok'" in prompt_text:
            content = '{"status": "ok"}'
        else:
            content = "READY"
        latency = 95.0 if request.deployment_id == "mock-fast-json" else 340.0
        usage = TokenUsage(input_tokens=120, output_tokens=45)
        return ProviderResponse(
            deployment_id=request.deployment_id,
            model_id=request.model_id,
            provider=request.provider,
            content=content,
            usage=usage,
            latency_ms=latency,
            estimated_cost_usd=request.estimate_cost_usd(usage),
            cost_source=CostSource.SIMULATED,
            finish_reason="stop",
        )


async def main() -> None:
    """Run the 4-strategy baseline comparison over synthetic structured-output probes."""
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    registry = ModelRegistry.from_yaml(
        f"""
models:
  - model_id: gpt-4o-mini
    provider: mock
    deployment_id: mock-fast-json
    context_window: 128000
    max_output_tokens: 16384
    pricing: {{input_per_1m_tokens_usd: 0.15, output_per_1m_tokens_usd: 0.60}}
    verified_capabilities:
      structured_output: true
      json_schema: true
      instruction_following: true
    benchmark_scores: {{structured_extraction: 0.95}}
    latency_stats: {{median_ms: 95.0}}
    reliability_stats: {{success_rate: 0.995, sample_size: 25}}
    last_verified_at: "{now.isoformat()}"
  - model_id: gpt-4o
    provider: mock
    deployment_id: mock-premium-json
    context_window: 128000
    max_output_tokens: 16384
    pricing: {{input_per_1m_tokens_usd: 2.50, output_per_1m_tokens_usd: 10.00}}
    verified_capabilities:
      structured_output: true
      json_schema: true
      instruction_following: true
    benchmark_scores: {{structured_extraction: 0.98}}
    latency_stats: {{median_ms: 340.0}}
    reliability_stats: {{success_rate: 0.990, sample_size: 40}}
    last_verified_at: "{now.isoformat()}"
"""
    )
    suite = load_benchmark_suite("structured-output")
    policy = RoutingPolicy(
        required_capabilities=["structured_output"],
        minimum_quality=0.90,
        weights=PolicyWeights(quality=0.40, cost=0.30, latency=0.20, reliability=0.10),
        allow_unverified_models=False,
    )
    report = await evaluate_routing_baselines(
        registry,
        policy,
        suite,
        _DeterministicExampleAdapter(),
        policy_name="structured_extraction",
        now=now,
    )
    print(format_baseline_report_markdown(report))


if __name__ == "__main__":
    asyncio.run(main())
