"""Unit tests for benchmark regression detection and routing baseline comparisons."""

from datetime import UTC, datetime

import pytest

from llmroute.benchmarks.capabilities import load_benchmark_suite
from llmroute.benchmarks.regression import (
    RegressionThresholds,
    compare_benchmark_runs,
    compare_stored_runs,
    evaluate_routing_baselines,
    format_baseline_report_markdown,
)
from llmroute.benchmarks.runner import (
    BenchmarkRunMetadata,
    BenchmarkRunReport,
    ResultMode,
)
from llmroute.core.registry import ModelRegistry
from llmroute.providers import MockProviderAdapter, MockScenario
from llmroute.schemas.policy import PolicyWeights, RoutingPolicy
from llmroute.schemas.registry import CapabilityStatus


def _report(
    run_id: str,
    *,
    score: float = 0.95,
    reliability: float = 0.99,
    median_ms: float = 200.0,
    cost: float = 0.01,
    json_status: CapabilityStatus = CapabilityStatus.VERIFIED,
) -> BenchmarkRunReport:
    return BenchmarkRunReport(
        metadata=BenchmarkRunMetadata(
            run_id=run_id,
            suite_id="structured-output",
            dataset_version="1.0.0",
            model_id="gpt-4o-mini",
            deployment_id="mock-1",
            provider="mock",
            timestamp=datetime(2026, 12, 3, 12, 0, tzinfo=UTC),
            repetitions=1,
            timeout_seconds=30.0,
            sample_size=10,
            evaluation_methods=["json_schema_validation"],
            result_mode=ResultMode.SIMULATED,
        ),
        overall_score=score,
        reliability_rate=reliability,
        median_latency_ms=median_ms,
        p95_latency_ms=median_ms * 1.5,
        total_estimated_cost_usd=cost,
        verified_capabilities={"json_schema": json_status},
    )


def test_regression_detector_passes_within_thresholds_and_flags_regressions() -> None:
    baseline = _report("run-a")
    healthy = _report("run-b", score=0.93, median_ms=220.0, cost=0.011)
    ok_diff = compare_benchmark_runs(baseline, healthy, RegressionThresholds())
    assert ok_diff.passed is True
    assert ok_diff.findings == []

    regressed = _report(
        "run-c",
        score=0.75,
        reliability=0.80,
        median_ms=400.0,
        cost=0.02,
        json_status=CapabilityStatus.UNSUPPORTED,
    )
    bad_diff = compare_benchmark_runs(baseline, regressed, RegressionThresholds())
    assert bad_diff.passed is False
    categories = {f.category for f in bad_diff.findings}
    assert categories == {"capability", "quality", "reliability", "latency", "cost"}

    stored_diff = compare_stored_runs(
        {"report": baseline.model_dump(mode="json")},
        {"report": regressed.model_dump(mode="json")},
    )
    assert stored_diff.passed is False


async def test_evaluate_routing_baselines_produces_comparable_metrics() -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    registry = ModelRegistry.from_yaml(
        """
models:
  - model_id: cheap-fast
    provider: mock
    deployment_id: dep-cheap
    context_window: 32000
    max_output_tokens: 4096
    pricing: {input_per_1m_tokens_usd: 0.10, output_per_1m_tokens_usd: 0.20}
    verified_capabilities:
      json_schema: true
      structured_output: true
      instruction_following: true
    benchmark_scores: {structured_extraction: 0.90}
    latency_stats: {median_ms: 80.0}
    reliability_stats: {success_rate: 0.96, sample_size: 20}
    last_verified_at: "2026-12-03T10:00:00Z"

  - model_id: quality-pro
    provider: mock
    deployment_id: dep-quality
    context_window: 128000
    max_output_tokens: 8192
    pricing: {input_per_1m_tokens_usd: 2.00, output_per_1m_tokens_usd: 6.00}
    verified_capabilities:
      json_schema: true
      structured_output: true
      instruction_following: true
    benchmark_scores: {structured_extraction: 0.99}
    latency_stats: {median_ms: 350.0}
    reliability_stats: {success_rate: 0.995, sample_size: 50}
    last_verified_at: "2026-12-03T10:00:00Z"
"""
    )
    suite = load_benchmark_suite("structured-output")
    policy = RoutingPolicy(
        required_capabilities=["structured_output"],
        minimum_quality=0.85,
        weights=PolicyWeights(quality=0.5, cost=0.3, latency=0.1, reliability=0.1),
        allow_unverified_models=False,
    )
    adapter = MockProviderAdapter(
        scenarios={
            "dep-cheap": [
                MockScenario(
                    content='{"invoice_id": "INV-402", "total_usd": 199.5}',
                    simulated_latency_ms=80.0,
                ),
                MockScenario(content='{"status": "ok"}', simulated_latency_ms=80.0),
                MockScenario(content="wrong-line\nextra", simulated_latency_ms=80.0),
            ],
            "dep-quality": [
                MockScenario(
                    content='{"invoice_id": "INV-402", "total_usd": 199.5}',
                    simulated_latency_ms=350.0,
                ),
                MockScenario(content='{"status": "ok"}', simulated_latency_ms=350.0),
                MockScenario(content="READY", simulated_latency_ms=350.0),
            ],
        }
    )

    report = await evaluate_routing_baselines(
        registry,
        policy,
        suite,
        adapter,
        policy_name="structured_extraction",
        now=now,
    )
    assert report.result_mode == ResultMode.SIMULATED
    assert [s.strategy_label for s in report.strategies] == [
        "cheapest_eligible",
        "highest_scoring_eligible",
        "fastest_eligible",
        "llmroute_balanced",
    ]
    by_label = {s.strategy_label: s for s in report.strategies}
    assert by_label["highest_scoring_eligible"].task_success_rate == pytest.approx(1.0)
    assert by_label["cheapest_eligible"].total_estimated_cost_usd < (
        by_label["highest_scoring_eligible"].total_estimated_cost_usd
    )
    assert all(s.policy_violations == 0 for s in report.strategies)

    md = format_baseline_report_markdown(report)
    assert "Baseline Comparison" in md
    assert "llmroute_balanced" in md
