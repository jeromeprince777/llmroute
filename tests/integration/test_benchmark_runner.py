"""Integration tests for BenchmarkRunner, authorization guards, and registry updates."""

from pathlib import Path

import pytest

from llmroute.benchmarks import (
    BenchmarkAuthorizationError,
    BenchmarkCase,
    BenchmarkRunner,
    BenchmarkSuite,
    ProbeType,
    ResultMode,
    apply_benchmark_to_registry,
    load_benchmark_suite,
)
from llmroute.core.registry import ModelRegistry
from llmroute.providers import (
    CostSource,
    MockProviderAdapter,
    MockScenario,
    ProviderErrorCode,
    ProviderRequest,
    ProviderResponse,
    TokenUsage,
)
from llmroute.schemas.registry import CapabilityStatus


def _mock_registry() -> ModelRegistry:
    return ModelRegistry.from_yaml(
        """
models:
  - model_id: gpt-4o-mini
    provider: mock
    deployment_id: mock-candidate
    context_window: 128000
    max_output_tokens: 16384
    pricing:
      input_per_1m_tokens_usd: 0.15
      output_per_1m_tokens_usd: 0.60
    declared_capabilities:
      json_schema: true
      structured_output: true
      instruction_following: true
  - model_id: gpt-4o
    provider: openai
    deployment_id: openai-paid
    api_key_env: OPENAI_API_KEY
    context_window: 128000
    max_output_tokens: 16384
    pricing:
      input_per_1m_tokens_usd: 2.50
      output_per_1m_tokens_usd: 10.00
"""
    )


async def test_benchmark_runner_updates_registry_with_simulated_results() -> None:
    registry = _mock_registry()
    deployment = registry.get_deployment("mock-candidate")
    suite = load_benchmark_suite("structured-output")

    adapter = MockProviderAdapter(
        scenarios={
            "mock-candidate": [
                MockScenario(
                    content='{"invoice_id": "INV-402", "total_usd": 199.5}',
                    simulated_latency_ms=20.0,
                ),
                MockScenario(
                    content='{"status": "ok"}',
                    simulated_latency_ms=30.0,
                ),
                MockScenario(
                    content="READY",
                    simulated_latency_ms=40.0,
                ),
            ]
        }
    )

    runner = BenchmarkRunner(adapter)
    report = await runner.run_suite(deployment, suite, repetitions=1, timeout_seconds=10.0)

    assert report.metadata.result_mode == ResultMode.SIMULATED
    assert report.metadata.sample_size == 3
    assert report.overall_score == pytest.approx(1.0)
    assert report.reliability_rate == pytest.approx(1.0)
    assert report.median_latency_ms == pytest.approx(30.0)
    assert report.verified_capabilities["json_schema"] == CapabilityStatus.VERIFIED

    updated = apply_benchmark_to_registry(registry, report)
    assert updated.supports_capability("json_schema", require_verified=True) is True
    assert updated.benchmark_scores["structured-output"] == pytest.approx(1.0)
    assert updated.reliability_stats.sample_size == 3


async def test_benchmark_runner_marks_failed_capabilities_unsupported_and_handles_errors() -> None:
    registry = _mock_registry()
    deployment = registry.get_deployment("mock-candidate")
    suite = BenchmarkSuite(
        suite_id="json-check",
        dataset_version="1.0.0",
        cases=[
            BenchmarkCase(
                case_id="c1",
                probe_type=ProbeType.JSON_SCHEMA,
                capability="json_schema",
                prompt="Return JSON",
                expected={"schema": {"type": "object", "required": ["x"]}},
            )
        ],
    )
    adapter = MockProviderAdapter(
        scenarios={
            "mock-candidate": [
                MockScenario(content="not json", simulated_latency_ms=15.0),
                MockScenario(
                    error_code=ProviderErrorCode.TIMEOUT,
                    error_message="timed out",
                    retryable=True,
                ),
            ]
        }
    )
    runner = BenchmarkRunner(adapter)
    report = await runner.run_suite(deployment, suite, repetitions=2)

    assert report.overall_score == pytest.approx(0.0)
    assert report.reliability_rate == pytest.approx(0.5)
    assert report.verified_capabilities["json_schema"] == CapabilityStatus.UNSUPPORTED

    updated = apply_benchmark_to_registry(registry, report)
    assert updated.supports_capability("json_schema", require_verified=False) is False


async def test_paid_and_live_benchmark_require_explicit_authorization() -> None:
    registry = _mock_registry()
    paid_dep = registry.get_deployment("openai-paid")
    suite = load_benchmark_suite(
        Path(__file__).resolve().parents[2] / "benchmarks" / "suites" / "structured-output.yaml"
    )

    runner = BenchmarkRunner(MockProviderAdapter())

    with pytest.raises(BenchmarkAuthorizationError, match="authorize_live=True"):
        await runner.run_suite(paid_dep, suite)

    with pytest.raises(BenchmarkAuthorizationError, match="authorize_paid=True"):
        await runner.run_suite(paid_dep, suite, authorize_live=True)

    class _LiveStubAdapter:
        def __init__(self, *, reported: bool) -> None:
            self._reported = reported

        async def generate(self, request: ProviderRequest) -> ProviderResponse:
            return ProviderResponse(
                deployment_id=request.deployment_id,
                model_id=request.model_id,
                provider=request.provider,
                content='{"invoice_id": "INV-402", "total_usd": 199.5}',
                usage=TokenUsage(input_tokens=10, output_tokens=10),
                latency_ms=15.0,
                estimated_cost_usd=0.0001,
                reported_cost_usd=0.0001 if self._reported else None,
                cost_source=CostSource.REPORTED if self._reported else CostSource.ESTIMATED,
            )

    runner_mock = BenchmarkRunner(MockProviderAdapter())
    mock_labeled = await runner_mock.run_suite(
        paid_dep,
        suite,
        authorize_live=True,
        authorize_paid=True,
    )
    assert mock_labeled.metadata.result_mode == ResultMode.SIMULATED

    est_report = await BenchmarkRunner(_LiveStubAdapter(reported=False)).run_suite(
        paid_dep,
        suite,
        authorize_live=True,
        authorize_paid=True,
    )
    assert est_report.metadata.result_mode == ResultMode.ESTIMATED

    live_report = await BenchmarkRunner(_LiveStubAdapter(reported=True)).run_suite(
        paid_dep,
        suite,
        authorize_live=True,
        authorize_paid=True,
    )
    assert live_report.metadata.result_mode == ResultMode.LIVE
