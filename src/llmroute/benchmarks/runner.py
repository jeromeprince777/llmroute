"""Asynchronous capability benchmark runner and registry verification updater."""

import math
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from enum import StrEnum
from statistics import median

from pydantic import BaseModel, ConfigDict, Field

from llmroute.benchmarks.capabilities import BenchmarkCase, BenchmarkSuite
from llmroute.benchmarks.evaluators import evaluate_case
from llmroute.core.registry import ModelRegistry
from llmroute.providers.base import (
    ChatMessage,
    CostSource,
    ProviderAdapter,
    ProviderError,
    ProviderRequest,
)
from llmroute.schemas.registry import (
    CapabilityStatus,
    LatencyStats,
    ModelDeployment,
    ReliabilityStats,
)


class BenchmarkAuthorizationError(PermissionError):
    """Raised when a live or billable benchmark is attempted without explicit authorization."""


class ResultMode(StrEnum):
    """Explicit provenance label for benchmark execution results."""

    SIMULATED = "simulated"
    ESTIMATED = "estimated"
    LIVE = "live"


class BenchmarkCaseResult(BaseModel):
    """Result for a single case repetition."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    repetition: int = Field(ge=1)
    capability: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    evaluation_method: str
    reason: str
    latency_ms: float = Field(ge=0.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    reported_cost_usd: float | None = Field(default=None, ge=0.0)
    cost_source: CostSource
    error_code: str | None = None


class BenchmarkRunMetadata(BaseModel):
    """Reproducible metadata captured for every benchmark run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    suite_id: str
    dataset_version: str
    model_id: str
    deployment_id: str
    provider: str
    timestamp: datetime
    repetitions: int = Field(ge=1)
    timeout_seconds: float = Field(gt=0.0)
    sample_size: int = Field(ge=1)
    evaluation_methods: list[str]
    result_mode: ResultMode


class BenchmarkRunReport(BaseModel):
    """Aggregated benchmark report produced by BenchmarkRunner."""

    model_config = ConfigDict(extra="forbid")

    metadata: BenchmarkRunMetadata
    overall_score: float = Field(ge=0.0, le=1.0)
    reliability_rate: float = Field(ge=0.0, le=1.0)
    median_latency_ms: float | None = Field(default=None, ge=0.0)
    p95_latency_ms: float | None = Field(default=None, ge=0.0)
    total_estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    total_reported_cost_usd: float | None = Field(default=None, ge=0.0)
    capability_pass_rates: dict[str, float] = Field(default_factory=dict)
    verified_capabilities: dict[str, CapabilityStatus] = Field(default_factory=dict)
    results: list[BenchmarkCaseResult] = Field(default_factory=list)


def _compute_p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def _is_billable_deployment(deployment: ModelDeployment) -> bool:
    if deployment.provider == "mock":
        return False
    return (
        deployment.pricing.input_per_1m_tokens_usd > 0.0
        or deployment.pricing.output_per_1m_tokens_usd > 0.0
        or deployment.api_key_env is not None
    )


def _build_request(
    deployment: ModelDeployment,
    case: BenchmarkCase,
    *,
    timeout_seconds: float,
    api_key: str | None,
    api_base: str | None,
) -> ProviderRequest:
    messages: list[ChatMessage] = []
    if case.system_prompt:
        messages.append(ChatMessage(role="system", content=case.system_prompt))
    messages.append(ChatMessage(role="user", content=case.prompt))

    return ProviderRequest(
        deployment_id=deployment.deployment_id,
        model_id=deployment.model_id,
        provider=deployment.provider,
        messages=messages,
        response_format=case.response_format,
        tools=case.tools,
        temperature=0.0,
        timeout_seconds=timeout_seconds,
        api_key=api_key,
        api_base=api_base,
        pricing_input_per_1m=deployment.pricing.input_per_1m_tokens_usd,
        pricing_output_per_1m=deployment.pricing.output_per_1m_tokens_usd,
        metadata={"case_id": case.case_id, "probe_type": case.probe_type.value},
    )


class BenchmarkRunner:
    """Executes deterministic capability probes and suites against a ProviderAdapter."""

    def __init__(self, adapter: ProviderAdapter) -> None:
        self._adapter = adapter

    async def run_suite(
        self,
        deployment: ModelDeployment,
        suite: BenchmarkSuite,
        *,
        repetitions: int = 1,
        timeout_seconds: float = 30.0,
        authorize_live: bool = False,
        authorize_paid: bool = False,
        capability_pass_threshold: float = 1.0,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> BenchmarkRunReport:
        """Run all cases in a suite against a deployment with authorization guards."""
        if repetitions < 1:
            raise ValueError("repetitions must be >= 1.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0.")

        if deployment.provider != "mock" and not authorize_live:
            raise BenchmarkAuthorizationError(
                f"Live benchmark for provider {deployment.provider!r} requires authorize_live=True."
            )
        if _is_billable_deployment(deployment) and not authorize_paid:
            raise BenchmarkAuthorizationError(
                f"Paid benchmark for deployment {deployment.deployment_id!r} "
                "requires explicit authorize_paid=True."
            )

        results: list[BenchmarkCaseResult] = []
        latencies: list[float] = []
        weighted_score_sum = 0.0
        total_weight = 0.0
        successful_calls = 0
        total_estimated_cost = 0.0
        reported_costs: list[float] = []
        capability_scores: dict[str, list[bool]] = defaultdict(list)
        methods: set[str] = set()
        saw_estimated_live = False
        saw_simulated = False

        for case in suite.cases:
            for rep in range(1, repetitions + 1):
                req = _build_request(
                    deployment,
                    case,
                    timeout_seconds=timeout_seconds,
                    api_key=api_key,
                    api_base=api_base,
                )
                total_weight += case.weight
                try:
                    response = await self._adapter.generate(req)
                except ProviderError as exc:
                    results.append(
                        BenchmarkCaseResult(
                            case_id=case.case_id,
                            repetition=rep,
                            capability=case.capability,
                            passed=False,
                            score=0.0,
                            evaluation_method="provider_error",
                            reason=exc.message,
                            latency_ms=0.0,
                            estimated_cost_usd=0.0,
                            reported_cost_usd=None,
                            cost_source=(
                                CostSource.SIMULATED
                                if deployment.provider == "mock"
                                else CostSource.ESTIMATED
                            ),
                            error_code=exc.code.value,
                        )
                    )
                    capability_scores[case.capability].append(False)
                    methods.add("provider_error")
                    continue

                successful_calls += 1
                latencies.append(response.latency_ms)
                total_estimated_cost += response.estimated_cost_usd
                if response.reported_cost_usd is not None:
                    reported_costs.append(response.reported_cost_usd)
                elif response.cost_source == CostSource.ESTIMATED:
                    saw_estimated_live = True
                if response.cost_source == CostSource.SIMULATED:
                    saw_simulated = True

                eval_result = evaluate_case(case, response)
                methods.add(eval_result.method)
                weighted_score_sum += eval_result.score * case.weight
                capability_scores[case.capability].append(eval_result.passed)

                results.append(
                    BenchmarkCaseResult(
                        case_id=case.case_id,
                        repetition=rep,
                        capability=case.capability,
                        passed=eval_result.passed,
                        score=eval_result.score,
                        evaluation_method=eval_result.method,
                        reason=eval_result.reason,
                        latency_ms=response.latency_ms,
                        estimated_cost_usd=response.estimated_cost_usd,
                        reported_cost_usd=response.reported_cost_usd,
                        cost_source=response.cost_source,
                    )
                )

        total_samples = len(results)
        overall_score = weighted_score_sum / total_weight if total_weight > 0 else 0.0
        reliability_rate = successful_calls / total_samples if total_samples > 0 else 0.0

        pass_rates: dict[str, float] = {}
        verified_caps: dict[str, CapabilityStatus] = {}
        for cap, outcomes in capability_scores.items():
            rate = sum(1 for ok in outcomes if ok) / len(outcomes)
            pass_rates[cap] = rate
            verified_caps[cap] = (
                CapabilityStatus.VERIFIED
                if rate >= capability_pass_threshold
                else CapabilityStatus.UNSUPPORTED
            )

        if deployment.provider == "mock" or saw_simulated:
            result_mode = ResultMode.SIMULATED
        elif saw_estimated_live and not reported_costs:
            result_mode = ResultMode.ESTIMATED
        else:
            result_mode = ResultMode.LIVE

        metadata = BenchmarkRunMetadata(
            run_id=uuid.uuid4().hex[:12],
            suite_id=suite.suite_id,
            dataset_version=suite.dataset_version,
            model_id=deployment.model_id,
            deployment_id=deployment.deployment_id,
            provider=deployment.provider,
            timestamp=datetime.now(UTC),
            repetitions=repetitions,
            timeout_seconds=timeout_seconds,
            sample_size=total_samples,
            evaluation_methods=sorted(methods),
            result_mode=result_mode,
        )

        return BenchmarkRunReport(
            metadata=metadata,
            overall_score=overall_score,
            reliability_rate=reliability_rate,
            median_latency_ms=median(latencies) if latencies else None,
            p95_latency_ms=_compute_p95(latencies),
            total_estimated_cost_usd=total_estimated_cost,
            total_reported_cost_usd=sum(reported_costs) if reported_costs else None,
            capability_pass_rates=pass_rates,
            verified_capabilities=verified_caps,
            results=results,
        )


def apply_benchmark_to_registry(
    registry: ModelRegistry,
    report: BenchmarkRunReport,
) -> ModelDeployment:
    """Persist benchmark evidence onto a ModelRegistry deployment profile."""
    return registry.record_verification(
        report.metadata.deployment_id,
        verified_capabilities=report.verified_capabilities,
        benchmark_scores={report.metadata.suite_id: report.overall_score},
        latency_stats=LatencyStats(
            median_ms=report.median_latency_ms,
            p95_ms=report.p95_latency_ms,
        ),
        reliability_stats=ReliabilityStats(
            success_rate=report.reliability_rate,
            sample_size=report.metadata.sample_size,
        ),
        verified_at=report.metadata.timestamp,
    )
