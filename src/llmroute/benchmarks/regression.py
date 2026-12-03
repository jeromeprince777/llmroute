"""Model regression detection and routing policy baseline comparison harness."""

import math
import time
from datetime import UTC, datetime
from statistics import median
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from llmroute.benchmarks.capabilities import BenchmarkSuite, ProbeType
from llmroute.benchmarks.evaluators import evaluate_case
from llmroute.benchmarks.runner import BenchmarkRunReport, ResultMode
from llmroute.core.policy import PolicyCatalog
from llmroute.core.registry import ModelRegistry
from llmroute.core.router import NoEligibleModelError, RouterEngine
from llmroute.providers.base import (
    ChatMessage,
    CostSource,
    ProviderAdapter,
    ProviderError,
    ProviderRequest,
)
from llmroute.schemas.policy import RankingStrategy, RouteConstraints, RoutingPolicy
from llmroute.schemas.registry import CapabilityStatus


class RegressionThresholds(BaseModel):
    """Configurable thresholds for flagging model or prompt regressions."""

    model_config = ConfigDict(extra="forbid")

    max_quality_drop: float = Field(default=0.05, ge=0.0, le=1.0)
    max_reliability_drop: float = Field(default=0.05, ge=0.0, le=1.0)
    max_latency_increase_ratio: float = Field(default=0.25, ge=0.0)
    max_cost_increase_ratio: float = Field(default=0.25, ge=0.0)
    fail_on_capability_regression: bool = True


class RegressionFinding(BaseModel):
    """Single detected regression between a baseline and candidate benchmark run."""

    model_config = ConfigDict(extra="forbid")

    category: str
    metric: str
    baseline_value: str | float | None
    candidate_value: str | float | None
    message: str


class RegressionReport(BaseModel):
    """Structured diff comparing two benchmark runs."""

    model_config = ConfigDict(extra="forbid")

    baseline_run_id: str
    candidate_run_id: str
    suite_id: str
    dataset_version: str
    passed: bool
    findings: list[RegressionFinding] = Field(default_factory=list)
    quality_delta: float
    reliability_delta: float
    median_latency_delta_ms: float | None = None
    cost_delta_usd: float


def compare_benchmark_runs(
    baseline: BenchmarkRunReport,
    candidate: BenchmarkRunReport,
    thresholds: RegressionThresholds | None = None,
) -> RegressionReport:
    """Compare a candidate BenchmarkRunReport against a baseline with threshold checks."""
    cfg = thresholds or RegressionThresholds()
    findings: list[RegressionFinding] = []

    if cfg.fail_on_capability_regression:
        for cap, base_status in baseline.verified_capabilities.items():
            cand_status = candidate.verified_capabilities.get(cap, CapabilityStatus.UNKNOWN)
            if (
                base_status == CapabilityStatus.VERIFIED
                and cand_status != CapabilityStatus.VERIFIED
            ):
                findings.append(
                    RegressionFinding(
                        category="capability",
                        metric=cap,
                        baseline_value=base_status.value,
                        candidate_value=cand_status.value,
                        message=(
                            f"Capability {cap!r} regressed from {base_status.value} "
                            f"to {cand_status.value}."
                        ),
                    )
                )

    quality_delta = candidate.overall_score - baseline.overall_score
    if -quality_delta > cfg.max_quality_drop:
        findings.append(
            RegressionFinding(
                category="quality",
                metric="overall_score",
                baseline_value=baseline.overall_score,
                candidate_value=candidate.overall_score,
                message=(
                    f"Quality score dropped by {-quality_delta:.3f} "
                    f"(limit {cfg.max_quality_drop:.3f})."
                ),
            )
        )

    reliability_delta = candidate.reliability_rate - baseline.reliability_rate
    if -reliability_delta > cfg.max_reliability_drop:
        findings.append(
            RegressionFinding(
                category="reliability",
                metric="reliability_rate",
                baseline_value=baseline.reliability_rate,
                candidate_value=candidate.reliability_rate,
                message=(
                    f"Reliability dropped by {-reliability_delta:.3f} "
                    f"(limit {cfg.max_reliability_drop:.3f})."
                ),
            )
        )

    latency_delta: float | None = None
    if baseline.median_latency_ms is not None and candidate.median_latency_ms is not None:
        latency_delta = candidate.median_latency_ms - baseline.median_latency_ms
        if baseline.median_latency_ms > 0.0:
            ratio = latency_delta / baseline.median_latency_ms
            if ratio > cfg.max_latency_increase_ratio:
                findings.append(
                    RegressionFinding(
                        category="latency",
                        metric="median_latency_ms",
                        baseline_value=baseline.median_latency_ms,
                        candidate_value=candidate.median_latency_ms,
                        message=(
                            f"Median latency increased by {ratio * 100:.1f}% "
                            f"(limit {cfg.max_latency_increase_ratio * 100:.1f}%)."
                        ),
                    )
                )

    cost_delta = candidate.total_estimated_cost_usd - baseline.total_estimated_cost_usd
    if baseline.total_estimated_cost_usd > 0.0:
        cost_ratio = cost_delta / baseline.total_estimated_cost_usd
        if cost_ratio > cfg.max_cost_increase_ratio:
            findings.append(
                RegressionFinding(
                    category="cost",
                    metric="total_estimated_cost_usd",
                    baseline_value=baseline.total_estimated_cost_usd,
                    candidate_value=candidate.total_estimated_cost_usd,
                    message=(
                        f"Estimated cost increased by {cost_ratio * 100:.1f}% "
                        f"(limit {cfg.max_cost_increase_ratio * 100:.1f}%)."
                    ),
                )
            )

    return RegressionReport(
        baseline_run_id=baseline.metadata.run_id,
        candidate_run_id=candidate.metadata.run_id,
        suite_id=candidate.metadata.suite_id,
        dataset_version=candidate.metadata.dataset_version,
        passed=len(findings) == 0,
        findings=findings,
        quality_delta=round(quality_delta, 6),
        reliability_delta=round(reliability_delta, 6),
        median_latency_delta_ms=round(latency_delta, 3) if latency_delta is not None else None,
        cost_delta_usd=round(cost_delta, 8),
    )


def compare_stored_runs(
    baseline_record: dict[str, Any],
    candidate_record: dict[str, Any],
    thresholds: RegressionThresholds | None = None,
) -> RegressionReport:
    """Compare two benchmark run records loaded from StorageRepository."""
    baseline_report = BenchmarkRunReport.model_validate(baseline_record["report"])
    candidate_report = BenchmarkRunReport.model_validate(candidate_record["report"])
    return compare_benchmark_runs(baseline_report, candidate_report, thresholds)


class BaselineStrategyMetrics(BaseModel):
    """Comparable evaluation metrics for a single routing baseline strategy."""

    model_config = ConfigDict(extra="forbid")

    strategy_label: str
    ranking_strategy: RankingStrategy
    cases_evaluated: int
    task_success_rate: float = Field(ge=0.0, le=1.0)
    structured_output_validity: float | None = Field(default=None, ge=0.0, le=1.0)
    tool_calling_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    total_estimated_cost_usd: float = Field(ge=0.0)
    median_latency_ms: float | None = Field(default=None, ge=0.0)
    p95_latency_ms: float | None = Field(default=None, ge=0.0)
    median_routing_overhead_ms: float = Field(ge=0.0)
    policy_violations: int = Field(default=0, ge=0)


class BaselineComparisonReport(BaseModel):
    """Side-by-side comparison of baseline strategies over an identical suite and model pool."""

    model_config = ConfigDict(extra="forbid")

    suite_id: str
    dataset_version: str
    policy_name: str
    result_mode: ResultMode
    generated_at: datetime
    strategies: list[BaselineStrategyMetrics]


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


async def evaluate_routing_baselines(
    registry: ModelRegistry,
    base_policy: RoutingPolicy,
    suite: BenchmarkSuite,
    adapter: ProviderAdapter,
    *,
    policy_name: str = "structured_extraction",
    now: datetime | None = None,
) -> BaselineComparisonReport:
    """Evaluate cheapest, highest-scoring, fastest, and balanced routing over identical cases."""
    strategy_specs: list[tuple[str, RankingStrategy]] = [
        ("cheapest_eligible", RankingStrategy.LOWEST_COST),
        ("highest_scoring_eligible", RankingStrategy.HIGHEST_QUALITY),
        ("fastest_eligible", RankingStrategy.LOWEST_LATENCY),
        ("llmroute_balanced", RankingStrategy.BALANCED),
    ]

    eval_now = now or datetime.now(UTC)
    results: list[BaselineStrategyMetrics] = []
    saw_simulated = False
    saw_live = False

    for label, strategy in strategy_specs:
        strategy_policy = base_policy.model_copy(update={"strategy": strategy})
        catalog = PolicyCatalog({policy_name: strategy_policy})
        router = RouterEngine(registry, catalog)

        passed_count = 0
        structured_outcomes: list[bool] = []
        tool_outcomes: list[bool] = []
        latencies: list[float] = []
        overheads: list[float] = []
        total_cost = 0.0
        violations = 0

        for case in suite.cases:
            constraints = RouteConstraints(
                extra_required_capabilities=[case.capability],
                now=eval_now,
            )
            t0 = time.perf_counter()
            try:
                decision = router.select_deployment(policy_name, constraints)
            except NoEligibleModelError:
                overheads.append((time.perf_counter() - t0) * 1000.0)
                if case.probe_type in {ProbeType.STRUCTURED_OUTPUT, ProbeType.JSON_SCHEMA}:
                    structured_outcomes.append(False)
                if case.probe_type == ProbeType.FUNCTION_CALLING:
                    tool_outcomes.append(False)
                continue
            overheads.append((time.perf_counter() - t0) * 1000.0)

            assert decision.selected_deployment_id is not None
            dep = registry.get_deployment(decision.selected_deployment_id)
            if not dep.supports_capability(
                case.capability,
                require_verified=not strategy_policy.allow_unverified_models,
            ):
                violations += 1

            req = ProviderRequest(
                deployment_id=dep.deployment_id,
                model_id=dep.model_id,
                provider=dep.provider,
                messages=[ChatMessage(role="user", content=case.prompt)],
                response_format=case.response_format,
                tools=case.tools,
                pricing_input_per_1m=dep.pricing.input_per_1m_tokens_usd,
                pricing_output_per_1m=dep.pricing.output_per_1m_tokens_usd,
            )
            try:
                resp = await adapter.generate(req)
            except ProviderError:
                if case.probe_type in {ProbeType.STRUCTURED_OUTPUT, ProbeType.JSON_SCHEMA}:
                    structured_outcomes.append(False)
                if case.probe_type == ProbeType.FUNCTION_CALLING:
                    tool_outcomes.append(False)
                continue

            if resp.cost_source == CostSource.SIMULATED:
                saw_simulated = True
            else:
                saw_live = True

            latencies.append(resp.latency_ms)
            total_cost += resp.estimated_cost_usd
            outcome = evaluate_case(case, resp)
            if outcome.passed:
                passed_count += 1
            if case.probe_type in {ProbeType.STRUCTURED_OUTPUT, ProbeType.JSON_SCHEMA}:
                structured_outcomes.append(outcome.passed)
            if case.probe_type == ProbeType.FUNCTION_CALLING:
                tool_outcomes.append(outcome.passed)

        total_cases = len(suite.cases)
        results.append(
            BaselineStrategyMetrics(
                strategy_label=label,
                ranking_strategy=strategy,
                cases_evaluated=total_cases,
                task_success_rate=passed_count / total_cases if total_cases else 0.0,
                structured_output_validity=(
                    sum(1 for ok in structured_outcomes if ok) / len(structured_outcomes)
                    if structured_outcomes
                    else None
                ),
                tool_calling_accuracy=(
                    sum(1 for ok in tool_outcomes if ok) / len(tool_outcomes)
                    if tool_outcomes
                    else None
                ),
                total_estimated_cost_usd=round(total_cost, 8),
                median_latency_ms=round(median(latencies), 3) if latencies else None,
                p95_latency_ms=round(p95_val, 3)
                if (p95_val := _p95(latencies)) is not None
                else None,
                median_routing_overhead_ms=round(median(overheads), 4) if overheads else 0.0,
                policy_violations=violations,
            )
        )

    mode = ResultMode.SIMULATED if saw_simulated and not saw_live else ResultMode.LIVE
    return BaselineComparisonReport(
        suite_id=suite.suite_id,
        dataset_version=suite.dataset_version,
        policy_name=policy_name,
        result_mode=mode,
        generated_at=eval_now,
        strategies=results,
    )


def format_baseline_report_markdown(report: BaselineComparisonReport) -> str:
    """Render a BaselineComparisonReport as a Markdown summary table."""
    header = (
        f"## Baseline Comparison ({report.suite_id} v{report.dataset_version} "
        f"— {report.result_mode.value})"
    )
    table_cols = (
        "| Strategy | Success Rate | JSON Validity | "
        "Est. Cost (USD) | Median Latency (ms) | Violations |"
    )
    lines = [
        header,
        "",
        table_cols,
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in report.strategies:
        json_val = (
            f"{s.structured_output_validity:.1%}"
            if s.structured_output_validity is not None
            else "n/a"
        )
        lat_val = f"{s.median_latency_ms:.1f}" if s.median_latency_ms is not None else "n/a"
        lines.append(
            f"| {s.strategy_label} | {s.task_success_rate:.1%} | {json_val} | "
            f"${s.total_estimated_cost_usd:.6f} | {lat_val} | {s.policy_violations} |"
        )
    return "\n".join(lines)
