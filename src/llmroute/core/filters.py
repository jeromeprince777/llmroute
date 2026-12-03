"""Deterministic Stage 1 (candidate) and Stage 2 (quality) filtering pipeline."""

from datetime import UTC, timedelta
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from llmroute.schemas.policy import RouteConstraints, RoutingPolicy
from llmroute.schemas.registry import ModelDeployment


class RejectionStage(StrEnum):
    """Pipeline stage at which a candidate deployment was excluded."""

    STAGE_1_CANDIDATE = "stage_1_candidate"
    STAGE_2_QUALITY = "stage_2_quality"


class RejectionReason(BaseModel):
    """Structured explanation for why a candidate deployment was excluded."""

    model_config = ConfigDict(extra="forbid")

    deployment_id: str
    model_id: str
    provider: str
    stage: RejectionStage
    code: str
    message: str


class CandidateEvaluation(BaseModel):
    """Eligible candidate deployment paired with extracted evaluation metrics."""

    model_config = ConfigDict(extra="forbid")

    deployment: ModelDeployment
    estimated_cost_usd: float = Field(ge=0.0)
    quality_score: float | None = Field(default=None, ge=0.0, le=1.0)
    reliability: float | None = Field(default=None, ge=0.0, le=1.0)
    median_latency_ms: float | None = Field(default=None, ge=0.0)


class FilterResult(BaseModel):
    """Output of Stage 1 + Stage 2 deterministic candidate filtering."""

    model_config = ConfigDict(extra="forbid")

    eligible: list[CandidateEvaluation] = Field(default_factory=list)
    rejected: list[RejectionReason] = Field(default_factory=list)


def _reject(
    deployment: ModelDeployment,
    stage: RejectionStage,
    code: str,
    message: str,
) -> RejectionReason:
    return RejectionReason(
        deployment_id=deployment.deployment_id,
        model_id=deployment.model_id,
        provider=deployment.provider,
        stage=stage,
        code=code,
        message=message,
    )


def _effective_budget(policy: RoutingPolicy, constraints: RouteConstraints) -> float | None:
    limits = [
        limit
        for limit in (policy.estimated_request_budget_usd, constraints.remaining_budget_usd)
        if limit is not None
    ]
    return min(limits) if limits else None


def _check_stage_1(
    deployment: ModelDeployment,
    policy: RoutingPolicy,
    constraints: RouteConstraints,
) -> tuple[RejectionReason | None, float]:
    if deployment.deployment_id in constraints.excluded_deployment_ids:
        return (
            _reject(
                deployment,
                RejectionStage.STAGE_1_CANDIDATE,
                "already_attempted",
                "Deployment already attempted or excluded for this request.",
            ),
            0.0,
        )

    if not deployment.enabled:
        return (
            _reject(
                deployment,
                RejectionStage.STAGE_1_CANDIDATE,
                "disabled",
                "Deployment is disabled in the model registry.",
            ),
            0.0,
        )

    if deployment.provider in policy.blocked_providers:
        return (
            _reject(
                deployment,
                RejectionStage.STAGE_1_CANDIDATE,
                "provider_blocked",
                f"Provider {deployment.provider!r} is blocked by policy.",
            ),
            0.0,
        )

    for allowlist, source in (
        (policy.allowed_providers, "policy"),
        (constraints.allowed_providers, "request"),
    ):
        if allowlist is not None and deployment.provider not in allowlist:
            return (
                _reject(
                    deployment,
                    RejectionStage.STAGE_1_CANDIDATE,
                    "provider_not_allowed",
                    f"Provider {deployment.provider!r} not in {source} allowlist {allowlist!r}.",
                ),
                0.0,
            )

    if policy.allowed_data_residencies is not None and (
        deployment.data_residency not in policy.allowed_data_residencies
    ):
        return (
            _reject(
                deployment,
                RejectionStage.STAGE_1_CANDIDATE,
                "data_residency_mismatch",
                f"Data residency {deployment.data_residency!r} not allowed by policy.",
            ),
            0.0,
        )

    required_caps = list(
        dict.fromkeys([*policy.required_capabilities, *constraints.extra_required_capabilities])
    )
    require_verified = not policy.allow_unverified_models
    missing_caps = [
        cap
        for cap in required_caps
        if not deployment.supports_capability(cap, require_verified=require_verified)
    ]
    if missing_caps:
        mode = "verified" if require_verified else "declared/verified"
        return (
            _reject(
                deployment,
                RejectionStage.STAGE_1_CANDIDATE,
                "missing_capability",
                f"Missing required {mode} capabilities: {', '.join(missing_caps)}.",
            ),
            0.0,
        )

    total_tokens = constraints.estimated_input_tokens + constraints.expected_output_tokens
    if total_tokens > deployment.context_window:
        return (
            _reject(
                deployment,
                RejectionStage.STAGE_1_CANDIDATE,
                "context_window_exceeded",
                f"Estimated tokens ({total_tokens}) exceed context_window "
                f"({deployment.context_window}).",
            ),
            0.0,
        )

    if constraints.expected_output_tokens > deployment.max_output_tokens:
        return (
            _reject(
                deployment,
                RejectionStage.STAGE_1_CANDIDATE,
                "max_output_tokens_exceeded",
                f"Expected output tokens ({constraints.expected_output_tokens}) exceed "
                f"max_output_tokens ({deployment.max_output_tokens}).",
            ),
            0.0,
        )

    estimated_cost = deployment.estimate_cost_usd(
        constraints.estimated_input_tokens,
        constraints.expected_output_tokens,
    )
    budget = _effective_budget(policy, constraints)
    if budget is not None and estimated_cost > budget:
        return (
            _reject(
                deployment,
                RejectionStage.STAGE_1_CANDIDATE,
                "budget_exceeded",
                f"Estimated cost ${estimated_cost:.6f} exceeds budget ${budget:.6f}.",
            ),
            estimated_cost,
        )

    return None, estimated_cost


def _check_stage_2(
    deployment: ModelDeployment,
    policy_name: str,
    policy: RoutingPolicy,
    constraints: RouteConstraints,
) -> tuple[RejectionReason | None, float | None]:
    suite_key = policy.benchmark_suite or policy_name
    quality_score = deployment.benchmark_scores.get(suite_key)

    if policy.benchmark_max_age_hours is not None:
        if deployment.last_verified_at is None:
            return (
                _reject(
                    deployment,
                    RejectionStage.STAGE_2_QUALITY,
                    "missing_verification_timestamp",
                    "Deployment has no last_verified_at timestamp.",
                ),
                quality_score,
            )
        verified_at = deployment.last_verified_at
        if verified_at.tzinfo is None:
            verified_at = verified_at.replace(tzinfo=UTC)
        now = constraints.now
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)
        age = now - verified_at
        if age > timedelta(hours=policy.benchmark_max_age_hours):
            return (
                _reject(
                    deployment,
                    RejectionStage.STAGE_2_QUALITY,
                    "stale_benchmark",
                    f"Verification age ({age.total_seconds() / 3600:.1f}h) exceeds "
                    f"benchmark_max_age_hours ({policy.benchmark_max_age_hours}h).",
                ),
                quality_score,
            )

    if deployment.reliability_stats.sample_size < policy.minimum_benchmark_samples:
        return (
            _reject(
                deployment,
                RejectionStage.STAGE_2_QUALITY,
                "insufficient_samples",
                f"Benchmark sample size ({deployment.reliability_stats.sample_size}) below "
                f"minimum_benchmark_samples ({policy.minimum_benchmark_samples}).",
            ),
            quality_score,
        )

    if policy.minimum_quality is not None:
        if quality_score is None:
            return (
                _reject(
                    deployment,
                    RejectionStage.STAGE_2_QUALITY,
                    "missing_quality_score",
                    f"No benchmark quality score recorded for suite {suite_key!r}.",
                ),
                None,
            )
        if quality_score < policy.minimum_quality:
            return (
                _reject(
                    deployment,
                    RejectionStage.STAGE_2_QUALITY,
                    "below_minimum_quality",
                    f"Quality score {quality_score:.3f} below minimum_quality "
                    f"{policy.minimum_quality:.3f}.",
                ),
                quality_score,
            )

    if policy.minimum_reliability is not None:
        success_rate = deployment.reliability_stats.success_rate
        if success_rate is None:
            return (
                _reject(
                    deployment,
                    RejectionStage.STAGE_2_QUALITY,
                    "missing_reliability",
                    "No reliability success_rate recorded.",
                ),
                quality_score,
            )
        if success_rate < policy.minimum_reliability:
            return (
                _reject(
                    deployment,
                    RejectionStage.STAGE_2_QUALITY,
                    "below_minimum_reliability",
                    f"Reliability {success_rate:.3f} below minimum_reliability "
                    f"{policy.minimum_reliability:.3f}.",
                ),
                quality_score,
            )

    return None, quality_score


def filter_candidates(
    deployments: list[ModelDeployment],
    policy_name: str,
    policy: RoutingPolicy,
    constraints: RouteConstraints | None = None,
) -> FilterResult:
    """Apply Stage 1 (hard constraints) and Stage 2 (quality/evidence) filters."""
    active_constraints = constraints or RouteConstraints()
    eligible: list[CandidateEvaluation] = []
    rejected: list[RejectionReason] = []

    for deployment in deployments:
        stage1_rejection, estimated_cost = _check_stage_1(deployment, policy, active_constraints)
        if stage1_rejection is not None:
            rejected.append(stage1_rejection)
            continue

        stage2_rejection, quality_score = _check_stage_2(
            deployment, policy_name, policy, active_constraints
        )
        if stage2_rejection is not None:
            rejected.append(stage2_rejection)
            continue

        eligible.append(
            CandidateEvaluation(
                deployment=deployment,
                estimated_cost_usd=estimated_cost,
                quality_score=quality_score,
                reliability=deployment.reliability_stats.success_rate,
                median_latency_ms=deployment.latency_stats.median_ms,
            )
        )

    return FilterResult(eligible=eligible, rejected=rejected)
