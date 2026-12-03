"""Deterministic Stage 3 ranking engine with safe normalization and tie-breaking."""

import math

from llmroute.core.filters import CandidateEvaluation
from llmroute.schemas.policy import RankingStrategy, RoutingPolicy
from llmroute.schemas.routing import (
    CandidateEvidence,
    NormalizedMetrics,
    RankedCandidate,
)


def _min_max_normalize(
    values: list[float | None],
    *,
    higher_is_better: bool,
) -> list[float]:
    """Normalize optional numeric metrics into [0.0, 1.0].

    Zero-range dimensions (including single-candidate lists or identical measurements)
    normalize to 1.0. Missing measurements normalize conservatively to 0.0 so unmeasured
    deployments never outrank measured ones on that dimension.
    """
    present = [v for v in values if v is not None]
    if not present:
        return [0.0 for _ in values]

    min_v = min(present)
    max_v = max(present)
    span = max_v - min_v

    normalized: list[float] = []
    for val in values:
        if val is None:
            normalized.append(0.0)
        elif span == 0.0:
            normalized.append(1.0)
        elif higher_is_better:
            normalized.append((val - min_v) / span)
        else:
            normalized.append((max_v - val) / span)
    return normalized


def _strategy_score(
    strategy: RankingStrategy,
    norm: NormalizedMetrics,
    policy: RoutingPolicy,
) -> float:
    if strategy == RankingStrategy.LOWEST_COST:
        return norm.cost
    if strategy == RankingStrategy.LOWEST_LATENCY:
        return norm.latency
    if strategy == RankingStrategy.HIGHEST_QUALITY:
        return norm.quality

    w = policy.weights
    total_weight = w.quality + w.cost + w.latency + w.reliability
    return (
        w.quality * norm.quality
        + w.cost * norm.cost
        + w.latency * norm.latency
        + w.reliability * norm.reliability
    ) / total_weight


def _tie_break_key(
    candidate: CandidateEvaluation,
    score: float,
    strategy: RankingStrategy,
) -> tuple[float, float, float, float, float, str]:
    """Deterministic sort key ensuring identical metrics always produce identical order."""
    quality_neg = -(candidate.quality_score if candidate.quality_score is not None else -1.0)
    cost = candidate.estimated_cost_usd
    latency = candidate.median_latency_ms if candidate.median_latency_ms is not None else math.inf
    reliability_neg = -(candidate.reliability if candidate.reliability is not None else -1.0)

    if strategy == RankingStrategy.LOWEST_COST:
        return (
            cost,
            -score,
            latency,
            quality_neg,
            reliability_neg,
            candidate.deployment.deployment_id,
        )
    if strategy == RankingStrategy.LOWEST_LATENCY:
        return (
            latency,
            -score,
            cost,
            quality_neg,
            reliability_neg,
            candidate.deployment.deployment_id,
        )
    if strategy == RankingStrategy.HIGHEST_QUALITY:
        return (
            quality_neg,
            -score,
            cost,
            latency,
            reliability_neg,
            candidate.deployment.deployment_id,
        )
    return (-score, quality_neg, cost, latency, reliability_neg, candidate.deployment.deployment_id)


def rank_candidates(
    candidates: list[CandidateEvaluation],
    policy_name: str,
    policy: RoutingPolicy,
) -> list[RankedCandidate]:
    """Score and deterministically rank eligible candidate deployments."""
    if not candidates:
        return []

    qualities = _min_max_normalize(
        [c.quality_score for c in candidates],
        higher_is_better=True,
    )
    costs = _min_max_normalize(
        [c.estimated_cost_usd for c in candidates],
        higher_is_better=False,
    )
    latencies = _min_max_normalize(
        [c.median_latency_ms for c in candidates],
        higher_is_better=False,
    )
    reliabilities = _min_max_normalize(
        [c.reliability for c in candidates],
        higher_is_better=True,
    )

    suite_key = policy.benchmark_suite or policy_name
    scored: list[tuple[tuple[float, float, float, float, float, str], RankedCandidate]] = []

    for idx, candidate in enumerate(candidates):
        norm = NormalizedMetrics(
            quality=round(qualities[idx], 6),
            cost=round(costs[idx], 6),
            latency=round(latencies[idx], 6),
            reliability=round(reliabilities[idx], 6),
        )
        score = round(_strategy_score(policy.strategy, norm, policy), 6)
        dep = candidate.deployment
        ranked_item = RankedCandidate(
            rank=1,
            deployment_id=dep.deployment_id,
            model_id=dep.model_id,
            provider=dep.provider,
            score=score,
            normalized_metrics=norm,
            evidence=CandidateEvidence(
                benchmark_suite=suite_key,
                quality_score=candidate.quality_score,
                reliability_rate=candidate.reliability,
                sample_size=dep.reliability_stats.sample_size,
                median_latency_ms=candidate.median_latency_ms,
                estimated_cost_usd=candidate.estimated_cost_usd,
                last_verified_at=dep.last_verified_at,
                verified_capabilities=dict(dep.verified_capabilities),
            ),
        )
        scored.append((_tie_break_key(candidate, score, policy.strategy), ranked_item))

    scored.sort(key=lambda item: item[0])
    return [
        item.model_copy(update={"rank": rank_idx})
        for rank_idx, (_, item) in enumerate(scored, start=1)
    ]
