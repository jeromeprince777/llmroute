"""Explainable deterministic routing engine combining filtering, ranking, and traces."""

import uuid
from datetime import UTC, datetime

from llmroute.core.filters import filter_candidates
from llmroute.core.policy import PolicyCatalog
from llmroute.core.ranking import rank_candidates
from llmroute.core.registry import ModelRegistry
from llmroute.schemas.policy import RouteConstraints, RoutingPolicy
from llmroute.schemas.routing import RankedCandidate, RoutingDecision, RoutingTrace


class NoEligibleModelError(RuntimeError):
    """Raised when no deployment satisfies routing policy and request constraints."""

    def __init__(self, message: str, trace: RoutingTrace) -> None:
        super().__init__(message)
        self.trace = trace


def _build_selection_reason(
    policy_name: str,
    policy: RoutingPolicy,
    ranked: list[RankedCandidate],
    rejected_count: int,
) -> str:
    if not ranked:
        return (
            f"No eligible deployment satisfied policy {policy_name!r}; "
            f"{rejected_count} candidate(s) were rejected."
        )

    winner = ranked[0]
    ev = winner.evidence
    parts = [
        f"Selected {winner.deployment_id!r} ({winner.provider}/{winner.model_id})",
        (
            f"under policy {policy_name!r} "
            f"(strategy={policy.strategy.value}, score={winner.score:.4f})"
        ),
        f"estimated_cost=${ev.estimated_cost_usd:.6f}",
    ]
    if ev.quality_score is not None:
        parts.append(f"quality={ev.quality_score:.3f} (suite={ev.benchmark_suite})")
    if ev.median_latency_ms is not None:
        parts.append(f"median_latency={ev.median_latency_ms:.1f}ms")
    if ev.reliability_rate is not None:
        parts.append(f"reliability={ev.reliability_rate:.3f} (n={ev.sample_size})")
    parts.append(
        f"out of {len(ranked)} eligible and {rejected_count} rejected candidate(s). "
        "Note: benchmark scores reflect recorded suite evaluations, not guaranteed correctness "
        "on unseen prompts."
    )
    return "; ".join(parts)


class RouterEngine:
    """Evaluates routing policies against a ModelRegistry and builds inspectable traces."""

    def __init__(
        self,
        registry: ModelRegistry,
        policies: PolicyCatalog,
    ) -> None:
        self._registry = registry
        self._policies = policies

    def preview_route(
        self,
        policy_name: str,
        constraints: RouteConstraints | None = None,
        *,
        trace_id: str | None = None,
    ) -> RoutingDecision:
        """Run Stages 1-3 deterministically and return a RoutingDecision with full trace."""
        policy = self._policies.get_policy(policy_name)
        active_constraints = constraints or RouteConstraints()
        deployments = self._registry.list_deployments()

        filter_result = filter_candidates(
            deployments,
            policy_name,
            policy,
            active_constraints,
        )
        ranked = rank_candidates(filter_result.eligible, policy_name, policy)
        winner = ranked[0] if ranked else None

        reason = _build_selection_reason(
            policy_name,
            policy,
            ranked,
            len(filter_result.rejected),
        )
        supporting_evidence = winner.evidence.model_dump(mode="json") if winner is not None else {}
        now = active_constraints.now
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)

        trace = RoutingTrace(
            trace_id=trace_id or uuid.uuid4().hex[:16],
            timestamp=now if constraints is not None else datetime.now(UTC),
            policy_name=policy_name,
            strategy=policy.strategy,
            selected_deployment_id=winner.deployment_id if winner else None,
            selected_model_id=winner.model_id if winner else None,
            selected_provider=winner.provider if winner else None,
            selection_reason=reason,
            ranked_candidates=ranked,
            rejected_candidates=filter_result.rejected,
            supporting_evidence=supporting_evidence,
        )
        return RoutingDecision(
            selected_deployment_id=winner.deployment_id if winner else None,
            ranked_candidates=ranked,
            trace=trace,
        )

    def select_deployment(
        self,
        policy_name: str,
        constraints: RouteConstraints | None = None,
        *,
        trace_id: str | None = None,
    ) -> RoutingDecision:
        """Preview route and raise NoEligibleModelError (with trace) if no candidate passes."""
        decision = self.preview_route(policy_name, constraints, trace_id=trace_id)
        if decision.selected_deployment_id is None:
            raise NoEligibleModelError(decision.trace.selection_reason, decision.trace)
        return decision
