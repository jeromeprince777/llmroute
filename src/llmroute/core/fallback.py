"""Stage 4 execution and Stage 5 capability-aware fallback controller."""

import json
from collections.abc import Callable
from enum import StrEnum
from typing import Any

import jsonschema
from pydantic import BaseModel, ConfigDict, Field

from llmroute.core.policy import PolicyCatalog
from llmroute.core.registry import ModelRegistry
from llmroute.core.router import RouterEngine
from llmroute.providers.base import (
    ChatMessage,
    ProviderAdapter,
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
    ProviderResponse,
    redact_secrets,
)
from llmroute.schemas.policy import RouteConstraints, RoutingPolicy
from llmroute.schemas.routing import RoutingDecision, RoutingTrace


class FallbackErrorCategory(StrEnum):
    """Error categories driving Stage 5 fallback decisions."""

    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    AUTH_ERROR = "auth_error"
    CONTEXT_OVERFLOW = "context_overflow"
    UNAVAILABLE = "unavailable"
    OUTPUT_VALIDATION = "output_validation"
    UNKNOWN = "unknown"


class AttemptRecord(BaseModel):
    """Structured record of a single provider execution attempt."""

    model_config = ConfigDict(extra="forbid")

    attempt_number: int = Field(ge=1)
    deployment_id: str
    model_id: str
    provider: str
    succeeded: bool
    latency_ms: float = Field(default=0.0, ge=0.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    reported_cost_usd: float | None = Field(default=None, ge=0.0)
    error_category: FallbackErrorCategory | None = None
    error_message: str | None = None


class ExecutionResult(BaseModel):
    """Outcome of Stage 4/5 routed inference execution including fallback history."""

    model_config = ConfigDict(extra="forbid")

    response: ProviderResponse
    decision: RoutingDecision
    trace: RoutingTrace
    attempts: list[AttemptRecord] = Field(default_factory=list)
    fallback_triggered: bool = False
    total_estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    total_reported_cost_usd: float | None = Field(default=None, ge=0.0)


class FallbackExhaustedError(RuntimeError):
    """Structured error raised when all attempts or eligible candidates are exhausted."""

    def __init__(
        self,
        message: str,
        *,
        attempts: list[AttemptRecord],
        trace: RoutingTrace,
    ) -> None:
        super().__init__(redact_secrets(message))
        self.attempts = attempts
        self.trace = trace


def classify_provider_error(exc: ProviderError) -> FallbackErrorCategory:
    """Map normalized ProviderErrorCode to a Stage 5 fallback error category."""
    mapping = {
        ProviderErrorCode.RATE_LIMIT: FallbackErrorCategory.RATE_LIMIT,
        ProviderErrorCode.TIMEOUT: FallbackErrorCategory.TIMEOUT,
        ProviderErrorCode.AUTH_ERROR: FallbackErrorCategory.AUTH_ERROR,
        ProviderErrorCode.CONTEXT_OVERFLOW: FallbackErrorCategory.CONTEXT_OVERFLOW,
        ProviderErrorCode.UNAVAILABLE: FallbackErrorCategory.UNAVAILABLE,
        ProviderErrorCode.INVALID_RESPONSE: FallbackErrorCategory.OUTPUT_VALIDATION,
        ProviderErrorCode.UNKNOWN: FallbackErrorCategory.UNKNOWN,
    }
    return mapping.get(exc.code, FallbackErrorCategory.UNKNOWN)


def validate_response_format(
    response: ProviderResponse,
    response_format: dict[str, Any] | None,
) -> str | None:
    """Validate structured JSON/JSON Schema output when requested; return error or None."""
    if not response_format:
        return None

    fmt_type = str(response_format.get("type", "")).lower()
    if fmt_type not in {"json_object", "json_schema"}:
        return None

    try:
        parsed = json.loads(response.content.strip())
    except json.JSONDecodeError as exc:
        return f"Model returned invalid JSON for response_format={fmt_type}: {exc.msg}"

    if fmt_type == "json_schema":
        schema_wrapper = response_format.get("json_schema")
        schema = (
            schema_wrapper.get("schema")
            if isinstance(schema_wrapper, dict)
            else response_format.get("schema")
        )
        if isinstance(schema, dict):
            try:
                jsonschema.validate(instance=parsed, schema=schema)
            except jsonschema.ValidationError as exc:
                return f"Model output failed JSON Schema validation: {exc.message}"
    return None


def _initial_budget(policy: RoutingPolicy, constraints: RouteConstraints) -> float | None:
    limits = [
        val
        for val in (policy.estimated_request_budget_usd, constraints.remaining_budget_usd)
        if val is not None
    ]
    return min(limits) if limits else None


class FallbackExecutor:
    """Executes routed inference with capability-preserving fallback and budget tracking."""

    def __init__(
        self,
        registry: ModelRegistry,
        policies: PolicyCatalog,
        adapter: ProviderAdapter,
        *,
        adapter_resolver: Callable[[str], ProviderAdapter] | None = None,
    ) -> None:
        self._registry = registry
        self._policies = policies
        self._adapter = adapter
        self._adapter_resolver = adapter_resolver
        self._router = RouterEngine(registry, policies)

    async def execute(
        self,
        policy_name: str,
        messages: list[ChatMessage],
        *,
        constraints: RouteConstraints | None = None,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ExecutionResult:
        """Select and execute a model, falling back safely across eligible candidates."""
        policy = self._policies.get_policy(policy_name)
        base_constraints = constraints or RouteConstraints()
        remaining_budget = _initial_budget(policy, base_constraints)
        attempted_ids: set[str] = set()
        attempts: list[AttemptRecord] = []
        total_estimated_cost = 0.0
        reported_costs: list[float] = []
        latest_trace: RoutingTrace | None = None

        for attempt_num in range(1, policy.max_attempts + 1):
            round_constraints = base_constraints.model_copy(
                update={
                    "excluded_deployment_ids": (
                        base_constraints.excluded_deployment_ids | attempted_ids
                    ),
                    "remaining_budget_usd": remaining_budget,
                }
            )
            decision = self._router.preview_route(policy_name, round_constraints)
            latest_trace = decision.trace

            if decision.selected_deployment_id is None:
                break

            dep_id = decision.selected_deployment_id
            attempted_ids.add(dep_id)
            deployment = self._registry.get_deployment(dep_id)
            candidate_est_cost = decision.ranked_candidates[0].evidence.estimated_cost_usd

            req = ProviderRequest(
                deployment_id=deployment.deployment_id,
                model_id=deployment.model_id,
                provider=deployment.provider,
                messages=messages,
                response_format=response_format,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=policy.timeout_seconds,
                api_key=self._registry.resolve_api_key(deployment.deployment_id),
                api_base=self._registry.resolve_api_base(deployment.deployment_id),
                pricing_input_per_1m=deployment.pricing.input_per_1m_tokens_usd,
                pricing_output_per_1m=deployment.pricing.output_per_1m_tokens_usd,
            )

            active_adapter = (
                self._adapter_resolver(deployment.provider)
                if self._adapter_resolver is not None
                else self._adapter
            )

            try:
                response = await active_adapter.generate(req)
            except ProviderError as exc:
                category = classify_provider_error(exc)
                # Conservative pre-attempt deduction for ambiguous failed calls when budget is set.
                if remaining_budget is not None:
                    remaining_budget = max(0.0, remaining_budget - candidate_est_cost)
                attempts.append(
                    AttemptRecord(
                        attempt_number=attempt_num,
                        deployment_id=deployment.deployment_id,
                        model_id=deployment.model_id,
                        provider=deployment.provider,
                        succeeded=False,
                        estimated_cost_usd=0.0,
                        error_category=category,
                        error_message=redact_secrets(exc.message),
                    )
                )
                continue

            total_estimated_cost += response.estimated_cost_usd
            if response.reported_cost_usd is not None:
                reported_costs.append(response.reported_cost_usd)

            incurred = (
                response.reported_cost_usd
                if response.reported_cost_usd is not None
                else response.estimated_cost_usd
            )
            if remaining_budget is not None:
                remaining_budget = max(0.0, remaining_budget - incurred)

            validation_err = validate_response_format(response, response_format)
            if validation_err is not None:
                attempts.append(
                    AttemptRecord(
                        attempt_number=attempt_num,
                        deployment_id=deployment.deployment_id,
                        model_id=deployment.model_id,
                        provider=deployment.provider,
                        succeeded=False,
                        latency_ms=response.latency_ms,
                        estimated_cost_usd=response.estimated_cost_usd,
                        reported_cost_usd=response.reported_cost_usd,
                        error_category=FallbackErrorCategory.OUTPUT_VALIDATION,
                        error_message=validation_err,
                    )
                )
                continue

            attempts.append(
                AttemptRecord(
                    attempt_number=attempt_num,
                    deployment_id=deployment.deployment_id,
                    model_id=deployment.model_id,
                    provider=deployment.provider,
                    succeeded=True,
                    latency_ms=response.latency_ms,
                    estimated_cost_usd=response.estimated_cost_usd,
                    reported_cost_usd=response.reported_cost_usd,
                )
            )
            enriched_trace = decision.trace.model_copy(
                update={
                    "supporting_evidence": {
                        **decision.trace.supporting_evidence,
                        "attempts": [a.model_dump(mode="json") for a in attempts],
                        "fallback_triggered": attempt_num > 1,
                    }
                }
            )
            return ExecutionResult(
                response=response,
                decision=decision.model_copy(update={"trace": enriched_trace}),
                trace=enriched_trace,
                attempts=attempts,
                fallback_triggered=attempt_num > 1,
                total_estimated_cost_usd=total_estimated_cost,
                total_reported_cost_usd=sum(reported_costs) if reported_costs else None,
            )

        assert latest_trace is not None
        raise FallbackExhaustedError(
            f"All fallback attempts exhausted for policy {policy_name!r} "
            f"after {len(attempts)} attempt(s).",
            attempts=attempts,
            trace=latest_trace,
        )
