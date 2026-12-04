"""Versioned API route handlers for LLMRoute."""

import time
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse

from llmroute import __version__
from llmroute.benchmarks import (
    BenchmarkAuthorizationError,
    BenchmarkRunner,
    apply_benchmark_to_registry,
    load_benchmark_suite,
)
from llmroute.core.fallback import FallbackExecutor, FallbackExhaustedError
from llmroute.core.policy import PolicyError
from llmroute.core.registry import RegistryError
from llmroute.core.router import RouterEngine
from llmroute.providers import redact_secrets
from llmroute.schemas.api import (
    BenchmarkRunStartRequest,
    BenchmarkRunStartResponse,
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionUsage,
    HealthResponse,
    LLMRouteMetadata,
    ModelSummaryResponse,
    ReadyResponse,
    RoutePreviewRequest,
    RoutePreviewResponse,
)
from llmroute.schemas.policy import RouteConstraints

if TYPE_CHECKING:
    from llmroute.api.app import GatewayState

router = APIRouter()


def _get_state(request: Request) -> "GatewayState":
    return request.app.state.gateway


StateDep = Annotated["GatewayState", Depends(_get_state)]


def _require_auth(
    request: Request,
    authorization: str | None = Header(default=None),
) -> None:
    from llmroute.api.app import verify_api_key

    verify_api_key(request, authorization)


def _estimate_input_tokens(messages: list[Any]) -> int:
    total_chars = sum(len(msg.content) for msg in messages)
    return max(16, total_chars // 4)


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health() -> HealthResponse:
    """Service liveness probe."""
    return HealthResponse(status="ok", version=__version__)


@router.get("/ready", response_model=ReadyResponse, tags=["System"])
async def ready(state: StateDep) -> ReadyResponse:
    """Service readiness probe confirming registry and storage availability."""
    _ = state.storage.list_benchmark_runs(limit=1)
    return ReadyResponse(
        status="ready",
        models_count=len(state.registry.list_deployments()),
        policies_count=len(state.policies.list_policies()),
    )


@router.get("/metrics", tags=["System"])
async def metrics(state: StateDep) -> dict[str, Any]:
    """Operational gateway metrics snapshot."""
    return state.metrics.snapshot()


@router.get(
    "/v1/models",
    response_model=list[ModelSummaryResponse],
    dependencies=[Depends(_require_auth)],
    tags=["Routing"],
)
async def list_models(
    state: StateDep,
) -> list[ModelSummaryResponse]:
    """List configured model deployments and their declared vs. verified capabilities."""
    summaries: list[ModelSummaryResponse] = []
    for dep in state.registry.list_deployments():
        summaries.append(
            ModelSummaryResponse(
                deployment_id=dep.deployment_id,
                model_id=dep.model_id,
                provider=dep.provider,
                context_window=dep.context_window,
                max_output_tokens=dep.max_output_tokens,
                enabled=dep.enabled,
                input_per_1m_tokens_usd=dep.pricing.input_per_1m_tokens_usd,
                output_per_1m_tokens_usd=dep.pricing.output_per_1m_tokens_usd,
                declared_capabilities={k: v.value for k, v in dep.declared_capabilities.items()},
                verified_capabilities={k: v.value for k, v in dep.verified_capabilities.items()},
                benchmark_scores=dict(dep.benchmark_scores),
            )
        )
    return summaries


@router.post(
    "/v1/route",
    response_model=RoutePreviewResponse,
    dependencies=[Depends(_require_auth)],
    tags=["Routing"],
)
async def preview_route(
    body: RoutePreviewRequest,
    state: StateDep,
) -> RoutePreviewResponse:
    """Dry-run routing policy evaluation returning selected deployment and full trace."""
    t0 = time.perf_counter()
    router_engine = RouterEngine(state.registry, state.policies)
    constraints = RouteConstraints(
        estimated_input_tokens=body.estimated_input_tokens,
        expected_output_tokens=body.expected_output_tokens,
        extra_required_capabilities=body.extra_required_capabilities,
        allowed_providers=body.allowed_providers,
        remaining_budget_usd=body.budget_usd,
    )
    try:
        decision = router_engine.preview_route(body.policy, constraints)
    except PolicyError as exc:
        state.metrics.errors_total += 1
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    overhead_ms = (time.perf_counter() - t0) * 1000.0
    state.metrics.route_previews_total += 1
    state.metrics.routing_overhead_ms_sum += overhead_ms
    state.metrics.routing_overhead_samples += 1
    state.storage.save_routing_trace(decision.trace.model_dump(mode="json"))

    return RoutePreviewResponse(
        selected_deployment_id=decision.selected_deployment_id,
        trace_id=decision.trace.trace_id,
        trace=decision.trace,
    )


def _resolve_policy_name(body: ChatCompletionRequest, state: "GatewayState") -> str:
    if body.policy:
        return body.policy
    if body.model.startswith("policy:"):
        return body.model.removeprefix("policy:")
    policies = state.policies.list_policies()
    if "structured_extraction" in policies:
        return "structured_extraction"
    if policies:
        return next(iter(policies))
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="No routing policy configured or specified.",
    )


@router.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    dependencies=[Depends(_require_auth)],
    tags=["Inference"],
)
async def chat_completions(
    body: ChatCompletionRequest,
    state: StateDep,
) -> JSONResponse:
    """Execute routed inference via an OpenAI-compatible request subset."""
    policy_name = _resolve_policy_name(body, state)
    constraints = RouteConstraints(
        estimated_input_tokens=_estimate_input_tokens(body.messages),
        expected_output_tokens=body.max_tokens or 256,
        extra_required_capabilities=body.required_capabilities,
        allowed_providers=body.allowed_providers,
        remaining_budget_usd=body.budget_usd,
    )

    executor = FallbackExecutor(
        state.registry,
        state.policies,
        state.mock_adapter,
        adapter_resolver=state.resolve_adapter,
    )

    t0 = time.perf_counter()
    try:
        async with state.concurrency_semaphore:
            result = await executor.execute(
                policy_name,
                body.messages,
                constraints=constraints,
                response_format=body.response_format,
                tools=body.tools,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
            )
    except PolicyError as exc:
        state.metrics.errors_total += 1
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except FallbackExhaustedError as exc:
        state.metrics.errors_total += 1
        state.storage.save_routing_trace(exc.trace.model_dump(mode="json"))
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": redact_secrets(str(exc)),
                "trace_id": exc.trace.trace_id,
                "attempts": [a.model_dump(mode="json") for a in exc.attempts],
            },
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    state.metrics.completions_total += 1
    if result.fallback_triggered:
        state.metrics.fallbacks_total += 1
    state.metrics.routing_overhead_ms_sum += max(0.0, elapsed_ms - result.response.latency_ms)
    state.metrics.routing_overhead_samples += 1
    state.storage.save_routing_trace(result.trace.model_dump(mode="json"))

    msg_payload: dict[str, Any] = {
        "role": "assistant",
        "content": result.response.content,
    }
    if result.response.tool_calls:
        msg_payload["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in result.response.tool_calls
        ]

    payload = ChatCompletionResponse(
        id=f"chatcmpl-{result.trace.trace_id}",
        created=int(datetime.now(UTC).timestamp()),
        model=result.response.model_id,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=msg_payload,
                finish_reason=result.response.finish_reason or "stop",
            )
        ],
        usage=ChatCompletionUsage(
            prompt_tokens=result.response.usage.input_tokens,
            completion_tokens=result.response.usage.output_tokens,
            total_tokens=result.response.usage.total_tokens,
        ),
        x_llmroute=LLMRouteMetadata(
            trace_id=result.trace.trace_id,
            policy_name=policy_name,
            deployment_id=result.response.deployment_id,
            provider=result.response.provider,
            fallback_triggered=result.fallback_triggered,
            estimated_cost_usd=result.total_estimated_cost_usd,
            reported_cost_usd=result.total_reported_cost_usd,
            selection_reason=result.trace.selection_reason,
        ),
    )
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content=payload.model_dump(mode="json"),
        headers={"X-LLMRoute-Trace-Id": result.trace.trace_id},
    )


async def _run_benchmark_job(
    *,
    run_id: str,
    suite_id: str,
    deployment_id: str,
    repetitions: int,
    timeout_seconds: float,
    authorize_live: bool,
    authorize_paid: bool,
    state: "GatewayState",
) -> None:
    try:
        suite = load_benchmark_suite(suite_id)
        deployment = state.registry.get_deployment(deployment_id)
        adapter = state.resolve_adapter(deployment.provider)
        runner = BenchmarkRunner(adapter)
        report = await runner.run_suite(
            deployment,
            suite,
            repetitions=repetitions,
            timeout_seconds=timeout_seconds,
            authorize_live=authorize_live,
            authorize_paid=authorize_paid,
            api_key=state.registry.resolve_api_key(deployment_id),
            api_base=state.registry.resolve_api_base(deployment_id),
        )
        # Preserve the pre-assigned run_id returned to the API caller.
        report = report.model_copy(
            update={"metadata": report.metadata.model_copy(update={"run_id": run_id})}
        )
        apply_benchmark_to_registry(state.registry, report)
        state.storage.save_benchmark_run(report, status="completed")
    except Exception as exc:
        state.metrics.errors_total += 1
        state.storage.mark_benchmark_failed(run_id, redact_secrets(str(exc)))


@router.get(
    "/api/v1/benchmarks",
    dependencies=[Depends(_require_auth)],
    tags=["Benchmarks"],
)
async def list_benchmarks(
    state: StateDep,
    suite_id: str | None = None,
    deployment_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """List persisted benchmark run summaries."""
    return state.storage.list_benchmark_runs(
        suite_id=suite_id,
        deployment_id=deployment_id,
        limit=min(max(limit, 1), 200),
        offset=max(offset, 0),
    )


@router.post(
    "/api/v1/benchmarks",
    response_model=BenchmarkRunStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(_require_auth)],
    tags=["Benchmarks"],
)
async def start_benchmark(
    body: BenchmarkRunStartRequest,
    background_tasks: BackgroundTasks,
    state: StateDep,
) -> BenchmarkRunStartResponse:
    """Start an authorized capability benchmark run asynchronously and return its run ID."""
    try:
        suite = load_benchmark_suite(body.suite_id)
        deployment = state.registry.get_deployment(body.deployment_id)
    except (FileNotFoundError, RegistryError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    is_paid = deployment.provider != "mock" and (
        deployment.pricing.input_per_1m_tokens_usd > 0.0
        or deployment.pricing.output_per_1m_tokens_usd > 0.0
        or deployment.api_key_env is not None
    )
    if deployment.provider != "mock" and not body.authorize_live:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Live benchmarks require authorize_live=true.",
        )
    if is_paid and not (body.authorize_paid or state.settings.allow_paid_benchmarks):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Paid provider benchmarks require explicit authorization.",
        )

    _ = BenchmarkAuthorizationError
    run_id = uuid.uuid4().hex[:12]
    state.storage.create_pending_benchmark_run(
        run_id=run_id,
        suite_id=suite.suite_id,
        deployment_id=deployment.deployment_id,
        model_id=deployment.model_id,
        provider=deployment.provider,
        result_mode="simulated" if deployment.provider == "mock" else "live",
        repetitions=body.repetitions,
        timeout_seconds=body.timeout_seconds,
    )
    state.metrics.benchmarks_started_total += 1
    background_tasks.add_task(
        _run_benchmark_job,
        run_id=run_id,
        suite_id=body.suite_id,
        deployment_id=body.deployment_id,
        repetitions=body.repetitions,
        timeout_seconds=body.timeout_seconds,
        authorize_live=body.authorize_live,
        authorize_paid=body.authorize_paid or state.settings.allow_paid_benchmarks,
        state=state,
    )
    return BenchmarkRunStartResponse(
        run_id=run_id,
        status="running",
        status_url=f"/api/v1/benchmarks/{run_id}",
    )


@router.get(
    "/api/v1/benchmarks/{run_id}",
    dependencies=[Depends(_require_auth)],
    tags=["Benchmarks"],
)
async def get_benchmark(
    run_id: str,
    state: StateDep,
) -> dict[str, Any]:
    """Retrieve benchmark execution status and results by run ID."""
    record = state.storage.get_benchmark_run(run_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run {run_id!r} not found.",
        )
    return record


@router.get(
    "/api/v1/traces/{trace_id}",
    dependencies=[Depends(_require_auth)],
    tags=["Routing"],
)
async def get_trace(
    trace_id: str,
    state: StateDep,
) -> dict[str, Any]:
    """Retrieve a persisted routing explanation trace by ID."""
    trace = state.storage.get_routing_trace(trace_id)
    if trace is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Routing trace {trace_id!r} not found.",
        )
    return trace
