"""Deterministic offline mock provider adapter for tests, benchmarks, and demos."""

from collections import deque
from dataclasses import dataclass, field

from llmroute.providers.base import (
    CostSource,
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
    ProviderResponse,
    TokenUsage,
    ToolCall,
)


@dataclass(slots=True)
class MockScenario:
    """Deterministic response or failure fixture for a mock deployment."""

    content: str = '{"status": "ok"}'
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 120
    output_tokens: int = 45
    simulated_latency_ms: float = 25.0
    finish_reason: str = "stop"
    error_code: ProviderErrorCode | None = None
    error_message: str = "Simulated provider failure"
    retryable: bool = False
    status_code: int | None = None


class MockProviderAdapter:
    """Offline provider adapter returning deterministic scenario outputs."""

    def __init__(
        self,
        scenarios: dict[str, MockScenario | list[MockScenario]] | None = None,
        *,
        default_scenario: MockScenario | None = None,
    ) -> None:
        self._queues: dict[str, deque[MockScenario]] = {}
        self._sticky: dict[str, MockScenario] = {}
        self._default = default_scenario or MockScenario()
        self.call_history: list[str] = []

        if scenarios:
            for deployment_id, spec in scenarios.items():
                if isinstance(spec, list):
                    if not spec:
                        raise ValueError(f"Scenario list for {deployment_id!r} must not be empty.")
                    self._queues[deployment_id] = deque(spec)
                else:
                    self._sticky[deployment_id] = spec

    def register_scenario(
        self, deployment_id: str, scenario: MockScenario | list[MockScenario]
    ) -> None:
        """Register or replace deterministic scenarios for a deployment."""
        if isinstance(scenario, list):
            if not scenario:
                raise ValueError(f"Scenario list for {deployment_id!r} must not be empty.")
            self._queues[deployment_id] = deque(scenario)
            self._sticky.pop(deployment_id, None)
        else:
            self._sticky[deployment_id] = scenario
            self._queues.pop(deployment_id, None)

    def _next_scenario(self, deployment_id: str) -> MockScenario:
        if deployment_id in self._queues:
            queue = self._queues[deployment_id]
            return queue.popleft() if len(queue) > 1 else queue[0]
        return self._sticky.get(deployment_id, self._default)

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        """Execute a deterministic mock inference without external network calls."""
        self.call_history.append(request.deployment_id)
        scenario = self._next_scenario(request.deployment_id)

        if scenario.error_code is not None:
            raise ProviderError(
                code=scenario.error_code,
                message=scenario.error_message,
                retryable=scenario.retryable,
                deployment_id=request.deployment_id,
                status_code=scenario.status_code,
            )

        usage = TokenUsage(
            input_tokens=scenario.input_tokens,
            output_tokens=scenario.output_tokens,
        )
        estimated_cost = request.estimate_cost_usd(usage)

        return ProviderResponse(
            deployment_id=request.deployment_id,
            model_id=request.model_id,
            provider=request.provider,
            content=scenario.content,
            tool_calls=list(scenario.tool_calls),
            usage=usage,
            latency_ms=scenario.simulated_latency_ms,
            estimated_cost_usd=estimated_cost,
            reported_cost_usd=None,
            cost_source=CostSource.SIMULATED,
            finish_reason=scenario.finish_reason,
        )
