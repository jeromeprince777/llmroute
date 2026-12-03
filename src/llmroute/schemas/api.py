"""Pydantic request and response schemas for the LLMRoute FastAPI gateway."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llmroute.providers.base import ChatMessage
from llmroute.schemas.routing import RoutingTrace


class HealthResponse(BaseModel):
    """Service liveness response."""

    status: str
    version: str


class ReadyResponse(BaseModel):
    """Service readiness response."""

    status: str
    models_count: int
    policies_count: int


class ModelSummaryResponse(BaseModel):
    """Sanitized public model deployment view (never exposes secrets)."""

    deployment_id: str
    model_id: str
    provider: str
    context_window: int
    max_output_tokens: int
    enabled: bool
    input_per_1m_tokens_usd: float
    output_per_1m_tokens_usd: float
    declared_capabilities: dict[str, str]
    verified_capabilities: dict[str, str]
    benchmark_scores: dict[str, float]


class RoutePreviewRequest(BaseModel):
    """Request payload for dry-run routing preview (POST /v1/route)."""

    model_config = ConfigDict(extra="forbid")

    policy: str = Field(min_length=1)
    estimated_input_tokens: int = Field(default=256, ge=0)
    expected_output_tokens: int = Field(default=256, ge=0)
    extra_required_capabilities: list[str] = Field(default_factory=list)
    allowed_providers: list[str] | None = None
    budget_usd: float | None = Field(default=None, ge=0.0)


class RoutePreviewResponse(BaseModel):
    """Response payload for dry-run routing preview."""

    selected_deployment_id: str | None
    trace_id: str
    trace: RoutingTrace


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completions subset with explicit SSRF & parameter guards."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(default="auto")
    policy: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    required_capabilities: list[str] = Field(default_factory=list)
    allowed_providers: list[str] | None = None
    budget_usd: float | None = Field(default=None, ge=0.0)
    stream: bool = False
    n: int = 1
    api_base: str | None = None
    base_url: str | None = None

    @model_validator(mode="after")
    def _validate_supported_subset_and_ssrf(self) -> "ChatCompletionRequest":
        if self.api_base is not None or self.base_url is not None:
            raise ValueError(
                "User-supplied provider base URLs (api_base/base_url) are rejected for SSRF safety."
            )
        if self.stream:
            raise ValueError(
                "Unsupported OpenAI parameter: stream=true is not supported in v0.1.0."
            )
        if self.n != 1:
            raise ValueError("Unsupported OpenAI parameter: only n=1 is supported in v0.1.0.")
        return self


class ChatCompletionChoice(BaseModel):
    """Single OpenAI-compatible completion choice."""

    index: int = 0
    message: dict[str, Any]
    finish_reason: str | None = "stop"


class ChatCompletionUsage(BaseModel):
    """OpenAI-compatible token usage summary."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class LLMRouteMetadata(BaseModel):
    """Explainability metadata attached to routed completion responses."""

    trace_id: str
    policy_name: str
    deployment_id: str
    provider: str
    fallback_triggered: bool
    estimated_cost_usd: float
    reported_cost_usd: float | None = None
    selection_reason: str


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response with LLMRoute trace metadata."""

    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: ChatCompletionUsage
    x_llmroute: LLMRouteMetadata


class BenchmarkRunStartRequest(BaseModel):
    """Request payload to start an authorized benchmark run."""

    model_config = ConfigDict(extra="forbid")

    suite_id: str = Field(min_length=1)
    deployment_id: str = Field(min_length=1)
    repetitions: int = Field(default=1, ge=1, le=20)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    authorize_live: bool = False
    authorize_paid: bool = False


class BenchmarkRunStartResponse(BaseModel):
    """Accepted response returned immediately when scheduling a benchmark run."""

    run_id: str
    status: str
    status_url: str
