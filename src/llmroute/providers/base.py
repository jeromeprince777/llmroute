"""Unified asynchronous provider protocol, DTOs, and redacted error taxonomy."""

import re
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), "[REDACTED]"),
    (
        re.compile(r"(api[_-]?key\s*[=:]\s*['\"]?)[A-Za-z0-9._\-]+(['\"]?)", re.IGNORECASE),
        r"\1[REDACTED]\2",
    ),
)


def redact_secrets(text: str) -> str:
    """Redact common API key, bearer token, and authorization header patterns from text."""
    redacted = text
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


class ProviderErrorCode(StrEnum):
    """Normalized provider failure taxonomy."""

    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    AUTH_ERROR = "auth_error"
    CONTEXT_OVERFLOW = "context_overflow"
    INVALID_RESPONSE = "invalid_response"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"


class ProviderError(Exception):
    """Normalized, secret-redacted error raised by provider adapters."""

    def __init__(
        self,
        code: ProviderErrorCode,
        message: str,
        *,
        retryable: bool = False,
        deployment_id: str | None = None,
        status_code: int | None = None,
    ) -> None:
        clean_message = redact_secrets(message)
        super().__init__(clean_message)
        self.code = code
        self.message = clean_message
        self.retryable = retryable
        self.deployment_id = deployment_id
        self.status_code = status_code


class CostSource(StrEnum):
    """Provenance of reported or estimated inference cost."""

    REPORTED = "reported"
    ESTIMATED = "estimated"
    SIMULATED = "simulated"


class ChatMessage(BaseModel):
    """Normalized chat message passed to providers."""

    model_config = ConfigDict(extra="forbid")

    role: str = Field(min_length=1)
    content: str


class ToolCall(BaseModel):
    """Normalized function/tool call returned by a model."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default="call_0")
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(BaseModel):
    """Token counts reported or estimated for an inference attempt."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        """Return total input + output tokens."""
        return self.input_tokens + self.output_tokens


class ProviderRequest(BaseModel):
    """Normalized provider invocation request."""

    model_config = ConfigDict(extra="forbid")

    deployment_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    api_key: str | None = Field(default=None, repr=False)
    api_base: str | None = None
    pricing_input_per_1m: float = Field(default=0.0, ge=0.0)
    pricing_output_per_1m: float = Field(default=0.0, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def estimate_cost_usd(self, usage: TokenUsage) -> float:
        """Estimate request cost from token usage and configured per-1M pricing."""
        return (usage.input_tokens / 1_000_000) * self.pricing_input_per_1m + (
            usage.output_tokens / 1_000_000
        ) * self.pricing_output_per_1m


class ProviderResponse(BaseModel):
    """Normalized provider response with latency, usage, and cost provenance."""

    model_config = ConfigDict(extra="forbid")

    deployment_id: str
    model_id: str
    provider: str
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(ge=0.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    reported_cost_usd: float | None = Field(default=None, ge=0.0)
    cost_source: CostSource
    finish_reason: str | None = None


@runtime_checkable
class ProviderAdapter(Protocol):
    """Asynchronous protocol implemented by all LLMRoute provider adapters."""

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        """Execute a chat completion request and return a normalized response."""
        ...
