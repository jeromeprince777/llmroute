"""Pydantic schemas for the LLMRoute model registry and capability profiles."""

import re
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,127}$")
_FORBIDDEN_SECRET_PREFIXES = ("sk-", "ghp_", "gho_", "AKIA", "AIza", "Bearer ")


class CapabilityStatus(StrEnum):
    """Explicit tri-state capability support representation."""

    VERIFIED = "verified"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


def _normalize_capability_status(value: Any) -> CapabilityStatus:
    if isinstance(value, CapabilityStatus):
        return value
    if value is True:
        return CapabilityStatus.VERIFIED
    if value is False:
        return CapabilityStatus.UNSUPPORTED
    if value is None:
        return CapabilityStatus.UNKNOWN
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "verified", "supported", "yes"}:
            return CapabilityStatus.VERIFIED
        if normalized in {"false", "unsupported", "no"}:
            return CapabilityStatus.UNSUPPORTED
        if normalized in {"unknown", "unverified", ""}:
            return CapabilityStatus.UNKNOWN
    raise ValueError(f"Invalid capability status value: {value!r}")


CapabilityMap = dict[str, Annotated[CapabilityStatus, Field()]]


class TokenPricing(BaseModel):
    """Per-1M-token USD pricing for a model deployment."""

    model_config = ConfigDict(extra="forbid")

    input_per_1m_tokens_usd: float = Field(ge=0.0)
    output_per_1m_tokens_usd: float = Field(ge=0.0)


class LatencyStats(BaseModel):
    """Observed or configured latency statistics in milliseconds."""

    model_config = ConfigDict(extra="forbid")

    median_ms: float | None = Field(default=None, ge=0.0)
    p95_ms: float | None = Field(default=None, ge=0.0)


class ReliabilityStats(BaseModel):
    """Observed reliability and sample count statistics."""

    model_config = ConfigDict(extra="forbid")

    success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    sample_size: int = Field(default=0, ge=0)


class ModelDeployment(BaseModel):
    """Configuration and evidence profile for a single deployable LLM endpoint."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    deployment_id: str = Field(min_length=1)
    api_key_env: str | None = Field(
        default=None,
        description="Environment variable name storing the provider API key.",
    )
    api_base_env: str | None = Field(
        default=None,
        description="Optional environment variable name storing a custom API base URL.",
    )
    context_window: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    pricing: TokenPricing
    declared_capabilities: dict[str, CapabilityStatus] = Field(default_factory=dict)
    verified_capabilities: dict[str, CapabilityStatus] = Field(default_factory=dict)
    benchmark_scores: dict[str, float] = Field(default_factory=dict)
    latency_stats: LatencyStats = Field(default_factory=LatencyStats)
    reliability_stats: ReliabilityStats = Field(default_factory=ReliabilityStats)
    last_verified_at: datetime | None = None
    enabled: bool = True
    data_residency: str | None = None
    tags: list[str] = Field(default_factory=list)

    @field_validator("api_key_env", "api_base_env")
    @classmethod
    def _validate_env_var_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if any(stripped.startswith(prefix) for prefix in _FORBIDDEN_SECRET_PREFIXES):
            raise ValueError(
                "Environment variable fields must contain variable names, not literal secrets."
            )
        if not _ENV_VAR_NAME_RE.match(stripped):
            raise ValueError(
                f"Invalid environment variable reference {value!r}; "
                "expected uppercase identifier like OPENAI_API_KEY."
            )
        return stripped

    @field_validator("declared_capabilities", "verified_capabilities", mode="before")
    @classmethod
    def _normalize_capabilities(cls, value: Any) -> dict[str, CapabilityStatus]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("Capabilities mapping must be a dictionary.")
        return {str(key): _normalize_capability_status(status) for key, status in value.items()}

    @field_validator("benchmark_scores")
    @classmethod
    def _validate_benchmark_scores(cls, value: dict[str, float]) -> dict[str, float]:
        for suite, score in value.items():
            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"Benchmark score for {suite!r} must be between 0.0 and 1.0, got {score}."
                )
        return value

    @model_validator(mode="after")
    def _validate_token_limits(self) -> "ModelDeployment":
        if self.max_output_tokens > self.context_window:
            raise ValueError(
                "max_output_tokens cannot exceed context_window "
                f"({self.max_output_tokens} > {self.context_window})."
            )
        return self

    def get_verified_status(self, capability: str) -> CapabilityStatus:
        """Return empirically verified status, defaulting explicitly to UNKNOWN."""
        return self.verified_capabilities.get(capability, CapabilityStatus.UNKNOWN)

    def get_declared_status(self, capability: str) -> CapabilityStatus:
        """Return provider-declared status, defaulting explicitly to UNKNOWN."""
        return self.declared_capabilities.get(capability, CapabilityStatus.UNKNOWN)

    def supports_capability(self, capability: str, *, require_verified: bool = True) -> bool:
        """Return whether a deployment satisfies a required capability.

        Unknown capabilities are never treated as supported. If empirical verification
        explicitly marked a capability as UNSUPPORTED, declared support cannot override it.
        """
        verified = self.get_verified_status(capability)
        if verified == CapabilityStatus.VERIFIED:
            return True
        if verified == CapabilityStatus.UNSUPPORTED or require_verified:
            return False
        return self.get_declared_status(capability) == CapabilityStatus.VERIFIED

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate request cost in USD from configured per-1M-token pricing."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts must be non-negative.")
        input_cost = (input_tokens / 1_000_000) * self.pricing.input_per_1m_tokens_usd
        output_cost = (output_tokens / 1_000_000) * self.pricing.output_per_1m_tokens_usd
        return input_cost + output_cost


class RegistryConfigDocument(BaseModel):
    """Top-level schema for the models section of a YAML registry file."""

    model_config = ConfigDict(extra="ignore")

    models: list[ModelDeployment] = Field(default_factory=list)
