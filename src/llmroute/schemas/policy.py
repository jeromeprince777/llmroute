"""Pydantic schemas for deterministic routing policies and request constraints."""

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RankingStrategy(StrEnum):
    """Supported deterministic ranking strategies."""

    LOWEST_COST = "lowest_cost"
    LOWEST_LATENCY = "lowest_latency"
    HIGHEST_QUALITY = "highest_quality"
    BALANCED = "balanced"


class PolicyWeights(BaseModel):
    """Configurable metric weights for the balanced ranking strategy."""

    model_config = ConfigDict(extra="forbid")

    quality: float = Field(default=0.40, ge=0.0)
    cost: float = Field(default=0.30, ge=0.0)
    latency: float = Field(default=0.20, ge=0.0)
    reliability: float = Field(default=0.10, ge=0.0)

    @model_validator(mode="after")
    def _validate_nonzero_sum(self) -> "PolicyWeights":
        total = self.quality + self.cost + self.latency + self.reliability
        if total <= 0.0:
            raise ValueError("Policy weights must sum to a positive value.")
        return self


class RoutingPolicy(BaseModel):
    """Declarative routing policy governing capability, quality, budget, and ranking rules."""

    model_config = ConfigDict(extra="forbid")

    required_capabilities: list[str] = Field(default_factory=list)
    minimum_quality: float | None = Field(default=None, ge=0.0, le=1.0)
    minimum_reliability: float | None = Field(default=None, ge=0.0, le=1.0)
    estimated_request_budget_usd: float | None = Field(default=None, ge=0.0)
    benchmark_max_age_hours: float | None = Field(default=None, gt=0.0)
    minimum_benchmark_samples: int = Field(default=0, ge=0)
    strategy: RankingStrategy = RankingStrategy.BALANCED
    weights: PolicyWeights = Field(default_factory=PolicyWeights)
    max_attempts: int = Field(default=3, ge=1)
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    allow_unverified_models: bool = False
    allowed_providers: list[str] | None = None
    blocked_providers: list[str] = Field(default_factory=list)
    allowed_data_residencies: list[str] | None = None
    benchmark_suite: str | None = None


class PolicyConfigDocument(BaseModel):
    """Top-level schema for the policies section of a YAML config file."""

    model_config = ConfigDict(extra="ignore")

    policies: dict[str, RoutingPolicy] = Field(default_factory=dict)


class RouteConstraints(BaseModel):
    """Per-request runtime constraints evaluated alongside a RoutingPolicy."""

    model_config = ConfigDict(extra="forbid")

    estimated_input_tokens: int = Field(default=256, ge=0)
    expected_output_tokens: int = Field(default=256, ge=0)
    extra_required_capabilities: list[str] = Field(default_factory=list)
    remaining_budget_usd: float | None = Field(default=None, ge=0.0)
    excluded_deployment_ids: set[str] = Field(default_factory=set)
    allowed_providers: list[str] | None = None
    now: datetime = Field(default_factory=lambda: datetime.now(UTC))
