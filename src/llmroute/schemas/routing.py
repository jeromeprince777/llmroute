"""Pydantic schemas for Stage 3 ranking results and explainable routing traces."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from llmroute.core.filters import RejectionReason
from llmroute.schemas.policy import RankingStrategy
from llmroute.schemas.registry import CapabilityStatus


class NormalizedMetrics(BaseModel):
    """Normalized [0.0, 1.0] metric components used during ranking."""

    model_config = ConfigDict(extra="forbid")

    quality: float = Field(ge=0.0, le=1.0)
    cost: float = Field(ge=0.0, le=1.0)
    latency: float = Field(ge=0.0, le=1.0)
    reliability: float = Field(ge=0.0, le=1.0)


class CandidateEvidence(BaseModel):
    """Supporting empirical benchmark evidence for a ranked deployment."""

    model_config = ConfigDict(extra="forbid")

    benchmark_suite: str
    quality_score: float | None = Field(default=None, ge=0.0, le=1.0)
    reliability_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    sample_size: int = Field(default=0, ge=0)
    median_latency_ms: float | None = Field(default=None, ge=0.0)
    estimated_cost_usd: float = Field(ge=0.0)
    last_verified_at: datetime | None = None
    verified_capabilities: dict[str, CapabilityStatus] = Field(default_factory=dict)


class RankedCandidate(BaseModel):
    """Eligible candidate scored and ordered by the ranking engine."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    deployment_id: str
    model_id: str
    provider: str
    score: float = Field(ge=0.0)
    normalized_metrics: NormalizedMetrics
    evidence: CandidateEvidence


class RoutingTrace(BaseModel):
    """Inspectable explanation record of candidate filtering, scoring, and selection."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    timestamp: datetime
    policy_name: str
    strategy: RankingStrategy
    selected_deployment_id: str | None = None
    selected_model_id: str | None = None
    selected_provider: str | None = None
    selection_reason: str
    ranked_candidates: list[RankedCandidate] = Field(default_factory=list)
    rejected_candidates: list[RejectionReason] = Field(default_factory=list)
    supporting_evidence: dict[str, Any] = Field(default_factory=dict)


class RoutingDecision(BaseModel):
    """Output of RouterEngine.preview_route containing the winner and full trace."""

    model_config = ConfigDict(extra="forbid")

    selected_deployment_id: str | None = None
    ranked_candidates: list[RankedCandidate] = Field(default_factory=list)
    trace: RoutingTrace
