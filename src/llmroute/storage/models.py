"""SQLAlchemy ORM models for benchmark history, probe results, and routing traces."""

from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for LLMRoute SQLAlchemy models."""


class BenchmarkRunRecord(Base):
    """Persisted benchmark run summary and full JSON report metadata."""

    __tablename__ = "benchmark_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    suite_id: Mapped[str] = mapped_column(String(128), index=True)
    dataset_version: Mapped[str] = mapped_column(String(64), default="1.0.0")
    model_id: Mapped[str] = mapped_column(String(128), index=True)
    deployment_id: Mapped[str] = mapped_column(String(128), index=True)
    provider: Mapped[str] = mapped_column(String(64))
    result_mode: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(32), default="completed", index=True)
    overall_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    reliability_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    median_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    p95_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    total_reported_cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    sample_size: Mapped[int] = mapped_column(Integer, default=0)
    repetitions: Mapped[int] = mapped_column(Integer, default=1)
    timeout_seconds: Mapped[float] = mapped_column(Float, default=30.0)
    report_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        index=True,
    )

    probes: Mapped[list["BenchmarkProbeRecord"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
    )


class BenchmarkProbeRecord(Base):
    """Persisted per-case repetition evaluation outcome for a benchmark run."""

    __tablename__ = "benchmark_probes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("benchmark_runs.run_id", ondelete="CASCADE"),
        index=True,
    )
    case_id: Mapped[str] = mapped_column(String(128))
    repetition: Mapped[int] = mapped_column(Integer)
    capability: Mapped[str] = mapped_column(String(64))
    passed: Mapped[bool] = mapped_column(Boolean)
    score: Mapped[float] = mapped_column(Float)
    evaluation_method: Mapped[str] = mapped_column(String(64))
    reason: Mapped[str] = mapped_column(Text)
    latency_ms: Mapped[float] = mapped_column(Float)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    reported_cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    cost_source: Mapped[str] = mapped_column(String(32))
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)

    run: Mapped[BenchmarkRunRecord] = relationship(back_populates="probes")


class RoutingTraceRecord(Base):
    """Persisted privacy-preserving routing explanation trace."""

    __tablename__ = "routing_traces"

    trace_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    policy_name: Mapped[str] = mapped_column(String(128), index=True)
    strategy: Mapped[str] = mapped_column(String(64))
    selected_deployment_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    selected_model_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    selected_provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    selection_reason: Mapped[str] = mapped_column(Text)
    trace_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        index=True,
    )
