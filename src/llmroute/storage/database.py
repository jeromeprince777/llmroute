"""Database engine factory and repository for benchmark runs and routing traces."""

import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Engine, create_engine, desc, event, select
from sqlalchemy.orm import Session, sessionmaker

from llmroute.benchmarks.runner import BenchmarkRunReport
from llmroute.storage.models import (
    Base,
    BenchmarkProbeRecord,
    BenchmarkRunRecord,
    RoutingTraceRecord,
)

_REDACTED_KEYS = frozenset({"prompt", "messages", "raw_response", "response_text", "api_key"})


def _sanitize_payload(data: Any) -> Any:
    """Recursively strip raw prompt/response/secret keys before persisting traces."""
    if isinstance(data, dict):
        return {
            key: _sanitize_payload(val)
            for key, val in data.items()
            if str(key).lower() not in _REDACTED_KEYS
        }
    if isinstance(data, list):
        return [_sanitize_payload(item) for item in data]
    return data


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy Engine with SQLite foreign-key and thread-safety configuration."""
    connect_args: dict[str, Any] = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    engine = create_engine(database_url, future=True, connect_args=connect_args)

    if database_url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def init_db(engine: Engine) -> None:
    """Create database tables from ORM metadata if they do not exist."""
    Base.metadata.create_all(bind=engine)


def _serialize_run(record: BenchmarkRunRecord, *, include_report: bool = True) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "run_id": record.run_id,
        "suite_id": record.suite_id,
        "dataset_version": record.dataset_version,
        "model_id": record.model_id,
        "deployment_id": record.deployment_id,
        "provider": record.provider,
        "result_mode": record.result_mode,
        "status": record.status,
        "overall_score": record.overall_score,
        "reliability_rate": record.reliability_rate,
        "median_latency_ms": record.median_latency_ms,
        "p95_latency_ms": record.p95_latency_ms,
        "total_estimated_cost_usd": record.total_estimated_cost_usd,
        "total_reported_cost_usd": record.total_reported_cost_usd,
        "sample_size": record.sample_size,
        "repetitions": record.repetitions,
        "timeout_seconds": record.timeout_seconds,
        "created_at": record.created_at.isoformat(),
    }
    if include_report:
        payload["report"] = json.loads(record.report_json)
    return payload


class StorageRepository:
    """Repository managing SQLite/SQLAlchemy persistence for benchmarks and traces."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    def _session(self) -> Session:
        return self._session_factory()

    def create_pending_benchmark_run(
        self,
        *,
        run_id: str,
        suite_id: str,
        deployment_id: str,
        model_id: str,
        provider: str,
        result_mode: str = "simulated",
        repetitions: int = 1,
        timeout_seconds: float = 30.0,
    ) -> dict[str, Any]:
        """Insert a pending benchmark job record prior to asynchronous execution."""
        record = BenchmarkRunRecord(
            run_id=run_id,
            suite_id=suite_id,
            dataset_version="pending",
            model_id=model_id,
            deployment_id=deployment_id,
            provider=provider,
            result_mode=result_mode,
            status="running",
            repetitions=repetitions,
            timeout_seconds=timeout_seconds,
            report_json="{}",
            created_at=datetime.now(UTC),
        )
        with self._session() as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            return _serialize_run(record, include_report=False)

    def save_benchmark_run(
        self,
        report: BenchmarkRunReport,
        *,
        status: str = "completed",
    ) -> dict[str, Any]:
        """Persist or update a completed BenchmarkRunReport and its probe rows."""
        meta = report.metadata
        report_json = report.model_dump_json()

        with self._session() as session:
            existing = session.get(BenchmarkRunRecord, meta.run_id)
            if existing is None:
                record = BenchmarkRunRecord(run_id=meta.run_id)
                session.add(record)
            else:
                record = existing
                record.probes.clear()

            record.suite_id = meta.suite_id
            record.dataset_version = meta.dataset_version
            record.model_id = meta.model_id
            record.deployment_id = meta.deployment_id
            record.provider = meta.provider
            record.result_mode = meta.result_mode.value
            record.status = status
            record.overall_score = report.overall_score
            record.reliability_rate = report.reliability_rate
            record.median_latency_ms = report.median_latency_ms
            record.p95_latency_ms = report.p95_latency_ms
            record.total_estimated_cost_usd = report.total_estimated_cost_usd
            record.total_reported_cost_usd = report.total_reported_cost_usd
            record.sample_size = meta.sample_size
            record.repetitions = meta.repetitions
            record.timeout_seconds = meta.timeout_seconds
            record.report_json = report_json
            record.created_at = meta.timestamp

            for item in report.results:
                record.probes.append(
                    BenchmarkProbeRecord(
                        case_id=item.case_id,
                        repetition=item.repetition,
                        capability=item.capability,
                        passed=item.passed,
                        score=item.score,
                        evaluation_method=item.evaluation_method,
                        reason=item.reason,
                        latency_ms=item.latency_ms,
                        estimated_cost_usd=item.estimated_cost_usd,
                        reported_cost_usd=item.reported_cost_usd,
                        cost_source=item.cost_source.value,
                        error_code=item.error_code,
                    )
                )

            session.commit()
            session.refresh(record)
            return _serialize_run(record, include_report=True)

    def mark_benchmark_failed(self, run_id: str, reason: str) -> None:
        """Mark an asynchronous benchmark run as failed with a redacted error message."""
        with self._session() as session:
            record = session.get(BenchmarkRunRecord, run_id)
            if record is not None:
                record.status = "failed"
                record.report_json = json.dumps({"error": reason})
                session.commit()

    def get_benchmark_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch a persisted benchmark run by ID."""
        with self._session() as session:
            record = session.get(BenchmarkRunRecord, run_id)
            if record is None:
                return None
            return _serialize_run(record, include_report=True)

    def list_benchmark_runs(
        self,
        *,
        suite_id: str | None = None,
        deployment_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List persisted benchmark run summaries ordered newest first."""
        stmt = select(BenchmarkRunRecord).order_by(desc(BenchmarkRunRecord.created_at))
        if suite_id is not None:
            stmt = stmt.where(BenchmarkRunRecord.suite_id == suite_id)
        if deployment_id is not None:
            stmt = stmt.where(BenchmarkRunRecord.deployment_id == deployment_id)
        stmt = stmt.offset(offset).limit(limit)

        with self._session() as session:
            records = session.scalars(stmt).all()
            return [_serialize_run(record, include_report=False) for record in records]

    def save_routing_trace(self, trace_data: dict[str, Any]) -> str:
        """Persist a sanitized routing trace without storing raw prompts or secrets."""
        sanitized = _sanitize_payload(trace_data)
        trace_id = str(sanitized["trace_id"])
        record = RoutingTraceRecord(
            trace_id=trace_id,
            policy_name=str(sanitized.get("policy_name", "unknown")),
            strategy=str(sanitized.get("strategy", "balanced")),
            selected_deployment_id=sanitized.get("selected_deployment_id"),
            selected_model_id=sanitized.get("selected_model_id"),
            selected_provider=sanitized.get("selected_provider"),
            selection_reason=str(sanitized.get("selection_reason", "")),
            trace_json=json.dumps(sanitized),
            created_at=datetime.now(UTC),
        )
        with self._session() as session:
            session.merge(record)
            session.commit()
        return trace_id

    def get_routing_trace(self, trace_id: str) -> dict[str, Any] | None:
        """Retrieve a persisted routing trace by trace_id."""
        with self._session() as session:
            record = session.get(RoutingTraceRecord, trace_id)
            if record is None:
                return None
            return json.loads(record.trace_json)
