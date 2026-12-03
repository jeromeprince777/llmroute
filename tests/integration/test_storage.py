"""Integration tests for SQLAlchemy storage repository and Alembic migrations."""

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

from llmroute.benchmarks import BenchmarkRunner, load_benchmark_suite
from llmroute.core.registry import ModelRegistry
from llmroute.providers import MockProviderAdapter, MockScenario
from llmroute.storage import StorageRepository, create_db_engine, init_db


async def test_alembic_upgrade_and_benchmark_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "test_llmroute.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = Path(__file__).resolve().parents[2] / "alembic.ini"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")

    engine = create_db_engine(db_url)
    repo = StorageRepository(engine)

    registry = ModelRegistry.from_yaml(
        """
models:
  - model_id: gpt-4o-mini
    provider: mock
    deployment_id: mock-fast
    context_window: 32000
    max_output_tokens: 4096
    pricing: {input_per_1m_tokens_usd: 0.15, output_per_1m_tokens_usd: 0.60}
"""
    )
    suite = load_benchmark_suite("structured-output")
    adapter = MockProviderAdapter(
        scenarios={
            "mock-fast": [
                MockScenario(content='{"invoice_id": "INV-1", "total_usd": 10.0}'),
                MockScenario(content='{"status": "ok"}'),
                MockScenario(content="READY"),
            ]
        }
    )
    report = await BenchmarkRunner(adapter).run_suite(
        registry.get_deployment("mock-fast"),
        suite,
    )

    pending = repo.create_pending_benchmark_run(
        run_id=report.metadata.run_id,
        suite_id=suite.suite_id,
        deployment_id="mock-fast",
        model_id="gpt-4o-mini",
        provider="mock",
    )
    assert pending["status"] == "running"

    saved = repo.save_benchmark_run(report)
    assert saved["status"] == "completed"
    assert saved["overall_score"] == pytest.approx(1.0)
    assert len(saved["report"]["results"]) == 3

    fetched = repo.get_benchmark_run(report.metadata.run_id)
    assert fetched is not None
    assert fetched["run_id"] == report.metadata.run_id
    assert repo.get_benchmark_run("missing") is None

    runs = repo.list_benchmark_runs(suite_id="structured-output", deployment_id="mock-fast")
    assert len(runs) == 1


def test_routing_trace_persistence_redacts_raw_prompts(tmp_path: Path) -> None:
    db_file = tmp_path / "traces.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(engine)
    repo = StorageRepository(engine)

    trace_id = repo.save_routing_trace(
        {
            "trace_id": "tr-100",
            "policy_name": "structured_extraction",
            "strategy": "balanced",
            "selected_deployment_id": "mock-fast",
            "selected_model_id": "gpt-4o-mini",
            "selected_provider": "mock",
            "selection_reason": "Selected mock-fast",
            "prompt": "SENSITIVE USER PROMPT",
            "messages": [{"role": "user", "content": "SECRET"}],
            "api_key": "should-never-persist",
        }
    )
    loaded = repo.get_routing_trace(trace_id)
    assert loaded is not None
    assert loaded["selected_deployment_id"] == "mock-fast"
    assert "prompt" not in loaded
    assert "messages" not in loaded
    assert "api_key" not in loaded
    assert repo.get_routing_trace("nonexistent") is None
