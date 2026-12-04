"""Unit and integration tests for Typer CLI commands and offline demo."""

import json
from pathlib import Path

from typer.testing import CliRunner

from llmroute.cli import app

runner = CliRunner()


def _config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config.example.yaml"


def test_cli_models_list_and_inspect() -> None:
    cfg = str(_config_path())
    res_list = runner.invoke(app, ["models", "list", "--config", cfg], env={"COLUMNS": "140"})
    assert res_list.exit_code == 0
    assert "mock-fast-json" in res_list.stdout

    res_inspect = runner.invoke(app, ["models", "inspect", "mock-fast-json", "--config", cfg])
    assert res_inspect.exit_code == 0
    assert "gpt-4o-mini" in res_inspect.stdout

    res_missing = runner.invoke(app, ["models", "inspect", "missing-id", "--config", cfg])
    assert res_missing.exit_code == 1


def test_cli_route_dry_run_and_execute(tmp_path: Path) -> None:
    cfg = str(_config_path())
    db_url = f"sqlite:///{(tmp_path / 'cli_route.db').as_posix()}"

    dry = runner.invoke(
        app,
        [
            "route",
            "--policy",
            "structured_extraction",
            "--dry-run",
            "--config",
            cfg,
            "--db-url",
            db_url,
        ],
    )
    assert dry.exit_code == 0
    assert "mock-fast-json" in dry.stdout

    exec_res = runner.invoke(
        app,
        ["route", "--policy", "structured_extraction", "--config", cfg, "--db-url", db_url],
    )
    assert exec_res.exit_code == 0
    assert "mock-fast-json" in exec_res.stdout


def test_cli_benchmark_run_compare_and_report_export(tmp_path: Path) -> None:
    cfg = str(_config_path())
    db_url = f"sqlite:///{(tmp_path / 'cli_bench.db').as_posix()}"

    run_1 = runner.invoke(
        app,
        [
            "benchmark",
            "run",
            "--suite",
            "structured-output",
            "--deployment",
            "mock-fast-json",
            "--config",
            cfg,
            "--db-url",
            db_url,
        ],
    )
    assert run_1.exit_code == 0
    assert "SIMULATED" in run_1.stdout

    run_2 = runner.invoke(
        app,
        [
            "benchmark",
            "run",
            "--suite",
            "structured-output",
            "--deployment",
            "mock-fast-json",
            "--config",
            cfg,
            "--db-url",
            db_url,
        ],
    )
    assert run_2.exit_code == 0

    export_file = tmp_path / "runs.json"
    exp = runner.invoke(
        app,
        ["report", "export", "--format", "json", "--output", str(export_file), "--db-url", db_url],
    )
    assert exp.exit_code == 0
    exported = json.loads(export_file.read_text(encoding="utf-8"))
    assert len(exported["runs"]) == 2
    id_a = exported["runs"][0]["run_id"]
    id_b = exported["runs"][1]["run_id"]

    cmp_res = runner.invoke(
        app,
        ["benchmark", "compare", id_a, id_b, "--db-url", db_url],
    )
    assert cmp_res.exit_code == 0
    assert '"passed": true' in cmp_res.stdout

    md_exp = runner.invoke(
        app,
        ["report", "export", "--format", "markdown", "--db-url", db_url],
    )
    assert md_exp.exit_code == 0
    assert "LLMRoute Benchmark History" in md_exp.stdout


def test_cli_offline_demo_runs_without_credentials(monkeypatch: object) -> None:
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)  # type: ignore[attr-defined]

    res = runner.invoke(app, ["demo"], env={"COLUMNS": "140"})
    assert res.exit_code == 0
    assert "SIMULATED OFFLINE DEMO" in res.stdout
    assert "mock-fast-json" in res.stdout
    assert "mock-premium-json" in res.stdout
    assert "openai-unverified" in res.stdout
    assert "Baseline Comparison" in res.stdout
    assert "100.0%" in res.stdout


def test_cli_serve_and_error_paths(monkeypatch: object, tmp_path: Path) -> None:
    import uvicorn

    called: dict[str, object] = {}

    def fake_run(app_obj: object, *, host: str, port: int) -> None:
        called["app"] = app_obj
        called["host"] = host
        called["port"] = port

    monkeypatch.setattr(uvicorn, "run", fake_run)  # type: ignore[attr-defined]
    res = runner.invoke(app, ["serve", "--config", str(_config_path()), "--port", "8123"])
    assert res.exit_code == 0
    assert called["host"] == "127.0.0.1"
    assert called["port"] == 8123

    # Invalid policy and invalid export format return exit code 1
    bad_route = runner.invoke(
        app,
        ["route", "--policy", "does_not_exist", "--config", str(_config_path())],
    )
    assert bad_route.exit_code == 1

    bad_export = runner.invoke(
        app,
        [
            "report",
            "export",
            "--format",
            "xml",
            "--db-url",
            f"sqlite:///{(tmp_path / 'empty.db').as_posix()}",
        ],
    )
    assert bad_export.exit_code == 1
