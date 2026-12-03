"""Bootstrap tests verifying packaging, settings defaults, CLI, and example config."""

from pathlib import Path

import yaml
from typer.testing import CliRunner

from llmroute import __version__
from llmroute.cli import app
from llmroute.config import Settings, get_settings


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_settings_safe_defaults(monkeypatch: object) -> None:
    _ = monkeypatch
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.host == "127.0.0.1"
    assert settings.log_raw_prompts is False
    assert settings.allow_paid_benchmarks is False
    assert isinstance(get_settings(), Settings)


def test_cli_version_flag() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "llmroute 0.1.0" in result.stdout


def test_cli_help_and_main_entry(monkeypatch: object) -> None:
    from llmroute import main as main_mod

    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Evidence-based LLM routing engine" in result.stdout

    called = False

    def fake_app() -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(main_mod, "app", fake_app)  # type: ignore[attr-defined]
    main_mod.run()
    assert called is True


def test_example_config_is_valid_yaml() -> None:
    config_file = Path(__file__).resolve().parents[2] / "config.example.yaml"
    assert config_file.exists()
    data = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert "models" in data
    assert "policies" in data
    assert "structured_extraction" in data["policies"]
