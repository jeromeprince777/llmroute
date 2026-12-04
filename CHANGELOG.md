# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-04

### Added
- **Project Bootstrap & CI**: Python 3.12+ `uv` project configuration (`pyproject.toml`, `uv.lock`), cross-platform CI (`ubuntu-latest` + `windows-latest`, Python 3.12/3.13), `pip-audit` + secret scanning workflows, and `ADR-001` competitor differentiation documentation.
- **Model Registry**: YAML-backed `ModelRegistry` and Pydantic v2 schemas separating `declared_capabilities` from tri-state `verified_capabilities`, supporting multiple deployments per model and env-var-only credential references.
- **Provider Adapters**: Unified async `ProviderAdapter` protocol, `LiteLLMAdapter` (with local Ollama support, SSRF URL guards, and secret-redacted error taxonomy), and offline `MockProviderAdapter`.
- **Capability Benchmarking & Regression**: Deterministic evaluators (text, instruction constraints, JSON, JSON Schema, tool calling, normalized math, classification, context needle), async `BenchmarkRunner` with explicit live/paid authorization guards, `simulated`/`estimated`/`live` labeling, regression detection, and 4-strategy baseline comparison.
- **Deterministic Routing & Fallback**: Policy validation (`PolicyCatalog`), Stage 1/2 candidate & quality filtering with structured rejection reasons, Stage 3 multi-strategy ranking with safe zero-range/missing-value normalization and deterministic tie-breaking, and Stage 5 capability-preserving fallback (`FallbackExecutor`).
- **Persistence & Observability**: SQLAlchemy 2.x + Alembic SQLite storage (`StorageRepository`) with prompt/secret sanitization, OpenTelemetry `TelemetryManager`, `OperationalMetrics`, and `RedactingJsonFormatter`.
- **FastAPI Gateway, CLI & Deployment**: Versioned FastAPI gateway with OpenAI-compatible `/v1/chat/completions` subset, bearer auth, payload size limits, Typer/Rich CLI (`models`, `benchmark`, `route`, `report export`, `serve`, offline `demo`), non-root `Dockerfile`, and `compose.yaml`.
