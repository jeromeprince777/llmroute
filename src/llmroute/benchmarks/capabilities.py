"""Benchmark suite schemas, probe types, and YAML dataset loaders."""

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ProbeType(StrEnum):
    """Supported deterministic capability and quality probe categories."""

    TEXT_GENERATION = "text_generation"
    INSTRUCTION_FOLLOWING = "instruction_following"
    STRUCTURED_OUTPUT = "structured_output"
    JSON_SCHEMA = "json_schema"
    FUNCTION_CALLING = "function_calling"
    MATH = "math"
    CLASSIFICATION = "classification"
    CONTEXT_NEEDLE = "context_needle"


class BenchmarkCase(BaseModel):
    """Single deterministic benchmark test case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    probe_type: ProbeType
    capability: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    system_prompt: str | None = None
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    expected: dict[str, Any] = Field(default_factory=dict)
    weight: float = Field(default=1.0, gt=0.0)


class BenchmarkSuite(BaseModel):
    """Versioned collection of benchmark cases."""

    model_config = ConfigDict(extra="forbid")

    suite_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    description: str = ""
    cases: list[BenchmarkCase] = Field(min_length=1)


def default_suites_dir() -> Path:
    """Return the built-in benchmark suites directory relative to the package or repository."""
    pkg_candidate = Path(__file__).resolve().parent / "suites"
    if pkg_candidate.exists():
        return pkg_candidate
    repo_candidate = Path(__file__).resolve().parents[3] / "benchmarks" / "suites"
    if repo_candidate.exists():
        return repo_candidate
    return Path("benchmarks") / "suites"


def load_benchmark_suite(
    suite_id_or_path: str | Path,
    *,
    suites_dir: Path | None = None,
) -> BenchmarkSuite:
    """Load and validate a benchmark suite from a file path or built-in suite identifier."""
    candidate = Path(suite_id_or_path)
    if candidate.exists() and candidate.is_file():
        raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
        return BenchmarkSuite.model_validate(raw)

    base_dir = suites_dir or default_suites_dir()
    for ext in (".yaml", ".yml"):
        suite_file = base_dir / f"{suite_id_or_path}{ext}"
        if suite_file.exists():
            raw = yaml.safe_load(suite_file.read_text(encoding="utf-8"))
            return BenchmarkSuite.model_validate(raw)

    raise FileNotFoundError(f"Benchmark suite {suite_id_or_path!r} not found in {base_dir}.")
