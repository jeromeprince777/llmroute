"""Unit tests for deterministic capability probe evaluators and suite loading."""

from pathlib import Path

import pytest

from llmroute.benchmarks import (
    BenchmarkCase,
    ProbeType,
    evaluate_case,
    load_benchmark_suite,
)
from llmroute.providers import CostSource, ProviderResponse, TokenUsage, ToolCall


def _resp(
    content: str = "",
    *,
    tool_calls: list[ToolCall] | None = None,
) -> ProviderResponse:
    return ProviderResponse(
        deployment_id="mock-1",
        model_id="gpt-4o-mini",
        provider="mock",
        content=content,
        tool_calls=tool_calls or [],
        usage=TokenUsage(input_tokens=20, output_tokens=10),
        latency_ms=12.0,
        estimated_cost_usd=0.0,
        cost_source=CostSource.SIMULATED,
    )


def test_load_builtin_benchmark_suites() -> None:
    so_suite = load_benchmark_suite("structured-output")
    assert so_suite.suite_id == "structured-output"
    assert len(so_suite.cases) == 3

    cp_suite = load_benchmark_suite("capability-probes")
    assert cp_suite.suite_id == "capability-probes"
    assert len(cp_suite.cases) == 5

    with pytest.raises(FileNotFoundError):
        load_benchmark_suite("does-not-exist", suites_dir=Path("nonexistent"))


def test_evaluate_json_schema_and_structured_output() -> None:
    schema_case = BenchmarkCase(
        case_id="c1",
        probe_type=ProbeType.JSON_SCHEMA,
        capability="json_schema",
        prompt="Return invoice JSON",
        expected={
            "schema": {
                "type": "object",
                "required": ["invoice_id", "total_usd"],
                "properties": {
                    "invoice_id": {"type": "string"},
                    "total_usd": {"type": "number"},
                },
            }
        },
    )
    assert evaluate_case(schema_case, _resp('{"invoice_id": "INV-1", "total_usd": 42.5}')).passed
    bad_type = evaluate_case(schema_case, _resp('{"invoice_id": "INV-1", "total_usd": "free"}'))
    assert not bad_type.passed
    assert "Schema validation failed" in bad_type.reason

    bad_json = evaluate_case(schema_case, _resp("{invalid"))
    assert not bad_json.passed

    struct_case = BenchmarkCase(
        case_id="c2",
        probe_type=ProbeType.STRUCTURED_OUTPUT,
        capability="structured_output",
        prompt="Return JSON",
        expected={"required_keys": ["status"], "allow_markdown_fence": True},
    )
    assert evaluate_case(struct_case, _resp('```json\n{"status": "ok"}\n```')).passed
    assert not evaluate_case(struct_case, _resp("[1, 2, 3]")).passed


def test_evaluate_tool_calling_instructions_math_classification_and_needle() -> None:
    tool_case = BenchmarkCase(
        case_id="tc",
        probe_type=ProbeType.FUNCTION_CALLING,
        capability="function_calling",
        prompt="Call get_weather",
        expected={
            "tool_name": "get_weather",
            "argument_schema": {
                "type": "object",
                "required": ["city"],
                "properties": {"city": {"type": "string"}},
            },
        },
    )
    assert evaluate_case(
        tool_case,
        _resp(tool_calls=[ToolCall(name="get_weather", arguments={"city": "Paris"})]),
    ).passed
    assert not evaluate_case(tool_case, _resp("Paris is sunny")).passed
    assert not evaluate_case(
        tool_case,
        _resp(tool_calls=[ToolCall(name="other_tool", arguments={"city": "Paris"})]),
    ).passed
    assert not evaluate_case(
        tool_case,
        _resp(tool_calls=[ToolCall(name="get_weather", arguments={"city": 123})]),
    ).passed

    instr_case = BenchmarkCase(
        case_id="inst",
        probe_type=ProbeType.INSTRUCTION_FOLLOWING,
        capability="instruction_following",
        prompt="Say READY",
        expected={"must_contain": ["READY"], "must_not_contain": ["```"], "exact_line_count": 1},
    )
    assert evaluate_case(instr_case, _resp("READY")).passed
    assert not evaluate_case(instr_case, _resp("READY\nEXTRA")).passed

    math_case = BenchmarkCase(
        case_id="m",
        probe_type=ProbeType.MATH,
        capability="instruction_following",
        prompt="18*4+3",
        expected={"answer": "75"},
    )
    assert evaluate_case(math_case, _resp("The answer is 75.0")).passed
    assert not evaluate_case(math_case, _resp("The answer is 74")).passed

    cls_case = BenchmarkCase(
        case_id="cls",
        probe_type=ProbeType.CLASSIFICATION,
        capability="instruction_following",
        prompt="Classify",
        expected={"label": "positive"},
    )
    assert evaluate_case(cls_case, _resp("Positive!")).passed

    needle_case = BenchmarkCase(
        case_id="ndl",
        probe_type=ProbeType.CONTEXT_NEEDLE,
        capability="long_context",
        prompt="Find needle",
        expected={"needle": "BLUE-42"},
    )
    assert evaluate_case(needle_case, _resp("Token is BLUE-42.")).passed
    assert not evaluate_case(needle_case, _resp("Not found")).passed

    text_case = BenchmarkCase(
        case_id="txt",
        probe_type=ProbeType.TEXT_GENERATION,
        capability="text_generation",
        prompt="Say hi",
        expected={"min_chars": 5, "max_chars": 20},
    )
    assert evaluate_case(text_case, _resp("Hello world")).passed
    assert not evaluate_case(text_case, _resp("Hi")).passed
