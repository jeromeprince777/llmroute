"""Deterministic evaluators for capability probes without executing model-generated code."""

import json
import re
from typing import Any

import jsonschema
from pydantic import BaseModel, ConfigDict

from llmroute.benchmarks.capabilities import BenchmarkCase, ProbeType
from llmroute.providers.base import ProviderResponse

_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


class EvaluationResult(BaseModel):
    """Outcome of evaluating a single provider response against a benchmark case."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    score: float
    method: str
    reason: str


def _parse_json_content(content: str, *, allow_markdown_fence: bool = False) -> Any:
    text = content.strip()
    if allow_markdown_fence and text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    return json.loads(text)


def _evaluate_text_generation(case: BenchmarkCase, response: ProviderResponse) -> EvaluationResult:
    text = response.content.strip()
    min_chars = int(case.expected.get("min_chars", 1))
    max_chars = case.expected.get("max_chars")
    if len(text) < min_chars:
        return EvaluationResult(
            passed=False,
            score=0.0,
            method="text_bounds",
            reason=f"Response shorter than minimum {min_chars} chars ({len(text)}).",
        )
    if max_chars is not None and len(text) > int(max_chars):
        return EvaluationResult(
            passed=False,
            score=0.0,
            method="text_bounds",
            reason=f"Response exceeded maximum {max_chars} chars ({len(text)}).",
        )
    return EvaluationResult(
        passed=True,
        score=1.0,
        method="text_bounds",
        reason="Non-empty text generated within bounds.",
    )


def _evaluate_instruction_following(
    case: BenchmarkCase, response: ProviderResponse
) -> EvaluationResult:
    text = response.content
    expected = case.expected
    for required in expected.get("must_contain", []):
        if str(required) not in text:
            return EvaluationResult(
                passed=False,
                score=0.0,
                method="constraint_check",
                reason=f"Missing required token {required!r}.",
            )
    for forbidden in expected.get("must_not_contain", []):
        if str(forbidden) in text:
            return EvaluationResult(
                passed=False,
                score=0.0,
                method="constraint_check",
                reason=f"Contained forbidden token {forbidden!r}.",
            )
    exact_lines = expected.get("exact_line_count")
    if exact_lines is not None:
        line_count = len([line for line in text.strip().splitlines() if line.strip()])
        if line_count != int(exact_lines):
            return EvaluationResult(
                passed=False,
                score=0.0,
                method="constraint_check",
                reason=f"Expected {exact_lines} lines, got {line_count}.",
            )
    max_words = expected.get("max_words")
    if max_words is not None:
        word_count = len(text.split())
        if word_count > int(max_words):
            return EvaluationResult(
                passed=False,
                score=0.0,
                method="constraint_check",
                reason=f"Expected at most {max_words} words, got {word_count}.",
            )
    return EvaluationResult(
        passed=True,
        score=1.0,
        method="constraint_check",
        reason="All explicit instruction constraints satisfied.",
    )


def _evaluate_structured_output(
    case: BenchmarkCase, response: ProviderResponse
) -> EvaluationResult:
    allow_fence = bool(case.expected.get("allow_markdown_fence", False))
    try:
        parsed = _parse_json_content(response.content, allow_markdown_fence=allow_fence)
    except json.JSONDecodeError as exc:
        return EvaluationResult(
            passed=False,
            score=0.0,
            method="json_parse",
            reason=f"Invalid JSON output: {exc.msg}.",
        )
    if not isinstance(parsed, dict):
        return EvaluationResult(
            passed=False,
            score=0.0,
            method="json_parse",
            reason="Structured output must be a JSON object.",
        )
    for key in case.expected.get("required_keys", []):
        if key not in parsed:
            return EvaluationResult(
                passed=False,
                score=0.0,
                method="json_parse",
                reason=f"Missing required JSON key {key!r}.",
            )
    return EvaluationResult(
        passed=True,
        score=1.0,
        method="json_parse",
        reason="Valid JSON object parsed.",
    )


def _evaluate_json_schema(case: BenchmarkCase, response: ProviderResponse) -> EvaluationResult:
    schema = case.expected.get("schema")
    if not isinstance(schema, dict):
        raise ValueError(f"Case {case.case_id!r} missing expected 'schema' dictionary.")
    allow_fence = bool(case.expected.get("allow_markdown_fence", False))
    try:
        parsed = _parse_json_content(response.content, allow_markdown_fence=allow_fence)
    except json.JSONDecodeError as exc:
        return EvaluationResult(
            passed=False,
            score=0.0,
            method="json_schema_validation",
            reason=f"Invalid JSON output: {exc.msg}.",
        )
    try:
        jsonschema.validate(instance=parsed, schema=schema)
    except jsonschema.ValidationError as exc:
        return EvaluationResult(
            passed=False,
            score=0.0,
            method="json_schema_validation",
            reason=f"JSON Schema validation failed: {exc.message}",
        )
    return EvaluationResult(
        passed=True,
        score=1.0,
        method="json_schema_validation",
        reason="JSON output conforms to schema.",
    )


def _evaluate_function_calling(case: BenchmarkCase, response: ProviderResponse) -> EvaluationResult:
    expected_name = str(case.expected.get("tool_name", ""))
    arg_schema = case.expected.get("argument_schema")
    if not response.tool_calls:
        return EvaluationResult(
            passed=False,
            score=0.0,
            method="tool_call_schema",
            reason="Model returned no tool calls.",
        )
    matching = [call for call in response.tool_calls if call.name == expected_name]
    if not matching:
        found = [call.name for call in response.tool_calls]
        return EvaluationResult(
            passed=False,
            score=0.0,
            method="tool_call_schema",
            reason=f"Expected tool {expected_name!r}, got {found!r}.",
        )
    if isinstance(arg_schema, dict):
        try:
            jsonschema.validate(instance=matching[0].arguments, schema=arg_schema)
        except jsonschema.ValidationError as exc:
            return EvaluationResult(
                passed=False,
                score=0.0,
                method="tool_call_schema",
                reason=f"Tool argument validation failed: {exc.message}",
            )
    return EvaluationResult(
        passed=True,
        score=1.0,
        method="tool_call_schema",
        reason=f"Tool {expected_name!r} called with valid arguments.",
    )


def _normalize_number(raw: str) -> str:
    cleaned = raw.replace(",", "").strip()
    matches = _NUMBER_RE.findall(cleaned)
    if not matches:
        return cleaned.lower()
    val = float(matches[-1])
    return str(int(val)) if val.is_integer() else str(val)


def _evaluate_math(case: BenchmarkCase, response: ProviderResponse) -> EvaluationResult:
    expected = _normalize_number(str(case.expected.get("answer", "")))
    actual = _normalize_number(response.content)
    if actual == expected:
        return EvaluationResult(
            passed=True,
            score=1.0,
            method="normalized_math",
            reason=f"Matched normalized answer {expected}.",
        )
    return EvaluationResult(
        passed=False,
        score=0.0,
        method="normalized_math",
        reason=f"Expected {expected!r}, got {actual!r}.",
    )


def _evaluate_classification(case: BenchmarkCase, response: ProviderResponse) -> EvaluationResult:
    expected = str(case.expected.get("label", "")).strip().lower()
    actual = response.content.strip().lower().strip(".!\"'")
    if actual == expected:
        return EvaluationResult(
            passed=True,
            score=1.0,
            method="exact_label",
            reason=f"Matched classification label {expected!r}.",
        )
    return EvaluationResult(
        passed=False,
        score=0.0,
        method="exact_label",
        reason=f"Expected label {expected!r}, got {actual!r}.",
    )


def _evaluate_context_needle(case: BenchmarkCase, response: ProviderResponse) -> EvaluationResult:
    needle = str(case.expected.get("needle", ""))
    if needle and needle in response.content:
        return EvaluationResult(
            passed=True,
            score=1.0,
            method="needle_match",
            reason="Retrieved expected context needle.",
        )
    return EvaluationResult(
        passed=False,
        score=0.0,
        method="needle_match",
        reason=f"Context needle {needle!r} not found in response.",
    )


_EVALUATORS = {
    ProbeType.TEXT_GENERATION: _evaluate_text_generation,
    ProbeType.INSTRUCTION_FOLLOWING: _evaluate_instruction_following,
    ProbeType.STRUCTURED_OUTPUT: _evaluate_structured_output,
    ProbeType.JSON_SCHEMA: _evaluate_json_schema,
    ProbeType.FUNCTION_CALLING: _evaluate_function_calling,
    ProbeType.MATH: _evaluate_math,
    ProbeType.CLASSIFICATION: _evaluate_classification,
    ProbeType.CONTEXT_NEEDLE: _evaluate_context_needle,
}


def evaluate_case(case: BenchmarkCase, response: ProviderResponse) -> EvaluationResult:
    """Deterministically evaluate a provider response for the given benchmark case."""
    evaluator = _EVALUATORS[case.probe_type]
    return evaluator(case, response)
