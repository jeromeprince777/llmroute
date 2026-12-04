"""Unit tests for OpenTelemetry spans, operational metrics, and redacted JSON logging."""

import json
import logging

import pytest

from llmroute.telemetry import (
    OperationalMetrics,
    RedactingJsonFormatter,
    TelemetryManager,
    configure_logging,
    sanitize_log_dict,
)


def test_structured_logging_redacts_secrets_and_omits_prompts_by_default() -> None:
    fake_sk = "sk-" + "testsecret1234567890"
    cleaned = sanitize_log_dict(
        {
            "authorization": "Bearer abc.def",
            "api_key": fake_sk,
            "prompt": "Sensitive prompt text",
            "nested": {"detail": f"Upstream failed with {fake_sk}"},
        },
        log_raw_prompts=False,
    )
    assert cleaned["authorization"] == "[REDACTED]"
    assert cleaned["api_key"] == "[REDACTED]"
    assert cleaned["prompt"] == "[OMITTED_RAW_PAYLOAD]"
    assert fake_sk not in cleaned["nested"]["detail"]

    formatter = RedactingJsonFormatter(log_raw_prompts=False)
    record = logging.LogRecord(
        name="llmroute.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=f"Error with Bearer token123 and {fake_sk}",
        args=(),
        exc_info=None,
    )
    record.llmroute_fields = {"prompt": "raw prompt", "deployment_id": "mock-1"}  # type: ignore[attr-defined]
    parsed = json.loads(formatter.format(record))
    assert fake_sk not in parsed["message"]
    assert "token123" not in parsed["message"]
    assert parsed["fields"]["prompt"] == "[OMITTED_RAW_PAYLOAD]"
    assert parsed["fields"]["deployment_id"] == "mock-1"

    logger = configure_logging(level="DEBUG")
    assert logger.level == logging.DEBUG


def test_telemetry_manager_spans_and_prometheus_metrics() -> None:
    telemetry = TelemetryManager(record_in_memory=True)

    with telemetry.routing_span("structured_extraction", "balanced"):
        with telemetry.attempt_span("mock-1", "mock", 1):
            telemetry.metrics.record_routing(
                overhead_ms=1.5,
                fallback_triggered=True,
                estimated_cost_usd=0.0025,
            )
            telemetry.metrics.record_error("rate_limit")

        with pytest.raises(RuntimeError), telemetry.attempt_span("mock-2", "mock", 2):
            raise RuntimeError("boom")

    assert telemetry.exporter is not None
    spans = telemetry.exporter.get_finished_spans()
    assert len(spans) == 3
    names = {s.name for s in spans}
    assert names == {"llmroute.route", "llmroute.provider_attempt"}

    metrics: OperationalMetrics = telemetry.metrics
    snap = metrics.snapshot()
    assert snap["requests_total"] == 1
    assert snap["fallbacks_total"] == 1
    assert snap["errors_total"] == 1
    assert snap["estimated_cost_usd_total"] == pytest.approx(0.0025)

    prom = metrics.to_prometheus_text()
    assert "llmroute_requests_total 1" in prom
    assert 'llmroute_errors_total{category="rate_limit"} 1' in prom
