"""OpenTelemetry span management and operational routing metrics."""

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Span, Status, StatusCode, Tracer


class OperationalMetrics:
    """Thread-safe/in-process operational counters and Prometheus text exporter."""

    def __init__(self) -> None:
        self.requests_total: int = 0
        self.fallbacks_total: int = 0
        self.errors_by_category: Counter[str] = Counter()
        self.estimated_cost_usd_total: float = 0.0
        self._routing_overhead_ms_sum: float = 0.0
        self._routing_overhead_count: int = 0

    def record_routing(
        self,
        *,
        overhead_ms: float,
        fallback_triggered: bool = False,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        """Record a completed routing execution."""
        self.requests_total += 1
        if fallback_triggered:
            self.fallbacks_total += 1
        self.estimated_cost_usd_total += max(0.0, estimated_cost_usd)
        self._routing_overhead_ms_sum += max(0.0, overhead_ms)
        self._routing_overhead_count += 1

    def record_error(self, category: str) -> None:
        """Increment error counter for a classified error category."""
        self.errors_by_category[category] += 1

    def snapshot(self) -> dict[str, Any]:
        """Return JSON-serializable operational metrics."""
        avg_overhead = (
            self._routing_overhead_ms_sum / self._routing_overhead_count
            if self._routing_overhead_count > 0
            else 0.0
        )
        return {
            "requests_total": self.requests_total,
            "fallbacks_total": self.fallbacks_total,
            "errors_total": sum(self.errors_by_category.values()),
            "errors_by_category": dict(self.errors_by_category),
            "estimated_cost_usd_total": round(self.estimated_cost_usd_total, 8),
            "avg_routing_overhead_ms": round(avg_overhead, 4),
        }

    def to_prometheus_text(self) -> str:
        """Render operational metrics in Prometheus exposition text format."""
        snap = self.snapshot()
        lines = [
            "# HELP llmroute_requests_total Total routed requests",
            "# TYPE llmroute_requests_total counter",
            f"llmroute_requests_total {snap['requests_total']}",
            "# HELP llmroute_fallbacks_total Total requests that triggered fallback",
            "# TYPE llmroute_fallbacks_total counter",
            f"llmroute_fallbacks_total {snap['fallbacks_total']}",
            "# HELP llmroute_estimated_cost_usd_total Cumulative estimated cost in USD",
            "# TYPE llmroute_estimated_cost_usd_total counter",
            f"llmroute_estimated_cost_usd_total {snap['estimated_cost_usd_total']}",
            "# HELP llmroute_avg_routing_overhead_ms Average routing decision overhead in ms",
            "# TYPE llmroute_avg_routing_overhead_ms gauge",
            f"llmroute_avg_routing_overhead_ms {snap['avg_routing_overhead_ms']}",
        ]
        for category, count in sorted(self.errors_by_category.items()):
            lines.append(f'llmroute_errors_total{{category="{category}"}} {count}')
        return "\n".join(lines) + "\n"


class TelemetryManager:
    """OpenTelemetry TracerProvider wrapper supporting offline in-memory inspection."""

    def __init__(self, *, record_in_memory: bool = False) -> None:
        self._provider = TracerProvider()
        self.exporter: InMemorySpanExporter | None = None
        if record_in_memory:
            self.exporter = InMemorySpanExporter()
            self._provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer: Tracer = self._provider.get_tracer("llmroute")
        self.metrics = OperationalMetrics()

    @contextmanager
    def routing_span(self, policy_name: str, strategy: str) -> Iterator[Span]:
        """Context manager emitting an OpenTelemetry span for a routing decision."""
        with self._tracer.start_as_current_span("llmroute.route") as span:
            span.set_attribute("llmroute.policy", policy_name)
            span.set_attribute("llmroute.strategy", strategy)
            yield span

    @contextmanager
    def attempt_span(self, deployment_id: str, provider: str, attempt: int) -> Iterator[Span]:
        """Context manager emitting an OpenTelemetry span for a provider attempt."""
        with self._tracer.start_as_current_span("llmroute.provider_attempt") as span:
            span.set_attribute("llmroute.deployment_id", deployment_id)
            span.set_attribute("llmroute.provider", provider)
            span.set_attribute("llmroute.attempt", attempt)
            try:
                yield span
            except Exception as exc:
                span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                raise
