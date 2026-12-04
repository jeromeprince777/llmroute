"""Command-line interface and offline deterministic demo for LLMRoute."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from llmroute import __version__
from llmroute.api import create_app
from llmroute.benchmarks import (
    BenchmarkAuthorizationError,
    BenchmarkRunner,
    apply_benchmark_to_registry,
    load_benchmark_suite,
)
from llmroute.benchmarks.regression import (
    compare_stored_runs,
    evaluate_routing_baselines,
    format_baseline_report_markdown,
)
from llmroute.config import Settings, get_settings
from llmroute.core.fallback import FallbackExecutor, FallbackExhaustedError
from llmroute.core.policy import PolicyCatalog, PolicyError
from llmroute.core.registry import ModelRegistry, RegistryError
from llmroute.core.router import RouterEngine
from llmroute.providers import (
    ChatMessage,
    CostSource,
    LiteLLMAdapter,
    MockProviderAdapter,
    MockScenario,
    ProviderAdapter,
    ProviderErrorCode,
    ProviderRequest,
    ProviderResponse,
    TokenUsage,
)
from llmroute.schemas.policy import PolicyWeights, RankingStrategy, RouteConstraints, RoutingPolicy
from llmroute.storage import StorageRepository, create_db_engine, init_db

app = typer.Typer(
    name="llmroute",
    help="Evidence-based LLM routing engine powered by LiteLLM.",
    no_args_is_help=True,
)
models_app = typer.Typer(help="Inspect configured model deployments and capabilities.")
benchmark_app = typer.Typer(help="Run and compare deterministic capability benchmarks.")
report_app = typer.Typer(help="Export persisted benchmark and baseline reports.")

app.add_typer(models_app, name="models")
app.add_typer(benchmark_app, name="benchmark")
app.add_typer(report_app, name="report")

console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"llmroute {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the LLMRoute version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """LLMRoute CLI root command."""
    _ = version


def _resolve_config_path(config: Path | None, settings: Settings) -> Path:
    return config if config is not None else settings.config_path


def _storage(db_url: str | None, settings: Settings) -> StorageRepository:
    engine = create_db_engine(db_url or settings.database_url)
    init_db(engine)
    return StorageRepository(engine)


@models_app.command("list")
def models_list(
    config: Annotated[Path | None, typer.Option("--config", "-c", help="YAML config path.")] = None,
) -> None:
    """List registered model deployments and verification status."""
    settings = get_settings()
    cfg_path = _resolve_config_path(config, settings)
    try:
        registry = ModelRegistry.from_file(cfg_path)
    except RegistryError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"LLMRoute Model Registry ({cfg_path})")
    table.add_column("Deployment ID", style="cyan", no_wrap=True)
    table.add_column("Model ID", no_wrap=True)
    table.add_column("Provider", no_wrap=True)
    table.add_column("Enabled")
    table.add_column("Verified Capabilities")
    table.add_column("Pricing ($/1M in/out)")

    for dep in registry.list_deployments():
        verified = [k for k, v in dep.verified_capabilities.items() if v.value == "verified"]
        pricing = (
            f"${dep.pricing.input_per_1m_tokens_usd:.2f} / "
            f"${dep.pricing.output_per_1m_tokens_usd:.2f}"
        )
        table.add_row(
            dep.deployment_id,
            dep.model_id,
            dep.provider,
            "yes" if dep.enabled else "no",
            ", ".join(verified) if verified else "none (unverified)",
            pricing,
        )
    console.print(table)


@models_app.command("inspect")
def models_inspect(
    model_id: Annotated[str, typer.Argument(help="Deployment ID or model ID to inspect.")],
    config: Annotated[Path | None, typer.Option("--config", "-c", help="YAML config path.")] = None,
) -> None:
    """Inspect declared vs. empirically verified capabilities for a model or deployment."""
    settings = get_settings()
    cfg_path = _resolve_config_path(config, settings)
    try:
        registry = ModelRegistry.from_file(cfg_path)
    except RegistryError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    matches = [
        dep
        for dep in registry.list_deployments()
        if dep.deployment_id == model_id or dep.model_id == model_id
    ]
    if not matches:
        console.print(f"[red]No model or deployment found matching {model_id!r}.[/red]")
        raise typer.Exit(code=1)

    for dep in matches:
        payload = dep.model_dump(mode="json")
        console.print_json(json.dumps(payload, indent=2))


@benchmark_app.command("run")
def benchmark_run(
    suite: Annotated[str, typer.Option("--suite", "-s", help="Suite name or YAML path.")],
    deployment: Annotated[
        str | None,
        typer.Option("--deployment", "-d", help="Deployment ID (defaults to first enabled)."),
    ] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c", help="YAML config path.")] = None,
    repetitions: Annotated[int, typer.Option("--repetitions", "-r", min=1)] = 1,
    timeout: Annotated[float, typer.Option("--timeout", min=1.0)] = 30.0,
    authorize_live: Annotated[
        bool,
        typer.Option("--authorize-live", help="Explicitly authorize live provider calls."),
    ] = False,
    authorize_paid: Annotated[
        bool,
        typer.Option("--authorize-paid", help="Explicitly authorize billable provider calls."),
    ] = False,
    db_url: Annotated[str | None, typer.Option("--db-url", help="SQLite/SQLAlchemy URL.")] = None,
) -> None:
    """Run a deterministic capability benchmark suite and persist results."""
    settings = get_settings()
    cfg_path = _resolve_config_path(config, settings)
    try:
        registry = ModelRegistry.from_file(cfg_path)
        suite_obj = load_benchmark_suite(suite)
    except (RegistryError, FileNotFoundError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if deployment is not None:
        try:
            target = registry.get_deployment(deployment)
        except RegistryError as exc:
            console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=1) from exc
    else:
        enabled = registry.list_deployments(enabled_only=True)
        if not enabled:
            console.print("[red]No enabled deployments in registry.[/red]")
            raise typer.Exit(code=1)
        target = enabled[0]

    adapter: ProviderAdapter = (
        MockProviderAdapter(
            scenarios={
                target.deployment_id: [
                    MockScenario(content='{"invoice_id": "INV-1", "total_usd": 19.5}'),
                    MockScenario(content='{"status": "ok"}'),
                    MockScenario(content="READY"),
                ]
            }
        )
        if target.provider == "mock"
        else LiteLLMAdapter()
    )
    runner = BenchmarkRunner(adapter)
    try:
        report = asyncio.run(
            runner.run_suite(
                target,
                suite_obj,
                repetitions=repetitions,
                timeout_seconds=timeout,
                authorize_live=authorize_live,
                authorize_paid=authorize_paid or settings.allow_paid_benchmarks,
                api_key=registry.resolve_api_key(target.deployment_id),
                api_base=registry.resolve_api_base(target.deployment_id),
            )
        )
    except BenchmarkAuthorizationError as exc:
        console.print(f"[red]Authorization Required:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    apply_benchmark_to_registry(registry, report)
    repo = _storage(db_url, settings)
    repo.save_benchmark_run(report)

    console.print(
        Panel(
            f"Run ID: [bold]{report.metadata.run_id}[/bold]\n"
            f"Deployment: {target.deployment_id} ({target.provider}/{target.model_id})\n"
            f"Result Mode: [yellow]{report.metadata.result_mode.value.upper()}[/yellow]\n"
            f"Overall Score: {report.overall_score:.3f} | "
            f"Reliability: {report.reliability_rate:.1%} | "
            f"Samples: {report.metadata.sample_size}",
            title=f"Benchmark Suite: {suite_obj.suite_id}",
        )
    )


@benchmark_app.command("compare")
def benchmark_compare(
    run_a: Annotated[str, typer.Argument(help="Baseline run ID.")],
    run_b: Annotated[str, typer.Argument(help="Candidate run ID.")],
    db_url: Annotated[str | None, typer.Option("--db-url", help="SQLite/SQLAlchemy URL.")] = None,
) -> None:
    """Compare two persisted benchmark runs and exit non-zero on regression."""
    settings = get_settings()
    repo = _storage(db_url, settings)
    rec_a = repo.get_benchmark_run(run_a)
    rec_b = repo.get_benchmark_run(run_b)
    if rec_a is None or rec_b is None:
        console.print("[red]Both run IDs must exist in benchmark storage.[/red]")
        raise typer.Exit(code=1)

    diff = compare_stored_runs(rec_a, rec_b)
    console.print_json(diff.model_dump_json(indent=2))
    if not diff.passed:
        raise typer.Exit(code=1)


@app.command("route")
def route_cmd(
    policy: Annotated[str, typer.Option("--policy", "-p", help="Routing policy name.")],
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview routing decision without calling a provider."),
    ] = False,
    prompt: Annotated[
        str,
        typer.Option("--prompt", help="Prompt text when executing non-dry-run routing."),
    ] = "Return a valid JSON object with status='ok'.",
    config: Annotated[Path | None, typer.Option("--config", "-c", help="YAML config path.")] = None,
    db_url: Annotated[str | None, typer.Option("--db-url", help="SQLite/SQLAlchemy URL.")] = None,
) -> None:
    """Preview or execute a deterministic routing decision for a policy."""
    settings = get_settings()
    cfg_path = _resolve_config_path(config, settings)
    try:
        registry = ModelRegistry.from_file(cfg_path)
        catalog = PolicyCatalog.from_file(cfg_path)
        _ = catalog.get_policy(policy)
    except (RegistryError, PolicyError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    repo = _storage(db_url, settings)
    if dry_run:
        engine = RouterEngine(registry, catalog)
        decision = engine.preview_route(policy)
        repo.save_routing_trace(decision.trace.model_dump(mode="json"))
        console.print_json(decision.model_dump_json(indent=2))
        if decision.selected_deployment_id is None:
            raise typer.Exit(code=1)
        return

    mock_adapter = MockProviderAdapter()
    live_adapter = LiteLLMAdapter()
    executor = FallbackExecutor(
        registry,
        catalog,
        mock_adapter,
        adapter_resolver=lambda prov: mock_adapter if prov == "mock" else live_adapter,
    )
    try:
        result = asyncio.run(executor.execute(policy, [ChatMessage(role="user", content=prompt)]))
    except FallbackExhaustedError as exc:
        repo.save_routing_trace(exc.trace.model_dump(mode="json"))
        console.print(f"[red]Routing failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    repo.save_routing_trace(result.trace.model_dump(mode="json"))
    console.print(
        Panel(
            f"Selected: {result.response.deployment_id} ({result.response.provider})\n"
            f"Trace ID: {result.trace.trace_id}\n"
            f"Fallback Triggered: {result.fallback_triggered}\n"
            f"Reason: {result.trace.selection_reason}\n"
            f"Response: {result.response.content}",
            title=f"Routed Execution ({policy})",
        )
    )


@report_app.command("export")
def report_export(
    fmt: Annotated[
        str, typer.Option("--format", "-f", help="Export format: json or markdown.")
    ] = "json",
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output file path.")] = None,
    db_url: Annotated[str | None, typer.Option("--db-url", help="SQLite/SQLAlchemy URL.")] = None,
) -> None:
    """Export stored benchmark history in JSON or Markdown format."""
    settings = get_settings()
    repo = _storage(db_url, settings)
    runs = repo.list_benchmark_runs(limit=100)

    normalized = fmt.strip().lower()
    if normalized == "json":
        rendered = json.dumps({"runs": runs}, indent=2)
    elif normalized in {"md", "markdown"}:
        lines = [
            "# LLMRoute Benchmark History",
            "",
            "| Run ID | Suite | Deployment | Mode | Score | Reliability |",
            "|---|---|---|---|---:|---:|",
        ]
        for run in runs:
            score = f"{run['overall_score']:.3f}" if run["overall_score"] is not None else "n/a"
            rel = f"{run['reliability_rate']:.1%}" if run["reliability_rate"] is not None else "n/a"
            lines.append(
                f"| {run['run_id']} | {run['suite_id']} | {run['deployment_id']} | "
                f"{run['result_mode']} | {score} | {rel} |"
            )
        rendered = "\n".join(lines) + "\n"
    else:
        console.print(f"[red]Unsupported export format {fmt!r}. Use json or markdown.[/red]")
        raise typer.Exit(code=1)

    if output is not None:
        output.write_text(rendered, encoding="utf-8")
        console.print(f"Exported {len(runs)} run(s) to {output}")
    else:
        console.print(rendered)


@app.command("serve")
def serve(
    host: Annotated[
        str | None, typer.Option("--host", help="Bind host (default 127.0.0.1).")
    ] = None,
    port: Annotated[int | None, typer.Option("--port", help="Bind port (default 8000).")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c", help="YAML config path.")] = None,
) -> None:
    """Launch the FastAPI LLMRoute HTTP gateway."""
    settings = get_settings()
    if config is not None:
        settings = settings.model_copy(update={"config_path": config})
    bind_host = host or settings.host
    bind_port = port or settings.port
    fastapi_app = create_app(settings=settings)
    uvicorn.run(fastapi_app, host=bind_host, port=bind_port)


@app.command("demo")
def demo() -> None:
    """Run an offline deterministic demonstration using MockProviderAdapter (no API keys)."""
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    registry = ModelRegistry.from_yaml(
        f"""
models:
  - model_id: gpt-4o-mini
    provider: mock
    deployment_id: mock-fast-json
    context_window: 128000
    max_output_tokens: 16384
    pricing: {{input_per_1m_tokens_usd: 0.15, output_per_1m_tokens_usd: 0.60}}
    declared_capabilities:
      structured_output: true
      json_schema: true
      instruction_following: true
    verified_capabilities:
      structured_output: true
      json_schema: true
      instruction_following: true
    benchmark_scores: {{structured_extraction: 0.95}}
    latency_stats: {{median_ms: 95.0, p95_ms: 160.0}}
    reliability_stats: {{success_rate: 0.995, sample_size: 25}}
    last_verified_at: "{now.isoformat()}"

  - model_id: gpt-4o
    provider: mock
    deployment_id: mock-premium-json
    context_window: 128000
    max_output_tokens: 16384
    pricing: {{input_per_1m_tokens_usd: 2.50, output_per_1m_tokens_usd: 10.00}}
    declared_capabilities:
      structured_output: true
      json_schema: true
      instruction_following: true
    verified_capabilities:
      structured_output: true
      json_schema: true
      instruction_following: true
    benchmark_scores: {{structured_extraction: 0.98}}
    latency_stats: {{median_ms: 340.0, p95_ms: 520.0}}
    reliability_stats: {{success_rate: 0.990, sample_size: 40}}
    last_verified_at: "{now.isoformat()}"

  - model_id: gpt-4o-unverified
    provider: openai
    deployment_id: openai-unverified
    api_key_env: OPENAI_API_KEY
    context_window: 128000
    max_output_tokens: 16384
    pricing: {{input_per_1m_tokens_usd: 2.50, output_per_1m_tokens_usd: 10.00}}
    declared_capabilities: {{structured_output: true, json_schema: true}}

  - model_id: local-small
    provider: mock
    deployment_id: mock-no-schema
    context_window: 32000
    max_output_tokens: 4096
    pricing: {{input_per_1m_tokens_usd: 0.05, output_per_1m_tokens_usd: 0.10}}
    declared_capabilities: {{structured_output: true, json_schema: true}}
    verified_capabilities: {{structured_output: true, json_schema: false}}
    benchmark_scores: {{structured_extraction: 0.72}}
    latency_stats: {{median_ms: 60.0}}
    reliability_stats: {{success_rate: 0.92, sample_size: 20}}
    last_verified_at: "{now.isoformat()}"
"""
    )

    policy = RoutingPolicy(
        required_capabilities=["structured_output", "json_schema"],
        minimum_quality=0.90,
        estimated_request_budget_usd=0.02,
        benchmark_max_age_hours=168,
        minimum_benchmark_samples=10,
        strategy=RankingStrategy.BALANCED,
        weights=PolicyWeights(quality=0.40, cost=0.30, latency=0.20, reliability=0.10),
        max_attempts=3,
        allow_unverified_models=False,
    )
    catalog = PolicyCatalog({"structured_extraction": policy})

    console.print(
        Panel(
            "All inference and benchmark metrics below use deterministic "
            "[bold]MockProviderAdapter[/bold] fixtures.\n"
            "Simulated results do NOT represent live commercial LLM performance.",
            title="[SIMULATED OFFLINE DEMO]",
            border_style="yellow",
        )
    )

    router = RouterEngine(registry, catalog)
    preview = router.preview_route("structured_extraction", RouteConstraints(now=now))
    console.print(f"[bold cyan]Stage 1-3 Winner:[/bold cyan] {preview.selected_deployment_id}")
    console.print(f"[bold]Explanation:[/bold] {preview.trace.selection_reason}")

    rej_table = Table(title="Rejected Candidates")
    rej_table.add_column("Deployment ID", style="red", no_wrap=True)
    rej_table.add_column("Stage", no_wrap=True)
    rej_table.add_column("Reason")
    for rej in preview.trace.rejected_candidates:
        rej_table.add_row(rej.deployment_id, rej.stage.value, f"{rej.code}: {rej.message}")
    console.print(rej_table)

    # Demonstrate Stage 5 capability-aware fallback when primary hits simulated 429 rate limit.
    fallback_adapter = MockProviderAdapter(
        scenarios={
            "mock-fast-json": MockScenario(
                error_code=ProviderErrorCode.RATE_LIMIT,
                error_message="Simulated 429 rate limit",
                retryable=True,
                status_code=429,
            ),
            "mock-premium-json": MockScenario(
                content='{"invoice_id": "INV-402", "total_usd": 199.5}',
                simulated_latency_ms=340.0,
            ),
        }
    )
    executor = FallbackExecutor(registry, catalog, fallback_adapter)
    exec_result = asyncio.run(
        executor.execute(
            "structured_extraction",
            [ChatMessage(role="user", content="Extract invoice INV-402 ($199.50)")],
            constraints=RouteConstraints(now=now),
            response_format={"type": "json_object"},
        )
    )
    console.print(
        f"[bold green]Stage 5 Fallback Recovery:[/bold green] "
        f"attempted {[a.deployment_id for a in exec_result.attempts]} -> "
        f"succeeded on [bold]{exec_result.response.deployment_id}[/bold] "
        f"with output {exec_result.response.content}"
    )

    suite = load_benchmark_suite("structured-output")

    class _DemoBaselineAdapter:
        async def generate(self, request: ProviderRequest) -> ProviderResponse:
            prompt_text = request.messages[-1].content
            if "invoice_id" in prompt_text:
                content = '{"invoice_id": "INV-402", "total_usd": 199.5}'
            elif "status='ok'" in prompt_text:
                content = '{"status": "ok"}'
            else:
                content = "READY"
            latency = 95.0 if request.deployment_id == "mock-fast-json" else 340.0
            usage = TokenUsage(input_tokens=120, output_tokens=45)
            return ProviderResponse(
                deployment_id=request.deployment_id,
                model_id=request.model_id,
                provider=request.provider,
                content=content,
                usage=usage,
                latency_ms=latency,
                estimated_cost_usd=request.estimate_cost_usd(usage),
                cost_source=CostSource.SIMULATED,
                finish_reason="stop",
            )

    baseline_report = asyncio.run(
        evaluate_routing_baselines(
            registry,
            RoutingPolicy(
                required_capabilities=["structured_output"],
                minimum_quality=0.90,
                allow_unverified_models=False,
            ),
            suite,
            _DemoBaselineAdapter(),
            policy_name="structured_extraction",
            now=now,
        )
    )
    console.print(format_baseline_report_markdown(baseline_report))
