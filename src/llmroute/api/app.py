"""FastAPI application factory, middleware, and shared gateway state."""

import asyncio
import hmac
from dataclasses import dataclass, field
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

from llmroute import __version__
from llmroute.api.routes import router as api_router
from llmroute.config import Settings, get_settings
from llmroute.core.policy import PolicyCatalog
from llmroute.core.registry import ModelRegistry
from llmroute.providers import LiteLLMAdapter, MockProviderAdapter, ProviderAdapter
from llmroute.storage import StorageRepository, create_db_engine, init_db


@dataclass
class GatewayMetrics:
    """In-memory operational counters exposed via GET /metrics."""

    requests_total: int = 0
    route_previews_total: int = 0
    completions_total: int = 0
    fallbacks_total: int = 0
    errors_total: int = 0
    benchmarks_started_total: int = 0
    routing_overhead_ms_sum: float = 0.0
    routing_overhead_samples: int = 0

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable operational metrics snapshot."""
        avg_overhead = (
            self.routing_overhead_ms_sum / self.routing_overhead_samples
            if self.routing_overhead_samples > 0
            else 0.0
        )
        return {
            "requests_total": self.requests_total,
            "route_previews_total": self.route_previews_total,
            "completions_total": self.completions_total,
            "fallbacks_total": self.fallbacks_total,
            "errors_total": self.errors_total,
            "benchmarks_started_total": self.benchmarks_started_total,
            "avg_routing_overhead_ms": round(avg_overhead, 4),
        }


@dataclass
class GatewayState:
    """Dependency container attached to FastAPI app.state."""

    settings: Settings
    registry: ModelRegistry
    policies: PolicyCatalog
    storage: StorageRepository
    mock_adapter: ProviderAdapter
    live_adapter: ProviderAdapter
    concurrency_semaphore: asyncio.Semaphore
    metrics: GatewayMetrics = field(default_factory=GatewayMetrics)

    def resolve_adapter(self, provider: str) -> ProviderAdapter:
        """Select mock or live LiteLLM adapter by provider identifier."""
        if provider == "mock":
            return self.mock_adapter
        return self.live_adapter


def verify_api_key(
    request: Request,
    authorization: str | None = Header(default=None),
) -> None:
    """Enforce optional bearer token authentication using constant-time comparison."""
    state: GatewayState = request.app.state.gateway
    expected_key = state.settings.api_key
    if not expected_key:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token.",
        )
    token = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(token, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )


def create_app(
    *,
    settings: Settings | None = None,
    registry: ModelRegistry | None = None,
    policies: PolicyCatalog | None = None,
    storage: StorageRepository | None = None,
    mock_adapter: ProviderAdapter | None = None,
    live_adapter: ProviderAdapter | None = None,
) -> FastAPI:
    """Build and configure the FastAPI gateway application."""
    cfg = settings or get_settings()

    if registry is None:
        active_registry = (
            ModelRegistry.from_file(cfg.config_path)
            if cfg.config_path.exists()
            else ModelRegistry([])
        )
    else:
        active_registry = registry

    if policies is None:
        active_policies = (
            PolicyCatalog.from_file(cfg.config_path)
            if cfg.config_path.exists()
            else PolicyCatalog({})
        )
    else:
        active_policies = policies

    if storage is None:
        engine = create_db_engine(cfg.database_url)
        init_db(engine)
        active_storage = StorageRepository(engine)
    else:
        active_storage = storage

    gateway_state = GatewayState(
        settings=cfg,
        registry=active_registry,
        policies=active_policies,
        storage=active_storage,
        mock_adapter=mock_adapter or MockProviderAdapter(),
        live_adapter=live_adapter or LiteLLMAdapter(),
        concurrency_semaphore=asyncio.Semaphore(cfg.max_concurrency),
    )

    app = FastAPI(
        title="LLMRoute Gateway",
        version=__version__,
        description=(
            "Evidence-based LLM routing engine powered by LiteLLM. "
            "Supports deterministic policy previews, an OpenAI-compatible "
            "`/v1/chat/completions` subset (`model`, `messages`, `temperature`, "
            "`max_tokens`, `response_format`, `tools`; rejects `stream=true`, `n!=1`, "
            "and user-supplied `api_base`/`base_url`), capability benchmarks, and traces."
        ),
    )
    app.state.gateway = gateway_state

    @app.middleware("http")
    async def _enforce_limits_and_metrics(
        request: Request,
        call_next: Any,
    ) -> Response:
        gateway: GatewayState = request.app.state.gateway
        gateway.metrics.requests_total += 1
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > gateway.settings.max_request_bytes:
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={"detail": "Request payload exceeds max_request_bytes limit."},
                    )
            except ValueError:
                pass
        body = await request.body()
        if len(body) > gateway.settings.max_request_bytes:
            return JSONResponse(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                content={"detail": "Request payload exceeds max_request_bytes limit."},
            )
        return await call_next(request)

    app.include_router(api_router)
    app.dependency_overrides[verify_api_key] = verify_api_key
    _ = Depends
    return app
