"""LiteLLM asynchronous provider adapter with normalized errors and cost tracking."""

import json
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlparse

import litellm

from llmroute.providers.base import (
    CostSource,
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
    ProviderResponse,
    TokenUsage,
    ToolCall,
)

# Force bundled local pricing map by default for deterministic offline cost lookup.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

CompletionCallable = Callable[..., Awaitable[Any]]


def _resolve_litellm_model(provider: str, model_id: str) -> str:
    """Build the model string expected by LiteLLM, preserving explicit provider prefixes."""
    if "/" in model_id:
        return model_id
    if provider.lower() in {"openai", "mock"}:
        return model_id
    return f"{provider}/{model_id}"


def _validate_api_base(api_base: str | None, deployment_id: str) -> str | None:
    if api_base is None:
        return None
    parsed = urlparse(api_base)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ProviderError(
            code=ProviderErrorCode.INVALID_RESPONSE,
            message="Configured api_base must be a valid http or https URL.",
            retryable=False,
            deployment_id=deployment_id,
        )
    hostname = (parsed.hostname or "").lower()
    if hostname in {"169.254.169.254", "metadata.google.internal"} or hostname.startswith(
        "169.254."
    ):
        raise ProviderError(
            code=ProviderErrorCode.INVALID_RESPONSE,
            message="Configured api_base points to a blocked link-local/metadata host.",
            retryable=False,
            deployment_id=deployment_id,
        )
    return api_base


def _classify_exception(exc: Exception, deployment_id: str) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc

    status_code = getattr(exc, "status_code", None)
    exc_name = type(exc).__name__.lower()
    msg = str(exc) or type(exc).__name__

    if "ratelimit" in exc_name or status_code == 429:
        return ProviderError(
            ProviderErrorCode.RATE_LIMIT,
            msg,
            retryable=True,
            deployment_id=deployment_id,
            status_code=429,
        )
    if "timeout" in exc_name or isinstance(exc, TimeoutError):
        return ProviderError(
            ProviderErrorCode.TIMEOUT,
            msg,
            retryable=True,
            deployment_id=deployment_id,
            status_code=status_code if isinstance(status_code, int) else 408,
        )
    if "authentication" in exc_name or status_code in {401, 403}:
        return ProviderError(
            ProviderErrorCode.AUTH_ERROR,
            msg,
            retryable=False,
            deployment_id=deployment_id,
            status_code=status_code if isinstance(status_code, int) else 401,
        )
    if "contextwindow" in exc_name or "context length" in msg.lower():
        return ProviderError(
            ProviderErrorCode.CONTEXT_OVERFLOW,
            msg,
            retryable=False,
            deployment_id=deployment_id,
            status_code=status_code if isinstance(status_code, int) else 400,
        )
    if any(
        token in exc_name
        for token in ("serviceunavailable", "apiconnection", "internalserver", "badgateway")
    ) or (isinstance(status_code, int) and status_code >= 500):
        return ProviderError(
            ProviderErrorCode.UNAVAILABLE,
            msg,
            retryable=True,
            deployment_id=deployment_id,
            status_code=status_code if isinstance(status_code, int) else 503,
        )
    return ProviderError(
        ProviderErrorCode.UNKNOWN,
        msg,
        retryable=False,
        deployment_id=deployment_id,
        status_code=status_code if isinstance(status_code, int) else None,
    )


def _extract_tool_calls(message: Any, deployment_id: str) -> list[ToolCall]:
    raw_calls = getattr(message, "tool_calls", None)
    if not raw_calls:
        return []

    parsed_calls: list[ToolCall] = []
    for idx, call in enumerate(raw_calls):
        fn = getattr(call, "function", None)
        name = getattr(fn, "name", None) if fn is not None else None
        raw_args = getattr(fn, "arguments", "{}") if fn is not None else "{}"
        call_id = str(getattr(call, "id", f"call_{idx}"))

        if not name:
            raise ProviderError(
                ProviderErrorCode.INVALID_RESPONSE,
                "Provider returned a tool call without a function name.",
                retryable=False,
                deployment_id=deployment_id,
            )

        if isinstance(raw_args, dict):
            arguments = raw_args
        elif isinstance(raw_args, str):
            try:
                loaded = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                raise ProviderError(
                    ProviderErrorCode.INVALID_RESPONSE,
                    f"Provider returned malformed JSON tool arguments: {exc}",
                    retryable=False,
                    deployment_id=deployment_id,
                ) from exc
            if not isinstance(loaded, dict):
                raise ProviderError(
                    ProviderErrorCode.INVALID_RESPONSE,
                    "Tool arguments JSON must decode to an object.",
                    retryable=False,
                    deployment_id=deployment_id,
                )
            arguments = loaded
        else:
            raise ProviderError(
                ProviderErrorCode.INVALID_RESPONSE,
                "Unsupported tool arguments payload type.",
                retryable=False,
                deployment_id=deployment_id,
            )

        parsed_calls.append(ToolCall(id=call_id, name=str(name), arguments=arguments))
    return parsed_calls


class LiteLLMAdapter:
    """Unified async adapter delegating provider transport and cost lookup to LiteLLM."""

    def __init__(
        self,
        *,
        acompletion_fn: CompletionCallable | None = None,
        cost_fn: Callable[..., float] | None = None,
    ) -> None:
        self._acompletion = acompletion_fn or litellm.acompletion
        self._completion_cost = cost_fn or litellm.completion_cost

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        """Execute an async completion via LiteLLM and return a normalized response."""
        api_base = _validate_api_base(request.api_base, request.deployment_id)
        litellm_model = _resolve_litellm_model(request.provider, request.model_id)

        kwargs: dict[str, Any] = {
            "model": litellm_model,
            "messages": [msg.model_dump() for msg in request.messages],
            "temperature": request.temperature,
            "timeout": request.timeout_seconds,
        }
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens
        if request.response_format is not None:
            kwargs["response_format"] = request.response_format
        if request.tools is not None:
            kwargs["tools"] = request.tools
        if request.api_key is not None:
            kwargs["api_key"] = request.api_key
        if api_base is not None:
            kwargs["api_base"] = api_base

        started = time.perf_counter()
        try:
            raw_response = await self._acompletion(**kwargs)
        except Exception as exc:
            raise _classify_exception(exc, request.deployment_id) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        choices = getattr(raw_response, "choices", None)
        if not choices:
            raise ProviderError(
                ProviderErrorCode.INVALID_RESPONSE,
                "Provider response contained no choices.",
                retryable=False,
                deployment_id=request.deployment_id,
            )

        first_choice = choices[0]
        message = getattr(first_choice, "message", None)
        if message is None:
            raise ProviderError(
                ProviderErrorCode.INVALID_RESPONSE,
                "Provider response choice missing message payload.",
                retryable=False,
                deployment_id=request.deployment_id,
            )

        content = getattr(message, "content", None) or ""
        tool_calls = _extract_tool_calls(message, request.deployment_id)
        finish_reason = getattr(first_choice, "finish_reason", None)

        raw_usage = getattr(raw_response, "usage", None)
        usage = TokenUsage(
            input_tokens=int(getattr(raw_usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(raw_usage, "completion_tokens", 0) or 0),
        )
        estimated_cost = request.estimate_cost_usd(usage)

        reported_cost: float | None = None
        try:
            computed = float(self._completion_cost(completion_response=raw_response))
            if computed >= 0.0:
                reported_cost = computed
        except Exception:
            reported_cost = None

        return ProviderResponse(
            deployment_id=request.deployment_id,
            model_id=request.model_id,
            provider=request.provider,
            content=str(content),
            tool_calls=tool_calls,
            usage=usage,
            latency_ms=latency_ms,
            estimated_cost_usd=estimated_cost,
            reported_cost_usd=reported_cost,
            cost_source=CostSource.REPORTED if reported_cost is not None else CostSource.ESTIMATED,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
        )
