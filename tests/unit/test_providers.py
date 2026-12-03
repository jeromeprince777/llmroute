"""Unit tests for mock provider, LiteLLM adapter, error classification, and redaction."""

from types import SimpleNamespace

import pytest
from litellm.exceptions import (
    AuthenticationError,
    ContextWindowExceededError,
    RateLimitError,
)

from llmroute.providers import (
    ChatMessage,
    CostSource,
    LiteLLMAdapter,
    MockProviderAdapter,
    MockScenario,
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
    ToolCall,
    redact_secrets,
)


def _sample_request(
    *,
    provider: str = "mock",
    model_id: str = "gpt-4o-mini",
    deployment_id: str = "mock-1",
    api_key: str | None = None,
    api_base: str | None = None,
) -> ProviderRequest:
    return ProviderRequest(
        deployment_id=deployment_id,
        model_id=model_id,
        provider=provider,
        messages=[ChatMessage(role="user", content="Extract invoice JSON")],
        api_key=api_key,
        api_base=api_base,
        pricing_input_per_1m=1.0,
        pricing_output_per_1m=2.0,
    )


def test_secret_redaction_strips_keys_and_bearer_headers() -> None:
    raw = "Auth failed with Bearer abc123.def456 and sk-proj-supersecretkey123456"
    clean = redact_secrets(raw)
    assert "abc123.def456" not in clean
    assert "supersecretkey123456" not in clean
    assert "[REDACTED]" in clean


async def test_mock_adapter_sequence_and_simulated_cost() -> None:
    adapter = MockProviderAdapter(
        scenarios={
            "mock-1": [
                MockScenario(
                    error_code=ProviderErrorCode.RATE_LIMIT,
                    error_message="429 too many requests",
                    retryable=True,
                    status_code=429,
                ),
                MockScenario(
                    content='{"amount": 42}',
                    tool_calls=[ToolCall(id="tc-1", name="save", arguments={"amount": 42})],
                    input_tokens=500_000,
                    output_tokens=250_000,
                    simulated_latency_ms=18.5,
                ),
            ]
        }
    )

    req = _sample_request()
    with pytest.raises(ProviderError) as exc_info:
        await adapter.generate(req)
    assert exc_info.value.code == ProviderErrorCode.RATE_LIMIT
    assert exc_info.value.retryable is True

    resp = await adapter.generate(req)
    assert resp.content == '{"amount": 42}'
    assert resp.tool_calls[0].name == "save"
    assert resp.cost_source == CostSource.SIMULATED
    assert resp.estimated_cost_usd == pytest.approx(1.0)
    assert resp.latency_ms == pytest.approx(18.5)


async def test_litellm_adapter_ollama_formatting_and_cost() -> None:
    captured_kwargs: dict[str, object] = {}

    async def fake_acompletion(**kwargs: object) -> SimpleNamespace:
        captured_kwargs.update(kwargs)
        fn = SimpleNamespace(name="lookup_order", arguments='{"order_id": "A-10"}')
        tool_call = SimpleNamespace(id="call_1", function=fn)
        msg = SimpleNamespace(content="", tool_calls=[tool_call])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=500),
        )

    adapter = LiteLLMAdapter(
        acompletion_fn=fake_acompletion,
        cost_fn=lambda **_kwargs: 0.0025,
    )
    req = _sample_request(
        provider="ollama",
        model_id="llama3.2:3b",
        deployment_id="local-ollama",
        api_base="http://127.0.0.1:11434",
    )
    resp = await adapter.generate(req)

    assert captured_kwargs["model"] == "ollama/llama3.2:3b"
    assert captured_kwargs["api_base"] == "http://127.0.0.1:11434"
    assert resp.tool_calls[0].arguments == {"order_id": "A-10"}
    assert resp.reported_cost_usd == pytest.approx(0.0025)
    assert resp.cost_source == CostSource.REPORTED


_FAKE_SK = "sk-" + "1234567890abcdef123456"


@pytest.mark.parametrize(
    ("exc", "expected_code", "expected_retryable"),
    [
        (
            RateLimitError(
                message="Rate limit with Bearer secret-token-999",
                llm_provider="openai",
                model="gpt-4o",
            ),
            ProviderErrorCode.RATE_LIMIT,
            True,
        ),
        (
            AuthenticationError(
                message=f"Invalid key {_FAKE_SK}",
                llm_provider="openai",
                model="gpt-4o",
            ),
            ProviderErrorCode.AUTH_ERROR,
            False,
        ),
        (
            ContextWindowExceededError(
                message="Context length exceeded",
                llm_provider="openai",
                model="gpt-4o",
            ),
            ProviderErrorCode.CONTEXT_OVERFLOW,
            False,
        ),
        (TimeoutError("Request timed out"), ProviderErrorCode.TIMEOUT, True),
    ],
)
async def test_litellm_adapter_normalizes_and_redacts_errors(
    exc: Exception,
    expected_code: ProviderErrorCode,
    expected_retryable: bool,
) -> None:
    async def failing_acompletion(**_kwargs: object) -> object:
        raise exc

    adapter = LiteLLMAdapter(acompletion_fn=failing_acompletion)
    with pytest.raises(ProviderError) as exc_info:
        await adapter.generate(_sample_request(provider="openai", deployment_id="openai-1"))

    assert exc_info.value.code == expected_code
    assert exc_info.value.retryable is expected_retryable
    assert "secret-token-999" not in exc_info.value.message
    assert _FAKE_SK not in exc_info.value.message


async def test_litellm_adapter_rejects_invalid_api_base_and_malformed_tool_json() -> None:
    adapter = LiteLLMAdapter()
    bad_url_req = _sample_request(provider="ollama", api_base="file:///etc/passwd")
    with pytest.raises(ProviderError) as exc_info:
        await adapter.generate(bad_url_req)
    assert exc_info.value.code == ProviderErrorCode.INVALID_RESPONSE

    async def bad_tool_acompletion(**_kwargs: object) -> SimpleNamespace:
        fn = SimpleNamespace(name="extract", arguments="{not-valid-json")
        msg = SimpleNamespace(content="", tool_calls=[SimpleNamespace(id="c1", function=fn)])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    adapter_bad_tool = LiteLLMAdapter(acompletion_fn=bad_tool_acompletion)
    with pytest.raises(ProviderError) as tool_exc:
        await adapter_bad_tool.generate(_sample_request(provider="openai"))
    assert tool_exc.value.code == ProviderErrorCode.INVALID_RESPONSE


async def test_mock_register_and_litellm_unavailable_and_estimated_cost() -> None:
    mock = MockProviderAdapter()
    mock.register_scenario("dyn-1", MockScenario(content="updated", simulated_latency_ms=5.0))
    resp = await mock.generate(_sample_request(deployment_id="dyn-1"))
    assert resp.content == "updated"

    async def unavailable_acompletion(**_kwargs: object) -> object:
        err = RuntimeError("upstream down")
        err.status_code = 503  # type: ignore[attr-defined]
        raise err

    adapter_down = LiteLLMAdapter(acompletion_fn=unavailable_acompletion)
    with pytest.raises(ProviderError) as down_exc:
        await adapter_down.generate(_sample_request(provider="openai"))
    assert down_exc.value.code == ProviderErrorCode.UNAVAILABLE
    assert down_exc.value.retryable is True

    async def ok_no_cost_acompletion(**_kwargs: object) -> SimpleNamespace:
        msg = SimpleNamespace(content="ok", tool_calls=[])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=0),
        )

    def failing_cost(**_kwargs: object) -> float:
        raise ValueError("unknown custom model")

    adapter_est = LiteLLMAdapter(
        acompletion_fn=ok_no_cost_acompletion,
        cost_fn=failing_cost,
    )
    est_resp = await adapter_est.generate(
        _sample_request(provider="openai", model_id="custom/local")
    )
    assert est_resp.cost_source == CostSource.ESTIMATED
    assert est_resp.reported_cost_usd is None
    assert est_resp.estimated_cost_usd == pytest.approx(1.0)
