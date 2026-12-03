"""Contract tests verifying MockProviderAdapter and LiteLLMAdapter share identical semantics."""

from types import SimpleNamespace

import pytest

from llmroute.providers import (
    ChatMessage,
    LiteLLMAdapter,
    MockProviderAdapter,
    MockScenario,
    ProviderAdapter,
    ProviderRequest,
)


async def _fake_acompletion(**_kwargs: object) -> SimpleNamespace:
    msg = SimpleNamespace(content='{"ok": true}', tool_calls=[])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
    )


@pytest.mark.parametrize(
    "adapter",
    [
        MockProviderAdapter(
            default_scenario=MockScenario(
                content='{"ok": true}',
                input_tokens=20,
                output_tokens=10,
            )
        ),
        LiteLLMAdapter(
            acompletion_fn=_fake_acompletion,
            cost_fn=lambda **_kwargs: 0.0001,
        ),
    ],
)
async def test_provider_adapter_contract(adapter: ProviderAdapter) -> None:
    assert isinstance(adapter, ProviderAdapter)
    request = ProviderRequest(
        deployment_id="dep-contract",
        model_id="gpt-4o-mini",
        provider="openai",
        messages=[ChatMessage(role="user", content="Return ok JSON")],
        pricing_input_per_1m=0.15,
        pricing_output_per_1m=0.60,
    )
    response = await adapter.generate(request)

    assert response.deployment_id == "dep-contract"
    assert response.content == '{"ok": true}'
    assert response.usage.input_tokens == 20
    assert response.usage.output_tokens == 10
    assert response.usage.total_tokens == 30
    assert response.latency_ms >= 0.0
    assert response.estimated_cost_usd >= 0.0
