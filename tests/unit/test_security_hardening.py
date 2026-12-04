"""Security hardening tests for SSRF prevention, payload limits, and redaction."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llmroute.api import create_app
from llmroute.config import Settings
from llmroute.core.policy import PolicyCatalog
from llmroute.core.registry import ModelRegistry
from llmroute.providers import (
    ChatMessage,
    LiteLLMAdapter,
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
    redact_secrets,
)
from llmroute.storage import StorageRepository, create_db_engine, init_db


async def test_litellm_adapter_blocks_cloud_metadata_ssrf() -> None:
    adapter = LiteLLMAdapter()
    for bad_url in (
        "http://169.254.169.254/latest/meta-data",
        "http://metadata.google.internal/computeMetadata/v1/",
        "file:///etc/shadow",
    ):
        req = ProviderRequest(
            deployment_id="dep-ssrf",
            model_id="llama3.2",
            provider="ollama",
            messages=[ChatMessage(role="user", content="hi")],
            api_base=bad_url,
        )
        with pytest.raises(ProviderError) as exc_info:
            await adapter.generate(req)
        assert exc_info.value.code == ProviderErrorCode.INVALID_RESPONSE


def test_gateway_rejects_oversized_body_and_arbitrary_base_url(tmp_path: Path) -> None:
    db = tmp_path / "sec.db"
    engine = create_db_engine(f"sqlite:///{db.as_posix()}")
    init_db(engine)
    app = create_app(
        settings=Settings(_env_file=None, max_request_bytes=1024),  # type: ignore[call-arg]
        registry=ModelRegistry([]),
        policies=PolicyCatalog({}),
        storage=StorageRepository(engine),
    )
    client = TestClient(app)

    ssrf = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "hi"}],
            "api_base": "http://169.254.169.254/",
        },
    )
    assert ssrf.status_code == 422

    too_big = client.post(
        "/v1/route",
        json={"policy": "p" * 1500},
    )
    assert too_big.status_code == 413


def test_dockerfile_runs_as_non_root_and_localhost_compose_defaults() -> None:
    root = Path(__file__).resolve().parents[2]
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    compose = (root / "compose.yaml").read_text(encoding="utf-8")

    assert "USER llmroute" in dockerfile
    assert 'LLMROUTE_LOG_RAW_PROMPTS="false"' in dockerfile
    assert "127.0.0.1:8000:8000" in compose
    assert "no-new-privileges:true" in compose

    sample = "Authorization: Bearer super-secret-jwt api_key=my_secret_value"
    redacted = redact_secrets(sample)
    assert "super-secret-jwt" not in redacted
    assert "my_secret_value" not in redacted
