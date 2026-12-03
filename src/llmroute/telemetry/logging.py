"""Secret-redacted structured JSON logging for LLMRoute."""

import json
import logging
from datetime import UTC, datetime
from typing import Any

from llmroute.providers.base import redact_secrets

_ALWAYS_REDACTED_KEYS = frozenset({"authorization", "api_key", "token", "secret", "password"})
_PROMPT_KEYS = frozenset({"prompt", "messages", "raw_response", "response_text"})


def sanitize_log_dict(
    data: dict[str, Any],
    *,
    log_raw_prompts: bool = False,
) -> dict[str, Any]:
    """Redact secrets and optionally strip raw prompt/response fields from structured log data."""
    cleaned: dict[str, Any] = {}
    for key, val in data.items():
        lowered = key.lower()
        if lowered in _ALWAYS_REDACTED_KEYS:
            cleaned[key] = "[REDACTED]"
        elif not log_raw_prompts and lowered in _PROMPT_KEYS:
            cleaned[key] = "[OMITTED_RAW_PAYLOAD]"
        elif isinstance(val, dict):
            cleaned[key] = sanitize_log_dict(val, log_raw_prompts=log_raw_prompts)
        elif isinstance(val, str):
            cleaned[key] = redact_secrets(val)
        else:
            cleaned[key] = val
    return cleaned


class RedactingJsonFormatter(logging.Formatter):
    """JSON log formatter redacting secrets and raw prompts by default."""

    def __init__(self, *, log_raw_prompts: bool = False) -> None:
        super().__init__()
        self._log_raw_prompts = log_raw_prompts

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        extra = getattr(record, "llmroute_fields", None)
        if isinstance(extra, dict):
            payload["fields"] = sanitize_log_dict(
                extra,
                log_raw_prompts=self._log_raw_prompts,
            )
        return json.dumps(payload, default=str)


def configure_logging(
    *,
    level: str = "INFO",
    log_raw_prompts: bool = False,
    logger_name: str = "llmroute",
) -> logging.Logger:
    """Configure a structured JSON logger with secret redaction."""
    logger = logging.getLogger(logger_name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(RedactingJsonFormatter(log_raw_prompts=log_raw_prompts))
    logger.addHandler(handler)
    logger.propagate = False
    return logger
