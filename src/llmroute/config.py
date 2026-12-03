"""Runtime configuration settings for LLMRoute."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables with safe defaults."""

    model_config = SettingsConfigDict(
        env_prefix="LLMROUTE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = Field(default="127.0.0.1", description="Default bind host (localhost for safety).")
    port: int = Field(default=8000, ge=1, le=65535, description="HTTP server port.")
    database_url: str = Field(
        default="sqlite:///./llmroute.db",
        description="SQLAlchemy database URL for benchmark history and routing traces.",
    )
    config_path: Path = Field(
        default=Path("config.example.yaml"),
        description="Path to the YAML model registry and policy configuration file.",
    )
    api_key: str | None = Field(
        default=None,
        description="Optional bearer token for HTTP gateway authentication.",
    )
    log_raw_prompts: bool = Field(
        default=False,
        description="Never log or persist raw prompts/responses unless explicitly enabled.",
    )
    allow_paid_benchmarks: bool = Field(
        default=False,
        description="Require explicit authorization before running paid external benchmarks.",
    )
    max_request_bytes: int = Field(
        default=1_048_576,
        ge=1024,
        description="Maximum HTTP request payload size in bytes.",
    )
    max_concurrency: int = Field(
        default=16,
        ge=1,
        description="Maximum concurrent provider/benchmark requests.",
    )


def get_settings() -> Settings:
    """Return an initialized Settings instance from the current environment."""
    return Settings()
