"""YAML model registry loader, validator, and query interface."""

import os
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import ValidationError

from llmroute.schemas.registry import (
    CapabilityStatus,
    LatencyStats,
    ModelDeployment,
    RegistryConfigDocument,
    ReliabilityStats,
)


class RegistryError(ValueError):
    """Raised when a model registry cannot be loaded or queried."""


class ModelRegistry:
    """In-memory registry of model deployments with separated declared vs verified profiles."""

    def __init__(self, deployments: list[ModelDeployment]) -> None:
        self._deployments: dict[str, ModelDeployment] = {}
        for deployment in deployments:
            if deployment.deployment_id in self._deployments:
                raise RegistryError(
                    f"Duplicate deployment_id {deployment.deployment_id!r} in model registry."
                )
            self._deployments[deployment.deployment_id] = deployment

    @classmethod
    def from_yaml(cls, content: str) -> "ModelRegistry":
        """Parse and validate a model registry from a YAML string."""
        try:
            raw = yaml.safe_load(content)
        except yaml.YAMLError as exc:
            raise RegistryError(f"Invalid YAML syntax in model registry: {exc}") from exc

        if raw is None:
            return cls([])
        if not isinstance(raw, dict):
            raise RegistryError("Model registry YAML root must be a mapping.")

        try:
            doc = RegistryConfigDocument.model_validate(raw)
        except ValidationError as exc:
            raise RegistryError(f"Model registry validation failed: {exc}") from exc

        return cls(doc.models)

    @classmethod
    def from_file(cls, path: Path | str) -> "ModelRegistry":
        """Load and validate a model registry from a YAML file on disk."""
        file_path = Path(path)
        if not file_path.exists():
            raise RegistryError(f"Model registry file does not exist: {file_path}")
        return cls.from_yaml(file_path.read_text(encoding="utf-8"))

    def list_deployments(
        self,
        *,
        model_id: str | None = None,
        provider: str | None = None,
        enabled_only: bool = False,
    ) -> list[ModelDeployment]:
        """Return deployments matching optional model, provider, and enabled filters."""
        results: list[ModelDeployment] = []
        for deployment in self._deployments.values():
            if enabled_only and not deployment.enabled:
                continue
            if model_id is not None and deployment.model_id != model_id:
                continue
            if provider is not None and deployment.provider != provider:
                continue
            results.append(deployment)
        return results

    def get_deployment(self, deployment_id: str) -> ModelDeployment:
        """Retrieve a deployment by its unique deployment identifier."""
        try:
            return self._deployments[deployment_id]
        except KeyError as exc:
            raise RegistryError(f"Unknown deployment_id: {deployment_id!r}") from exc

    def resolve_api_key(
        self,
        deployment_id: str,
        environ: Mapping[str, str] | None = None,
    ) -> str | None:
        """Look up the provider credential from environment variables without storing it."""
        deployment = self.get_deployment(deployment_id)
        if deployment.api_key_env is None:
            return None
        env = environ if environ is not None else os.environ
        value = env.get(deployment.api_key_env)
        return value if value else None

    def resolve_api_base(
        self,
        deployment_id: str,
        environ: Mapping[str, str] | None = None,
    ) -> str | None:
        """Look up an optional custom API base URL from configured environment variable."""
        deployment = self.get_deployment(deployment_id)
        if deployment.api_base_env is None:
            return None
        env = environ if environ is not None else os.environ
        value = env.get(deployment.api_base_env)
        return value if value else None

    def record_verification(
        self,
        deployment_id: str,
        *,
        verified_capabilities: dict[str, CapabilityStatus],
        benchmark_scores: dict[str, float] | None = None,
        latency_stats: LatencyStats | None = None,
        reliability_stats: ReliabilityStats | None = None,
        verified_at: datetime | None = None,
    ) -> ModelDeployment:
        """Update verified evidence for a deployment without mutating declared claims."""
        existing = self.get_deployment(deployment_id)
        merged_verified = {**existing.verified_capabilities, **verified_capabilities}
        merged_scores = (
            {**existing.benchmark_scores, **benchmark_scores}
            if benchmark_scores is not None
            else dict(existing.benchmark_scores)
        )
        updated = existing.model_copy(
            update={
                "verified_capabilities": merged_verified,
                "benchmark_scores": merged_scores,
                "latency_stats": latency_stats or existing.latency_stats,
                "reliability_stats": reliability_stats or existing.reliability_stats,
                "last_verified_at": verified_at or existing.last_verified_at,
            }
        )
        self._deployments[deployment_id] = updated
        return updated
