"""YAML routing policy loader and lookup catalog."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from llmroute.schemas.policy import PolicyConfigDocument, RoutingPolicy


class PolicyError(ValueError):
    """Raised when routing policies cannot be loaded, validated, or resolved."""


class PolicyCatalog:
    """In-memory catalog of named routing policies."""

    def __init__(self, policies: dict[str, RoutingPolicy]) -> None:
        self._policies = dict(policies)

    @classmethod
    def from_yaml(cls, content: str) -> "PolicyCatalog":
        """Parse and validate routing policies from YAML text."""
        try:
            raw = yaml.safe_load(content)
        except yaml.YAMLError as exc:
            raise PolicyError(f"Invalid YAML syntax in routing policies: {exc}") from exc

        if raw is None:
            return cls({})
        if not isinstance(raw, dict):
            raise PolicyError("Routing policy YAML root must be a mapping.")

        try:
            doc = PolicyConfigDocument.model_validate(raw)
        except ValidationError as exc:
            raise PolicyError(f"Routing policy validation failed: {exc}") from exc

        return cls(doc.policies)

    @classmethod
    def from_file(cls, path: Path | str) -> "PolicyCatalog":
        """Load and validate routing policies from a YAML file."""
        file_path = Path(path)
        if not file_path.exists():
            raise PolicyError(f"Policy configuration file does not exist: {file_path}")
        return cls.from_yaml(file_path.read_text(encoding="utf-8"))

    def get_policy(self, name: str) -> RoutingPolicy:
        """Return a named policy or raise PolicyError if undefined."""
        try:
            return self._policies[name]
        except KeyError as exc:
            raise PolicyError(f"Unknown routing policy: {name!r}") from exc

    def list_policies(self) -> dict[str, RoutingPolicy]:
        """Return a copy of all configured routing policies."""
        return dict(self._policies)
