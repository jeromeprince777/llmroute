"""FastAPI routing gateway and OpenAI-compatible inference server."""

from llmroute.api.app import create_app

__all__ = ["create_app"]
