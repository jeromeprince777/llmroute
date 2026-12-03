"""Package execution helpers for LLMRoute."""

from llmroute.cli import app


def run() -> None:
    """Invoke the Typer CLI application."""
    app()


if __name__ == "__main__":
    run()
