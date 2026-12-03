"""Command-line interface entrypoint for LLMRoute."""

import typer
from rich.console import Console

from llmroute import __version__

app = typer.Typer(
    name="llmroute",
    help="Evidence-based LLM routing engine powered by LiteLLM.",
    no_args_is_help=True,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"llmroute {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the LLMRoute version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """LLMRoute CLI root command."""
    _ = version
