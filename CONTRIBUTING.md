# Contributing to LLMRoute

Thank you for contributing to LLMRoute!

## Development Setup

LLMRoute uses `uv` for deterministic dependency management on Python 3.12+.

```bash
uv sync --locked
uv run pytest --cov=llmroute
```

## Quality Checks

Before opening a pull request, verify all checks pass locally:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest --cov=llmroute
uv build
```

## Workflow

1. Create a feature branch from an up-to-date `main` branch (`feat/<issue>-<short-name>`, `fix/<issue>-<short-name>`, or `chore/<issue>-<short-name>`).
2. Follow [Conventional Commits](https://www.conventionalcommits.org/).
3. Add or update unit/integration tests for every change; default tests must run offline without commercial API credentials.
4. Keep documentation and `CHANGELOG.md` updated when behavior or configuration changes.
5. Open a focused pull request referencing the relevant issue (`Closes #<number>`).
