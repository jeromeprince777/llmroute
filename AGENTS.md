# AGENTS.md — LLMRoute Repository Conventions

## Overview

LLMRoute is an open-source, evidence-based LLM routing engine powered by LiteLLM.
It selects models using application-specific benchmarks, empirically verified capabilities,
estimated inference cost, latency, and reliability—producing deterministic, explainable routing traces.

## Architectural Principles

1. **Differentiation**: Never duplicate LiteLLM Proxy's generic load balancing or RouteLLM's black-box preference classifiers. LLMRoute owns capability verification, deterministic multi-stage filtering, explainable ranking, and capability-aware fallback.
2. **Declared vs Verified Capabilities**: Never treat provider-declared marketing claims or unknown capability fields as verified support.
3. **Offline-First & Credential-Safe**: All default tests and `llmroute demo` must run without paid API keys, Redis, or external network access. Paid benchmarks require explicit authorization.
4. **Security by Default**: Bind servers to `127.0.0.1`, disable raw prompt/response logging by default, redact authorization headers and secrets in errors/logs, and never execute model-generated code.
5. **Deterministic Policy Evaluation**: Candidate filtering, min-max normalization (including zero-range and missing-value edge cases), and tie-breaking must be deterministic and inspectable.

## Toolchain & Quality Gates

- Package manager: `uv` (`uv.lock` must be committed and kept in sync).
- Python: `>=3.12` (tested on 3.12 and 3.13 across Linux and Windows).
- Linter/Formatter: `ruff check .` and `ruff format --check .`
- Type checker: `pyright` (standard mode over `src/` and `tests/`)
- Tests & Coverage: `pytest --cov=llmroute` (target >= 85% coverage on core routing, policy, and benchmark modules).
- Build check: `uv build`

## Git & GitHub Workflow

- Follow GitHub Flow with Conventional Commits (`feat(...)`, `fix(...)`, `chore(...)`, `docs(...)`, `test(...)`, `ci(...)`).
- Never push feature work directly to `main` and never bypass failing CI/security checks.
- Pull requests may enable GitHub auto-merge (or merge via PR) only when all required CI, Docker, and security status checks pass—never merge if any check fails.
- Reference GitHub issues (`Closes #<number>`) in PR descriptions.
- Keep modules cohesive; avoid empty placeholder files or duplicated abstractions.
