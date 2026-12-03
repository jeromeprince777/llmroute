# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Security Guarantees

- **No Hardcoded Credentials**: API keys are referenced strictly via environment variable names in the model registry and never committed or logged.
- **Header & Secret Redaction**: Authorization headers and sensitive provider tokens are redacted from structured logs and error responses.
- **No Raw Prompt Persistence by Default**: Prompt and completion payloads are not logged or persisted unless explicitly enabled by the operator.
- **Localhost Binding by Default**: The development HTTP gateway binds to `127.0.0.1` and requires explicit configuration before public exposure.
- **Explicit Paid-Run Authorization**: Billable external benchmark execution requires explicit authorization (`--authorize-paid` / `LLMROUTE_ALLOW_PAID_BENCHMARKS=true`).
- **No Arbitrary Code Execution**: Benchmark evaluators use deterministic parsers and schema validators and never execute model-generated code.

## Reporting a Vulnerability

Please report security vulnerabilities privately via GitHub Security Advisories on `jeromeprince777/llmroute` rather than opening a public issue. Include reproduction steps, affected versions, and impact assessment.
