# Security Architecture & Threat Model

- **Credential Isolation**: API keys are referenced strictly by environment variable name (`api_key_env`) and never stored in YAML files, databases, or logs.
- **Header & Error Redaction**: Authorization headers, bearer tokens, and provider key patterns are redacted before logging or trace serialization.
- **Prompt Privacy**: Raw prompts and model responses are **not** persisted or logged by default (`LLMROUTE_LOG_RAW_PROMPTS=false`).
- **SSRF Prevention**: Arbitrary user-supplied provider base URLs are rejected on inference/routing endpoints; custom endpoints must come from operator-controlled registry configuration.
- **No Arbitrary Code Execution**: Benchmark evaluators never `eval`, `exec`, or invoke shell tools on model output.
- **Safe Server Defaults**: `llmroute serve` binds to `127.0.0.1:8000` by default and supports bearer token authentication (`LLMROUTE_API_KEY`) for non-local exposure.
- **Billable Run Guard**: Live paid provider benchmarks are disabled unless explicitly authorized by the operator.
