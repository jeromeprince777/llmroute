# Capability Benchmarking Methodology

LLMRoute treats benchmark evidence as versioned, inspectable data rather than static marketing claims.

## Probe Categories

- **Basic text generation**: Non-empty, bounded text responses within timeout.
- **Instruction following**: Deterministic verification of explicit constraints (format, required keys/tokens, exclusions, length bounds).
- **Structured JSON output & JSON Schema**: Parsing via `json.loads` and validation against strict `jsonschema` contracts.
- **Function calling & tool arguments**: Validating selected tool name and argument schema conformance without executing any external tool or model-generated code.
- **Mathematics & classification**: Deterministic normalized answer comparison and labeled accuracy scoring.

## Result Labeling

Every benchmark run is explicitly labeled as:
- `simulated`: Executed against `MockProviderAdapter` fixtures for offline CI and demos.
- `estimated`: Derived from token/cost heuristics when provider usage fields are partial.
- `live`: Executed against real local (e.g., Ollama) or commercial providers with explicit operator authorization.

## Baseline Comparisons

LLMRoute evaluates its `balanced` routing policy against three deterministic baselines on identical datasets and model pools:
1. Always cheapest eligible model.
2. Always highest-scoring eligible model.
3. Always fastest eligible model.
