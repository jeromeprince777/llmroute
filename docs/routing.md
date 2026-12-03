# Routing Policy Specification

LLMRoute selects models through a deterministic, five-stage pipeline:

1. **Stage 1 — Candidate Filtering (Hard Constraints)**
   - Excludes disabled deployments.
   - Enforces mandatory capabilities against `verified_capabilities` (or `declared_capabilities` only when `allow_unverified_models: true`). Unknown capability fields are never treated as supported.
   - Checks context window capacity against request token estimates.
   - Enforces provider allowlists and data-handling rules.
   - Checks estimated request cost against `estimated_request_budget_usd`.

2. **Stage 2 — Quality & Evidence Filtering**
   - Requires `benchmark_scores[policy_name] >= minimum_quality` (when configured).
   - Requires `reliability_stats.success_rate >= minimum_reliability` (when configured).
   - Verifies benchmark freshness (`benchmark_max_age_hours`) and minimum sample count (`minimum_benchmark_samples`).

3. **Stage 3 — Ranking**
   - Strategies: `lowest_cost`, `lowest_latency`, `highest_quality`, and `balanced`.
   - `balanced` applies min-max normalization across eligible candidates using configurable weights (`quality`, `cost`, `latency`, `reliability`), handling zero-range dimensions and missing optional metrics safely.
   - Deterministic tie-breaking ensures identical inputs always select the same deployment.

4. **Stage 4 — Execution**
   - Executes the top-ranked deployment via the unified async provider adapter (`LiteLLMAdapter` or `MockProviderAdapter`).

5. **Stage 5 — Capability-Aware Fallback**
   - On failure, classifies the error, deducts any estimated/incurred attempt cost from the remaining budget, excludes already-attempted deployments, re-validates mandatory constraints, and selects the next eligible candidate up to `max_attempts`.
   - Never silently downgrades to a model lacking required capabilities.
