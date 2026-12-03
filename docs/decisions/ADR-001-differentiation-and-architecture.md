# ADR-001: Product Differentiation and Core Architecture

- **Status:** Accepted
- **Date:** 2026-12-03
- **Deciders:** Jerome Prince (Maintainer), LLMRoute Engineering

## Context

Teams integrating multiple LLM providers encounter inconsistent APIs, optimistic provider documentation (especially around JSON Schema enforcement and tool calling), overspending on frontier models for routine workloads, silent regressions after model updates, opaque routing logic, and unsafe fallbacks that drop mandatory request constraints.

Several open-source and commercial tools exist in this space:

1. **LiteLLM Proxy** provides a unified OpenAI-compatible SDK/proxy across 100+ providers, basic load-balancing strategies (`simple-shuffle`, `least-busy`, `latency-based-routing`, `usage-based-routing`), cooldowns, and static fallback chains (`fallbacks`, `context_window_fallbacks`, `content_policy_fallbacks`). However, LiteLLM Proxy treats routing as operational traffic balancing rather than an application-specific capability verification and evidence-backed policy engine, and it does not validate declared vs. empirically verified capabilities or produce structured per-candidate rejection explanations.
2. **LMSYS RouteLLM** trains learned classifiers (Matrix Factorization, BERT, causal LLM classifiers, similarity-weighted Elo) on Chatbot Arena preference data to trade off strong vs. weak models. While effective for general chat cost reduction, learned preference routers operate as black boxes on general conversational Elo rather than deterministic application contracts (JSON Schema validity, tool argument structure, budget caps, data residency/allowlists), and they are susceptible to distribution shift.
3. **Portkey Gateway** focuses on production gateway governance, virtual keys, semantic caching, guardrails, and rule-based load balancing/fallbacks.
4. **vLLM Semantic Router** optimizes self-hosted vLLM clusters via signal-driven intent and selective reasoning routing at the Envoy/inference-cluster boundary.
5. **Aurelio Semantic Router** provides fast local vector-space intent routing for Python agents/RAG pipelines.
6. **Not Diamond** focuses on predictive multi-model selection across providers via hosted/SDK performance prediction.

## Decision

LLMRoute will **not** reimplement a generic LiteLLM Proxy clone or a black-box preference classifier. Instead, LLMRoute builds an **evidence-based capability verification and deterministic routing policy layer powered by LiteLLM**:

1. **Provider Execution via LiteLLM**: Delegate provider protocol translation and invocation to `litellm.acompletion` and `litellm.completion_cost`, paired with a deterministic `MockProviderAdapter` for credential-free offline testing and demos.
2. **Declared vs. Empirically Verified Capabilities**: Model registry profiles separate marketing/declared capabilities from empirically verified capabilities (`true` / `false` / `unknown`). Strict routing policies reject unverified or stale models by default.
3. **Deterministic Benchmark & Probe Engine**: Evaluate models against application-relevant deterministic probes (JSON parsing, JSON Schema validation, tool argument structure, instruction constraints, normalized math, classification) without executing model-generated code.
4. **Explainable 5-Stage Routing Pipeline**:
   - Stage 1: Hard candidate filtering (enabled, capability verification, context window, provider allowlists, estimated budget).
   - Stage 2: Quality & freshness filtering (minimum benchmark score, reliability, sample size, max age).
   - Stage 3: Deterministic ranking (`lowest_cost`, `lowest_latency`, `highest_quality`, `balanced` weighted normalization with safe zero-range/missing-value handling and deterministic tie-breaking).
   - Stage 4: Execution through the unified provider adapter.
   - Stage 5: Capability-aware fallback that re-evaluates remaining eligible candidates under mandatory constraints and remaining budget without duplicate attempts.
5. **Structured Routing Traces**: Every routing decision records why the winner was chosen, why each excluded model was rejected, and which benchmark evidence supported the decision.

## Consequences

- **Positive**: High auditability, reproducible CI/offline behavior, strict capability safety during fallbacks, and clean separation between policy logic (`llmroute.core`) and provider transport (`llmroute.providers`).
- **Negative / Trade-offs**: Deterministic policy routing does not automatically adapt to unseen free-form prompt semantics without explicit benchmark suites (adaptive feedback routing is deferred to P2).
- **Operational Constraint**: Provider billing and ambiguous failed network calls mean estimated request budgets serve as pre-attempt guards rather than absolute provider billing guarantees.
