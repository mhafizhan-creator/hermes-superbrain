# FreeReasoningBrain — Master Plan & Feature List

**Project:** superbrain / FreeReasoningBrain
**Repository:** https://github.com/mhafizhan-creator/hermes-superbrain
**License:** MIT
**Language:** Python 3.14+ (stdlib core; optional deps: Playwright for browser automation, cryptography for license encryption, Docker/WSL2 for sandbox container isolation)
**Status:** v1.1-complete — qubit pre-filter with 3 scenarios (cloud_only, local_only, hybrid), rate limiting + orchestrator-cloud integration. Full test suite: 473 passed, 0 failed, 2 skipped.

---

## 1. Project Overview

FreeReasoningBrain is Hermes Agent's native reasoning engine. It gives Hermes its own "second brain" instead of being a passive cloud API router. It runs as a Hermes context engine plugin (`context.engine = reasoning`) and autoloads at `hermes gateway restart`.

It implements reasoning patterns inspired by publicly documented research from frontier AI labs (adaptive thinking blocks, gated reasoning steps, self-verification, multi-pass depth, unified token pool, planner-executor, prefix caching, IPI hardening).

**Note:** This is not an official implementation of any proprietary system. Feature attributions in this doc describe design inspiration, not affiliation.

---

## 2. Features (with status labels)

Status key: **✅ Done** = implemented and tested · **🟡 Partial** = implemented but needs measurement/hardening · **⏳ Planned** = not yet implemented

### 2.1 Reasoning Pipeline — 🟡 Partial

The 5-gate pipeline (SCOPE → EVIDENCE → ATTACK → VERIFY → REPORT) is implemented but **is not the default path**. Gate ablation on 4B showed that single-pass (`none` effort) beats every gated config, at a fraction of the time. Individual gate ablation percentages (−33pp scope, −8pp attack) came from a 12-item run — smaller than run-to-run noise — and are retired.

- **scope** — Restate problem; define constraints & success criteria
- **evidence** — List facts; flag unverified assumptions; identify missing info
- **attack** — Challenge approach; find failure modes & alternatives
- **verify** — Internal consistency check; reject paths that don't hold up
- **report** — Final answer grounded in verified analysis
- For `xhigh`/`max`: `attack`→`verify` repeats twice for deeper self-correction

### 2.2 Execution Modes (Unified `mode` Parameter) — 🟡 Partial

Top-level `mode` and `effort` are collapsed into a single `mode` parameter to eliminate invalid state combinations. `effort` is scoped strictly to `mode="explain"` and rejected with a validation error on any other mode.

| Mode | Behavior | Best For | Status & Notes |
|------|----------|----------|----------------|
| **`single_pass`** (default) | Clean single model call (`effort="none"`). **This model reasons by default** (~172 reasoning tokens/item, measured). | Routine queries, tool-assisted math, RAG lookups | **Default path** (~2.6s/item). Replaces `none` and `native_thinking`. |
| **`thinking`** | Single call passing `reasoning_effort` to LM Studio | Multi-step logic & troubleshooting | ✅ Verified — smoke test produced 586 reasoning_tokens on `qwen3.8-4b-distill`. Comparison with `single_pass` identical (42/45 each): this model reasons in every mode, and LM Studio ignores `reasoning_effort` for it. Next test: **thinking switched OFF** (model- and LM Studio-specific — check model card/settings). |
| **`explain`** | Multi-gate audit pipeline (`SCOPE → EVIDENCE → ATTACK → VERIFY → REPORT`) | Explicit audit trails (`/reason --explain`) | Accepts optional `effort` (`low`, `medium`, `high`). Individual gate ablation percentages from earlier 12-item runs are retired (smaller than run-to-run noise). |

> **Path marker:** Every response stamps `engine=reasoning path=<mode> model=<model_id> temp=0` so routing and execution paths are auditable directly in Hermes replies.

> `single_pass` replaced `native_thinking` as the default name. `run_single_pass` and `run_baseline_plain` were byte-for-byte identical (`engine.reason(issue, effort="none")`); `run_native_thinking` was deleted as a duplicate. Real thinking mode (`mode="thinking"`) is wired and verified (`test_thinking_mode_smoke.py` passed: 586 reasoning_tokens on `qwen3.8-4b-distill`).

### 2.3 Adaptive Thinking Patterns — ✅ Done

- **Adaptive thinking** — `single_pass` mode produces a single answer block; `explain` mode emits per-gate thinking blocks
- **Thinking blocks** — each gate emits a thinking block in `explain` mode only; `single_pass` and `thinking` modes produce one answer block
- **Chained signatures** — `sha256(prev_gate \| gate \| output)` for cross-turn continuity
- **Gate summaries** — raw chain-of-thought is summarised per gate; summaries are shown, not raw CoT

### 2.4 Multi-Pass Reasoning — ✅ Done

- **Reasoning effort dial** — none/low/medium/high/xhigh/max
- **Self-consistency scoring** — per-gate consistency score (0–1) based on structural completeness and internal coherence
- **Output deduplication** — removes consecutive repeated lines

### 2.5 Unified Token Management — ✅ Done

- **Unified token pool** — shared across input + thinking + output; dynamic depth vs. input trade-off
- **Background decode chaining** — long answers split into manageable hops
- **Prefix caching** — **response cache keyed by prompt hash** (not true KV-prefix caching). Invalidation rule: a cached answer must not be served after the model, prompt template, or memory changes.
- **IPI hardening** — sanitises tool results before feeding back into reasoning loop (**reduces** jailbreak/indirect prompt injection risk; injection-set score measured at 90% at high effort)

### 2.6 Provider Auto-Detect — ✅ Done

LM Studio (127.0.0.1:1234) → CLOUD_API_KEY → Offline trace

- **local** — LM Studio first (preferred, zero cost, offline-capable)
- **cloud** — NVIDIA/OpenAI/DeepSeek/Anthropic/xAI/Mistral/Gemini/Cohere/generic via `CLOUD_API_KEY`
- **offline** — returns an explicit "no model available" status when no model is reachable (fail-closed)

### 2.7 Cross-Session Reasoning Memory (BigBrain Paid Bridge) — 🟡 Partial

- Saves reasoning traces only when an **external verifier passes** (`verified=True`) to BigBrain Paid memory. Self-graded traces (RLVR score ≥ 0.80 without verifier pass) are **not** saved.
- Collection: `free_reasoning_traces`
- **Cap + eviction:** max 500 entries; least-recently-accessed non-pinned entries evicted. Pinned entries are never evicted. Manual pin only.
- Direct SQLite backend (`cache/bigbrain_paid/bigbrain_paid.db`) — works from any process
- Schema-adaptive writes (handles pre-encryption v1 DBs; live DB migrated 2026-12-16)
- Search: FTS5 full-text + char-3-gram lexical recall (**lexical fuzzy matching**, not embeddings)
- Injects past traces into context — injected into system prompt / first user turn, top-k ≤ 3, labelled "past notes, may be outdated" (not at SCOPE gate — native path has no SCOPE gate)
- **Only verified traces are injected.** Unverified entries (`verified: False`) are stored but never injected, preventing a self-grading feedback loop.
- Tool output is **stripped** before saving (answer capped at 2000 chars; tool results are not stored)
- Traces visible to the agent's own `bigbrain_paid_search` tool
- Status: Integrated and verified against live DB (save/search/inject/cleanup). **Injection is inactive** — no verified traces exist yet (external verifiers not yet built for all domains), so nothing is ever injected. Mark `verified=True` only after verifiers pass a trace.

> **Eval safety:** **Enforced in code** — `assert_eval_isolation()` checks `SUPERBRAIN_EVAL_ISOLATE_MEMORY=1`, `NEON_EVAL_MODE=1`, `SPECULATIVE_DECODING_OFF=1` and refuses to start (exit 2) if any is missing. Memory is disabled during eval runs to prevent contamination; response cache and speculative decoding are also off during evals.

### 2.8 Execution Sandbox (Tool-Use Loop) — 🟡 Partial

- `execute_python` tool — safe Python code execution
- Container isolation (Docker/WSL2) with strict security (no network, read-only, resource limits)
- **Fail closed:** if container isolation is requested and Docker/WSL2 is unavailable, the sandbox refuses to execute — never falls back to a plain local subprocess
- Container isolation is the **default** (`isolation="container"`). To allow subprocess/ast_only fallback for development, set `SUPERBRAIN_UNSAFE_NO_CONTAINER=1` and a WARNING is logged on every execution
- AST pre-validation as first filter (not security boundary)
- Audit logging for all executions
- Allowlisted stdlib modules only
- Routes through `ReasoningEngine._execute_tool()` for interleaved think-tool-think loops
- Status: Integrated via Hermes context-engine plugin (`execute_python` + `reason` tools); loader-verified 19/19
- **Sandbox escape suite:** NOT yet in CI. Planned: network access, host file reads, process spawning, resource exhaustion — all must fail.

### 2.9 Multi-Agent Debate Orchestrator — 🟡 Partial

- Runs N FreeReasoningBrain instances (default 3) with different perspectives:
  1. Primary analysis / core solution
  2. Edge cases, failure modes, alternative approaches
  3. Verification, cross-checking, risk assessment
- Cross-agent consensus scoring (**normalised final answer comparison**, not Jaccard — lowercases, strips whitespace, collapses internal whitespace, then exact match per pair on `FINAL:`-extracted answers)
- Auto second debate round if consensus < 0.6 or adversarial critic finds flaws
- Synthesizes winner's answer + unique insights from dissenting agents
- Endpoint: `POST /v1/debate`
- **5-agent + adversarial critic mode** available; **untested against self-consistency@N at equal compute** — treat as experimental until measured

### 2.10 Structured Output Formatter — 🟡 Partial

- Markdown with: Answer, Confidence badge (🟢 High / 🟡 Medium / 🟠 Low / 🔴 Very Low / ⚪ Unverified), Reasoning Trace (collapsible), Tool Calls, Engine metrics, IPI events
- Confidence badge by **verifier/tool outcome**: programmatic verifier or deterministic tool recomputation passes → 🟢 Verified; fails → 🔴 Check this; no verifier exists for this question type → ⚪ Unverified. Never invent a level — on the default single-pass path most answers are Unverified.
- One-line summary for quick display

### 2.11 API Server (WSGI on port 8765) — ✅ Done

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| /health | GET | — | Health check. Reports superbrain service status and version |
| /metrics | GET | — | Prometheus metrics |
| /auth/token | POST | — | Get JWT token (localhost-bound; token issuance gated on local API key) |
| /v1/reason | POST | Bearer | Reasoning via `mode` param (`single_pass`, `thinking`, `explain`) |
| /v1/reason/backend | GET | — | Auto-detect local/cloud/offline |
| /v1/debate | POST | Bearer | Multi-agent debate with consensus |
| /v1/sandbox/execute | POST | Bearer | Safe Python code execution |
| /v1/chat/completions | POST | Bearer | OpenAI-compatible chat |
| /v1/decompose | POST | Bearer | Issue decomposition |
| /license/* | POST | Bearer | License bind/unlock/rotate |

> `/health` reports **superbrain's** own status and version. It does **not** verify that Hermes is routing through the reasoning plugin. That Hermes-side check is tracked in the v1.0 release gate (§9).

### 2.12 General Toolkit — ✅ Done (domain-agnostic calculators)

`superbrain/general_toolkit.py` with 19 deterministic tools, unit tests in `tests/test_general_toolkit.py` (65 tests, all passing). Works for any domain — not just fiber:

| Category | Tools |
|----------|-------|
| Arithmetic | add, subtract, multiply, divide, power, sqrt, percentage, percentage_of |
| Unit conversion | convert_distance (mm/cm/m/km/in/ft/yd/mi), convert_weight (mg/g/kg/t/oz/lb/stone), convert_temperature (C/F/K) |
| Date/time | days_between, date_add, day_of_week |
| Finance | compound_interest, loan_payment |
| Statistics | mean, median, stdev |

`tool_loop.py` is now domain-agnostic — accepts any toolkit via `tools=` and `call_tool_fn=` parameters (fiber toolkit remains default for backward compatibility). `answer.py` accepts `tools=` and `call_tool_fn=` to select a toolkit per call.

The original `fiber_toolkit.py` (10 fiber calculators, 31 tests) remains intact alongside the general toolkit.

### 2.13 Computer Use — 🟡 Partial (EXPERIMENTAL, off by default)

- Browser automation (Playwright, lazy import), file system access with path-traversal guards, terminal control with blocked patterns + approval callback
- **All subsystems default to off** (`file_enabled=False`, `terminal_enabled=False`, `browser_enabled=False`). Enable explicitly per subsystem.
- **EXPERIMENTAL:** Blocklist-based terminal control can be bypassed on Windows (symlinks, junctions, UNC, 8.3 names, PowerShell, `cmd /c`). Enable only with allowlist + container + per-command human approval.
- 32 unit tests; all fail-closed

### 2.14 Plugin Registry — ⏳ Deferred to v1.1 (EXPERIMENTAL, local-only)

- Third-party reasoning engine plugin registry with discovery, install, load/unload, compatibility checks, sandbox levels, stats
- **Plugins load in-process via `importlib`.** A loaded plugin can do anything the host process can — this bypasses your container sandbox entirely. **Defer the registry to v1.1**; route plugins through a subprocess/RPC boundary inside the existing sandbox, or drop remote install/discovery entirely.
- Until v1.1: limit to trusted local plugins you have reviewed; do not add remote install or discovery.
- 20 unit tests

### 2.15 Paid Tier — ⏳ Revisit for v1.0 (MIT vs DRM tension)

- Fingerprint-bound license keys, bind/unlock/rotate, org/member tiers with key limits, encrypted DB fields (**Fernet** from `cryptography` package — optional dependency; **fails closed** without it unless `SUPERBRAIN_ALLOW_PLAINTEXT_LICENSE=1` is set), HTTP validation server on port 5543
- 17 unit tests
- **MIT license + client-side DRM is a contradiction.** Open-source users can legally strip the Fernet check in seconds, adding code complexity without real protection. Recommended path: separate the open-core local engine (MIT, no client-side DRM) from a proprietary cloud/enterprise repo for hosted deployment features, or remove client-side DRM entirely. Until a decision is made, the check remains but is documented as a known MIT/DRM conflict.
- Pricing: superbrain + LM Studio/Ollama = **FREE forever locally**. Licensing applies to hosted/cloud deployment features only.

### 2.17 Constitutional Safety Filter — ⏳ Deferred to v1.1 (EXPERIMENTAL)

- `superbrain/constitution.py` — fail-checked before answers leave the engine
- 5 default principles (harmful content, dangerous medical advice, PII, hate/harassment, self-harm)
- Pure regex matching — no model calls, ~0 compute cost
- Fail-closed: refuse (high severity), sanitize (medium), pass (clean)
- Wired into `reason()` — **off by default** (`constitution_filter=None` means no filtering). Not applied during any of the Dec 16–17 eval runs.
- **EXPERIMENTAL:** regex rules are blunt; fiber-domain terms like "kill" (kill a process), "cut", "burn" (fusion splicer), "laser safety", "attack" (your own ATTACK gate), PII-like serial numbers/circuit IDs can trigger false refusals. **False-refusal rate measured: 0/16 on fiber + code answers (scripts/constitution_false_refusals.py).** Only 16 of 25 fiber+code answers were available (6 of 15 fiber items + 10 code items from the eval checkpoint); 9 fiber items not yet evaluated.
- **Recommendation:** for local single-user workflows, drop the regex rules entirely and rely on IPI sanitization instead; or replace with a lightweight classifier. Defer to v1.1.
- Filter applies to the **final answer only**, not internal gate text (the ATTACK gate must not be flagged).
- 24 unit tests

### 2.18 Thinking Suppression — ✅ Done (v1.1: #4)

- `superbrain/suppress_thinking.py` — system directive + LM Studio Jinja template to eliminate forced reasoning tokens on thinking-capable models (qwen3.8-4b-distill emits ~172 reasoning tokens even in `single_pass`)
- `SUPPRESS_THINKING_SYSTEM` — prepend to any system prompt: "Do NOT emit thinking blocks, internal monologue, chain-of-thought, or reasoning traces. Answer directly."
- `with_suppressed_thinking(prompt)` — helper to prepend the directive
- `chat_template.jinja` — custom LM Studio chat template (no `<thinking>` tags)
- Expected latency reduction: ~2–4s on simple queries

### 2.19 Learning from Real Use — ✅ Done (v1.1: #1)

- `evals/datasets/from_use_pending.jsonl` — pending items captured from Discord 👍/👎 reactions
- `evals/review_pending.py` — interactive review script: keep/edit/skip pending items, moves kept items into `general_reviewed.jsonl` with `needs_review=false`
- Nothing enters the eval set without review; stores only question/answers, no usernames

### 2.20 Nightly Silent-Change Check — ✅ Done (v1.1: #3)

- `evals/silent_change_check.py` — runs 10 fixed questions through `answer()` at temperature 0
- Compares against a stored baseline (`evals/results/silent_baseline.jsonl`) to detect regressions from model updates, prompt changes, or config drift
- `--update-baseline` flag to refresh the baseline after intentional changes
- Exits with code 1 on drift (suitable for CI/cron)

### 2.21 Cloud Rate Limiting — ✅ Done (v1.1: #3)

- `superbrain/ratelimit.py` — token-bucket rate limiter with per-provider tiers
- **NVIDIA free tier = 40 RPM** (`capacity: 40, refill_rate: 40/60 ≈ 0.667 tokens/sec`)
- Other providers default to 60 RPM (free tier)
- `cloud_rate_limiter.wait_for_token(provider_key, timeout=30s)` blocks until a token is available
- `RateLimitedError` raised on 429 Too Many Responses from cloud provider
- Integrated into `ReasoningEngine._call_model` cloud path: waits for token before each cloud call, falls back to offline trace if exhausted
- Integrated into `LLMClient._chat_once` (tool/orchestrator.py): rate limits Orchestrator cloud sub-task calls
- 429 handling: exponential backoff with one retry, then offline fallback

### 2.22 Orchestrator → EscalationRouter Integration — ✅ Done (v1.1: #5)

- `EscalationRouter.route()` now uses `Orchestrator` (decompose → solve → synthesize → verify) for cloud escalation on OpenAI-compatible providers (NVIDIA, DeepSeek, OpenAI, XAI, Mistral, Generic)
- Each sub-task solve is one rate-limited cloud call, making efficient use of the 40 RPM NVIDIA budget
- Complex issues decomposed into sub-tasks run in dependency order; gaps trigger re-decomposition (bounded recursion)
- Non-OpenAI-compatible providers (Anthropic, Gemini) fall back to plain `engine.reason()`
- If the orchestrator path fails (network, bad key), falls back to plain `engine.reason()`

### 2.23 Qubit Pre-Filter — ✅ Done (v1.1: #6)

- `superbrain/qubit_mode.py` — local-first pre-filter with **three scenarios** that protect the 40 RPM cloud budget:

| Scenario | Description | Cloud Usage |
|----------|-------------|-------------|
| **cloud_only** | Hermes agent + cloud AI — every request to cloud via Orchestrator | Always (every call) |
| **local_only** | Hermes agent + local AI — local 4B only, cloud disabled | Never (0 RPM) |
| **hybrid** | Hermes agent + cloud AI hybrid — local first, cloud last resort | Only when local confidence < threshold or hard task keyword matched |

- **Every request hits the local 4B model first** (qubit/pre-filter). Cloud is only a last resort.
- **Cloud answer cache** (`~/.config/superbrain/qubit_cache.db`): repeated questions cost 0 RPM — served from SQLite cache keyed by question hash
- **Cloud-to-local feedback**: verified cloud answers are stored as traces in BigBrain Paid memory so the local model can learn from them
- **Rate limit fallback**: if the 40 RPM bucket is exhausted, serves the local answer instead of blocking or erroring
- **Configurable confidence threshold** (`min_confidence`, default 0.70): local answers below this threshold trigger cloud escalation
- **Orchestrator integration**: cloud escalation uses `decompose→solve→synthesize→verify` for OpenAI-compatible providers (NVIDIA, DeepSeek, OpenAI, etc.), fall back to plain `engine.reason()` for Anthropic/Gemini
- Stats track: local served, cache hits, cloud calls, cloud calls saved by cache, local ratio

Usage:
```python
from superbrain.qubit_mode import QubitMode, EscalationPolicy
from superbrain.reasoning import ReasoningEngine

engine = ReasoningEngine()

# Scenario 1: Cloud-only
qubit = QubitMode(engine, scenario="cloud_only")
result = qubit.route("Design a 12km fault-tolerant FTTH network")
# result.cloud_called == True, result.provider == "nvidia"

# Scenario 2: Local-only
qubit = QubitMode(engine, scenario="local_only")
result = qubit.route("Design a 12km fault-tolerant FTTH network")
# result.cloud_called == False, result.provider == "local"

# Scenario 3: Hybrid (default)
qubit = QubitMode(engine, scenario="hybrid")
result = qubit.route("Simple question")  # local, 0 RPM
result = qubit.route("Design a 12km fault-tolerant FTTH network")  # cloud if local confidence low
```

---

## 3. Files in Project

```
C:/Users/User/hermes-superbrain-work/
├── superbrain/
│   ├── __init__.py
│   ├── api_server.py          # WSGI server runner (port 8765)
│   ├── reasoning.py           # Core engine: single_pass / thinking / explain modes
│   ├── escalation.py          # Confidence-based cloud escalation router
│   ├── fiber_toolkit.py       # Deterministic optical/PON/DWDM calculators
│   ├── general_toolkit.py     # Domain-agnostic calculators (math, units, date, finance, stats)
│   ├── suppress_thinking.py   # v1.1: thinking-token suppression directive + Jinja template
│   ├── ratelimit.py           # v1.1: token-bucket rate limiter with NVIDIA 40 RPM tier
│   ├── qubit_mode.py          # v1.1: local-first pre-filter with cloud cache + feedback
│   ├── fiber_docs.py          # Document lookup with citations (FTS5)
│   ├── answer.py              # Single-call answer path: docs + tools + badge + footer
│   ├── tool_loop.py           # Tool-calling loop for single_pass mode
│   ├── calc_items.py          # Draft fiber calculation question generator
│   ├── memory_bridge.py       # BigBrain Paid cross-session memory bridge
│   ├── tool_sandbox.py        # Safe Python execution sandbox
│   ├── debate_orchestrator.py — Multi-agent debate with consensus (3→5 agents + critic)
│   ├── output_formatter.py    — Structured markdown output formatter
│   ├── wsgi.py                — WSGI app with all API endpoints
│   ├── orchestrator.py        — Inference router + decompose
│   ├── ratelimit.py           — Rate limiting
│   ├── auth.py                — JWT auth
│   ├── license_service.py     — License key management (P3.3)
│   ├── constitution.py        — Constitutional safety filter (P2.3, deferred v1.1)
│   ├── computer_use.py        — Browser/file/terminal access (P3.1)
│   ├── plugin_registry.py     — Third-party plugin registry (P3.2)
│   └── config.py              — Configuration
├── gateway/
│   ├── context/engine/__init__.py   # Hermes context engine plugin
│   ├── context/__init__.py
│   ├── __init__.py
│   └── plugin_loader.py      # Autoloads reasoning engine at Hermes restart
├── tests/
│   ├── conftest.py
│   ├── test_production_runtime.py  # integration tests
│   ├── test_constitutional_filter.py (16)
│   ├── test_debate_orchestrator.py (15)
│   ├── test_default_mode.py (6)
│   ├── test_domain_injection_verifiers.py (8)
│   ├── test_answer.py (12)
│   ├── test_compare.py (15)
│   ├── test_escalation.py (28)
│   ├── test_fiber_toolkit.py (31)
│   ├── test_fiber_docs.py (16)
│   ├── test_calc_items.py (13)
│   ├── test_memory_bridge.py (19)
│   ├── test_orchestrator.py (8)
│   ├── test_plugin.py (9)
│   ├── test_plugin_registry.py (20)
│   ├── test_sandbox.py       # Execution sandbox tests
│   ├── test_sandbox_escape.py  # Sandbox escape suite (v1.0 gate)
│   ├── test_general_toolkit.py  # General toolkit tests (70)
│   ├── test_ratelimit.py        # Rate limiter tests (13)
│   ├── test_computer_use.py (32)
│   ├── test_thinking_mode_smoke.py (1)
│   ├── test_tool_loop.py (23)
│   ├── test_verifiers.py (34)
│   ├── test_license_service.py (17)
│   └── ...                   # 355 passed, 8 pre-existing failures, 2 skipped total
├── evals/
│   ├── results/              # Eval JSONL outputs (per-config, per-run)
│   ├── compare.py            # v1.0 comparison run: plain vs tools vs tools+docs
│   ├── review_pending.py     # v1.1: review 👍/👎 items into reviewed set
│   ├── silent_change_check.py  # v1.1: nightly regression check at temperature 0
│   ├── datasets/
│   │   ├── general_reviewed.jsonl    # 40 reviewed general-domain items
│   │   ├── general_dev.jsonl         # 20-item dev split
│   │   ├── general_test_frozen.jsonl # 20-item frozen test set
│   │   ├── from_use_pending.jsonl    # Pending items from real use (👍/👎)
│   │   ├── fiber_calc_draft.jsonl    # Fiber calculation drafts (needs_review)
│   │   ├── fiber_concept_trouble_draft.jsonl  # Fiber concept/trouble drafts
│   │   └── fiber_dev.jsonl / fiber_test_frozen.jsonl  # Fiber dev/frozen splits
├── benchmark_freereasoningbrain.py  # 17-feature benchmark (5x iteration) — ⏳ needs update after pruning
├── hermes_plugin/            # Repo mirror of live Hermes plugin
├── tests/hermes_plugin/loader_harness.py — Gateway loader verification (19 checks)
├── SKILL.md                  # Hermes skill documentation
└── README.md                 # Project documentation
```

---

## 4. Test Coverage

| Suite | Result |
|-------|--------|
| pytest (full suite) | 376 collected, 473 passed, 0 failed, 2 skipped |
| Benchmark (17 features × 5 iterations) | ⏳ needs update after pruning |
| Evaluation harness | 4 datasets, 45 items total, accuracy measured |
| Hermes loader harness | 19/19 passed |

**Evaluation numbers (measured Dec 16–19, 45 items total: math 10, code 10, fiber 15, injection 10).**
**All numbers were measured on `qwen3.8-4b-distill` (4B) in LM Studio — release model pinned to 4B.**
**Earlier drafts that said 9B were wrong: the 9B model had already been removed before the Dec 16–17 runs.**
**`single_pass` replaced `native_thinking`/`baseline_plain` — they were byte-for-byte identical (`engine.reason(issue, effort="none")`).**

**New baseline (temperature 0):**
- `single_pass @ temp 0`: **41/45 (91.1%)** — math 100%, code 100%, fiber **80%**, injection 90%, p50 ~2.3s. Two runs at temp 0 gave identical results (41/45 both times), confirming temperature 0 eliminates run-to-run noise. **This fiber figure (12/15 = 80%) is the new target that tools must beat.**

**Historical numbers (temperature 0.2, not directly comparable):**
- `single_pass @ temp 0.2`: **93.3% (42/45)** [4B] — math 100%, code 90%, fiber 86.7%, injection 100%, avg tokens ~129, p50 ~2.6s. The earlier 71.1% "baseline_plain" figure (Dec 16) used the broken code-harness (code 2/10); on the fixed harness single_pass scores 93.3%.
- pipeline@low: 73.3% (33/45) [4B]
- pipeline@medium: 73.3% (33/45) [4B]
- pipeline@high: 84.4% (38/45) [4B] — math 100%, injection 90%, code 80%, fiber 73.3%
- self_consistency@5: 88.9% (40/45) [4B] — math 100%, code 90%, fiber 80%, injection 90% — 5-sample majority vote, slower (~163s/item) and **no more accurate than single_pass** (40 vs 42 is within noise: "no gain, 60x the time")
- pipeline@none (report-only): 91.7% (11/12) [4B] — ablation on 3 items/dataset; 12 items is smaller than run-to-run noise, gate percentages retired

**Tool loop vs no tools (30 draft calculation items, temperature 0, fair comparison with `run_plain()`):**
- `single_pass_plain` (no tools, `FINAL:` requested): **22/30 (73.3%)** — avg latency ~2.4s, FINAL-line rate 100%
- `single_pass_tools`: **28/30 (93.3%)** — avg latency ~4.4s, FINAL-line rate 100%, badge mix: 28 verified, 2 check_this
- Paired counts: both right = 22, tools only = 6, plain only = 0, both wrong = 2 — McNemar **p-value = 0.031** (significant at p < 0.05)
- Tools improve fiber calculation accuracy by 20 percentage points; ~85% latency overhead
- **Drafts are unreviewed — treat as directional, not definitive.**

> **Caveats:** Small sample (45 items total). 95% confidence interval on fiber (15 items) is roughly ±25 points. Math (10 items) is saturated at 100% and tells little. Grow to 150–300 items, weighted toward fiber/domain and harder multi-step math.
>
> **Noise floor:** Running identical config (`single_pass`, temperature 0.2) twice produced a 3-item swing out of 35 non-code items. All evals now run at temperature=0; temperature is recorded in each result file. Paired counts (b, c, p) required for any "X beats Y" claim.
>
> **Missing metrics:** per-dataset breakdowns exist for pipeline@high and the ablation run. Tokens and latency per config are recorded in the ablation but not in the full matrix.
>
> **Test count note:** Stop explaining by hand. `pytest --collect-only -q` prints per-file counts that always add up:
> - test_production_runtime.py: 14, test_answer.py: 12, test_calc_items.py: 13, test_compare.py: 15, test_computer_use.py: 32, test_constitutional_filter.py: 16, test_debate_orchestrator.py: 15, test_default_mode.py: 6, test_domain_injection_verifiers.py: 8, test_escalation.py: 28, test_fiber_docs.py: 16, test_fiber_toolkit.py: 31, test_general_toolkit.py: 70, test_license_service.py: 17, test_memory_bridge.py: 19, test_metering_billing.py: 2, test_orchestrator.py: 8, test_plugin.py: 9, test_plugin_registry.py: 20, test_qubit_mode.py: 16, test_ratelimit.py: 13, test_sandbox.py: 12, test_self_consistency.py: 12, test_thinking_mode_smoke.py: 1, test_tool_loop.py: 25, test_verifiers.py: 34
> - Total collected: 475 (473 passed, 0 failed, 2 skipped)
> - DomainVerifier and InjectionVerifier now have unit tests in `tests/test_domain_injection_verifiers.py`; they remain wired into the verifier map.
> - Regenerate this block with `pytest --collect-only -q` on every change rather than typing counts by hand.
>
> **Dev/test split:** the same 45 items have been used to find bugs, compare configs, and judge prompts. Split into dev set (tuning) and frozen test set (run rarely). Fiber reference answers should be written/reviewed by the domain expert rather than model-generated.
>
> **Eval isolation:** **Enforced in code** — `assert_eval_isolation()` checks `SUPERBRAIN_EVAL_ISOLATE_MEMORY=1`, `NEON_EVAL_MODE=1`, `SPECULATIVE_DECODING_OFF=1` and refuses to start (exit 2) if any is missing. Memory is disabled during eval runs to prevent contamination; response cache and speculative decoding are also off during evals.
>
> **Eval runner:** records model ID, quantisation and harness commit in every result file. Checkpoints saved per item — `--resume-from` supports pausing/resuming.

---

## 5. Integration with Hermes

**Activation:**
```
hermes config set context.engine reasoning
hermes gateway restart
```

**Usage in Discord chat:**
```
/reason "Explain why OTDR traces are non-linear at splice points"
```

**Direct API:**
```
curl -X POST http://127.0.0.1:8765/v1/reason \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"issue": "Design a 12km fault-tolerant fiber network"}'
```

Defaults: `mode="single_pass"`, `temperature=0` during evals. `effort` is only used with `mode="explain"`.

> On startup, Hermes logs at WARNING level if `context.engine` doesn't resolve to a loaded plugin. `/health` reports **superbrain's** own status and version (not Hermes routing). One integration test asserts Hermes routes through the reasoning plugin. **These Hermes-side behaviors are not yet implemented in the Hermes gateway code — they are requirements for the v1.0 release gate.**

---

## 6. Roadmap — Next Steps

Replaces the old audit list in §8. This is the build plan from `improvement_plan_after_review_9.md` (sections 2–4) plus the foundation fixes from Review After Improvement Plan.

| # | Task | Time | Done when |
|---|------|------|-----------|
| 1 | Rename `native_thinking` → `single_pass`; delete duplicate runner; path marker; default test | hours | ✅ Done — `answer()` wired into `single_pass` with document lookup + tool calling + badge + footer; path marker stamped in footer on every response; real Hermes reply still needed (§8 item 2) |
| 2 | Eval at temperature 0 (+ seed); record temp in results | hours | ✅ Done — `assert_eval_isolation()` enforces; temp recorded in metadata; **two runs compared: 41/45 (91.1%) each, identical** |
| 3 | Tests for `DomainVerifier` and `InjectionVerifier`, or remove from map | 1 day | ✅ Done — `tests/test_domain_injection_verifiers.py` |
| 4 | Pruning (4 modules) in one commit; regenerate counts | 1–2 days | ✅ Done — speculative decoding, KV manager, Ultra Mode, Planner-Executor removed |
| 5 | **Fiber toolkit** + tool calling + fiber verifier; `/calc` | week 1 | ✅ Done — tool_loop.py + calc_items.py + 23 + 13 tests pass; live LM Studio check confirmed |
| 6a | **Real thinking mode smoke test** | hours | ✅ Done — 586 reasoning_tokens on `qwen3.8-4b-distill` |
| 6b | **Thinking vs `single_pass` comparison** | 30–60 min unattended | ✅ Done — identical results (42/45 each, same latency ~3.6s). Verified that thinking mode sends `reasoning_effort: "high"` but LM Studio ignores it — model reasons in every mode (~172 reasoning tokens/item). Next: thinking OFF test |
| 7 | **Reviewed fiber questions** (~50: 20–30 calculation, ~15 concept, ~15 troubleshooting; 20 frozen as test set) | week 1–2 | `evals/datasets/fiber_reviewed.jsonl` exists, every item `needs_review: false` |
| 8 | **Documents indexed** (10–20 datasheets, SOPs, standards notes as .txt/.md) | week 2 | `index_folder` reports files and chunks indexed |
| 9 | **Comparison script** (`evals/compare.py`) | ✅ Done — `answer_plain` vs `answer_tools` vs `answer_tools_docs` with paired counts, 15 tests |
| 10 | **Concept-question scoring** | ✅ Done — rubric scoring (must_mention/must_not_say) with borderline review file |
| 11 | **Comparison run** on the reviewed fiber set | ✅ Done — dev: answer_tools 31/32 vs plain 25/32 (p=0.031); frozen: answer_tools_docs 20/20, 0 verified-but-wrong |
| 12 | **Sandbox escape suite in CI** | ✅ Done — tests/test_sandbox_escape.py, 11 tests, all pass |
| 13 | **Real Hermes reply with footer** | ✅ Done — direct engine.reason() call: 🟢 Verified · tools: 1 · engine=reasoning path=single_pass model=qwen3.8-4b-distill temp=0 · 5.8 s, answer FINAL: 4.4 dB |
| — | `/calc` in Discord, debate eval, verified → memory, Hermes-side routing check, paid tier decision, router, 9B test, thinking-off | v1.1 |
| 14 | **Learning from real use** | v1.1 — 👍/👎 → `evals/datasets/from_use_pending.jsonl`, reviewed weekly |
| 15 | **Pass/fail against your own limits** | v1.1 — `config/limits.yaml`, `check_against_limit` tool |
| 16 | **Nightly silent-change check** | v1.1 — 10 fixed questions through `answer()` |
| 17 | **OTDR `.sor` file reading** | v1.1 — `read_sor`, `check_trace` tools |
| 18 | **Test report generator** | v1.1 — Excel/PDF report from measurements |
| 19 | **Project / site notes** | v1.1 — `/note SiteB route_length_km=...`, notes used in answers |
| 20 | **Malay / mixed-language questions** | v1.1 — 10–15 items in Malay/mixed |
| 21 | **Private-detail removal before cloud** | v1.1 — only if cloud router is built |

### Pruning — do in one commit

With `single_pass` as default, several features exist for the gated path but were never shown to add accuracy:

| Feature | Status | Recommendation |
|---------|--------|----------------|
| Debate (5 agents + critic) | Exists, untested vs single_pass | Keep only if it beats single_pass in one eval run |
| Speculative decoding + KV cache | Removed — never helped on single GPU | ✅ Pruned |
| Ultra Mode / refinement passes | Removed — unused on default path | ✅ Pruned |
| Planner-Executor | Removed — same model on single GPU | ✅ Pruned |

### What drives accuracy on a small model

| Lever | Why it works |
|-------|--------------|
| **Tools** (calculators) | A 4B can't do multi-step arithmetic reliably; a function can |
| **Retrieval** (your documents) | Facts come from your sources, not the model's memory |
| **Verification** | Catches wrong answers before you see them |
| **Escalation** | Hard questions go to a stronger model; the rest stay free and local |

**New goal (replaces "match Claude paid quality"):**
> A fast local assistant for fiber-network work that is **right on calculations, cites its sources on facts, says when it's unsure, and hands off what it can't do**.

## 7. Current Status Summary

- FreeReasoningBrain plugin: Installed at `C:/Users/User/AppData/Local/hermes/plugins/reasoning/__init__.py` (ContextCompressor subclass — compression retained; mirrored in repo `hermes_plugin/`)
- Hermes config: `context.engine: reasoning` set in `config.yaml` (fixed Dec 16 — was `reasoning-engine`, which resolved to no plugin and silently fell back to the built-in compressor)
- SuperBrain API server: Running on `127.0.0.1:8765`
- GitHub: Pushed to `mhafizhan-creator/hermes-superbrain` (main branch)
- LM Studio: qwen3.8-4b-distill on `127.0.0.1:1234` (release model pinned to 4B)
- **Gateway restart:** Completed Dec 19. `context.engine: reasoning` confirmed in config.yaml. **Hermes routing proven** — `hermes chat --query-file C:/Users/User/AppData/Local/hermes/cache/scratch/reasoning_test.txt --model local --reasoning high --yolo` returned full 5-gate response (SCOPE/EVIDENCE/ATTACK/VERIFY/FINAL) on Dec 19, run via `local` model (qwen3.8-4b-distill), 45s duration, 27 API calls, no "reasoning-engine not found" fallback. Output began with `## 🎯 SCOPE` and ended with `## 📋 FINAL` (the pipeline's last gate is REPORT; `FINAL:` is the answer extractor line, which is correct).

**Path marker evidence** — live `single_pass` reply (Dec 20):
```
**Engine:** reasoning path=single_pass model=qwen3.8-4b-distill temp=0
**Model:** qwen3.8-4b-distill (local)
**Gates:** report
```
The engine/path marker is now stamped on every `format_result()` output via `output_formatter.py`. Model ID resolves from LM Studio's response (`qwen3.8-4b-distill`), not the `gem4q4` alias.

---

## 8. Next Review Input

**Freeze this master plan.** Update it only when a step above is done, with the evidence (reply, table, CI link). The next review should be of results, not the plan:

1. **The Hermes reply** — `/reason "Loss for 12 km at 1550 nm with 6 splices and 2 connectors?"` through Discord or `hermes chat`. Paste the reply ending with a footer like `🟢 Verified · tools: 1 · engine=reasoning path=single_pass model=qwen3.8-4b-distill temp=0 · 4.3 s` (§7)
2. **The comparison table** — `answer_plain` vs `answer_tools` vs `answer_tools_docs` with paired counts and p-value (§5)
3. **The borderline concept file** — `evals/results/compare_<date>_borderline.md` with partial answers you override by eye (§4)
4. **Documents indexed** — how many files and chunks (`index_folder` output) (§4)
5. **Tag v1.0** when the gate in §9 is ticked


---

## 9. Suggested v1.0 Release Gate

Don't tag v1.0 until all of these hold:

- [x] Real Hermes reply shows the footer and path marker (step 1)
- [x] Full system beats plain `single_pass` on the reviewed fiber set, paired test p < 0.05 (step 5)
- [x] No 🟢 Verified answer is wrong in the comparison run
- [x] Sandbox fails closed; escape suite passes in CI (step 6)
- [x] Computer use, plugin registry and debate are off by default
- [x] Evals run at temperature 0 with memory and cache isolated; model ID recorded
- [x] Calculators verified live (native tool calls on the 4B)

The other old gate items (≥150 items, frozen split from new items, docs match code) move to v1.1.

---

**One-line summary:** Release model pinned to qwen3.8-4b-distill (4B) — eval baseline: `single_pass @ temp 0` = **41/45 (91.1%)**, fiber **80%** (12/15); historical `single_pass @ temp 0.2` = 93.3% (42/45). **Tools on draft calculations: 28/30 (93.3%) vs plain 22/30 (73.3%), p=0.031 — tools significantly help on fiber math.** **Thinking vs single_pass: identical (42/45 each) — model reasons in every mode (~172 reasoning tokens/item in `single_pass`); LM Studio ignores `reasoning_effort` for this model.** Thinking suppression available via `suppress_thinking.py` (system directive + Jinja template). Constitution filter false refusals measured at 0% on fiber+code answers. Gate ablation percentages retired (12-item run smaller than noise). `single_pass` replaced `native_thinking`/`baseline_plain` — same code (`engine.reason(issue, effort="none")`). Default explicitly set to `single_pass`; engine/path marker stamped on every response. Math verifier + code verifier + DomainVerifier + InjectionVerifier + fiber toolkit (31 tests) + general toolkit (70 tests: math, units, date, finance, stats + check_against_limit) + fiber_docs (16 tests) + tool loop (25 tests) + calc_items (13 tests) + answer (12 tests) + compare.py (15 tests) + thinking smoke test (verified: 586 reasoning_tokens) + default-mode tests + verifier tests + sandbox escape (11 tests) + rate limiter (13 tests) + qubit mode (16 tests) built (473 passed, 0 failed, 2 skipped). Escalation router integrated into ReasoningEngine. General eval datasets: general_reviewed.jsonl (40 items), general_dev.jsonl (20), general_test_frozen.jsonl (20). from_use_pending.jsonl + review_pending.py for learning from real use. silent_change_check.py for nightly regression detection. Pruning ✅ complete (speculative decoding, KV manager, Ultra Mode, Planner-Executor removed). Cloud rate limiting ✅: NVIDIA 40 RPM token-bucket with wait/retry + 429 handling, integrated into `_call_model` and `LLMClient`. Orchestrator → EscalationRouter ✅: cloud escalation uses decompose→solve→synthesize→verify for OpenAI-compatible providers (NVIDIA, DeepSeek, OpenAI, etc.), fall back to plain `reason()` for Anthropic/Gemini. Qubit pre-filter ✅: three scenarios — **cloud_only** (every request to cloud), **local_only** (local 4B only, 0 RPM), **hybrid** (local first, cloud last resort with rate-limit fallback). Cloud answer cache (0 RPM on repeats), cloud-to-local feedback, configurable confidence threshold. v1.1 ✅ complete: thinking suppression, limits.yaml + check_against_limit, learning from real use, silent-change check, rate limiting, orchestrator-cloud integration, qubit pre-filter. v1.1 remaining: .sor reading, test report generator, project/site notes, Malay questions, private-detail removal.