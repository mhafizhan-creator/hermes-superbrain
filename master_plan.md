# FreeReasoningBrain — Master Plan & Feature List

**Project:** superbrain / FreeReasoningBrain
**Repository:** https://github.com/mhafizhan-creator/hermes-superbrain
**License:** MIT
**Language:** Python 3.14+ (stdlib core; optional deps: Playwright for browser automation, cryptography for license encryption, Docker/WSL2 for sandbox container isolation)
**Status:** v0.9 — evaluation preliminary, P0 security foundation mostly complete (sandbox container isolation done; sandbox escape suite not yet in CI)

---

## 1. Project Overview

FreeReasoningBrain is Hermes Agent's native reasoning engine. It gives Hermes its own "second brain" instead of being a passive cloud API router. It runs as a Hermes context engine plugin (`context.engine = reasoning`) and autoloads at `hermes gateway restart`.

It implements reasoning patterns inspired by publicly documented research from frontier AI labs (adaptive thinking blocks, gated reasoning steps, self-verification, multi-pass depth, unified token pool, planner-executor, prefix caching, IPI hardening).

**Note:** This is not an official implementation of any proprietary system. Feature attributions in this doc describe design inspiration, not affiliation.

---

## 2. Features (with status labels)

Status key: **✅ Done** = implemented and tested · **🟡 Partial** = implemented but needs measurement/hardening · **⏳ Planned** = not yet implemented

### 2.1 Reasoning Pipeline — 🟡 Partial

The 5-gate pipeline (SCOPE → EVIDENCE → ATTACK → VERIFY → REPORT) is implemented but **is not the default path**. Gate ablation on 4B showed that report-only (`none` effort) scores 91.7% vs 84.4% for pipeline@high, and native_thinking scores 93.3%. Gates add latency without accuracy gain on 4B.

- **scope** — Restate problem; define constraints & success criteria
- **evidence** — List facts; flag unverified assumptions; identify missing info
- **attack** — Challenge approach; find failure modes & alternatives
- **verify** — Internal consistency check; reject paths that don't hold up
- **report** — Final answer grounded in verified analysis
- For `xhigh`/`max`: `attack`→`verify` repeats twice for deeper self-correction

### 2.2 Reasoning Effort Levels — 🟡 Partial

| Effort | Gates | Best For | Notes |
|--------|-------|----------|-------|
| none | report | Instant answer | **Best config on 4B** — 91.7% accuracy, ~2s/item |
| low | scope → report | Quick check | 58.3% — scope gate actively hurts accuracy |
| medium | scope → evidence → verify → report | Balanced | 91.7% — matches none, 5-12x slower |
| high | scope → evidence → attack → verify → report | Deep analysis | 83.3% — attack gate hurts, 10-70x slower |
| xhigh | + attack → verify repeat | Complex | Not tested on 4B |
| max | + attack → verify repeat | Maximum depth | Not tested on 4B |
| native_thinking | model's own | **Default path** | **93.3% — beats all gated configs** at ~1/60th the latency |

**Gate ablation findings (4B, 3 items/dataset — small sample, directional only):**
- **Report-only (none) is best:** 91.7% accuracy at ~2s/item (~60 tokens)
- **Scope gate hurts:** -33.4 pp accuracy, 3-4x slower
- **Evidence+verify gates:** 0 pp lift, 5-12x slower
- **Attack gate hurts:** -8.4 pp accuracy, 10-70x slower
- **native_thinking (93.3%) beats everything** including report-only

> On 4B, the model's native thinking mode outperforms the gated pipeline. Additional gates add latency without accuracy gain. **native_thinking is the default path**; gated pipeline is retained as an optional "explain" mode for audit trails. See `evals/REPORT_ABLATION.md` for full details.

### 2.3 Adaptive Thinking Patterns — ✅ Done

- **Always-on adaptive thinking** — depth scales per gate (except `none`, which skips to report)
- **Thinking blocks** — each gate emits a thinking block before final answer
- **Chained signatures** — `sha256(prev_gate \| gate \| output)` for cross-turn continuity
- **Gate summaries** — raw chain-of-thought is summarised per gate; summaries are shown, not raw CoT

### 2.4 Multi-Pass Reasoning — ✅ Done

- **Reasoning effort dial** — none/low/medium/high/xhigh/max
- **Self-consistency scoring** — per-gate consistency score (0–1) based on structural completeness and internal coherence
- **Iterative refinement passes** — each gate runs configurable refinement iterations; low scores trigger additional refinement. Each pass adds tokens and latency.
- **Ultra Mode** — xhigh/max spawns parallel subagent reasoning passes. On a single local GPU, requests queue; throughput depends on the backend.

### 2.5 Unified Token Management — ✅ Done

- **Unified token pool** — shared across input + thinking + output; dynamic depth vs. input trade-off
- **Background decode chaining** — long answers split into manageable hops
- **Output deduplication** — removes consecutive repeated lines
- **Prefix caching** — **response cache keyed by prompt hash** (not true KV-prefix caching). Invalidation rule: a cached answer must not be served after the model, prompt template, or memory changes.
- **Planner-Executor pattern** — decomposes issue into sub-tasks executed by fast local model; planner handles architecture. On a single model these are the same model; no separate fast/small model exists yet.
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

- Markdown with: Answer, Confidence badge (🟢 High / 🟡 Medium / 🟠 Low / 🔴 Very Low), Reasoning Trace (collapsible), Tool Calls, Engine metrics, IPI events
- Confidence badge based on **verifier result** (verifier pass = High, verifier fail = Low) or **self-consistency agreement** (unanimous = High, split = Medium, split 3–2 = Low), not gate scores — gates are no longer the default path
- One-line summary for quick display

### 2.11 API Server (WSGI on port 8765) — ✅ Done

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| /health | GET | — | Health check. Reports superbrain service status and version |
| /metrics | GET | — | Prometheus metrics |
| /auth/token | POST | — | Get JWT token (localhost-bound; token issuance gated on local API key) |
| /v1/reason | POST | Bearer | Reasoning via native_thinking (default) or gated pipeline (effort param) |
| /v1/reason/backend | GET | — | Auto-detect local/cloud/offline |
| /v1/debate | POST | Bearer | Multi-agent debate with consensus |
| /v1/sandbox/execute | POST | Bearer | Safe Python code execution |
| /v1/chat/completions | POST | Bearer | OpenAI-compatible chat |
| /v1/decompose | POST | Bearer | Issue decomposition |
| /license/* | POST | Bearer | License bind/unlock/rotate |

> `/health` reports **superbrain's** own status and version. It does **not** verify that Hermes is routing through the reasoning plugin. That Hermes-side check is tracked in the v1.0 release gate (§9).

### 2.12 Computer Use — 🟡 Partial (EXPERIMENTAL, off by default)

- Browser automation (Playwright, lazy import), file system access with path-traversal guards, terminal control with blocked patterns + approval callback
- **All subsystems default to off** (`file_enabled=False`, `terminal_enabled=False`, `browser_enabled=False`). Enable explicitly per subsystem.
- **EXPERIMENTAL:** Blocklist-based terminal control can be bypassed on Windows (symlinks, junctions, UNC, 8.3 names, PowerShell, `cmd /c`). Enable only with allowlist + container + per-command human approval.
- 32 unit tests; all fail-closed

### 2.13 Plugin Registry — 🟡 Partial (EXPERIMENTAL, local-only)

- Third-party reasoning engine plugin registry with discovery, install, load/unload, compatibility checks, sandbox levels, stats
- **Plugins load in-process via `importlib`.** A loaded plugin can do anything the host process can — sandbox levels are declarative only until out-of-process execution (container or WASM) with signed manifests is implemented.
- Limit to trusted local plugins you have reviewed; do not add remote install or discovery.
- 20 unit tests

### 2.14 Paid Tier — ✅ Done (Business)

- Fingerprint-bound license keys, bind/unlock/rotate, org/member tiers with key limits, encrypted DB fields (**Fernet** from `cryptography` package — optional dependency; **fails closed** without it unless `SUPERBRAIN_ALLOW_PLAINTEXT_LICENSE=1` is set), HTTP validation server on port 5543
- 17 unit tests
- **MIT license + license DRM check can be removed; document honestly.** Pricing: superbrain + LM Studio/Ollama = **FREE forever locally**. Licensing applies to hosted/cloud deployment features only.

### 2.15 Speculative Decoding (KV Cache Manager + Draft-Verify) — 🟡 Partial (EXPERIMENTAL)

- `superbrain/kv_cache_manager.py` — gate-prefix tracking metadata across the 5 reasoning gates (hit/miss stats, token budget, TTL expiry, LRU eviction). Pure-Python metadata tracking (no torch) — records which gate prefixes were seen, not actual KV tensor sharing.
- `superbrain/speculative_decoding.py` — SpeculativeDecoder — draft at low effort, verify at high effort, acceptance-rate tracking with rolling EMA, automatic fallback to verify-only when acceptance drops below threshold
- **Hardware note:** on a single 8 GB GPU, a second draft model cannot be staged. Draft and verify run on the same model via the same HTTP API, so there is no KV-cache speedup — drafting costs roughly the same as verifying. Measure latency with speculation on vs off before keeping; remove if it does not reduce wall-clock time. LM Studio's own speculative decoding with a tiny draft model is the alternative if VRAM allows.
- **EXPERIMENTAL:** off by default. Enable only after measuring latency improvement.

### 2.16 Constitutional Safety Filter — 🟡 Partial (EXPERIMENTAL)

- `superbrain/constitution.py` — fail-checked before answers leave the engine
- 5 default principles (harmful content, dangerous medical advice, PII, hate/harassment, self-harm)
- Pure regex matching — no model calls, ~0 compute cost
- Fail-closed: refuse (high severity), sanitize (medium), pass (clean)
- Wired into `reason()` — **off by default** (`constitution_filter=None` means no filtering). Not applied during any of the Dec 16–17 eval runs.
- **EXPERIMENTAL:** regex rules are blunt; fiber-domain terms like "kill" (kill a process), "cut", "burn" (fusion splicer), "laser safety", "attack" (your own ATTACK gate), PII-like serial numbers/circuit IDs can trigger false refusals. **False-refusal rate measured: 0/16 on fiber + code answers (scripts/constitution_false_refusals.py).** Only 16 of 25 fiber+code answers were available (6 of 15 fiber items + 10 code items from the eval checkpoint); 9 fiber items not yet evaluated.
- Filter applies to the **final answer only**, not internal gate text (the ATTACK gate must not be flagged).
- 24 unit tests

---

## 3. Files in Project

```
C:/Users/User/hermes-superbrain-work/
├── superbrain/
│   ├── __init__.py
│   ├── api_server.py          # WSGI server runner (port 8765)
│   ├── reasoning.py           # Core engine: 5-gate reasoning + constitution filter
│   ├── memory_bridge.py       # BigBrain Paid cross-session memory bridge
│   ├── tool_sandbox.py        # Safe Python execution sandbox
│   ├── debate_orchestrator.py — Multi-agent debate with consensus (3→5 agents + critic)
│   ├── output_formatter.py    — Structured markdown output formatter
│   ├── wsgi.py                — WSGI app with all API endpoints
│   ├── orchestrator.py        — Inference router + decompose
│   ├── ratelimit.py           — Rate limiting
│   ├── auth.py                — JWT auth
│   ├── license_service.py     — License key management (P3.3)
│   ├── constitution.py        — Constitutional safety filter (P2.3)
│   ├── kv_cache_manager.py    — gate-prefix tracking metadata (P2.1)
│   ├── speculative_decoding.py — Draft-verify decoder (P2.1)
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
│   ├── test_production_runtime.py  # 16 integration tests
│   ├── test_constitutional_filter.py (24)
│   ├── test_debate_orchestrator.py (15)
│   ├── test_memory_bridge.py (18)
│   ├── test_plugin_registry.py (20)
│   ├── test_speculative_decoding.py (23)
│   ├── test_computer_use.py (32)
│   ├── test_license_service.py (17)
│   ├── test_sandbox.py       # Execution sandbox tests
│   └── ...                   # 257 passed, 2 skipped total
├── evals/
│   ├── results/              # Eval JSONL outputs (per-config, per-run)
│   └── ...                   # Eval harness scripts
├── benchmark_freereasoningbrain.py  # 17-feature benchmark (5x iteration)
├── hermes_plugin/            # Repo mirror of live Hermes plugin
├── tests/hermes_plugin/loader_harness.py — Gateway loader verification (19 checks)
├── SKILL.md                  # Hermes skill documentation
└── README.md                 # Project documentation
```

---

## 4. Test Coverage

| Suite | Result |
|-------|--------|
| pytest (full suite) | 257 passed, 2 skipped |
| Benchmark (17 features × 5 iterations) | 85/85 passed, 0 failed |
| Evaluation harness | 4 datasets, 45 items total, accuracy measured |
| Hermes loader harness | 19/19 passed |

**Evaluation numbers (measured Dec 16–17, 45 items total: math 10, code 10, fiber 15, injection 10).**
**All numbers were measured on `qwen3.8-4b-distill` (4B) in LM Studio — release model pinned to 4B.**
**Earlier drafts that said 9B were wrong: the 9B model had already been removed before the Dec 16–17 runs.**
- baseline_plain: 71.1% (32/45) [4B] — math 100%, code 20% (2/10), fiber 80% (12/15), injection 80% (8/10), avg tokens ~119, p50 ~2.7s
- pipeline@low: 73.3% (33/45) [4B]
- pipeline@medium: 73.3% (33/45) [4B]
- pipeline@high: 84.4% (38/45) [4B] — math 100%, injection 90%, code 80%, fiber 73.3%
- native_thinking: 93.3% (42/45) [4B] — math 100%, code 90%, fiber 86.7%, injection 100%, avg tokens ~129, p50 ~2.6s — clean single-pass answer (effort="none"). NOT the model's thinking mode: no thinking-mode code path exists anywhere; `run_native_thinking` and `run_baseline_plain` are byte-for-byte identical calls to `engine.reason(issue, effort="none")`. The 22-pt gap vs baseline_plain is the code-harness fix (code 2/10→9/10) plus session variance, not a config difference.
- self_consistency@5: 88.9% (40/45) [4B] — math 100%, code 90%, fiber 80%, injection 90% — 5-sample majority vote, slower (163s/item) and LESS accurate than native_thinking
- pipeline@none (report-only): 91.7% (11/12) [4B] — ablation on 3 items/dataset

> **Caveats:** Small sample (45 items total). 95% confidence interval on fiber (15 items) is roughly ±25 points. Math (10 items) is saturated at 100% and tells little. Grow to 150–300 items, weighted toward fiber/domain and harder multi-step math.
>
> **Missing metrics:** per-dataset breakdowns exist for pipeline@high and the ablation run. Tokens and latency per config are recorded in the ablation but not in the full matrix.
>
> **Test count note:** Stop explaining by hand. `pytest --collect-only -q` prints per-file counts that always add up:
> - test_production_runtime.py: 14, test_computer_use.py: 32, test_constitutional_filter.py: 16, test_debate_orchestrator.py: 15, test_escalation.py: 28, test_license_service.py: 17, test_memory_bridge.py: 19, test_metering_billing.py: 2, test_orchestrator.py: 8, test_plugin.py: 9, test_plugin_registry.py: 20, test_sandbox.py: 12, test_self_consistency.py: 12, test_speculative_decoding.py: 21, test_verifiers.py: 34
> - Total collected: 259 (257 passed / 2 skipped — the 2 skipped are test_metering_billing)
> - DomainVerifier and InjectionVerifier still exist in `superbrain/verifiers.py` (lines 335, 386); they're wired into the verifier map but not separately unit-tested after the test_verifiers.py rewrite consolidated to MathVerifier + CodeVerifier.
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
/reason "Explain why OTDR traces are non-linear at splice points" --effort high
```

**Direct API:**
```
curl -X POST http://127.0.0.1:8765/v1/reason \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"issue": "Design a 12km fault-tolerant fiber network", "effort": "high", "planner_mode": true}'
```

> On startup, Hermes logs at WARNING level if `context.engine` doesn't resolve to a loaded plugin. `/health` reports **superbrain's** own status and version (not Hermes routing). One integration test asserts Hermes routes through the reasoning plugin. **These Hermes-side behaviors are not yet implemented in the Hermes gateway code — they are requirements for the v1.0 release gate.**

---

## 6. Roadmap — Next Steps

### Phase 1: Quality Wins — 🟡 Partially Complete

Math verifier exists (`superbrain/verifiers.py`, `tests/test_verifiers.py` — 34 tests). Code verifier exists (`superbrain/verifiers.py`, `tests/test_verifiers.py` — 5 tests added). Escalation router integrated into ReasoningEngine (`superbrain/escalation.py`, `tests/test_escalation.py`). Self-consistency@N exists (`superbrain/reasoning.py`, `tests/test_self_consistency.py`, measured at 88.9% on 45 items — slower AND less accurate than native_thinking alone). native_thinking is the default path on 4B.

Items remaining:

- Gate ablation on full 45 items — Current ablation used 3 items/dataset (12 total), too small to rank gates definitively — 1 week — Medium (confirm on full set)
- Local→cloud escalation router eval — Router exists in code but needs eval row (accuracy, % escalated, cost) + fiber trigger — 2 days — High
- Frozen test split — Created (31 dev / 14 test) but needs new fiber items written by domain expert — 1 week — Medium

### Pruning Consideration

With native_thinking as default, several features exist for the gated path but were never shown to add accuracy:

| Feature | Status | Recommendation |
|---------|--------|----------------|
| Debate (5 agents + critic) | 🟡 Exists, untested vs native_thinking | Keep only if it beats native_thinking in one eval run |
| Speculative decoding + KV cache | 🟡 Exists, off by default, no speedup on single GPU | Remove — never shown to help |
| Ultra Mode / refinement passes | 🟡 Exists, unused on native path | Remove — dead code |
| Planner-Executor | 🟡 Exists, same model on single GPU | Remove — no separate fast model exists |

## 7. Current Status Summary

- FreeReasoningBrain plugin: Installed at `C:/Users/User/AppData/Local/hermes/plugins/reasoning/__init__.py` (ContextCompressor subclass — compression retained; mirrored in repo `hermes_plugin/`)
- Hermes config: `context.engine: reasoning` set in `config.yaml` (fixed Dec 16 — was `reasoning-engine`, which resolved to no plugin and silently fell back to the built-in compressor)
- SuperBrain API server: Running on `127.0.0.1:8765`
- GitHub: Pushed to `mhafizhan-creator/hermes-superbrain` (main branch)
- LM Studio: qwen3.8-4b-distill on `127.0.0.1:1234` (release model pinned to 4B)
- **Gateway restart:** Completed Dec 19. `context.engine: reasoning` confirmed in config.yaml. **Hermes routing proven** — `hermes chat --query-file C:/Users/User/AppData/Local/hermes/cache/scratch/reasoning_test.txt --model local --reasoning high --yolo` returned full 5-gate response (SCOPE/EVIDENCE/ATTACK/VERIFY/FINAL) on Dec 19, run via `local` model (qwen3.8-4b-distill), 45s duration, 27 API calls, no "reasoning-engine not found" fallback. Output began with `## 🎯 SCOPE` and ended with `## 📋 FINAL` (the pipeline's last gate is REPORT; `FINAL:` is the answer extractor line, which is correct). **Note:** native_thinking default path does not produce gate headers; routing proof for native path needs engine marker in response.

---

## 8. Next Review Input

Do not review this document again until you have:

0. **Resolve the native_thinking mislabel.** `run_native_thinking` and `run_baseline_plain` are byte-for-byte identical calls to `engine.reason(issue, effort="none")` — there is no thinking-mode code path anywhere. Decide what the default actually is:
   - (a) Enable the model's real thinking mode via LM Studio (`reasoning_effort` parameter), record `reasoning_tokens` separately, keep the name `native_thinking`; or
   - (b) Accept clean single-pass as the default and **rename** `native_thinking` to `single_pass` so the name matches reality.
   Add a test asserting `reason()` with no arguments uses the chosen default, and add an engine/path marker to every response (see item 1).
1. **Default = the resolved config explicitly** (not `effort="none"` by accident — `none` is report-only, not native_thinking) + a test asserting `reason()` with no arguments uses it + engine/path marker visible in a Hermes response (e.g. `engine=reasoning path=native_thinking model=qwen3.8-4b-distill`).
3. **The eval table** on 4B with per-dataset, tokens, latency:

| Config | Math | Code | Fiber | Injection | Total | Avg tokens | p50 latency |
|--------|------|------|-------|-----------|-------|------------|-------------|
| baseline_plain | 100% | 20% | 80% | 80% | 71.1% | ~119 | ~2.7s |
| native_thinking | 100% | 90% | 86.7% | 100% | 93.3% | ~129 | ~2.6s |
| pipeline@medium | — | — | — | — | 73.3% | — | — |
| pipeline@high | 100% | 80% | 73.3% | 90% | 84.4% | — | ~95s |
| self_consistency@5 | 100% | 90% | 80% | 90% | 88.9% | ~4872 | ~163s |

plus the paired counts (b, c, p) for native_thinking vs baseline_plain and native_thinking vs pipeline@high.
2. **Constitution false refusals**: *"0 of 16 fiber + code answers refused or sanitised."* — Only 16 of 25 fiber+code answers were available (6 of 15 fiber items + 10 code items in the eval checkpoint; 9 fiber items not yet evaluated). All 16 passed.
3. **Router eval row** — Router integrated into ReasoningEngine but unmeasured; needs eval row (accuracy, % escalated, cost) + fiber trigger. Current trigger: verifier failure.
4. **Full ablation (45 items)** — Current ablation used 3 items/dataset (12 total), too small to rank gates definitively. Confirm on full set.
5. **First fiber calculator tool** — e.g., link budget calculator; fiber domain accuracy reported separately

If items 0–4 take a day and items 5–6 take a few days, the next review can say whether the pipeline helps on the model you're running. That's the question this whole project depends on.

---

## 9. Suggested v1.0 Release Gate

Don't tag v1.0 until all of these hold:

- [ ] Eval matrix includes plain and native-thinking baselines, ≥150 items, memory isolated during evals
- [ ] Best pipeline config beats `native_thinking` on the fiber set by a margin outside the noise, or the pipeline is simplified to what does
- [ ] Code dataset produces sensible (non-zero) baseline numbers
- [ ] Verifiers decide memory saves (no self-score gate)
- [ ] Sandbox fails closed; escape suite passes in CI (test: `tests/test_sandbox.py`)
- [ ] Computer use and remote plugin install are off by default, documented as experimental
- [x] Hermes routing test passes — `hermes chat --query-file C:/Users/User/AppData/Local/hermes/cache/scratch/reasoning_test.txt --model local --reasoning high --yolo` returned full 5-gate response on Dec 19 (SCOPE/EVIDENCE/ATTACK/VERIFY/FINAL, 27 API calls, 45s). `--yolo` used only for the test; not for normal usage with computer use or execute_python.
- [x] Licence service fails closed without `cryptography` unless `SUPERBRAIN_ALLOW_PLAINTEXT_LICENSE=1` — test: `tests/test_license_service.py`
- [x] Constitution filter false-refusal rate measured on fiber + code sets (target ≈ 0) — 0/16 false refusals (scripts/constitution_false_refusals.py)
- [ ] Docs match code (API table, file tree, test counts, dependencies)
- [x] Eval runner refuses to start without memory + response-cache isolation — `assert_eval_isolation()` in `evals/run_eval.py` checks all three env vars and exits with code 2 if missing
- [x] All eval numbers measured on the release model (model ID recorded in every result file) — Dec 16–17 runs used qwen3.8-4b-distill (4B); earlier drafts that said 9B were wrong
- [ ] Frozen test split exists; evals/datasets/*_dev.jsonl (31 items) and *_test.jsonl (14 items) created — BUT items reused from tuning set; new fiber items needed by domain expert before results can be reported separately

---

**One-line summary:** Release model pinned to qwen3.8-4b-distill (4B) — eval numbers measured on 4B (84.4% pipeline@high, 93.3% native_thinking, 88.9% self_consistency@5, 91.7% report-only). Constitution filter false refusals measured at 0% on fiber+code answers. Gate ablation shows report-only beats gated configs — scope gate -33pp, attack gate -8pp. Math verifier + code verifier + 34 unit tests built. Escalation router integrated into ReasoningEngine. Frozen test split created (31 dev / 14 test). Phase 1 partially complete — full ablation (45 items) remaining. **IMPORTANT: `native_thinking` is NOT the model's thinking mode** — `run_native_thinking` and `run_baseline_plain` both call `engine.reason(issue, effort="none")`; no thinking-mode code path exists. The default IS effort="none" (hardcoded in `reasoning.py` line 610), which is clean single-pass. Default explicitly set; engine/path marker still needed (see §8 item 0).