# FreeReasoningBrain — Master Plan & Feature List

**Project:** superbrain / FreeReasoningBrain
**Repository:** https://github.com/mhafizhan-creator/hermes-superbrain
**License:** MIT
**Language:** Python 3.14+ (stdlib core; optional deps: Playwright for browser automation, cryptography for license encryption, Docker/WSL2 for sandbox container isolation)
**Status:** v0.9 — evaluation preliminary, P0 security foundation complete

---

## 1. Project Overview

FreeReasoningBrain is Hermes Agent's native reasoning engine. It gives Hermes its own "second brain" instead of being a passive cloud API router. It runs as a Hermes context engine plugin (`context.engine = reasoning`) and autoloads at `hermes gateway restart`.

It implements reasoning patterns inspired by publicly documented research from frontier AI labs (adaptive thinking blocks, gated reasoning steps, self-verification, multi-pass depth, unified token pool, planner-executor, prefix caching, IPI hardening).

**Note:** This is not an official implementation of any proprietary system. Feature attributions in this doc describe design inspiration, not affiliation.

---

## 2. Features (with status labels)

Status key: **✅ Done** = implemented and tested · **🟡 Partial** = implemented but needs measurement/hardening · **⏳ Planned** = not yet implemented

### 2.1 5-Gate Reasoning Pipeline — ✅ Done

```
SCOPE → EVIDENCE → ATTACK → VERIFY → REPORT
```

- **scope** — Restate problem; define constraints & success criteria
- **evidence** — List facts; flag unverified assumptions; identify missing info
- **attack** — Challenge approach; find failure modes & alternatives
- **verify** — Internal consistency check; reject paths that don't hold up
- **report** — Final answer grounded in verified analysis
- For `xhigh`/`max`: `attack`→`verify` repeats twice for deeper self-correction

### 2.2 Reasoning Effort Levels — ✅ Done

| Effort | Gates | Refinement Passes | Ultra Mode | Best For |
|--------|-------|-------------------|------------|----------|
| none | report | 1 | No | Instant answer (thinking off) |
| low | scope → report | 2 | No | Quick check |
| medium | scope → evidence → verify → report | 3 | No | Balanced |
| high | scope → evidence → attack → verify → report | 4 | No | Deep analysis |
| xhigh | + attack → verify repeat | 6 | Yes | Complex |
| max | + attack → verify repeat | 8 | Yes | Maximum depth |

> Note: `xhigh` and `max` differ only in pass count. `max` is kept only if ablation shows it helps.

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
- **Planner-Executor pattern** — decomposes issue into sub-tasks executed by fast local model; planner handles architecture
- **IPI hardening** — sanitises tool results before feeding back into reasoning loop (**reduces** jailbreak/indirect prompt injection risk; injection-set score measured at 90% at high effort)

### 2.6 Provider Auto-Detect — ✅ Done

LM Studio (127.0.0.1:1234) → CLOUD_API_KEY → Offline trace

- **local** — LM Studio first (preferred, zero cost, offline-capable)
- **cloud** — NVIDIA/OpenAI/DeepSeek/Anthropic/xAI/Mistral/Gemini/Cohere/generic via `CLOUD_API_KEY`
- **offline** — returns an explicit "no model available" status when no model is reachable (fail-closed)

### 2.7 Cross-Session Reasoning Memory (BigBrain Paid Bridge) — 🟡 Partial

- Saves reasoning traces with self-consistency score ≥ 0.80 to BigBrain Paid memory. **Marked `verified: False`** until external verifiers exist (Phase 1 not started).
- Collection: `free_reasoning_traces`
- **Cap + eviction:** max 500 entries; least-recently-accessed non-pinned entries evicted. Pinned entries are never evicted. Manual pin only.
- Direct SQLite backend (`cache/bigbrain_paid/bigbrain_paid.db`) — works from any process
- Schema-adaptive writes (handles pre-encryption v1 DBs; live DB migrated 2026-12-16)
- Search: FTS5 full-text + char-3-gram lexical recall (**lexical fuzzy matching**, not embeddings)
- Injects past traces into `prior` context — **injected once at SCOPE, top-k ≤ 3, labelled "past notes, may be outdated"**
- **Only verified traces are injected.** Unverified entries (`verified: False`) are stored but never injected, preventing a self-grading feedback loop.
- Tool output is **stripped** before saving (answer capped at 2000 chars; tool results are not stored)
- Traces visible to the agent's own `bigbrain_paid_search` tool
- Status: Integrated and verified against live DB (save/search/inject/cleanup)

> **Eval safety:** Memory is disabled or pointed at a throwaway DB during eval runs to prevent contamination. A separate "memory on" config measures memory on purpose. **Not yet enforced in code** — eval runner does not yet isolate memory DB.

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

### 2.10 Structured Output Formatter — ✅ Done

- Markdown with: Answer, Confidence badge (🟢 High / 🟡 Medium / 🟠 Low / 🔴 Very Low), Reasoning Trace (collapsible), Tool Calls, Engine metrics, Consistency scores per gate, IPI events, Planner-Executor results, Ultra Mode subagents
- One-line summary for quick display

### 2.11 API Server (WSGI on port 8765) — ✅ Done

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| /health | GET | — | Health check. Reports superbrain service status and version |
| /metrics | GET | — | Prometheus metrics |
| /auth/token | POST | — | Get JWT token (localhost-bound; token issuance gated on local API key) |
| /v1/reason | POST | Bearer | 5-gate reasoning |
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

- Fingerprint-bound license keys, bind/unlock/rotate, org/member tiers with key limits, encrypted DB fields (Fernet — requires optional `cryptography` package; falls back to plaintext if unavailable), HTTP validation server on port 5543
- 17 unit tests
- **MIT license + license DRM check can be removed; document honestly.** Pricing: superbrain + LM Studio/Ollama = **FREE forever locally**. Licensing applies to hosted/cloud deployment features only.

### 2.15 Speculative Decoding (KV Cache Manager + Draft-Verify) — 🟡 Partial (EXPERIMENTAL)

- `superbrain/kv_cache_manager.py` — cross-gate KV cache with prefix sharing across the 5 reasoning gates, hit/miss stats, token budget, TTL expiry, LRU eviction. Pure-Python metadata tracking (no torch).
- `superbrain/speculative_decoding.py` — SpeculativeDecoder — draft at low effort, verify at high effort, acceptance-rate tracking with rolling EMA, automatic fallback to verify-only when acceptance drops below threshold
- **Hardware note:** on a single 8 GB GPU, a second draft model cannot be staged. Draft and verify run on the same model via the same HTTP API, so there is no KV-cache speedup — drafting costs roughly the same as verifying. Measure latency with speculation on vs off before keeping; remove if it does not reduce wall-clock time. LM Studio's own speculative decoding with a tiny draft model is the alternative if VRAM allows.
- **EXPERIMENTAL:** off by default. Enable only after measuring latency improvement.

### 2.16 Constitutional Safety Filter — ✅ Done

- `superbrain/constitution.py` — fail-checked before answers leave the engine
- 5 default principles (harmful content, dangerous medical advice, PII, hate/harassment, self-harm)
- Pure regex matching — no model calls, ~0 compute cost
- Fail-closed: refuse (high severity), sanitize (medium), pass (clean)
- Wired into `reason()` with no behavior change when unset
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
│   ├── kv_cache_manager.py    — Cross-gate KV cache (P2.1)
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
│   └── ...                   # 277 passed, 2 skipped total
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
| pytest (full suite) | 277 passed, 2 skipped |
| Benchmark (17 features × 5 iterations) | 85/85 passed, 0 failed |
| Evaluation harness | 4 datasets, 45 items total, accuracy measured |
| Hermes loader harness | 19/19 passed |

**Evaluation numbers (measured Dec 16–17, 45 items total: math 10, code 10, fiber 15, injection 10):**
- baseline_plain: 71.1% (32/45)
- pipeline@low: 73.3% (33/45)
- pipeline@medium: 73.3% (33/45)
- pipeline@high: 84.4% (38/45) — math 100%, injection 90%, code 80%, fiber 73.3%

> **Caveats:** Small sample (45 items total). 95% confidence interval on fiber (15 items) is roughly ±25 points. Math (10 items) is saturated at 100% and tells little. Grow to 150–300 items, weighted toward fiber/domain and harder multi-step math. Memory must be disabled during eval runs to prevent contamination (not yet enforced in code).
>
> **Missing baselines:** `baseline_native_thinking` (Qwen with its own thinking mode) and `self_consistency@N` at equal tokens are not yet in the numbers. These are required before claiming the pipeline beats a plain call.
>
> **Missing metrics:** per-dataset breakdowns exist only for pipeline@high. Tokens and latency per config are not yet recorded. Add these before drawing conclusions about cost/quality trade-offs.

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

### P0 Complete (Security & Foundation)
- Sandbox container isolation — Complete — High (security boundary)
- API security lockdown — Complete — High (auth required)
- Evaluation harness — Complete — High (measurable accuracy)
- Documentation cleanup — Complete — Medium (accurate claims)

### Phase 1: Quality Wins (2–3 weeks) — NOT STARTED

These are the highest-priority next items. None are implemented yet.

- External verifiers — Build code/math/schema verifiers for objective scoring — 1 week — Very High (prevents self-grading bias)
- Self-consistency mode — Sample N times, majority vote — cheap baseline — 2-3 days — High (proven technique)
- Gate ablation study — Use eval harness to test if all 5 gates help — 3-5 days — Medium (may simplify pipeline)
- Local→cloud escalation router — Escalate to cloud when verification fails or consistency is low — 1 week — High (cost/quality balance)

### Phase 1 Done (wired into engine)
- Wire sandbox into Hermes — DONE (P1.9) — execute_python + reason tools live via context-engine plugin; real compression retained; loader-verified 19/19 — High (enables tool use)
- BigBrain memory activation — DONE — direct SQLite backend, live DB migrated + verified; traces marked unverified, cap + eviction added — Medium (cross-session context)

### Phase 2: Medium (2–4 weeks) — DONE but flagged for measurement
- Multi-agent debate (3→5 agents) — DONE (P2.2) — 5 agents incl. adversarial critic; second round on low consensus OR critic flaws; critic_findings exposed — Medium-High — **untested vs self-consistency@N at equal compute**
- Structured artifacts — Code blocks, tables, citations with confidence per section — 1–2 days — Medium
- Constitutional filter — DONE (P2.3) — superbrain/constitution.py + reasoning.py integration; fail-closed refuse/sanitize/pass; 24 unit tests; wired into reason() — Medium
- Speculative decoding — DONE (P2.1) — KV cache manager + draft-verify decoder; **single-model approximation on 8 GB VRAM — draft and verify run on the same model via HTTP API, so no KV-cache speedup; measure latency on/off before keeping** — Low-Medium

### Phase 3: Longer (1–2 months) — DONE but flagged experimental
- Computer use — DONE (P3.1) — superbrain/computer_use.py: browser automation (Playwright, lazy import), file system access with path-traversal guards, terminal control with blocked patterns + approval callback; 32 unit tests; all fail-closed — High — **EXPERIMENTAL: off by default. Blocklist-based terminal control can be bypassed on Windows (symlinks, junctions, UNC, 8.3 names). Enable only with allowlist + container + per-command human approval.**
- Plugin registry — DONE (P3.2) — superbrain/plugin_registry.py: third-party reasoning engine plugin registry with discovery, install, load/unload, compatibility checks, sandbox levels, stats; 20 unit tests — Medium — **plugins load in-process; no real isolation until out-of-process (container/WASM) + signed manifests. Limit to trusted local plugins.**
- Paid tier — DONE (P3.3) — superbrain/license_service.py: fingerprint-bound license keys, bind/unlock/rotate, org/member tiers with key limits, encrypted DB fields (Fernet — optional `cryptography` package), HTTP validation server on port 5543; 17 unit tests — Business — **MIT license + license DRM check can be removed; document honestly. superbrain + LM Studio/Ollama = FREE forever locally.**

---

## 7. Current Status Summary

- FreeReasoningBrain plugin: Installed at `C:/Users/User/AppData/Local/hermes/plugins/reasoning/__init__.py` (ContextCompressor subclass — compression retained; mirrored in repo `hermes_plugin/`)
- Hermes config: `context.engine: reasoning` set in `config.yaml` (fixed Dec 16 — was `reasoning-engine`, which resolved to no plugin and silently fell back to the built-in compressor)
- SuperBrain API server: Running on `127.0.0.1:8765` (PID 13864)
- GitHub: Pushed to `mhafizhan-creator/hermes-superbrain` (main branch)
- LM Studio: qwen3.8-4b-distill on 127.0.0.1:1234 (PID 10664)
- **Gateway restart:** Completed Dec 19. Gateway PID 9360 confirmed running. `context.engine: reasoning` confirmed active in config.yaml.

---

## 8. Request for Feedback

Please review this master plan and provide:

1. **Architecture gaps** — What's missing to match Claude paid reasoning quality?
2. **Priority ordering** — Which improvements give the highest ROI first?
3. **Technical risks** — Any concerns with the hybrid reasoning engine approach?
4. **Feature additions** — What should be added before the next release?
5. **Implementation notes** — Specific recommendations for fine-tuning, sandbox, or memory bridge.

Save this as `master_plan.md` and paste into another AI for feedback.

---

## 9. Suggested v1.0 Release Gate

Don't tag v1.0 until all of these hold:

- [ ] Eval matrix includes plain and native-thinking baselines, ≥150 items, memory isolated during evals
- [ ] Best pipeline config beats `native_thinking` on the fiber set by a margin outside the noise, or the pipeline is simplified to what does
- [ ] Code dataset produces sensible (non-zero) baseline numbers
- [ ] Verifiers decide memory saves (no self-score gate)
- [ ] Sandbox fails closed; escape suite passes in CI
- [ ] Computer use and remote plugin install are off by default, documented as experimental
- [ ] `/health` reports the active engine; Hermes routing test passes
- [ ] Docs match code (API table, file tree, test counts, dependencies)

---

**One-line summary:** Stop adding features. Fix the eval (baselines, code bug, memory isolation, bigger sets), build verifiers + self-consistency + router, turn off computer use / plugin install / spec-decoding / 5-agent debate by default until measured and hardened, and sync the docs.