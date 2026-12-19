# FreeReasoningBrain — Master Plan & Feature List

**Project:** superbrain / FreeReasoningBrain  
**Repository:** https://github.com/mhafizhan-creator/hermes-superbrain  
**License:** MIT  
**Language:** Python 3.14+ (stdlib only, no external deps)  
**Status:** v0.9 — evaluation pending, P0 security foundation complete

---

## 1. Project Overview

FreeReasoningBrain is Hermes Agent's native reasoning engine. It gives Hermes its own "second brain" instead of being a passive cloud API router. It runs as a Hermes context engine plugin (`context.engine = reasoning-engine`) and autoloads at `hermes gateway restart`.

It implements patterns **inspired by** published research and documentation from frontier AI labs:

| Pattern Source | What It Contributes |
|----------------|---------------------|
| **Claude (Anthropic)** | Adaptive thinking blocks, gated reasoning steps, self-verification with re-attack recovery, chained signatures for cross-turn continuity |
| **GPT-4/o (OpenAI)** | Multi-pass reasoning depth (Light → Medium → Extra High → Ultra), self-consistency scoring per gate, iterative refinement passes, Ultra Mode parallel subagents |
| **Gemini (Google)** | Unified token pool, background decode chaining, output deduplication, planner-executor pattern, prefix caching, IPI hardening |

*Note: This is not an official implementation of any proprietary system. It implements publicly documented reasoning patterns.*

---

## 2. Core Features (Built & Verified)

### 2.1 5-Gate Reasoning Pipeline
```
SCOPE → EVIDENCE → ATTACK → VERIFY → REPORT
```
- **scope** — Restate problem; define constraints & success criteria
- **evidence** — List facts; flag unverified assumptions; identify missing info
- **attack** — Challenge approach; find failure modes & alternatives
- **verify** — Internal consistency check; reject paths that don't hold up
- **report** — Final answer grounded in verified analysis
- For `xhigh`/`max`: `attack`→`verify` repeats twice for deeper self-correction

### 2.2 Reasoning Effort Levels
| Effort | Gates | Refinement Passes | Ultra Mode | Best For |
|--------|-------|-------------------|------------|----------|
| `none` | report | 1 | ❌ | Instant answer |
| `low` | scope → report | 2 | ❌ | Quick check |
| `medium` | scope → evidence → verify → report | 3 | ❌ | Balanced |
| `high` | scope → evidence → attack → verify → report | 4 | ❌ | Deep analysis |
| `xhigh` | + attack → verify repeat | 6 | ✅ | Complex |
| `max` | + attack → verify repeat | 8 | ✅ | Maximum depth |

### 2.3 Adaptive Thinking Patterns (Inspired by Claude)
- **Always-on adaptive thinking** — cannot be switched off; depth scales per gate
- **Thinking blocks** — each gate emits a thinking block before final answer
- **Chained signatures** — `sha256(prev_gate \| gate \| output)` for cross-turn continuity
- **Summarized CoT** — raw chain-of-thought never returned; summaries only

### 2.4 Multi-Pass Reasoning (Inspired by GPT-4/o)
- **Reasoning effort dial** — `none`/`low`/`medium`/`high`/`xhigh`/`max`
- **Self-consistency scoring** — per-gate consistency score (0–1) based on structural completeness and internal coherence
- **Iterative refinement passes** — each gate runs configurable refinement iterations; low scores trigger additional refinement
- **Ultra Mode** — `xhigh`/`max` spawns parallel subagent reasoning passes
- **Recurrent depth** — intermediate representations refined across multiple passes without inflating output tokens

### 2.5 Unified Token Management (Inspired by Gemini)
- **Unified token pool** — shared across input + thinking + output; dynamic depth vs. input trade-off
- **Background decode chaining** — long answers split into manageable hops
- **Output deduplication** — removes consecutive repeated lines to reduce token usage
- **Prefix caching** — traces above threshold cached by hash for reuse
- **Planner-Executor pattern** — decomposes issue into sub-tasks executed by fast local model; planner handles architecture
- **IPI hardening** — sanitizes tool results before feeding back into reasoning loop (blocks jailbreak/indirect prompt injection)

### 2.6 Provider Auto-Detect
```text
LM Studio (127.0.0.1:1234) → CLOUD_API_KEY → Offline trace
```
- **local** — LM Studio first (preferred, zero cost, offline-capable)
- **cloud** — NVIDIA/OpenAI/DeepSeek/Anthropic/xAI/Mistral/Gemini/Cohere/generic via `CLOUD_API_KEY`
- **offline** — deterministic offline trace when no model available (fail-closed, never hallucinates)
- `provider="auto"` is the default — no manual selection needed

### 2.7 Cross-Session Reasoning Memory (BigBrain Paid Bridge) — *Integrated (P1.10)*
- Saves reasoning traces with consistency scores ≥ 0.80 to BigBrain Paid memory
- Collection: `free_reasoning_traces` (pinned, never expires)
- Direct SQLite backend (`cache/bigbrain_paid/bigbrain_paid.db`) — works from any
  process (superbrain API server, evals, CLI), no gateway SDK import needed
- Schema-adaptive writes (handles pre-encryption v1 DBs; live DB migrated 2026-12-16)
- Search: FTS5 full-text + char-3-gram semantic recall (min-similarity threshold)
- Injects relevant past traces into `prior` context before each gate
- Gives cross-session continuity (remembers what worked before)
- Traces visible to the agent's own `bigbrain_paid_search` tool
- **Status:** Integrated and verified against live DB (save/search/inject/cleanup)

### 2.8 Execution Sandbox (Tool-Use Loop) — *Integrated (P1.9)*
- `execute_python` tool — safe Python code execution
- Container isolation (Docker/WSL2) with strict security (no network, read-only, resource limits)
- AST pre-validation as first filter (not security boundary)
- Audit logging for all executions
- Allowlisted stdlib modules only
- Routes through `ReasoningEngine._execute_tool()` for interleaved think-tool-think loops
- **Status:** Integrated via Hermes context-engine plugin (`execute_python` + `reason` tools); loader-verified 19/19

### 2.9 Multi-Agent Debate Orchestrator
- Runs N FreeReasoningBrain instances (default 3) with different perspectives:
  1. Primary analysis / core solution
  2. Edge cases, failure modes, alternative approaches
  3. Verification, cross-checking, risk assessment
- Cross-agent consensus scoring (Jaccard similarity of answers)
- Auto second debate round if consensus < 0.6
- Synthesizes winner's answer + unique insights from dissenting agents
- Endpoint: `POST /v1/debate`

### 2.10 Structured Output Formatter
- Markdown with: Answer, Confidence badge (🟢 High / 🟡 Medium / 🟠 Low / 🔴 Very Low), Reasoning Trace (collapsible), Tool Calls, Engine metrics, Consistency scores per gate, IPI events, Planner-Executor results, Ultra Mode subagents
- One-line summary for quick display

### 2.11 API Server (WSGI on port 8765)
| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/health` | GET | — | Health check |
| `/metrics` | GET | — | Prometheus metrics |
| `/auth/token` | POST | — | Get JWT token |
| `/v1/reason` | POST | Bearer | Fable+Astra+Neon reasoning (7 gates) |
| `/v1/reason/backend` | GET | — | Auto-detect local/cloud/offline |
| `/v1/debate` | POST | Bearer | Multi-agent debate with consensus |
| `/v1/sandbox/execute` | POST | Bearer | Safe Python code execution |
| `/v1/chat/completions` | POST | Bearer | OpenAI-compatible chat |
| `/v1/decompose` | POST | Bearer | Issue decomposition |
| `/license/*` | POST | Bearer | License bind/unlock/rotate |

---

## 3. Files in Project

```
C:/Users/User/hermes-superbrain-work/
├── superbrain/
│   ├── __init__.py
│   ├── api_server.py          # WSGI server runner (port 8765)
│   ├── reasoning.py           # Core engine: Fable+Astra+Neon hybrid
│   ├── memory_bridge.py       # BigBrain Paid cross-session memory bridge
│   ├── tool_sandbox.py        # Safe Python execution sandbox
│   ├── debate_orchestrator.py # Multi-agent debate with consensus
│   ├── output_formatter.py    # Structured markdown output formatter
│   ├── wsgi.py                # WSGI app with all API endpoints
│   ├── orchestrator.py        # Inference router + decompose
│   ├── ratelimit.py           # Rate limiting
│   ├── auth.py                # JWT auth
│   ├── license_service.py     # License key management
│   └── config.py              # Configuration
├── gateway/
│   ├── context/engine/__init__.py   # FreeReasoningBrain Hermes context engine plugin
│   ├── context/__init__.py
│   ├── __init__.py
│   └── plugin_loader.py      # Autoloads reasoning-engine at Hermes restart
├── tests/
│   ├── conftest.py
│   ├── test_production_runtime.py  # 16 integration tests
│   └── ...                   # 31 unit tests
├── benchmark_freereasoningbrain.py  # 17-feature benchmark (5x iteration)
├── SKILL.md                  # Hermes skill documentation
└── README.md                 # Project documentation
```

---

## 4. Test Coverage

| Suite | Result |
|-------|--------|
| pytest (full suite) | ✅ 47 passed, 2 skipped |
| Benchmark (17 features × 5 iterations) | ✅ 85/85 passed, 0 failed |
| Evaluation harness | ✅ 4 datasets, 35 items, accuracy measured |

**Evaluation baseline (v0.9):** 48.6% accuracy overall
- Math (GSM8K): 100% (10/10)
- Fiber domain: 46.7% (7/15)
- Code unit tests: 0% (0/10) — markdown stripping fix applied, needs re-run

---

## 5. Integration with Hermes

**Activation:**
```bash
hermes config set context.engine reasoning
hermes gateway restart
```

**Usage in Discord chat:**
```
/reason "Explain why OTDR traces are non-linear at splice points" --effort high
```

**Direct API:**
```bash
curl -X POST http://127.0.0.1:8765/v1/reason \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"issue": "Design a 12km fault-tolerant fiber network", "effort": "high", "planner_mode": true}'
```

---

## 6. Roadmap — Next Steps

### ✅ P0 Complete (Security & Foundation)
| Item | Status | Impact |
|------|--------|--------|
| Sandbox container isolation | ✅ Complete | High (security boundary) |
| API security lockdown | ✅ Complete | High (auth required) |
| Evaluation harness | ✅ Complete | High (measurable accuracy) |
| Documentation cleanup | ✅ Complete | Medium (accurate claims) |

### Phase 1: Quality Wins (2–3 weeks)
| Item | Description | Effort | Impact |
|------|-------------|--------|--------|
| External verifiers | Build code/math/schema verifiers for objective scoring | 1 week | Very High (prevents self-grading bias) |
| Self-consistency mode | Sample N times, majority vote — cheap baseline | 2-3 days | High (proven technique) |
| Gate ablation study | Use eval harness to test if all 5 gates help | 3-5 days | Medium (may simplify pipeline) |
| Local→cloud escalation router | Escalate to cloud when verification fails or consistency is low | 1 week | High (cost/quality balance) |
| Wire sandbox into Hermes | ✅ DONE (P1.9) — `execute_python` + `reason` tools live via context-engine plugin; real compression retained; loader-verified 19/19 | — | High (enables tool use) |
| BigBrain memory activation | ✅ DONE — direct SQLite backend, live DB migrated + verified | — | Medium (cross-session context) |

### Phase 2: Medium (2–4 weeks)
| Item | Description | Effort | Impact |
|------|-------------|--------|--------|
| Multi-agent debate (3→5 agents) | ✅ DONE (P2.2) — 5 agents incl. adversarial critic that critiques the provisional winner before consensus; second round on low consensus OR critic flaws; critic_findings exposed | — | Medium-High |
| Structured artifacts | Code blocks, tables, citations with confidence per section | 1–2 days | Medium |
| Constitutional filter | Safety check on final answer before returning | ✅ DONE (P2.3) — `superbrain/constitution.py` + `reasoning.py` integration; fail-closed refuse/sanitize/pass; 24 unit tests; wired into `reason()` with no behavior change when unset | 1–2 days | Medium |
| Speculative decoding | ✅ DONE (P2.1) — KV cache manager + draft-verify decoder; single-model approximation (2nd model can't stage on 8 GB VRAM); cross-gate prefix sharing, acceptance-rate tracking, auto fallback to verify-only | — | Low-Medium |

### Phase 3: Longer (1–2 months)
| Item | Description | Effort | Impact |
|------|-------------|--------|--------|
| Computer use | ✅ DONE (P3.1) — `superbrain/computer_use.py`: browser automation (Playwright, lazy import), file system access with path-traversal guards, terminal control with blocked patterns + approval callback; 32 unit tests; all fail-closed | 2–3 weeks | High |
| Plugin registry | ✅ DONE (P3.2) — `superbrain/plugin_registry.py`: third-party reasoning engine plugin registry with discovery, install, load/unload, compatibility checks, sandbox levels, stats; 20 unit tests | 2 weeks | Medium |
| Paid tier | ✅ DONE (P3.3) — `superbrain/license_service.py`: fingerprint-bound license keys, bind/unlock/rotate, org/member tiers with key limits, encrypted DB fields, HTTP validation server; 17 unit tests | 2–3 weeks | Business |

---

## 7. Current Status Summary

- **FreeReasoningBrain plugin:** Installed at `C:/Users/User/AppData/Local/hermes/plugins/reasoning/__init__.py` (ContextCompressor subclass — compression retained; mirrored in repo `hermes_plugin/`)
- **Hermes config:** `context.engine: reasoning` set in `config.yaml` (fixed Dec 16 — was `reasoning-engine`, which resolved to no plugin and silently fell back to the built-in compressor)
- **SuperBrain API server:** Running on `127.0.0.1:8765`
- **GitHub:** Pushed to `mhafizhan-creator/hermes-superbrain` (main branch)
- **LM Studio:** qwen3.5-9b on 127.0.0.1:1234
- **Pending:** Gateway restart required to activate reasoning engine in Hermes

---

## Request for Claude Feedback

Please review this master plan and provide:

1. **Architecture gaps** — What's missing to match Claude paid reasoning quality?
2. **Priority ordering** — Which improvements give the highest ROI first?
3. **Technical risks** — Any concerns with the hybrid Fable+Astra+Neon approach?
4. **Feature additions** — What should be added before the next release?
5. **Implementation notes** — Specific recommendations for fine-tuning, sandbox, or memory bridge.

Save this as `master_plan.md` and paste into Claude for feedback, then Hermes will build based on the response.
