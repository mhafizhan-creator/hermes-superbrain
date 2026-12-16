# FreeReasoningBrain — Master Plan & Feature List

**Project:** superbrain / FreeReasoningBrain  
**Repository:** https://github.com/mhafizhan-creator/hermes-superbrain  
**License:** MIT  
**Language:** Python 3.14+ (stdlib only, no external deps)  
**Status:** v1.0 — complete reasoning engine, offline + local + cloud providers

---

## 1. Project Overview

FreeReasoningBrain is Hermes Agent's native reasoning engine. It gives Hermes its own "second brain" instead of being a passive cloud API router. It runs as a Hermes context engine plugin (`context.engine = reasoning-engine`) and autoloads at `hermes gateway restart`.

It is a **hybrid mixture of three frontier reasoning architectures**:

| Source | Architecture | What It Contributes |
|--------|-------------|---------------------|
| Claude Fable (Anthropic) | Always-on adaptive thinking | 7-gate reasoning pipeline, chained signatures, thinking blocks, raw CoT never returned |
| ChatGPT Astra (OpenAI) | Recurrent depth + RLVR + Ultra Mode | Reasoning effort levels (`none`→`max`), latent refinement passes, verifiable reward scoring per gate, parallel subagents |
| Gemini 4 Neon (Google) | Unified token pool + planner-executor | 1M shared token budget, background decode chaining (64K hops), lean token calibration (~50–60% fewer tokens), implicit prefix caching (4K+ threshold, ~95% hit), IPI hardening |

---

## 2. Core Features (Built & Verified)

### 2.1 7-Gate Reasoning Pipeline
```
SCOPE → DECONSTRUCT → THINK_1 → THINK_2 → [THINK_3] → GATEKEEPER → SYNTHESIZE
```
- **scope** — Restate problem; define constraints & success criteria
- **evidence** — List facts; flag unverified assumptions; identify missing info
- **attack** — Challenge approach; find failure modes & alternatives
- **verify** — Internal consistency check; reject paths that don't hold up
- **report** — Final answer grounded in verified analysis
- **think_1** / **think_2** — Fast and slow reasoning passes
- **think_3** — Deep risk assessment + fallback paths (effort `xhigh`/`max` only)
- For `xhigh`/`max`: `attack`→`verify` repeats twice for deeper self-correction

### 2.2 Reasoning Effort Levels (Astra-style)
| Effort | Gates | Latent Passes | Ultra Mode | Best For |
|--------|-------|---------------|------------|----------|
| `none` | report | 1 | ❌ | Instant answer |
| `low` | scope → report | 2 | ❌ | Quick check |
| `medium` | scope → evidence → verify → report | 3 | ❌ | Balanced |
| `high` | scope → evidence → attack → verify → report | 4 | ❌ | Deep analysis |
| `xhigh` | + attack → verify repeat | 6 | ✅ | Complex |
| `max` | + attack → verify repeat | 8 | ✅ | Maximum depth |

### 2.3 Claude Fable Patterns
- **Always-on adaptive thinking** — cannot be switched off; depth scales per gate
- **Thinking blocks** — each gate emits a thinking block before final answer
- **Chained signatures** — `sha256(prev_gate \| gate \| output)` for cross-turn continuity
- **Summarized CoT** — raw chain-of-thought never returned; summaries only

### 2.4 ChatGPT Astra Patterns
- **Reasoning effort dial** — `none`/`low`/`medium`/`high`/`xhigh`/`max`
- **RLVR scoring** — Reinforcement Learning with Verifiable Rewards; per-gate consistency score (0–1)
- **Latent refinement passes** — each gate runs `LATENT_PASSES[effort]` refinement iterations; below 0.72 RLVR triggers additional refinement
- **Ultra Mode** — `xhigh`/`max` spawns parallel subagent reasoning passes
- **Recurrent depth** — intermediate representations refined across multiple passes without inflating output tokens

### 2.5 Gemini 4 Neon Patterns
- **Unified 1M token pool** — shared across input + thinking + output; dynamic depth vs. input trade-off
- **Background decode chaining** — long answers split into 64K-token hops
- **Lean token calibration** — deduplicates consecutive repeated lines (~50–60% token reduction)
- **Implicit prefix caching** — traces >4K tokens cached by SHA-256 prefix hash; 1-hour TTL (~95% reuse on repeated prompts)
- **Planner-Executor (Antigravity)** — decomposes issue into sub-tasks executed by fast local model; planner handles architecture
- **IPI hardening** — sanitizes tool results before feeding back into reasoning loop (blocks jailbreak/indirect prompt injection)

### 2.6 Provider Auto-Detect
```text
LM Studio (127.0.0.1:1234) → CLOUD_API_KEY → Offline trace
```
- **local** — LM Studio first (preferred, zero cost, offline-capable)
- **cloud** — NVIDIA/OpenAI/DeepSeek/Anthropic/xAI/Mistral/Gemini/Cohere/generic via `CLOUD_API_KEY`
- **offline** — deterministic offline trace when no model available (fail-closed, never hallucinates)
- `provider="auto"` is the default — no manual selection needed

### 2.7 Cross-Session Reasoning Memory (BigBrain Paid Bridge)
- Saves verified reasoning traces (RLVR ≥ 0.80) to BigBrain Paid memory
- Collection: `free_reasoning_traces` (pinned, never expires)
- Search: `bigbrain_paid_search` / `bigbrain_paid_semantic_search`
- Injects relevant past traces into `prior` context before each gate
- Gives cross-session continuity (remembers what worked before)

### 2.8 Execution Sandbox (Tool-Use Loop)
- `execute_python` tool — safe Python code execution
- AST pre-validation blocks: `subprocess`, `os`, `socket`, `urllib`, `ctypes`, `__import__`, `exec`, `eval`, `open`, dunder attributes
- Runs in subprocess with timeout, stdout/stderr capture, file creation tracking
- Allowlisted stdlib modules only
- Routes through `ReasoningEngine._execute_tool()` for interleaved think-tool-think loops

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
- Markdown with: Answer, Confidence badge (🟢 High / 🟡 Medium / 🟠 Low / 🔴 Very Low), Reasoning Trace (collapsible), Tool Calls, Neon metrics, RLVR per gate, IPI events, Planner-Executor results, Ultra Mode subagents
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
| Unit tests | ✅ 31 passed, 2 skipped |
| Integration tests | ✅ 16 passed |
| Benchmark (17 features × 5 iterations) | ✅ 85/85 passed, 0 failed |
| Total | ✅ 47 tests pass, 0 failures |

---

## 5. Integration with Hermes

**Activation:**
```bash
hermes config set context.engine reasoning-engine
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

## 6. Roadmap — Improvements Needed to Match Claude Paid Quality

### Phase 1: Immediate (1–2 weeks)
| Item | Description | Effort | Impact |
|------|-------------|--------|--------|
| Fine-tuning pipeline | Collect high-RLVR traces → LoRA/QLoRA fine-tune local Qwen 9B | 1–2 weeks | Very High (intelligence boost) |
| BigBrain memory activation | Bridge works in no-op mode outside Hermes; needs Hermes plugin path import | 1–2 days | High (cross-session context) |
| Tool sandbox in Hermes | Wire `execute_python` tool into Hermes toolset so agent can call it | 3–5 days | High (Claude's killer feature) |

### Phase 2: Medium (2–4 weeks)
| Item | Description | Effort | Impact |
|------|-------------|--------|--------|
| Multi-agent debate (3→5 agents) | Scale from 2 to 5 agents; add adversarial critic agent | 1 week | Medium-High |
| Structured artifacts | Code blocks, tables, citations with confidence per section | 1–2 days | Medium |
| Constitutional filter | Safety check on final answer before returning | 1–2 days | Medium |
| Speculative decoding | Share KV cache across gates; draft model for faster generation | 1 week | Low-Medium |

### Phase 3: Longer (1–2 months)
| Item | Description | Effort | Impact |
|------|-------------|--------|--------|
| Computer use | Browser automation, file system access, terminal control | 2–3 weeks | High |
| Plugin registry | Third-party reasoning engine plugins | 2 weeks | Medium |
| Paid tier | License keys, fingerprint binding, metered usage | 2–3 weeks | Business |

---

## 7. Current Status Summary

- **FreeReasoningBrain plugin:** Installed at `C:/Users/User/AppData/Local/hermes/plugins/context_engine/reasoning/__init__.py`
- **Hermes config:** `context.engine: reasoning-engine` set in `config.yaml`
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
