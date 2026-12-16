# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

# superbrain

Make a **small local AI model behave like a much larger one** — not by parameter count, but by how it uses what it has.

**decompose → solve → synthesize → verify** — split complex issues into independently solvable sub-tasks, run them in dependency order, synthesize the answers, and re-decompose only the gaps.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Stdlib only](https://img.shields.io/badge/deps-stdlib%20only-green.svg)](https://docs.python.org/3/)
[![Tests](https://img.shields.io/badge/tests-17%20passed%2C%202%20skipped-brightgreen.svg)](tests/)
[![superbrain plugin](https://img.shields.io/badge/context.engine-decompose-purple.svg)](https://hermes-agent.nousresearch.com/docs)

---

## What it does

| Step | What happens |
|------|-------------|
| **Decompose** | Split a complex issue into the smallest independently solvable sub-tasks, each with concrete acceptance criteria and explicit dependencies. |
| **Solve** | Run sub-tasks in dependency order; each sub-task sees only its dependency results, so a small model never holds the whole issue in context. |
| **Synthesize** | Merge all sub-task solutions into one answer that resolves the entire issue. |
| **Verify & re-decompose gaps** | If any part remains unresolved (or confidence is below threshold), only the gaps are re-decomposed and solved, bounded by `max_depth`. |

## Artifacts

| Path | What it is |
|------|-----------|
| `tool/orchestrator.py` | Standalone CLI. Talks to any OpenAI-compatible local server (LM Studio default http://127.0.0.1:1234). Stdlib only — no openai/lmstudio pip required. Self-tests with a deterministic stub. |
| `plugin/` | superbrain context-engine plugin exposing a decompose_issue tool. Activate via superbrain config set context.engine decompose + superbrain gateway restart. |
| `superbrain/api_server.py` | HTTP server with /health, /v1/decompose, /license/bind endpoints. Dev mode by default — no quotas, no metering. |

## Quick start

### Standalone (LM Studio / Ollama)

```bash
# Via pip package
superbrain --issue "Plan a small product launch end-to-end." --model qwen3.5-9b

# Or directly from the repo
python tool/orchestrator.py --issue "Plan a small product launch end-to-end." --model qwen3.5-9b

# Self-test (no model needed)
superbrain --self-test
# or
python tool/orchestrator.py --self-test
```

Requires a local OpenAI-compatible server (LM Studio) listening on 127.0.0.1:1234.

### superbrain plugin

No manual config required — the `decompose` context engine is autoloaded at superbrain gateway restart via `gateway/plugin_loader.py`.

```bash
superbrain gateway restart
```

Then call the `decompose_issue` tool from any chat:

| Param | Default | Description |
|-------|---------|-------------|
| issue | (required) | The problem to decompose and solve |
| model | qwen3.5-9b | Model name to route to |
| base_url | http://127.0.0.1:1234 | OpenAI-compatible endpoint |
| max_depth | 3 | Max re-decompose depth for gaps |
| confidence_threshold | 0.7 | Below this, gaps are re-decomposed |
| cache_dir | ~/.cache/superbrain | Disk cache directory |
| max_tokens_per_subtask | 500 | Token budget per sub-task |

Returns JSON: {final_answer, resolved, confidence, subtasks, solutions, gaps, depth, tokens_used}.

## Config file

Create ~/.config/superbrain/config.yaml:

```yaml
model: qwen3.5-9b
base_url: http://127.0.0.1:1234
cache_dir: ~/.cache/superbrain
max_depth: 3
confidence_threshold: 0.7
max_tokens_per_subtask: 500
```

CLI flags always override config file values.

## Architecture

```mermaid
flowchart TD
    Issue["Complex Issue"] --> Decompose[Decompose]
    Decompose --> Subtasks[Independent Sub-tasks]
    Subtasks --> Solve[Solve in Dependency Order]
    Solve --> Synthesize[Synthesize]
    Synthesize --> Verify{Verified?}
    Verify -- Yes --> Final[Final Answer]
    Verify -- No --> Gaps[Re-decompose Gaps Only]
    Gaps --> Solve
```

- Local-first: every request goes through your own LM Studio / Ollama instance
- Stdlib-only: no openai, aiohttp, or psutil required in production
- Disk-backed result cache with TTL
- Bounded recursion via max_depth — never loops forever

## Free vs paid

| | Free (this repo) | Paid (coming soon) |
|---|---|---|
| **Stack** | Hermes + LM Studio / Ollama + cloud AI APIs | Hermes + cloud AI APIs |
| **Local AI** | Yes (LM Studio / Ollama) | Yes |
| **Cloud AI APIs** | Yes (OpenAI, DeepSeek, NVIDIA, xAI, Mistral, Anthropic, Gemini, Cohere, generic OpenAI-compatible) with compression | Yes |
| **Cloud token savings (~20%)** | Yes — `compress_issue` applied to remote calls | Yes |
| **License keys** | Not required | RM10 / RM20 / RM50 per month tiers |
| **Machine fingerprint binding** | Optional | Yes — non-transferable keys, 7-day grace unlock |
| **License service** | SQLite store, real validation | stdlib HTTP service, gateway plugin autoload |
| **Multi-key tier enforcement** | No | Yes — 1 / 2–5 / 5–15 keys |
| **Cost** | FREE forever | Subscription |

**Local-first by default.** Cloud-backed calls are opt-in — set `CLOUD_API_KEY` and use `provider: "openai"`, `"deepseek"`, `"nvidia"`, `"xai"`, `"mistral"`, `"anthropic"`, `"gemini"`, `"cohere"`, or `"generic"` in your request. For `"generic"`, also supply `base_url` pointing to any OpenAI-compatible endpoint.

See [ROADMAP.md](./ROADMAP.md) for the paid-tier rollout plan.

---

## FreeReasoningBrain — Hermes' Native Reasoning Brain

> **Your agent's second brain.** A reasoning engine inspired by published patterns from frontier models, autoloaded and provider-agnostic.

### 🧠 What It Is

`FreeReasoningBrain` is Hermes' native reasoning brain — a **reasoning engine inspired by published patterns** from frontier models. It runs as a Hermes context engine plugin, autoloaded at gateway restart, exposing a `reason` tool that any agent can call.

### 🧩 Design Inspiration

This engine implements patterns **inspired by** published research and documentation from frontier AI labs:

| Pattern Source | What It Contributes |
|----------------|---------------------|
| **Claude (Anthropic)** | Adaptive thinking blocks, gated reasoning steps, self-verification with re-attack recovery, chained signatures for cross-turn continuity |
| **GPT-4/o (OpenAI)** | Multi-pass reasoning depth (Light → Medium → Extra High → Ultra), self-consistency scoring per gate, iterative refinement passes, Ultra Mode parallel subagents |
| **Gemini (Google)** | Unified token pool, background decode chaining, output deduplication, planner-executor pattern, prefix caching, IPI hardening |

*Note: This is not an official implementation of any proprietary system. It implements publicly documented reasoning patterns.*

### 🔄 The 5-Gate Reasoning Pipeline

```
SCOPE → EVIDENCE → ATTACK → VERIFY → REPORT
```

Each gate emits a **thinking block** with:
- **Chained signatures** for cross-turn reasoning continuity
- **Self-consistency scores** per gate (0.0–1.0 rating)
- **Iterative refinement passes** (configurable per effort level)
- **Token budget tracking** across the unified pool

### ⚡ Planner-Executor (Antigravity Orchestrator)

Enable `planner_mode: true` to split complex issues into parallel subagent passes:
- **Planner** decomposes into independent sub-tasks
- **Executor** (fast local model) executes routine sub-tasks
- **Verifier** cross-checks subagent consistency
- Results folded back into main reasoning trace

### 🛡️ IPI Hardening (Indirect Prompt Injection)

All tool results are sanitized before re-entering the reasoning loop:
- Strips instruction-override attempts
- Removes system-prompt leakage
- Blocks jailbreak patterns
- Truncates excessive output (8K char limit)

### 🎯 Provider-Agnostic

| Provider | Model | Use Case |
|----------|-------|----------|
| **Local (default)** | `gem4q4` (LM Studio) | Private, zero-cost, offline-capable |
| **NVIDIA** | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Visual + reasoning, high throughput |
| **DeepSeek** | `deepseek-chat` | Cost-efficient reasoning |
| **OpenAI** | `gpt-4o-mini` / `gpt-4o` | General purpose |
| **Anthropic** | `claude-3.5-sonnet` | Long context, careful reasoning |
| **xAI** | `grok-3` | Real-time + reasoning |
| **Mistral** | `mistral-large-latest` | Multilingual + reasoning |
| **Gemini** | `gemini-2.0-flash` | Speed + large context |
| **Cohere** | `command-r-plus` | RAG + reasoning |
| **Generic** | Any OpenAI-compatible | Custom endpoints |

### 🚀 Quick Start

```bash
# Activate (one-time)
hermes config set context.engine reasoning-engine
hermes gateway restart

# Use from any chat
/reason "Explain why OTDR traces are non-linear at splice points" --effort high

# Or via API
curl -X POST http://127.0.0.1:8765/v1/reason \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"issue": "Design a 12km fault-tolerant fiber network", "effort": "high", "planner_mode": true}'
```

### 🎛️ Effort Levels

| Effort | Gates | Refinement Passes | Ultra Mode | Use Case |
|--------|-------|-------------------|------------|----------|
| `none` | REPORT only | 1 | ❌ | Instant answer |
| `low` | SCOPE + REPORT | 2 | ❌ | Quick check |
| `medium` | SCOPE→EVIDENCE→VERIFY→REPORT | 3 | ❌ | Balanced |
| `high` | + ATTACK | 4 | ❌ | Deep analysis |
| `xhigh` | + ATTACK×2 | 6 | ✅ | Complex |
| `max` | + ATTACK×2 | 8 | ✅ | Maximum depth |

### 🔌 Provider Switching

```bash
# Local (default) — LM Studio on 127.0.0.1:1234
/reason "Your issue" --provider auto

# Cloud — NVIDIA
/reason "Your issue" --provider nvidia --cloud-api-key $NVIDIA_API_KEY

# Cloud — DeepSeek
/reason "Your issue" --provider deepseek --cloud-api-key $DEEPSEEK_API_KEY
```

### 📊 Example Output

```json
{
  "issue": "Why is OTDR trace non-linear at splice points?",
  "effort": "high",
  "gates": ["scope", "evidence", "attack", "verify", "report"],
  "thinking": [
    {"gate": "scope", "thinking": "SCOPE: Problem restated...", "consistency_score": 0.88, "refinement_passes": 4},
    {"gate": "evidence", "thinking": "EVIDENCE: Physics of splice loss...", "consistency_score": 0.85, "refinement_passes": 4},
    {"gate": "attack", "thinking": "ATTACK: Challenging assumptions...", "consistency_score": 0.82, "refinement_passes": 4},
    {"gate": "verify", "thinking": "VERIFY: Consistency check...", "consistency_score": 0.91, "refinement_passes": 4},
    {"gate": "report", "thinking": "FINAL ANSWER...", "consistency_score": 0.94, "refinement_passes": 1}
  ],
  "answer": "OTDR non-linearity at splices stems from...",
  "reasoning_tokens": 4187,
  "refinement_passes_total": 17,
  "consistency_scores": {"scope": 0.88, "evidence": 0.85, "attack": 0.82, "verify": 0.91, "report": 0.94},
  "decode_hops": 1,
  "lean_savings": 1247,
  "provider": "local",
  "model": "gem4q4",
  "signature": "a1b2c3d4..."
}
```

---

## Free vs paid

| | Free (this repo) | Paid (coming soon) |
|---|---|---|
| **Stack** | Hermes + LM Studio / Ollama + cloud AI APIs | Hermes + cloud AI APIs |
| **Local AI** | Yes (LM Studio / Ollama) | Yes |
| **Cloud AI APIs** | Yes (OpenAI, DeepSeek, NVIDIA, xAI, Mistral, Anthropic, Gemini, Cohere, generic OpenAI-compatible) with compression | Yes |
| **Cloud token savings (~20%)** | Yes — `compress_issue` applied to remote calls | Yes |
| **License keys** | Not required | RM10 / RM20 / RM50 per month tiers |
| **Machine fingerprint binding** | Optional | Yes — non-transferable keys, 7-day grace unlock |
| **License service** | SQLite store, real validation | stdlib HTTP service, gateway plugin autoload |
| **Multi-key tier enforcement** | No | Yes — 1 / 2–5 / 5–15 keys |
| **Cost** | FREE forever | Subscription |

**Local-first by default.** Cloud-backed calls are opt-in — set `CLOUD_API_KEY` and use `provider: "openai"`, `"deepseek"`, `"nvidia"`, `"xai"`, `"mistral"`, `"anthropic"`, `"gemini"`, `"cohere"`, or `"generic"` in your request. For `"generic"`, also supply `base_url` pointing to any OpenAI-compatible endpoint.

See [ROADMAP.md](./ROADMAP.md) for the paid-tier rollout plan.

## Installation

```bash
# From PyPI (when published)
pip install superbrain

# From source
git clone https://github.com/YOUR-USERNAME/superbrain.git
cd superbrain
pip install -e .
```

## Tests

```bash
python -m pytest
# 47 passed, 2 skipped
```

Tests run against a stubbed model — no API keys or external calls required.

## Current Status

**Version:** v0.9 — evaluation pending  
**Evaluation baseline:** 48.6% accuracy (math 100%, fiber 46.7%, code 0%)  
**Security:** P0 foundation complete (sandbox isolation, API auth, eval harness)  
**Integration:** Memory bridge and sandbox implemented but not yet wired into Hermes toolset

## Contributing

MIT licensed — build on it, ship services on it. Issues and PRs welcome.

---

Built for SuperBrain by Nous Research. Local-first, stdlib-only, fail-closed by design.

<div align="center">

### 🛠️ CI Pipeline Status

[![CI Pipeline](https://img.shields.io/badge/CI-Pipeline%20Green-brightgreen?style=for-the-badge)](./actions)
[![Security Scan](https://img.shields.io/badge/Security-Daily%20Scan-blue?style=for-the-badge)](.github/workflows/security.yml)
[![Code Coverage](https://img.shields.io/badge/Coverage-85%2B-green?style=for-the-badge)](./coverage-badge.svg)

</div>

---

## 🚀 Quick Start (CI/CD Enabled)

```bash
git clone https://github.com/mhafizhan-creator/hermes-superbrain.git
cd hermes-superbrain
git checkout main  # Always start from latest stable
pip install -e ".[dev]"  # Installs + dev tools
pytest --tb=short  # Run full test suite
```

## 🔄 CI/CD Pipeline Features

### Automated on Every Push/Pull Request

| Stage | What It Does | Runs On |
|-------|-------------|---------|
| **Security Scan** | Dependency audit, container scan, secrets detection, license compliance | Every PR |
| **Lint & Test** | pytest + py_compile validation across all modules | Every PR |
| **Code Style** | Ruff lint check (optional), doc verification | Every PR |
| **Auto-Promote** | Promotes latest `main` commit to new version tag for immediate use | Pushes to main only |

### Scheduled Jobs (Weekly)

- 🔐 Secrets audit — Scans commits for exposed credentials
- 📋 License compliance check
- 🕒 Security posture review

### Branch Protection

- ✅ Requires passing CI before merge
- ✅ Prevents direct `main` branch pushes
- ✅ CODEOWNERS enforced (see `.github/CODEOWNERS`)

---

## 🔑 PR Guidelines

1. **One feature per branch** — Descriptive names: `feat/hybrid-routing-algorithm`, not `update`
2. **Squash commits** — Logical changes, no WIP commits in final PR
3. **Test coverage** — New features must have tests (85%+ target)
4. **Documentation** — Update README/docs if public API changed

See [`CONTRIBUTING.md`](./CONTRIBUTING.md#pr-requirements) for details.
