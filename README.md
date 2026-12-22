# Superbrain — FreeReasoningBrain

Make a **small local AI model behave like a much larger one** — not by parameter count, but by how it uses what it has.

**decompose → solve → synthesize → verify** — split complex issues into small-model-solvable sub-tasks, run them in dependency order, synthesize one answer, and re-decompose only the gaps.

**Qubit pre-filter** — local-first AI with cloud as last resort. Protects your cloud API rate limits (e.g., NVIDIA free tier = 40 RPM) by answering locally when possible, escalating only when confidence is low.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/)
[![Stdlib only](https://img.shields.io/badge/deps-stdlib%20only-green.svg)](https://docs.python.org/3/)
[![Tests: 473 passed](https://img.shields.io/badge/tests-473%20passed%2C%202%20skipped-brightgreen.svg)](tests/)

---

## What it does

| Step | What happens |
|------|-------------|
| **Decompose** | Split a complex issue into independently solvable sub-tasks with acceptance criteria and explicit dependencies |
| **Solve** | Run sub-tasks in dependency order; each sees only its dependency results |
| **Synthesize** | Merge all sub-task solutions into one answer |
| **Verify & re-decompose** | Re-decompose only unresolved gaps (bounded recursion) |
| **Qubit pre-filter** | Local model answers first (0 RPM cost); cloud used only on low confidence / hard tasks |

---

## Quick start

### 1. Prerequisites

A local OpenAI-compatible server (LM Studio default `http://127.0.0.1:1234`) running a model like `qwen3.8-4b-distill`.

### 2. Activate the reasoning engine

```bash
hermes config set context.engine reasoning
hermes gateway restart
```

### 3. Set the routing scenario

```bash
# Hybrid: local first, cloud last resort (default)
hermes config set qubit.scenario hybrid

# Cloud-only: every request goes to cloud
hermes config set qubit.scenario cloud_only

# Local-only: 4B only, cloud disabled (0 RPM)
hermes config set qubit.scenario local_only
```

### 3. Ask questions

```bash
hermes chat --query-file <(echo "Design a 12km fault-tolerant fiber network") --model local --reasoning none --yolo
```

---

## Three routing scenarios

| Scenario | Description | Cloud RPM cost | Best for |
|----------|-------------|---------------|----------|
| **hybrid** (default) | Local first → cloud only on low confidence / hard tasks | Only when needed | Daily use, RPM budget preservation |
| **cloud_only** | Every request goes to cloud | Every call | Maximum quality, budget not a concern |
| **local_only** | Local 4B only, cloud disabled | Never (0 RPM) | Privacy-sensitive, offline, budget-zero |

---

## Core capabilities

- **Fiber toolkit** — 10 deterministic calculators (link loss, power margin, max reach, OTDR distance/resolution, bidirectional splice loss, splitter loss, dBm↔mW, chromatic dispersion)
- **General toolkit** — 19 calculators: arithmetic, unit conversion, date/time, finance (compound interest, loan payment), statistics (mean, median, stdev)
- **Limits-based pass/fail** (`check_against_limit`) — PASS/FAIL verdict with source citation from `limits.yaml`
- **Document lookup with citations** — FTS5 search over your `.txt`/`.md` datasheets; answers cite sources as `[S1]`, `[S2]`
- **Cloud rate limiting** — token-bucket with wait/retry and HTTP 429 handling (NVIDIA 40 RPM tier)

---

## Evaluation results (qwen3.8-4b-distill, temperature 0)

| Config | Calculation | Concept | Troubleshooting | Total |
|--------|-------------|---------|-----------------|-------|
| `answer_plain` (no tools) | 11/18 | 8/8 | 6/6 | 25/32 |
| `answer_tools` | 17/18 | 8/8 | 6/6 | 31/32 |
| `answer_tools_docs` | 14/18 | 8/8 | 6/6 | 28/32 |

**Tools improve fiber calculation accuracy by 20 percentage points (73.3% → 93.3%), p = 0.031.**

---

## Installation

```bash
# Clone
git clone https://github.com/mhafizhan-creator/hermes-superbrain.git
cd hermes-superbrain

# Install editable
pip install -e .

# Activate reasoning engine in Hermes
hermes config set context.engine reasoning
hermes gateway restart

# Run tests
python -m pytest
# 473 passed, 2 skipped
```

---

## Config (`~/.config/superbrain/config.yaml`)

```yaml
model: qwen3.8-4b-distill
base_url: http://127.0.0.1:1234
context.engine: reasoning
qubit.scenario: hybrid   # cloud_only | local_only | hybrid
cloud_provider: nvidia
```

CLI flags always override config file values.

---

## Current status

**Version:** v1.2.0  
**Release model:** qwen3.8-4b-distill (4B) in LM Studio  
**Test suite:** 473 passed, 0 failed, 2 skipped  
**License:** MIT — free forever locally; cloud licensing applies to hosted deployment features only

**v1.2 complete:**
- General toolkit (domain-agnostic calculators + `check_against_limit`)
- Thinking suppression (`suppress_thinking.py`)
- Learning from real use (`from_use_pending.jsonl` + `review_pending.py`)
- Nightly silent-change check (`silent_change_check.py`)
- Cloud rate limiting (NVIDIA 40 RPM token bucket)
- Orchestrator → EscalationRouter integration (decompose→solve→synthesize→verify on cloud)
- Qubit pre-filter (3 scenarios: cloud_only / local_only / hybrid)
- All 100+ deep-hunt bug fixes across 45+ files

---

## Contributing

MIT licensed — build on it, ship services on it. Issues and PRs welcome.

Built for SuperBrain by Nous Research. Local-first, stdlib-only, fail-closed by design.
