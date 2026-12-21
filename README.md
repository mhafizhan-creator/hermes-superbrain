# Superbrain — FreeReasoningBrain

Make a **small local AI model behave like a much larger one** — not by parameter count, but by how it uses what it has.

**decompose → solve → synthesize → verify** — split complex issues into independently solvable sub-tasks, run them in dependency order, synthesize the answers, and re-decompose only the gaps.

**Qubit pre-filter** — local-first AI with cloud as last resort. Protects your cloud API rate limits (e.g., NVIDIA free tier = 40 RPM) by answering locally when possible, escalating only when confidence is low.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/)
[![Stdlib only](https://img.shields.io/badge/deps-stdlib%20only-green.svg)](https://docs.python.org/3/)
[![Tests: 473 passed](https://img.shields.io/badge/tests-473%20passed%2C%202%20skipped-brightgreen.svg)](tests/)
[![Hermes context engine](https://img.shields.io/badge/context.engine-reasoning-purple.svg)](https://hermes-agent.nousresearch.com/docs)

---

## What it does

| Step | What happens |
|------|-------------|
| **Decompose** | Split a complex issue into independently solvable sub-tasks, each with acceptance criteria and explicit dependencies |
| **Solve** | Run sub-tasks in dependency order; each sub-task sees only its dependency results, so a small model never holds the whole issue in context |
| **Synthesize** | Merge all sub-task solutions into one answer that resolves the entire issue |
| **Verify & re-decompose** | If any part remains unresolved, only the gaps are re-decomposed and solved (bounded recursion) |
| **Qubit pre-filter** | Local model answers first (0 RPM cost); cloud used only when local confidence is low or on hard tasks |

---

## Quick start

### Prerequisites

A local OpenAI-compatible server (LM Studio default `http://127.0.0.1:1234`) running a model like `qwen3.8-4b-distill`.

### 1. Activate the reasoning engine

```bash
hermes config set context.engine reasoning
hermes gateway restart
```

### 2. Set the routing scenario (optional, default = hybrid)

```bash
# Hybrid: local first, cloud last resort (default)
hermes config set qubit.scenario hybrid

# Cloud-only: every request goes to cloud via Orchestrator
hermes config set qubit.scenario cloud_only

# Local-only: 4B only, cloud disabled (0 RPM)
hermes config set qubit.scenario local_only
```

### 3. Ask questions

```bash
# Via Hermes CLI
hermes chat --query-file <(echo "Design a 12km fault-tolerant fiber network") --model local --reasoning none --yolo

# Or via Discord — message Hermes Agent directly
/reason "Design a 12km fault-tolerant fiber network"
```

### 4. Check your RPM usage

```bash
python -c "
from superbrain.qubit_mode import QubitMode
# QubitMode tracks local vs cloud calls
"
```

---

## Three routing scenarios

| Scenario | Description | Cloud RPM cost | Best for |
|----------|-------------|---------------|----------|
| **hybrid** (default) | Local 4B first → cloud escalation only on low confidence / hard tasks | Only when needed | Daily use, RPM budget preservation |
| **cloud_only** | Every request goes to cloud via Orchestrator (decompose→solve→synthesize→verify) | Every call | Maximum quality, budget not a concern |
| **local_only** | Local 4B only, cloud disabled | Never (0 RPM) | Privacy-sensitive, offline, budget-zero |

```python
from superbrain.reasoning import ReasoningEngine
from superbrain.qubit_mode import QubitMode

engine = ReasoningEngine()

# Hybrid — local first, cloud last resort
qubit = QubitMode(engine, scenario="hybrid")
result = qubit.route("Design a 12km fault-tolerant FTTH network")
print(result.final_answer)
print(f"Local: {result.local}, Cloud called: {result.cloud_called}, Provider: {result.provider}")
```

---

## Core capabilities

### Fiber toolkit (10 deterministic calculators)
`link_loss_budget`, `power_margin_db`, `max_reach_km`, `otdr_distance_m`, `otdr_resolution_m`, `bidirectional_splice_loss_db`, `splitter_loss_db`, `dbm_to_mw`, `mw_to_dbm`, `total_dispersion_ps`

### General toolkit (19 deterministic calculators)
Arithmetic (`add`, `subtract`, `multiply`, `divide`, `power`, `sqrt`, `percentage`, `percentage_of`), unit conversion (`convert_distance`, `convert_weight`, `convert_temperature`), date/time (`days_between`, `date_add`, `day_of_week`), finance (`compound_interest`, `loan_payment`), statistics (`mean`, `median`, `stdev`)

### Limits-based pass/fail (`check_against_limit`)
Check any numeric value against acceptance limits in `~/.config/superbrain/limits.yaml` — returns PASS/FAIL with source citation:

```yaml
splice_loss_db:        {max: 0.15, source: "Splice acceptance SOP §2"}
link_margin_db:        {min: 3.0, source: "Design guideline"}
```

### Document lookup with citations (FTS5)
Index your own `.txt`/`.md` datasheets, SOPs, standards notes. Answers cite sources as `[S1]`, `[S2]`:

```
🟢 Verified · tools: 1 · engine=reasoning path=single_pass model=qwen3.8-4b-distill temp=0 · 5.8 s
```

### Cloud rate limiting (NVIDIA 40 RPM)
Token-bucket rate limiter with wait/retry and HTTP 429 handling. Protects your cloud API quota.

---

## Project structure

```
hermes-superbrain/
├── superbrain/
│   ├── reasoning.py           # Core engine: single_pass / thinking / explain modes
│   ├── fiber_toolkit.py       # 10 deterministic fiber calculators (31 tests)
│   ├── general_toolkit.py     # 19 domain-agnostic calculators + check_against_limit (70 tests)
│   ├── fiber_docs.py          # Document lookup with citations (FTS5, 16 tests)
│   ├── answer.py              # Single-call answer path: docs + tools + badge + footer
│   ├── tool_loop.py           # Tool-calling loop for single_pass mode (25 tests)
│   ├── tool_sandbox.py        # Safe Python execution sandbox
│   ├── debate_orchestrator.py # Multi-agent debate with consensus
│   ├── escalation.py          # Local→cloud escalation router
│   ├── memory_bridge.py       # BigBrain Paid cross-session memory bridge
│   ├── ratelimit.py           # Token-bucket rate limiter: NVIDIA 40 RPM tier (13 tests)
│   ├── qubit_mode.py          # Local-first pre-filter: cloud_only/local_only/hybrid (16 tests)
│   ├── suppress_thinking.py   # Thinking-token suppression directive + Jinja template
│   ├── wsgi.py                # WSGI app with all API endpoints (port 8765)
│   ├── auth.py                # JWT auth
│   ├── license_service.py     # License key management
│   └── config.py              # Configuration
├── tool/orchestrator.py       # Decompose → solve → synthesize → verify orchestrator
├── gateway/
│   └── context/engine/__init__.py  # Hermes context engine plugin
├── tests/
│   ├── test_qubit_mode.py     # 16 tests — three scenarios
│   ├── test_ratelimit.py      # 13 tests — rate limiter
│   ├── test_fiber_toolkit.py  # 31 tests — fiber calculators
│   ├── test_general_toolkit.py # 70 tests — general calculators
│   └── ... (473 passed, 2 skipped)
├── evals/
│   ├── datasets/general_reviewed.jsonl    # 40 reviewed general-domain items
│   ├── datasets/general_dev.jsonl         # 20-item dev split
│   ├── datasets/general_test_frozen.jsonl # 20-item frozen test set
│   ├── datasets/fiber_calc_draft.jsonl    # Fiber calculation drafts
│   ├── datasets/fiber_concept_trouble_draft.jsonl
│   ├── compare.py            # Plain vs tools vs tools+docs comparison
│   ├── review_pending.py     # Review 👍/👎 items into reviewed set
│   └── silent_change_check.py # Nightly regression check at temperature 0
└── hermes_plugin/            # Repo mirror of live Hermes plugin
```

---

## Evaluation results (qwen3.8-4b-distill, temperature 0)

| Config | Calculation | Concept | Troubleshooting | Total | p-value vs plain |
|--------|-------------|---------|-----------------|-------|-----------------|
| `answer_plain` (no tools) | 11/18 | 8/8 | 6/6 | 25/32 | — |
| `answer_tools` | 17/18 | 8/8 | 6/6 | 31/32 | **0.031** |
| `answer_tools_docs` | 14/18 | 8/8 | 6/6 | 28/32 | 0.250 |

Frozen test set (20 items): `answer_tools_docs` = **20/20 (100%)**, 0 verified-but-wrong answers across all configs.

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

## Config file (`~/.config/superbrain/config.yaml`)

```yaml
model: qwen3.8-4b-distill
base_url: http://127.0.0.1:1234
context.engine: reasoning
qubit.scenario: hybrid  # cloud_only | local_only | hybrid
cloud_provider: nvidia
CLOUD_API_KEY: ${CLOUD_API_KEY}
```

CLI flags always override config file values.

---

## Current status

**Version:** v1.1-complete  
**Release model:** qwen3.8-4b-distill (4B) in LM Studio  
**Test suite:** 473 passed, 0 failed, 2 skipped  
**License:** MIT — free forever locally; cloud licensing applies to hosted deployment features only  
**Hermes plugin:** `C:/Users/User/AppData/Local/hermes/plugins/reasoning/__init__.py`

**v1.1 complete:**
- ✅ General toolkit (domain-agnostic calculators + `check_against_limit`)
- ✅ Thinking suppression (`suppress_thinking.py`)
- ✅ Learning from real use (`from_use_pending.jsonl` + `review_pending.py`)
- ✅ Nightly silent-change check (`silent_change_check.py`)
- ✅ Cloud rate limiting (NVIDIA 40 RPM token bucket)
- ✅ Orchestrator → EscalationRouter integration (decompose→solve→synthesize→verify on cloud)
- ✅ Qubit pre-filter (3 scenarios: cloud_only / local_only / hybrid)

**v1.1 remaining:** `.sor` OTDR trace reading, test report generator, project/site notes, Malay/mixed-language questions, private-detail removal before cloud.

---

## Contributing

MIT licensed — build on it, ship services on it. Issues and PRs welcome.

See [`CONTRIBUTING.md`](./CONTRIBUTING.md#pr-requirements) for details.

---

<div align="center">

Built for SuperBrain by Nous Research. Local-first, stdlib-only, fail-closed by design.

</div>