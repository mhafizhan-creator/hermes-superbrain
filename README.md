# hermes-superbrain

Make a **small local AI model behave like a much larger one** — not by parameter count, but by how it uses what it has.

**decompose → solve → synthesize → verify** — split complex issues into independently solvable sub-tasks, run them in dependency order, synthesize the answers, and re-decompose only the gaps.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Stdlib only](https://img.shields.io/badge/deps-stdlib%20only-green.svg)](https://docs.python.org/3/)
[![Tests](https://img.shields.io/badge/tests-17%20passed%2C%202%20skipped-brightgreen.svg)](tests/)
[![Hermes plugin](https://img.shields.io/badge/context.engine-decompose-purple.svg)](https://hermes-agent.nousresearch.com/docs)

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
| `plugin/` | Hermes Agent context-engine plugin exposing a decompose_issue tool. Activate via hermes config set context.engine decompose + hermes gateway restart. |
| `hermes_superbrain/api_server.py` | HTTP server with /health, /v1/decompose, /license/bind endpoints. Dev mode by default — no quotas, no metering. |

## Quick start

### Standalone (LM Studio / Ollama)

```bash
# Via pip package
hermes-superbrain --issue "Plan a small product launch end-to-end." --model qwen3.5-9b

# Or directly from the repo
python tool/orchestrator.py --issue "Plan a small product launch end-to-end." --model qwen3.5-9b

# Self-test (no model needed)
hermes-superbrain --self-test
# or
python tool/orchestrator.py --self-test
```

Requires a local OpenAI-compatible server (LM Studio) listening on 127.0.0.1:1234.

### Hermes plugin

No manual config required — the `decompose` context engine is autoloaded at Hermes gateway restart via `hermes_gateway/plugin_loader.py`.

```bash
hermes gateway restart
```

Then call the `decompose_issue` tool from any chat:

| Param | Default | Description |
|-------|---------|-------------|
| issue | (required) | The problem to decompose and solve |
| model | qwen3.5-9b | Model name to route to |
| base_url | http://127.0.0.1:1234 | OpenAI-compatible endpoint |
| max_depth | 3 | Max re-decompose depth for gaps |
| confidence_threshold | 0.7 | Below this, gaps are re-decomposed |
| cache_dir | ~/.cache/hermes-superbrain | Disk cache directory |
| max_tokens_per_subtask | 500 | Token budget per sub-task |

Returns JSON: {final_answer, resolved, confidence, subtasks, solutions, gaps, depth, tokens_used}.

## Config file

Create ~/.config/hermes-superbrain/config.yaml:

```yaml
model: qwen3.5-9b
base_url: http://127.0.0.1:1234
cache_dir: ~/.cache/hermes-superbrain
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

## Installation

```bash
# From PyPI (when published)
pip install hermes-superbrain

# From source
git clone https://github.com/YOUR-USERNAME/hermes-superbrain.git
cd hermes-superbrain
pip install -e .
```

## Tests

```bash
python -m pytest
# 17 passed, 2 skipped
```

Tests run against a stubbed model — no API keys or external calls required.

## Contributing

MIT licensed — build on it, ship services on it. Issues and PRs welcome.

---

Built for Hermes Agent by Nous Research. Local-first, stdlib-only, fail-closed by design.
