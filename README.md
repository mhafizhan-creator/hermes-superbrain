# hermes superbrain

Make a **small local AI model behave like a much larger one** — not by parameter count, but by how it uses what it has:

**decompose → solve → synthesize → verify**

1. **Decompose** — split a complex issue into the smallest independently solvable sub-tasks, each with concrete acceptance criteria and explicit dependencies.
2. **Solve** — run sub-tasks in dependency order; each sub-task sees only its dependency results, so a small model never has to hold the whole issue in context.
3. **Synthesize** — merge all sub-task solutions into one answer that resolves the entire issue.
4. **Verify & re-decompose gaps** — if any part remains unresolved (or confidence is below threshold), only the gaps are re-decomposed and solved, bounded by `max_depth`.

Delivered as two artifacts:

| Path | What it is |
|------|-----------|
| `tool/orchestrator.py` | Standalone CLI that talks to any OpenAI-compatible local server (LM Studio default `http://127.0.0.1:1234`). Stdlib only — no `openai`/`lmstudio` pip required. Self-tests with a deterministic stub. |
| `plugin/` | Hermes Agent context-engine plugin exposing a `decompose_issue` tool. Activate via `hermes config set context.engine decompose` + `hermes gateway restart`. |

Packaged as `hermes-superbrain` (pip-installable, `hermes-superbrain` CLI entry point) with Rich-formatted output and YAML config file support.

## Quick start — standalone (LM Studio)

```bash
# Via pip package (Rich CLI, config file, progress spinner)
hermes-superbrain --issue "Plan a small product launch end-to-end." --model qwen3.5-9b

# Or directly from the repo
python tool/orchestrator.py --issue "Plan a small product launch end-to-end." --model qwen3.5-9b
```

Requires a local OpenAI-compatible server (LM Studio) listening on `127.0.0.1:1234`.

Run the self-test (no model needed):

```bash
hermes-superbrain --self-test
# or
python tool/orchestrator.py --self-test
```

## Quick start — Hermes plugin

```bash
hermes config set context.engine decompose
hermes gateway restart
```

Then call the `decompose_issue` tool from any chat with `issue` (required), plus optional `model`, `base_url` (default `http://127.0.0.1:1234`), `max_depth` (default 3), `confidence_threshold` (default 0.7), `cache_dir`, and `max_tokens_per_subtask`. Returns JSON: `{final_answer, resolved, confidence, subtasks, solutions, gaps, depth, tokens_used}`.

The plugin also exposes `get_config_schema()` for `hermes memory setup`: `model`, `base_url`, `cache_dir`, `max_depth`, `confidence_threshold`, `max_tokens_per_subtask`.

## Config file

Create `~/.config/hermes-superbrain/config.yaml`:

```yaml
model: qwen3.5-9b
base_url: http://127.0.0.1:1234
cache_dir: ~/.cache/hermes-superbrain
max_depth: 3
confidence_threshold: 0.7
max_tokens_per_subtask: 500
```

CLI flags always override config file values.


## License

MIT — build on it, ship services on it.
## Pricing model (zero friction)

| Model type | Cost | Notes |
|------------|------|-------|
| **Hermes + LM Studio / Ollama / local GPU** | FREE forever | No API keys, no quotas. Everything in this repo is free for this stack. |
| **Cloud AI APIs via gateway mode** | Per-request metering (optional) | When you hit remote endpoints through the hosted API server, usage is tracked per-call and billed at publish rates (OpenAI/Anthropic pricing). No subscription fees, no hidden tiers. |

The line is deliberate: keep local-first completely open while making it trivial to monetize cloud-backed deployments. Use `hermes-superbrain-api` in production with optional billing keys wired only when needed.

## Coming soon: paid tier (not in this repo)

The following paid features are planned for a future closed-source release:

| Feature | Pricing |
|---------|---------|
| **API key licensing** — per-machine fingerprint binding, non-transferable keys, 7-day grace unlock | RM10/month (single key) |
| **Pro tier** — 2–5 licensed keys for small teams | RM20/month |
| **Enterprise tier** — 5–15 licensed keys for organizations | RM50/month |
| **Cloud AI API token savings** — ~20% cloud token reduction via `compress_issue` across all providers | Included in paid tiers |
| **License service** — stdlib HTTP license validation, Hermes gateway plugin autoload | Included in paid tiers |

See [ROADMAP.md](./ROADMAP.md) for details. The license service (`src/`) is developed separately and will not be published in this repository.
