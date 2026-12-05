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

## Hosted decomposition API (pay tier)

Serve `hermes-superbrain` as an HTTP API for remote clients and pay-tier usage:

```bash
# With API-key auth (pay tier)
export HERMES_SUPERBRAIN_API_KEYS="key1,key2"
hermes-superbrain-api --port 8765

# Dev mode (no auth, open to all)
hermes-superbrain-api
```

Endpoints:

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check (no auth) |
| `POST` | `/v1/decompose` | Resolve an issue via decomposition (auth + subscription + quota) |
| `GET` | `/v1/billing/subscription` | Current plan + status for the API key |
| `GET` | `/v1/billing/usage` | This month's usage for the API key |
| `POST` | `/v1/billing/checkout` | Stub — wire in your payment processor (501 until wired) |

Example request:

```bash
curl -X POST http://127.0.0.1:8765/v1/decompose \
  -H "Authorization: Bearer ***" \
  -H "Content-Type: application/json" \
  -d '{"issue": "Plan a small product launch end-to-end.", "model": "qwen3.5-9b"}'
```

Returns: `{final_answer, resolved, confidence, subtasks, solutions, gaps, depth, tokens_used}`.

Plans (checked against monthly quotas):

| Plan | Price/month | Resolved issues | Tokens |
|------|-------------|-----------------|--------|
| Free | $0 | 10 | 100,000 |
| Starter | $19 | 100 | 1,000,000 |
| Pro | $99 | unlimited | unlimited |

Auth is gated by `HERMES_SUPERBRAIN_API_KEYS` (comma-separated). When unset, the server runs in open dev mode (no metering). Every request is audit-logged to `audit.log` with timestamp, key prefix, issue hash, resolved flag, duration, error, and quota_exceeded flag.

Rate limit: 60 requests per 60 s per API key.

Subscription and checkout are stubs — wire in your payment processor (Stripe, LemonSqueezy, Paddle, …) in `hermes_superbrain/billing.py` (`create_checkout_session` + webhook calling `set_subscription`).

## Phase roadmap

See `docs/PHASES.md`. All phases shipped; repo is public.

## License

MIT — build on it, ship services on it.
