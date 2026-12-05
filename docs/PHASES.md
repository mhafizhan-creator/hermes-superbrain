# Phase roadmap — hermes superbrain

Private first, public after all phases ship. Pay-services consideration comes after public.

## Phase 1 — Core (SHIPPED)
- Standalone stdlib-only orchestrator (`tool/orchestrator.py`) against LM Studio / any OpenAI-compatible local server.
- Hermes Agent context-engine plugin exposing `decompose_issue` (`plugin/`).
- Decompose → dependency-aware solve → synthesize → verify with bounded gap re-decomposition.
- Fail-closed: no fabricated answers; structured `{error}` on model failure.
- Verified: both files compile; plugin imports as `ContextEngine`, exposes `decompose_issue`, `should_compress() → False`; orchestrator self-test passes against a deterministic stub.

## Phase 2 — Hardening
- Add `docs/` unit-test harness (pytest) for decompose/solve/synthesize/prompts.
- Add `--retries` / `--backoff` for transient model failures.
- Add result caching keyed on `issue | model | base_url` so repeated issues don't re-solve.
- Token budgeting per sub-task (don't let one sub-task eat the whole context).
- Structured logging + exit codes.

## Phase 3 — UX & packaging
- `pip install hermes-superbrain` package with `hermes-superbrain` CLI entry point.
- Rich terminal output (progress spinner per sub-task, confidence bars).
- Config file support (`~/.config/hermes-superbrain/config.yaml`) instead of CLI flags only.
- Hermes plugin `get_config_schema()` so `hermes memory setup` can configure model/base_url.

## Phase 4 — Ecosystem (SHIPPED)
- MCP server (`hermes_superbrain/mcp_server.py`) exposing `decompose_issue` via stdio JSON-RPC 2.0 — works with Cursor, Cline, Codex, VS Code.
- Zero dependencies (stdlib only).

## Phase 5 — Public + pay services (SHIPPED)
- Repo flipped to public: `https://github.com/mhafizhan-creator/hermes-superbrain`
- Hosted decomposition API (`hermes_superbrain/api_server.py`): `POST /v1/decompose`, `GET /health`
- Metering (`hermes_superbrain/metering.py`): per-API-key usage in SQLite (resolved issues, tokens, requests) keyed by billing month; quota checks against plan limits; fail-closed on write errors
- Billing (`hermes_superbrain/billing.py`): subscription store, plan definitions (Free/Starter/Pro), `active_subscription()` helper, `create_checkout_session()` stub — wire in Stripe/LemonSqueezy/Paddle here
- Billing endpoints: `GET /v1/billing/subscription`, `GET /v1/billing/usage`, `POST /v1/billing/checkout` (501 stub until processor wired)
- API-key auth via `HERMES_SUPERBRAIN_API_KEYS` env var (pay-tier gate)
- Rate limiting per key (60 req / 60 s window)
- Audit logging to `audit.log` (timestamp, key prefix, issue hash, resolved, duration, error, quota_exceeded)
- Zero dependencies (stdlib only)
- CLI entry point: `hermes-superbrain-api`

## Phase >5
- Multi-model decomposition (different sub-tasks routed to different model sizes/costs).
- Human-in-the-loop approval gates between sub-tasks.
- Team workspaces, per-sub-task / per-issue pricing, docs site + onboarding.
