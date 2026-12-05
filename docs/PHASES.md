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

## Phase 4 — Ecosystem
- LM Studio plugin wrapper (LM Studio's own plugin system) so the same decomposition runs inside LM Studio UI.
- MCP server exposing `decompose_issue` for any MCP client (Cursor, Cline, Codex, VS Code).
- OpenAI-compatible proxy endpoint so any client can call `POST /v1/decompose`.

## Phase 5 — Public + pay services
- Flip repo to public.
- Free tier: self-hosted CLI + Hermes plugin.
- Pay tier: hosted decomposition API, per-sub-task or per-issue pricing, team workspaces, audit logs.
- Docs site + onboarding.

## Phase >5
- Multi-model decomposition (different sub-tasks routed to different model sizes/costs).
- Human-in-the-loop approval gates between sub-tasks.
