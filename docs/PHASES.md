# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

# Phase roadmap — superbrain

Private first, public after all phases ship. Pay-services consideration comes after public.

## Phase 1 — Core (SHIPPED)
- Standalone stdlib-only orchestrator (`tool/orchestrator.py`) against LM Studio / any OpenAI-compatible local server.
- superbrain context-engine plugin exposing `decompose_issue` (`plugin/`).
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
- `pip install superbrain` package with `superbrain` CLI entry point.
- Rich terminal output (progress spinner per sub-task, confidence bars).
- Config file support (`~/.config/superbrain/config.yaml`) instead of CLI flags only.
- superbrain plugin `get_config_schema()` so `superbrain memory setup` can configure model/base_url.

## Phase 4 — Ecosystem (SHIPPED)
- MCP server (`superbrain/mcp_server.py`) exposing `decompose_issue` via stdio JSON-RPC 2.0 — works with Cursor, Cline, Codex, VS Code.
- Zero dependencies (stdlib only).

## Phase >5
- Multi-model decomposition (different sub-tasks routed to different model sizes/costs).
- Human-in-the-loop approval gates between sub-tasks.
- Team workspaces, per-sub-task / per-issue pricing, docs site + onboarding.
## Phase 5 — Free Hermes + Paid Cloud Gateways (SHIPPED)

| Stack | Pricing |
|-------|--------|
| **Hermes + LM Studio / Ollama / local GPU** | FREE forever. Zero API keys, zero quotas. Everything in this repo is free for this stack. |
| **Cloud AI APIs via gateway mode** | Per-request metering (optional). When you hit remote endpoints through the hosted API server (`superbrain-api`), usage is tracked per-call and billed at publish rates (OpenAI/Anthropic pricing). No subscription fees, no hidden tiers. |

The line is deliberate: keep local-first completely open while making it trivial to monetize cloud-backed deployments. Use `superbrain-api` in production with optional billing keys wired only when needed.
