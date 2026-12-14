# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

# Roadmap — Paid Features Coming Soon

superbrain is **free forever** for local-first use (Hermes + LM Studio / Ollama / local GPU). The following paid features are planned for a future release. None of them are in this repository.

## Planned paid tier (not yet released)

| Feature | Description | Pricing |
|---------|-------------|---------|
| **API key licensing** | Per-machine fingerprint binding via SHA-256; non-transferable keys with 7-day grace unlock | RM10/month (single key) |
| **Pro tier** | 2–5 licensed keys for small teams | RM20/month |
| **Enterprise tier** | 5–15 licensed keys for organizations | RM50/month |
| **Cloud AI API token savings** | Deterministic `compress_issue` pre-processing (~20% cloud token reduction) applied to all cloud providers through the hosted gateway | Included in paid tiers |
| **License service** | stdlib HTTP/Threading license validation service, discoverable as a Hermes gateway plugin at startup | Included in paid tiers |

## What's free (in this repo)

- `decompose → solve → synthesize → verify` pipeline for local models
- `superbrain-api` HTTP server (`/health`, `/v1/decompose`)
- Hermes Agent context-engine plugin (`decompose_issue` tool)
- Token-saving compression on `compress_issue` (~20% on realistic decompose inputs)
- SQLite result cache with disk-backed storage
- MIT licensed — build on it, ship services on it

## Stay tuned

The paid tier (license service + fingerprint binding) is being developed separately and will be released as a closed-source add-on. Subscribe to this repository for release announcements.
