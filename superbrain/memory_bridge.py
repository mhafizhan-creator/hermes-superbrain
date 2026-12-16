# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Cross-session reasoning memory bridge for FreeReasoningBrain.

Connects the reasoning engine to BigBrain Paid memory so that successful
reasoning traces persist across Hermes gateway restarts and chat sessions.
This gives FreeReasoningBrain the cross-session continuity that Claude paid
services have — it remembers what worked before and reuses it.

Usage:
    from superbrain.memory_bridge import MemoryBridge
    bridge = MemoryBridge()
    bridge.save_trace(issue, effort, result, provider, model)
    prior = bridge.inject_memory(issue, prior)
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

logger = logging.getLogger("superbrain.memory_bridge")

COLLECTION = "free_reasoning_traces"
TAGS = "reasoning,trace,fable,astra,neon"

try:
    from bigbrain_paid_add import bigbrain_paid_add as _bb_add
    from bigbrain_paid_search import bigbrain_paid_search as _bb_search
    from bigbrain_paid_semantic_search import bigbrain_paid_semantic_search as _bb_semantic
    BIGBRAIN_AVAILABLE = True
except Exception:
    BIGBRAIN_AVAILABLE = False
    logger.warning("BigBrain Paid SDK not importable; memory bridge runs in no-op mode")


def _issue_key(issue: str) -> str:
    return hashlib.sha256(issue.encode("utf-8")).hexdigest()[:16]


class MemoryBridge:
    """Bridge between FreeReasoningBrain and BigBrain Paid cross-session memory."""

    def __init__(self, target: str = "memory", scope: str = "global") -> None:
        self.target = target
        self.scope = scope
        self.enabled = BIGBRAIN_AVAILABLE

    # ------------------------------------------------------------------ save

    def save_trace(
        self,
        issue: str,
        effort: str,
        result: dict[str, Any],
        provider: str,
        model: str,
        rlvr_score: float | None = None,
    ) -> str | None:
        """Save a completed reasoning trace to BigBrain Paid memory.

        Returns the entry key if saved, None if BigBrain is unavailable.
        Only saves traces with RLVR score >= 0.8 (verified quality).
        """
        if not self.enabled:
            return None

        # Only persist high-quality traces (verified by RLVR)
        if rlvr_score is not None and rlvr_score < 0.80:
            return None

        entry = {
            "issue": issue,
            "issue_key": _issue_key(issue),
            "effort": effort,
            "provider": provider,
            "model": model,
            "answer": result.get("answer", ""),
            "gates": result.get("gates", []),
            "rlvr_scores": result.get("rlvr_scores", {}),
            "reasoning_tokens": result.get("reasoning_tokens", 0),
            "latent_passes_total": result.get("latent_passes_total", 0),
            "prefix_cache_hits": result.get("prefix_cache_hits", 0),
            "lean_savings": result.get("lean_savings", 0),
            "decode_hops": result.get("decode_hops", 0),
            "ipi_events": result.get("ipi_events", []),
            "signature": result.get("signature", ""),
        }

        content = json.dumps(entry, ensure_ascii=False)
        try:
            key = _bb_add(
                content=content,
                target=self.target,
                tags=TAGS,
                collection=COLLECTION,
                scope=self.scope,
                pinned=True,  # reasoning traces never expire
                ttl_seconds=0,
            )
            logger.debug("Saved reasoning trace to BigBrain Paid: %s", key)
            return key
        except Exception as exc:
            logger.warning("Failed to save trace to BigBrain Paid: %s", exc)
            return None

    # ------------------------------------------------------------------ recall

    def search_traces(self, issue: str, limit: int = 5) -> list[dict[str, Any]]:
        """Search BigBrain Paid memory for similar past reasoning traces."""
        if not self.enabled:
            return []
        try:
            results = _bb_search(
                query=issue,
                target=self.target,
                scope=self.scope,
                limit=limit,
            )
            traces: list[dict[str, Any]] = []
            for r in results:
                try:
                    entry = json.loads(r.get("content", "{}"))
                    traces.append(entry)
                except json.JSONDecodeError:
                    continue
            return traces
        except Exception as exc:
            logger.warning("BigBrain Paid search failed: %s", exc)
            return []

    def semantic_search(self, issue: str, limit: int = 5) -> list[dict[str, Any]]:
        """Semantic (vector) recall of similar reasoning traces."""
        if not self.enabled:
            return []
        try:
            results = _bb_semantic(
                query=issue,
                target=self.target,
                scope=self.scope,
                limit=limit,
            )
            traces: list[dict[str, Any]] = []
            for r in results:
                try:
                    entry = json.loads(r.get("content", "{}"))
                    traces.append(entry)
                except json.JSONDecodeError:
                    continue
            return traces
        except Exception as exc:
            logger.warning("BigBrain Paid semantic search failed: %s", exc)
            return []

    # ------------------------------------------------------------------ inject into prior

    def inject_memory(self, issue: str, prior: str = "", limit: int = 3) -> str:
        """Prepend relevant past reasoning traces to the prior context.

        This gives the model cross-session memory: it sees what similar
        problems looked like and how they were solved before.
        """
        traces = self.semantic_search(issue, limit=limit)
        if not traces:
            return prior

        memory_block = "\n=== Cross-Session Reasoning Memory (similar past traces) ===\n"
        for i, t in enumerate(traces, 1):
            memory_block += (
                f"\n[Trace {i}] Issue: {t.get('issue', '')[:120]}...\n"
                f"  Effort: {t.get('effort', '?')} | Provider: {t.get('provider', '?')}\n"
                f"  Gates: {', '.join(t.get('gates', []))}\n"
                f"  RLVR scores: {t.get('rlvr_scores', {})}\n"
                f"  Answer summary: {t.get('answer', '')[:400]}...\n"
            )
        memory_block += "\n=== End Memory ===\n"

        return memory_block + "\n" + prior if prior else memory_block


__all__ = ["MemoryBridge", "COLLECTION", "TAGS"]
