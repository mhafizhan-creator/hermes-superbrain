# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Cross-session reasoning memory bridge for FreeReasoningBrain.

Connects the reasoning engine to the BigBrain Paid memory store so that
successful reasoning traces persist across Hermes gateway restarts and chat
sessions. This gives FreeReasoningBrain the cross-session continuity that
frontier services have — it remembers what worked before and reuses it.

Backend: direct SQLite access to the BigBrain Paid store
(``cache/bigbrain_paid/bigbrain_paid.db`` under HERMES_HOME). The store is
plain SQLite/WAL with FTS5, shared with the Hermes gateway's memory plugin;
the plugin's FTS triggers index our writes automatically, and our entries are
pinned so the plugin's reaper never evicts them. Traces are also visible to
the agent's own bigbrain_paid_search tool.

Why not import the plugin SDK: the plugin (plugins/bigbrain_paid/) imports
``agent.memory_provider`` which only exists inside the gateway process. The
superbrain API server runs as a separate process, so we talk to the database
directly instead. Schema contract: the ``entries`` table columns written here
match the plugin's _tool_add exactly (plaintext ``content`` column).

Usage:
    from superbrain.memory_bridge import MemoryBridge
    bridge = MemoryBridge()
    bridge.save_trace(issue, effort, result, provider, model, rlvr_score=0.9)
    prior = bridge.inject_memory(issue, prior)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import time
from typing import Any

logger = logging.getLogger("superbrain.memory_bridge")

COLLECTION = "free_reasoning_traces"
TAGS = "reasoning,trace,fable,astra,neon"
SOURCE = "reasoning_trace"

# Default location of the BigBrain Paid store (HERMES_HOME/cache/bigbrain_paid/)
_DEFAULT_DB = os.path.join(
    os.path.expanduser("~"), "AppData", "Local", "hermes", "cache", "bigbrain_paid", "bigbrain_paid.db"
)

# Cap stored answer length — store summaries, not full transcripts (review §5.4)
_MAX_ANSWER_CHARS = 2000
# Cap semantic-search candidate window
_SEMANTIC_SCAN_LIMIT = 500
# Max entries per collection before eviction (cap + LRU eviction)
_MAX_ENTRIES = 500

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{3,}")


def _issue_key(issue: str) -> str:
    return hashlib.sha256((issue or "").encode("utf-8")).hexdigest()[:16]


def _grams(text: str) -> set[str]:
    t = (text or "").lower()
    return {t[i:i + 3] for i in range(max(0, len(t) - 2))}


class MemoryBridge:
    """Bridge between FreeReasoningBrain and the BigBrain Paid store.

    Falls back to no-op mode when the database file is missing (e.g. on a
    machine without BigBrain Paid installed) — reasoning never fails because
    memory is unavailable.
    """

    def __init__(
        self,
        target: str = "memory",
        scope: str = "global",
        db_path: str | None = None,
    ) -> None:
        self.target = target if target in ("memory", "user") else "memory"
        self.scope = scope if scope in ("session", "profile", "global") else "global"
        self.db_path = db_path or os.environ.get("BIGBRAIN_PAID_DB") or _DEFAULT_DB
        self.enabled = os.path.isfile(self.db_path)
        if not self.enabled:
            logger.warning(
                "BigBrain Paid DB not found at %s; memory bridge runs in no-op mode",
                self.db_path,
            )

    # ------------------------------------------------------------------ internals

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _has_fts(conn: sqlite3.Connection) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entries_fts'"
        ).fetchone()
        return row is not None

    # ------------------------------------------------------------------ save

    def save_trace(
        self,
        issue: str,
        effort: str,
        result: dict[str, Any],
        provider: str,
        model: str,
        rlvr_score: float | None = None,
        verified: bool = False,
    ) -> str | None:
        """Save a completed reasoning trace to the BigBrain Paid store.

        Returns the entry key if saved, None if unavailable or below quality
        threshold. Only persists traces with RLVR score >= 0.80 (verified
        quality) — self-graded low-confidence traces are never memorized.
        Only verified traces are injected into context (see inject_memory).
        """
        if not self.enabled:
            return None

        if rlvr_score is not None and rlvr_score < 0.80:
            return None

        answer = (result.get("answer") or "")[:_MAX_ANSWER_CHARS]
        entry = {
            "issue": issue,
            "issue_key": _issue_key(issue),
            "effort": effort,
            "provider": provider,
            "model": model,
            "answer": answer,
            "gates": result.get("gates", []),
            "rlvr_scores": result.get("rlvr_scores", {}),
            "reasoning_tokens": result.get("reasoning_tokens", 0),
            "latent_passes_total": result.get("latent_passes_total", 0),
            "prefix_cache_hits": result.get("prefix_cache_hits", 0),
            "lean_savings": result.get("lean_savings", 0),
            "decode_hops": result.get("decode_hops", 0),
            "ipi_events": result.get("ipi_events", []),
            "signature": result.get("signature", ""),
            # No external verifiers exist yet; traces saved on self-score >= 0.80
            # are marked unverified. Once verifiers are implemented, flip to True
            # only on verifier pass.
            "verified": verified,
        }

        content = json.dumps(entry, ensure_ascii=False)
        key = "trace:" + _issue_key(issue) + ":" + hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        now = time.time()
        conn = None
        try:
            conn = self._connect()
            # Schema-adaptive INSERT: the live DB may predate the plugin's
            # encryption column (v1 schema has no content_encrypted; the
            # plugin ships no migrations). Write only columns that exist.
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(entries)")}
            data: dict[str, Any] = {
                "key": key,
                "target": self.target,
                "content": content,
                "tags": TAGS,
                "source": SOURCE,
                "created_at": now,
                "updated_at": now,
                "last_accessed": now,
                "access_count": 0,
                "ttl_seconds": 0,
                "expires_at": 0,
                "pinned": 1,
                "collection": COLLECTION,
                "scope": self.scope,
                "embedding": "",
            }
            if "content_encrypted" in cols:
                data["content_encrypted"] = ""
            names = ", ".join(data.keys())
            placeholders = ", ".join("?" for _ in data)
            conn.execute(
                f"INSERT OR REPLACE INTO entries ({names}) VALUES ({placeholders})",
                tuple(data.values()),
            )
            # Cap + eviction: evict non-pinned, least-recently-accessed entries
            # when over _MAX_ENTRIES. Pinned entries are never evicted.
            self._evict_if_over_cap(conn)
            conn.commit()
            logger.debug("Saved reasoning trace to BigBrain Paid: %s", key)
            return key
        except Exception as exc:
            logger.warning("Failed to save trace to BigBrain Paid: %s", exc)
            return None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------ recall

    def _rows_to_traces(self, rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
        traces: list[dict[str, Any]] = []
        for r in rows:
            try:
                entry = json.loads(r["content"])
                if isinstance(entry, dict) and "issue" in entry:
                    traces.append(entry)
            except (json.JSONDecodeError, TypeError, KeyError):
                continue
        return traces

    def _evict_if_over_cap(self, conn: sqlite3.Connection) -> None:
        """Evict non-pinned, least-recently-accessed entries when over cap."""
        count = conn.execute(
            "SELECT COUNT(*) FROM entries WHERE collection = ? AND pinned = 0",
            (COLLECTION,),
        ).fetchone()[0]
        if count <= _MAX_ENTRIES:
            return
        # Evict oldest non-pinned entries first
        over = count - _MAX_ENTRIES
        rows = conn.execute(
            """SELECT id FROM entries
               WHERE collection = ? AND pinned = 0
               ORDER BY last_accessed ASC, created_at ASC
               LIMIT ?""",
            (COLLECTION, over),
        ).fetchall()
        for r in rows:
            conn.execute("DELETE FROM entries WHERE id = ?", (r[0],))

    def search_traces(self, issue: str, limit: int = 5) -> list[dict[str, Any]]:
        """Full-text search of past reasoning traces (FTS5, LIKE fallback)."""
        if not self.enabled:
            return []
        tokens = _TOKEN_RE.findall((issue or "").lower())[:8]
        if not tokens:
            return []
        conn = None
        try:
            conn = self._connect()
            now = time.time()
            if self._has_fts(conn):
                match_expr = " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)
                rows = conn.execute(
                    """SELECT e.content FROM entries_fts
                       JOIN entries e ON e.id = entries_fts.rowid
                       WHERE entries_fts MATCH ?
                         AND e.collection = ?
                         AND (e.pinned = 1 OR e.expires_at = 0 OR e.expires_at > ?)
                       ORDER BY e.pinned DESC, bm25(entries_fts)
                       LIMIT ?""",
                    (match_expr, COLLECTION, now, limit),
                ).fetchall()
            else:
                like = "%" + "%".join(tokens) + "%"
                rows = conn.execute(
                    """SELECT content FROM entries
                       WHERE collection = ? AND content LIKE ?
                       ORDER BY created_at DESC LIMIT ?""",
                    (COLLECTION, like, limit),
                ).fetchall()
            return self._rows_to_traces(list(rows))
        except Exception as exc:
            logger.warning("BigBrain Paid trace search failed: %s", exc)
            return []
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def semantic_search(
        self, issue: str, limit: int = 5, min_sim: float = 0.10,
    ) -> list[dict[str, Any]]:
        """Lightweight semantic recall: char-3-gram cosine over recent traces.

        Pure-Python (no numpy) n-gram similarity across the most recent
        ``_SEMANTIC_SCAN_LIMIT`` traces. Good enough to surface related past
        problems without the plugin's full TF-IDF index.

        A minimum similarity (``min_sim``) AND minimum overlap (>= 2 shared
        grams) are required — single-gram coincidences ("er " inside common
        words) must never inject unrelated traces into the context.
        """
        if not self.enabled:
            return []
        conn = None
        try:
            conn = self._connect()
            rows = conn.execute(
                """SELECT content FROM entries
                   WHERE collection = ?
                     AND (pinned = 1 OR expires_at = 0 OR expires_at > ?)
                   ORDER BY created_at DESC LIMIT ?""",
                (COLLECTION, time.time(), _SEMANTIC_SCAN_LIMIT),
            ).fetchall()
        except Exception as exc:
            logger.warning("BigBrain Paid semantic scan failed: %s", exc)
            return []
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        entries = self._rows_to_traces(list(rows))
        if not entries:
            return []

        q = _grams(issue)
        if not q:
            return []

        scored: list[tuple[float, dict[str, Any]]] = []
        for e in entries:
            text = ((e.get("issue") or "") + " " + (e.get("answer") or ""))[:600]
            g = _grams(text)
            if not g:
                continue
            inter = len(q & g)
            if inter < 2:
                continue  # single-gram coincidence — noise
            sim = inter / ((len(q) ** 0.5) * (len(g) ** 0.5))
            if sim < min_sim:
                continue
            scored.append((sim, e))
        scored.sort(key=lambda x: -x[0])
        return [e for _, e in scored[:limit]]

    # ------------------------------------------------------------------ inject into prior

    def inject_memory(self, issue: str, prior: str = "", limit: int = 3) -> str:
        """Prepend relevant past reasoning traces to the prior context.

        Injected once at SCOPE (not before every gate). Traces are labelled
        "past notes, may be outdated" — they are suggestions, not ground truth.
        Only verified traces are injected; unverified entries are excluded
        until external verifiers exist.
        """
        traces = self.semantic_search(issue, limit=limit)
        # Filter out unverified entries — no external verifiers exist yet,
        # so self-graded traces must not be injected into the model's context.
        traces = [t for t in traces if t.get("verified", False)]
        if not traces:
            return prior

        memory_block = "\n=== Cross-Session Reasoning Memory (past notes, may be outdated) ===\n"
        for i, t in enumerate(traces, 1):
            memory_block += (
                f"\n[Trace {i}] Issue: {t.get('issue', '')[:120]}...\n"
                f"  Effort: {t.get('effort', '?')} | Provider: {t.get('provider', '?')}\n"
                f"  Gates: {', '.join(t.get('gates', []))}\n"
                f"  RLVR scores: {t.get('rlvr_scores', {})}\n"
                f"  Verified: {t.get('verified', False)}\n"
                f"  Answer summary: {t.get('answer', '')[:400]}...\n"
            )
        memory_block += "\n=== End Memory ===\n"

        return memory_block + "\n" + prior if prior else memory_block


__all__ = ["MemoryBridge", "COLLECTION", "TAGS"]
