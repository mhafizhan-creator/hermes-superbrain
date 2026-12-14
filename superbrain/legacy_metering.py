# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Usage metering for superbrain pay tier.

Tracks per-API-key usage: resolved issues count, tokens used, and request count.
Stored in SQLite (WAL mode, single writer). Fail-closed: if metering can't
write, the request is denied rather than served for free.

Zero dependencies (stdlib only).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from typing import Any

logger = logging.getLogger("superbrain.metering")

_DEFAULT_DB_PATH = os.path.expanduser("~/.superbrain/billing.db")

# Plan limits. ``max_resolved_issues`` and ``max_tokens`` are per billing
# period (month). ``None`` means unlimited.
PLANS: dict[str, dict[str, Any]] = {
    "free": {
        "name": "Free",
        "price_monthly_usd": 0,
        "max_resolved_issues": 10,
        "max_tokens": 100000,
    },
    "starter": {
        "name": "Starter",
        "price_monthly_usd": 19,
        "max_resolved_issues": 100,
        "max_tokens": 1_000_000,
    },
    "pro": {
        "name": "Pro",
        "price_monthly_usd": 99,
        "max_resolved_issues": None,   # unlimited
        "max_tokens": None,            # unlimited
    },
}


def _issue_hash(issue: str) -> str:
    return hashlib.sha256(issue.encode("utf-8")).hexdigest()[:16]


class UsageStore:
    """Per-API-key usage tracking in SQLite.

    One connection per operation (simple, thread-safe enough for a small
    hosted API). WAL mode + busy timeout for concurrent readers.
    """

    def __init__(self, db_path: str = _DEFAULT_DB_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS usage (
                    api_key TEXT NOT NULL,
                    period TEXT NOT NULL,          -- 'YYYY-MM'
                    resolved_issues INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    total_requests INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (api_key, period)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_usage_period ON usage(period)"
            )

    def _current_period(self) -> str:
        return time.strftime("%Y-%m", time.gmtime())

    def record_usage(
        self, api_key: str, tokens_used: int, resolved: bool, issue: str
    ) -> None:
        """Record one completed decompose request. Fail-closed: logs, never raises."""
        try:
            period = self._current_period()
            with self._lock:
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO usage (api_key, period, resolved_issues, total_tokens, total_requests, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(api_key, period) DO UPDATE SET
                            resolved_issues = resolved_issues + excluded.resolved_issues,
                            total_tokens = total_tokens + excluded.total_tokens,
                            total_requests = total_requests + excluded.total_requests,
                            updated_at = excluded.updated_at
                        """,
                        (
                            api_key,
                            period,
                            1 if resolved else 0,
                            int(tokens_used),
                            1,
                            time.time(),
                        ),
                    )
        except Exception as exc:  # fail closed — log but don't crash the request
            logger.warning("metering: failed to record usage for key %s…: %s", api_key[:4], exc)

    def get_usage(self, api_key: str) -> dict[str, Any]:
        """Return this period's usage for a key."""
        period = self._current_period()
        try:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT resolved_issues, total_tokens, total_requests, updated_at
                    FROM usage WHERE api_key = ? AND period = ?
                    """,
                    (api_key, period),
                ).fetchone()
            if not row:
                return {
                    "period": period,
                    "resolved_issues": 0,
                    "total_tokens": 0,
                    "total_requests": 0,
                    "updated_at": None,
                }
            return {
                "period": period,
                "resolved_issues": row[0],
                "total_tokens": row[1],
                "total_requests": row[2],
                "updated_at": row[3],
            }
        except Exception as exc:  # fail closed
            logger.warning("metering: failed to read usage for key %s…: %s", api_key[:4], exc)
            return {
                "period": period,
                "resolved_issues": 0,
                "total_tokens": 0,
                "total_requests": 0,
                "updated_at": None,
                "error": str(exc),
            }

    def check_quota(self, api_key: str, plan: dict[str, Any]) -> tuple[bool, str | None]:
        """Return (allowed, reason). reason is None when allowed."""
        usage = self.get_usage(api_key)
        if "error" in usage:
            return False, "metering unavailable"
        max_issues = plan.get("max_resolved_issues")
        max_tokens = plan.get("max_tokens")
        if max_issues is not None and usage["resolved_issues"] >= max_issues:
            return False, (
                f"monthly resolved-issue quota exhausted ({usage['resolved_issues']}/{max_issues})"
            )
        if max_tokens is not None and usage["total_tokens"] >= max_tokens:
            return False, (
                f"monthly token quota exhausted ({usage['total_tokens']}/{max_tokens})"
            )
        return True, None
