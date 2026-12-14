# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Token-bucket rate limiter for superbrain API keys.

Thread-safe, in-memory. Resets capacity periodically based on the
configured refill rate. Falls back to allowing all requests if Redis
is not available (future hook).
"""

from __future__ import annotations

import threading
import time
from typing import Any


class TokenBucket:
    """Token bucket with fixed refill rate."""

    def __init__(self, capacity: int, refill_rate: float) -> None:
        self.capacity = capacity
        self.refill_rate = refill_rate  # tokens per second
        self._tokens = float(capacity)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
        self._last_refill = now

    def try_consume(self, tokens: int = 1) -> bool:
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def remaining(self) -> float:
        with self._lock:
            self._refill()
            return self._tokens


class RateLimiter:
    """Per-key rate limiter using token buckets."""

    def __init__(self, default_capacity: int = 60, default_refill_rate: float = 1.0) -> None:
        self.default_capacity = default_capacity
        self.default_refill_rate = default_refill_rate
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()

    def _get_bucket(self, key: str) -> TokenBucket:
        with self._lock:
            if key not in self._buckets:
                self._buckets[key] = TokenBucket(self.default_capacity, self.default_refill_rate)
            return self._buckets[key]

    def allow(self, key: str, tokens: int = 1) -> bool:
        return self._get_bucket(key).try_consume(tokens)

    def remaining(self, key: str) -> float:
        return self._get_bucket(key).remaining()


# Tier-based rate limits (requests per minute)
TIER_LIMITS: dict[str, dict[str, Any]] = {
    "free": {"capacity": 60, "refill_rate": 1.0},      # 60 RPM
    "silver": {"capacity": 300, "refill_rate": 5.0},    # 300 RPM
    "gold": {"capacity": 1200, "refill_rate": 20.0},    # 1200 RPM
    "platinum": {"capacity": 6000, "refill_rate": 100.0},  # 6000 RPM
}


def get_tier_limits(tier: str) -> dict[str, Any]:
    return TIER_LIMITS.get(tier, TIER_LIMITS["free"])
