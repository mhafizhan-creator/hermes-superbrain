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
from typing import Any, Callable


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
    """Per-key rate limiter using token buckets.

    Supports tier-based limits: when a tier_resolver is provided, it maps
    each key to a tier name (e.g. "nvidia", "free", "silver") and the
    corresponding capacity/refill_rate from TIER_LIMITS is used.
    """

    def __init__(self, default_capacity: int = 60, default_refill_rate: float = 1.0,
                 tier_resolver: Callable[[str], str] | None = None) -> None:
        self.default_capacity = default_capacity
        self.default_refill_rate = default_refill_rate
        self.tier_resolver = tier_resolver
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()

    def _get_bucket(self, key: str) -> TokenBucket:
        with self._lock:
            if key not in self._buckets:
                if self.tier_resolver is not None:
                    tier = self.tier_resolver(key)
                    limits = get_tier_limits(tier)
                    self._buckets[key] = TokenBucket(limits["capacity"], limits["refill_rate"])
                else:
                    self._buckets[key] = TokenBucket(self.default_capacity, self.default_refill_rate)
            return self._buckets[key]

    def allow(self, key: str, tokens: int = 1) -> bool:
        return self._get_bucket(key).try_consume(tokens)

    def remaining(self, key: str) -> float:
        return self._get_bucket(key).remaining()

    def wait_for_token(self, key: str, tokens: int = 1, timeout: float = 30.0) -> bool:
        """Block until tokens are available or timeout expires.

        Returns True if tokens were consumed, False if timeout expired.
        Polls every 250ms to avoid busy-waiting.
        """
        import time as _time
        deadline = _time.monotonic() + timeout
        interval = 0.25
        while True:
            remaining = deadline - _time.monotonic()
            if remaining <= 0:
                return False
            if self.allow(key, tokens):
                return True
            # Sleep min of interval or remaining time
            _time.sleep(min(interval, remaining))


# Tier-based rate limits (requests per minute)
TIER_LIMITS: dict[str, dict[str, Any]] = {
    "free":    {"capacity": 60,  "refill_rate": 1.0},      # 60 RPM
    "nvidia":  {"capacity": 40,  "refill_rate": 40 / 60.0}, # 40 RPM (NVIDIA free endpoint)
    "silver":  {"capacity": 300, "refill_rate": 5.0},     # 300 RPM
    "gold":    {"capacity": 1200, "refill_rate": 20.0},    # 1200 RPM
    "platinum": {"capacity": 6000, "refill_rate": 100.0},  # 6000 RPM
}


def get_tier_limits(tier: str) -> dict[str, Any]:
    return TIER_LIMITS.get(tier, TIER_LIMITS["free"])


class RateLimitedError(RuntimeError):
    """Raised when a rate limit is exhausted and no wait is possible."""


# Global cloud rate limiter: one token bucket per cloud provider key.
# NVIDIA free tier = 40 RPM. Other providers use the "free" default (60 RPM).
# Tier limits are looked up per-key via the tier_resolver.
def _cloud_tier_resolver(key: str) -> str:
    """Map a provider key to a rate-limit tier."""
    return key if key in TIER_LIMITS else "free"


cloud_rate_limiter = RateLimiter(tier_resolver=_cloud_tier_resolver)
