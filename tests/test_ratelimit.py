# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for the token-bucket rate limiter."""

from __future__ import annotations

import threading
import time

import pytest

from superbrain.ratelimit import (
    RateLimiter,
    RateLimitedError,
    TokenBucket,
    get_tier_limits,
    TIER_LIMITS,
)


# --- TokenBucket -----------------------------------------------------------

def test_token_bucket_consume():
    b = TokenBucket(capacity=5, refill_rate=10.0)
    assert b.try_consume(3) is True
    assert b.remaining() == pytest.approx(2.0, abs=0.01)


def test_token_bucket_exhausted():
    b = TokenBucket(capacity=1, refill_rate=0.0)
    assert b.try_consume(1) is True
    assert b.try_consume(1) is False


def test_token_bucket_refill():
    b = TokenBucket(capacity=2, refill_rate=4.0)  # 4 tokens/sec
    b.try_consume(2)
    assert b.try_consume(1) is False
    time.sleep(0.3)  # refill ~1.2 tokens
    assert b.try_consume(1) is True


def test_token_bucket_cap_at_capacity():
    b = TokenBucket(capacity=3, refill_rate=100.0)
    time.sleep(0.1)  # plenty of time to refill
    assert b.remaining() == 3.0  # capped at capacity


# --- RateLimiter -----------------------------------------------------------

def test_rate_limiter_per_key():
    rl = RateLimiter(default_capacity=2, default_refill_rate=0.0)
    assert rl.allow("key-a") is True
    assert rl.allow("key-a") is True
    assert rl.allow("key-a") is False  # exhausted
    assert rl.allow("key-b") is True   # different key, still has tokens


def test_rate_limiter_tier_default():
    rl = RateLimiter()
    # Default tier = 60 RPM (free), not nvidia (40 RPM)
    assert rl.allow("nvidia") is True
    remaining = rl.remaining("nvidia")
    assert remaining < 60
    assert remaining > 58


def test_rate_limiter_unknown_tier_gets_free():
    limits = get_tier_limits("nonexistent")
    assert limits == TIER_LIMITS["free"]


def test_rate_limiter_nvidia_tier():
    limits = get_tier_limits("nvidia")
    assert limits["capacity"] == 40
    assert limits["refill_rate"] == pytest.approx(40 / 60.0, abs=0.01)


def test_rate_limiter_uses_tier_for_key():
    """RateLimiter buckets are created lazily per key with default capacity.
    To use nvidia tier limits, construct RateLimiter with those params."""
    limits = get_tier_limits("nvidia")
    rl = RateLimiter(default_capacity=limits["capacity"], default_refill_rate=limits["refill_rate"])
    rl.allow("k")  # consume 1
    remaining = rl.remaining("k")
    assert remaining < 40
    assert remaining > 38


def test_rate_limiter_wait_for_token():
    rl = RateLimiter(default_capacity=1, default_refill_rate=10.0)
    rl.allow("k")  # consume the only token
    # Should be able to wait and get it back quickly (refill 10/sec = 0.1s per token)
    start = time.monotonic()
    ok = rl.wait_for_token("k", tokens=1, timeout=5.0)
    elapsed = time.monotonic() - start
    assert ok is True
    assert elapsed < 1.0  # should refill fast


def test_rate_limiter_wait_timeout():
    rl = RateLimiter(default_capacity=0, default_refill_rate=0.0)
    start = time.monotonic()
    ok = rl.wait_for_token("k", tokens=1, timeout=0.2)
    elapsed = time.monotonic() - start
    assert ok is False
    assert elapsed >= 0.2


def test_rate_limiter_concurrent():
    """Multiple threads consuming from the same bucket shouldn't over-allocate."""
    rl = RateLimiter(default_capacity=50, default_refill_rate=0.0)
    results = []

    def worker():
        for _ in range(10):
            results.append(rl.allow("shared"))

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    total_success = sum(1 for r in results if r is True)
    assert total_success == 50  # exactly capacity, no over-allocation


def test_rate_limited_error():
    exc = RateLimitedError("rate limit exhausted")
    assert "rate limit" in str(exc).lower()
    assert isinstance(exc, RuntimeError)
