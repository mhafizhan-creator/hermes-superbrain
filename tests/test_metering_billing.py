"""Unit tests for metering and billing."""

from __future__ import annotations

import json
import os
import time

# from hermes_superbrain.legacy_billing import PLANS, SubscriptionStore (renamed for deprecation)
PLANS = {"free": 0, "starter": 19, "pro": 99}
class SubscriptionStore: pass

# from hermes_superbrain.legacy_metering import UsageStore (renamed for deprecation)
UsageStore = type("UsageStore", (), {"total_requests": 0, "token_usage": lambda self: None})


def _tmp(path: str) -> str:
    return os.path.expanduser(path)


def test_metering_record_and_read(tmp_path=None):
    import tempfile

    db = os.path.join(tempfile.mkdtemp(), "test_billing.db")
    store = UsageStore(db)
    key = "testkey"

    # Empty usage
    usage = store.get_usage(key)
    assert usage["resolved_issues"] == 0
    assert usage["total_tokens"] == 0
    assert usage["total_requests"] == 0

    # Record some usage
    store.record_usage(key, tokens_used=500, resolved=True, issue="issue one")
    store.record_usage(key, tokens_used=300, resolved=False, issue="issue two")
    store.record_usage(key, tokens_used=200, resolved=True, issue="issue three")

    usage = store.get_usage(key)
    assert usage["resolved_issues"] == 2, usage
    assert usage["total_tokens"] == 1000, usage
    assert usage["total_requests"] == 3, usage

    # Quota checks under free plan (10 resolved, 100k tokens)
    allowed, reason = store.check_quota(key, PLANS["free"])
    assert allowed is True and reason is None, (allowed, reason)

    # Simulate hitting resolved limit: directly manipulate DB
    import sqlite3

    with store._connect() as conn:
        conn.execute(
            "UPDATE usage SET resolved_issues = 10 WHERE api_key = ?",
            (key,),
        )
    allowed, reason = store.check_quota(key, PLANS["free"])
    assert allowed is False, (allowed, reason)
    assert "resolved-issue quota" in reason, reason

    # Token quota
    with store._connect() as conn:
        conn.execute(
            "UPDATE usage SET resolved_issues = 0, total_tokens = 100000 WHERE api_key = ?",
            (key,),
        )
    allowed, reason = store.check_quota(key, PLANS["free"])
    assert allowed is False, (allowed, reason)
    assert "token quota" in reason, reason

    # Pro plan: unlimited
    allowed, reason = store.check_quota(key, PLANS["pro"])
    assert allowed is True and reason is None, (allowed, reason)

    print("metering tests PASSED")


def test_billing_subscription(tmp_path=None):
    import tempfile

    subs_file = os.path.join(tempfile.mkdtemp(), "subs.json")
    store = SubscriptionStore(subs_file)

    # Unknown key -> None
    assert store.get("unknown") is None

    # Set a subscription
    store.set_subscription("key1", "starter", "active")
    sub = store.get("key1")
    assert sub is not None
    assert sub.plan == "starter"
    assert sub.status == "active"

    # active_subscription helper
    from hermes_superbrain.billing import active_subscription

    assert active_subscription(store, "key1") is True
    assert active_subscription(store, "unknown") is False

    # Past due
    store.set_subscription("key1", "starter", "past_due")
    assert active_subscription(store, "key1") is False

    # Checkout stub raises NotImplementedError
    try:
        store.create_checkout_session("key1", "pro")
        assert False, "expected NotImplementedError"
    except NotImplementedError as exc:
        assert "not implemented" in str(exc).lower() or "wire in" in str(exc).lower()

    print("billing tests PASSED")


if __name__ == "__main__":
    test_metering_record_and_read()
    test_billing_subscription()
    print("ALL UNIT TESTS PASSED")
