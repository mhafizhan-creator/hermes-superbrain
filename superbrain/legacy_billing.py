# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Billing and subscription layer for superbrain pay tier.

Subscription status is intentionally a stub: this file defines where you plug
in your payment processor (Stripe, LemonSqueezy, Paddle, etc.). The default
implementation reads paid keys from a JSON file (``HERMES_SUPERBRAIN_SUBS_FILE``)
or from ``HERMES_SUPERBRAIN_PAID_KEYS`` (comma-separated). All paid keys are
treated as ``pro`` plan with active status.

Zero dependencies (stdlib only).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("superbrain.billing")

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
        "max_resolved_issues": None,
        "max_tokens": None,
    },
}

_DEFAULT_SUBS_FILE = os.path.expanduser("~/.superbrain/subscriptions.json")

# Keys that should have active subscriptions but aren't in the subs file.
# Comma-separated, e.g. "key_a,key_b". Dev-only fallback.
_PAID_KEYS_ENV = os.environ.get("HERMES_SUPERBRAIN_PAID_KEYS", "").strip()
_PAID_KEYS = {k.strip() for k in _PAID_KEYS_ENV.split(",") if k.strip()}


@dataclass(frozen=True)
class Subscription:
    api_key: str
    plan: str
    status: str  # 'active', 'past_due', 'canceled', 'trialing'
    updated_at: float | None = None


class SubscriptionStore:
    """Stub subscription store.

    Replace ``_load`` / ``_save`` with calls to your payment processor's
    customer/subscription API (Stripe, LemonSqueezy, Paddle, …). The hook
    ``create_checkout_session`` raises NotImplementedError with a clear
    message telling you where to wire in your processor.
    """

    def __init__(self, subs_file: str = _DEFAULT_SUBS_FILE):
        self.subs_file = subs_file
        os.makedirs(os.path.dirname(subs_file) or ".", exist_ok=True)
        self._subs: dict[str, Subscription] = {}
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        try:
            with open(self.subs_file, encoding="utf-8") as fh:
                data = json.load(fh)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            data = {}
        for key, val in data.items():
            self._subs[key] = Subscription(
                api_key=key,
                plan=str(val.get("plan", "pro")),
                status=str(val.get("status", "active")),
                updated_at=val.get("updated_at"),
            )
        # Fallback: env-var paid keys default to active pro.
        for key in _PAID_KEYS:
            if key not in self._subs:
                self._subs[key] = Subscription(api_key=key, plan="pro", status="active")
        self._save()

    def _save(self) -> None:
        data = {
            key: {
                "plan": sub.plan,
                "status": sub.status,
                "updated_at": sub.updated_at,
            }
            for key, sub in self._subs.items()
        }
        try:
            tmp = self.subs_file + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
            os.replace(tmp, self.subs_file)
        except OSError as exc:
            logger.warning("billing: cannot persist subscriptions: %s", exc)

    def get(self, api_key: str) -> Subscription | None:
        with self._lock:
            return self._subs.get(api_key)

    def set_subscription(
        self, api_key: str, plan: str, status: str, updated_at: float | None = None
    ) -> None:
        """Update a key's subscription (called by your payment processor webhook)."""
        with self._lock:
            self._subs[api_key] = Subscription(
                api_key=api_key,
                plan=plan,
                status=status,
                updated_at=updated_at or time.time(),
            )
        self._save()

    def create_checkout_session(self, api_key: str, plan: str) -> str:
        """STUB — wire in your payment processor here.

        Return a checkout URL your customer completes. After payment succeeds,
        call ``set_subscription(api_key, plan, 'active')`` from your webhook
        handler.
        """
        raise NotImplementedError(
            "create_checkout_session is not implemented. "
            "Wire in your payment processor (Stripe/LemonSqueezy/Paddle/…) here: "
            "create a checkout session for api_key=%r plan=%r and return its URL."
            % (api_key, plan)
        )


def active_subscription(store: SubscriptionStore, api_key: str) -> bool:
    """True when the key has an active (non-past_due, non-canceled) subscription."""
    sub = store.get(api_key)
    if sub is None:
        return False
    return sub.status in ("active", "trialing")
