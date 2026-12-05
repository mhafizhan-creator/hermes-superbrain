"""Hosted decomposition API for hermes superbrain (pay tier).

Zero dependencies (stdlib only). Exposes ``POST /v1/decompose`` over HTTP,
plus billing endpoints. Auth via ``Authorization: Bearer <api_key>``.
Every request is audit-logged.

Endpoints:
  GET  /health
  POST /v1/decompose          — resolve an issue (auth + subscription + quota)
  GET  /v1/billing/subscription — current plan + status for the key
  GET  /v1/billing/usage        — this month's usage for the key
  POST /v1/billing/checkout     — stub: wire in your payment processor

Usage:
  python -m hermes_superbrain.api_server

Environment:
  HERMES_SUPERBRAIN_API_KEYS   comma-separated valid API keys
                               (default: no auth — open to all, dev only)
  HERMES_SUPERBRAIN_HOST       bind host (default 127.0.0.1)
  HERMES_SUPERBRAIN_PORT       bind port (default 8765)
  HERMES_SUPERBRAIN_AUDIT_LOG  audit log path (default audit.log)
  HERMES_SUPERBRAIN_BILLING_DB usage metering db (default ~/.hermes-superbrain/billing.db)
  HERMES_SUPERBRAIN_SUBS_FILE  subscriptions file (default ~/.hermes-superbrain/subscriptions.json)
  HERMES_SUPERBRAIN_PAID_KEYS  comma-separated paid keys (fallback, dev only)

Example request:

  curl -X POST http://127.0.0.1:8765/v1/decompose \\
    -H "Authorization: Bearer <api_key>" \\
    -H "Content-Type: application/json" \\
    -d '{"issue": "Plan a small product launch end-to-end.", "model": "qwen3.5-9b"}'

Response:

  {"final_answer": "...", "resolved": true, "confidence": 0.95, ...}
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .billing import PLANS, SubscriptionStore, active_subscription
from .metering import UsageStore
from .orchestrator import Orchestrator

logger = logging.getLogger("hermes-superbrain.api")

_RAW_KEYS = os.environ.get("HERMES_SUPERBRAIN_API_KEYS", "").strip()
_API_KEYS: set[str] = {k.strip() for k in _RAW_KEYS.split(",") if k.strip()} if _RAW_KEYS else set()
_AUTH_REQUIRED = bool(_API_KEYS)

_HOST = os.environ.get("HERMES_SUPERBRAIN_HOST", "127.0.0.1")
_PORT = int(os.environ.get("HERMES_SUPERBRAIN_PORT", "8765"))
_AUDIT_LOG = os.environ.get("HERMES_SUPERBRAIN_AUDIT_LOG", "audit.log")
_BILLING_DB = os.environ.get("HERMES_SUPERBRAIN_BILLING_DB", None)
_SUBS_FILE = os.environ.get("HERMES_SUPERBRAIN_SUBS_FILE", None)

_RATE_WINDOW_S = 60
_RATE_LIMIT = 60
_rate_state: dict[str, list[float]] = {}
_rate_lock = threading.Lock()

_usage_store: UsageStore | None = None
_subscription_store: SubscriptionStore | None = None


def _get_usage_store() -> UsageStore:
    global _usage_store
    if _usage_store is None:
        _usage_store = UsageStore(_BILLING_DB)
    return _usage_store


def _get_subscription_store() -> SubscriptionStore:
    global _subscription_store
    if _subscription_store is None:
        _subscription_store = SubscriptionStore(_SUBS_FILE)
    return _subscription_store


def _api_key_prefix(key: str | None) -> str:
    return (key[:4] + "…") if key else "none"


def _issue_hash(issue: str) -> str:
    return hashlib.sha256(issue.encode("utf-8")).hexdigest()[:16]


def _rate_ok(key: str | None) -> bool:
    if not key:
        return True
    now = time.time()
    window = now - _RATE_WINDOW_S
    with _rate_lock:
        timestamps = [t for t in _rate_state.get(key, []) if t > window]
        if len(timestamps) >= _RATE_LIMIT:
            return False
        timestamps.append(now)
        _rate_state[key] = timestamps
    return True


def _audit(
    key: str | None,
    issue: str,
    resolved: bool,
    duration_s: float,
    error: str | None = None,
    quota_exceeded: bool = False,
) -> None:
    entry = {
        "ts": time.time(),
        "key_prefix": _api_key_prefix(key),
        "issue_hash": _issue_hash(issue),
        "resolved": resolved,
        "duration_s": round(duration_s, 3),
        "error": error,
        "quota_exceeded": quota_exceeded,
    }
    try:
        with open(_AUDIT_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


class DecomposeHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the hosted decomposition API."""

    server_version = "hermes-superbrain/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug("%s - %s", self.address_string(), format % args)

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _auth_key(self) -> str | None:
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            return auth[7:].strip()
        return None

    def _enforce_auth(self) -> tuple[bool, str | None, dict[str, Any] | None]:
        if not _AUTH_REQUIRED:
            return True, None, None
        key = self._auth_key()
        if not key or key not in _API_KEYS:
            return False, None, {"error": "unauthorized", "status": 401}
        if not _rate_ok(key):
            return False, None, {"error": "rate-limited", "status": 429}
        return True, key, None

    def _enforce_subscription_and_quota(
        self, key: str
    ) -> tuple[bool, dict[str, Any] | None]:
        store = _get_subscription_store()
        sub = store.get(key)
        if sub is None or sub.status not in ("active", "trialing"):
            return False, {
                "error": "subscription required",
                "message": "No active subscription for this API key.",
                "status": 403,
            }
        plan = PLANS.get(sub.plan, PLANS["free"])
        usage_store = _get_usage_store()
        allowed, reason = usage_store.check_quota(key, plan)
        if not allowed:
            return False, {
                "error": "quota exceeded",
                "message": reason,
                "plan": sub.plan,
                "status": 403,
            }
        return True, None

    def _parse_body(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            return json.loads(raw), None
        except (json.JSONDecodeError, ValueError):
            return None, {"error": "invalid JSON body", "status": 400}

    def _require_issue(self, args: dict[str, Any]) -> dict[str, Any] | None:
        issue = args.get("issue")
        if not issue or not str(issue).strip():
            return {"error": "decompose requires a non-empty 'issue'", "status": 400}
        return None

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.rstrip("/")
        if path == "/health":
            self._send_json(200, {"status": "ok", "service": "hermes-superbrain"})
            return

        ok, key, err = self._enforce_auth()
        if not ok:
            assert err is not None
            self._send_json(err.pop("status"), err)
            return

        if path == "/v1/billing/subscription":
            if not _AUTH_REQUIRED:
                self._send_json(
                    200,
                    {"plan": "free", "status": "active", "auth_required": False},
                )
                return
            assert key is not None
            store = _get_subscription_store()
            sub = store.get(key)
            if sub is None:
                self._send_json(
                    200,
                    {"plan": "free", "status": "none", "auth_required": True},
                )
                return
            plan = PLANS.get(sub.plan, PLANS["free"])
            self._send_json(
                200,
                {
                    "api_key_prefix": _api_key_prefix(key),
                    "plan": sub.plan,
                    "plan_name": plan["name"],
                    "price_monthly_usd": plan["price_monthly_usd"],
                    "status": sub.status,
                    "updated_at": sub.updated_at,
                },
            )
            return

        if path == "/v1/billing/usage":
            if not _AUTH_REQUIRED:
                self._send_json(
                    200,
                    {"plan": "free", "auth_required": False, "usage": {}},
                )
                return
            assert key is not None
            usage_store = _get_usage_store()
            self._send_json(200, usage_store.get_usage(key))
            return

        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.rstrip("/")
        ok, key, err = self._enforce_auth()
        if not ok:
            assert err is not None
            self._send_json(err.pop("status"), err)
            return

        if path == "/v1/decompose":
            if _AUTH_REQUIRED:
                assert key is not None
                allowed, err = self._enforce_subscription_and_quota(key)
                if not allowed:
                    assert err is not None
                    self._send_json(err.pop("status"), err)
                    return

            body, err = self._parse_body()
            if err:
                assert err is not None
                self._send_json(err.pop("status"), err)
                return
            assert body is not None

            issue_err = self._require_issue(body)
            if issue_err:
                assert issue_err is not None
                self._send_json(issue_err.pop("status"), issue_err)
                return

            issue = str(body["issue"])
            start = time.time()
            try:
                orch = Orchestrator(
                    base_url=str(body.get("base_url", "http://127.0.0.1:1234")),
                    model=str(body.get("model", "local-model")),
                    max_depth=int(body.get("max_depth", 3)),
                    confidence_threshold=float(body.get("confidence_threshold", 0.7)),
                    cache_dir=body.get("cache_dir") or None,
                    max_tokens_per_subtask=body.get("max_tokens_per_subtask") or None,
                )
                result = orch.resolve(issue)
                duration_s = time.time() - start

                if _AUTH_REQUIRED:
                    assert key is not None
                    _get_usage_store().record_usage(
                        key,
                        int(result.get("tokens_used", 0)),
                        bool(result.get("resolved")),
                        issue,
                    )

                _audit(
                    key,
                    issue,
                    bool(result.get("resolved")),
                    duration_s,
                    quota_exceeded=False,
                )
                self._send_json(200, result)
            except Exception as exc:  # fail closed — structured error
                duration_s = time.time() - start
                _audit(
                    key,
                    issue,
                    False,
                    duration_s,
                    str(exc),
                    quota_exceeded=False,
                )
                logger.exception("decompose API failed")
                self._send_json(500, {"error": str(exc), "resolved": False})
            return

        if path == "/v1/billing/checkout":
            if not _AUTH_REQUIRED:
                self._send_json(
                    400,
                    {"error": "checkout requires auth", "auth_required": False},
                )
                return
            assert key is not None
            body, err = self._parse_body()
            if err:
                assert err is not None
                self._send_json(err.pop("status"), err)
                return
            assert body is not None
            plan = str(body.get("plan", "pro"))
            if plan not in PLANS:
                self._send_json(400, {"error": f"unknown plan: {plan}"})
                return
            store = _get_subscription_store()
            try:
                url = store.create_checkout_session(key, plan)
                self._send_json(
                    200,
                    {
                        "checkout_url": url,
                        "plan": plan,
                        "api_key_prefix": _api_key_prefix(key),
                    },
                )
            except NotImplementedError as exc:
                self._send_json(
                    501,
                    {
                        "error": "payment processor not wired in",
                        "message": str(exc),
                        "plan": plan,
                    },
                )
            return

        self._send_json(404, {"error": "not found"})

    def do_PUT(self) -> None:  # noqa: N802
        self._send_json(405, {"error": "method not allowed"})

    def do_DELETE(self) -> None:  # noqa: N802
        self._send_json(405, {"error": "method not allowed"})


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    server = ThreadingHTTPServer((_HOST, _PORT), DecomposeHandler)
    auth_note = "auth required" if _AUTH_REQUIRED else "NO AUTH (dev only)"
    billing_note = "metering+billing on" if _AUTH_REQUIRED else "metering off"
    logger.info(
        "hermes-superbrain API listening on %s:%d (%s, %s, audit=%s)",
        _HOST,
        _PORT,
        auth_note,
        billing_note,
        _AUDIT_LOG,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
