"""Hosted decomposition API for hermes superbrain (pay tier).

Zero dependencies (stdlib only). Exposes ``POST /v1/decompose`` over HTTP,
plus ``GET /health``. Auth via ``Authorization: Bearer <api_key>``. Every
request is audit-logged to ``audit.log`` with timestamp, API key prefix,
issue hash, resolved flag, and duration.

Usage:
  python -m hermes_superbrain.api_server

Environment:
  HERMES_SUPERBRAIN_API_KEYS  comma-separated list of valid API keys
                              (default: no auth — open to all, dev only)
  HERMES_SUPERBRAIN_HOST      bind host (default 127.0.0.1)
  HERMES_SUPERBRAIN_PORT      bind port (default 8765)
  HERMES_SUPERBRAIN_AUDIT_LOG audit log path (default audit.log)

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
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .orchestrator import Orchestrator

logger = logging.getLogger("hermes-superbrain.api")


def _api_keys() -> set[str]:
    raw = os.environ.get("HERMES_SUPERBRAIN_API_KEYS", "").strip()
    if not raw:
        return set()
    return {k.strip() for k in raw.split(",") if k.strip()}


_API_KEYS = _api_keys()
_AUTH_REQUIRED = bool(_API_KEYS)

_HOST = os.environ.get("HERMES_SUPERBRAIN_HOST", "127.0.0.1")
_PORT = int(os.environ.get("HERMES_SUPERBRAIN_PORT", "8765"))
_AUDIT_LOG = os.environ.get("HERMES_SUPERBRAIN_AUDIT_LOG", "audit.log")

# Simple per-key request counter (requests in the last 60 s).
_RATE_WINDOW_S = 60
_RATE_LIMIT = 60  # requests per window per key
_rate_state: dict[str, list[float]] = {}


def _rate_ok(key: str | None) -> bool:
    if not key:
        return True
    now = time.time()
    window = now - _RATE_WINDOW_S
    timestamps = _rate_state.get(key, [])
    timestamps = [t for t in timestamps if t > window]
    if len(timestamps) >= _RATE_LIMIT:
        return False
    timestamps.append(now)
    _rate_state[key] = timestamps
    return True


def _audit(key: str | None, issue: str, resolved: bool, duration_s: float, error: str | None = None) -> None:
    entry = {
        "ts": time.time(),
        "key_prefix": (key[:4] + "…") if key else "none",
        "issue_hash": hashlib.sha256(issue.encode("utf-8")).hexdigest()[:16],
        "resolved": resolved,
        "duration_s": round(duration_s, 3),
        "error": error,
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

    def _check_auth(self) -> bool:
        if not _AUTH_REQUIRED:
            return True
        key = self._auth_key()
        if not key or key not in _API_KEYS:
            return False
        if not _rate_ok(key):
            return False
        return True

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "service": "hermes-superbrain"})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/decompose":
            self._send_json(404, {"error": "not found"})
            return

        if not self._check_auth():
            self._send_json(401, {"error": "unauthorized or rate-limited"})
            return

        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            args = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            self._send_json(400, {"error": "invalid JSON body"})
            return

        issue = args.get("issue")
        if not issue or not str(issue).strip():
            self._send_json(400, {"error": "decompose requires a non-empty 'issue'"})
            return

        start = time.time()
        try:
            orch = Orchestrator(
                base_url=str(args.get("base_url", "http://127.0.0.1:1234")),
                model=str(args.get("model", "local-model")),
                max_depth=int(args.get("max_depth", 3)),
                confidence_threshold=float(args.get("confidence_threshold", 0.7)),
                cache_dir=args.get("cache_dir") or None,
                max_tokens_per_subtask=args.get("max_tokens_per_subtask") or None,
            )
            result = orch.resolve(str(issue))
            duration_s = time.time() - start
            _audit(self._auth_key(), str(issue), bool(result.get("resolved")), duration_s)
            self._send_json(200, result)
        except Exception as exc:  # fail closed — structured error
            duration_s = time.time() - start
            _audit(self._auth_key(), str(issue), False, duration_s, str(exc))
            logger.exception("decompose API failed")
            self._send_json(500, {"error": str(exc), "resolved": False})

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
    logger.info(
        "hermes-superbrain API listening on %s:%d (%s, audit=%s)",
        _HOST, _PORT, auth_note, _AUDIT_LOG,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
