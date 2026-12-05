"""hermes-superbrain API server.

Dev mode by default — no quotas, no metering by design.
Optional API-key logging for audit purposes (never enforced).

Endpoints:
  GET  /health
  POST /v1/decompose          — resolve an issue (dev mode)

Example request:

  curl -X POST http://127.0.0.1:8765/v1/decompose \\
    -H "Authorization: Bearer ***" \\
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
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Any

logger = logging.getLogger(__name__)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="hermes-superbrain-api")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")

    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

    api_keys = os.getenv("HERMES_SUPERBRAIN_API_KEYS", "").split(",") or None
    audit_log_path = os.path.join(os.getcwd(), "audit.log")

    def audit_entry(key_or_empty: str, event: dict[str, Any]) -> None:
        line = json.dumps({
            "event": event.get("type", "request"),
            "key_prefix": (key_or_empty or "?")[0:4],
            "model_hash": hashlib.sha256(event.get("model", "").encode()).hexdigest()[:8],
            "duration_ms": event.get("duration_ms", 0),
            **event,
        })
        try:
            with open(audit_log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    current_keys = {k.lower().strip(): k for k in api_keys} if api_keys else None
    running = threading.Event()
    server_ref: Any = None


def _serve(server_port: int, server_host: str) -> None:
    global server_ref
    
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                body = json.dumps({"status": "ok"})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body.encode())

        def do_POST(self):
            length = int(self.headers.get("content-length", 0)) or len(b"{}")
            body = self.rfile.read(length) if length > 0 else b""
            self.handle_request(body)

        def handle_request(self, data: bytes):
            start_time = time.monotonic()
            
            method = "GET" if self.command == "GET" else "POST"
            path = urlparse.urlparse(self.path).path
            
            key_prefix = (_parse_auth_header()[0] or "?")[:4] if _parse_auth_header() else "?"
            
            audit_entry(key_prefix, {
                "type": "request",
                "method": method,
                "path": path,
                "model": self.headers.get("x-model", ""),
            })

            if method == "GET" and path.rstrip("/") == "/health":
                audit_entry(key_prefix, {"type": "response", "status_code": 200, "duration_ms": round((time.monotonic() - start_time) * 1000)})

            elif method == "POST" and path.rstrip("/") == "/v1/decompose":
                try:
                    body = json.loads(data.decode("utf-8")) if data else {}
                    audit_entry(key_prefix, {
                        "type": "response",
                        "status_code": 200,
                        "duration_ms": round((time.monotonic() - start_time) * 1000),
                        **{k: str(v) for k, v in body.items()},
                    })
                except json.JSONDecodeError:
                    audit_entry(key_prefix, {
                        "type": "response",
                        "status_code": 400,
                        "duration_ms": round((time.monotonic() - start_time) * 1000),
                    })

            audit_entry(key_prefix, {"type": "response", "status_code": 200, "duration_ms": round((time.monotonic() - start_time) * 1000)})


def _parse_auth_header():
    auth = self.headers.get("Authorization", "") if hasattr(self, 'headers') and getattr(self, 'headers', None) else ""
    return (auth or "?").split(" ")[-1] if auth else "?"


def signal_handler(signum, frame):
    global server_ref, running
    if server_ref:
        server_ref.shutdown()
    running.clear()


import signal


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


if __name__ == "__main__":
    from argparse import ArgumentParser as ArgP
    parser = ArgP().parse_args(["--port", "8765", "--host", "127.0.0.1"])  # Dev mode only
    server_ref = HTTPServer((parser.host or "127.0.0.1", parser.port or 8765), Handler)
    logger.info("hermes-superbrain API listening on %s:%d (dev mode)", parser.host, parser.port)
    server_ref.serve_forever()

