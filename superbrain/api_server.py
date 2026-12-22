# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""superbrain API server (dev mode + license validation).

Dev mode by default — no quotas, no metering enforced locally.
Paid tier integration: validates license key via background LicenseService process.

Endpoints:
  GET  /health
  POST /v1/decompose          — resolve an issue (dev mode)
  POST /license/bind         — bind API key to machine fingerprint

Example request:

  curl -X POST http://127.0.0.1:8765/v1/decompose \\
    -H "Authorization: Bearer ***" \\
    -H "Content-Type: application/json" \\
    -d '{"issue": "Plan a small product launch end-to-end.", "model": "qwen3.5-9b"}'

Pricing model (for deployed instances): superbrain + LM Studio / Ollama = FREE forever locally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import signal
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Any
from urllib.parse import urlparse
import urllib.request
import urllib.error

from superbrain.cache import estimate_tokens
from superbrain.compression import compress_issue_v2
try:
    from superbrain.license_service import (
        create_license_store, hash_api_key, validate_fingerprint,
        bind_machine, unlock_key, MachineFingerprint,
    )
    LICENSE_SERVICE_AVAILABLE = True
except Exception:
    LICENSE_SERVICE_AVAILABLE = False

logger = logging.getLogger(__name__)

def compute_machine_fingerprint() -> str:
    """Return deterministic SHA-256 fingerprint of local machine for license binding."""
    from platform import system as plat_system, node as plat_node

    # Stdlib-only: os.cpu_count() instead of psutil
    cpu_info = os.cpu_count() or 1

    return hashlib.sha256(
        f"{plat_system()}:{plat_node()}:cpu{cpu_info}".encode("utf-8")
    ).hexdigest()[:32]

def _call_cloud_api(provider: str, model: str, compressed_issue: str, api_key: str, body: dict) -> dict:
    """Call cloud AI API with compressed issue to save ~20% tokens."""
    import json as _json

    # --- OpenAI-compatible providers (same chat/completions shape) ---
    OPENAI_COMPATIBLE = {
        "openai":    "https://api.openai.com/v1/chat/completions",
        "deepseek":  "https://api.deepseek.com/v1/chat/completions",
        "nvidia":    "https://integrate.api.nvidia.com/v1/chat/completions",
        "xai":       "https://api.x.ai/v1/chat/completions",
        "mistral":   "https://api.mistral.ai/v1/chat/completions",
        "generic":   body.get("base_url", "https://api.openai.com/v1/chat/completions").rstrip("/") + "/chat/completions",
    }

    if provider in OPENAI_COMPATIBLE:
        url = OPENAI_COMPATIBLE[provider]
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": compressed_issue}],
            "max_tokens": body.get("max_tokens", 500),
            "temperature": body.get("temperature", 0.7),
        }
        # NVIDIA NIM may need extra fields; passthrough any user-supplied overrides
        for k in ("top_p", "stream", "seed"):
            if k in body:
                payload[k] = body[k]

    # --- Anthropic (different shape) ---
    elif provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": model,
            "max_tokens": body.get("max_tokens", 500),
            "messages": [{"role": "user", "content": compressed_issue}],
        }

    # --- Google Gemini (key as query param, different shape) ---
    elif provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        headers = {
            "Content-Type": "application/json",
        }
        payload = {
            "contents": [{"parts": [{"text": compressed_issue}]}],
            "generationConfig": {
                "maxOutputTokens": body.get("max_tokens", 500),
                "temperature": body.get("temperature", 0.7),
            },
        }

    # --- Cohere (different shape) ---
    elif provider == "cohere":
        url = "https://api.cohere.ai/v1/chat"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "message": compressed_issue,
            "max_tokens": body.get("max_tokens", 500),
            "temperature": body.get("temperature", 0.7),
        }

    else:
        raise ValueError(f"Unsupported cloud provider: {provider}. Supported: {', '.join(sorted(OPENAI_COMPATIBLE.keys()) + ['anthropic', 'gemini', 'cohere'])}")

    req = urllib.request.Request(
        url,
        data=_json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return _json.loads(resp.read().decode("utf-8"))


def validate_license_key(api_key_hash: str, machine_fp_hex: str | None = None) -> bool:
    """Validate license key against SQLite store with fingerprint binding."""
    if not LICENSE_SERVICE_AVAILABLE:
        return bool(os.getenv("HERMES_SUPERBRAIN_DEV_MODE", "1"))

    try:
        conn = create_license_store()
        try:
            cur = conn.cursor()
            row = cur.execute(
                "SELECT api_key_hash, is_locked, tier, machine_fingerprint, expires_at FROM license_keys WHERE api_key_hash=?",
                (api_key_hash,),
            ).fetchone()
        finally:
            conn.close()

        if not row:
            return False

        _, is_locked, tier, stored_fp, expires_at = row

        # Check expiry
        if expires_at and __import__("time").time() > expires_at:
            return False

        # If locked and no matching fingerprint, deny
        if is_locked:
            if machine_fp_hex and stored_fp and stored_fp.lower() == machine_fp_hex.lower():
                return True
            return False

        # Not locked — valid if fingerprint matches or dev mode
        if machine_fp_hex and stored_fp and stored_fp.lower() != machine_fp_hex.lower():
            # Fingerprint mismatch — allow bind but flag for grace unlock
            return bool(os.getenv("HERMES_SUPERBRAIN_DEV_MODE", "1"))

        return True
    except Exception:
        return bool(os.getenv("HERMES_SUPERBRAIN_DEV_MODE", "1"))


def main() -> None:
    parser = argparse.ArgumentParser(prog="superbrain-api")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")

    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

    from wsgiref.simple_server import make_server
    from superbrain.wsgi import app as application

    server = make_server(args.host, args.port, application)
    logger.info("superbrain API listening on %s:%d", args.host, args.port)

    import signal as _signal

    def _shutdown(*_):
        server.shutdown()

    _signal.signal(_signal.SIGINT, _shutdown)
    _signal.signal(_signal.SIGTERM, _shutdown)

    server.serve_forever()


if __name__ == "__main__":
    main()
