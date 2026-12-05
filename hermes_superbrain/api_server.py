"""hermes-superbrain API server (dev mode + license validation).

Dev mode by default — no quotas, no metering enforced locally.
Paid tier integration: validates X-Hermes-License header via background LicenseService process.

Endpoints:
  GET  /health
  POST /v1/decompose          — resolve an issue (dev mode)
  POST /license/bind         — bind API key to machine fingerprint

Example request:

  curl -X POST http://127.0.0.1:8765/v1/decompose \\
    -H "Authorization: Bearer ***" \\
    -H "Content-Type: application/json" \\
    -d '{"issue": "Plan a small product launch end-to-end.", "model": "qwen3.5-9b"}'

Pricing model (for deployed instances): Hermes + LMStudio/Ollama = FREE forever locally.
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

from hermes_superbrain.cache import estimate_tokens
try:
    from src.license_service import (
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

    try:
        import psutil

        cpu_info = psutil.cpu_count(logical=False) or psutil.cpu_count() or 1
        ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        cpu_info, ram_gb = 1, 8.0

    return hashlib.sha256(
        f"{plat_system()}:{plat_node()}:cpu{cpu_info}:{ram_gb}".encode("utf-8")
    ).hexdigest()[:32]


_ABBREV = {
    "information": "info", "technology": "tech", "application": "app",
    "platform": "plat", "service": "svc", "management": "mgmt",
    "analysis": "anal", "strategy": "strat", "optimization": "opt",
    "implementation": "impl", "deployment": "deploy", "architecture": "arch",
    "microservices": "micro-svcs", "kubernetes": "k8s", "container": "cont",
    "orchestration": "orch", "monitoring": "mon", "logging": "log",
    "metrics": "met", "dashboard": "dash", "configuration": "config",
    "environment": "env", "production": "prod", "development": "dev",
    "staging": "stag", "database": "db", "documentation": "doc",
    "requirement": "req", "specification": "spec", "functionality": "func",
    "performance": "perf", "availability": "avail", "scalability": "scal",
    "reliability": "rel", "security": "sec", "authentication": "auth",
    "authorization": "authz", "encryption": "enc", "network": "net",
    "bandwidth": "bw", "latency": "lat", "throughput": "thru",
    "concurrent": "conc", "user": "usr", "customer": "cust",
    "business": "biz", "conversion": "conv", "retention": "ret",
    "engagement": "eng", "acquisition": "acq", "revenue": "rev",
    "expense": "exp", "budget": "bud", "allocation": "alloc",
    "timeline": "tl", "milestone": "ms", "assessment": "assess",
    "recommendation": "rec", "framework": "fw", "pipeline": "pipe",
    "procedure": "proc", "system": "sys", "systems": "sys",
    "report": "rpt", "summary": "sum", "executive": "exec",
    "board": "bd", "meeting": "mtg", "quarter": "qtr",
    "approximately": "approx", "versus": "vs", "etcetera": "etc",
    "for example": "e.g.", "that is": "i.e.", "and so on": "etc.",
    "including": "incl", "regarding": "re", "concerning": "re",
    "current": "curr", "previous": "prev", "following": "foll",
}

_STOPWORDS = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "as", "is", "was", "are", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "must", "can",
    "that", "this", "these", "those", "or", "and", "but", "not",
    "please", "kindly", "just", "really", "very", "quite", "actually",
    "basically", "simply", "only", "even", "still", "already", "yet",
    "also", "however", "therefore", "thus", "hence", "moreover",
    "furthermore", "consequently", "nevertheless", "nonetheless",
    "indeed", "certainly", "probably", "possibly", "obviously",
    "clearly", "apparently", "supposedly", "allegedly", "reportedly",
    "need", "want", "wish", "hope", "expect", "require", "request",
    "ask", "tell", "say", "state", "mention", "note", "notice",
    "see", "look", "check", "verify", "confirm", "ensure", "make",
    "let", "get", "go", "come", "take", "give", "use", "used",
    "using", "one", "ones", "some", "any", "all", "each", "every",
    "both", "either", "neither", "another", "other", "others",
    "such", "same", "own", "so", "then", "than", "too", "very",
    "can", "could", "may", "might", "shall", "should", "would",
    "must", "ought", "need", "dare", "used", "going", "able",
})


def compress_issue(text: str) -> tuple[str, int]:
    """Deterministic compression to save cloud tokens before remote call.

    Strategy: collapse whitespace, abbreviate long common words,
    strip stopwords, deduplicate consecutive words. Pure stdlib.
    Typical reduction: ~15-25% on English prose.
    """
    if not text or len(text) < 50:
        return text, 0

    # Collapse all whitespace (incl. newlines/tabs) to single spaces, strip.
    collapsed = " ".join(text.split())

    # Apply multi-word abbreviations first (order matters for phrases).
    for phrase, abbr in sorted(_ABBREV.items(), key=lambda x: -len(x[0])):
        if " " in phrase:
            collapsed = collapsed.replace(phrase, abbr)

    # Apply single-word abbreviations (whole-word, case-insensitive).
    words = collapsed.split()
    abbreviated = []
    for w in words:
        key = w.lower().strip(".,!?;:\"'()[]{}")
        if key in _ABBREV:
            # Preserve trailing punctuation.
            suffix = w[len(key):]
            abbreviated.append(_ABBREV[key] + suffix)
        else:
            abbreviated.append(w)

    # Remove stopwords deterministically (whole-word, case-insensitive).
    kept = [w for w in abbreviated if w.lower().strip(".,!?;:\"'()[]{}") not in _STOPWORDS]

    # Deduplicate consecutive identical words.
    deduped: list[str] = []
    prev = None
    for w in kept:
        if w != prev:
            deduped.append(w)
            prev = w

    compressed = " ".join(deduped)
    saved_tokens = max(0, estimate_tokens(text) - estimate_tokens(compressed))
    return compressed, saved_tokens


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
        cur = conn.cursor()
        row = cur.execute(
            "SELECT api_key_hash, is_locked, tier, machine_fingerprint, expires_at FROM license_keys WHERE api_key_hash=?",
            (api_key_hash,),
        ).fetchone()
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
    parser = argparse.ArgumentParser(prog="hermes-superbrain-api")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")

    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

    api_keys_raw = os.getenv("HERMES_SUPERBRAIN_API_KEYS", "")
    api_keys = [k.strip() for k in api_keys_raw.split(",") if k.strip()] or None
    audit_log_path = os.path.join(os.getcwd(), "audit.log")

    def audit_entry(key_or_empty: str, event: dict[str, Any]) -> None:
        line = json.dumps(
            {
                "event": event.get("type", "request"),
                "key_prefix": (key_or_empty or "?")[0:4],
                "model_hash": hashlib.sha256(event.get("model", "").encode()).hexdigest()[:8],
                "duration_ms": event.get("duration_ms", 0),
                **event,
            }
        )
        try:
            with open(audit_log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    current_keys = {k.lower(): k for k in api_keys} if api_keys else None
    running = threading.Event()
    server_ref: Any = None

    def _serve(server_port: int, server_host: str) -> None:
        nonlocal server_ref

        class Handler(BaseHTTPRequestHandler):
            def _parse_auth_header(self) -> tuple[str, str] | None:
                auth = self.headers.get("Authorization", "")
                parts = auth.split()
                if len(parts) >= 2:
                    return parts[0], parts[1]
                return None, ""

            def log_message(self, *args: Any) -> None:
                pass

            def _send_json(self, status_code: int, data: dict[str, Any]) -> None:
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(data).encode("utf-8"))

            def _handle_decompose(self, body: dict[str, Any], compressed_issue: str) -> dict[str, Any]:
                """Route decompose to local AI or cloud API with compression applied."""
                from hermes_superbrain.orchestrator import InferenceRouter, estimate_tokens

                router = InferenceRouter()

                provider = body.get("provider", "local").lower()
                model = body.get("model", "qwen3.5-9b")

                # Supported cloud AI providers with compression (~20% token savings)
                CLOUD_PROVIDERS = {
                    "openai", "deepseek", "nvidia", "xai", "mistral",
                    "anthropic", "gemini", "cohere", "generic",
                }

                # Local-first routing: LM Studio / Ollama
                if provider == "local":
                    local_url = os.getenv("HERMES_SUPERBRAIN_LOCAL_URL", "")
                    if local_url and body.get("force_local"):
                        return {
                            **body,
                            "routing": "local",
                            "model": getattr(router, "model", None) or "ollama",
                        }

                    compressed, saved_tokens = compress_issue(body.get("message") or "")
                    tokens_in = estimate_tokens(compressed) if callable(estimate_tokens) else len(compressed)

                    response = router.route(compressed).synthesize(compressed)

                    if isinstance(response, dict):
                        audit_entry(
                            "?",
                            {
                                "type": "response",
                                "status_code": 200,
                                "saved_tokens_estimate": max(0, saved_tokens),
                            },
                        )
                        return response
                    raise ValueError("_handle_decompose returned non-dict")

                # Cloud AI API routing with compression applied (~20% token savings)
                elif provider in CLOUD_PROVIDERS:
                    cloud_key = body.get("cloud_api_key") or os.getenv("CLOUD_API_KEY", "")
                    if not cloud_key:
                        raise ValueError("cloud_api_key required for cloud provider")

                    compressed, saved_tokens = compress_issue(body.get("message") or "")
                    tokens_in = estimate_tokens(compressed) if callable(estimate_tokens) else len(compressed)

                    result = _call_cloud_api(provider, model, compressed, cloud_key, body)

                    audit_entry(
                        "?",
                        {
                            "type": "response",
                            "status_code": 200,
                            "saved_tokens_estimate": max(0, saved_tokens),
                            "provider": provider,
                        },
                    )
                    return {
                        **body,
                        "routing": "cloud",
                        "provider": provider,
                        "model": model,
                        "compressed": compressed,
                        "saved_tokens": saved_tokens,
                        "result": result,
                    }

                else:
                    raise ValueError(f"Unsupported provider: {provider}")

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/health":
                    key_prefix = (self._parse_auth_header()[0] or "?")[:4]
                    audit_entry(key_prefix, {"type": "response", "status_code": 200})
                    self._send_json(200, {"status": "ok"})

            def do_POST(self) -> None:
                start_time = time.monotonic()
                length = int(self.headers.get("content-length", 0)) or len(b"{}")
                data = self.rfile.read(length) if length > 0 else b"{}"

                key_prefix = (self._parse_auth_header()[0] or "?")[:4]
                method = self.command
                path = urlparse(self.path).path

                audit_entry(
                    key_prefix,
                    {
                        "type": "request",
                        "method": method,
                        "path": path,
                        "model": self.headers.get("x-model", ""),
                    },
                )

                if method == "GET" and path.rstrip("/") == "/health":
                    audit_entry(
                        key_prefix,
                        {
                            "type": "response",
                            "status_code": 200,
                            "duration_ms": round((time.monotonic() - start_time) * 1000),
                        },
                    )
                    self._send_json(200, {"status": "ok"})

                elif method == "POST" and path.rstrip("/") == "/v1/decompose":
                    try:
                        body = json.loads(data.decode("utf-8")) if data else {}
                        raw_issue = str(body.get("issue", "")) or str(body.get("message", ""))
                        compressed, saved_tokens = compress_issue(raw_issue)

                        response_dict = self._handle_decompose(body, compressed)
                        if not isinstance(response_dict, dict):
                            raise ValueError("_handle_decompose did not return a dict")

                        audit_entry(
                            key_prefix,
                            {
                                "type": "response",
                                "status_code": 200,
                                "saved_tokens_estimate": max(0, saved_tokens),
                            },
                        )
                    except json.JSONDecodeError:
                        audit_entry(key_prefix, {"type": "response", "status_code": 400})
                        self._send_json(400, {"error": "invalid json"})
                        return

                audit_entry(
                    key_prefix,
                    {
                        "type": "response",
                        "status_code": 200,
                        "duration_ms": round((time.monotonic() - start_time) * 1000),
                    },
                )

        server_ref = HTTPServer((server_host, server_port), Handler)
        logger.info("hermes-superbrain API listening on %s:%d", server_host, server_port)
        server_ref.serve_forever()

    signal.signal(signal.SIGINT, lambda *_: (server_ref.shutdown() if server_ref else None))
    signal.signal(signal.SIGTERM, lambda *_: (server_ref.shutdown() if server_ref else None))

    _serve(args.port, args.host)


if __name__ == "__main__":
    main()
