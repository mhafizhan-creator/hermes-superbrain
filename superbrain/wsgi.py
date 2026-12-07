"""superbrain WSGI application for Gunicorn production deployment.

Usage:
    gunicorn -w 4 -k sync -b 0.0.0.0:8000 superbrain.wsgi:app
    gunicorn -w 4 -k gevent -b 0.0.0.0:8000 superbrain.wsgi:app
"""

from __future__ import annotations

import json
import logging
import time
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import urlparse

from superbrain.cache import estimate_tokens
from superbrain.logging import get_logger, request_id, set_request_id, clear_request_id
from superbrain.metrics import (
    ACTIVE_REQUESTS,
    CLOUD_API_CALLS,
    LICENSE_VALIDATIONS,
    REQUEST_COUNT,
    REQUEST_LATENCY,
    TOKEN_SAVINGS,
    generate_latest,
)
from superbrain.orchestrator import InferenceRouter, decompose_issue, solve_subtask, synthesize
from superbrain.ratelimit import RateLimiter, TIER_LIMITS
from superbrain.auth import (
    issue_access_token,
    issue_refresh_token,
    validate_token,
    rotate_refresh_token,
)
from superbrain.license_service import (
    bind_machine,
    create_license_store,
    hash_api_key,
    unlock_key,
    validate_fingerprint,
    rotate_key,
)

try:
    from src.license_service import (
        create_license_store as _src_create_license_store,
        hash_api_key as _src_hash_api_key,
        validate_fingerprint as _src_validate_fingerprint,
        bind_machine as _src_bind_machine,
        unlock_key as _src_unlock_key,
        MachineFingerprint as _src_MachineFingerprint,
    )
    LICENSE_SERVICE_AVAILABLE = True
except Exception:
    LICENSE_SERVICE_AVAILABLE = False

logger = get_logger("superbrain.wsgi")

CLOUD_PROVIDERS = {
    "openai", "deepseek", "nvidia", "xai", "mistral",
    "anthropic", "gemini", "cohere", "generic",
}

# Global rate limiter instance (shared across workers only within a process;
# for multi-worker deployments, back with Redis)
rate_limiter = RateLimiter()


def compute_machine_fingerprint() -> str:
    """Return deterministic SHA-256 fingerprint of local machine for license binding."""
    from platform import system as plat_system, node as plat_node

    # Stdlib-only: os.cpu_count() instead of psutil
    import os as _os
    cpu_info = _os.cpu_count() or 1

    import hashlib as _hashlib
    return _hashlib.sha256(
        f"{plat_system()}:{plat_node()}:cpu{cpu_info}".encode("utf-8")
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
    """Deterministic compression to save cloud tokens before remote call."""
    import json as _json

    if not text or len(text) < 50:
        return text, 0

    collapsed = " ".join(text.split())

    for phrase, abbr in sorted(_ABBREV.items(), key=lambda x: -len(x[0])):
        if " " in phrase:
            collapsed = collapsed.replace(phrase, abbr)

    words = collapsed.split()
    abbreviated = []
    for w in words:
        key = w.lower().strip(".,!?;:\"'()[]{}")
        if key in _ABBREV:
            suffix = w[len(key):]
            abbreviated.append(_ABBREV[key] + suffix)
        else:
            abbreviated.append(w)

    kept = [w for w in abbreviated if w.lower().strip(".,!?;:\"'()[]{}") not in _STOPWORDS]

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
    import urllib.error
    import urllib.request

    OPENAI_COMPATIBLE = {
        "openai": "https://api.openai.com/v1/chat/completions",
        "deepseek": "https://api.deepseek.com/v1/chat/completions",
        "nvidia": "https://integrate.api.nvidia.com/v1/chat/completions",
        "xai": "https://api.x.ai/v1/chat/completions",
        "mistral": "https://api.mistral.ai/v1/chat/completions",
        "generic": body.get("base_url", "https://api.openai.com/v1/chat/completions").rstrip("/") + "/chat/completions",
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
        for k in ("top_p", "stream", "seed"):
            if k in body:
                payload[k] = body[k]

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
        raise ValueError(f"Unsupported cloud provider: {provider}")

    req = urllib.request.Request(
        url,
        data=_json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return _json.loads(resp.read().decode("utf-8"))


class SuperbrainApp:
    """WSGI application wrapping the superbrain API."""

    def __init__(self) -> None:
        self.router = InferenceRouter()

    def __call__(self, environ: dict[str, Any], start_response: Any) -> list[bytes]:
        method = environ.get("REQUEST_METHOD", "GET")
        path = urlparse(environ.get("PATH_INFO", "/")).path
        rid = request_id()
        set_request_id(rid)
        ACTIVE_REQUESTS.inc()

        start = time.monotonic()
        status = "200 OK"
        headers = [("Content-Type", "application/json")]
        body = b"{}"

        # Rate limiting: extract API key from body for state-changing endpoints
        rate_key = "anonymous"
        if path.rstrip("/") in ("/v1/decompose", "/license/bind", "/license/unlock"):
            try:
                import json as _json
                length = int(environ.get("CONTENT_LENGTH", 0) or 0)
                raw = environ["wsgi.input"].read(length) if length > 0 else b"{}"
                _body = _json.loads(raw.decode("utf-8")) if raw else {}
                rate_key = _body.get("cloud_api_key") or _body.get("api_key") or "anonymous"
            except Exception:
                rate_key = "anonymous"

        if not rate_limiter.allow(rate_key):
            status = "429 Too Many Requests"
            body = json.dumps({"error": "rate_limit_exceeded", "retry_after": 60}).encode("utf-8")
            duration = time.monotonic() - start
            status_code = 429
            REQUEST_COUNT.inc(method=method, endpoint=path, status_code=str(status_code))
            REQUEST_LATENCY.observe(duration, method=method, endpoint=path)
            ACTIVE_REQUESTS.dec()
            clear_request_id()
            logger.warning(
                "rate limit exceeded",
                extra={"request_id": rid, "path": path, "key": rate_key[:8] + "..."},
            )
            start_response(status, headers)
            return [body]

        # Auth: require Bearer access token on state-changing endpoints
        protected_paths = {"/v1/decompose", "/license/bind", "/license/unlock"}
        if path.rstrip("/") in protected_paths:
            auth_header = environ.get("HTTP_AUTHORIZATION", "")
            parts = auth_header.split()
            if len(parts) != 2 or parts[0].lower() != "bearer":
                status = "401 Unauthorized"
                body = json.dumps({"error": "missing or invalid authorization header"}).encode("utf-8")
                duration = time.monotonic() - start
                status_code = 401
                REQUEST_COUNT.inc(method=method, endpoint=path, status_code=str(status_code))
                REQUEST_LATENCY.observe(duration, method=method, endpoint=path)
                ACTIVE_REQUESTS.dec()
                clear_request_id()
                logger.warning("unauthorized access attempt", extra={"request_id": rid, "path": path})
                start_response(status, headers)
                return [body]
            token_payload = validate_token(parts[1])
            if not token_payload:
                status = "401 Unauthorized"
                body = json.dumps({"error": "invalid or expired token"}).encode("utf-8")
                duration = time.monotonic() - start
                status_code = 401
                REQUEST_COUNT.inc(method=method, endpoint=path, status_code=str(status_code))
                REQUEST_LATENCY.observe(duration, method=method, endpoint=path)
                ACTIVE_REQUESTS.dec()
                clear_request_id()
                logger.warning("invalid token", extra={"request_id": rid, "path": path})
                start_response(status, headers)
                return [body]

        try:
            if path.rstrip("/") == "/health" and method == "GET":
                status, body = self._handle_health(rid)
            elif path.rstrip("/") == "/metrics" and method == "GET":
                status, body = self._handle_metrics(rid)
            elif path.rstrip("/") == "/auth/token" and method == "POST":
                status, body = self._handle_auth_token(environ, rid)
            elif path.rstrip("/") == "/auth/refresh" and method == "POST":
                status, body = self._handle_auth_refresh(environ, rid)
            elif path.rstrip("/") == "/v1/decompose" and method == "POST":
                status, body = self._handle_decompose(environ, rid)
            elif path.rstrip("/") == "/license/bind" and method == "POST":
                status, body = self._handle_license_bind(environ, rid)
            elif path.rstrip("/") == "/license/unlock" and method == "POST":
                status, body = self._handle_license_unlock(environ, rid)
            elif path.rstrip("/") == "/license/rotate" and method == "POST":
                status, body = self._handle_license_rotate(environ, rid)
            else:
                status = "404 Not Found"
                body = json.dumps({"error": "not_found"}).encode("utf-8")

        except Exception as exc:  # fail closed
            logger.exception("unhandled error", extra={"request_id": rid, "path": path})
            status = "500 Internal Server Error"
            body = json.dumps({"error": "internal_error", "message": str(exc)}).encode("utf-8")
        finally:
            duration = time.monotonic() - start
            status_code = int(status.split(" ")[0])
            REQUEST_COUNT.inc(method=method, endpoint=path, status_code=str(status_code))
            REQUEST_LATENCY.observe(duration, method=method, endpoint=path)
            ACTIVE_REQUESTS.dec()
            clear_request_id()
            logger.info(
                "request completed",
                extra={
                    "request_id": rid,
                    "method": method,
                    "path": path,
                    "status_code": status_code,
                    "duration_ms": round(duration * 1000, 2),
                },
            )

        start_response(status, headers)
        return [body]

    # --- Handlers ---

    def _handle_health(self, rid: str) -> tuple[str, bytes]:
        import sqlite3
        try:
            conn = create_license_store()
            cur = conn.cursor()
            key_count = cur.execute("SELECT COUNT(*) FROM license_keys").fetchone()[0]
            conn.close()
            data = {
                "status": "ok",
                "service": "superbrain-api",
                "version": "2.0.0",
                "license_keys": key_count,
            }
            return "200 OK", json.dumps(data).encode("utf-8")
        except Exception as exc:
            data = {"status": "degraded", "error": str(exc)}
            return "503 Service Unavailable", json.dumps(data).encode("utf-8")

    def _handle_metrics(self, rid: str) -> tuple[str, bytes]:
        return "200 OK", generate_latest().encode("utf-8")

    def _read_body(self, environ: dict[str, Any]) -> bytes:
        try:
            length = int(environ.get("CONTENT_LENGTH", 0) or 0)
        except ValueError:
            length = 0
        return environ["wsgi.input"].read(length) if length > 0 else b"{}"

    def _handle_decompose(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        import json as _json
        import os as _os

        data = self._read_body(environ)
        body = _json.loads(data.decode("utf-8")) if data else {}

        raw_issue = str(body.get("issue", "")) or str(body.get("message", ""))
        if not raw_issue:
            return "400 Bad Request", _json.dumps({"error": "issue required"}).encode("utf-8")

        provider = body.get("provider", "local").lower()
        model = body.get("model", "qwen3.5-9b")

        compressed, saved_tokens = compress_issue(raw_issue)

        if provider == "local":
            route_ok, response = self.router.route(compressed)
            if not route_ok:
                return "503 Service Unavailable", _json.dumps({"error": "local model unavailable", "detail": response}).encode("utf-8")
            if isinstance(response, dict):
                TOKEN_SAVINGS.inc(saved_tokens, provider="local")
                return "200 OK", _json.dumps({
                    **body,
                    "routing": "local",
                    "model": model,
                    "compressed": compressed,
                    "saved_tokens": saved_tokens,
                    "result": response,
                }).encode("utf-8")
            return "500 Internal Server Error", _json.dumps({"error": "router returned non-dict"}).encode("utf-8")

        if provider in CLOUD_PROVIDERS:
            cloud_key = body.get("cloud_api_key") or _os.getenv("CLOUD_API_KEY", "")
            if not cloud_key:
                return "400 Bad Request", _json.dumps({"error": "cloud_api_key required for cloud provider"}).encode("utf-8")

            try:
                result = _call_cloud_api(provider, model, compressed, cloud_key, body)
                CLOUD_API_CALLS.inc(provider=provider, result="ok")
                TOKEN_SAVINGS.inc(saved_tokens, provider=provider)
                return "200 OK", _json.dumps({
                    **body,
                    "routing": "cloud",
                    "provider": provider,
                    "model": model,
                    "compressed": compressed,
                    "saved_tokens": saved_tokens,
                    "result": result,
                }).encode("utf-8")
            except Exception as exc:
                CLOUD_API_CALLS.inc(provider=provider, result="error")
                logger.error("cloud API call failed", extra={"request_id": rid, "provider": provider, "error": str(exc)})
                return "502 Bad Gateway", _json.dumps({"error": "cloud_api_error", "message": str(exc)}).encode("utf-8")

        return "400 Bad Request", _json.dumps({"error": f"Unsupported provider: {provider}"}).encode("utf-8")

    def _handle_license_bind(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        import json as _json

        data = self._read_body(environ)
        body = _json.loads(data.decode("utf-8")) if data else {}
        api_key = body.get("api_key", "")
        fingerprint = body.get("fingerprint", "")

        if not api_key or not fingerprint:
            return "400 Bad Request", _json.dumps({"error": "api_key and fingerprint required"}).encode("utf-8")

        key_hash = hash_api_key(api_key)
        ok, info = bind_machine(key_hash, fingerprint)
        LICENSE_VALIDATIONS.inc(result="ok" if ok else "error")
        status = "200 OK" if ok else "400 Bad Request"
        return status, _json.dumps(info).encode("utf-8")

    def _handle_license_unlock(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        import json as _json

        data = self._read_body(environ)
        body = _json.loads(data.decode("utf-8")) if data else {}
        api_key = body.get("api_key", "")

        if not api_key:
            return "400 Bad Request", _json.dumps({"error": "api_key required"}).encode("utf-8")

        key_hash = hash_api_key(api_key)
        ok, info = unlock_key(key_hash)
        LICENSE_VALIDATIONS.inc(result="ok" if ok else "error")
        status = "200 OK" if ok else "400 Bad Request"
        return status, _json.dumps(info).encode("utf-8")

    def _handle_license_rotate(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        """Rotate an API key: invalidate old, issue new bound to same machine.

        Body: {"api_key": "..."}
        Returns: {"new_api_key": "...", "new_api_key_hash": "..."}
        The new_api_key must be delivered to the user out-of-band (it is never stored).
        """
        import json as _json

        data = self._read_body(environ)
        body = _json.loads(data.decode("utf-8")) if data else {}
        api_key = body.get("api_key", "")

        if not api_key:
            return "400 Bad Request", _json.dumps({"error": "api_key required"}).encode("utf-8")

        key_hash = hash_api_key(api_key)
        ok, info = rotate_key(key_hash)
        LICENSE_VALIDATIONS.inc(result="ok" if ok else "error")
        status = "200 OK" if ok else "400 Bad Request"
        return status, _json.dumps(info).encode("utf-8")

    def _handle_auth_token(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        """Issue access + refresh token from an API key.

        Body: {"api_key": "..."}
        Returns: {"access_token": "...", "refresh_token": "...", "expires_in": 900}
        """
        import json as _json
        import os as _os

        data = self._read_body(environ)
        body = _json.loads(data.decode("utf-8")) if data else {}
        api_key = body.get("api_key", "")

        if not api_key:
            return "400 Bad Request", _json.dumps({"error": "api_key required"}).encode("utf-8")

        key_hash = hash_api_key(api_key)
        access = issue_access_token(key_hash)
        refresh = issue_refresh_token(key_hash)
        return "200 OK", _json.dumps({
            "access_token": access,
            "refresh_token": refresh,
            "expires_in": 900,
            "token_type": "Bearer",
        }).encode("utf-8")

    def _handle_auth_refresh(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        """Rotate a refresh token for a new access + refresh pair.

        Body: {"refresh_token": "..."}
        Returns: {"access_token": "...", "refresh_token": "...", "expires_in": 900}
        """
        import json as _json

        data = self._read_body(environ)
        body = _json.loads(data.decode("utf-8")) if data else {}
        refresh_token = body.get("refresh_token", "")

        if not refresh_token:
            return "400 Bad Request", _json.dumps({"error": "refresh_token required"}).encode("utf-8")

        rotated = rotate_refresh_token(refresh_token)
        if not rotated:
            return "401 Unauthorized", _json.dumps({"error": "invalid or expired refresh token"}).encode("utf-8")

        access, refresh = rotated
        return "200 OK", _json.dumps({
            "access_token": access,
            "refresh_token": refresh,
            "expires_in": 900,
            "token_type": "Bearer",
        }).encode("utf-8")


app = SuperbrainApp()
