# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""superbrain WSGI application for Gunicorn production deployment.

Usage:
    gunicorn -w 4 -k sync -b 0.0.0.0:8000 superbrain.wsgi:app
    gunicorn -w 4 -k gevent -b 0.0.0.0:8000 superbrain.wsgi:app
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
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
from superbrain.reasoning import ReasoningEngine, NEON_TOKEN_POOL, ReasoningResult, ThinkingBlock, EFFORT_GATES
from superbrain.debate_orchestrator import DebateOrchestrator
from superbrain.output_formatter import format_result, format_summary
from superbrain.tool_sandbox import SandboxedTool, execute_python
from superbrain.fiber_toolkit import call_tool
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'gateway'))
from gateway.context.engine import FreeReasoningBrain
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
from superbrain.compression import compress_issue_v2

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


from superbrain.orchestrator import InferenceRouter, decompose_issue, solve_subtask, synthesize
from superbrain.ratelimit import RateLimiter, TIER_LIMITS
from superbrain.reasoning import ReasoningEngine, NEON_TOKEN_POOL, ReasoningResult, ThinkingBlock, EFFORT_GATES
from superbrain.debate_orchestrator import DebateOrchestrator
from superbrain.output_formatter import format_result, format_summary
from superbrain.tool_sandbox import SandboxedTool, execute_python
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'gateway'))
from gateway.context.engine import FreeReasoningBrain


class FreeReasoningBrainAdapter:
    """Adapter to make FreeReasoningBrain compatible with SuperBrain's reason() interface."""
    
    def __init__(self):
        self.brain = FreeReasoningBrain()
    
    def reason(self, issue: str, effort: str = "medium", model: str | None = None,
               cloud_api_key: str | None = None, provider: str | None = None,
               tools: list[dict] | None = None, token_budget_total: int = 1048576,
               prev_signature: str = "") -> ReasoningResult:
        """Adapter to make FreeReasoningBrain compatible with SuperBrain's reason() interface."""
        thinking_md, final_answer = self.brain.process(issue)
        
        # Parse thinking blocks from markdown
        thinking_blocks = []
        if thinking_md:
            # Parse the markdown thinking blocks
            blocks = thinking_md.split("\n\n")
            for block in blocks:
                if block.startswith("SCOPE:") or block.startswith("DECONSTRUCT:") or \
                   block.startswith("THINK_1:") or block.startswith("THINK_2:") or \
                   block.startswith("THINK_3:") or block.startswith("GATEKEEPER:"):
                    gate_name = block.split(":")[0].lower()
                    if gate_name == "deconstruct":
                        gate_name = "evidence"
                    elif gate_name == "think_1":
                        gate_name = "scope"
                    elif gate_name == "think_2":
                        gate_name = "evidence"
                    elif gate_name == "think_3":
                        gate_name = "attack"
                    gate = gate_name if gate_name in ["scope", "evidence", "attack", "verify", "report"] else "scope"
                    content = block.split(":", 1)[1].strip() if ":" in block else block
                    thinking_blocks.append(ThinkingBlock(
                        gate=gate,
                        thinking=content,
                        reasoning_tokens=len(content) // 4,
                        latent_passes=1,
                        rlvr_score=1.0
                    ))
        
        # Determine gates based on effort
        effort_map = {
            "none": ["report"],
            "low": ["scope", "report"],
            "medium": ["scope", "evidence", "verify", "report"],
            "high": ["scope", "evidence", "attack", "verify", "report"],
            "xhigh": ["scope", "evidence", "attack", "verify", "attack", "verify", "report"],
            "max": ["scope", "evidence", "attack", "verify", "attack", "verify", "report"],
        }
        gates = EFFORT_GATES.get(effort, EFFORT_GATES["medium"])
        
        # Estimate tokens
        total_tokens = len(thinking_md) // 4 + len(final_answer) // 4
        
        return ReasoningResult(
            issue=issue,
            effort=effort,
            thinking=[{"gate": b.gate, "thinking": b.thinking, "signature": "", "reasoning_tokens": b.reasoning_tokens, "latent_passes": b.latent_passes, "rlvr_score": b.rlvr_score} for b in thinking_blocks],
            answer=final_answer,
            reasoning_tokens=total_tokens,
            gates=list(gates),
            model="free-reasoning-brain",
            provider="local",
            signature="",
            tool_calls=[],
            tool_results={},
            latent_passes_total=0,
            rlvr_scores={},
            ultra_mode=False,
            subagent_results=[],
            token_budget={"total": 1048576, "used": 0, "remaining": 1048576, "input_tokens": 0, "thinking_tokens": 0, "output_tokens": 0},
            prefix_cache_hits=0,
            ipi_events=[],
            lean_savings=0,
            decode_hops=1,
            planner_mode=False,
            executor_results=[],
        )


class SuperbrainApp:
    """WSGI application wrapping the superbrain API."""

    def __init__(self) -> None:
        self.router = InferenceRouter()
        self.reasoning = FreeReasoningBrain()
        self.debate_orchestrator = DebateOrchestrator(ReasoningEngine())
        self.sandbox = SandboxedTool()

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

        # Rate limiting: only on state-changing endpoints
        if path.rstrip("/") in ("/v1/decompose", "/v1/reason", "/license/bind", "/license/unlock", "/license/rotate"):
            # Use the Bearer token as the rate key (already parsed for auth);
            # fall back to "anonymous" if no auth yet
            rate_key = "anonymous"
            auth_header = environ.get("HTTP_AUTHORIZATION", "")
            parts = auth_header.split()
            if len(parts) == 2 and parts[0].lower() == "bearer":
                rate_key = parts[1][:16]  # Use token prefix as rate key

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
        protected_paths = {"/v1/decompose", "/v1/reason", "/license/bind", "/license/unlock"}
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
            elif path.rstrip("/") == "/v1/reason" and method == "POST":
                status, body = self._handle_reason(environ, rid)
            elif path.rstrip("/") == "/v1/calc" and method == "POST":
                status, body = self._handle_calc(environ, rid)
            elif path.rstrip("/") == "/v1/reason/backend" and method == "GET":
                status, body = self._handle_backend(environ, rid)
            elif path.rstrip("/") == "/v1/debate" and method == "POST":
                status, body = self._handle_debate(environ, rid)
            elif path.rstrip("/") == "/v1/sandbox/execute" and method == "POST":
                status, body = self._handle_sandbox_execute(environ, rid)
            elif path.rstrip("/") == "/license/bind" and method == "POST":
                status, body = self._handle_license_bind(environ, rid)
            elif path.rstrip("/") == "/license/unlock" and method == "POST":
                status, body = self._handle_license_unlock(environ, rid)
            elif path.rstrip("/") == "/license/rotate" and method == "POST":
                status, body = self._handle_license_rotate(environ, rid)
            elif path.rstrip("/") == "/v1/chat/completions" and method == "POST":
                status, body = self._handle_openai_completions(environ, rid)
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
        model = body.get("model", "phi4mini")

        compressed, saved_tokens = compress_issue_v2(raw_issue)

        # Handle "auto" provider by detecting best available backend
        if provider == "auto":
            detected = {"provider": "local", "local_available": False}
            try:
                req = urllib.request.Request(
                    f"{self.router.local_url}/v1/models",
                    headers={"Content-Type": "application/json"},
                    method="GET",
                )
                with urllib.request.urlopen(req, timeout=3) as resp:
                    if resp.status == 200:
                        detected = {"provider": "local", "local_available": True}
            except Exception:
                pass
            
            provider = detected.get("provider", "local")
            if provider == "local":
                model = detected.get("model", model)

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

    def _handle_reason(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        """POST /v1/reason — Fable + Astra + Neon mixture reasoning pass.

        Body: {"issue": "...", "effort": "none|low|medium|high|xhigh|max",
               "model": "...", "cloud_api_key": "...",
               "provider": "auto|local|nvidia|...",
               "tools": [{"name": "...", "description": "...", "parameters": {...}}, ...],
               "token_budget_total": 1048576,   # Neon unified token pool
               "planner_mode": false}           # Neon Antigravity planner-executor
        Returns thinking blocks + final answer, effort-controlled, with Neon
        token budget, prefix cache hits, IPI events, lean savings, decode hops.
        Auth: Bearer access token required (same as /v1/decompose).
        """
        import json as _json
        import os as _os

        data = self._read_body(environ)
        body = _json.loads(data.decode("utf-8")) if data else {}

        issue = str(body.get("issue", "")) or str(body.get("message", ""))
        if not issue:
            return "400 Bad Request", _json.dumps({"error": "issue required"}).encode("utf-8")

        effort = body.get("effort", "none")
        mode = body.get("mode", "single_pass")
        model = body.get("model") or _os.getenv("HERMES_SUPERBRAIN_MODEL") or None
        cloud_api_key = body.get("cloud_api_key") or _os.getenv("CLOUD_API_KEY", "")
        provider = body.get("provider") or "auto"
        tools = body.get("tools") or None
        token_budget_total = body.get("token_budget_total") or NEON_TOKEN_POOL
        if provider != "local" and provider != "auto" and not model:
            model = {
                "nvidia": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "openai": "gpt-4o-mini",
                "deepseek": "deepseek-chat",
                "xai": "grok-3",
                "mistral": "mistral-large-latest",
                "anthropic": "claude-3-5-sonnet-latest",
                "gemini": "gemini-2.0-flash",
                "cohere": "command-r-plus",
                "generic": "gpt-4o-mini",
            }.get(provider, "gpt-4o-mini")

        try:
            # effort is scoped strictly to mode="explain"; force "none" otherwise
            reason_kwargs = dict(
                issue=issue,
                model=model,
                cloud_api_key=cloud_api_key,
                provider=provider,
                tools=tools,
                token_budget_total=token_budget_total,
                mode=mode,
            )
            if mode == "explain":
                reason_kwargs["effort"] = effort
            else:
                reason_kwargs["effort"] = "none"
            result = self.reasoning.reason(**reason_kwargs)
        except Exception as exc:  # fail closed
            logger.error("reasoning engine failed", extra={"request_id": rid, "error": str(exc)})
            return "500 Internal Server Error", _json.dumps({"error": "reasoning_error", "message": str(exc)}).encode("utf-8")

        CLOUD_API_CALLS.inc(provider=result.provider, result="ok")
        return "200 OK", _json.dumps({
            "issue": result.issue,
            "effort": result.effort,
            "thinking": result.thinking,
            "answer": result.answer,
            "reasoning_tokens": result.reasoning_tokens,
            "gates": result.gates,
            "model": result.model,
            "provider": result.provider,
            "signature": result.signature,
            "tool_calls": result.tool_calls,
            "tool_results": result.tool_results,
            "latent_passes_total": result.latent_passes_total,
            "rlvr_scores": result.rlvr_scores,
            "token_budget": result.token_budget,
            "prefix_cache_hits": result.prefix_cache_hits,
            "ipi_events": result.ipi_events,
            "lean_savings": result.lean_savings,
            "decode_hops": result.decode_hops,
        }).encode("utf-8")

    def _handle_calc(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        """POST /v1/calc — Run a fiber tool directly, no model (instant, exact).

        Body: {"tool": "link_loss_budget", "args": {"length_km": 12, "wavelength_nm": 1550, ...}}
        Returns: {"ok": true, "result": ...} or {"ok": false, "error": ...}
        """
        import json as _json
        data = self._read_body(environ)
        body = _json.loads(data.decode("utf-8")) if data else {}
        tool_name = body.get("tool", "")
        args = body.get("args", {})
        if not tool_name:
            status = "400 Bad Request"
            body_out = _json.dumps({"error": "missing 'tool' parameter"}).encode("utf-8")
        else:
            result = call_tool(tool_name, args)
            status = "200 OK"
            body_out = _json.dumps(result).encode("utf-8")
        headers = [("Content-Type", "application/json")]
        return status, body_out

    def _handle_backend(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        """GET /v1/reason/backend — auto-detect which AI backend is available.

        Returns:
          {\"provider\": \"local\"|\"cloud\"|\"offline\", \"local_available\": bool,
           \"cloud_available\": bool, \"recommended\": \"local\"|\"nvidia\"|...|offline,
           \"local_url\": \"...\", \"model\": \"...\" or null,
           \"cloud_provider\": \"nvidia\"|... or null}

        Hermes calls this to decide which AI to run the reasoning engine on.
        Local LM Studio is preferred; cloud via CLOUD_API_KEY is the fallback;
        offline trace is last resort.
        """
        import json as _json

        detected = self.reasoning.detect_backend()
        return "200 OK", _json.dumps(detected).encode("utf-8")

    def _handle_debate(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        """POST /v1/debate — Multi-agent debate with consensus synthesis.

        Body: {"issue": "...", "effort": "high", "n_agents": 3,
               "provider": "auto|local|nvidia|...", "model": "...",
               "cloud_api_key": "..."}

        Runs N FreeReasoningBrain agents with different perspectives,
        cross-verifies, and synthesizes a consensus answer.
        """
        import json as _json
        import os as _os

        data = self._read_body(environ)
        body = _json.loads(data.decode("utf-8")) if data else {}

        issue = str(body.get("issue", "")) or str(body.get("message", ""))
        if not issue:
            return "400 Bad Request", _json.dumps({"error": "issue required"}).encode("utf-8")

        effort = body.get("effort", "none")
        mode = body.get("mode", "single_pass")
        n_agents = int(body.get("n_agents", 3))
        model = body.get("model") or _os.getenv("HERMES_SUPERBRAIN_MODEL") or None
        cloud_api_key = body.get("cloud_api_key") or _os.getenv("CLOUD_API_KEY", "")
        provider = body.get("provider") or "auto"

        try:
            debate_result = self.debate_orchestrator.debate(
                issue=issue,
                effort=effort,
                mode=mode,
                provider=provider,
                model=model,
                cloud_api_key=cloud_api_key,
            )
        except Exception as exc:
            logger.error("debate failed", extra={"request_id": rid, "error": str(exc)})
            return "500 Internal Server Error", _json.dumps({"error": "debate_error", "message": str(exc)}).encode("utf-8")

        # Format agent results for JSON output
        agent_results_out = []
        for a in debate_result.get("agent_results", []):
            r = a.get("result")
            agent_results_out.append({
                "agent_id": a["agent_id"],
                "perspective": a["perspective"],
                "rlvr_avg": a["rlvr_avg"],
                "answer": r.answer if r else None,
                "gates": r.gates if r else [],
                "reasoning_tokens": r.reasoning_tokens if r else 0,
                "error": a.get("error"),
            })

        return "200 OK", _json.dumps({
            "issue": issue,
            "effort": effort,
            "consensus_answer": debate_result["consensus_answer"],
            "consensus_score": debate_result["consensus_score"],
            "debate_rounds": debate_result["debate_rounds"],
            "winner_agent": debate_result["winner_agent"],
            "winner_rlvr": debate_result["winner_rlvr"],
            "agent_results": agent_results_out,
        }).encode("utf-8")

    def _handle_sandbox_execute(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        """POST /v1/sandbox/execute — Run Python code in the sandbox.

        Body: {"code": "print(2+2)", "timeout": 30}

        Safe code execution for tool-use loops. No network, no subprocess,
        allowlisted stdlib only.
        """
        import json as _json

        data = self._read_body(environ)
        body = _json.loads(data.decode("utf-8")) if data else {}

        code = body.get("code", "")
        if not code:
            return "400 Bad Request", _json.dumps({"error": "code required"}).encode("utf-8")

        timeout = int(body.get("timeout", 30))

        try:
            result = self.sandbox.execute(code)
        except Exception as exc:
            logger.error("sandbox execution failed", extra={"request_id": rid, "error": str(exc)})
            return "500 Internal Server Error", _json.dumps({"error": "sandbox_error", "message": str(exc)}).encode("utf-8")

        return "200 OK", _json.dumps({
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
            "timed_out": result.timed_out,
            "files_created": result.files_created,
        }).encode("utf-8")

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

    def _handle_openai_completions(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        """OpenAI-compatible chat/completions endpoint.

        Accepts OpenAI format:
          {"model": "...", "messages": [...], "max_tokens": ..., "temperature": ...}
        Auth: Authorization: Bearer <superbrain access token>
        Cloud key: extracted from Bearer token or CLOUD_API_KEY env var

        Returns OpenAI-compatible response:
          {"id": "...", "object": "chat.completion", "created": ..., "model": "...",
           "choices": [{"index": 0, "message": {"role": "assistant", "content": "..."}}],
           "usage": {"prompt_tokens": ..., "completion_tokens": ..., "total_tokens": ...}}
        """
        import json as _json
        import os as _os
        import time as _time
        import uuid as _uuid

        data = self._read_body(environ)
        body = _json.loads(data.decode("utf-8")) if data else {}

        # Extract cloud API key from Authorization header (superbrain token)
        # or from CLOUD_API_KEY env var
        cloud_key = _os.getenv("CLOUD_API_KEY", "")
        auth_header = environ.get("HTTP_AUTHORIZATION", "")
        parts = auth_header.split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            # Could be a superbrain access token; extract the subject (api key hash)
            # For cloud calls, we need the actual cloud API key
            # Check if it looks like a raw API key (not a JWT)
            token_val = parts[1]
            if token_val.startswith("eyJ"):  # JWT
                # Validate the superbrain token
                token_payload = validate_token(token_val)
                if not token_payload:
                    return "401 Unauthorized", _json.dumps({"error": "invalid or expired token"}).encode("utf-8")
                # The sub is the api_key_hash, not the raw key
                # For cloud calls, fall back to CLOUD_API_KEY env var
                cloud_key = _os.getenv("CLOUD_API_KEY", "")
            else:
                # Raw API key - use it directly as cloud key
                cloud_key = token_val

        if not cloud_key:
            return "400 Bad Request", _json.dumps({"error": "cloud_api_key required (set CLOUD_API_KEY env or pass Bearer token)"}).encode("utf-8")

        model = body.get("model", "gpt-3.5-turbo")
        messages = body.get("messages", [{"role": "user", "content": ""}])
        max_tokens = body.get("max_tokens", 500)
        temperature = body.get("temperature", 0.7)

        # Extract the user message content
        user_content = ""
        for msg in messages:
            if msg.get("role") == "user":
                user_content = msg.get("content", "")
                break

        # Determine provider from model name or default to openai
        provider = body.get("provider", "openai")

        # Apply compression
        compressed, saved_tokens = compress_issue_v2(user_content)

        try:
            result = _call_cloud_api(provider, model, compressed, cloud_key, {
                "max_tokens": max_tokens,
                "temperature": temperature,
            })
            CLOUD_API_CALLS.inc(provider=provider, result="ok")
            TOKEN_SAVINGS.inc(saved_tokens, provider=provider)
        except Exception as exc:
            CLOUD_API_CALLS.inc(provider=provider, result="error")
            logger.error("OpenAI-compatible call failed", extra={"request_id": rid, "provider": provider, "error": str(exc)})
            return "502 Bad Gateway", _json.dumps({"error": "cloud_api_error", "message": str(exc)}).encode("utf-8")

        # Extract assistant response from provider result
        assistant_content = ""
        if provider == "openai":
            choices = result.get("choices", [])
            if choices:
                assistant_content = choices[0].get("message", {}).get("content") or ""
        elif provider == "anthropic":
            content = result.get("content", [])
            if content:
                assistant_content = content[0].get("text", "")
        elif provider in ("deepseek", "nvidia", "xai", "mistral", "generic"):
            choices = result.get("choices", [])
            if choices:
                assistant_content = choices[0].get("message", {}).get("content") or ""
        elif provider == "gemini":
            candidates = result.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    assistant_content = parts[0].get("text", "")
        elif provider == "cohere":
            assistant_content = result.get("text", "")

        # Build OpenAI-compatible response
        response = {
            "id": f"chatcmpl-{_uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(_time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": assistant_content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(compressed) // 4,
                "completion_tokens": len(assistant_content) // 4,
                "total_tokens": (len(compressed) + len(assistant_content)) // 4,
            },
        }

        return "200 OK", _json.dumps(response).encode("utf-8")

    def _handle_auth_token(self, environ: dict[str, Any], rid: str) -> tuple[str, bytes]:
        """Issue access + refresh token from an API key.

        Body: {"api_key": "...", "never_expire": false}
        Returns: {"access_token": "...", "refresh_token": "...", "expires_in": 900, "token_type": "Bearer"}
        When never_expire=true: access_token has no exp field (lifetime), refresh_token is 1 year.
        """
        import json as _json
        import os as _os

        data = self._read_body(environ)
        body = _json.loads(data.decode("utf-8")) if data else {}
        api_key = body.get("api_key", "")
        never_expire = body.get("never_expire", False)

        if not api_key:
            return "400 Bad Request", _json.dumps({"error": "api_key required"}).encode("utf-8")

        key_hash = hash_api_key(api_key)
        access = issue_access_token(key_hash, never_expire=never_expire)
        refresh = issue_refresh_token(key_hash, ttl_seconds=31536000 if never_expire else 604800)
        expires_in = 0 if never_expire else 900
        return "200 OK", _json.dumps({
            "access_token": access,
            "refresh_token": refresh,
            "expires_in": expires_in,
            "token_type": "Bearer",
            "never_expire": never_expire,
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
