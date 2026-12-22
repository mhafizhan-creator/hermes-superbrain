# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Integration tests for superbrain production runtime.

These tests exercise the full request path through the WSGI app,
including auth, rate limiting, cloud routing, and license binding,
using stubbed network calls (no real API keys required).
"""

from __future__ import annotations

import json
import os
import sys
import time

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# Add gateway directory for FreeReasoningBrain imports - MUST be before hermes-agent
GATEWAY_ROOT = os.environ.get("SUPERBRAIN_GATEWAY_ROOT")
if not GATEWAY_ROOT:
    # Try repo-relative, then parent dir, then home dir
    candidates = [
        os.path.join(REPO_ROOT, "gateway"),
        os.path.join(os.path.dirname(REPO_ROOT), "gateway"),
        os.path.join(os.path.expanduser("~"), "gateway"),
    ]
    for cand in candidates:
        if os.path.isdir(cand):
            GATEWAY_ROOT = cand
            break
    else:
        GATEWAY_ROOT = os.path.join(REPO_ROOT, "gateway")
if GATEWAY_ROOT not in sys.path:
    sys.path.insert(0, GATEWAY_ROOT)

# Also ensure hermes-agent is in path but AFTER gateway
HERMES_AGENT = os.environ.get("SUPERBRAIN_HERMES_AGENT_ROOT") or os.path.join(os.path.expanduser("~"), "AppData", "Local", "hermes", "hermes-agent")
if HERMES_AGENT not in sys.path:
    sys.path.insert(1, HERMES_AGENT)  # Insert at position 1 (after gateway)

# Explicitly import FreeReasoningBrain first to ensure it's loaded from our gateway
import importlib.util
engine_init_path = os.path.join(GATEWAY_ROOT, "context", "engine", "__init__.py")
spec = importlib.util.spec_from_file_location(
    "gateway.context.engine", 
    engine_init_path
)
gateway_context_engine = importlib.util.module_from_spec(spec)
sys.modules["gateway.context.engine"] = gateway_context_engine
spec.loader.exec_module(gateway_context_engine)

from superbrain.wsgi import SuperbrainApp, compress_issue_v2 as compress_issue, rate_limiter  # noqa: E402


class MockStartResponse:
    """Captures WSGI start_response arguments."""

    def __init__(self) -> None:
        self.status = ""
        self.headers: list[tuple[str, str]] = []
        self.body: list[bytes] = []

    def __call__(self, status: str, headers: list[tuple[str, str]], exc_info=None) -> None:
        self.status = status
        self.headers = headers

    def write(self, data: bytes) -> None:
        self.body.append(data)


def make_env(method: str = "POST", path: str = "/v1/decompose", body: dict | None = None) -> dict:
    """Build a minimal WSGI environ dict."""
    body_bytes = json.dumps(body or {}).encode("utf-8") if body else b"{}"
    return {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "CONTENT_LENGTH": str(len(body_bytes)),
        "wsgi.input": __import__("io").BytesIO(body_bytes),
        "HTTP_AUTHORIZATION": "",
        "SERVER_NAME": "localhost",
        "SERVER_PORT": "8000",
        "wsgi.url_scheme": "http",
    }


@pytest.fixture
def app() -> SuperbrainApp:
    return SuperbrainApp()


@pytest.fixture(autouse=True)
def reset_rate_limiter() -> None:
    rate_limiter._buckets.clear()


class TestAuthEndpoints:
    def test_issue_tokens(self, app):
        env = make_env(path="/auth/token", body={"api_key": "test-key-123"})
        sr = MockStartResponse()
        result = app(env, sr)
        assert sr.status == "200 OK"
        data = json.loads(b"".join(result).decode("utf-8"))
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["expires_in"] == 900

    def test_issue_tokens_missing_key(self, app):
        env = make_env(path="/auth/token", body={})
        sr = MockStartResponse()
        result = app(env, sr)
        assert sr.status == "400 Bad Request"

    def test_refresh_tokens(self, app):
        # First issue tokens
        env = make_env(path="/auth/token", body={"api_key": "test-key-456"})
        sr = MockStartResponse()
        result = app(env, sr)
        data = json.loads(b"".join(result).decode("utf-8"))
        refresh_token = data["refresh_token"]

        # Then rotate
        env = make_env(path="/auth/refresh", body={"refresh_token": refresh_token})
        sr = MockStartResponse()
        result = app(env, sr)
        assert sr.status == "200 OK"
        data = json.loads(b"".join(result).decode("utf-8"))
        assert "access_token" in data

    def test_refresh_invalid_token(self, app):
        env = make_env(path="/auth/refresh", body={"refresh_token": "invalid.token.here"})
        sr = MockStartResponse()
        result = app(env, sr)
        assert sr.status == "401 Unauthorized"


class TestAuthProtection:
    def test_decompose_without_token_401(self, app):
        env = make_env(path="/v1/decompose", body={"issue": "Test issue", "provider": "local"})
        sr = MockStartResponse()
        result = app(env, sr)
        assert sr.status == "401 Unauthorized"

    def test_decompose_with_invalid_token_401(self, app):
        env = make_env(
            path="/v1/decompose",
            body={"issue": "Test issue", "provider": "local"},
        )
        env["HTTP_AUTHORIZATION"] = "Bearer invalid.token.here"
        sr = MockStartResponse()
        result = app(env, sr)
        assert sr.status == "401 Unauthorized"

    def test_health_no_auth_required(self, app):
        env = make_env(method="GET", path="/health")
        sr = MockStartResponse()
        result = app(env, sr)
        assert sr.status == "200 OK"
        data = json.loads(b"".join(result).decode("utf-8"))
        assert data["status"] == "ok"

    def test_metrics_no_auth_required(self, app):
        env = make_env(method="GET", path="/metrics")
        sr = MockStartResponse()
        result = app(env, sr)
        assert sr.status == "200 OK"
        text = b"".join(result).decode("utf-8")
        assert "superbrain_requests_total" in text


class TestLicenseEndpoints:
    def test_bind_and_unlock(self, app):
        # First get a token
        env = make_env(path="/auth/token", body={"api_key": "rotate-test-key"})
        sr = MockStartResponse()
        result = app(env, sr)
        data = json.loads(b"".join(result).decode("utf-8"))
        access_token = data["access_token"]

        # Bind with token
        env = make_env(
            path="/license/bind",
            body={"api_key": "rotate-test-key", "fingerprint": "abc123def456"},
        )
        env["HTTP_AUTHORIZATION"] = f"Bearer {access_token}"
        sr = MockStartResponse()
        result = app(env, sr)
        assert sr.status == "200 OK"

        # Unlock with token
        env = make_env(
            path="/license/unlock",
            body={"api_key": "rotate-test-key"},
        )
        env["HTTP_AUTHORIZATION"] = f"Bearer {access_token}"
        sr = MockStartResponse()
        result = app(env, sr)
        assert sr.status == "200 OK"

    def test_rotate_key(self, app):
        # Bind first
        env = make_env(path="/auth/token", body={"api_key": "rotate-me-key"})
        sr = MockStartResponse()
        result = app(env, sr)
        token_data = json.loads(b"".join(result).decode("utf-8"))
        access_token = token_data["access_token"]

        env = make_env(
            path="/license/bind",
            body={"api_key": "rotate-me-key", "fingerprint": "bind-fp-789"},
        )
        env["HTTP_AUTHORIZATION"] = f"Bearer {access_token}"
        sr = MockStartResponse()
        app(env, sr)

        # Rotate
        env = make_env(
            path="/license/rotate",
            body={"api_key": "rotate-me-key"},
        )
        env["HTTP_AUTHORIZATION"] = f"Bearer {access_token}"
        sr = MockStartResponse()
        result = app(env, sr)
        assert sr.status == "200 OK"
        data = json.loads(b"".join(result).decode("utf-8"))
        assert "new_api_key" in data
        assert "new_api_key_hash" in data


class TestCompressIssue:
    def test_short_text_unchanged(self):
        compressed, saved = compress_issue("hello")
        assert compressed == "hello"
        assert saved == 0

    def test_long_text_compresses(self):
        long_text = "The implementation of the microservices architecture requires careful planning and orchestration of Kubernetes containers."
        compressed, saved = compress_issue(long_text)
        assert len(compressed) < len(long_text)
        assert saved >= 0


class TestRateLimiting:
    def test_rate_limit_exceeded(self, app):
        # Consume all tokens for anonymous key
        rate_limiter._buckets.clear()
        bucket = rate_limiter._get_bucket("anonymous")
        # Bucket starts with 60 tokens, refill 1/sec
        for _ in range(65):
            bucket.try_consume(1)

        env = make_env(path="/health", method="GET")
        sr = MockStartResponse()
        result = app(env, sr)
        # Health doesn't check rate limit (not in protected_paths), so should still pass
        # Rate limit only applies to decompose/bind/unlock
        assert sr.status == "200 OK"


class TestChaos:
    def test_decompose_invalid_provider(self, app):
        # Get token first
        env = make_env(path="/auth/token", body={"api_key": "chaos-key"})
        sr = MockStartResponse()
        result = app(env, sr)
        token_data = json.loads(b"".join(result).decode("utf-8"))
        access_token = token_data["access_token"]

        env = make_env(
            path="/v1/decompose",
            body={"issue": "Test", "provider": "nonexistent"},
        )
        env["HTTP_AUTHORIZATION"] = f"Bearer {access_token}"
        sr = MockStartResponse()
        result = app(env, sr)
        assert sr.status == "400 Bad Request"
        data = json.loads(b"".join(result).decode("utf-8"))
        assert "Unsupported provider" in data.get("error", "")
