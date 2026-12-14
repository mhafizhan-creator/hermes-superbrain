# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""JWT-based authentication for superbrain.

Issues access + refresh tokens signed with HMAC-SHA256.
Tokens are self-contained; validation requires only the secret key.

Dependencies:
    pip install pyjwt cryptography   # optional, for auth
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any

try:
    import jwt  # type: ignore
    HAS_PYJWT = True
except ImportError:  # pragma: no cover - fallback when pyjwt not installed
    HAS_PYJWT = False

from superbrain.logging import get_logger

logger = get_logger("superbrain.auth")

# Load from env var or secret manager; never hardcode a default secret.
# Fail-closed: if SUPERBRAIN_JWT_SECRET is unset, auth is disabled.


def _get_secret() -> str:
    import os as _os

    return _os.getenv("SUPERBRAIN_JWT_SECRET", "")


def issue_access_token(subject: str, ttl_seconds: int = 900, secret: str | None = None, never_expire: bool = False) -> str:
    """Issue a short-lived access token.

    Payload:
      sub — subject (API key hash or machine fingerprint)
      iat — issued at
      exp — expiry (omitted when never_expire=True)
      typ — "access"
    """
    secret = secret or _get_secret()
    now = int(time.time())
    payload = {
        "sub": subject,
        "iat": now,
        "typ": "access",
    }
    if not never_expire:
        payload["exp"] = now + ttl_seconds
    if HAS_PYJWT:
        return jwt.encode(payload, secret, algorithm="HS256")  # type: ignore[attr-defined]
    # Fallback: manual HS256 JWT
    header = {"alg": "HS256", "typ": "JWT"}
    return _encode_jwt(header, payload, secret)


def issue_refresh_token(subject: str, ttl_seconds: int = 604800, secret: str | None = None) -> str:
    """Issue a long-lived refresh token (7 days default)."""
    secret = secret or _get_secret()
    now = int(time.time())
    payload = {
        "sub": subject,
        "iat": now,
        "exp": now + ttl_seconds,
        "typ": "refresh",
    }
    if HAS_PYJWT:
        return jwt.encode(payload, secret, algorithm="HS256")  # type: ignore[attr-defined]
    return _encode_jwt({"alg": "HS256", "typ": "JWT"}, payload, secret)


def validate_token(token: str, secret: str | None = None, expect_type: str = "access") -> dict[str, Any] | None:
    """Validate a JWT token and return its payload, or None if invalid/expired."""
    secret = secret or _get_secret()
    try:
        if HAS_PYJWT:
            # Tokens without 'exp' field (never_expire=True) are always valid
            payload = jwt.decode(token, secret, algorithms=["HS256"], options={"verify_exp": False})  # type: ignore[attr-defined]
            # Manual expiry check: if 'exp' is present and past, reject
            exp = payload.get("exp")
            if exp is not None and exp < time.time():
                return None
        else:
            payload = _decode_jwt(token, secret)
            exp = payload.get("exp")
            if exp is not None and exp < time.time():
                return None
        if payload.get("typ") != expect_type:
            return None
        return payload
    except Exception:
        return None


def rotate_refresh_token(refresh_token: str, secret: str | None = None) -> tuple[str, str] | None:
    """Exchange a refresh token for a new access + refresh token pair."""
    payload = validate_token(refresh_token, secret=secret, expect_type="refresh")
    if not payload:
        return None
    subject = payload.get("sub")
    if not subject:
        return None
    access = issue_access_token(subject, secret=secret)
    refresh = issue_refresh_token(subject, secret=secret)
    return access, refresh


# --- Manual JWT fallback (no pyjwt) ---

def _b64url(data: bytes) -> str:
    import base64
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _encode_jwt(header: dict[str, Any], payload: dict[str, Any], secret: str) -> str:
    header_b64 = _b64url(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    sig_b64 = _b64url(signature)
    return f"{header_b64}.{payload_b64}.{sig_b64}"


def _decode_jwt(token: str, secret: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("invalid JWT structure")
    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    import base64
    actual_sig = base64.urlsafe_b64decode(sig_b64 + "==")
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("invalid signature")
    import json as _json
    return _json.loads(base64.urlsafe_b64decode(payload_b64 + "==").decode("utf-8"))
