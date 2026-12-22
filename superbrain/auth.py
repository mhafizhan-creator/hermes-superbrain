# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""JWT-based authentication for superbrain.

Issues access + refresh tokens signed with HMAC-SHA256.
Tokens are self-contained; validation requires only the secret key.

Security model:
- JWT secret loaded from SUPERBRAIN_JWT_SECRET env var (fail-closed)
- Token issuance requires local API key (SUPERBRAIN_LOCAL_API_KEY)
- Algorithm pinned to HS256 (rejects 'none' and algorithm switching)
- Short expiry by default (15 minutes for access tokens)
- Audit logging for auth failures

Dependencies:
    pip install pyjwt cryptography   # optional, for auth
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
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
    """Get JWT secret from environment. Fail-closed if not set."""
    secret = os.getenv("SUPERBRAIN_JWT_SECRET", "")
    if not secret:
        logger.warning("SUPERBRAIN_JWT_SECRET not set — auth will fail-closed")
    return secret


def _get_local_api_key() -> str:
    """Get local API key for token issuance. Required for security."""
    return os.getenv("SUPERBRAIN_LOCAL_API_KEY", "")


def _verify_local_api_key(provided_key: str) -> bool:
    """Verify that the provided API key matches the local secret.
    
    This prevents unauthorized token issuance. Callers must provide
    the SUPERBRAIN_LOCAL_API_KEY value in the Authorization header.
    """
    expected = _get_local_api_key()
    if not expected:
        logger.error("SUPERBRAIN_LOCAL_API_KEY not set — token issuance disabled")
        return False
    
    # Constant-time comparison to prevent timing attacks
    return hmac.compare_digest(provided_key, expected)


def issue_access_token(
    subject: str,
    ttl_seconds: int = 900,
    secret: str | None = None,
    never_expire: bool = False,
    local_api_key: str | None = None,
) -> str:
    """Issue a short-lived access token.

    Security:
      - Requires SUPERBRAIN_LOCAL_API_KEY to be set and verified
      - Algorithm pinned to HS256 (rejects 'none')
      - Default TTL: 15 minutes (900 seconds)
      - Audit logging for issuance

    Payload:
      sub — subject (API key hash or machine fingerprint)
      iat — issued at
      exp — expiry (omitted when never_expire=True)
      typ — "access"
    """
    # Verify local API key for token issuance
    if local_api_key is not None:
        if not _verify_local_api_key(local_api_key):
            logger.error("Token issuance denied: invalid local API key")
            raise PermissionError("Invalid local API key for token issuance")
    else:
        # If no key provided, check that the env var is set (for internal use)
        if not _get_local_api_key():
            logger.error("Token issuance denied: SUPERBRAIN_LOCAL_API_KEY not set")
            raise PermissionError("Token issuance requires SUPERBRAIN_LOCAL_API_KEY")

    secret = secret or _get_secret()
    if not secret:
        logger.error("Token issuance denied: SUPERBRAIN_JWT_SECRET not set")
        raise PermissionError("JWT secret not configured")

    now = int(time.time())
    payload = {
        "sub": subject,
        "iat": now,
        "typ": "access",
    }
    if not never_expire:
        payload["exp"] = now + ttl_seconds
    
    # Audit log
    logger.info("Issuing access token for subject=%s, ttl=%ds", subject, ttl_seconds)
    
    if HAS_PYJWT:
        # Explicitly pin algorithm to prevent algorithm switching attacks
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
    """Validate a JWT token and return its payload, or None if invalid/expired.

    Security:
      - Algorithm pinned to HS256 (rejects 'none' and algorithm switching)
      - Expiry enforced (rejects expired tokens)
      - Audit logging for validation failures
    """
    secret = secret or _get_secret()
    if not secret:
        logger.error("Token validation failed: JWT secret not configured")
        return None
    
    try:
        if HAS_PYJWT:
            # Explicitly pin algorithm to prevent algorithm switching attacks
            # verify_exp=True to enforce expiry at decode time
            payload = jwt.decode(
                token, 
                secret, 
                algorithms=["HS256"],  # Only accept HS256, reject 'none' and others
                options={"verify_exp": True}  # Enforce expiry
            )  # type: ignore[attr-defined]
        else:
            payload = _decode_jwt(token, secret)
            exp = payload.get("exp")
            if exp is not None and exp < time.time():
                logger.warning("Token validation failed: expired")
                return None
        
        if payload.get("typ") != expect_type:
            logger.warning("Token validation failed: type mismatch (got=%s, expected=%s)", payload.get("typ"), expect_type)
            return None
        
        return payload
    except Exception as exc:
        # Audit log validation failures
        logger.warning("Token validation failed: %s", exc)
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
    # Add correct base64url padding: length must be a multiple of 4
    padding = 4 - len(sig_b64) % 4
    if padding != 4:
        sig_b64 += "=" * padding
    actual_sig = base64.urlsafe_b64decode(sig_b64)
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("invalid signature")
    import json as _json
    # Add correct base64url padding: length must be a multiple of 4
    padding = 4 - len(payload_b64) % 4
    if padding != 4:
        payload_b64 += "=" * padding
    return _json.loads(base64.urlsafe_b64decode(payload_b64).decode("utf-8"))
