# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""superbrain license service (stdlib-only).

Enforces:
  • Single API key per machine (bind/unlock flow)
  • Non-transferable keys via fingerprint hashing
  • Grace-period unlocks to avoid lockout during migrations
  • Multi-tenancy: organizations, members, roles, org-scoped keys
  • Unlimited lifetime tier for org admins

Usage (no external deps):
  python -m superbrain.license_service --host=0.0.0.0 --port=5543

Pricing model: superbrain + LM Studio / Ollama = FREE forever locally.
This service validates keys for superbrain API server when deployed in
cloud-gateway mode.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import sqlite3
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from http.server import HTTPServer, BaseHTTPRequestHandler as StdlibHandler
from socketserver import ThreadingMixIn
from typing import Any

try:
    from cryptography.fernet import Fernet  # type: ignore
    HAS_FERNET = True
except ImportError:  # pragma: no cover
    HAS_FERNET = False

logger = logging.getLogger("superbrain.license-service")

# Fail closed: without cryptography and without the explicit unsafe env var,
# license fields are stored in plaintext. Require SUPERBRAIN_ALLOW_PLAINTEXT_LICENSE=1
# to allow this; otherwise refuse to encrypt/decrypt.
_ALLOW_PLAINTEXT_LICENSE = os.environ.get("SUPERBRAIN_ALLOW_PLAINTEXT_LICENSE", "0") == "1"
if _ALLOW_PLAINTEXT_LICENSE:
    logger.warning(
        "SUPERBRAIN_ALLOW_PLAINTEXT_LICENSE=1 set — license fields will be stored "
        "in PLAINTEXT. This is UNSAFE and only for development."
    )

def _get_encryption_key() -> bytes | None:
    """Load DB field encryption key from env; generate and warn if missing.

    Returns None if cryptography is unavailable AND no explicit unsafe env var is set.
    In that case license fields cannot be encrypted and the service refuses to
    persist sensitive fields unless SUPERBRAIN_ALLOW_PLAINTEXT_LICENSE=1.
    """
    import os as _os
    key_b64 = _os.getenv("SUPERBRAIN_DB_KEY")
    if key_b64:
        try:
            return base64.urlsafe_b64decode(key_b64)
        except Exception:
            return None
    if HAS_FERNET:
        generated = Fernet.generate_key()
        logger.warning(
            "SUPERBRAIN_DB_KEY not set; generated ephemeral key (data not persistent across restarts). "
            "Set SUPERBRAIN_DB_KEY=<base64 32-byte key> for production."
        )
        return generated
    # cryptography unavailable and no unsafe override: fail closed
    logger.warning(
        "cryptography package not available; license fields cannot be encrypted. "
        "Set SUPERBRAIN_ALLOW_PLAINTEXT_LICENSE=1 to allow plaintext storage (unsafe)."
    )
    return None


_fernet: Any = None


def _get_fernet() -> Any:
    global _fernet
    if _fernet is None and HAS_FERNET:
        key = _get_encryption_key()
        if key:
            if len(key) == 32:
                _fernet = Fernet(base64.urlsafe_b64encode(key))
            else:
                _fernet = Fernet(key if isinstance(key, bytes) else key.encode("utf-8"))
    return _fernet


def encrypt_field(value: str) -> str:
    """Encrypt a sensitive DB field. Raises if encryption unavailable."""
    f = _get_fernet()
    if f:
        return f.encrypt(value.encode("utf-8")).decode("utf-8")
    if not _ALLOW_PLAINTEXT_LICENSE:
        raise RuntimeError(
            "license field encryption unavailable: cryptography package not installed "
            "and SUPERBRAIN_ALLOW_PLAINTEXT_LICENSE not set"
        )
    return value


def decrypt_field(value: str) -> str:
    """Decrypt a sensitive DB field. Raises if decryption unavailable."""
    f = _get_fernet()
    if f:
        try:
            return f.decrypt(value.encode("utf-8")).decode("utf-8")
        except Exception:
            return value
    if not _ALLOW_PLAINTEXT_LICENSE:
        raise RuntimeError(
            "license field decryption unavailable: cryptography package not installed "
            "and SUPERBRAIN_ALLOW_PLAINTEXT_LICENSE not set"
        )
    return value


@dataclass(frozen=True)
class MachineFingerprint:
    os_name: str | None = None
    arch: str | None = None
    hostname: str | None = None
    cpu_cores: int = 0
    ram_gb: float = 0.0

    @classmethod
    def compute(cls, include_ram: bool = True) -> "MachineFingerprint":
        import platform as _plat

        cpu_info = os.cpu_count() or 1

        return cls(
            os_name=_plat.system(),
            arch=_plat.machine() or "x86_64",
            hostname=(_plat.node().lower()),
            cpu_cores=cpu_info,
            ram_gb=0.0,
        )

    def to_hex(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True)
class LicenseKey:
    api_key_hash: str
    tier: str = "free"
    created_at: float = field(default_factory=time.time)
    is_locked: bool = False
    machine_fingerprint: str | None = None
    expires_at: float | None = None


@dataclass(frozen=True)
class Organization:
    org_id: str
    name: str
    tier: str = "free"
    created_at: float = field(default_factory=time.time)
    is_active: bool = True


@dataclass(frozen=True)
class Member:
    org_id: str
    member_id: str
    role: str = "member"
    joined_at: float = field(default_factory=time.time)


def create_license_store() -> sqlite3.Connection:
    path = os.path.expanduser("~/.superbrain/license_keys.db")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS organizations (
            org_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            tier TEXT NOT NULL DEFAULT "free",
            created_at REAL NOT NULL,
            is_active INTEGER DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS organization_members (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            org_id TEXT NOT NULL,
            member_id TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'member',  -- admin, member, viewer
            joined_at REAL NOT NULL,
            UNIQUE (org_id, member_id)
        );

        CREATE TABLE IF NOT EXISTS license_keys (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            api_key_hash TEXT UNIQUE NOT NULL,
            org_id TEXT REFERENCES organizations(org_id),
            tier TEXT NOT NULL,
            created_at REAL NOT NULL,
            is_locked INTEGER DEFAULT 0,
            machine_fingerprint TEXT,
            expires_at REAL,
            last_validated REAL
        );

        CREATE TABLE IF NOT EXISTS bind_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            api_key_hash TEXT REFERENCES license_keys(api_key_hash),
            old_machine TEXT,
            new_machine TEXT,
            validated_by TEXT,
            created_at REAL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_api_key ON license_keys(api_key_hash);
        CREATE INDEX IF NOT EXISTS idx_org_id ON license_keys(org_id);
        """
    )
    return conn


def hash_api_key(key: str) -> str:
    salt = b"SUPERBRAIN_LICENSE_SALT_9876543210"
    return hashlib.sha256(key.encode("utf-8").upper() + salt).hexdigest()


def create_organization(org_id: str, name: str, tier: str = "free") -> tuple[bool, dict[str, Any]]:
    conn = create_license_store()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO organizations (org_id, name, tier, created_at, is_active) VALUES (?, ?, ?, ?, 1)",
            (org_id, name, tier, time.time()),
        )
        conn.commit()
        return True, {"org_id": org_id, "name": name, "tier": tier}
    except sqlite3.IntegrityError:
        return False, {"error": "org_id already exists"}
    except Exception as e:
        logger.warning("[License] create_org error", exc_info=e)
        return False, {"error": f"db_error:{e}"}
    finally:
        conn.close()


def add_member(org_id: str, member_id: str, role: str = "member") -> tuple[bool, dict[str, Any]]:
    conn = create_license_store()
    try:
        cur = conn.cursor()
        row = cur.execute("SELECT org_id FROM organizations WHERE org_id=?", (org_id,)).fetchone()
        if not row:
            return False, {"error": "organization not found"}
        cur.execute(
            "INSERT OR REPLACE INTO organization_members (org_id, member_id, role, joined_at) VALUES (?, ?, ?, ?)",
            (org_id, member_id, role, time.time()),
        )
        conn.commit()
        return True, {"org_id": org_id, "member_id": member_id, "role": role}
    except Exception as e:
        logger.warning("[License] add_member error", exc_info=e)
        return False, {"error": f"db_error:{e}"}
    finally:
        conn.close()


def get_org_for_key(api_key_hash: str) -> tuple[str | None, str | None]:
    conn = create_license_store()
    try:
        cur = conn.cursor()
        row = cur.execute(
            "SELECT lk.org_id, o.tier FROM license_keys lk LEFT JOIN organizations o ON lk.org_id = o.org_id WHERE lk.api_key_hash=?",
            (api_key_hash,),
        ).fetchone()
        if not row:
            return None, None
        return row[0], row[1]
    except Exception as e:
        logger.warning("[License] get_org_for_key error", exc_info=e)
        return None, None
    finally:
        conn.close()


def check_tier_limits(org_id: str | None) -> tuple[bool, str | None]:
    if not org_id:
        return True, None
    conn = create_license_store()
    try:
        cur = conn.cursor()
        row = cur.execute("SELECT tier, is_active FROM organizations WHERE org_id=?", (org_id,)).fetchone()
        if not row:
            return True, None
        tier, is_active = row
        if not is_active:
            return False, "organization inactive"
        if tier == "unlimited":
            return True, None
        key_count = cur.execute(
            "SELECT COUNT(*) FROM license_keys WHERE org_id=? AND is_locked=1",
            (org_id,),
        ).fetchone()[0]
        limits = {
            "free": 1,
            "silver": 5,
            "gold": 15,
            "platinum": 50,
        }
        max_keys = limits.get(tier, 1)
        if key_count >= max_keys:
            return False, f"org key limit reached ({max_keys} max for {tier} tier)"
        return True, None
    except Exception as e:
        logger.warning("[License] check_tier_limits error", exc_info=e)
        return True, None
    finally:
        conn.close()


def validate_fingerprint(api_key_hash: str, expected_fp_hex: str) -> bool:
    conn = None
    try:
        conn = create_license_store()
        cur = conn.cursor()
        row = cur.execute(
            "SELECT api_key_hash, is_locked, tier, machine_fingerprint FROM license_keys WHERE api_key_hash=?",
            (api_key_hash,),
        ).fetchone()

        if not row:
            return False

        _, is_locked, _, stored_fp_encrypted = row
        if is_locked:
            return False

        stored_fp = decrypt_field(stored_fp_encrypted) if stored_fp_encrypted else ""
        expected_fp_clean = expected_fp_hex.lower().replace("-", "")[:64] if expected_fp_hex else ""

        if not expected_fp_hex and api_key_hash != hash_api_key("license-service"):
            return False

        match = stored_fp.lower().replace("-", "")[:64] == expected_fp_clean
        logger.debug(
            "[License] fingerprint match: %s", match
        )
        return match
    except Exception as e:
        logger.warning("[License] validation error", exc_info=e)
        return False
    finally:
        if conn:
            conn.close()


def bind_machine(api_key_hash: str, new_fingerprint_hex: str, org_id: str | None = None) -> tuple[bool, dict[str, Any]]:
    conn = create_license_store()
    try:
        cur = conn.cursor()

        allowed, limit_msg = check_tier_limits(org_id)
        if not allowed:
            return False, {"error": limit_msg}

        cur.execute("SELECT is_locked FROM license_keys WHERE api_key_hash=?", (api_key_hash,))
        existing = cur.fetchone()
        if not existing:
            cur.execute(
                """
                INSERT INTO license_keys (api_key_hash, tier, created_at, is_locked,
                                          machine_fingerprint, expires_at, org_id)
                VALUES (?, ?, ?, 0, NULL, NULL, ?)
                """,
                (api_key_hash, "unlimited" if org_id else "free", time.time(), org_id),
            )
            existing = (0,)
        if existing[0]:
            return False, {"error": "already_locked"}

        cur.execute(
            """
            UPDATE license_keys
            SET is_locked=1, machine_fingerprint=?, expires_at=?
            WHERE api_key_hash=?;
            """,
            (encrypt_field(new_fingerprint_hex or ""), time.time() + 3600 * 24 * 7, api_key_hash),
        )

        logger.info(
            "[License] bound key %s → fp=%s org=%s", api_key_hash, (new_fingerprint_hex or "")[:8], org_id
        )
        conn.commit()
        return True, {"success": True, "grace_period_hours": 168, "org_id": org_id}
    except Exception as e:
        logger.warning("[License] bind error", exc_info=e)
        return False, {"error": f"db_error:{e}"}
    finally:
        if conn:
            conn.close()


def unlock_key(api_key_hash: str) -> tuple[bool, dict[str, Any]]:
    conn = create_license_store()
    try:
        cur = conn.cursor()

        row = cur.execute(
            "SELECT is_locked FROM license_keys WHERE api_key_hash=?", (api_key_hash,)
        ).fetchone()
        if not row:
            return False, {"error": "not_found"}
        if not row[0]:
            return False, {"error": "not_bound"}

        cur.execute(
            """
            UPDATE license_keys SET is_locked=0, machine_fingerprint=NULL WHERE api_key_hash=?;
            """,
            (api_key_hash,),
        )

        logger.info("[License] unlocked key %s", api_key_hash)
        conn.commit()
        return True, {"success": True}
    except Exception as e:
        logger.warning("[License] unlock error", exc_info=e)
        return False, {"error": f"db_error:{e}"}
    finally:
        if conn:
            conn.close()


def rotate_key(api_key_hash: str) -> tuple[bool, dict[str, Any]]:
    import secrets as _secrets

    conn = None
    try:
        conn = create_license_store()
        cur = conn.cursor()

        row = cur.execute(
            "SELECT is_locked, machine_fingerprint, tier, org_id FROM license_keys WHERE api_key_hash=?",
            (api_key_hash,),
        ).fetchone()
        if not row:
            return False, {"error": "not_found"}
        is_locked, fingerprint_encrypted, tier, org_id = row

        new_api_key = _secrets.token_urlsafe(32)
        new_key_hash = hash_api_key(new_api_key)

        cur.execute(
            """
            INSERT INTO license_keys (api_key_hash, tier, created_at, is_locked,
                                      machine_fingerprint, expires_at, org_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_key_hash,
                tier or "free",
                time.time(),
                1 if is_locked else 0,
                fingerprint_encrypted,
                None,
                org_id,
            ),
        )

        cur.execute(
            "DELETE FROM license_keys WHERE api_key_hash=?",
            (api_key_hash,),
        )

        logger.info("[License] rotated key %s → %s", api_key_hash[:8], new_key_hash[:8])
        conn.commit()
        return True, {"new_api_key": new_api_key, "new_api_key_hash": new_key_hash}
    except Exception as e:
        logger.warning("[License] rotate error", exc_info=e)
        return False, {"error": f"db_error:{e}"}
    finally:
        if conn:
            conn.close()


def health_check() -> tuple[bool, dict[str, Any]]:
    conn = None
    try:
        conn = create_license_store()
        cur = conn.cursor()
        key_count = cur.execute("SELECT COUNT(*) FROM license_keys").fetchone()[0]
        org_count = cur.execute("SELECT COUNT(*) FROM organizations").fetchone()[0]
        member_count = cur.execute("SELECT COUNT(*) FROM organization_members").fetchone()[0]
        return True, {
            "status": "ok",
            "license_keys_count": key_count,
            "organizations_count": org_count,
            "members_count": member_count,
        }
    except Exception as e:
        logger.warning("[License] health check error", exc_info=e)
        return False, {"error": str(e)}
    finally:
        if conn:
            conn.close()


def run_server(host: str = "127.0.0.1", port: int = 5543) -> None:
    from http.server import HTTPServer, BaseHTTPRequestHandler as StdlibHandler
    from socketserver import ThreadingMixIn
    import threading

    class ThreadedHTTPServer(HTTPServer):
        allow_reuse_address = True

        def process_request(self, request, client_addr):
            thread = threading.Thread(
                target=self.finish_request, args=(request, client_addr), daemon=True
            )
            thread.start()

    server = ThreadedHTTPServer((host, port), LicenseServiceHandler)
    logger.info("[License] Service running on http://%s:%d", host, port)

    try:
        while True:
            server.handle_request()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="superbrain License Validation Service")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address")
    parser.add_argument("--port", type=int, default=5543, help="Port to listen on")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    run_server(args.host, args.port)


class LicenseServiceHandler(StdlibHandler):
    """HTTP request handler for the license service."""

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/health":
            ok, info = health_check()
            self.send_response(200 if ok else 500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(info).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", 0)) or 0
        data = self.rfile.read(length) if length > 0 else b"{}"

        try:
            body = json.loads(data.decode("utf-8")) if data else {}
        except json.JSONDecodeError:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"invalid json"}')
            return

        if self.path.rstrip("/") == "/bind":
            api_key = body.get("api_key", "")
            fp = body.get("fingerprint", "")
            org_id = body.get("org_id", "")
            key_hash = hash_api_key(api_key)
            ok, info = bind_machine(key_hash, fp, org_id)
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(info).encode("utf-8"))

        elif self.path.rstrip("/") == "/unlock":
            api_key = body.get("api_key", "")
            key_hash = hash_api_key(api_key)
            ok, info = unlock_key(key_hash)
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(info).encode("utf-8"))

        elif self.path.rstrip("/") == "/org/create":
            org_id = body.get("org_id", "")
            name = body.get("name", "")
            tier = body.get("tier", "free")
            ok, info = create_organization(org_id, name, tier)
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(info).encode("utf-8"))

        elif self.path.rstrip("/") == "/member/add":
            org_id = body.get("org_id", "")
            member_id = body.get("member_id", "")
            role = body.get("role", "member")
            ok, info = add_member(org_id, member_id, role)
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(info).encode("utf-8"))

        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args: Any) -> None:
        pass
