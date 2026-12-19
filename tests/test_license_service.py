# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for P3.3 Paid tier — license service.

Uses a temp HOME dir so the license DB lives in a temp location.
Pure-Python — no external deps (cryptography optional).
"""
from __future__ import annotations

import os
import tempfile
import time
from unittest.mock import patch

import pytest

import superbrain.license_service as ls


# --------------------------------------------------------------------------- fixture

@pytest.fixture
def temp_home(tmp_path, monkeypatch):
    """Redirect HOME to a temp dir so the license DB is isolated."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    # Force re-import of the module to pick up new HOME
    import importlib
    importlib.reload(ls)
    return home


# --------------------------------------------------------------------------- org / member

class TestOrganization:
    def test_create_org(self, temp_home):
        ok, info = ls.create_organization("org1", "My Org", tier="unlimited")
        assert ok is True
        assert info["org_id"] == "org1"
        assert info["tier"] == "unlimited"

    def test_create_org_duplicate(self, temp_home):
        ls.create_organization("org1", "My Org")
        ok, info = ls.create_organization("org1", "My Org")
        assert ok is False
        assert "already exists" in info["error"]

    def test_add_member(self, temp_home):
        ls.create_organization("org1", "My Org")
        ok, info = ls.add_member("org1", "user1", role="admin")
        assert ok is True
        assert info["role"] == "admin"

    def test_add_member_unknown_org(self, temp_home):
        ok, info = ls.add_member("nope", "user1")
        assert ok is False
        assert "not found" in info["error"]


# --------------------------------------------------------------------------- license key bind/unlock/rotate

class TestLicenseKey:
    def test_bind_and_validate(self, temp_home):
        ls.create_organization("org1", "My Org", tier="unlimited")
        api_key = "sk-test-12345"
        key_hash = ls.hash_api_key(api_key)
        fp = ls.MachineFingerprint.compute().to_hex()

        ok, info = ls.bind_machine(key_hash, fp, org_id="org1")
        assert ok is True, info
        assert info["success"] is True

        # Directly insert an unlocked key with known fingerprint to test validation
        conn = ls.create_license_store()
        try:
            conn.execute(
                """INSERT OR REPLACE INTO license_keys
                   (api_key_hash, tier, created_at, is_locked, machine_fingerprint, expires_at, org_id)
                   VALUES (?, 'unlimited', ?, 0, ?, NULL, 'org1')""",
                (key_hash, time.time(), ls.encrypt_field(fp)),
            )
            conn.commit()
        finally:
            conn.close()

        # validate_fingerprint compares stored (decrypted) fingerprint with expected
        assert ls.validate_fingerprint(key_hash, fp) is True
        assert ls.validate_fingerprint(key_hash, "wrong-fingerprint") is False
        assert ls.validate_fingerprint("unknown-key-hash", fp) is False

    def test_bind_free_tier_limit(self, temp_home):
        # Free tier with an org = max 1 key
        ls.create_organization("org-free", "Free Org", tier="free")
        fp = ls.MachineFingerprint.compute().to_hex()
        key_hash1 = ls.hash_api_key("key-1")
        key_hash2 = ls.hash_api_key("key-2")

        assert ls.bind_machine(key_hash1, fp, org_id="org-free")[0] is True
        assert ls.bind_machine(key_hash2, fp, org_id="org-free")[0] is False  # free tier limit

    def test_unlock_key(self, temp_home):
        fp = ls.MachineFingerprint.compute().to_hex()
        key_hash = ls.hash_api_key("sk-unlock-test")

        ls.bind_machine(key_hash, fp)
        # Now unlock
        ok, info = ls.unlock_key(key_hash)
        assert ok is True, info
        assert info["success"] is True

        # Unlock again -> not_bound
        ok, info = ls.unlock_key(key_hash)
        assert ok is False
        assert info["error"] == "not_bound"

    def test_rotate_key(self, temp_home):
        fp = ls.MachineFingerprint.compute().to_hex()
        key_hash = ls.hash_api_key("sk-rotate-test")
        ls.bind_machine(key_hash, fp)

        ok, info = ls.rotate_key(key_hash)
        assert ok is True, info
        assert "new_api_key" in info
        assert info["new_api_key"] != "sk-rotate-test"

    def test_validate_unknown_key(self, temp_home):
        assert ls.validate_fingerprint("unknown-hash", "fp") is False

    def test_tier_limits_unlimited(self, temp_home):
        ls.create_organization("org-unlimited", "Unlimited Org", tier="unlimited")
        allowed, msg = ls.check_tier_limits("org-unlimited")
        assert allowed is True
        assert msg is None

    def test_tier_limits_free(self, temp_home):
        ls.create_organization("org-free", "Free Org", tier="free")
        allowed, msg = ls.check_tier_limits("org-free")
        assert allowed is True  # no keys yet

    def test_health_check(self, temp_home):
        ok, info = ls.health_check()
        assert ok is True
        assert "license_keys_count" in info


class TestMachineFingerprint:
    def test_compute_and_hex(self):
        fp = ls.MachineFingerprint.compute()
        h = fp.to_hex()
        assert len(h) == 64  # sha256 hex
        assert fp.os_name is not None
        assert fp.arch is not None

    def test_deterministic(self):
        fp1 = ls.MachineFingerprint.compute()
        fp2 = ls.MachineFingerprint.compute()
        assert fp1.to_hex() == fp2.to_hex()


class TestHashApiKey:
    def test_deterministic(self):
        assert ls.hash_api_key("my-key") == ls.hash_api_key("my-key")

    def test_different_keys_different_hash(self):
        assert ls.hash_api_key("key-a") != ls.hash_api_key("key-b")

    def test_case_insensitive(self):
        assert ls.hash_api_key("My-Key") == ls.hash_api_key("my-key")


__all__ = []
