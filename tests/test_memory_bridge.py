# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for the BigBrain Paid memory bridge (P1.10).

Uses a temp SQLite DB with the plugin's schema contract (entries + FTS5 +
triggers) — no gateway, no real BigBrain DB needed.
"""
from __future__ import annotations

import json
import sqlite3

import pytest

from superbrain.memory_bridge import COLLECTION, MemoryBridge

# Schema mirror of plugins/bigbrain_paid/__init__.py _SCHEMA (subset we need)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT UNIQUE NOT NULL,
    target TEXT NOT NULL CHECK(target IN ('memory','user')),
    content TEXT NOT NULL,
    content_encrypted TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_accessed REAL NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    ttl_seconds INTEGER NOT NULL DEFAULT 0,
    expires_at REAL NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0,
    collection TEXT NOT NULL DEFAULT '',
    scope TEXT NOT NULL DEFAULT 'session',
    embedding BLOB NOT NULL DEFAULT ''
);
CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(content, tags);
CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
    INSERT INTO entries_fts(rowid, content, tags) VALUES (new.id, new.content, new.tags);
END;
CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
    DELETE FROM entries_fts WHERE rowid = old.id;
END;
"""


@pytest.fixture
def db_path(tmp_path):
    p = str(tmp_path / "bigbrain_paid.db")
    conn = sqlite3.connect(p)
    conn.executescript(_SCHEMA)
    conn.commit()
    conn.close()
    return p


@pytest.fixture
def bridge(db_path):
    return MemoryBridge(db_path=db_path)


def _result(answer="The answer is 5", gates=("scope", "report"), scores=None):
    return {
        "answer": answer,
        "gates": list(gates),
        "rlvr_scores": scores or {"scope": 0.9, "report": 0.95},
        "reasoning_tokens": 100,
        "latent_passes_total": 4,
        "prefix_cache_hits": 0,
        "lean_savings": 10,
        "decode_hops": 1,
        "ipi_events": [],
        "signature": "sig123",
    }


class TestInit:
    def test_enabled_with_db(self, bridge):
        assert bridge.enabled

    def test_disabled_without_db(self, tmp_path):
        b = MemoryBridge(db_path=str(tmp_path / "missing.db"))
        assert not b.enabled
        assert b.save_trace("q", "medium", _result(), "local", "m", 0.9) is None
        assert b.search_traces("q") == []
        assert b.semantic_search("q") == []
        assert b.inject_memory("q", "prior") == "prior"

    def test_scope_defaults(self, db_path):
        b = MemoryBridge(db_path=db_path, scope="bogus", target="bogus")
        assert b.scope == "global"
        assert b.target == "memory"


_V1_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT UNIQUE NOT NULL,
    target TEXT NOT NULL CHECK(target IN ('memory','user')),
    content TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_accessed REAL NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    ttl_seconds INTEGER NOT NULL DEFAULT 0,
    expires_at REAL NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0,
    collection TEXT NOT NULL DEFAULT '',
    scope TEXT NOT NULL DEFAULT 'session',
    embedding BLOB NOT NULL DEFAULT ''
);
"""


class TestLegacySchema:
    """The live DB may predate the plugin's content_encrypted column."""

    @pytest.fixture
    def v1_bridge(self, tmp_path):
        p = str(tmp_path / "v1.db")
        conn = sqlite3.connect(p)
        conn.executescript(_V1_SCHEMA)
        conn.commit()
        conn.close()
        return MemoryBridge(db_path=p)

    def test_save_works_without_encrypted_column(self, v1_bridge):
        key = v1_bridge.save_trace("legacy schema trace", "low", _result(), "local", "m", rlvr_score=0.9)
        assert key is not None
        assert v1_bridge.search_traces("legacy schema trace")

    def test_no_content_encrypted_column(self, v1_bridge):
        v1_bridge.save_trace("q", "low", _result(), "local", "m", rlvr_score=0.9)
        conn = sqlite3.connect(v1_bridge.db_path)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(entries)")}
        conn.close()
        assert "content_encrypted" not in cols


class TestSaveTrace:
    def test_save_returns_key(self, bridge):
        key = bridge.save_trace("What is 2+2?", "medium", _result(), "local", "qwen", rlvr_score=0.9)
        assert key is not None
        assert key.startswith("trace:")

    def test_low_rlvr_rejected(self, bridge):
        assert bridge.save_trace("q", "low", _result(), "local", "m", rlvr_score=0.5) is None
        assert bridge.search_traces("q") == []

    def test_no_score_saves(self, bridge):
        assert bridge.save_trace("q", "low", _result(), "local", "m", rlvr_score=None) is not None

    def test_row_shape_matches_plugin_contract(self, bridge, db_path):
        bridge.save_trace("fiber loss question", "high", _result(), "local", "qwen", rlvr_score=0.9)
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM entries WHERE collection=?", (COLLECTION,)).fetchone()
        conn.close()
        assert row is not None
        assert row["pinned"] == 1          # never evicted by reaper
        assert row["scope"] == "global"    # cross-session
        assert row["ttl_seconds"] == 0     # never expires
        assert row["source"] == "reasoning_trace"
        entry = json.loads(row["content"])
        assert entry["issue"] == "fiber loss question"
        assert entry["effort"] == "high"
        assert entry["provider"] == "local"
        assert entry["model"] == "qwen"

    def test_answer_truncated(self, bridge, db_path):
        long_answer = "x" * 5000
        bridge.save_trace("q", "low", _result(answer=long_answer), "local", "m", rlvr_score=0.9)
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT content FROM entries WHERE collection=?", (COLLECTION,)).fetchone()
        conn.close()
        entry = json.loads(row["content"])
        assert len(entry["answer"]) == 2000

    def test_dedup_same_content(self, bridge, db_path):
        k1 = bridge.save_trace("q", "low", _result(), "local", "m", rlvr_score=0.9)
        k2 = bridge.save_trace("q", "low", _result(), "local", "m", rlvr_score=0.9)
        assert k1 == k2
        conn = sqlite3.connect(db_path)
        n = conn.execute("SELECT COUNT(*) FROM entries WHERE collection=?", (COLLECTION,)).fetchone()[0]
        conn.close()
        assert n == 1  # INSERT OR REPLACE, no duplicates


class TestSearch:
    def test_fts_search_finds_trace(self, bridge):
        bridge.save_trace("OTDR dead zone at fiber launch", "medium", _result(answer="Dead zone causes..."), "local", "m", rlvr_score=0.9)
        bridge.save_trace("GPON split ratio design", "medium", _result(answer="Split ratio..."), "local", "m", rlvr_score=0.9)
        results = bridge.search_traces("OTDR dead zone")
        assert len(results) == 1
        assert results[0]["issue"] == "OTDR dead zone at fiber launch"

    def test_search_ignores_other_collections(self, bridge, db_path):
        # A non-trace row with matching text must not be returned
        conn = sqlite3.connect(db_path)
        conn.execute(
            """INSERT INTO entries (key, target, content, created_at, updated_at, last_accessed)
               VALUES ('other', 'memory', 'OTDR dead zone discussion', 1, 1, 1)"""
        )
        conn.commit()
        conn.close()
        bridge.save_trace("OTDR dead zone", "low", _result(), "local", "m", rlvr_score=0.9)
        results = bridge.search_traces("OTDR dead zone")
        assert all("issue" in r for r in results)  # only bridge traces
        assert len(results) == 1

    def test_search_no_tokens(self, bridge):
        assert bridge.search_traces("?? !!") == []

    def test_semantic_ranks_similar_first(self, bridge):
        bridge.save_trace("fiber attenuation at splice points", "medium", _result(answer="splice loss physics"), "local", "m", rlvr_score=0.9)
        bridge.save_trace("microwave link planning fresnel", "medium", _result(answer="fresnel zone"), "local", "m", rlvr_score=0.9)
        results = bridge.semantic_search("fiber attenuation splice")
        assert results
        assert "fiber" in results[0]["issue"].lower()


class TestInjectMemory:
    def test_inject_prepends_block(self, bridge):
        bridge.save_trace("OTDR non-linearity", "high", _result(answer="Raman scattering..."), "local", "m", rlvr_score=0.9, verified=True)
        out = bridge.inject_memory("OTDR non-linearity explanation", "PRIOR CONTEXT")
        assert "Cross-Session Reasoning Memory" in out
        assert "OTDR" in out
        assert out.endswith("PRIOR CONTEXT")

    def test_inject_empty_returns_prior(self, bridge):
        assert bridge.inject_memory("nothing similar here", "PRIOR") == "PRIOR"

    def test_inject_no_match(self, bridge):
        bridge.save_trace("quantum chromodynamics", "low", _result(), "local", "m", rlvr_score=0.9)
        assert bridge.inject_memory("fiber splice loss") == ""

    def test_inject_unverified_not_injected(self, bridge):
        # Unverified traces (default) must NOT be injected
        bridge.save_trace("OTDR non-linearity", "high", _result(answer="Raman scattering..."), "local", "m", rlvr_score=0.9, verified=False)
        out = bridge.inject_memory("OTDR non-linearity explanation", "PRIOR CONTEXT")
        assert out == "PRIOR CONTEXT"  # no memory block injected
        assert "Cross-Session Reasoning Memory" not in out
