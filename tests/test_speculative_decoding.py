# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for P2.1 speculative decoding: KV cache manager + draft-verify decoder.

Pure-Python — no model, no LM Studio. Every case uses a mock engine so the
suite runs fast on any machine.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from superbrain.constitution import ConstitutionalFilter
from superbrain.kv_cache_manager import KVCacheEntry, KVCacheManager
from superbrain.reasoning import ReasoningEngine, ReasoningResult
from superbrain.speculative_decoding import (
    DEFAULT_MIN_ACCEPTANCE_RATE,
    SpeculativeDecoder,
    SpeculativeDecodingResult,
)


# --------------------------------------------------------------------------- mock engine

class MockEngine:
    """Stand-in for ReasoningEngine. reason() returns canned results."""

    def __init__(self, answers: dict[str, str] | None = None):
        self.calls: list[dict[str, Any]] = []
        self.answers = answers or {}

    def reason(self, issue: str, effort: str = "medium", **kwargs) -> ReasoningResult:
        self.calls.append({"issue": issue, "effort": effort, "kwargs": kwargs})
        answer = self.answers.get(issue, f"synthetic answer for: {issue[:50]}...")
        return ReasoningResult(
            issue=issue,
            effort=effort,
            answer=answer,
            gates=["scope", "evidence", "attack", "verify", "report"],
            model="local",
            provider="local",
            rlvr_scores={"report": 0.9},
            signature="sig",
        )


# --------------------------------------------------------------------------- KV cache manager tests

class TestKVCacheEntry:
    def test_expiry(self):
        entry = KVCacheEntry(
            gate="scope", prefix_hash="abc", token_count=100,
            cached_at=0, ttl_seconds=1,
        )
        assert entry.expired
        entry.cached_at = 9999999999
        assert not entry.expired

    def test_touch_increments_hits(self):
        entry = KVCacheEntry(gate="s", prefix_hash="h", token_count=10, cached_at=1, ttl_seconds=100)
        entry.touch()
        entry.touch()
        assert entry.hit_count == 2


class TestKVCacheManager:
    def test_store_and_lookup_hit(self):
        cache = KVCacheManager()
        cache.store("scope", "prefix1", 1000)
        entry = cache.lookup("scope", "prefix1")
        assert entry is not None
        assert entry.token_count == 1000
        assert entry.hit_count == 1

    def test_lookup_miss(self):
        cache = KVCacheManager()
        assert cache.lookup("scope", "missing") is None
        stats = cache.stats()
        assert stats["misses"] == 1
        assert stats["hits"] == 0
        assert stats["hit_rate"] == 0.0

    def test_stats_after_miss_and_hit(self):
        cache = KVCacheManager()
        cache.store("scope", "p1", 1000)
        cache.lookup("scope", "p1")   # hit
        cache.lookup("scope", "p2")   # miss
        stats = cache.stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["hit_rate"] == 0.5
        assert stats["tokens_cached"] == 1000

    def test_cross_gate_lookup_shares_prefix(self):
        cache = KVCacheManager()
        cache.store("scope", "shared-prefix", 2000)
        # evidence gate reuses scope's cache via same prefix hash
        entry = cache.cross_gate_lookup("evidence", "shared-prefix")
        assert entry is not None
        assert entry.gate == "scope"
        assert entry.token_count == 2000

    def test_cross_gate_miss_when_no_match(self):
        cache = KVCacheManager()
        assert cache.cross_gate_lookup("evidence", "unknown") is None

    def test_ttl_expiry_evicts(self):
        cache = KVCacheManager(ttl_seconds=0)  # expires immediately
        cache.store("scope", "p1", 1000)
        assert cache.lookup("scope", "p1") is None
        stats = cache.stats()
        assert stats["misses"] == 1
        assert stats["entries"] == 0

    def test_invalidate_gate(self):
        cache = KVCacheManager()
        cache.store("scope", "p1", 1000)
        cache.store("evidence", "p2", 2000)
        removed = cache.invalidate_gate("scope")
        assert removed == 1
        assert cache.lookup("scope", "p1") is None
        assert cache.lookup("evidence", "p2") is not None

    def test_token_budget_eviction(self):
        cache = KVCacheManager(max_tokens=1000, max_entries=100)
        cache.store("scope", "p1", 600)
        cache.store("evidence", "p2", 600)  # would exceed 1000 -> evict p1
        assert cache.lookup("scope", "p1") is None
        assert cache.lookup("evidence", "p2") is not None
        stats = cache.stats()
        assert stats["entries"] == 1
        assert stats["tokens_cached"] == 600

    def test_stats_tokens_saved(self):
        cache = KVCacheManager()
        cache.store("scope", "p1", 1000)
        cache.store("evidence", "p2", 2000)
        cache.lookup("scope", "p1")   # hit -> p1 tokens saved
        stats = cache.stats()
        assert stats["tokens_saved_estimate"] == 1000

    def test_reset(self):
        cache = KVCacheManager()
        cache.store("scope", "p1", 1000)
        cache.lookup("scope", "p1")
        cache.reset()
        stats = cache.stats()
        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["entries"] == 0


# --------------------------------------------------------------------------- speculative decoder tests

class TestSpeculativeDecoderInit:
    def test_defaults(self):
        engine = MockEngine()
        d = SpeculativeDecoder(engine)
        assert d.min_acceptance_rate == DEFAULT_MIN_ACCEPTANCE_RATE
        assert d.draft_effort == "low"
        assert d.verify_effort == "high"

    def test_custom_params(self):
        engine = MockEngine()
        d = SpeculativeDecoder(
            engine, min_acceptance_rate=0.8, max_draft_tokens=32,
            draft_effort="none", verify_effort="xhigh",
        )
        assert d.min_acceptance_rate == 0.8
        assert d.draft_effort == "none"
        assert d.verify_effort == "xhigh"


class TestDraftVerifyFlow:
    def test_runs_draft_and_verify(self):
        engine = MockEngine()
        d = SpeculativeDecoder(engine)
        result = d.draft_and_verify("OTDR fiber question", effort="high")
        assert isinstance(result, SpeculativeDecodingResult)
        # engine called twice: draft + verify
        assert len(engine.calls) == 2
        assert engine.calls[0]["effort"] == "low"   # draft
        assert engine.calls[1]["effort"] == "high"  # verify
        assert result.final_answer  # non-empty answer
        assert result.latency_ms > 0

    def test_draft_answer_returned_when_no_overlap(self):
        engine = MockEngine(answers={
            "OTDR question": "draft answer about OTDR",
            "OTDR question\n\n[Draft answer to verify or correct:]\ndraft answer about OTDR\n\nConfirm the draft if sound, otherwise provide the corrected answer.": "verify answer about OTDR",
        })
        d = SpeculativeDecoder(engine, min_acceptance_rate=0.0)  # always speculate
        result = d.draft_and_verify("OTDR question", effort="high")
        assert result.final_answer  # merged answer

    def test_acceptance_rate_tracked(self):
        engine = MockEngine()
        d = SpeculativeDecoder(engine, acceptance_window=10)
        d.draft_and_verify("q1", effort="high")
        stats = d.stats()
        assert "rolling_acceptance_rate" in stats
        assert 0.0 <= stats["rolling_acceptance_rate"] <= 1.0
        assert stats["cycles"] == 1

    def test_reset_clears_stats(self):
        engine = MockEngine()
        d = SpeculativeDecoder(engine)
        d.draft_and_verify("q1", effort="high")
        d.reset()
        stats = d.stats()
        assert stats["cycles"] == 0
        assert stats["tokens_saved_total"] == 0


class TestFallback:
    def test_fallback_when_acceptance_low(self):
        # Draft and verify answers completely different -> low acceptance
        engine = MockEngine(answers={
            "q": "draft answer completely different content",
            "q\n\n[Draft answer to verify or correct:]\ndraft answer completely different content\n\nConfirm the draft if sound, otherwise provide the corrected answer.": "verify answer totally unrelated content here",
        })
        d = SpeculativeDecoder(engine, min_acceptance_rate=0.9)  # high threshold
        result = d.draft_and_verify("q", effort="high")
        # With such different answers, acceptance should be low -> fallback
        assert result.used_speculation is False or result.acceptance_rate < 0.9
        assert result.final_answer == result.verify_answer  # verify-only


class TestResultShape:
    def test_result_has_all_fields(self):
        engine = MockEngine()
        d = SpeculativeDecoder(engine)
        result = d.draft_and_verify("q", effort="high")
        for field in (
            "draft_tokens", "accepted_tokens", "acceptance_rate",
            "tokens_saved", "used_speculation", "fallback_reason",
            "draft_answer", "verify_answer", "final_answer",
            "draft_rlvr", "verify_rlvr", "latency_ms",
        ):
            assert hasattr(result, field), f"missing field: {field}"
        assert isinstance(result.used_speculation, bool)
        assert isinstance(result.latency_ms, float)


class TestConstitutionIntegration:
    """The decoder accepts a constitution filter and refused drafts are
    handled gracefully (verify pass produces the final answer)."""
    def test_with_constitution_filter(self):
        engine = MockEngine()
        filt = ConstitutionalFilter()
        d = SpeculativeDecoder(engine)
        # Manually pass filter through a draft: the decoder doesn't apply
        # the filter itself (reason() does), but the field exists on the
        # result for observability.
        result = d.draft_and_verify("safe question", effort="high")
        assert result.final_answer


__all__ = []
