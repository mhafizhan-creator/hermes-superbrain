# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for self-consistency mode (P1.7)."""
from __future__ import annotations

from superbrain.reasoning import ReasoningEngine, SelfConsistencyResult


def _offline_engine() -> ReasoningEngine:
    eng = ReasoningEngine()
    eng._offline_only = True  # deterministic, no model needed
    return eng


class TestExtractVoteKey:
    def test_marker_preferred_number(self):
        key = ReasoningEngine._extract_vote_key("The total loss is 4.2 dB")
        assert key == "num:4.2"

    def test_last_number_fallback(self):
        key = ReasoningEngine._extract_vote_key("First 7, then 3, leaving 5")
        assert key == "num:5.0"

    def test_answer_marker_wins_over_last_number(self):
        # marker regex finds "answer: 42" even if other numbers follow
        key = ReasoningEngine._extract_vote_key("Answer: 42, though we checked 43 also")
        assert key == "num:42.0"

    def test_string_normalization(self):
        a = ReasoningEngine._extract_vote_key("  The Fiber  IS   SINGLE-MODE  ")
        b = ReasoningEngine._extract_vote_key("the fiber is single-mode")
        assert a == b
        assert a.startswith("str:")

    def test_empty_answer(self):
        key = ReasoningEngine._extract_vote_key("")
        assert key == "str:"


class TestSelfConsistencyOffline:
    def test_unanimous_vote_deterministic(self):
        """Offline mode is deterministic — all N samples must agree."""
        eng = _offline_engine()
        r = eng.self_consistency("What is 2+2?", n=3, effort="none", provider="offline")
        assert isinstance(r, SelfConsistencyResult)
        assert r.n_samples == 3
        assert r.consistency_score == 1.0
        assert len(r.samples) == 3
        assert r.total_tokens > 0
        # All samples share one vote key
        keys = {s["vote_key"] for s in r.samples}
        assert len(keys) == 1

    def test_consensus_answer_present(self):
        eng = _offline_engine()
        r = eng.self_consistency("Explain splice loss", n=2, effort="low", provider="offline")
        assert r.consensus_answer
        assert r.provider == "offline"

    def test_empty_issue(self):
        eng = _offline_engine()
        r = eng.self_consistency("", n=5, provider="offline")
        assert r.n_samples == 0
        assert r.consensus_answer == ""
        assert r.consistency_score == 0.0

    def test_vote_counts_structure(self):
        eng = _offline_engine()
        r = eng.self_consistency("test issue", n=2, effort="none", provider="offline")
        assert isinstance(r.vote_counts, dict)
        total_votes = sum(r.vote_counts.values())
        assert total_votes == 2

    def test_n_clamped_to_at_least_one(self):
        eng = _offline_engine()
        r = eng.self_consistency("test", n=0, effort="none", provider="offline")
        assert len(r.samples) == 1


class TestSelfConsistencyVoting:
    def test_majority_vote_with_mixed_answers(self):
        """Simulate voting logic with mixed numeric answers."""
        eng = _offline_engine()
        # Verify vote key extraction groups different phrasings of same number
        k1 = ReasoningEngine._extract_vote_key("The answer is 5 apples")
        k2 = ReasoningEngine._extract_vote_key("5 apples remain")
        k3 = ReasoningEngine._extract_vote_key("The answer is 8 apples")
        assert k1 == k2  # same number → same vote
        assert k1 != k3  # different number → different vote

    def test_string_answers_vote_separately(self):
        k1 = ReasoningEngine._extract_vote_key("UPC connector")
        k2 = ReasoningEngine._extract_vote_key("APC connector")
        assert k1 != k2
