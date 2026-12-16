# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for the escalation router (P1.8). Uses a stub engine — no model needed."""
from __future__ import annotations

import pytest

from superbrain.escalation import (
    EscalationDecision,
    EscalationPolicy,
    EscalationRouter,
    EscalatedResult,
)
from superbrain.reasoning import ReasoningResult, SelfConsistencyResult


class StubEngine:
    """Deterministic stub mirroring the ReasoningEngine surface the router uses."""

    def __init__(
        self,
        local_available: bool = True,
        consistency: float = 1.0,
        local_answer: str = "The answer is 5",
        cloud_answer: str = "Cloud says 5",
        local_tokens: int = 900,
    ) -> None:
        self.local_available = local_available
        self.consistency = consistency
        self.local_answer = local_answer
        self.cloud_answer = cloud_answer
        self.local_tokens = local_tokens
        self.reason_calls: list[tuple] = []

    def detect_backend(self) -> dict:
        return {
            "provider": "local" if self.local_available else "offline",
            "local_available": self.local_available,
            "cloud_available": False,
        }

    def self_consistency(self, issue, n=5, effort="medium", temperature=0.7, model=None, **kw) -> SelfConsistencyResult:
        return SelfConsistencyResult(
            issue=issue, n_samples=n, effort=effort,
            provider="local", model="stub",
            consensus_answer=self.local_answer,
            consistency_score=self.consistency,
            vote_counts={"num:5.0": n},
            samples=[{"sample": i + 1} for i in range(n)],
            total_tokens=self.local_tokens,
        )

    def reason(self, issue, effort="medium", model=None, *args, **kw) -> ReasoningResult:
        self.reason_calls.append((issue, effort, model, args, kw))
        return ReasoningResult(
            issue=issue, effort=effort, answer=self.cloud_answer,
            provider="cloud", model="stub-cloud", reasoning_tokens=400,
        )


@pytest.fixture
def cloud_key(monkeypatch):
    monkeypatch.setenv("CLOUD_API_KEY", "test-key-not-real")


@pytest.fixture
def no_cloud_key(monkeypatch):
    monkeypatch.delenv("CLOUD_API_KEY", raising=False)


class TestAvailability:
    def test_cloud_available_with_key(self, cloud_key):
        r = EscalationRouter(StubEngine())
        assert r.cloud_available()

    def test_cloud_unavailable_without_key(self, no_cloud_key):
        r = EscalationRouter(StubEngine())
        assert not r.cloud_available()

    def test_local_available(self):
        r = EscalationRouter(StubEngine(local_available=True))
        assert r.local_available()
        r2 = EscalationRouter(StubEngine(local_available=False))
        assert not r2.local_available()


class TestShouldEscalate:
    def test_no_cloud_key_blocks(self, no_cloud_key):
        r = EscalationRouter(StubEngine(), EscalationPolicy())
        d = r.should_escalate("simple question", 1.0)
        assert not d.escalated
        assert d.reason == "cloud_unavailable"

    def test_kill_switch(self, cloud_key):
        r = EscalationRouter(StubEngine(), EscalationPolicy(allow_cloud=False))
        d = r.should_escalate("design something", 0.1)
        assert not d.escalated
        assert d.reason == "cloud_unavailable"

    def test_hard_task_keyword(self, cloud_key):
        r = EscalationRouter(StubEngine(), EscalationPolicy())
        d = r.should_escalate("Design a fault-tolerant network", 1.0)
        assert d.escalated
        assert d.reason == "hard_task"

    def test_consistency_low(self, cloud_key):
        r = EscalationRouter(StubEngine(), EscalationPolicy(min_consistency=0.6))
        d = r.should_escalate("simple arithmetic", 0.3)
        assert d.escalated
        assert d.reason == "consistency_low"

    def test_consistency_sufficient(self, cloud_key):
        r = EscalationRouter(StubEngine(), EscalationPolicy(min_consistency=0.6))
        d = r.should_escalate("simple arithmetic", 0.9)
        assert not d.escalated
        assert d.reason == "local_sufficient"

    def test_verifier_failure_escalates(self, cloud_key):
        r = EscalationRouter(StubEngine(), EscalationPolicy(hard_task_keywords=()))

        class FailVerifier:
            def check(self, task, answer):
                class R:
                    passed = False
                return R()

        d = r.should_escalate("compute loss", 1.0, answer="garbage", verifier=FailVerifier(), task={"expected": 5})
        assert d.escalated
        assert d.reason == "verify_failed"

    def test_verifier_pass_no_escalate(self, cloud_key):
        r = EscalationRouter(StubEngine(), EscalationPolicy(hard_task_keywords=()))

        class PassVerifier:
            def check(self, task, answer):
                class R:
                    passed = True
                return R()

        d = r.should_escalate("compute loss", 1.0, answer="5", verifier=PassVerifier(), task={"expected": 5})
        assert not d.escalated

    def test_verifier_callable_form(self, cloud_key):
        r = EscalationRouter(StubEngine(), EscalationPolicy(hard_task_keywords=()))
        d = r.should_escalate("q", 1.0, answer="bad", verifier=lambda issue, answer: False)
        assert d.escalated
        assert d.reason == "verify_failed"

    def test_verifier_error_fails_open(self, cloud_key):
        r = EscalationRouter(StubEngine(), EscalationPolicy(hard_task_keywords=()))

        class BoomVerifier:
            def check(self, task, answer):
                raise RuntimeError("verifier bug")

        d = r.should_escalate("q", 1.0, answer="x", verifier=BoomVerifier())
        assert not d.escalated  # router bugs must not force escalation

    def test_cost_cap_blocks_escalation(self, cloud_key):
        r = EscalationRouter(StubEngine(), EscalationPolicy(
            hard_task_keywords=(), cloud_provider="openai", cost_cap_usd=0.000001,
        ))
        # 900 tokens / 3 samples = 300 est tokens; openai ~$0.005/1K -> ~$0.0015 > cap
        d = r.should_escalate("simple", 0.1, est_tokens=300)
        assert not d.escalated
        assert d.reason == "cost_cap_exceeded"


class TestRoute:
    def test_local_sufficient_no_escalation(self, cloud_key):
        eng = StubEngine(consistency=0.9)
        r = EscalationRouter(eng, EscalationPolicy(hard_task_keywords=()))
        result = r.route("What is 2+2?", n_samples=3)
        assert isinstance(result, EscalatedResult)
        assert not result.escalated
        assert result.final_answer == "The answer is 5"
        assert result.final_provider == "local"
        assert result.estimated_cost_usd == 0.0
        assert r.stats["local"] == 1
        assert r.stats["cloud"] == 0

    def test_hard_task_escalates_to_cloud(self, cloud_key):
        eng = StubEngine(consistency=0.9)
        r = EscalationRouter(eng, EscalationPolicy())
        result = r.route("Design a 12km FTTH network", n_samples=3)
        assert result.escalated
        assert result.reason == "hard_task"
        assert result.final_answer == "Cloud says 5"
        assert result.final_provider == "cloud"
        assert result.cloud_result is not None
        assert len(eng.reason_calls) == 1
        assert r.stats["escalations"] == 1
        assert r.stats["cloud"] == 1

    def test_low_consistency_escalates(self, cloud_key):
        eng = StubEngine(consistency=0.2)
        r = EscalationRouter(eng, EscalationPolicy(hard_task_keywords=()))
        result = r.route("ambiguous question", n_samples=3)
        assert result.escalated
        assert result.reason == "consistency_low"

    def test_local_unavailable_escalates(self, cloud_key):
        eng = StubEngine(local_available=False, consistency=1.0)
        r = EscalationRouter(eng, EscalationPolicy(hard_task_keywords=()))
        result = r.route("simple question", n_samples=3)
        assert result.escalated
        assert result.reason == "local_unavailable"

    def test_local_unavailable_no_cloud_stays_local(self, no_cloud_key):
        eng = StubEngine(local_available=False, consistency=1.0)
        r = EscalationRouter(eng, EscalationPolicy())
        result = r.route("simple question", n_samples=3)
        assert not result.escalated
        assert result.final_provider == "local"

    def test_session_cost_cap(self, cloud_key):
        # Low consistency forces escalation attempt; session cap blocks it
        eng = StubEngine(consistency=0.2)
        policy = EscalationPolicy(
            hard_task_keywords=(), cloud_provider="openai", session_cost_cap_usd=0.000001,
        )
        r = EscalationRouter(eng, policy)
        result = r.route("ambiguous question", n_samples=3)
        # est cost exceeds session cap -> blocked, stays local
        assert not result.escalated
        assert result.reason == "cost_cap_exceeded"
        assert r.stats["cloud"] == 0

    def test_no_cloud_key_never_escalates(self, no_cloud_key):
        eng = StubEngine(consistency=0.1)
        r = EscalationRouter(eng, EscalationPolicy())
        result = r.route("Design something hard", n_samples=3)
        assert not result.escalated
        assert result.final_provider == "local"


class TestMeasurement:
    def test_local_ratio(self, cloud_key):
        eng = StubEngine(consistency=0.9)
        r = EscalationRouter(eng, EscalationPolicy(hard_task_keywords=("design",)))
        r.route("q1", n_samples=2)   # local
        r.route("q2", n_samples=2)   # local
        r.route("Design q3", n_samples=2)  # cloud (hard task)
        assert r.local_ratio() == pytest.approx(2 / 3)

    def test_stats_reasons_tracked(self, cloud_key):
        eng = StubEngine(consistency=0.9)
        r = EscalationRouter(eng, EscalationPolicy())
        r.route("Design q", n_samples=2)
        assert r.stats["reasons"].get("hard_task") == 1

    def test_reset_stats(self, cloud_key):
        eng = StubEngine(consistency=0.9)
        r = EscalationRouter(eng, EscalationPolicy())
        r.route("q", n_samples=2)
        r.reset_stats()
        assert r.stats["total"] == 0
        assert r.local_ratio() == 0.0

    def test_cost_accumulates(self, cloud_key):
        eng = StubEngine(consistency=0.9)
        # default keywords include "design" -> escalations accumulate cost
        policy = EscalationPolicy(cloud_provider="openai")
        r = EscalationRouter(eng, policy)
        r.route("Design a", n_samples=3)
        first = r.stats["cost_usd"]
        assert first > 0
        r.route("Design b", n_samples=3)
        assert r.stats["cost_usd"] > first


class TestEstimateCost:
    def test_nvidia_free(self):
        r = EscalationRouter(StubEngine(), EscalationPolicy())
        assert r.estimate_cost(10_000, "nvidia") == 0.0

    def test_openai_estimate(self):
        r = EscalationRouter(StubEngine(), EscalationPolicy())
        cost = r.estimate_cost(1000, "openai")
        assert 0.004 <= cost <= 0.006

    def test_unknown_provider_uses_default(self):
        r = EscalationRouter(StubEngine(), EscalationPolicy(default_cost_per_1k=0.01))
        assert r.estimate_cost(1000, "mystery") == pytest.approx(0.01)

    def test_negative_tokens_clamped(self):
        r = EscalationRouter(StubEngine(), EscalationPolicy())
        assert r.estimate_cost(-500, "openai") == 0.0
