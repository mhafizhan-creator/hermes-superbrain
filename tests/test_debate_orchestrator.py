# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for the 5-agent debate orchestrator with adversarial critic (P2.2).

Uses a mock ReasoningEngine so no LM Studio / model is needed. Every case is
synthetic and deterministic — fast, runs on any machine.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from superbrain.debate_orchestrator import (
    AGENT_PERSPECTIVES,
    CRITIC_INDEX,
    DebateOrchestrator,
)
from superbrain.reasoning import ReasoningResult


class FakeReason:
    """Stand-in for ReasoningEngine. Exposes .reason(issue, effort, **kwargs)
    so the orchestrator can call it like the real engine. Returns canned
    answers keyed by issue text so the orchestrator's logic is deterministic."""

    def __init__(self, answers: dict[str, str] | None = None, default_answer: str | None = None):
        self.calls: list[dict[str, Any]] = []
        self.answers = answers or {}
        self.default_answer = default_answer

    def reason(self, issue: str, effort: str = "medium", **kwargs) -> ReasoningResult:
        self.calls.append({"issue": issue, "effort": effort, "kwargs": kwargs})
        # Find the best matching canned answer
        answer = self.answers.get(issue, self.default_answer)
        if answer is None:
            # Default: echo a short answer
            answer = f"Synthetic answer for: {issue[:60]}..."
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


class TestPerspectives:
    def test_five_perspectives(self):
        assert len(AGENT_PERSPECTIVES) == 5

    def test_last_is_critic(self):
        assert "adversarial critic" in AGENT_PERSPECTIVES[CRITIC_INDEX].lower()
        assert CRITIC_INDEX == 4

    def test_critic_index_constant(self):
        assert CRITIC_INDEX == len(AGENT_PERSPECTIVES) - 1


class TestInit:
    def test_default_n_agents(self):
        o = DebateOrchestrator(MagicMock())
        assert o.n_agents == 3

    def test_n_agents_capped_at_five(self):
        o = DebateOrchestrator(MagicMock(), n_agents=9)
        assert o.n_agents == 5

    def test_n_agents_one(self):
        o = DebateOrchestrator(MagicMock(), n_agents=1)
        assert o.n_agents == 1


class TestDebateThreeAgentsNoCritic:
    def test_three_agents_no_critic_run(self):
        fake = FakeReason()
        o = DebateOrchestrator(fake, n_agents=3)
        result = o.debate("Why are OTDR traces non-linear?", effort="high")

        assert result["debate_rounds"] >= 1
        assert result["winner_agent"] in ("agent-1", "agent-2", "agent-3")
        assert "consensus_answer" in result
        assert result["consensus_score"] is not None
        # No critic agent when n_agents=3
        critic = [a for a in result["agent_results"] if a.get("is_critic")]
        assert critic == []
        assert fake.calls  # engine was actually called

    def test_different_perspectives(self):
        fake = FakeReason()
        o = DebateOrchestrator(fake, n_agents=3)
        o.debate("test issue", effort="medium")
        perspectives = [c["issue"] for c in fake.calls]
        assert len(perspectives) == 3
        # Each call includes a different perspective marker
        assert all("[Agent perspective:" in p for p in perspectives)


class TestDebateFiveAgentsWithCritic:
    def test_five_agents_includes_critic(self):
        fake = FakeReason()
        o = DebateOrchestrator(fake, n_agents=5)
        result = o.debate("Design a fiber network", effort="high")

        agents = result["agent_results"]
        critic = [a for a in agents if a.get("is_critic")]
        assert len(critic) == 1
        assert critic[0]["agent_id"] == "agent-5"
        assert "critic_findings" in result

    def test_critic_receives_winner_answer(self):
        fake = FakeReason()
        o = DebateOrchestrator(fake, n_agents=5)
        result = o.debate("OTDR splice design", effort="high")

        critic_calls = [
            c for c in fake.calls if "Adversarial critic" in c["issue"]
        ]
        assert len(critic_calls) >= 1
        # At least one critic call should contain the winner's answer
        assert any("Candidate answer" in c["issue"] for c in critic_calls)

    def test_critic_findings_populated(self):
        fake = FakeReason()
        o = DebateOrchestrator(fake, n_agents=5)
        result = o.debate("fiber network design", effort="high")
        assert result["critic_findings"] is not None
        assert isinstance(result["critic_findings"], str)

    def test_critic_flaw_detection_triggers_round2(self):
        # Critic answer contains flaw signals -> round 2 should trigger
        def critic_aware(issue: str, effort: str = "medium", **kwargs):
            if "Adversarial critic" in issue:
                return ReasoningResult(
                    issue=issue,
                    effort=effort,
                    answer=(
                        "This answer has a serious flaw: it assumes the fiber "
                        "is single-mode when it is actually multi-mode. Major "
                        "error and missing edge case."
                    ),
                    gates=["report"], model="local", provider="local",
                    rlvr_scores={"report": 0.4}, signature="s",
                )
            return ReasoningResult(
                issue=issue, effort=effort, answer="ok answer",
                gates=["report"], model="local", provider="local",
                rlvr_scores={"report": 0.9}, signature="s",
            )

        fake = FakeReason()
        fake.reason = critic_aware
        o = DebateOrchestrator(fake, n_agents=5)
        result = o.debate("some issue", effort="high")

        # Critic found flaws + effort=high -> round 2 should have run
        assert result["debate_rounds"] == 2
        assert result["critic_findings"] is not None
        assert "flaw" in result["critic_findings"].lower()


class TestFailClosed:
    def test_all_agents_fail(self):
        fake = FakeReason()
        fake.reason = MagicMock(side_effect=Exception("boom"))
        o = DebateOrchestrator(fake, n_agents=3)
        result = o.debate("x", effort="medium")
        assert result["consensus_score"] == 0.0
        assert result["error"] == "all_agents_failed"
        assert result["winner_agent"] is None

    def test_critic_failure_does_not_crash(self):
        fake = FakeReason()
        # First call ok, critic call fails
        call_count = {"n": 0}

        def flaky(issue, effort="medium", **kwargs):
            call_count["n"] += 1
            if call_count["n"] > 4:  # critic is the 5th call
                raise Exception("critic down")
            return ReasoningResult(
                issue=issue, effort=effort, answer="ok answer",
                gates=["report"], model="local", provider="local",
                rlvr_scores={"report": 0.8}, signature="s",
            )

        fake.reason = flaky
        o = DebateOrchestrator(fake, n_agents=5)
        result = o.debate("x", effort="high")
        # Should still produce a consensus without the critic
        assert result["consensus_answer"]
        critic = [a for a in result["agent_results"] if a.get("is_critic")]
        assert len(critic) == 1
        assert critic[0]["result"] is None


class TestConsensusScore:
    def test_identical_answers_score_one(self):
        fake = FakeReason(default_answer="The consensus answer is 42.")
        o = DebateOrchestrator(fake, n_agents=3)
        # All answers identical -> consensus 1.0
        result = o.debate("same answer issue", effort="medium")
        assert result["consensus_score"] == 1.0


__all__ = []
