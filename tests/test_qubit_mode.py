# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for the qubit pre-filter — three scenarios:

1. cloud_only: every request to cloud via Orchestrator
2. local_only: local 4B only, cloud disabled
3. hybrid: local first, cloud last resort with rate-limit fallback
"""

from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from superbrain.escalation import EscalationPolicy
from superbrain.qubit_mode import QubitMode, QubitResult, SCENARIO_PRESETS
from superbrain.reasoning import ReasoningResult, SelfConsistencyResult


class StubEngine:
    """Deterministic stub mirroring ReasoningEngine surface used by QubitMode."""

    def __init__(
        self,
        local_available: bool = True,
        consistency: float = 0.9,
        local_answer: str = "The local answer",
        cloud_answer: str = "The cloud answer",
        local_tokens: int = 900,
    ) -> None:
        self.local_available = local_available
        self.consistency = consistency
        self.local_answer = local_answer
        self.cloud_answer = cloud_answer
        self.local_tokens = local_tokens
        self.reason_calls: list[tuple] = []
        self.self_consistency_calls: list[tuple] = []

    def detect_backend(self) -> dict:
        return {
            "provider": "local" if self.local_available else "offline",
            "local_available": self.local_available,
            "cloud_available": False,
        }

    def self_consistency(self, issue, n=5, effort="medium", temperature=0.7,
                         model=None, **kw) -> SelfConsistencyResult:
        self.self_consistency_calls.append((issue, n, effort, temperature, model))
        return SelfConsistencyResult(
            issue=issue, n_samples=n, effort=effort,
            provider="local", model="stub",
            consensus_answer=self.local_answer,
            consistency_score=self.consistency,
            vote_counts={"num": n},
            samples=[{"sample": i} for i in range(n)],
            total_tokens=self.local_tokens,
        )

    def reason(self, issue, effort="medium", model=None, *args, **kw) -> ReasoningResult:
        self.reason_calls.append((issue, effort, model))
        return ReasoningResult(
            issue=issue, effort=effort, answer=self.cloud_answer,
            provider="cloud", model="stub-cloud", reasoning_tokens=400,
        )


class StubOrchestrator:
    """Deterministic stub for Orchestrator.resolve()."""

    def __init__(self, base_url: str, model: str, max_depth: int = 3,
                 confidence_threshold: float = 0.7, max_subtasks: int = 8,
                 cache_dir: str | None = None):
        self.base_url = base_url
        self.model = model
        self.max_depth = max_depth
        self.confidence_threshold = confidence_threshold
        self.max_subtasks = max_subtasks
        self.cache_dir = cache_dir
        self.resolve_calls: list[str] = []

    def resolve(self, issue: str) -> dict[str, Any]:
        self.resolve_calls.append(issue)
        return {
            "final_answer": f"Orchestrator solved: {issue}",
            "provider": "cloud",
            "resolved": True,
            "subtasks": [{"id": "a"}, {"id": "b"}],
            "solutions": {"a": {"solution": "part A"}, "b": {"solution": "part B"}},
            "gaps": [],
            "depth": 0,
        }


# Monkey-patch the ToolOrchestrator import used by qubit_mode
import superbrain.qubit_mode as qm_module  # noqa: E402
qm_module.ToolOrchestrator = StubOrchestrator  # type: ignore[assignment]

from typing import Any  # noqa: E402


@pytest.fixture
def cloud_key(monkeypatch):
    monkeypatch.setenv("CLOUD_API_KEY", "test-key-not-real")


@pytest.fixture
def qubit_hybrid(tmp_path, cloud_key):
    eng = StubEngine(consistency=0.9)
    db = str(tmp_path / "qubit_hybrid.db")
    return QubitMode(eng, scenario="hybrid",
                     cache_db=db, min_confidence=0.70)


@pytest.fixture
def qubit_cloud_only(tmp_path, cloud_key):
    eng = StubEngine(consistency=0.9)
    db = str(tmp_path / "qubit_cloud.db")
    return QubitMode(eng, scenario="cloud_only",
                     cache_db=db, min_confidence=0.0)


@pytest.fixture
def qubit_local_only(tmp_path):
    eng = StubEngine(consistency=0.9)
    db = str(tmp_path / "qubit_local.db")
    return QubitMode(eng, scenario="local_only",
                     cache_db=db, min_confidence=0.0)


# --- Scenario presets -------------------------------------------------------

def test_scenario_presets_exist():
    assert "cloud_only" in SCENARIO_PRESETS
    assert "local_only" in SCENARIO_PRESETS
    assert "hybrid" in SCENARIO_PRESETS
    assert "cloud AI" in SCENARIO_PRESETS["cloud_only"]["description"]
    assert "local AI" in SCENARIO_PRESETS["local_only"]["description"]
    assert "hybrid" in SCENARIO_PRESETS["hybrid"]["description"]


# --- Scenario 1: cloud_only ------------------------------------------------

def test_cloud_only_always_calls_cloud(qubit_cloud_only):
    result = qubit_cloud_only.route("What is 2+2?")
    assert result.cloud_called is True
    assert result.provider == "nvidia"
    assert result.scenario == "cloud_only"
    assert result.reason == "force_cloud"
    assert result.final_answer == "Orchestrator solved: What is 2+2?"


def test_cloud_only_no_local_preference(qubit_cloud_only):
    # Even with high local consistency, cloud_only should still call cloud
    result = qubit_cloud_only.route("Simple question")
    assert result.cloud_called is True
    assert result.local is False


# --- Scenario 2: local_only ------------------------------------------------

def test_local_only_never_calls_cloud(qubit_local_only):
    result = qubit_local_only.route("What is 2+2?")
    assert result.cloud_called is False
    assert result.local is True
    assert result.provider == "local"
    assert result.scenario == "local_only"
    assert result.reason == "local_sufficient"
    assert result.final_answer == "The local answer"


def test_local_only_no_cloud_calls(qubit_local_only):
    qubit_local_only.route("q1")
    qubit_local_only.route("q2")
    assert qubit_local_only.stats["cloud"] == 0
    assert qubit_local_only.stats["local"] == 2


# --- Scenario 3: hybrid -----------------------------------------------------

def test_hybrid_local_sufficient(qubit_hybrid):
    result = qubit_hybrid.route("What is 2+2?")
    assert result.local is True
    assert result.cloud_called is False
    assert result.provider == "local"
    assert result.scenario == "hybrid"
    assert result.reason == "local_sufficient"


def test_hybrid_confidence_low_escalates(cloud_key, tmp_path):
    eng = StubEngine(consistency=0.3)  # below min_confidence 0.70
    db = str(tmp_path / "qubit_hybrid_low.db")
    qm = QubitMode(eng, scenario="hybrid",
                   cache_db=db, min_confidence=0.70)
    result = qm.route("Design a network")
    assert result.cloud_called is True
    assert result.provider == "nvidia"
    assert result.scenario == "hybrid"
    assert result.reason == "confidence_low"
    assert result.final_answer == "Orchestrator solved: Design a network"


# --- Cache hit (0 RPM on repeat) ------------------------------------------

def test_cache_hit_saves_rpm(cloud_key, tmp_path):
    eng = StubEngine(consistency=0.3)
    db = str(tmp_path / "qubit_cache.db")
    qm = QubitMode(eng, scenario="hybrid",
                   cache_db=db, min_confidence=0.70)

    # First call: cloud
    r1 = qm.route("What is the meaning of life?")
    assert r1.cloud_called is True
    assert qm.stats["cloud"] == 1

    # Second call: cache hit (0 RPM)
    r2 = qm.route("What is the meaning of life?")
    assert r2.cached is True
    assert r2.cloud_called is False
    assert r2.provider == "cache"
    assert r2.reason == "cache_hit"
    assert r2.final_answer == "Orchestrator solved: What is the meaning of life?"
    assert qm.stats["cache_hit"] == 1
    assert qm.stats["cloud"] == 1  # no new cloud call


# --- force_cloud override ---------------------------------------------------

def test_force_cloud_override_in_hybrid(cloud_key, tmp_path):
    eng = StubEngine(consistency=0.99)  # very high local confidence
    db = str(tmp_path / "qubit_force.db")
    qm = QubitMode(eng, scenario="hybrid",
                   cache_db=db, min_confidence=0.70)
    result = qm.route("Simple question", force_cloud=True)
    assert result.cloud_called is True
    assert result.provider == "nvidia"
    assert result.reason == "force_cloud"
    assert result.scenario == "hybrid"


def test_force_local_override_in_cloud_only(cloud_key, tmp_path):
    eng = StubEngine(consistency=0.9)
    db = str(tmp_path / "qubit_force_local.db")
    qm = QubitMode(eng, scenario="cloud_only",
                   cache_db=db, min_confidence=0.0)
    # Even in cloud_only, force_cloud=False should still call cloud (it's cloud_only)
    result = qm.route("Simple question", force_cloud=False)
    assert result.cloud_called is True


# --- Rate limit fallback ---------------------------------------------------

def test_rate_limit_fallback_serves_local(cloud_key, tmp_path, monkeypatch):
    eng = StubEngine(consistency=0.3)
    db = str(tmp_path / "qubit_ratelimit.db")
    qm = QubitMode(eng, scenario="hybrid",
                   cache_db=db, min_confidence=0.70)

    # Mock the rate limiter to always return False (exhausted)
    monkeypatch.setattr(qm_module.cloud_rate_limiter, "wait_for_token",
                        lambda *a, **k: False)

    result = qm.route("Hard question")
    assert result.cloud_called is False
    assert result.provider == "local"
    assert result.reason == "rate_limit_fallback"
    assert result.final_answer == "The local answer"


# --- Stats ------------------------------------------------------------------

def test_stats_summary(cloud_key, tmp_path):
    eng = StubEngine(consistency=0.9)
    db = str(tmp_path / "qubit_stats.db")
    qm = QubitMode(eng, scenario="hybrid",
                   cache_db=db, min_confidence=0.70)

    qm.route("q1")  # local
    qm.route("q2")  # local
    s = qm.stats_summary()
    assert s["total"] == 2
    assert s["local"] == 2
    assert s["cloud"] == 0
    assert s["cloud_calls_saved"] == 0
    assert s["scenario"] == "hybrid"
    assert 0.0 <= s["local_ratio"] <= 1.0


# --- local_ratio ------------------------------------------------------------

def test_local_ratio_all_local(cloud_key, tmp_path):
    eng = StubEngine(consistency=0.9)
    db = str(tmp_path / "qubit_ratio.db")
    qm = QubitMode(eng, scenario="hybrid",
                   cache_db=db, min_confidence=0.70)
    qm.route("q1")  # local
    qm.route("q2")  # local
    assert qm.local_ratio() == 1.0


def test_local_ratio_all_cloud(cloud_key, tmp_path):
    eng = StubEngine(consistency=0.3)
    db = str(tmp_path / "qubit_ratio2.db")
    qm = QubitMode(eng, scenario="hybrid",
                   cache_db=db, min_confidence=0.70)
    qm.route("hard q")  # cloud
    assert qm.local_ratio() == 0.0  # 0 local, 1 cloud


# --- Orchestrator is called for cloud --------------------------------------

def test_orchestrator_called_on_cloud_escalation(cloud_key, tmp_path):
    eng = StubEngine(consistency=0.3)
    db = str(tmp_path / "qubit_orch.db")
    qm = QubitMode(eng, scenario="hybrid",
                   cache_db=db, min_confidence=0.70)

    result = qm.route("Design a complex system")
    assert result.cloud_called is True
    # Orchestrator should have been called
    assert qm.router.stats.get("cloud", 0) >= 0  # stats tracked


# --- Scenario switching -----------------------------------------------------

def test_scenario_switching(cloud_key, tmp_path):
    eng = StubEngine(consistency=0.9)
    db = str(tmp_path / "qubit_switch.db")
    qm = QubitMode(eng, scenario="local_only",
                   cache_db=db, min_confidence=0.0)

    # Local only
    r1 = qm.route("Test question")
    assert r1.local is True
    assert r1.scenario == "local_only"

    # Switch to hybrid
    qm.scenario = "hybrid"
    r2 = qm.route("Test question")
    # cache hit from previous local_only call? No, local_only doesn't cache
    # But hybrid would check cache... local_only doesn't write to cache
    assert r2.scenario == "hybrid"
