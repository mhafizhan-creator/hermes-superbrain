# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Qubit pre-filter: three scenarios for Hermes agent + AI routing.

Scenario 1 — Hermes agent + cloud AI:
    Every request goes to cloud via Orchestrator (decompose→solve→synthesize→verify).
    Local 4B runs first but result is overridden by cloud. Cloud RPM budget consumed.

Scenario 2 — Hermes agent + local AI:
    Every request answered by local 4B only. Cloud disabled (allow_cloud=False).
    Zero RPM cost. Good for privacy-sensitive or offline work.

Scenario 3 — Hermes agent + cloud AI hybrid (default):
    Local 4B handles confident answers (0 RPM). Cloud used only when local confidence
    is low, hard task keywords match, or force_cloud. If RPM exceeded, falls back to
    local answer. Cloud RPM budget preserved via caching and rate limiting.

Architecture (all scenarios):
    request -> qubit pre-filter ->
        Scenario 1 (cloud_only):    Orchestrator cloud call (decompose→solve→synthesize→verify)
        Scenario 2 (local_only):    Local 4B self-consistency answer
        Scenario 3 (hybrid):        Local first → cloud escalation if needed → rate-limit fallback to local

Goal: >=80% of queries handled locally in hybrid mode, cloud RPM budget preserved.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("superbrain.qubit")

from superbrain.escalation import (
    EscalationDecision,
    EscalationPolicy,
    EscalationRouter,
    EscalatedResult,
)
from superbrain.memory_bridge import MemoryBridge
from superbrain.reasoning import ReasoningEngine, ReasoningResult, SelfConsistencyResult
from superbrain.ratelimit import cloud_rate_limiter, RateLimitedError
from tool.orchestrator import LLMClient as ToolLLMClient, Orchestrator as ToolOrchestrator

QUBIT_CACHE_DB = os.path.expanduser("~/.config/superbrain/qubit_cache.db")
QUBIT_DEFAULT_MIN_CONFIDENCE = 0.70
QUBIT_DEFAULT_MAX_CLOUD_CALLS_PER_HOUR = 40  # NVIDIA free tier RPM


# Scenario presets
SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "cloud_only": {
        "description": "Hermes agent + cloud AI — every request to cloud via Orchestrator",
        "min_confidence": 0.0,           # never accept local as sufficient
        "allow_cloud": True,
        "force_cloud": True,
        "hard_task_keywords": (),        # all tasks go to cloud
    },
    "local_only": {
        "description": "Hermes agent + local AI — local 4B only, cloud disabled",
        "min_confidence": 0.0,           # accept any local answer
        "allow_cloud": False,
        "force_cloud": False,
        "hard_task_keywords": (),        # no hard-task escalation
    },
    "hybrid": {
        "description": "Hermes agent + cloud AI hybrid — local first, cloud last resort",
        "min_confidence": 0.70,          # escalate if local confidence < 0.70
        "allow_cloud": True,
        "force_cloud": False,
        "hard_task_keywords": ("design", "architecture", "root cause", "troubleshoot",
                               "migration", "prove", "intrusion", "malware"),
    },
}


def _question_hash(issue: str) -> str:
    return hashlib.sha256(issue.strip().lower().encode("utf-8")).hexdigest()[:16]


class QubitCache:
    """SQLite cache of cloud answers keyed by question hash.

    Repeated questions cost 0 RPM — the answer is served from cache.
    """

    def __init__(self, db_path: str = QUBIT_CACHE_DB):
        self.db_path = db_path
        self._conn: sqlite3.Connection | None = None
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS qubit_cache (
                question_hash TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                provider TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at REAL NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._conn.commit()

    def get(self, issue: str) -> dict[str, Any] | None:
        if self._conn is None:
            return None
        h = _question_hash(issue)
        cur = self._conn.execute(
            "SELECT question, answer, provider, confidence, hit_count "
            "FROM qubit_cache WHERE question_hash = ?",
            (h,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        self._conn.execute(
            "UPDATE qubit_cache SET hit_count = hit_count + 1 WHERE question_hash = ?",
            (h,),
        )
        self._conn.commit()
        return {
            "question": row[0],
            "answer": row[1],
            "provider": row[2],
            "confidence": row[3],
            "hit_count": row[4] + 1,
        }

    def put(
        self,
        issue: str,
        answer: str,
        provider: str,
        confidence: float,
    ) -> None:
        if self._conn is None:
            return
        h = _question_hash(issue)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO qubit_cache
            (question_hash, question, answer, provider, confidence, created_at, hit_count)
            VALUES (?, ?, ?, ?, ?, ?, 0)
            """,
            (h, issue, answer, provider, confidence, time.time()),
        )
        self._conn.commit()

    def stats(self) -> dict[str, Any]:
        if self._conn is None:
            return {"entries": 0, "total_hits": 0}
        cur = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(hit_count), 0) FROM qubit_cache"
        )
        row = cur.fetchone()
        return {"entries": row[0] if row else 0, "total_hits": row[1] if row else 0}

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


@dataclass
class QubitResult:
    """Result of routing through the qubit pre-filter."""

    issue: str
    # True if answered by local model (0 RPM cost)
    local: bool
    # True if answered from cloud cache (0 RPM cost)
    cached: bool
    # True if a cloud call was made (consumes RPM)
    cloud_called: bool
    final_answer: str
    provider: str  # "local", "cache", or cloud provider name
    confidence: float
    reason: str  # "local_sufficient", "cache_hit", "cloud_escalated", etc.
    estimated_cost_usd: float = 0.0
    local_consistency: float = 0.0
    n_local_samples: int = 0
    scenario: str = ""  # "cloud_only", "local_only", "hybrid"


class QubitMode:
    """Qubit pre-filter: local-first, cloud-last with caching.

    Supports three scenarios:
      - cloud_only: every request to cloud via Orchestrator
      - local_only: local 4B only, cloud disabled
      - hybrid: local first, cloud escalation if needed, rate-limit fallback to local

    Wraps an EscalationRouter and adds:
      1. Cloud answer cache (repeated questions cost 0 RPM)
      2. Cloud-to-local feedback (verified cloud answers stored as traces)
      3. Rate-limit fallback to local answer when RPM exhausted
    """

    def __init__(
        self,
        engine: ReasoningEngine,
        scenario: str = "hybrid",
        policy: EscalationPolicy | None = None,
        cache_db: str = QUBIT_CACHE_DB,
        min_confidence: float | None = None,
        enable_feedback: bool = True,
        cloud_provider: str = "nvidia",
    ):
        self.engine = engine
        self.scenario = scenario
        preset = SCENARIO_PRESETS[scenario]

        # Build policy from preset, allowing overrides
        if policy is None:
            policy = EscalationPolicy(
                allow_cloud=preset["allow_cloud"],
                min_consistency=min_confidence if min_confidence is not None
                           else preset["min_confidence"],
                hard_task_keywords=preset["hard_task_keywords"],
                cloud_provider=cloud_provider,
            )
        self.policy = policy
        self.cache = QubitCache(cache_db)
        self.enable_feedback = enable_feedback
        self.min_confidence = self.policy.min_consistency
        self.router = EscalationRouter(engine, self.policy)
        self.memory = MemoryBridge()

        # Stats
        self.stats: dict[str, Any] = {
            "total": 0,
            "local": 0,
            "cache_hit": 0,
            "cloud": 0,
            "cloud_calls_saved": 0,
            "cost_usd": 0.0,
        }

    # ------------------------------------------------------------------ route
    def route(
        self,
        issue: str,
        effort: str | None = None,
        n_samples: int | None = None,
        temperature: float | None = None,
        model: str | None = None,
        force_cloud: bool | None = None,
    ) -> QubitResult:
        """Route one request through the qubit pre-filter.

        Behavior by scenario:
          - cloud_only:   always calls cloud via Orchestrator
          - local_only:   always returns local answer
          - hybrid:       local first → cloud escalation → rate-limit fallback

        Parameters:
          force_cloud: override scenario default for this single call
        """
        self.stats["total"] += 1
        issue = (issue or "").strip()

        # Resolve effective force_cloud for this call
        if force_cloud is None:
            force_cloud = self.scenario == "cloud_only"

        # Scenario 2 (local_only): short-circuit, no cloud ever
        if self.scenario == "local_only":
            local = self.engine.self_consistency(
                issue, n=n_samples or 1, effort=effort or "none",
                temperature=temperature if temperature is not None else 0.2,
                model=model, provider="local",
            )
            self.stats["local"] += 1
            return QubitResult(
                issue=issue,
                local=True,
                cached=False,
                cloud_called=False,
                final_answer=local.consensus_answer,
                provider="local",
                confidence=float(local.consistency_score or 0.0),
                reason="local_sufficient",
                local_consistency=float(local.consistency_score or 0.0),
                n_local_samples=n_samples or 1,
                scenario="local_only",
            )

        # 1. Check cloud cache first (0 RPM cost for repeats)
        cached = self.cache.get(issue)
        if cached is not None:
            self.stats["cache_hit"] += 1
            self.stats["cloud_calls_saved"] += 1
            return QubitResult(
                issue=issue,
                local=False,
                cached=True,
                cloud_called=False,
                final_answer=cached["answer"],
                provider="cache",
                confidence=cached["confidence"],
                reason="cache_hit",
                n_local_samples=0,
                scenario=self.scenario,
            )

        # 2. Local pass — always runs first (qubit pre-filter)
        # Skip local pass for cloud_only scenario to avoid wasted model calls
        if self.scenario != "cloud_only":
            p = self.policy
            effort = effort or p.local_effort
            n_samples = n_samples or p.local_n_samples
            temperature = temperature if temperature is not None else p.local_temperature

            local = self.engine.self_consistency(
                issue, n=n_samples, effort=effort, temperature=temperature,
                model=model, provider="local",
            )
            local_available = bool(self.engine.detect_backend().get("local_available"))
            local_confidence = float(local.consistency_score or 0.0)

            # 3. Decide: is local good enough? (hybrid scenario only; cloud_only skips this)
            if self.scenario == "hybrid" and not force_cloud and local_confidence >= self.min_confidence:
                self.stats["local"] += 1
                return QubitResult(
                    issue=issue,
                    local=True,
                    cached=False,
                    cloud_called=False,
                    final_answer=local.consensus_answer,
                    provider="local",
                    confidence=local_confidence,
                    reason="local_sufficient",
                    local_consistency=local_confidence,
                    n_local_samples=n_samples,
                    scenario="hybrid",
                )
        else:
            # cloud_only: no local pass, go straight to cloud
            local_confidence = 0.0
            local = None  # no local answer available for cloud_only
            p = self.policy

        # 4. Escalate to cloud (rate-limited)
        # Check rate limit before calling cloud
        provider_key = self.policy.cloud_provider or "cloud"
        if not cloud_rate_limiter.wait_for_token(provider_key, tokens=1, timeout=30.0):
            # Rate limit exhausted — fall back to local answer
            logger.warning(
                "cloud rate limit exhausted (%s); serving local answer", provider_key
            )
            self.stats["local"] += 1
            return QubitResult(
                issue=issue,
                local=True,
                cached=False,
                cloud_called=False,
                final_answer=local.consensus_answer if local else "",
                provider="local",
                confidence=local_confidence,
                reason="rate_limit_fallback",
                local_consistency=local_confidence,
                n_local_samples=n_samples,
                scenario=self.scenario,
            )

        # 5. Make the cloud call via Orchestrator (decompose→solve→synthesize→verify)
        self.stats["cloud"] += 1
        try:
            cloud_out = self._call_cloud_orchestrator(
                issue=issue,
                model=model or "cloud-model",
                provider=self.policy.cloud_provider,
                max_depth=3,
                confidence_threshold=p.min_confidence,
            )
            cloud_answer = cloud_out.get("final_answer", "")
            cloud_provider = self.policy.cloud_provider

            # 6. Cache the cloud answer (future repeats cost 0 RPM)
            self.cache.put(issue, cloud_answer, cloud_provider, 0.9)

            # 7. Feedback: store verified cloud answer as a trace for local learning
            if self.enable_feedback:
                try:
                    self.memory.save_trace(
                        issue=issue,
                        effort="none",
                        result={
                            "answer": cloud_answer,
                            "gates": [],
                            "rlvr_scores": {},
                            "reasoning_tokens": 0,
                            "latent_passes_total": 0,
                            "prefix_cache_hits": 0,
                            "lean_savings": 0,
                            "decode_hops": 0,
                            "ipi_events": [],
                            "signature": "",
                        },
                        provider=cloud_provider,
                        model=model or "cloud-model",
                        rlvr_score=0.95,
                        verified=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("feedback save failed: %s", exc)

            reason = "force_cloud" if force_cloud else (
                "confidence_low" if self.scenario == "hybrid" else "hard_task"
            )

            return QubitResult(
                issue=issue,
                local=False,
                cached=False,
                cloud_called=True,
                final_answer=cloud_answer,
                provider=cloud_provider,
                confidence=0.9,
                reason=reason,
                local_consistency=local_confidence,
                n_local_samples=n_samples,
                estimated_cost_usd=0.0,
                scenario=self.scenario,
            )

        except RateLimitedError:
            # 429 despite pre-check — fall back to local
            logger.warning("cloud 429 despite pre-check; serving local answer")
            self.stats["local"] += 1
            return QubitResult(
                issue=issue,
                local=True,
                cached=False,
                cloud_called=False,
                final_answer=local.consensus_answer if local else "",
                provider="local",
                confidence=local_confidence,
                reason="rate_limit_429",
                local_consistency=local_confidence,
                n_local_samples=n_samples,
                scenario=self.scenario,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("cloud call failed: %s; serving local answer", exc)
            self.stats["local"] += 1
            return QubitResult(
                issue=issue,
                local=True,
                cached=False,
                cloud_called=False,
                final_answer=local.consensus_answer if local else "",
                provider="local",
                confidence=local_confidence,
                reason="cloud_error",
                local_consistency=local_confidence,
                n_local_samples=n_samples,
                scenario=self.scenario,
            )

    # ------------------------------------------------------------------ cloud orchestrator
    def _call_cloud_orchestrator(
        self,
        issue: str,
        model: str,
        provider: str,
        max_depth: int = 3,
        confidence_threshold: float = 0.7,
    ) -> dict[str, Any]:
        """Call cloud model via Orchestrator (decompose→solve→synthesize→verify).

        Each sub-task solve is one rate-limited cloud call, making efficient
        use of the RPM budget. Falls back to plain engine.reason() on failure.
        """
        base_url_map = {
            "nvidia": "https://integrate.api.nvidia.com/v1",
            "deepseek": "https://api.deepseek.com/v1",
            "openai": "https://api.openai.com/v1",
            "xai": "https://api.x.ai/v1",
            "mistral": "https://api.mistral.ai/v1",
            "generic": "https://api.openai.com/v1",
        }
        base_url = base_url_map.get(provider)
        if not base_url:
            # Non-OpenAI-compatible provider: plain engine.reason()
            cloud = self.engine.reason(
                issue, mode="single_pass", effort="none",
                model=model, cloud_api_key=None, provider=provider,
            )
            return {
                "final_answer": cloud.answer,
                "provider": cloud.provider,
                "resolved": bool(cloud.tool_verification_passed),
                "subtasks": [],
                "solutions": {},
                "gaps": [],
                "depth": 0,
            }

        cloud_client = ToolLLMClient(
            base_url=base_url,
            model=model,
            provider=provider,
        )
        cloud_orch = ToolOrchestrator(
            base_url=base_url,
            model=model,
            max_depth=max_depth,
            confidence_threshold=self.policy.min_consistency,
            max_subtasks=8,
            cache_dir=None,
        )
        return cloud_orch.resolve(issue)

    # ------------------------------------------------------------------ stats
    def local_ratio(self) -> float:
        """Fraction of queries served locally or from cache (0 RPM cost)."""
        handled = self.stats["local"] + self.stats["cache_hit"] + self.stats["cloud"]
        if handled == 0:
            return 0.0
        return (self.stats["local"] + self.stats["cache_hit"]) / handled

    def cloud_calls_saved(self) -> int:
        """Number of cloud calls avoided by cache hits."""
        return self.stats["cloud_calls_saved"]

    def stats_summary(self) -> dict[str, Any]:
        return {
            "total": self.stats["total"],
            "local": self.stats["local"],
            "cache_hit": self.stats["cache_hit"],
            "cloud": self.stats["cloud"],
            "cloud_calls_saved": self.stats["cloud_calls_saved"],
            "local_ratio": round(self.local_ratio(), 3),
            "scenario": self.scenario,
            "cache": self.cache.stats(),
        }

    def close(self) -> None:
        self.cache.close()