# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Local->cloud escalation router for FreeReasoningBrain.

Strategy: run locally first (self-consistency sampling); escalate to a cloud
provider only when the policy says the local pass is not trustworthy:

1. Hard task keywords (config-based: design, root cause, ...)
2. Low self-consistency (< policy.min_consistency, default 0.6)
3. External verifier failure (P1.5 verifiers — task must be supplied)
4. Local model unavailable (offline-only pass)

Guardrails:
- Cost cap per request and per session (rough USD estimates, configurable)
- allow_cloud kill switch
- Cloud API key read from CLOUD_API_KEY env (never passed literally)

Measurement goal (roadmap): >=80% of queries handled locally while router
accuracy stays within a few points of cloud-only. Router.stats + local_ratio()
track this.

Usage:
    from superbrain.escalation import EscalationRouter, EscalationPolicy
    router = EscalationRouter(engine, EscalationPolicy(min_consistency=0.6))
    result = router.route("Design a 12km fault-tolerant FTTH split", n_samples=3)
    print(result.escalated, result.reason, result.final_answer[:100])
    print(router.local_ratio())  # fraction handled locally
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable

from superbrain.reasoning import ReasoningEngine, ReasoningResult, SelfConsistencyResult
from tool.orchestrator import LLMClient as ToolLLMClient, Orchestrator as ToolOrchestrator

logger = logging.getLogger("superbrain.escalation")

# Rough USD estimates per 1K tokens (input+output blended). Estimates only —
# override via policy.cost_per_1k_tokens with real contract rates.
DEFAULT_COST_PER_1K_TOKENS: dict[str, float] = {
    "nvidia": 0.0,      # free endpoint tier
    "deepseek": 0.0014,
    "openai": 0.005,    # mini-class input rate
    "anthropic": 0.003, # haiku-class
    "xai": 0.005,
    "mistral": 0.002,
    "gemini": 0.001,
    "cohere": 0.002,
    "generic": 0.002,
    "local": 0.0,
    "offline": 0.0,
}

# OpenAI-compatible cloud provider base URLs (for Orchestrator LLMClient)
CLOUD_BASE_URLS: dict[str, str] = {
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "openai": "https://api.openai.com/v1",
    "xai": "https://api.x.ai/v1",
    "mistral": "https://api.mistral.ai/v1",
    "generic": "https://api.openai.com/v1",
}

DEFAULT_HARD_TASK_KEYWORDS: tuple[str, ...] = (
    "design",
    "architecture",
    "root cause",
    "troubleshoot",
    "migration",
    "prove",
    "intrusion",
    "malware",
)


@dataclass
class EscalationPolicy:
    """Policy controlling when local answers escalate to cloud."""
    allow_cloud: bool = True
    min_consistency: float = 0.6
    hard_task_keywords: tuple[str, ...] = DEFAULT_HARD_TASK_KEYWORDS
    cost_cap_usd: float | None = None        # per-request cap; None = uncapped
    session_cost_cap_usd: float | None = None  # cumulative cap; None = uncapped
    cloud_provider: str = "nvidia"
    default_cost_per_1k: float = 0.002
    cost_per_1k_tokens: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_COST_PER_1K_TOKENS))
    local_n_samples: int = 3
    local_effort: str = "medium"
    local_temperature: float = 0.7
    max_depth: int = 3

    @property
    def min_confidence(self) -> float:
        """Alias for min_consistency (backward compatibility)."""
        return self.min_consistency


@dataclass
class EscalationDecision:
    """Why the router did or did not escalate."""
    escalated: bool
    reason: str  # hard_task | consistency_low | verify_failed | local_unavailable | cost_cap_exceeded | cloud_unavailable | local_sufficient
    local_score: float = 0.0
    details: str = ""


@dataclass
class EscalatedResult:
    """Final routed result with escalation metadata."""
    issue: str
    escalated: bool
    reason: str
    decision_details: str
    local_consistency: float
    final_answer: str
    final_provider: str
    final_effort: str
    n_local_samples: int
    estimated_cost_usd: float
    local_result: SelfConsistencyResult | None = None
    cloud_result: ReasoningResult | None = None


class EscalationRouter:
    """Routes requests local-first, escalating to cloud under policy."""

    def __init__(self, engine: ReasoningEngine | Any, policy: EscalationPolicy | None = None) -> None:
        self.engine = engine
        self.policy = policy or EscalationPolicy()
        self.stats: dict[str, Any] = {
            "total": 0,
            "local": 0,
            "cloud": 0,
            "escalation_attempts": 0,
            "escalations": 0,
            "cost_usd": 0.0,
            "reasons": {},
        }

    # ------------------------------------------------------------------ availability

    def local_available(self) -> bool:
        try:
            return bool(self.engine.detect_backend().get("local_available"))
        except Exception:
            return False

    def cloud_available(self) -> bool:
        return bool(os.getenv("CLOUD_API_KEY", ""))

    def estimate_cost(self, tokens: int, provider: str) -> float:
        rate = self.policy.cost_per_1k_tokens.get(provider, self.policy.default_cost_per_1k)
        return max(0, tokens) / 1000.0 * rate

    # ------------------------------------------------------------------ decision

    def should_escalate(
        self,
        issue: str,
        consistency: float,
        answer: str | None = None,
        verifier: Any | None = None,
        task: dict | None = None,
        est_tokens: int = 0,
    ) -> EscalationDecision:
        p = self.policy

        if not p.allow_cloud or not self.cloud_available():
            return EscalationDecision(False, "cloud_unavailable", consistency,
                                      "allow_cloud=False or CLOUD_API_KEY not set")

        # 1. Hard task keywords
        lowered = (issue or "").lower()
        for kw in p.hard_task_keywords:
            if kw.lower() in lowered:
                return EscalationDecision(True, "hard_task", consistency, f"keyword match: {kw!r}")

        # 2. Per-request cost cap
        est_cost = self.estimate_cost(est_tokens, p.cloud_provider)
        if p.cost_cap_usd is not None and est_cost > p.cost_cap_usd:
            return EscalationDecision(False, "cost_cap_exceeded", consistency,
                                      f"est ${est_cost:.4f} > per-request cap ${p.cost_cap_usd:.4f}")

        # 3. External verifier failure (needs task context with expected values)
        if verifier is not None and answer:
            if not self._run_verifier(verifier, task or {"question": issue}, answer):
                return EscalationDecision(True, "verify_failed", consistency,
                                          "local answer failed external verification")

        # 4. Low self-consistency
        if consistency < p.min_consistency:
            return EscalationDecision(True, "consistency_low", consistency,
                                      f"consistency {consistency:.2f} < {p.min_consistency:.2f}")

        return EscalationDecision(False, "local_sufficient", consistency, "")

    @staticmethod
    def _run_verifier(verifier: Any, task: dict, answer: str) -> bool:
        """Run a verifier object (.check) or callable (issue, answer)->bool.

        Verifier errors fail OPEN for routing (don't escalate on router bugs);
        the verifier itself decides pass/fail when it runs.
        """
        try:
            if hasattr(verifier, "check"):
                r = verifier.check(task, answer)
                return bool(getattr(r, "passed", r))
            return bool(verifier(task.get("question", ""), answer))
        except Exception:
            return True

    # ------------------------------------------------------------------ routing

    def route(
        self,
        issue: str,
        effort: str | None = None,
        n_samples: int | None = None,
        temperature: float | None = None,
        model: str | None = None,
        task: dict | None = None,
        verifier: Any | None = None,
    ) -> EscalatedResult:
        """Route one request: local self-consistency pass, then policy decision."""
        p = self.policy
        self.stats["total"] += 1

        effort = effort or p.local_effort
        n_samples = n_samples or p.local_n_samples
        temperature = temperature if temperature is not None else p.local_temperature

        # 1. Local-only pass (provider="local" forces no cloud fallback)
        local = self.engine.self_consistency(
            issue, n=n_samples, effort=effort, temperature=temperature,
            model=model, provider="local",
        )
        local_available = self.local_available()
        est_tokens = local.total_tokens // max(1, n_samples)

        # 2. Policy decision
        decision = self.should_escalate(
            issue, local.consistency_score, local.consensus_answer,
            verifier, task, est_tokens,
        )

        # Local pass was actually offline (no local model) -> escalate if cloud exists
        if not local_available and decision.reason in ("local_sufficient", "cost_cap_exceeded"):
            if self.cloud_available() and p.allow_cloud:
                decision = EscalationDecision(True, "local_unavailable", local.consistency_score,
                                              "no local model; local pass was offline-only")

        self.stats["reasons"][decision.reason] = self.stats["reasons"].get(decision.reason, 0) + 1

        # 3. Escalate?
        if decision.escalated:
            self.stats["escalation_attempts"] += 1
            cost = self.estimate_cost(est_tokens, p.cloud_provider)

            # Session cost cap (cumulative)
            if p.session_cost_cap_usd is not None and self.stats["cost_usd"] + cost > p.session_cost_cap_usd:
                decision = EscalationDecision(False, "cost_cap_exceeded", local.consistency_score,
                                              "session cumulative cost cap reached")
            else:
                self.stats["escalations"] += 1
                # Cloud pass: use Orchestrator (decompose→solve→synthesize→verify)
                # for OpenAI-compatible providers; plain reason() for others.
                # If the orchestrator path fails (no network, bad key, etc.),
                # fall back to a plain engine.reason() cloud call.
                base_url = CLOUD_BASE_URLS.get(p.cloud_provider)
                cloud_result = None
                if base_url:
                    try:
                        cloud_client = ToolLLMClient(
                            base_url=base_url,
                            model=model or "cloud-model",
                            provider=p.cloud_provider,
                        )
                        cloud_orch = ToolOrchestrator(
                            base_url=base_url,
                            model=model or "cloud-model",
                            max_depth=p.max_depth,
                            confidence_threshold=p.min_consistency,
                            max_subtasks=8,
                            cache_dir=None,
                        )
                        orch_out = cloud_orch.resolve(issue)
                        self.stats["cloud"] += 1
                        self.stats["cost_usd"] += cost
                        return EscalatedResult(
                            issue=issue,
                            escalated=True,
                            reason=decision.reason,
                            decision_details=decision.details,
                            local_consistency=local.consistency_score,
                            final_answer=orch_out.get("final_answer", ""),
                            final_provider=p.cloud_provider,
                            final_effort=effort,
                            n_local_samples=n_samples,
                            estimated_cost_usd=cost,
                            local_result=local,
                            cloud_result=None,
                        )
                    except Exception as exc:
                        logger.debug("cloud orchestrator failed (%s); falling back to plain reason()", exc)
                # Non-OpenAI-compatible provider (Anthropic, Gemini) or orchestrator failure:
                # plain reason() call
                cloud = self.engine.reason(
                    issue,
                    mode="single_pass",
                    effort="none",
                    model=model,
                    cloud_api_key=None,
                    provider=p.cloud_provider,
                )
                self.stats["cloud"] += 1
                self.stats["cost_usd"] += cost
                return EscalatedResult(
                    issue=issue,
                    escalated=True,
                    reason=decision.reason,
                    decision_details=decision.details,
                    local_consistency=local.consistency_score,
                    final_answer=cloud.answer,
                    final_provider=cloud.provider,
                    final_effort=effort,
                    n_local_samples=n_samples,
                    estimated_cost_usd=cost,
                    local_result=local,
                    cloud_result=cloud,
                )

        # 4. Handle locally
        self.stats["local"] += 1
        return EscalatedResult(
            issue=issue,
            escalated=False,
            reason=decision.reason,
            decision_details=decision.details,
            local_consistency=local.consistency_score,
            final_answer=local.consensus_answer,
            final_provider=local.provider,
            final_effort=effort,
            n_local_samples=n_samples,
            estimated_cost_usd=0.0,
            local_result=local,
        )

    # ------------------------------------------------------------------ measurement

    def local_ratio(self) -> float:
        """Fraction of routed queries handled locally (goal: >= 0.8)."""
        handled = self.stats["local"] + self.stats["cloud"]
        return self.stats["local"] / handled if handled else 0.0

    def reset_stats(self) -> None:
        self.stats = {
            "total": 0, "local": 0, "cloud": 0,
            "escalation_attempts": 0, "escalations": 0,
            "cost_usd": 0.0, "reasons": {},
        }


__all__ = [
    "EscalationRouter", "EscalationPolicy", "EscalationDecision", "EscalatedResult",
    "DEFAULT_COST_PER_1K_TOKENS", "DEFAULT_HARD_TASK_KEYWORDS",
]
