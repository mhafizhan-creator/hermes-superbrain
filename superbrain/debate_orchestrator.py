# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Multi-agent debate orchestrator for FreeReasoningBrain.

Runs multiple FreeReasoningBrain instances with different effort levels and
perspectives, then synthesizes a consensus answer. This is the core mechanism
for matching Claude paid quality: multiple reasoning passes cross-verify each
other, catching errors that a single pass would miss.

Usage:
    from superbrain.debate_orchestrator import DebateOrchestrator
    from superbrain.reasoning import ReasoningEngine

    engine = ReasoningEngine()
    orchestrator = DebateOrchestrator(engine)
    result = orchestrator.debate("Why are OTDR traces non-linear at splice points?", effort="high", n_agents=3)
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from superbrain.reasoning import ReasoningEngine, ReasoningResult

logger = logging.getLogger("superbrain.debate_orchestrator")

# Different perspectives each sub-agent takes
AGENT_PERSPECTIVES = [
    "primary analysis and core solution",
    "edge cases, failure modes, and alternative approaches",
    "verification, cross-checking, and risk assessment",
]


class DebateOrchestrator:
    """Orchestrates multi-agent debate among FreeReasoningBrain instances."""

    def __init__(self, engine: ReasoningEngine, n_agents: int = 3) -> None:
        self.engine = engine
        self.n_agents = max(1, min(n_agents, 5))  # cap at 5 for cost control

    def debate(
        self,
        issue: str,
        effort: str = "high",
        provider: str | None = None,
        model: str | None = None,
        cloud_api_key: str | None = None,
        tools: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Run multi-agent debate and return consensus result.

        Each agent runs the full 7-gate pipeline with a different perspective.
        Results are cross-verified; if they diverge significantly, additional
        attack/verify cycles are triggered.

        Returns a dict with:
          - consensus_answer: the synthesized final answer
          - agent_results: list of individual ReasoningResult dicts
          - consensus_score: 0-1 agreement between agents
          - debate_rounds: number of debate cycles run
          - winner_agent: index of the highest-RLVR agent
        """
        agent_results: list[dict[str, Any]] = []

        # Run each agent with a different perspective
        for i in range(self.n_agents):
            perspective = AGENT_PERSPECTIVES[i % len(AGENT_PERSPECTIVES)]
            perspective_issue = (
                f"{issue}\n\n[Agent perspective: focus on {perspective}]"
            )

            try:
                result = self.engine.reason(
                    perspective_issue,
                    effort=effort,
                    model=model,
                    cloud_api_key=cloud_api_key,
                    provider=provider,
                    tools=tools,
                )
                agent_results.append({
                    "agent_id": f"agent-{i+1}",
                    "perspective": perspective,
                    "result": result,
                    "rlvr_avg": self._avg_rlvr(result),
                })
            except Exception as exc:  # fail closed for this agent
                logger.warning("Debate agent %d failed: %s", i + 1, exc)
                agent_results.append({
                    "agent_id": f"agent-{i+1}",
                    "perspective": perspective,
                    "result": None,
                    "rlvr_avg": 0.0,
                    "error": str(exc),
                })

        # Filter out failed agents
        valid = [a for a in agent_results if a["result"] is not None]
        if not valid:
            return {
                "consensus_answer": "All debate agents failed. No model backend available.",
                "agent_results": agent_results,
                "consensus_score": 0.0,
                "debate_rounds": 0,
                "winner_agent": None,
                "error": "all_agents_failed",
            }

        # Find winner (highest average RLVR)
        winner = max(valid, key=lambda a: a["rlvr_avg"])
        winner_idx = agent_results.index(winner)

        # Compute consensus score: average pairwise similarity of answers
        consensus_score = self._compute_consensus(valid)

        # Synthesize: use winner's answer, enriched with insights from other agents
        consensus_answer = self._synthesize(valid, winner)

        # If consensus is low, flag for re-debate with higher effort
        debate_rounds = 1
        if consensus_score < 0.6 and effort in ("high", "xhigh", "max"):
            debate_rounds = 2
            # Second round: all agents re-read the dissenting views
            dissenting = [a for a in valid if a["agent_id"] != winner["agent_id"]]
            if dissenting:
                synthesis_input = (
                    f"Original issue: {issue}\n\n"
                    f"Winning answer (agent {winner_idx+1}): {winner['result'].answer}\n\n"
                    f"Dissenting views:\n"
                    + "\n".join(
                        f"[{a['agent_id']}] {a['result'].answer[:300]}..."
                        for a in dissenting
                    )
                    + "\n\nReconcile these views into a single consistent answer."
                )
                try:
                    reconciled = self.engine.reason(
                        synthesis_input,
                        effort=effort,
                        model=model,
                        cloud_api_key=cloud_api_key,
                        provider=provider,
                        tools=tools,
                    )
                    consensus_answer = reconciled.answer
                    consensus_score = max(consensus_score, self._avg_rlvr(reconciled))
                except Exception as exc:
                    logger.warning("Debate round 2 failed: %s", exc)

        return {
            "consensus_answer": consensus_answer,
            "agent_results": agent_results,
            "consensus_score": round(consensus_score, 3),
            "debate_rounds": debate_rounds,
            "winner_agent": winner["agent_id"],
            "winner_rlvr": round(winner["rlvr_avg"], 3),
        }

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _avg_rlvr(result: ReasoningResult) -> float:
        if not result.rlvr_scores:
            return 0.0
        return sum(result.rlvr_scores.values()) / len(result.rlvr_scores)

    @staticmethod
    def _compute_consensus(valid: list[dict[str, Any]]) -> float:
        """Simple consensus: average Jaccard similarity of answer word sets."""
        if len(valid) < 2:
            return 1.0

        answers = [a["result"].answer.lower().split() for a in valid]
        sets = [set(a) for a in answers]

        similarities: list[float] = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                inter = len(sets[i] & sets[j])
                union = len(sets[i] | sets[j])
                similarities.append(inter / union if union else 0.0)

        return sum(similarities) / len(similarities) if similarities else 1.0

    @staticmethod
    def _synthesize(valid: list[dict[str, Any]], winner: dict[str, Any]) -> str:
        """Build consensus answer: winner's answer + key insights from others."""
        parts = [f"## Consensus Answer\n\n{winner['result'].answer}"]

        # Add unique insights from non-winner agents
        winner_answer_lower = winner["result"].answer.lower()
        for a in valid:
            if a["agent_id"] == winner["agent_id"]:
                continue
            answer = a["result"].answer
            # Find sentences not already covered by winner
            sentences = [s.strip() for s in answer.replace("\n", " ").split(".") if s.strip()]
            new_insights = [
                s for s in sentences
                if len(s) > 20 and s.lower() not in winner_answer_lower
            ][:3]
            if new_insights:
                parts.append(
                    f"\n### Additional insight from {a['agent_id']} ({a['perspective']}):\n"
                    + "\n".join(f"- {s}." for s in new_insights)
                )

        parts.append(
            f"\n---\n*Consensus score computed across {len(valid)} agents. "
            f"Winner: {winner['agent_id']} (RLVR {winner['rlvr_avg']:.2f}).*"
        )
        return "\n".join(parts)


__all__ = ["DebateOrchestrator", "AGENT_PERSPECTIVES"]
