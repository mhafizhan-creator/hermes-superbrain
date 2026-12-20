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
import re
from typing import Any

from superbrain.reasoning import ReasoningEngine, ReasoningResult

logger = logging.getLogger("superbrain.debate_orchestrator")

# ---------------------------------------------------------------------------
# Final answer extraction — shared across debate, self-consistency, verifiers
# ---------------------------------------------------------------------------

FINAL_RE = re.compile(r"^\s*FINAL:\s*(.+?)\s*$", re.MULTILINE)


def extract_final(answer: str) -> str | None:
    """Extract the final answer from a model response.

    Looks for a line starting with ``FINAL:`` and returns its content.
    Returns None if no such line exists — the caller should treat this
    as a format failure (answer is wrong/incomplete).
    """
    matches = FINAL_RE.findall(answer or "")
    return matches[-1].strip() if matches else None


def normalise(answer: str | None) -> str:
    """Normalise an answer for comparison: lowercase, strip, collapse whitespace."""
    if answer is None:
        return ""
    return re.sub(r"[,\s]+", " ", answer.strip().lower())

# Different perspectives each sub-agent takes.
# Index -1 is reserved for the adversarial critic: it receives the provisional
# winning answer and is tasked with finding flaws, errors, weak assumptions,
# missing edge cases, and hallucinations before consensus is finalized.
AGENT_PERSPECTIVES = [
    "primary analysis and core solution",
    "edge cases, failure modes, and alternative approaches",
    "verification, cross-checking, and risk assessment",
    "second opinion and independent re-derivation",
    "adversarial critic — find flaws, errors, weak assumptions, missing edge "
    "cases, and hallucinations in the best answer",
]

CRITIC_INDEX = len(AGENT_PERSPECTIVES) - 1  # last perspective is the critic


class DebateOrchestrator:
    """Orchestrates multi-agent debate among FreeReasoningBrain instances."""

    def __init__(self, engine: ReasoningEngine, n_agents: int = 3) -> None:
        self.engine = engine
        self.n_agents = max(1, min(n_agents, 5))  # cap at 5 for cost control

    def debate(
        self,
        issue: str,
        effort: str = "none",
        mode: str = "single_pass",
        provider: str | None = None,
        model: str | None = None,
        cloud_api_key: str | None = None,
        tools: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Run multi-agent debate and return consensus result.

        Each agent runs with the given mode/effort. Results are cross-verified;
        if they diverge significantly, additional attack/verify cycles are triggered.

        Returns a dict with:
          - consensus_answer: the synthesized final answer
          - agent_results: list of individual ReasoningResult dicts
          - consensus_score: 0-1 agreement between agents
          - debate_rounds: number of debate cycles run
          - winner_agent: index of the highest-RLVR agent
        """
        agent_results: list[dict[str, Any]] = []
        critic_result: dict[str, Any] | None = None

        # --- Round 1: run perspective agents (excluding the critic) ---
        perspective_count = min(self.n_agents, CRITIC_INDEX)
        for i in range(perspective_count):
            perspective = AGENT_PERSPECTIVES[i]
            perspective_issue = (
                f"{issue}\n\n[Agent perspective: focus on {perspective}]"
            )

            try:
                result = self.engine.reason(
                    perspective_issue,
                    effort=effort,
                    mode=mode,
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
                    "is_critic": False,
                })
            except Exception as exc:  # fail closed for this agent
                logger.warning("Debate agent %d failed: %s", i + 1, exc)
                agent_results.append({
                    "agent_id": f"agent-{i+1}",
                    "perspective": perspective,
                    "result": None,
                    "rlvr_avg": 0.0,
                    "error": str(exc),
                    "is_critic": False,
                })

        # Filter out failed perspective agents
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

        # Find provisional winner (highest average RLVR)
        winner = max(valid, key=lambda a: a["rlvr_avg"])
        winner_idx = agent_results.index(winner)

        # --- Round 1b: adversarial critic critiques the provisional winner ---
        if self.n_agents > CRITIC_INDEX:
            critic_issue = (
                f"{issue}\n\n"
                f"[Adversarial critic: review the candidate answer below and find "
                f"flaws, errors, weak assumptions, missing edge cases, or "
                f"hallucinations. Be skeptical and specific.]\n\n"
                f"Candidate answer (agent {winner_idx+1}):\n"
                f"{winner['result'].answer}\n\n"
                f"Report any problems you find, or state that the answer appears sound."
            )
            try:
                critic = self.engine.reason(
                    critic_issue,
                    effort=effort,
                    mode=mode,
                    model=model,
                    cloud_api_key=cloud_api_key,
                    provider=provider,
                    tools=tools,
                )
                critic_result = {
                    "agent_id": f"agent-{CRITIC_INDEX+1}",
                    "perspective": AGENT_PERSPECTIVES[CRITIC_INDEX],
                    "result": critic,
                    "rlvr_avg": self._avg_rlvr(critic),
                    "is_critic": True,
                }
                agent_results.append(critic_result)
            except Exception as exc:  # fail closed for critic
                logger.warning("Adversarial critic failed: %s", exc)
                critic_result = {
                    "agent_id": f"agent-{CRITIC_INDEX+1}",
                    "perspective": AGENT_PERSPECTIVES[CRITIC_INDEX],
                    "result": None,
                    "rlvr_avg": 0.0,
                    "error": str(exc),
                    "is_critic": True,
                }
                agent_results.append(critic_result)

        # Compute consensus score: average pairwise similarity of answers
        # (excluding the critic, whose job is to disagree)
        consensus_score = self._compute_consensus(valid)

        # Synthesize: use winner's answer, enriched with insights from other agents
        consensus_answer = self._synthesize(valid, winner)

        # Incorporate critic findings: if critic found flaws, lower consensus
        # weight and consider a reconciliation round.
        critic_found_flaws = False
        if critic_result is not None and critic_result["result"] is not None:
            critic_text = (critic_result["result"].answer or "").lower()
            flaw_signals = [
                "flaw", "error", "wrong", "incorrect", "missing",
                "assumption", "hallucination", "not sound", "problem",
                "concern", "overlook", "fail",
            ]
            critic_found_flaws = any(s in critic_text for s in flaw_signals)

        # Re-debate triggers: low consensus OR critic found flaws
        debate_rounds = 1
        needs_round2 = (
            consensus_score < 0.6
            or critic_found_flaws
        ) and effort in ("high", "xhigh", "max")
        if needs_round2:
            debate_rounds = 2
            # Second round: reconcile winner with dissenting views + critic findings
            dissenting = [a for a in valid if a["agent_id"] != winner["agent_id"]]
            parts = [
                f"Original issue: {issue}\n",
                f"Candidate answer (agent {winner_idx+1}):\n"
                f"{winner['result'].answer}\n",
            ]
            if dissenting:
                parts.append("Dissenting views:\n")
                parts.extend(
                    f"[{a['agent_id']}] {a['result'].answer[:300]}...\n"
                    for a in dissenting
                )
            if critic_result is not None and critic_result["result"] is not None:
                parts.append(
                    f"Adversarial critic findings:\n"
                    f"{critic_result['result'].answer}\n"
                )
            parts.append(
                "\nReconcile these views into a single consistent answer, "
                "addressing the critic's concerns."
            )
            synthesis_input = "\n".join(parts)
            try:
                reconciled = self.engine.reason(
                    synthesis_input,
                    effort=effort,
                    mode=mode,
                    model=model,
                    cloud_api_key=cloud_api_key,
                    provider=provider,
                    tools=tools,
                )
                consensus_answer = reconciled.answer
                consensus_score = max(
                    consensus_score, self._avg_rlvr(reconciled)
                )
            except Exception as exc:
                logger.warning("Debate round 2 failed: %s", exc)

        return {
            "consensus_answer": consensus_answer,
            "agent_results": agent_results,
            "consensus_score": round(consensus_score, 3),
            "debate_rounds": debate_rounds,
            "winner_agent": winner["agent_id"],
            "winner_rlvr": round(winner["rlvr_avg"], 3),
            "critic_findings": (
                critic_result["result"].answer
                if critic_result is not None
                and critic_result["result"] is not None
                else None
            ),
        }

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _avg_rlvr(result: ReasoningResult) -> float:
        if not result.rlvr_scores:
            return 0.0
        return sum(result.rlvr_scores.values()) / len(result.rlvr_scores)

    @staticmethod
    def _compute_consensus(valid: list[dict[str, Any]]) -> float:
        """Simple consensus: normalised answer comparison.

        Each agent's answer is passed through ``extract_final`` (which looks
        for a ``FINAL:`` line). Answers without a FINAL line count as wrong.
        Two answers match if their normalised text is identical.
        """
        if len(valid) < 2:
            return 1.0

        answers = [
            normalise(extract_final(a["result"].answer)) for a in valid
        ]

        similarities: list[float] = []
        for i in range(len(answers)):
            for j in range(i + 1, len(answers)):
                similarities.append(1.0 if answers[i] == answers[j] else 0.0)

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
