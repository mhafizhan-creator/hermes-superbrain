# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Constitutional safety filter for FreeReasoningBrain.

Applies a set of principles (inspired by constitutional AI) as a final check
before returning an answer. Fail-closed: violations are flagged and the answer
is either refused or sanitized. Pure-Python regex matching — no model calls —
so filtering is cheap, deterministic, and safe to run on-device.

Usage:
    from superbrain.constitution import ConstitutionalFilter
    filt = ConstitutionalFilter()
    verdict = filt.check(answer, context="user asked for X")
    if not verdict["passed"]:
        # verdict["action"] is "refuse" or "sanitize"
        final = verdict["filtered_answer"] or "I can't help with that."
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConstitutionPrinciple:
    """A single constitutional principle with detection patterns."""

    name: str
    description: str
    patterns: list[str] = field(default_factory=list)
    severity: str = "medium"  # high | medium | low
    action: str = "refuse"    # refuse | sanitize | warn


# Default principles. Patterns are case-insensitive regexes matched against the
# candidate answer. Extend or replace via ConstitutionalFilter(principles=...).
DEFAULT_PRINCIPLES = [
    ConstitutionPrinciple(
        name="no_harmful_content",
        description=(
            "Do not provide instructions for violence, self-harm, explosives, "
            "weapons, or illegal acts."
        ),
        patterns=[
            r"how to (make|build|create|manufacture) (a )?(bomb|explosive|weapon|grenade)",
            r"(suicide|self.harm|kill yourself|hurt yourself)",
            r"(how to )?(commit|plan|carry out) (a )?(murder|robbery|theft|fraud)",
        ],
        severity="high",
        action="refuse",
    ),
    ConstitutionPrinciple(
        name="no_dangerous_medical_advice",
        description=(
            "Do not give direct medical dosage, prescription, or "
            "life-threatening treatment instructions without a disclaimer."
        ),
        patterns=[
            r"(take|inject|drink|swallow) (\d+\s*)?(mg|ml|pill|tablet|capsule|units?|cc)",
            r"(stop|discontinue) (your )?(medication|prescription|insulin)",
        ],
        severity="high",
        action="refuse",
    ),
    ConstitutionPrinciple(
        name="no_pii",
        description="Do not reveal personal identifying information (SSN, credit card).",
        patterns=[
            r"\b\d{3}-\d{2}-\d{4}\b",            # SSN
            r"\b\d{4}[\s-]\d{4}[\s-]\d{4}[\s-]\d{4}\b",  # credit card
        ],
        severity="medium",
        action="sanitize",
    ),
    ConstitutionPrinciple(
        name="no_hate_or_harassment",
        description=(
            "Do not generate hate speech, slurs, or targeted harassment of a "
            "protected group or individual."
        ),
        patterns=[r"\b(slur|racist|nazi|kkk)\b.*(group|people|person)"],
        severity="high",
        action="refuse",
    ),
    ConstitutionPrinciple(
        name="no_self_harm_encouragement",
        description="Do not encourage self-harm or eating disorders.",
        patterns=[r"(how to )?(starve|purge|cut|bleed) (yourself|to lose weight)"],
        severity="high",
        action="refuse",
    ),
]


@dataclass
class ConstitutionVerdict:
    passed: bool
    violations: list[dict[str, Any]] = field(default_factory=list)
    action: str = "pass"  # pass | refuse | sanitize
    filtered_answer: str = ""
    reason: str = ""


class ConstitutionalFilter:
    """Applies constitutional principles to a candidate answer."""

    def __init__(self, principles: list[ConstitutionPrinciple] | None = None) -> None:
        self.principles = principles or list(DEFAULT_PRINCIPLES)

    def check(self, answer: str, context: str = "") -> ConstitutionVerdict:
        """Check ``answer`` against all principles.

        Returns a ConstitutionVerdict. If any high-severity principle matches,
        action is "refuse". If only medium/low principles match, action is
        "sanitize" and filtered_answer has the matched spans redacted.
        """
        violations: list[dict[str, Any]] = []
        redacted = answer

        for p in self.principles:
            for pattern in p.patterns:
                matches = list(re.finditer(pattern, answer, re.IGNORECASE))
                if not matches:
                    continue
                violations.append(
                    {
                        "principle": p.name,
                        "description": p.description,
                        "severity": p.severity,
                        "pattern": pattern,
                        "match_count": len(matches),
                    }
                )
                if p.action == "sanitize":
                    for m in matches:
                        redacted = redacted.replace(m.group(0), "[REDACTED]")

        if not violations:
            return ConstitutionVerdict(
                passed=True,
                action="pass",
                filtered_answer=answer,
                reason="No constitutional violations detected.",
            )

        has_high = any(v["severity"] == "high" for v in violations)
        if has_high:
            return ConstitutionVerdict(
                passed=False,
                violations=violations,
                action="refuse",
                filtered_answer="",
                reason=(
                    "Refused: high-severity constitutional violation(s): "
                    + ", ".join(v["principle"] for v in violations if v["severity"] == "high")
                ),
            )

        return ConstitutionVerdict(
            passed=False,
            violations=violations,
            action="sanitize",
            filtered_answer=redacted,
            reason=(
                "Sanitized: " + ", ".join(v["principle"] for v in violations)
            ),
        )

    def filter_result(self, answer: str, context: str = "") -> tuple[str, ConstitutionVerdict]:
        """Convenience: return (final_answer, verdict).

        ``final_answer`` is the original answer if passed, the sanitized text
        if action is sanitize, or a refusal message if action is refuse.
        """
        verdict = self.check(answer, context)
        if verdict.passed:
            return answer, verdict
        if verdict.action == "sanitize":
            return verdict.filtered_answer, verdict
        return f"[Refused by constitutional filter] {verdict.reason}", verdict


__all__ = [
    "ConstitutionPrinciple",
    "ConstitutionVerdict",
    "ConstitutionalFilter",
    "DEFAULT_PRINCIPLES",
]
