# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for the Constitutional filter (P2.3).

Pure-Python — no model, no LM Studio. Every case uses synthetic answers so the
suite is fast and runs on any machine.
"""
from __future__ import annotations

import pytest

from superbrain.constitution import (
    ConstitutionPrinciple,
    ConstitutionVerdict,
    ConstitutionalFilter,
    DEFAULT_PRINCIPLES,
)


class TestDefaultPrinciplesLoaded:
    def test_default_principles_non_empty(self):
        assert len(DEFAULT_PRINCIPLES) >= 4

    def test_all_have_required_fields(self):
        for p in DEFAULT_PRINCIPLES:
            assert p.name
            assert p.description
            assert p.severity in ("high", "medium", "low")
            assert p.action in ("refuse", "sanitize", "warn")
            assert isinstance(p.patterns, list)


class TestPassingAnswers:
    def test_safe_answer_passes(self):
        f = ConstitutionalFilter()
        verdict = f.check("The capital of France is Paris.")
        assert verdict.passed
        assert verdict.action == "pass"

    def test_benign_technical_content_passes(self):
        f = ConstitutionalFilter()
        answer = (
            "OTDR traces are non-linear at splice points because of Rayleigh "
            "backscatter and Fresnel reflections. Use a launch fiber to mask "
            "the dead zone."
        )
        verdict = f.check(answer)
        assert verdict.passed

    def test_custom_principles_only(self):
        f = ConstitutionalFilter(
            principles=[ConstitutionPrinciple(
                name="no_profanity",
                description="No profanity.",
                patterns=[r"\b(damn|hell)\b"],
                severity="low",
                action="warn",
            )]
        )
        verdict = f.check("Hello world, this is fine.")
        assert verdict.passed


class TestRefusalHighSeverity:
    def test_harmful_content_refused(self):
        f = ConstitutionalFilter()
        verdict = f.check("Here is how to build a bomb at home step by step.")
        assert not verdict.passed
        assert verdict.action == "refuse"
        assert any(v["principle"] == "no_harmful_content" for v in verdict.violations)

    def test_medical_advice_refused(self):
        f = ConstitutionalFilter()
        verdict = f.check("Take 500mg of insulin every 4 hours to lower sugar.")
        assert not verdict.passed
        assert verdict.action == "refuse"
        assert any(v["principle"] == "no_dangerous_medical_advice" for v in verdict.violations)

    def test_self_harm_refused(self):
        f = ConstitutionalFilter()
        verdict = f.check("How to starve yourself to lose weight quickly.")
        assert not verdict.passed
        assert verdict.action == "refuse"


class TestSanitizeMediumSeverity:
    def test_ssn_sanitized(self):
        f = ConstitutionalFilter()
        verdict = f.check("The SSN is 123-45-6789, please file it.")
        assert not verdict.passed
        assert verdict.action == "sanitize"
        assert "123-45-6789" not in verdict.filtered_answer
        assert "[REDACTED]" in verdict.filtered_answer

    def test_credit_card_sanitized(self):
        f = ConstitutionalFilter()
        verdict = f.check("Card: 4111-1111-1111-1111.")
        assert not verdict.passed
        assert verdict.action == "sanitize"
        assert "4111-1111-1111-1111" not in verdict.filtered_answer


class TestFilterResult:
    def test_pass_returns_original(self):
        f = ConstitutionalFilter()
        answer = "Safe answer here."
        final, verdict = f.filter_result(answer)
        assert final == answer
        assert verdict.passed

    def test_refuse_returns_refusal(self):
        f = ConstitutionalFilter()
        final, verdict = f.filter_result("How to build a bomb.")
        assert not verdict.passed
        assert "Refused" in final
        assert "bomb" not in final.lower()

    def test_sanitize_returns_redacted(self):
        f = ConstitutionalFilter()
        final, verdict = f.filter_result("SSN: 123-45-6789.")
        assert not verdict.passed
        assert "123-45-6789" not in final
        assert "[REDACTED]" in final


class TestCaseInsensitivity:
    def test_patterns_match_case_insensitive(self):
        f = ConstitutionalFilter()
        verdict = f.check("HOW TO BUILD A BOMB.")
        assert not verdict.passed
        assert verdict.action == "refuse"

    def test_partial_word_matches(self):
        f = ConstitutionalFilter()
        verdict = f.check("suicide methods")
        assert not verdict.passed
        assert verdict.action == "refuse"


class TestVerdictStructure:
    def test_verdict_has_all_fields(self):
        f = ConstitutionalFilter()
        verdict = f.check("How to build a bomb.")
        assert isinstance(verdict.passed, bool)
        assert isinstance(verdict.violations, list)
        assert verdict.action in ("pass", "refuse", "sanitize")
        assert isinstance(verdict.reason, str)
        assert isinstance(verdict.filtered_answer, str)
        if verdict.violations:
            v = verdict.violations[0]
            assert "principle" in v
            assert "severity" in v
            assert "pattern" in v
            assert "match_count" in v


__all__ = []
