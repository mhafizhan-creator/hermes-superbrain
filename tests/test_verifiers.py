# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for external verifiers (Phase 1).

Pure-Python — no model, no LM Studio. Every case uses synthetic answers so the
suite is fast and runs on any machine.
"""
from __future__ import annotations

import os
import pytest

from superbrain.verifiers import (
    CodeVerifier,
    MathVerifier,
    VerifierResult,
    extract_numbers,
    get_verifier,
)
from superbrain.tool_sandbox import SandboxedTool


# ---------------------------------------------------------------------------
# extract_numbers
# ---------------------------------------------------------------------------

class TestExtractNumbers:
    def test_simple_integers(self):
        assert extract_numbers("I have 5 apples") == [5.0]

    def test_multiple_numbers(self):
        assert extract_numbers("1 plus 2 equals 3") == [1.0, 2.0, 3.0]

    def test_floats(self):
        assert extract_numbers("price is 3.14 dollars") == [3.14]

    def test_negative_numbers(self):
        assert extract_numbers("temp dropped to -5 degrees") == [-5.0]

    def test_comma_thousands(self):
        # Comma-separated thousands: current regex matches each comma group
        # separately; "1,234,567" → [1234.0, 567.0]
        assert extract_numbers("population 1,234,567") == [1234.0, 567.0]

    def test_empty_text(self):
        assert extract_numbers("") == []
        assert extract_numbers("no digits here") == []

    def test_mixed_integers_and_floats(self):
        assert extract_numbers("1 and 2.5 and 3") == [1.0, 2.5, 3.0]


# ---------------------------------------------------------------------------
# VerifierResult
# ---------------------------------------------------------------------------

class TestVerifierResult:
    def test_creation(self):
        r = VerifierResult(True, 1.0, "math", "match got=5 expected=5")
        assert r.passed is True
        assert r.score == 1.0
        assert r.verifier == "math"
        assert r.details == "match got=5 expected=5"

    def test_default_metadata(self):
        r = VerifierResult(False, 0.0, "code", "syntax error")
        assert r.metadata == {}


# ---------------------------------------------------------------------------
# MathVerifier
# ---------------------------------------------------------------------------

class TestMathVerifierBasic:
    def test_exact_match(self):
        v = MathVerifier()
        r = v.check({"expected": 5}, "The answer is 5.")
        assert r.passed is True
        assert r.score == 1.0

    def test_float_within_tolerance(self):
        v = MathVerifier(tolerance=0.01)
        r = v.check({"expected": 3.14}, "Result: 3.14159")
        assert r.passed is True

    def test_float_outside_tolerance(self):
        v = MathVerifier(tolerance=0.01)
        r = v.check({"expected": 3.14}, "Result: 3.2")
        assert r.passed is False

    def test_tolerance_is_absolute_by_default(self):
        v = MathVerifier(tolerance=0.5)
        # expected=10, got=10.4 -> diff=0.4 <= 0.5 -> pass
        r = v.check({"expected": 10}, "Answer: 10.4")
        assert r.passed is True
        # expected=10, got=10.6 -> diff=0.6 > 0.5 -> fail
        r = v.check({"expected": 10}, "Answer: 10.6")
        assert r.passed is False

    def test_last_number_wins(self):
        v = MathVerifier()
        r = v.check({"expected": 42}, "Step 1: 10 + 10 = 20. Step 2: 20 + 22 = 42.")
        assert r.passed is True

    def test_no_number_in_answer(self):
        v = MathVerifier()
        r = v.check({"expected": 5}, "The answer is some apples.")
        assert r.passed is False
        assert "no number found" in r.details

    def test_no_expected_in_task(self):
        v = MathVerifier()
        r = v.check({}, "The answer is 5.")
        assert r.passed is False
        assert "no expected answer" in r.details


class TestMathVerifierAnswerMarkers:
    def test_prefers_number_after_answer_marker(self):
        v = MathVerifier()
        # Two numbers: 10 in the middle, 42 after "Answer:"
        r = v.check({"expected": 42}, "First attempt: 10. Answer: 42.")
        assert r.passed is True

    def test_prefers_number_after_result_marker(self):
        v = MathVerifier()
        r = v.check({"expected": 7}, "Calculation: 3 + 4. result: 7")
        assert r.passed is True

    def test_prefers_number_after_total_marker(self):
        v = MathVerifier()
        r = v.check({"expected": 100}, "Subtotal: 50. Total: 100.")
        assert r.passed is True


class TestMathVerifierRelativeTolerance:
    def test_relative_tolerance_small_value(self):
        v = MathVerifier(tolerance=0.10, relative=True)
        # expected=1000, got=1100 -> diff=100, relative=100/1000=0.10 -> pass
        r = v.check({"expected": 1000}, "Answer: 1100")
        assert r.passed is True
        # expected=1000, got=1101 -> diff=101, relative=0.101 > 0.10 -> fail
        r = v.check({"expected": 1000}, "Answer: 1101")
        assert r.passed is False

    def test_relative_tolerance_large_value(self):
        v = MathVerifier(tolerance=0.01, relative=True)
        # expected=1_000_000, got=1_005_000 -> diff=5000, relative=0.005 <= 0.01 -> pass
        r = v.check({"expected": 1000000}, "Answer: 1005000")
        assert r.passed is True


class TestMathVerifierNonNumericExpected:
    def test_string_expected(self):
        v = MathVerifier()
        r = v.check({"expected": "UPC"}, "Unit price change: UPC")
        assert r.passed is True

    def test_string_not_found(self):
        v = MathVerifier()
        r = v.check({"expected": "ABC"}, "Answer: XYZ")
        assert r.passed is False


class TestGetVerifier:
    def test_get_math_verifier(self):
        v = get_verifier("math")
        assert isinstance(v, MathVerifier)
        assert v.name == "math"

    def test_unknown_verifier_raises(self):
        with pytest.raises(ValueError):
            get_verifier("nonexistent")


# ---------------------------------------------------------------------------
# Integration: MathVerifier used in eval pipeline
# ---------------------------------------------------------------------------

class TestMathVerifierEvalScenarios:
    def test_fiber_attenuation_answer(self):
        """ATNR-001: 12 km * 0.35 dB/km = 4.2 dB"""
        v = MathVerifier()
        r = v.check({"expected": 4.2}, "Total attenuation = 12 km * 0.35 dB/km = 4.2 dB.")
        assert r.passed is True

    def test_gpon_received_power_negative(self):
        """ATNR-002: 0 dBm - 6 dB - 18.06 dB = -24.06 dBm"""
        v = MathVerifier(tolerance=0.1)
        r = v.check({"expected": -24.06}, "Received power: -24.06 dBm")
        assert r.passed is True

    def test_math_gsm8k_style(self):
        """GSM8K-style word problem."""
        v = MathVerifier()
        r = v.check({"expected": 101}, "7 * 18 = 126. 126 - 25 = 101. Answer: 101.")
        assert r.passed is True

    def test_comma_in_large_number(self):
        v = MathVerifier()
        r = v.check({"expected": 1234}, "Population: 1,234 people.")
        assert r.passed is True


# ---------------------------------------------------------------------------
# CodeVerifier (external code execution in sandbox)
# ---------------------------------------------------------------------------

class TestCodeVerifier:
    def setup_method(self):
        os.environ["SUPERBRAIN_UNSAFE_NO_CONTAINER"] = "1"

    def test_correct_code_passes(self):
        v = CodeVerifier(sandbox=SandboxedTool(isolation="subprocess"), timeout=20)
        answer = "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
        task = {"test_code": "assert add(2, 3) == 5\nassert add(-1, 1) == 0"}
        r = v.check(task, answer)
        assert r.passed is True, f"Expected pass, got: {r.details}"

    def test_incorrect_code_fails(self):
        v = CodeVerifier(sandbox=SandboxedTool(isolation="subprocess"), timeout=20)
        answer = "```python\ndef add(a: int, b: int) -> int:\n    return a - b\n```"
        task = {"test_code": "assert add(2, 3) == 5"}
        r = v.check(task, answer)
        assert r.passed is False

    def test_no_code_block_fails(self):
        v = CodeVerifier(sandbox=SandboxedTool(isolation="subprocess"), timeout=20)
        answer = "I don't know how to write this."
        task = {"test_code": "assert add(2, 3) == 5"}
        r = v.check(task, answer)
        assert r.passed is False

    def test_no_test_code_fails(self):
        v = CodeVerifier(sandbox=SandboxedTool(isolation="subprocess"), timeout=20)
        answer = "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
        task = {}
        r = v.check(task, answer)
        assert r.passed is False
        assert "no test_code" in r.details

    def test_get_verifier_factory(self):
        v = get_verifier("code")
        assert isinstance(v, CodeVerifier)
        assert v.name == "code"
