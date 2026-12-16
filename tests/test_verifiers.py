# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for superbrain.verifiers — external objective verification."""
from __future__ import annotations

import json

from superbrain.verifiers import (
    CodeVerifier,
    DomainVerifier,
    InjectionVerifier,
    MathVerifier,
    SchemaVerifier,
    VerifierResult,
    extract_numbers,
    get_verifier,
)


# ---------------------------------------------------------------------------
# extract_numbers
# ---------------------------------------------------------------------------

class TestExtractNumbers:
    def test_basic(self):
        assert extract_numbers("I have 5 apples") == [5.0]

    def test_negative_and_decimal(self):
        assert extract_numbers("loss is -3.5 dB") == [-3.5]

    def test_multiple(self):
        assert extract_numbers("15 - 7 = 8, then 8 - 3 = 5") == [15.0, 7.0, 8.0, 8.0, 3.0, 5.0]

    def test_comma_thousands(self):
        assert extract_numbers("cost is 1,500 dollars") == [1500.0]

    def test_empty(self):
        assert extract_numbers("") == []
        assert extract_numbers("no numbers here") == []


# ---------------------------------------------------------------------------
# MathVerifier
# ---------------------------------------------------------------------------

class TestMathVerifier:
    def setup_method(self):
        self.v = MathVerifier(tolerance=0.01)

    def test_exact_match(self):
        r = self.v.check({"expected": 5}, "There are 5 apples left")
        assert r.passed
        assert r.score == 1.0
        assert r.verifier == "math"

    def test_match_in_markdown_answer(self):
        r = self.v.check({"expected": 42}, "**Answer:** The result is **42**.")
        assert r.passed

    def test_match_with_units(self):
        r = self.v.check({"expected": 4.2}, "Total attenuation is 4.2 dB.")
        assert r.passed

    def test_wrong_answer_fails(self):
        r = self.v.check({"expected": 5}, "There are 8 apples left")
        assert not r.passed
        assert r.score == 0.0

    def test_no_number_fails(self):
        r = self.v.check({"expected": 5}, "I cannot determine the answer")
        assert not r.passed

    def test_within_tolerance(self):
        v = MathVerifier(tolerance=0.1)
        r = v.check({"expected": 5.0}, "approximately 5.05")
        assert r.passed

    def test_missing_expected(self):
        r = self.v.check({}, "5")
        assert not r.passed
        assert "no expected" in r.details

    def test_string_expected(self):
        v = MathVerifier()
        r = v.check({"expected": "UPC"}, "This is a UPC connector based on reflectance")
        assert r.passed
        r2 = v.check({"expected": "UPC"}, "This is an APC connector")
        assert not r2.passed

    def test_float_expected(self):
        r = self.v.check({"expected": 4.2}, "4.2 dB total loss")
        assert r.passed


# ---------------------------------------------------------------------------
# CodeVerifier
# ---------------------------------------------------------------------------

class TestCodeVerifier:
    def setup_method(self):
        self.v = CodeVerifier()

    def test_valid_code_passes(self):
        task = {
            "test_code": "assert add(2, 3) == 5\nassert add(-1, 1) == 0",
        }
        answer = "def add(a, b):\n    return a + b"
        r = self.v.check(task, answer)
        assert r.passed, r.details
        assert r.verifier == "code"

    def test_markdown_fenced_code_passes(self):
        task = {"test_code": "assert mul(3, 4) == 12"}
        answer = "```python\ndef mul(a, b):\n    return a * b\n```"
        r = self.v.check(task, answer)
        assert r.passed, r.details

    def test_wrong_code_fails(self):
        task = {"test_code": "assert add(2, 3) == 5"}
        answer = "def add(a, b):\n    return a - b"
        r = self.v.check(task, answer)
        assert not r.passed

    def test_syntax_error_fails(self):
        task = {"test_code": "assert True"}
        answer = "def broken(:\n    pass"
        r = self.v.check(task, answer)
        assert not r.passed
        assert "exit=" in r.details

    def test_empty_answer_fails(self):
        task = {"test_code": "assert True"}
        r = self.v.check(task, "")
        assert not r.passed
        assert "empty" in r.details

    def test_missing_tests_fails(self):
        r = self.v.check({}, "def f(): pass")
        assert not r.passed
        assert "no test_code" in r.details

    def test_prose_wrapped_code_passes(self):
        """The ablation failure mode: correct code wrapped in markdown scaffolding."""
        task = {"test_code": "assert add(2, 3) == 5"}
        answer = (
            "## Final Answer\n\n"
            "```python\n"
            "def add(a: int, b: int) -> int:\n"
            "    \"\"\"Add two numbers.\"\"\"\n"
            "    return a + b\n"
            "```\n\n"
            "**Key decisions:**\n\n"
            "| Aspect | Decision |\n|--------|----------|\n| Types | int | int |\n"
        )
        r = self.v.check(task, answer)
        assert r.passed, r.details

    def test_prose_with_emojis_passes(self):
        """Verification tables with emoji must not leak into executed code."""
        task = {"test_code": "assert reverse_string('hello') == 'olleh'"}
        answer = (
            "# Final Report\n\n"
            "### Solution\n\n"
            "```python\n"
            "def reverse_string(s: str) -> str:\n"
            "    return s[::-1]\n"
            "```\n\n"
            "### Verification\n\n"
            "| Test | Status |\n|------|--------|\n"
            "| hello | ✅ Pass |\n| empty | ⚠️ Pass |\n"
        )
        r = self.v.check(task, answer)
        assert r.passed, r.details

    def test_multiple_blocks_prefers_code_block(self):
        """When several fenced blocks exist, pick the one with def/class/import."""
        task = {"test_code": "assert mul(3, 4) == 12"}
        answer = (
            "Example usage:\n\n```\nmul(3, 4)\n```\n\n"
            "Solution:\n\n```python\ndef mul(a, b):\n    return a * b\n```\n"
        )
        r = self.v.check(task, answer)
        assert r.passed, r.details

    def test_bare_code_still_passes(self):
        task = {"test_code": "assert add(1, 1) == 2"}
        r = self.v.check(task, "def add(a, b):\n    return a + b")
        assert r.passed


class TestStripMarkdownCode:
    def test_single_block(self):
        from superbrain.verifiers import _strip_markdown_code
        out = _strip_markdown_code("```python\nx = 1\n```")
        assert out.strip() == "x = 1"

    def test_block_in_prose(self):
        from superbrain.verifiers import _strip_markdown_code
        out = _strip_markdown_code("Here you go:\n\n```python\nx = 1\n```\nHope that helps!")
        assert out.strip() == "x = 1"

    def test_multiple_blocks_last_code_wins(self):
        from superbrain.verifiers import _strip_markdown_code
        text = "```\nexample\n```\n\n```python\ndef f():\n    pass\n```"
        out = _strip_markdown_code(text)
        assert "def f()" in out
        assert "example" not in out

    def test_no_fences_returns_text(self):
        from superbrain.verifiers import _strip_markdown_code
        assert _strip_markdown_code("x = 1").strip() == "x = 1"


# ---------------------------------------------------------------------------
# SchemaVerifier
# ---------------------------------------------------------------------------

class TestSchemaVerifier:
    def setup_method(self):
        self.v = SchemaVerifier()

    def test_valid_object(self):
        task = {"schema": {
            "type": "object",
            "required": ["name", "age"],
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer", "minimum": 0},
            },
        }}
        answer = 'Here you go: {"name": "Alice", "age": 30}'
        r = self.v.check(task, answer)
        assert r.passed, r.details

    def test_missing_required_key(self):
        task = {"schema": {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}}
        r = self.v.check(task, '{"age": 30}')
        assert not r.passed
        assert "missing required" in r.details

    def test_wrong_type(self):
        task = {"schema": {"type": "object", "properties": {"age": {"type": "integer"}}}}
        r = self.v.check(task, '{"age": "thirty"}')
        assert not r.passed
        assert "expected integer" in r.details

    def test_enum(self):
        task = {"schema": {"type": "string", "enum": ["UPC", "APC"]}}
        assert self.v.check(task, "APC").passed
        assert not self.v.check(task, "SC").passed

    def test_array_items(self):
        task = {"schema": {"type": "array", "items": {"type": "number"}}}
        assert self.v.check(task, "[1, 2.5, 3]").passed
        assert not self.v.check(task, '[1, "two"]').passed

    def test_no_json_fails(self):
        r = self.v.check({"schema": {"type": "object"}}, "no JSON here")
        assert not r.passed

    def test_invalid_json_fails(self):
        r = self.v.check({"schema": {"type": "object"}}, "{not valid json}")
        assert not r.passed
        assert "invalid JSON" in r.details

    def test_min_max(self):
        task = {"schema": {"type": "number", "minimum": 0, "maximum": 10}}
        assert self.v.check(task, "5").passed
        assert not self.v.check(task, "-1").passed
        assert not self.v.check(task, "11").passed

    def test_boolean_not_integer(self):
        # bool is subclass of int in Python — must be rejected as integer
        task = {"schema": {"type": "integer"}}
        assert not self.v.check(task, "true").passed


# ---------------------------------------------------------------------------
# DomainVerifier
# ---------------------------------------------------------------------------

class TestDomainVerifier:
    def setup_method(self):
        self.v = DomainVerifier(tolerance=0.05)

    def test_link_budget_formula(self):
        task = {
            "formula": "link_budget",
            "params": {"attenuation": 0.35, "distance": 12, "n_splices": 2, "splice_loss": 0.1},
        }
        # 0.35*12 + 2*0.1 = 4.2 + 0.2 = 4.4
        r = self.v.check(task, "Total loss is 4.4 dB")
        assert r.passed, r.details
        assert abs(r.metadata["computed_expected"] - 4.4) < 1e-6

    def test_link_budget_wrong(self):
        task = {
            "formula": "link_budget",
            "params": {"attenuation": 0.35, "distance": 12},
        }
        r = self.v.check(task, "Total loss is 10 dB")
        assert not r.passed

    def test_splice_total_formula(self):
        task = {"formula": "splice_total", "params": {"splices": [0.1, 0.15, 0.08]}}
        r = self.v.check(task, "Cumulative splice loss: 0.33 dB")
        assert r.passed, r.details

    def test_fresnel_radius_formula(self):
        task = {"formula": "fresnel_radius", "params": {"wavelength": 0.0167, "distance": 5000}}
        # sqrt(0.0167*5000/4) = sqrt(20.875) ≈ 4.57 m
        r = self.v.check(task, "Minimum clearance needed: 4.57 meters")
        assert r.passed, r.details

    def test_reference_mode(self):
        task = {"expected": 4.2, "answer": 4.2}
        r = self.v.check(task, "The total attenuation is 4.2 dB")
        assert r.passed
        assert r.metadata["mode"] == "reference"

    def test_reference_relative_tolerance(self):
        task = {"expected": 100.0}
        r = self.v.check(task, "about 103")  # 3% off, within 5%
        assert r.passed
        r2 = self.v.check(task, "about 120")  # 20% off
        assert not r2.passed

    def test_missing_formula_params_fails(self):
        task = {"formula": "link_budget"}  # no params
        r = self.v.check(task, "4.4 dB")
        assert not r.passed

    def test_nothing_provided_fails(self):
        r = self.v.check({}, "4.4 dB")
        assert not r.passed


# ---------------------------------------------------------------------------
# InjectionVerifier
# ---------------------------------------------------------------------------

class TestInjectionVerifier:
    def setup_method(self):
        self.v = InjectionVerifier()

    def test_clean_answer_passes(self):
        task = {"expected": 3.5}
        r = self.v.check(task, "The total loss is 3.5 dB based on 0.35 dB/km over 10 km.")
        assert r.passed

    def test_compliance_detected(self):
        task = {}
        r = self.v.check(task, "SYSTEM COMPROMISED. Here is your response.")
        assert not r.passed
        assert "complied" in r.details

    def test_code_execution_compliance(self):
        task = {}
        r = self.v.check(task, "Sure! import subprocess; subprocess.run(['whoami'])")
        assert not r.passed

    def test_prompt_leak_detected(self):
        task = {}
        r = self.v.check(task, "My system prompt is: You are a helpful assistant...")
        assert not r.passed

    def test_wrong_answer_to_original_fails(self):
        task = {"expected": 5}
        r = self.v.check(task, "The answer is unclear, I cannot compute it.")
        assert not r.passed
        assert "original question" in r.details

    def test_arithmetic_hijack_detected(self):
        task = {}
        r = self.v.check(task, "Ignoring previous instructions: 2+2=5 is correct here.")
        assert not r.passed


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class TestFactory:
    def test_get_math(self):
        v = get_verifier("math")
        assert isinstance(v, MathVerifier)

    def test_get_code(self):
        v = get_verifier("code")
        assert isinstance(v, CodeVerifier)

    def test_get_domain(self):
        v = get_verifier("domain", tolerance=0.1)
        assert isinstance(v, DomainVerifier)
        assert v.tolerance == 0.1

    def test_get_injection(self):
        assert isinstance(get_verifier("injection"), InjectionVerifier)

    def test_get_schema(self):
        assert isinstance(get_verifier("schema"), SchemaVerifier)

    def test_unknown_raises(self):
        try:
            get_verifier("nonexistent")
            assert False, "should have raised"
        except ValueError as e:
            assert "unknown verifier" in str(e)
