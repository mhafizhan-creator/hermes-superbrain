# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for the explicit default mode + engine/path marker (Review After Improvement Plan).

Pure-Python — no model, no LM Studio. Uses the offline engine so the suite runs
on any machine. The `path` field is stamped before any model call, so it is set
even when the model is unreachable.
"""
from __future__ import annotations

import pytest

from superbrain.reasoning import ReasoningEngine


def _offline_engine() -> ReasoningEngine:
    eng = ReasoningEngine()
    eng._offline_only = True  # deterministic, no model needed
    return eng


def test_default_mode_is_single_pass():
    """reason() with no arguments uses mode="single_pass" and stamps path."""
    eng = _offline_engine()
    result = eng.reason("What is 2 + 2?")
    assert result.path == "single_pass", f"expected path='single_pass', got {result.path!r}"
    assert result.effort == "none", f"expected effort='none', got {result.effort!r}"


def test_thinking_mode_wires_reasoning_effort():
    """mode="thinking" sets path="thinking" and enables reasoning_effort passthrough."""
    eng = _offline_engine()
    result = eng.reason("Explain OTDR splice loss.", mode="thinking")
    assert result.path == "thinking", f"expected path='thinking', got {result.path!r}"
    assert eng._reasoning_effort == "high", f"expected reasoning_effort='high', got {eng._reasoning_effort!r}"


def test_pipeline_mode_stamps_path():
    """mode="explain" stamps path="explain@high" with effort="high"."""
    eng = _offline_engine()
    result = eng.reason("Design a fiber link.", mode="explain", effort="high")
    assert result.path == "explain@high", f"expected path='explain@high', got {result.path!r}"
    assert result.effort == "high", f"expected effort='high', got {result.effort!r}"


def test_custom_mode_stamps_path():
    """An arbitrary mode string is stamped verbatim as path."""
    eng = _offline_engine()
    result = eng.reason("hello", mode="custom_engine")
    assert result.path == "custom_engine", f"expected path='custom_engine', got {result.path!r}"


def test_effort_rejected_on_non_explain_mode():
    """effort is only valid for mode='explain'; rejected otherwise."""
    eng = _offline_engine()
    with pytest.raises(ValueError, match="effort is only valid for mode='explain'"):
        eng.reason("hello", mode="single_pass", effort="high")
    with pytest.raises(ValueError, match="effort is only valid for mode='explain'"):
        eng.reason("hello", mode="thinking", effort="medium")


def test_explain_mode_accepts_effort():
    """mode='explain' accepts effort values and stamps path accordingly."""
    eng = _offline_engine()
    result = eng.reason("Design a link.", mode="explain", effort="low")
    assert result.path == "explain@low", f"expected path='explain@low', got {result.path!r}"
    assert result.effort == "low", f"expected effort='low', got {result.effort!r}"
    result = eng.reason("Design a link.", mode="explain", effort="medium")
    assert result.path == "explain@medium", f"expected path='explain@medium', got {result.path!r}"
    assert result.effort == "medium", f"expected effort='medium', got {result.effort!r}"
