# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for the explicit default mode + engine/path marker (Review #10 items 0-1).

Pure-Python — no model, no LM Studio. Uses the offline engine so the suite runs
on any machine. The `path` field is stamped before any model call, so it is set
even when the model is unreachable.
"""
from __future__ import annotations

from superbrain.reasoning import ReasoningEngine


def _offline_engine() -> ReasoningEngine:
    eng = ReasoningEngine()
    eng._offline_only = True  # deterministic, no model needed
    return eng


def test_default_mode_is_native_thinking():
    """reason() with no arguments uses mode="native_thinking" and stamps path."""
    eng = _offline_engine()
    result = eng.reason("What is 2 + 2?")
    assert result.path == "native_thinking", f"expected path='native_thinking', got {result.path!r}"
    assert result.effort == "none", f"expected effort='none', got {result.effort!r}"


def test_thinking_mode_wires_reasoning_effort():
    """mode="thinking" sets path="thinking" and enables reasoning_effort passthrough."""
    eng = _offline_engine()
    result = eng.reason("Explain OTDR splice loss.", mode="thinking")
    assert result.path == "thinking", f"expected path='thinking', got {result.path!r}"
    assert eng._reasoning_effort == "high", f"expected reasoning_effort='high', got {eng._reasoning_effort!r}"


def test_pipeline_mode_stamps_path():
    """mode="pipeline@high" stamps path="pipeline@high" with effort="high"."""
    eng = _offline_engine()
    result = eng.reason("Design a fiber link.", mode="pipeline@high", effort="high")
    assert result.path == "pipeline@high", f"expected path='pipeline@high', got {result.path!r}"
    assert result.effort == "high", f"expected effort='high', got {result.effort!r}"


def test_custom_mode_stamps_path():
    """An arbitrary mode string is stamped verbatim as path."""
    eng = _offline_engine()
    result = eng.reason("hello", mode="custom_engine")
    assert result.path == "custom_engine", f"expected path='custom_engine', got {result.path!r}"
