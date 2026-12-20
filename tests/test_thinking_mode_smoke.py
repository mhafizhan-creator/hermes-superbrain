# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Smoke test for mode="thinking" — verifies LM Studio returns reasoning tokens.

Skips gracefully when LM Studio is not running. When reachable, asserts that
reasoning_tokens > 0 so we know thinking mode is actually engaged (not just a
relabelled single_pass).
"""
from __future__ import annotations

import pytest

from superbrain.reasoning import ReasoningEngine


def test_thinking_mode_smoke():
    """mode="thinking" must produce reasoning_tokens > 0 via LM Studio."""
    eng = ReasoningEngine()
    eng._offline_only = False  # attempt real LM Studio call
    try:
        result = eng.reason(
            "Explain why OTDR traces show a gainer at a splice point.",
            mode="thinking",
            effort="high",
        )
    except Exception as exc:  # LM Studio unreachable → skip, don't fail
        pytest.skip(f"LM Studio not reachable: {exc}")
    assert result.path == "thinking", f"expected path='thinking', got {result.path!r}"
    assert (
        result.reasoning_tokens > 0
    ), f"thinking mode produced {result.reasoning_tokens} reasoning tokens; thinking may be off"
