# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Contract tests for the Hermes context-engine plugin."""

from __future__ import annotations

import json

from agent.context_engine import ContextEngine
from plugin import DecomposeEngine  # noqa: E402  (path set in conftest)


class TestPluginContract:
    def test_is_context_engine_subclass(self):
        e = DecomposeEngine()
        assert isinstance(e, ContextEngine)

    def test_name_matches_config_key(self):
        assert DecomposeEngine.name == "decompose"

    def test_should_compress_is_false(self):
        assert DecomposeEngine.should_compress(DecomposeEngine()) is False

    def test_compress_is_noop(self):
        msgs = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
        assert DecomposeEngine.compress(DecomposeEngine(), msgs) == msgs

    def test_system_prompt_block_nonempty(self):
        assert DecomposeEngine.system_prompt_block(DecomposeEngine())

    def test_get_tool_schemas_has_decompose_issue(self):
        schemas = DecomposeEngine.get_tool_schemas(DecomposeEngine())
        names = [s["name"] for s in schemas]
        assert names == ["decompose_issue"]
        assert "issue" in schemas[0]["parameters"]["required"]


class TestToolCallPaths:
    def test_empty_issue_returns_structured_error(self):
        e = DecomposeEngine()
        out = json.loads(e.handle_tool_call("decompose_issue", {"issue": ""}))
        assert "error" in out
        assert out.get("resolved") is not True

    def test_unknown_tool_returns_structured_error(self):
        e = DecomposeEngine()
        out = json.loads(e.handle_tool_call("nonexistent", {}))
        assert "error" in out

    def test_handle_tool_call_returns_json_string(self):
        e = DecomposeEngine()
        out = e.handle_tool_call("decompose_issue", {"issue": "x"})
        assert isinstance(out, str)
        json.loads(out)  # must parse
