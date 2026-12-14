# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Integration tests for the standalone orchestrator against a mock server."""

from __future__ import annotations

import json

from mock_server import MockServer, SCENARIO
from tool.orchestrator import LLMClient, Orchestrator, decompose_issue, solve_subtask, synthesize


def _set_mode(mode: str) -> None:
    SCENARIO["mode"] = mode
    SCENARIO["first_synthesize_unresolved"] = False


class TestDecompose:
    def test_returns_dependency_ordered_subtasks(self):
        _set_mode("resolved")
        with MockServer() as srv:
            client = LLMClient(srv.base_url, "test-model")
            subs = decompose_issue(client, "Plan a launch.", max_subtasks=8)
        assert [s["id"] for s in subs] == ["a", "b"]
        assert subs[1]["depends_on"] == ["a"]
        assert all(s["acceptance_criteria"] for s in subs)

    def test_empty_when_unresolvable(self):
        _set_mode("resolved")
        SCENARIO["decompose_payload"] = {"overall_plan": "unresolvable", "subtasks": []}
        with MockServer() as srv:
            client = LLMClient(srv.base_url, "test-model")
            subs = decompose_issue(client, "Cannot decompose.")
        assert subs == []


class TestSolve:
    def test_uses_dependency_results(self):
        _set_mode("resolved")
        with MockServer() as srv:
            client = LLMClient(srv.base_url, "test-model")
            subs = decompose_issue(client, "Plan a launch.")
            results: dict = {}
            for st in subs:
                results[st["id"]] = solve_subtask(client, st, results)
        assert results["a"]["resolved"] is True
        assert results["a"]["solution"] == "solution for a"
        assert results["b"]["solution"] == "solution for b"


class TestSynthesize:
    def test_merges_into_final_answer(self):
        _set_mode("resolved")
        with MockServer() as srv:
            client = LLMClient(srv.base_url, "test-model")
            subs = decompose_issue(client, "Plan a launch.")
            results = {st["id"]: solve_subtask(client, st, {}) for st in subs}
            out = synthesize(client, "Plan a launch.", results)
        assert out["resolved"] is True
        assert out["final_answer"] == "final synthesized answer"
        assert out["gaps"] == []


class TestResolveEndToEnd:
    def test_resolved_in_one_pass(self):
        _set_mode("resolved")
        with MockServer() as srv:
            out = Orchestrator(srv.base_url, "test-model").resolve("Plan a launch.")
        assert out["resolved"] is True
        assert out["final_answer"] == "final synthesized answer"
        assert out["gaps"] == []
        assert out["depth"] == 0
        assert len(out["subtasks"]) == 2

    def test_redecomposes_unresolved_gaps(self):
        _set_mode("unresolved_then_resolved")
        SCENARIO["first_synthesize_unresolved"] = True
        with MockServer() as srv:
            out = Orchestrator(srv.base_url, "test-model", max_depth=3).resolve("Plan a launch.")
        assert out["resolved"] is True
        assert out["depth"] >= 1  # at least one re-decomposition round

    def test_hits_max_depth(self):
        _set_mode("max_depth")
        with MockServer() as srv:
            out = Orchestrator(srv.base_url, "test-model", max_depth=2).resolve("Plan a launch.")
        assert out["resolved"] is False
        assert out["depth"] == 2  # == max_depth, recursion stops at depth=max_depth
        assert out["gaps"]  # some gap reported

    def test_cannot_decompose(self):
        _set_mode("resolved")
        SCENARIO["decompose_payload"] = {"overall_plan": "unresolvable", "subtasks": []}
        with MockServer() as srv:
            out = Orchestrator(srv.base_url, "test-model").resolve("Cannot decompose.")
        assert out["resolved"] is False
        assert "could not be decomposed" in out["gaps"][0]
