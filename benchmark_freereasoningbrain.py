"""FreeReasoningBrain benchmark — tests every feature and reports status."""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, r"C:\Users\User\hermes-superbrain-work")

results: list[dict] = []

def bench(name: str, fn, timeout_s: float = 30.0) -> dict:
    start = time.time()
    try:
        fn()
        elapsed = time.time() - start
        results.append({"name": name, "status": "PASS", "seconds": round(elapsed, 3), "error": None})
        print(f"  [PASS] {name} ({elapsed:.3f}s)", flush=True)
    except Exception as exc:
        elapsed = time.time() - start
        results.append({"name": name, "status": "FAIL", "seconds": round(elapsed, 3), "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        print(f"  [FAIL] {name} ({elapsed:.3f}s): {type(exc).__name__}: {str(exc)[:200]}", flush=True)
    return results[-1]

# ---------------------------------------------------------------------------
# Test functions
# ---------------------------------------------------------------------------
def test_imports():
    from superbrain.reasoning import ReasoningEngine, EFFORT_GATES, NEON_TOKEN_POOL
    from superbrain.memory_bridge import MemoryBridge, COLLECTION, TAGS
    from superbrain.tool_sandbox import SandboxedTool, execute_python, SandboxResult
    from superbrain.debate_orchestrator import DebateOrchestrator, AGENT_PERSPECTIVES
    from superbrain.output_formatter import format_result, format_summary
    assert EFFORT_GATES["none"] == ("report",)
    assert NEON_TOKEN_POOL == 1_048_576
    assert COLLECTION == "free_reasoning_traces"
    assert len(AGENT_PERSPECTIVES) == 5

def test_engine_creation():
    from superbrain.reasoning import ReasoningEngine
    eng = ReasoningEngine()
    assert eng.local_url
    assert eng.model
    assert eng.cloud_provider
    assert eng.memory is not None
    assert eng.sandbox is not None

def test_detect_backend():
    from superbrain.reasoning import ReasoningEngine
    eng = ReasoningEngine()
    detected = eng.detect_backend()
    assert "provider" in detected
    assert isinstance(detected["provider"], str) and len(detected["provider"]) > 0

def test_reason_none():
    from superbrain.reasoning import ReasoningEngine
    eng = ReasoningEngine()
    result = eng.reason("Explain why fiber attenuation increases at splice points", effort="none", provider="offline")
    assert result.answer
    assert result.reasoning_tokens > 0
    assert result.provider == "offline"
    assert "report" in result.gates

def test_reason_high():
    from superbrain.reasoning import ReasoningEngine
    eng = ReasoningEngine()
    result = eng.reason("Design a 12km fault-tolerant FTTH split architecture", effort="high", provider="offline")
    assert result.answer
    assert result.reasoning_tokens > 0

def test_reason_xhigh():
    from superbrain.reasoning import ReasoningEngine
    eng = ReasoningEngine()
    result = eng.reason("What causes OTDR dead zone at fiber launch?", effort="xhigh", provider="offline")
    assert result.answer
    assert result.token_budget is not None
    assert "attack" in result.gates

def test_reason_tool_call():
    from superbrain.reasoning import ReasoningEngine
    eng = ReasoningEngine()
    tools = [eng.sandbox.tool_definition()]
    result = eng.reason(
        "Calculate total loss for a 10km fiber span with 0.35dB/km attenuation and 2 splices at 0.1dB each",
        effort="medium", provider="offline", tools=tools,
    )
    assert result.answer
    assert result.token_budget is not None

def test_sandbox_basic():
    from superbrain.tool_sandbox import SandboxedTool
    sb = SandboxedTool()
    r = sb.execute("print(40 + 2)")
    assert r.returncode == 0
    assert "42" in r.stdout

def test_sandbox_calculation():
    from superbrain.tool_sandbox import SandboxedTool
    sb = SandboxedTool()
    r = sb.execute("import math; print(math.sqrt(144)); print([x*x for x in range(5)])")
    assert r.returncode == 0
    assert "12.0" in r.stdout
    assert "[0, 1, 4, 9, 16]" in r.stdout

def test_sandbox_blocked():
    from superbrain.tool_sandbox import SandboxedTool
    sb = SandboxedTool()
    r = sb.execute("import subprocess; print(subprocess.run(['whoami']))")
    assert r.returncode != 0  # blocked by AST check

def test_memory_bridge_init():
    from superbrain.memory_bridge import MemoryBridge, COLLECTION
    mb = MemoryBridge()
    assert mb is not None
    assert COLLECTION == "free_reasoning_traces"

def test_memory_save_noop():
    from superbrain.memory_bridge import MemoryBridge
    mb = MemoryBridge()
    key = mb.save_trace("test issue", "medium", {"answer": "x", "gates": ["report"], "rlvr_scores": {"report": 0.9}}, "offline", "m")
    assert key is None or isinstance(key, str)

def test_memory_search_noop():
    from superbrain.memory_bridge import MemoryBridge
    mb = MemoryBridge()
    traces = mb.search_traces("test", limit=3)
    assert isinstance(traces, list)

def test_memory_inject():
    from superbrain.memory_bridge import MemoryBridge
    mb = MemoryBridge()
    out = mb.inject_memory("test issue", "prior context")
    assert "prior context" in out or "Cross-Session" in out

def test_format_result():
    from superbrain.reasoning import ReasoningResult
    from superbrain.output_formatter import format_result, format_summary
    result = ReasoningResult(
        issue="test", effort="medium",
        thinking=[{"gate": "scope", "thinking": "test thinking", "rlvr_score": 0.9, "latent_passes": 2}],
        answer="test answer", reasoning_tokens=100, gates=["scope", "report"],
        model="test", provider="offline", signature="abc123",
        rlvr_scores={"scope": 0.9, "report": 0.95},
        token_budget={"used": 100, "total": 1048576, "thinking_tokens": 50, "output_tokens": 50, "input_tokens": 10},
        prefix_cache_hits=1, lean_savings=200, decode_hops=1,
        ipi_events=[{"gate": "scope", "call_id": "call_0", "tool": "execute_python"}],
    )
    md = format_result(result)
    assert "## Answer" in md
    assert "test answer" in md
    assert "🟢 High" in md
    s = format_summary(result)
    assert "effort=medium" in s

def test_debate_orchestrator():
    from superbrain.reasoning import ReasoningEngine
    from superbrain.debate_orchestrator import DebateOrchestrator
    eng = ReasoningEngine()
    orch = DebateOrchestrator(eng, n_agents=2)
    d = orch.debate("What is 2+2?", effort="none", provider="offline")
    assert d["consensus_answer"]
    assert "consensus_score" in d
    assert "winner_agent" in d
    assert len(d["agent_results"]) == 2

def test_wsgi_import():
    from superbrain.wsgi import SuperbrainApp
    app = SuperbrainApp()
    assert app.router is not None
    assert app.reasoning is not None
    assert app.debate_orchestrator is not None
    assert app.sandbox is not None

# ---------------------------------------------------------------------------
# Run benchmarks 5 times in a row
# ---------------------------------------------------------------------------
print("Running benchmark 5 iterations...\n")

test_list = [
    ("1. Imports (all 5 modules)", test_imports),
    ("2. ReasoningEngine creation", test_engine_creation),
    ("3. detect_backend()", test_detect_backend),
    ("4. reason() effort=none (offline)", test_reason_none),
    ("5. reason() effort=high (offline)", test_reason_high),
    ("6. reason() effort=xhigh (offline)", test_reason_xhigh),
    ("7. reason() with tool call (offline)", test_reason_tool_call),
    ("8. Sandbox basic execution", test_sandbox_basic),
    ("9. Sandbox math calculation", test_sandbox_calculation),
    ("10. Sandbox blocked import (subprocess)", test_sandbox_blocked),
    ("11. Memory bridge init", test_memory_bridge_init),
    ("12. Memory bridge save_trace (no-op)", test_memory_save_noop),
    ("13. Memory bridge search_traces (no-op)", test_memory_search_noop),
    ("14. Memory bridge inject_memory", test_memory_inject),
    ("15. Output formatter", test_format_result),
    ("16. Debate orchestrator (2 agents, effort=none)", test_debate_orchestrator),
    ("17. WSGI SuperbrainApp creation", test_wsgi_import),
]

for iteration in range(5):
    print(f"--- Iteration {iteration + 1}/5 ---")
    for name, fn in test_list:
        bench(name, fn)

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("BENCHMARK REPORT — FreeReasoningBrain (5x iteration)")
print("=" * 60)

passed = sum(1 for r in results if r["status"] == "PASS")
failed = sum(1 for r in results if r["status"] == "FAIL")
total = len(results)
total_time = sum(r["seconds"] for r in results)

# Aggregate per-test-name across iterations
from collections import defaultdict
agg: dict[str, list[dict]] = defaultdict(list)
for r in results:
    agg[r["name"]].append(r)

print("\nPer-test results across 5 iterations:")
print("-" * 60)
for name in sorted(agg.keys()):
    runs = agg[name]
    n_pass = sum(1 for r in runs if r["status"] == "PASS")
    n_fail = sum(1 for r in runs if r["status"] == "FAIL")
    max_t = max(r["seconds"] for r in runs)
    min_t = min(r["seconds"] for r in runs)
    avg_t = sum(r["seconds"] for r in runs) / len(runs)
    errors = [r["error"] for r in runs if r["error"]]
    err_str = f" | last error: {errors[-1][:100]}" if errors else ""
    print(f"  {name:<45} {n_pass}/5 pass | min={min_t}s max={max_t}s avg={avg_t:.3f}s{err_str}")

print("-" * 60)
print(f"Total runs:    {total}")
print(f"Total passed:  {passed}")
print(f"Total failed:  {failed}")
print(f"Total time:    {total_time:.2f}s")
print("=" * 60)

# Write JSON report
report = {
    "iterations": 5,
    "total_runs": total,
    "passed": passed,
    "failed": failed,
    "seconds": round(total_time, 2),
    "aggregate": {
        name: {
            "passed": sum(1 for r in runs if r["status"] == "PASS"),
            "failed": sum(1 for r in runs if r["status"] == "FAIL"),
            "min_seconds": round(min(r["seconds"] for r in runs), 3),
            "max_seconds": round(max(r["seconds"] for r in runs), 3),
            "avg_seconds": round(sum(r["seconds"] for r in runs) / len(runs), 3),
        }
        for name, runs in agg.items()
    },
    "results": results,
}
with open(r"C:\Users\User\hermes-superbrain-work\benchmark_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(f"\nReport saved to: C:/Users/User/hermes-superbrain-work/benchmark_report.json")
