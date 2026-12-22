"""Nightly silent-change check (v1.1: #3).

Runs 10 fixed questions through answer() at temperature 0 and reports
results. Compares against a stored baseline to detect regressions from
model updates, prompt changes, or config drift.

Usage:
    python -m evals.silent_change_check --baseline evals/results/silent_baseline.jsonl
    python -m evals.silent_change_check --baseline evals/results/silent_baseline.jsonl --update-baseline
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from superbrain import tool_loop
from superbrain.answer import answer
from superbrain.fiber_toolkit import call_tool as fiber_call_tool
from superbrain.general_toolkit import call_tool as general_call_tool
from superbrain.tool_loop import LMStudioClient

# 10 fixed questions covering math, conversion, finance, reasoning
CHECK_QUESTIONS = [
    "What is 147 + 289?",
    "Convert 5 kilometers to miles.",
    "What is 15 percent of 240?",
    "Future value of $5000 at 6% annual rate for 8 years with annual compounding.",
    "What is the mean of [10, 20, 30, 40, 50]?",
    "How many days between 2026-01-01 and 2026-06-15?",
    "If all A are B, and all B are C, are all A necessarily C?",
    "What is the capital of Japan?",
    "Write a Python function to check if a string is a palindrome.",
    "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost?",
]


def run_check(client: LMStudioClient, use_general: bool = True) -> list[dict]:
    """Run all check questions and return per-question results."""
    tools = None
    call_tool_fn = fiber_call_tool
    if use_general:
        from superbrain.general_toolkit import TOOL_SCHEMAS as GEN_SCHEMAS
        tools = GEN_SCHEMAS
        call_tool_fn = general_call_tool

    results = []
    for i, question in enumerate(CHECK_QUESTIONS):
        start = time.perf_counter()
        try:
            ans = answer(
                client, question,
                model_id="qwen3.8-4b-distill",
                temperature=0.0,
                use_tools=use_general,
                tools=tools,
                call_tool_fn=call_tool_fn,
            )
            elapsed = time.perf_counter() - start
            results.append({
                "q": question,
                "badge": ans.badge,
                "footer": ans.footer,
                "latency_s": round(elapsed, 2),
                "final": ans.final,
                "text_preview": ans.text[:200],
                "ok": True,
            })
        except Exception as exc:  # noqa: BLE001
            results.append({
                "q": question,
                "error": str(exc),
                "ok": False,
            })
    return results


def load_baseline(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_baseline(path: Path, results: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")


def compare(baseline: list[dict], current: list[dict]) -> list[str]:
    """Compare baseline vs current. Returns list of drift messages."""
    drifts = []
    for b, c in zip(baseline, current):
        if not c.get("ok"):
            drifts.append(f"ERROR on: {c['q']} — {c.get('error')}")
            continue
        if b.get("badge") != c.get("badge"):
            drifts.append(
                f"Badge drift on '{c['q'][:50]}...': "
                f"{b.get('badge')} -> {c.get('badge')}"
            )
        if b.get("final") != c.get("final"):
            drifts.append(
                f"Final drift on '{c['q'][:50]}...': "
                f"{b.get('final')} -> {c.get('final')}"
            )
    return drifts


def main() -> None:
    ap = argparse.ArgumentParser(description="Nightly silent-change check")
    ap.add_argument("--baseline", default="evals/results/silent_baseline.jsonl")
    ap.add_argument("--update-baseline", action="store_true",
                    help="Overwrite baseline with current results")
    ap.add_argument("--fiber-tools", action="store_true",
                    help="Use fiber toolkit instead of general")
    args = ap.parse_args()

    client = LMStudioClient(model="qwen3.8-4b-distill")
    results = run_check(client, use_general=not args.fiber_tools)

    baseline_path = Path(args.baseline)
    baseline = load_baseline(baseline_path)

    if args.update_baseline or not baseline:
        save_baseline(baseline_path, results)
        print(f"Baseline saved ({len(results)} questions) to {baseline_path}")
    else:
        drifts = compare(baseline, results)
        if drifts:
            print("SILENT CHANGE DETECTED:")
            for d in drifts:
                print(f"  - {d}")
            sys.exit(1)
        else:
            print("No silent change detected. All 10 questions match baseline.")
            for r in results:
                print(f"  [{r['badge']:12}] {r['q'][:60]}... ({r['latency_s']}s)")


if __name__ == "__main__":
    main()
