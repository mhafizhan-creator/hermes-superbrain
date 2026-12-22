"""Compare thinking vs single_pass on the 45-item eval set.

Runs both configs at temperature 0, scores with verify_item,
and reports accuracy, per-dataset breakdown, latency, and reasoning tokens.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from superbrain.reasoning import ReasoningEngine
from evals.run_eval import verify_item, load_dataset

DATASETS = ["math_gsm8k", "code_unit_tests", "domain_fiber", "injection"]


def run_config(eng: ReasoningEngine, mode: str, effort: str | None, datasets: list[str]):
    results = {}
    total_correct = 0
    total_items = 0
    total_latency = 0.0
    total_tokens = 0

    for ds in datasets:
        items = load_dataset(ds)
        ds_correct = 0
        ds_total = 0
        ds_latency = 0.0
        ds_tokens = 0

        for item in items:
            question = item["question"]
            start = time.time()
            error = None
            try:
                result = eng.reason(
                    question,
                    mode=mode,
                    provider="auto",
                    temperature=0.0,
                )
                latency_ms = (time.time() - start) * 1000
                actual = result.answer
                correct, error = verify_item(ds, item, actual)

                ds_correct += int(correct)
                ds_total += 1
                ds_latency += latency_ms
                ds_tokens += result.reasoning_tokens
                total_correct += int(correct)
                total_items += 1
                total_latency += latency_ms
                total_tokens += result.reasoning_tokens
            except Exception as exc:
                ds_total += 1
                total_items += 1
                if error is None:
                    error = str(exc)

        results[ds] = {
            "correct": ds_correct,
            "total": ds_total,
            "latency_ms": ds_latency,
            "tokens": ds_tokens,
        }

    return results, total_correct, total_items, total_latency, total_tokens


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _safe_pct(a: float, b: float) -> float:
    return a / b * 100 if b else 0.0


def main() -> None:
    eng = ReasoningEngine()

    print("=" * 60)
    print("thinking vs single_pass comparison (45 items, temperature 0)")
    print("=" * 60)
    print()

    # single_pass
    print("Running single_pass...")
    sp_results, sp_correct, sp_total, sp_latency, sp_tokens = run_config(
        eng, "single_pass", None, DATASETS
    )
    print(f"  single_pass: {sp_correct}/{sp_total} = {_safe_pct(sp_correct, sp_total):.1f}%")
    print(f"  avg latency: {_safe_div(sp_latency, sp_total):.0f}ms")
    print(f"  avg reasoning tokens: {_safe_div(sp_tokens, sp_total):.0f}")
    print()
    for ds in DATASETS:
        r = sp_results[ds]
        print(f"  {ds}: {r['correct']}/{r['total']} = {_safe_pct(r['correct'], r['total']):.1f}%  avg latency {_safe_div(r['latency_ms'], r['total']):.0f}ms")
    print()

    # thinking
    print("Running thinking...")
    th_results, th_correct, th_total, th_latency, th_tokens = run_config(
        eng, "thinking", None, DATASETS
    )
    print(f"  thinking: {th_correct}/{th_total} = {_safe_pct(th_correct, th_total):.1f}%")
    print(f"  avg latency: {_safe_div(th_latency, th_total):.0f}ms")
    print(f"  avg reasoning tokens: {_safe_div(th_tokens, th_total):.0f}")
    print()

    print("=" * 60)
    print("COMPARISON")
    print("=" * 60)
    print(f"single_pass:  {sp_correct}/{sp_total} = {_safe_pct(sp_correct, sp_total):.1f}%  avg {_safe_div(sp_latency, sp_total):.0f}ms  {_safe_div(sp_tokens, sp_total):.0f} reasoning tokens/item")
    print(f"thinking:     {th_correct}/{th_total} = {_safe_pct(th_correct, th_total):.1f}%  avg {_safe_div(th_latency, th_total):.0f}ms  {_safe_div(th_tokens, sp_total):.0f} reasoning tokens/item")
    diff = th_correct - sp_correct
    print(f"Difference:   {diff:+d} items ({_safe_pct(th_correct, sp_total) - _safe_pct(sp_correct, sp_total):+.1f}pp)")
    print(f"Latency overhead: {_safe_div(th_latency, sp_latency):.1f}x")
    print()

    # Per-dataset comparison
    for ds in DATASETS:
        sp = sp_results[ds]
        th = th_results[ds]
        sp_acc = _safe_pct(sp["correct"], sp["total"])
        th_acc = _safe_pct(th["correct"], th["total"])
        diff_acc = th_acc - sp_acc
        diff_lat = _safe_div(th["latency_ms"], th["total"]) - _safe_div(sp["latency_ms"], sp["total"])
        print(f"{ds:18s} single_pass: {sp_acc:5.1f}%  thinking: {th_acc:5.1f}%  diff: {diff_acc:+5.1f}pp  latency: {diff_lat:+.0f}ms/item")


if __name__ == "__main__":
    main()
