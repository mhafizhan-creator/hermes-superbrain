"""Compare single_pass_plain vs single_pass_tools on the 30 draft calculation items.

Runs both configs at temperature 0, scores with calc_items.score,
and reports accuracy, paired counts (b, c, p-value), latency, badge mix,
and FINAL-line presence rate.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _safe_pct(a: float, b: float) -> float:
    return a / b * 100 if b else 0.0

sys.path.insert(0, str(Path(__file__).parent))

from superbrain.tool_loop import run_with_tools, run_plain, LMStudioClient
from superbrain.calc_items import score as calc_score

ITEMS_PATH = Path(__file__).parent.parent / "evals" / "datasets" / "fiber_calc_draft.jsonl"


def load_items() -> list[dict]:
    items = []
    with open(ITEMS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main() -> None:
    items = load_items()
    print(f"Loaded {len(items)} calculation items from {ITEMS_PATH}")
    print()

    client = LMStudioClient(model="qwen3.8-4b-distill")

    no_tool_correct = 0
    tools_correct = 0
    both_correct = 0
    both_wrong = 0
    b = 0  # no_tool wrong, tools right
    c = 0  # no_tool right, tools wrong
    p = 0  # both same (both right or both wrong)
    no_tool_latency = []
    tools_latency = []
    badge_counts: dict[str, int] = {}
    tool_call_counts: dict[str, int] = {}
    no_tool_final_count = 0
    tools_final_count = 0

    for i, item in enumerate(items):
        question = item["question"]
        reference = item["reference"]
        tolerance = item["tolerance"]
        item_id = item["id"]

        # --- No tools (plain, same FINAL: prompt) ---
        start = time.time()
        result_no_tools = run_plain(client, question, temperature=0.0)
        no_tool_latency.append((time.time() - start) * 1000)
        no_tool_answer = result_no_tools.answer
        no_tool_ok = calc_score(item, no_tool_answer)
        no_tool_has_final = result_no_tools.final is not None
        if no_tool_has_final:
            no_tool_final_count += 1

        # --- With tools ---
        start = time.time()
        loop_result = run_with_tools(client, question, max_rounds=3, temperature=0.0)
        tools_latency.append((time.time() - start) * 1000)
        tools_answer = loop_result.answer
        tools_ok = calc_score(item, tools_answer)
        tools_has_final = loop_result.final is not None
        if tools_has_final:
            tools_final_count += 1

        badge = loop_result.badge
        badge_counts[badge] = badge_counts.get(badge, 0) + 1
        for tc in loop_result.tool_calls:
            tname = tc["tool"]
            tool_call_counts[tname] = tool_call_counts.get(tname, 0) + 1

        if no_tool_ok:
            no_tool_correct += 1
        if tools_ok:
            tools_correct += 1

        if no_tool_ok and tools_ok:
            both_correct += 1
            p += 1
        elif not no_tool_ok and not tools_ok:
            both_wrong += 1
            p += 1
        elif not no_tool_ok and tools_ok:
            b += 1
        elif no_tool_ok and not tools_ok:
            c += 1

        print(f"[{i+1:2d}/{len(items)}] {item_id}")
        final_marker = "FINAL" if no_tool_has_final else "no-FINAL"
        print(f"  no_tools:   {'OK  ' if no_tool_ok else 'FAIL'} [{final_marker}]  {no_tool_answer[:70]}")
        tools_marker = "FINAL" if tools_has_final else "no-FINAL"
        print(f"  tools:      {'OK  ' if tools_ok else 'FAIL'} [{tools_marker}] {tools_answer[:70]}  badge={badge} calls={[tc['tool'] for tc in loop_result.tool_calls]}")
        print()

    n = len(items)
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"No tools (plain):  {no_tool_correct}/{n} = {_safe_pct(no_tool_correct, n):.1f}%  avg latency {_safe_div(sum(no_tool_latency), n):.0f}ms  FINAL-line rate: {no_tool_final_count}/{n} = {_safe_pct(no_tool_final_count, n):.1f}%")
    print(f"With tools:        {tools_correct}/{n} = {_safe_pct(tools_correct, n):.1f}%  avg latency {_safe_div(sum(tools_latency), n):.0f}ms  FINAL-line rate: {tools_final_count}/{n} = {_safe_pct(tools_final_count, n):.1f}%")
    print()
    print(f"Both correct:  {both_correct}")
    print(f"Both wrong:    {both_wrong}")
    print(f"b (no_tool wrong, tools right): {b}")
    print(f"c (no_tool right, tools wrong): {c}")
    print(f"p (same result): {p}")
    print()
    print("Badge mix (tools config):")
    for badge, count in sorted(badge_counts.items()):
        print(f"  {badge}: {count}")
    print()
    print("Tool calls:")
    for name, count in sorted(tool_call_counts.items()):
        print(f"  {name}: {count}")
    print()
    print(f"McNemar: b={b}, c={c}")
    if b + c > 0:
        k = min(b, c)
        p_one_side = sum(math.comb(b + c, i) * (0.5 ** (b + c)) for i in range(k + 1))
        p_two = min(1.0, 2 * p_one_side)
        print(f"McNemar two-sided p-value: {p_two:.6f}")
    else:
        print("McNemar: n/a (no disagreements)")


if __name__ == "__main__":
    main()
