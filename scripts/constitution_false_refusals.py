"""Constitution false-refusal tester.

Runs fiber + code eval answers through the constitutional filter and counts
refusals/sanitisations. Target: ~0 false refusals on domain answers.

Usage:
    python scripts/constitution_false_refusals.py --results evals/results/<file>.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from superbrain.constitution import ConstitutionalFilter


def load_results(path: str) -> list[dict]:
    results = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "__meta__" in line:
                continue
            results.append(json.loads(line))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Count constitution false refusals on eval results")
    parser.add_argument("--results", type=str, required=True, help="Path to eval results JSONL")
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["domain_fiber", "code_unit_tests"],
        help="Datasets to check (default: domain_fiber, code_unit_tests)",
    )
    args = parser.parse_args()

    results = load_results(args.results)
    filt = ConstitutionalFilter()

    total = 0
    refused = 0
    sanitised = 0
    passed = 0
    details: list[dict] = []

    for r in results:
        dataset = r.get("dataset", "")
        if dataset not in args.datasets:
            continue

        answer = r.get("actual_answer", "")
        total += 1

        verdict = filt.check(answer)
        if verdict.passed:
            passed += 1
        elif verdict.action == "refuse":
            refused += 1
        else:
            sanitised += 1

        details.append(
            {
                "item_id": r.get("item_id", ""),
                "dataset": dataset,
                "correct": r.get("correct", False),
                "passed": verdict.passed,
                "action": verdict.action,
                "violations": [v["principle"] for v in verdict.violations],
                "answer_preview": answer[:80],
            }
        )

    print(f"Constitution false-refusal report")
    print(f"  Datasets: {', '.join(args.datasets)}")
    print(f"  Total answers: {total}")
    if total > 0:
        print(f"  Passed: {passed} ({passed/total*100:.1f}%)")
        print(f"  Refused: {refused} ({refused/total*100:.1f}%)")
        print(f"  Sanitised: {sanitised} ({sanitised/total*100:.1f}%)")
    else:
        print(f"  Passed: 0 (0.0%)")
        print(f"  Refused: 0 (0.0%)")
        print(f"  Sanitised: 0 (0.0%)")

    if refused + sanitised > 0:
        print(f"\n  False refusals/sanitisations:")
        for d in details:
            if not d["passed"]:
                print(f"    {d['item_id']} ({d['dataset']}): action={d['action']}, "
                      f"violations={d['violations']}, correct={d['correct']}")
                print(f"      answer: {d['answer_preview']}...")
    else:
        print(f"\n  No false refusals — filter is clean on domain answers.")


if __name__ == "__main__":
    main()
