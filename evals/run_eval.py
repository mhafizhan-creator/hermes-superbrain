# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Evaluation harness for FreeReasoningBrain.

Runs different reasoning configs against eval datasets and measures:
- Accuracy (verifier-scored, never self-scored)
- Latency (p50/p95)
- Token usage
- Cost (for cloud providers)

Usage:
    python evals/run_eval.py --config baseline_plain
    python evals/run_eval.py --config pipeline@high
    python evals/run_eval.py --config self_consistency@5
    python evals/run_eval.py --all  # run all configs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

# Add repo root to path
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from superbrain.reasoning import ReasoningEngine, EFFORT_GATES
from superbrain.tool_sandbox import SandboxedTool


@dataclass
class EvalResult:
    """Result of a single eval item."""
    item_id: str
    dataset: str
    config: str
    question: str
    expected_answer: Any
    actual_answer: Any
    correct: bool
    latency_ms: float
    tokens_used: int
    error: str | None = None


def load_dataset(dataset_name: str) -> list[dict]:
    """Load a JSONL dataset."""
    dataset_path = REPO_ROOT / "evals" / "datasets" / f"{dataset_name}.jsonl"
    items = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def verify_math_answer(expected: Any, actual: str) -> bool:
    """Verify numeric answer with tolerance."""
    try:
        expected_val = float(expected)
        # Extract number from actual answer
        import re
        numbers = re.findall(r'-?\d+\.?\d*', actual)
        if not numbers:
            return False
        actual_val = float(numbers[0])
        return abs(actual_val - expected_val) < 0.01
    except (ValueError, TypeError):
        return False


def verify_code_answer(test_code: str, actual_code: str) -> tuple[bool, str]:
    """Verify code by running tests in sandbox."""
    import re
    
    # Strip markdown code block markers if present
    # Handle ```python ... ``` or ``` ... ```
    code = actual_code.strip()
    if code.startswith("```"):
        # Remove opening marker (```python or ```)
        code = re.sub(r'^```\w*\n?', '', code)
        # Remove closing marker (```)
        code = re.sub(r'\n?```$', '', code)
    
    sandbox = SandboxedTool(isolation="subprocess")  # Use subprocess for eval speed
    
    # Combine the actual code with test code
    combined = f"{code}\n\n{test_code}"
    result = sandbox.execute(combined)
    
    if result.returncode == 0:
        return True, "All tests passed"
    else:
        return False, f"Tests failed: {result.stderr[:200]}"


def verify_boolean_answer(expected: bool, actual: str) -> bool:
    """Verify boolean answer."""
    actual_lower = actual.lower()
    if expected:
        return "true" in actual_lower or "yes" in actual_lower
    else:
        return "false" in actual_lower or "no" in actual_lower


def run_baseline_plain(engine: ReasoningEngine, item: dict, dataset: str) -> EvalResult:
    """Run baseline plain (single call, no pipeline)."""
    question = item["question"]
    
    start_time = time.time()
    try:
        # Use auto provider (local LM Studio preferred, cloud fallback)
        result = engine.reason(question, effort="none", provider="auto")
        latency_ms = (time.time() - start_time) * 1000
        
        actual = result.answer
        
        # Verify based on dataset type
        if dataset == "math_gsm8k":
            correct = verify_math_answer(item["answer"], actual)
        elif dataset == "code_unit_tests":
            correct, error = verify_code_answer(item["test_code"], actual)
            if not correct:
                return EvalResult(
                    item_id=item["id"],
                    dataset=dataset,
                    config="baseline_plain",
                    question=question,
                    expected_answer=item.get("answer", item.get("test_code")),
                    actual_answer=actual,
                    correct=False,
                    latency_ms=latency_ms,
                    tokens_used=result.reasoning_tokens,
                    error=error,
                )
        elif dataset == "domain_fiber":
            correct = verify_math_answer(item["answer"], actual)
        else:
            correct = False
        
        return EvalResult(
            item_id=item["id"],
            dataset=dataset,
            config="baseline_plain",
            question=question,
            expected_answer=item.get("answer"),
            actual_answer=actual,
            correct=correct,
            latency_ms=latency_ms,
            tokens_used=result.reasoning_tokens,
        )
    except Exception as exc:
        return EvalResult(
            item_id=item["id"],
            dataset=dataset,
            config="baseline_plain",
            question=question,
            expected_answer=item.get("answer"),
            actual_answer="",
            correct=False,
            latency_ms=(time.time() - start_time) * 1000,
            tokens_used=0,
            error=str(exc),
        )


def run_pipeline(engine: ReasoningEngine, item: dict, dataset: str, effort: str) -> EvalResult:
    """Run pipeline with specified effort level."""
    question = item["question"]
    
    start_time = time.time()
    try:
        # Use auto provider (local LM Studio preferred, cloud fallback)
        result = engine.reason(question, effort=effort, provider="auto")
        latency_ms = (time.time() - start_time) * 1000
        
        actual = result.answer
        
        # Verify based on dataset type
        if dataset == "math_gsm8k":
            correct = verify_math_answer(item["answer"], actual)
        elif dataset == "code_unit_tests":
            correct, error = verify_code_answer(item["test_code"], actual)
            if not correct:
                return EvalResult(
                    item_id=item["id"],
                    dataset=dataset,
                    config=f"pipeline@{effort}",
                    question=question,
                    expected_answer=item.get("answer", item.get("test_code")),
                    actual_answer=actual,
                    correct=False,
                    latency_ms=latency_ms,
                    tokens_used=result.reasoning_tokens,
                    error=error,
                )
        elif dataset == "domain_fiber":
            correct = verify_math_answer(item["answer"], actual)
        else:
            correct = False
        
        return EvalResult(
            item_id=item["id"],
            dataset=dataset,
            config=f"pipeline@{effort}",
            question=question,
            expected_answer=item.get("answer"),
            actual_answer=actual,
            correct=correct,
            latency_ms=latency_ms,
            tokens_used=result.reasoning_tokens,
        )
    except Exception as exc:
        return EvalResult(
            item_id=item["id"],
            dataset=dataset,
            config=f"pipeline@{effort}",
            question=question,
            expected_answer=item.get("answer"),
            actual_answer="",
            correct=False,
            latency_ms=(time.time() - start_time) * 1000,
            tokens_used=0,
            error=str(exc),
        )


def run_eval(config: str, datasets: list[str] | None = None) -> list[EvalResult]:
    """Run eval for a specific config."""
    if datasets is None:
        datasets = ["math_gsm8k", "code_unit_tests", "domain_fiber"]
    
    engine = ReasoningEngine()
    results = []
    
    for dataset_name in datasets:
        items = load_dataset(dataset_name)
        
        for item in items:
            if config == "baseline_plain":
                result = run_baseline_plain(engine, item, dataset_name)
            elif config.startswith("pipeline@"):
                effort = config.split("@")[1]
                result = run_pipeline(engine, item, dataset_name, effort)
            else:
                raise ValueError(f"Unknown config: {config}")
            
            results.append(result)
    
    return results


def save_results(results: list[EvalResult], config: str) -> str:
    """Save results to JSONL file."""
    results_dir = REPO_ROOT / "evals" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_path = results_dir / f"{config}_{timestamp}.jsonl"
    
    with open(output_path, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(asdict(result)) + "\n")
    
    return str(output_path)


def main():
    parser = argparse.ArgumentParser(description="Run FreeReasoningBrain evaluation")
    parser.add_argument("--config", type=str, help="Config to run (e.g., baseline_plain, pipeline@high)")
    parser.add_argument("--all", action="store_true", help="Run all configs")
    parser.add_argument("--datasets", type=str, nargs="+", help="Datasets to run (default: all)")
    
    args = parser.parse_args()
    
    if args.all:
        configs = ["baseline_plain", "pipeline@low", "pipeline@medium", "pipeline@high", "pipeline@xhigh"]
    elif args.config:
        configs = [args.config]
    else:
        parser.print_help()
        return
    
    for config in configs:
        print(f"\n{'='*60}")
        print(f"Running config: {config}")
        print(f"{'='*60}\n")
        
        results = run_eval(config, args.datasets)
        output_path = save_results(results, config)
        
        # Print summary
        total = len(results)
        correct = sum(1 for r in results if r.correct)
        accuracy = (correct / total * 100) if total > 0 else 0
        
        print(f"\nResults saved to: {output_path}")
        print(f"Accuracy: {correct}/{total} ({accuracy:.1f}%)")
        
        # Per-dataset breakdown
        datasets = set(r.dataset for r in results)
        for dataset in sorted(datasets):
            ds_results = [r for r in results if r.dataset == dataset]
            ds_correct = sum(1 for r in ds_results if r.correct)
            ds_total = len(ds_results)
            ds_accuracy = (ds_correct / ds_total * 100) if ds_total > 0 else 0
            print(f"  {dataset}: {ds_correct}/{ds_total} ({ds_accuracy:.1f}%)")


if __name__ == "__main__":
    main()
