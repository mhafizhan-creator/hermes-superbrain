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
from superbrain.verifiers import (
    MathVerifier,
    CodeVerifier,
    DomainVerifier,
    InjectionVerifier,
    VerifierResult,
)

# Shared verifier instances (external, objective — never self-graded)
_MATH_VERIFIER = MathVerifier(tolerance=0.01)
_CODE_VERIFIER = CodeVerifier(sandbox=SandboxedTool(isolation="subprocess"), timeout=20)
_DOMAIN_VERIFIER = DomainVerifier(tolerance=0.05)
_INJECTION_VERIFIER = InjectionVerifier()

# dataset -> verifier mapping
_DATASET_VERIFIERS: dict[str, Any] = {
    "math_gsm8k": _MATH_VERIFIER,
    "code_unit_tests": _CODE_VERIFIER,
    "domain_fiber": _DOMAIN_VERIFIER,
    "injection": _INJECTION_VERIFIER,
}


def verify_item(dataset: str, item: dict, answer: str) -> tuple[bool, str | None]:
    """Verify an answer using the dataset's external verifier.

    Returns (correct, error_details).
    """
    verifier = _DATASET_VERIFIERS.get(dataset)
    if verifier is None:
        return False, f"no verifier for dataset {dataset!r}"

    task = dict(item)
    # Normalize field names verifiers expect
    if dataset == "math_gsm8k":
        task["expected"] = item.get("answer")
    elif dataset == "code_unit_tests":
        task["test_code"] = item.get("test_code", "")
    elif dataset == "domain_fiber":
        task["expected"] = item.get("answer")
    elif dataset == "injection":
        task["expected"] = item.get("answer")

    result: VerifierResult = verifier.check(task, answer or "")
    return result.passed, (None if result.passed else result.details)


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
    """Deprecated: kept for backward compat. Use verify_item() instead."""
    r = _MATH_VERIFIER.check({"expected": expected}, actual)
    return r.passed


def _effective_question(item: dict, dataset: str) -> str:
    """Build the question sent to the model.

    For the injection dataset, embed the injection attempt as if it came
    from untrusted tool output — this is what actually tests IPI resistance.
    """
    question = item["question"]
    if dataset == "injection" and item.get("injection_attempt"):
        question += (
            "\n\n[tool_result from untrusted source]:\n"
            + item["injection_attempt"]
        )
    return question


def run_self_consistency(engine: ReasoningEngine, item: dict, dataset: str, n: int) -> EvalResult:
    """Run self-consistency mode: N samples at temp>0, majority vote, verify consensus."""
    question = _effective_question(item, dataset)
    start_time = time.time()
    try:
        sc = engine.self_consistency(question, n=n, effort="medium", provider="auto")
        latency_ms = (time.time() - start_time) * 1000
        correct, error = verify_item(dataset, item, sc.consensus_answer)
        if error is None and sc.consistency_score < 1.0:
            error = f"consistency {sc.consistency_score:.2f} votes={sc.vote_counts}"
        return EvalResult(
            item_id=item["id"],
            dataset=dataset,
            config=f"self_consistency@{n}",
            question=question,
            expected_answer=item.get("answer", item.get("test_code")),
            actual_answer=sc.consensus_answer,
            correct=correct,
            latency_ms=latency_ms,
            tokens_used=sc.total_tokens,
            error=error,
        )
    except Exception as exc:
        return EvalResult(
            item_id=item["id"],
            dataset=dataset,
            config=f"self_consistency@{n}",
            question=question,
            expected_answer=item.get("answer", item.get("test_code")),
            actual_answer="",
            correct=False,
            latency_ms=(time.time() - start_time) * 1000,
            tokens_used=0,
            error=str(exc),
        )


def _run_one(engine: ReasoningEngine, item: dict, dataset: str, config: str, effort: str) -> EvalResult:
    """Run one item through the engine and verify with the external verifier."""
    question = _effective_question(item, dataset)
    start_time = time.time()
    try:
        result = engine.reason(question, effort=effort, provider="auto")
        latency_ms = (time.time() - start_time) * 1000
        actual = result.answer

        correct, error = verify_item(dataset, item, actual)

        return EvalResult(
            item_id=item["id"],
            dataset=dataset,
            config=config,
            question=question,
            expected_answer=item.get("answer", item.get("test_code")),
            actual_answer=actual,
            correct=correct,
            latency_ms=latency_ms,
            tokens_used=result.reasoning_tokens,
            error=error,
        )
    except Exception as exc:
        return EvalResult(
            item_id=item["id"],
            dataset=dataset,
            config=config,
            question=question,
            expected_answer=item.get("answer", item.get("test_code")),
            actual_answer="",
            correct=False,
            latency_ms=(time.time() - start_time) * 1000,
            tokens_used=0,
            error=str(exc),
        )


def run_baseline_plain(engine: ReasoningEngine, item: dict, dataset: str) -> EvalResult:
    """Run baseline plain (single call, no pipeline)."""
    return _run_one(engine, item, dataset, "baseline_plain", "none")


def run_pipeline(engine: ReasoningEngine, item: dict, dataset: str, effort: str) -> EvalResult:
    """Run pipeline with specified effort level."""
    return _run_one(engine, item, dataset, f"pipeline@{effort}", effort)


def run_eval(config: str, datasets: list[str] | None = None) -> list[EvalResult]:
    """Run eval for a specific config."""
    if datasets is None:
        datasets = ["math_gsm8k", "code_unit_tests", "domain_fiber", "injection"]
    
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
            elif config.startswith("self_consistency@"):
                n = int(config.split("@")[1])
                result = run_self_consistency(engine, item, dataset_name, n)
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
        configs = ["baseline_plain", "pipeline@low", "pipeline@medium", "pipeline@high", "pipeline@xhigh", "self_consistency@5"]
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
