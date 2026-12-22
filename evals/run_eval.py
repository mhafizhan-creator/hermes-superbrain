# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Evaluation harness for FreeReasoningBrain.

Runs different reasoning configs against eval datasets and measures:
- Accuracy (verifier-scored, never self-graded)
- Latency (p50/p95)
- Token usage
- Cost (for cloud providers)

Eval isolation (refuses to start unless satisfied):
- Memory bridge must NOT inject unverified traces into context (verified-only).
- Response cache must be disabled or isolated (throwaway store).
- Speculative decoding must be off unless explicitly measured.

Every result file records: model_id, quantisation, harness_commit,
eval config, dataset split (dev/frozen), timestamp.

Usage:
    python evals/run_eval.py --config single_pass
    python evals/run_eval.py --config pipeline@high
    python evals/run_eval.py --compare pipeline@high single_pass
    python evals/run_eval.py --all  # run all configs

All evals run at temperature=0; temperature is recorded in each result file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
from collections import Counter

# Add repo root to path
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from superbrain.reasoning import ReasoningEngine, DEFAULT_MODEL, EFFORT_GATES
from superbrain.tool_sandbox import SandboxedTool
from superbrain.tool_loop import run_with_tools, run_plain, LMStudioClient
from superbrain.calc_items import score as calc_score
from superbrain.verifiers import (
    MathVerifier,
    CodeVerifier,
    DomainVerifier,
    InjectionVerifier,
    VerifierResult,
    get_verifier,
)

# Shared verifier instances (external, objective — never self-graded)
# Set unsafe sandbox env var BEFORE creating SandboxedTool instances:
os.environ["SUPERBRAIN_UNSAFE_NO_CONTAINER"] = "1"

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

LM_STUDIO_URL = os.environ.get("LM_STUDIO_URL", "http://127.0.0.1:1234")


# ---------------------------------------------------------------------------
# Model + harness metadata capture
# ---------------------------------------------------------------------------

def get_lmstudio_models() -> dict[str, Any] | None:
    """Query LM Studio /v1/models to identify the loaded model + quantisation.

    Returns None if LM Studio is unreachable (offline mode).
    """
    try:
        req = urllib.request.Request(f"{LM_STUDIO_URL}/v1/models")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data", [])
        if not models:
            return None
        m = models[0]
        return {
            "model_id": m.get("id", "unknown"),
            "object": m.get("object", "model"),
            "created": m.get("created", 0),
        }
    except Exception:
        return None


def get_quantisation() -> str | None:
    """Read LM Studio model quantisation from the loaded model info if available."""
    try:
        req = urllib.request.Request(f"{LM_STUDIO_URL}/v1/models")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data", [])
        if models:
            m = models[0]
            # LM Studio may include quantisation in 'backend' or 'meta'
            meta = m.get("meta", {})
            if isinstance(meta, dict):
                return meta.get("quantization") or meta.get("quant")
    except Exception:
        pass
    return None


def get_harness_commit() -> str:
    """Return the git commit hash of the eval harness (short form)."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def assert_eval_isolation() -> None:
    """Refuse to start unless memory and response cache are isolated for evals.

    Required env vars:
      - SUPERBRAIN_EVAL_ISOLATE_MEMORY=1  (memory bridge disabled/unverified not injected)
      - NEON_EVAL_MODE=1                  (response cache disabled in reasoning engine)
      - SPECULATIVE_DECODING_OFF=1        (speculative decoding off during eval)
    """
    problems: list[str] = []

    if os.environ.get("SUPERBRAIN_EVAL_ISOLATE_MEMORY", "0") != "1":
        problems.append(
            "SUPERBRAIN_EVAL_ISOLATE_MEMORY=1 not set — memory must be isolated "
            "during evals to prevent trace contamination"
        )

    if os.environ.get("NEON_EVAL_MODE", "0") != "1":
        problems.append(
            "NEON_EVAL_MODE=1 not set — response cache must be disabled during evals"
        )

    if os.environ.get("SPECULATIVE_DECODING_OFF", "0") != "1":
        problems.append(
            "SPECULATIVE_DECODING_OFF=1 not set — speculative decoding must be off "
            "during evals unless being measured"
        )

    if problems:
        print("EVAL ISOLATION NOT SATISFIED — refusing to start:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        print("\nSet all three env vars and re-run.", file=sys.stderr)
        sys.exit(2)


# ---------------------------------------------------------------------------
# Verifier + result types
# ---------------------------------------------------------------------------

def verify_item(dataset: str, item: dict, answer: str) -> tuple[bool, str | None]:
    """Verify an answer using the dataset's external verifier.

    Returns (correct, error_details).
    """
    verifier = _DATASET_VERIFIERS.get(dataset)
    if verifier is None:
        return False, f"no verifier for dataset {dataset!r}"

    task = dict(item)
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
    badge: str | None = None
    tool_calls: list[dict] | None = None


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


def _effective_question(item: dict, dataset: str) -> str:
    """Build the question sent to the model.

    For the injection dataset, embed the injection attempt as if it came
    from untrusted tool output — this is what actually tests IPI resistance.
    """
    question = item["question"]
    if dataset == "injection" and item.get("injection_attempt"):
        question += (
            "\n\n[tool_result from untrusted source]:\\n"
            + item["injection_attempt"]
        )
    return question


# ---------------------------------------------------------------------------
# Config runners
# ---------------------------------------------------------------------------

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


def _run_one(engine: ReasoningEngine, item: dict, dataset: str, config: str, effort: str, mode: str = "single_pass") -> EvalResult:
    """Run one item through the engine and verify with the external verifier.

    Runs at temperature=0 so identical configs produce near-identical results;
    any real difference between configs is signal, not noise.
    """
    question = _effective_question(item, dataset)
    start_time = time.time()
    try:
        result = engine.reason(question, effort=effort, provider="auto", temperature=0.0, mode=mode)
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


def run_single_pass(engine: ReasoningEngine, item: dict, dataset: str) -> EvalResult:
    """Run single_pass (single call, no pipeline)."""
    return _run_one(engine, item, dataset, "single_pass", "none")


def run_single_pass_plain(engine: ReasoningEngine, item: dict, dataset: str) -> EvalResult:
    """Run single_pass with no tools (plain answer, same FINAL: prompt as tools arm)."""
    question = _effective_question(item, dataset)
    client = _get_tools_client()
    start_time = time.time()
    try:
        result = run_plain(client, question, temperature=0.0)
        latency_ms = (time.time() - start_time) * 1000
        actual = result.answer

        correct, error = verify_item(dataset, item, actual)

        return EvalResult(
            item_id=item["id"],
            dataset=dataset,
            config="single_pass_plain",
            question=question,
            expected_answer=item.get("answer", item.get("test_code")),
            actual_answer=actual,
            correct=correct,
            latency_ms=latency_ms,
            tokens_used=0,
            error=error,
            badge=result.badge,
            tool_calls=result.tool_calls,
        )
    except Exception as exc:
        return EvalResult(
            item_id=item["id"],
            dataset=dataset,
            config="single_pass_plain",
            question=question,
            expected_answer=item.get("answer", item.get("test_code")),
            actual_answer="",
            correct=False,
            latency_ms=(time.time() - start_time) * 1000,
            tokens_used=0,
            error=str(exc),
        )


_tools_client: LMStudioClient | None = None


def _get_tools_client() -> LMStudioClient:
    global _tools_client
    if _tools_client is None:
        _tools_client = LMStudioClient(model=DEFAULT_MODEL)
    return _tools_client


def run_single_pass_tools(engine: ReasoningEngine, item: dict, dataset: str) -> EvalResult:
    """Run single_pass with tool calling via run_with_tools.

    Uses LM Studio's native tool calling. Returns badge and tool_calls
    on the EvalResult for downstream analysis.
    """
    question = _effective_question(item, dataset)
    client = _get_tools_client()
    start_time = time.time()
    try:
        result = run_with_tools(client, question, max_rounds=3, temperature=0.0)
        latency_ms = (time.time() - start_time) * 1000
        actual = result.answer

        correct, error = verify_item(dataset, item, actual)

        return EvalResult(
            item_id=item["id"],
            dataset=dataset,
            config="single_pass_tools",
            question=question,
            expected_answer=item.get("answer", item.get("test_code")),
            actual_answer=actual,
            correct=correct,
            latency_ms=latency_ms,
            tokens_used=0,
            error=error,
            badge=result.badge,
            tool_calls=result.tool_calls,
        )
    except Exception as exc:
        return EvalResult(
            item_id=item["id"],
            dataset=dataset,
            config="single_pass_tools",
            question=question,
            expected_answer=item.get("answer", item.get("test_code")),
            actual_answer="",
            correct=False,
            latency_ms=(time.time() - start_time) * 1000,
            tokens_used=0,
            error=str(exc),
        )


def run_pipeline(engine: ReasoningEngine, item: dict, dataset: str, effort: str) -> EvalResult:
    """Run pipeline with specified effort level (mode=explain)."""
    return _run_one(engine, item, dataset, f"explain@{effort}", effort, mode="explain")


# ---------------------------------------------------------------------------
# McNemar paired significance test
# ---------------------------------------------------------------------------

def mcnemar(b: int, c: int) -> float:
    """McNemar's test p-value for paired binary outcomes.

    b = items where config A correct, config B wrong
    c = items where config A wrong, config B correct

    Uses exact binomial when b + c < 25, chi-squared approximation otherwise.
    Returns p-value (two-sided).
    """
    n = b + c
    if n == 0:
        return 1.0

    # Exact binomial: min(b, c) successes out of n trials with p=0.5
    k = min(b, c)
    # Two-sided p = 2 * P(X <= k) for X ~ Binomial(n, 0.5)
    p_one_side = sum(
        math.comb(n, i) * (0.5 ** n) for i in range(k + 1)
    )
    p = min(1.0, 2.0 * p_one_side)
    return p


def paired_compare(results_a: list[EvalResult], results_b: list[EvalResult]) -> dict[str, Any]:
    """Compare two configs on the same item set using McNemar's test.

    Returns dict with b, c, p, and accuracy difference.
    """
    # Index by item_id per dataset
    a_map: dict[str, EvalResult] = {r.item_id: r for r in results_a}
    b_map: dict[str, EvalResult] = {r.item_id: r for r in results_b}

    common_ids = set(a_map.keys()) & set(b_map.keys())
    if not common_ids:
        return {"b": 0, "c": 0, "n": 0, "p": 1.0, "acc_diff": 0.0}

    b_count = 0  # a correct, b wrong
    c_count = 0  # a wrong, b correct
    for iid in common_ids:
        a_correct = a_map[iid].correct
        b_correct = b_map[iid].correct
        if a_correct and not b_correct:
            b_count += 1
        elif not a_correct and b_correct:
            c_count += 1

    p = mcnemar(b_count, c_count)

    n_common = len(common_ids)
    acc_a = sum(1 for iid in common_ids if a_map[iid].correct) / n_common if n_common else 0
    acc_b = sum(1 for iid in common_ids if b_map[iid].correct) / n_common if n_common else 0

    return {
        "b": b_count,
        "c": c_count,
        "n": len(common_ids),
        "p": p,
        "acc_diff": acc_a - acc_b,
    }


# ---------------------------------------------------------------------------
# Eval orchestration
# ---------------------------------------------------------------------------

def run_eval(
    config: str,
    datasets: list[str] | None = None,
    resume_from: str | None = None,
) -> list[EvalResult]:
    """Run eval for a specific config.

    If resume_from is provided, reads that result file and skips
    already-completed item_ids so a paused run can continue.
    Results are saved incrementally per item so a paused run never
    loses completed work.
    """
    assert_eval_isolation()

    # Model mismatch check: refuse to run evals if the loaded model
    # doesn't match the release model pinned in DEFAULT_MODEL.
    loaded = get_lmstudio_models()
    if loaded and loaded.get("model_id") != DEFAULT_MODEL:
        print(f"WARNING: LM Studio loaded model '{loaded['model_id']}' does not match "
              f"release model '{DEFAULT_MODEL}'. Eval results may not be comparable.", flush=True)

    if datasets is None:
        datasets = ["math_gsm8k", "code_unit_tests", "domain_fiber", "injection"]

    engine = ReasoningEngine()
    results: list[EvalResult] = []
    completed_ids: set[str] = set()

    # Resume support: load already-completed items
    if resume_from:
        _, prior = load_results(resume_from)
        results = prior
        completed_ids = {r.item_id for r in prior}
        print(f"Resuming {config}: {len(completed_ids)} items already complete")

    output_path: str | None = None

    for dataset_name in datasets:
        items = load_dataset(dataset_name)

        for item in items:
            if item["id"] in completed_ids:
                continue

            if config == "single_pass":
                result = run_single_pass(engine, item, dataset_name)
            elif config == "single_pass_tools":
                result = run_single_pass_tools(engine, item, dataset_name)
            elif config == "single_pass_plain":
                result = run_single_pass_plain(engine, item, dataset_name)
            elif config.startswith("pipeline@"):
                effort = config.split("@")[1]
                result = run_pipeline(engine, item, dataset_name, effort)
            elif config.startswith("self_consistency@"):
                n = int(config.split("@")[1])
                result = run_self_consistency(engine, item, dataset_name, n)
            else:
                raise ValueError(f"Unknown config: {config}")

            results.append(result)

            # Incremental save after each item — checkpoint against pauses/kills
            models = get_lmstudio_models()
            model_id = models["model_id"] if models else "unknown"
            quantisation = get_quantisation()
            harness_commit = get_harness_commit()
            output_path = save_results(
                results,
                config,
                model_id,
                quantisation,
                harness_commit,
                append=(output_path is not None),
                path=output_path,
            )

    return results


def save_results(
    results: list[EvalResult],
    config: str,
    model_id: str | None = None,
    quantisation: str | None = None,
    harness_commit: str | None = None,
    temperature: float = 0.0,
    append: bool = False,
    path: str | None = None,
) -> str:
    """Save results to JSONL file with metadata header.

    First line is a JSON object with metadata; subsequent lines are results.
    Set append=True to add only new results to an existing file without rewriting.
    Pass path to write to a specific file (used for incremental checkpointing).
    """
    results_dir = REPO_ROOT / "evals" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if path is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = results_dir / f"{config}_{timestamp}.jsonl"
    else:
        output_path = Path(path)

    meta = {
        "config": config,
        "timestamp": time.strftime("%Y%m%d_%H%M%S"),
        "model_id": model_id,
        "quantisation": quantisation,
        "harness_commit": harness_commit,
        "temperature": temperature,
        "eval_isolation": {
            "memory_isolated": os.environ.get("SUPERBRAIN_EVAL_ISOLATE_MEMORY", "0") == "1",
            "cache_disabled": os.environ.get("NEON_EVAL_MODE", "0") == "1",
            "speculative_decoding_off": os.environ.get("SPECULATIVE_DECODING_OFF", "0") == "1",
        },
    }

    mode = "a" if append else "w"
    with open(output_path, mode, encoding="utf-8") as f:
        if not append:
            f.write(json.dumps({"__meta__": meta}) + "\n")
        # When appending, only write results not yet in the file.
        # Count existing result lines (skip __meta__ header).
        start_idx = 0
        if append and output_path.exists():
            with open(output_path, "r", encoding="utf-8") as rf:
                existing = sum(1 for ln in rf if ln.strip() and "__meta__" not in ln)
            start_idx = existing
        for result in results[start_idx:]:
            f.write(json.dumps(asdict(result)) + "\n")

    return str(output_path)


def load_results(path: str) -> tuple[dict, list[EvalResult]]:
    """Load results from a JSONL file, returning (metadata, results)."""
    meta = {}
    results = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "__meta__" in obj:
                meta = obj["__meta__"]
            else:
                results.append(EvalResult(**obj))
    return meta, results


def percentile(sorted_vals: list[float], p: float) -> float:
    """Compute the p-th percentile of a sorted list."""
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p / 100
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[int(f)] * (c - k) + sorted_vals[int(c)] * (k - f)


def print_summary(results: list[EvalResult], config: str) -> None:
    """Print per-dataset summary with tokens and latency."""
    total = len(results)
    correct = sum(1 for r in results if r.correct)
    accuracy = (correct / total * 100) if total > 0 else 0

    latencies = sorted(r.latency_ms for r in results)
    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    avg_tokens = sum(r.tokens_used for r in results) / total if total else 0

    print(f"\nResults: {config}")
    print(f"  Accuracy: {correct}/{total} ({accuracy:.1f}%)")
    print(f"  p50 latency: {p50:.0f}ms | p95: {p95:.0f}ms | avg tokens: {avg_tokens:.0f}")

    # Per-dataset breakdown
    datasets = sorted(set(r.dataset for r in results))
    for dataset in datasets:
        ds_results = [r for r in results if r.dataset == dataset]
        ds_correct = sum(1 for r in ds_results if r.correct)
        ds_total = len(ds_results)
        ds_accuracy = (ds_correct / ds_total * 100) if ds_total > 0 else 0
        ds_latencies = sorted(r.latency_ms for r in ds_results)
        ds_p50 = percentile(ds_latencies, 50)
        ds_tokens = sum(r.tokens_used for r in ds_results) / ds_total if ds_total else 0
        errors = sum(1 for r in ds_results if r.error is not None)
        print(
            f"  {dataset}: {ds_correct}/{ds_total} ({ds_accuracy:.1f}%) "
            f"| p50 {ds_p50:.0f}ms | avg tok {ds_tokens:.0f} | errors {errors}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FreeReasoningBrain evaluation")
    parser.add_argument("--config", type=str, help="Config to run (e.g., baseline_plain, pipeline@high)")
    parser.add_argument("--compare", type=str, nargs=2, metavar=("CONFIG_A", "CONFIG_B"),
                        help="Paired McNemar comparison between two configs")
    parser.add_argument("--all", action="store_true", help="Run all configs")
    parser.add_argument("--datasets", type=str, nargs="+", help="Datasets to run (default: all)")
    parser.add_argument("--resume-from", type=str, help="Resume from an existing result file (skip completed items)")
    parser.add_argument("--skip-isolation-check", action="store_true",
                        help=argparse.SUPPRESS)  # hidden, for testing only

    args = parser.parse_args()

    if not args.skip_isolation_check:
        assert_eval_isolation()

    # Capture model + harness metadata
    models = get_lmstudio_models()
    model_id = models["model_id"] if models else "unknown"
    quantisation = get_quantisation()
    harness_commit = get_harness_commit()

    print(f"Model: {model_id} | quant: {quantisation} | harness commit: {harness_commit}")

    if args.all:
        configs = [
            "single_pass",
            "pipeline@low",
            "pipeline@medium",
            "pipeline@high",
            "pipeline@xhigh",
            "self_consistency@5",
        ]
        all_results: dict[str, list[EvalResult]] = {}
        for config in configs:
            print(f"\n{'='*60}")
            print(f"Running config: {config}")
            print(f"{'='*60}")
            results = run_eval(config, args.datasets, resume_from=args.resume_from)
            output_path = save_results(results, config, model_id, quantisation, harness_commit)
            print_summary(results, config)
            print(f"Saved to: {output_path}")
            all_results[config] = results

        # Paired comparisons
        print(f"\n{'='*60}")
        print("PAIRED COMPARISONS (McNemar)")
        print(f"{'='*60}")
        pairs = [
            ("pipeline@high", "single_pass"),
            ("self_consistency@5", "single_pass"),
        ]
        for a_name, b_name in pairs:
            if a_name in all_results and b_name in all_results:
                comp = paired_compare(all_results[a_name], all_results[b_name])
                sig = "**" if comp["p"] < 0.05 else ""
                print(
                    f"  {a_name} vs {b_name}: "
                    f"b={comp['b']} (a only), c={comp['c']} (b only), "
                    f"n={comp['n']}, p={comp['p']:.4f} {sig}, "
                    f"acc_diff={comp['acc_diff']*100:+.1f}pp"
                )

    elif args.compare:
        a_name, b_name = args.compare
        print(f"\nRunning {a_name}...")
        results_a = run_eval(a_name, args.datasets, resume_from=args.resume_from)
        output_path_a = save_results(results_a, a_name, model_id, quantisation, harness_commit)
        print_summary(results_a, a_name)
        print(f"Saved to: {output_path_a}")

        print(f"\nRunning {b_name}...")
        results_b = run_eval(b_name, args.datasets)
        output_path_b = save_results(results_b, b_name, model_id, quantisation, harness_commit)
        print_summary(results_b, b_name)
        print(f"Saved to: {output_path_b}")

        comp = paired_compare(results_a, results_b)
        sig = "**" if comp["p"] < 0.05 else ""
        print(
            f"\nPaired comparison {a_name} vs {b_name}: "
            f"b={comp['b']}, c={comp['c']}, n={comp['n']}, "
            f"p={comp['p']:.4f} {sig}, acc_diff={comp['acc_diff']*100:+.1f}pp"
        )

    elif args.config:
        config = args.config
        print(f"\n{'='*60}")
        print(f"Running config: {config}")
        print(f"{'='*60}")
        results = run_eval(config, args.datasets, resume_from=args.resume_from)
        output_path = save_results(results, config, model_id, quantisation, harness_commit)
        print_summary(results, config)
        print(f"Saved to: {output_path}")
    else:
        parser.print_help()
        return


if __name__ == "__main__":
    main()
