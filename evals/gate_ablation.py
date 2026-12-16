#!/usr/bin/env python3
"""Gate ablation study (P1.6): which gates actually help?

Effort levels map to gate subsets (EFFORT_GATES). This script runs the eval
datasets across gate configurations and reports:
  - per-config, per-dataset accuracy (external verifier-scored)
  - lift over the report-only baseline (effort=none)
  - marginal contribution of each gate group

Usage:
    python evals/gate_ablation.py --items 5
    python evals/gate_ablation.py --items 3 --datasets math_gsm8k domain_fiber
    python evals/gate_ablation.py --configs none low medium high xhigh
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "evals"))

from superbrain.reasoning import ReasoningEngine, EFFORT_GATES
from run_eval import verify_item, _effective_question, load_dataset

# Gate-group marginals: what each config adds on top of the previous one
GATE_GROUPS = {
    "none": "(report only — baseline)",
    "low": "+ scope",
    "medium": "+ evidence, verify",
    "high": "+ attack",
    "xhigh": "+ attack/verify repeat",
}


def run_ablation(engine, provider, datasets, configs, items_per_dataset, out_jsonl):
    results = []
    total = len(datasets) * len(configs) * items_per_dataset
    done = 0
    t_start = time.time()

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for config in configs:
            gates = list(EFFORT_GATES[config])
            for ds in datasets:
                items = load_dataset(ds)[:items_per_dataset]
                for item in items:
                    q = _effective_question(item, ds)
                    t0 = time.time()
                    tokens = 0
                    try:
                        r = engine.reason(q, effort=config, provider=provider)
                        answer = r.answer
                        tokens = r.reasoning_tokens
                        correct, error = verify_item(ds, item, answer)
                    except Exception as exc:
                        answer, correct, error = "", False, str(exc)
                    latency = (time.time() - t0) * 1000
                    row = {
                        "config": config,
                        "gates": gates,
                        "dataset": ds,
                        "item_id": item["id"],
                        "correct": correct,
                        "latency_ms": round(latency, 1),
                        "tokens": tokens,
                        "error": error,
                    }
                    results.append(row)
                    f.write(json.dumps(row) + "\n")
                    done += 1
                    elapsed = time.time() - t_start
                    eta = elapsed / done * (total - done) if done else 0
                    mark = "OK " if correct else "MISS"
                    print(f"[{done}/{total}] {mark} {config:<7} {ds:<16} {item['id']:<10} "
                          f"{latency/1000:5.1f}s  eta {eta/60:.1f}m", flush=True)
    return results


def analyze(results, configs, datasets):
    """Per-config accuracy + lift + gate-group marginals."""
    by_config = defaultdict(list)
    for r in results:
        by_config[r["config"]].append(r)

    summary = {}
    for config in configs:
        rows = by_config.get(config, [])
        if not rows:
            continue
        overall = sum(r["correct"] for r in rows) / len(rows)
        per_ds = {}
        for ds in datasets:
            ds_rows = [r for r in rows if r["dataset"] == ds]
            if ds_rows:
                per_ds[ds] = {
                    "accuracy": sum(r["correct"] for r in ds_rows) / len(ds_rows),
                    "n": len(ds_rows),
                    "avg_latency_ms": sum(r["latency_ms"] for r in ds_rows) / len(ds_rows),
                    "avg_tokens": sum(r["tokens"] for r in ds_rows) / len(ds_rows),
                }
        summary[config] = {
            "gates": list(EFFORT_GATES[config]),
            "overall_accuracy": overall,
            "n": len(rows),
            "per_dataset": per_ds,
            "avg_latency_ms": sum(r["latency_ms"] for r in rows) / len(rows),
            "avg_tokens": sum(r["tokens"] for r in rows) / len(rows),
        }

    # Lift over baseline (none)
    baseline = summary.get("none", {}).get("overall_accuracy")
    lifts = {}
    if baseline is not None:
        for config, s in summary.items():
            lifts[config] = s["overall_accuracy"] - baseline

    # Gate-group marginals (consecutive config differences)
    order = [c for c in configs if c in summary]
    marginals = {}
    for prev, cur in zip(order, order[1:]):
        marginals[f"{prev} -> {cur}"] = summary[cur]["overall_accuracy"] - summary[prev]["overall_accuracy"]

    return summary, lifts, marginals


def write_report(summary, lifts, marginals, datasets, configs, out_md, items_per_dataset):
    lines = [
        "# Gate Ablation Report (P1.6)",
        "",
        f"_Generated: {datetime.now().isoformat(timespec='seconds')}_",
        f"_Items per dataset: {items_per_dataset} — **small sample, low statistical power; directional only**_",
        f"_Datasets: {', '.join(datasets)}_",
        "",
        "## Config Summary",
        "",
        "| Config | Gates | Overall | " + " | ".join(datasets) + " | Avg latency | Avg tokens |",
        "|--------|-------|---------|" + "|".join(["------"] * len(datasets)) + "|-------------|------------|",
    ]
    for config in configs:
        s = summary.get(config)
        if not s:
            continue
        ds_cells = []
        for ds in datasets:
            d = s["per_dataset"].get(ds)
            ds_cells.append(f"{d['accuracy']*100:.0f}%" if d else "—")
        lines.append(
            f"| {config} | {'+'.join(s['gates'])} | {s['overall_accuracy']*100:.1f}% | "
            + " | ".join(ds_cells)
            + f" | {s['avg_latency_ms']/1000:.1f}s | {s['avg_tokens']:.0f} |"
        )

    lines += ["", "## Lift over baseline (report-only)", ""]
    if lifts:
        for config, lift in lifts.items():
            if config == "none":
                continue
            sign = "+" if lift >= 0 else ""
            lines.append(f"- **{config}**: {sign}{lift*100:.1f} pp")
    else:
        lines.append("_baseline config not in run_")

    lines += ["", "## Gate-group marginal contribution", ""]
    for key, delta in marginals.items():
        sign = "+" if delta >= 0 else ""
        prev, cur = key.split(" -> ")
        lines.append(f"- **{key}** ({GATE_GROUPS.get(cur, '?')}): {sign}{delta*100:.1f} pp")

    lines += ["", "## Interpretation guide", ""]
    lines.append("- A gate group with **negative or ~0 lift** on this sample is a candidate for removal")
    lines.append("")
    lines.append("- Marginal contributions are measured on a tiny sample — confirm with --items 20+ before cutting gates")
    lines.append("- Compare avg tokens/latency: a gate group that costs 2x tokens for +2pp is questionable")
    lines.append("")

    Path(out_md).write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Gate ablation study")
    ap.add_argument("--items", type=int, default=5, help="items per dataset (default 5)")
    ap.add_argument("--datasets", nargs="+", default=["math_gsm8k", "domain_fiber", "code_unit_tests"])
    ap.add_argument("--configs", nargs="+", default=["none", "low", "medium", "high"])
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "evals" / "results"))
    args = ap.parse_args()

    for c in args.configs:
        if c not in EFFORT_GATES:
            ap.error(f"unknown config {c!r}; valid: {list(EFFORT_GATES)}")

    engine = ReasoningEngine()
    detected = engine.detect_backend()
    provider = detected["provider"]
    print(f"Backend: provider={provider} local={detected['local_available']} cloud={detected['cloud_available']}", flush=True)
    if provider == "offline":
        print("ERROR: no model available — ablation would be meaningless. Start LM Studio first.", flush=True)
        sys.exit(2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_jsonl = out_dir / f"ablation_{ts}.jsonl"
    out_md = REPO_ROOT / "evals" / "REPORT_ABLATION.md"

    results = run_ablation(engine, provider, args.datasets, args.configs, args.items, out_jsonl)
    summary, lifts, marginals = analyze(results, args.configs, args.datasets)
    write_report(summary, lifts, marginals, args.datasets, args.configs, out_md, args.items)

    print(f"\nResults: {out_jsonl}")
    print(f"Report:  {out_md}")
    print("\n=== Quick summary ===")
    for config in args.configs:
        s = summary.get(config)
        if s:
            lift = lifts.get(config, 0) * 100
            print(f"  {config:<7} overall {s['overall_accuracy']*100:5.1f}%  lift {lift:+5.1f} pp  "
                  f"latency {s['avg_latency_ms']/1000:5.1f}s  tokens {s['avg_tokens']:6.0f}")


if __name__ == "__main__":
    main()
