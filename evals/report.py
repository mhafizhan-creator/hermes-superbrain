#!/usr/bin/env python3
"""Generate evaluation reports from results."""

import json
import argparse
from pathlib import Path
from collections import defaultdict


def load_results(results_dir: Path) -> list[dict]:
    """Load all result files from a directory."""
    results = []
    for result_file in results_dir.glob("*.jsonl"):
        with open(result_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    results.append(json.loads(line))
    return results


def generate_report(results: list[dict]) -> str:
    """Generate a markdown report from results."""
    if not results:
        return "# Evaluation Report\n\nNo results found."
    
    # Group by config
    by_config = defaultdict(list)
    for r in results:
        by_config[r["config"]].append(r)
    
    # Calculate stats per config
    stats = []
    for config, items in by_config.items():
        total = len(items)
        correct = sum(1 for r in items if r["correct"])
        accuracy = (correct / total * 100) if total > 0 else 0
        
        # Per-dataset breakdown
        datasets = defaultdict(list)
        for r in items:
            datasets[r["dataset"]].append(r)
        
        ds_stats = {}
        for ds_name, ds_items in datasets.items():
            ds_total = len(ds_items)
            ds_correct = sum(1 for r in ds_items if r["correct"])
            ds_stats[ds_name] = {
                "total": ds_total,
                "correct": ds_correct,
                "accuracy": (ds_correct / ds_total * 100) if ds_total > 0 else 0,
            }
        
        stats.append({
            "config": config,
            "total": total,
            "correct": correct,
            "accuracy": accuracy,
            "datasets": ds_stats,
        })
    
    # Sort by accuracy descending
    stats.sort(key=lambda x: x["accuracy"], reverse=True)
    
    # Generate report
    report = ["# FreeReasoningBrain Evaluation Report\n"]
    report.append(f"**Total results:** {len(results)}\n")
    report.append(f"**Configs tested:** {len(by_config)}\n")
    report.append(f"**Datasets:** {', '.join(sorted(set(r['dataset'] for r in results)))}\n")
    
    report.append("\n## Overall Results\n")
    report.append("| Config | Total | Correct | Accuracy |")
    report.append("|--------|-------|---------|----------|")
    for s in stats:
        report.append(f"| {s['config']} | {s['total']} | {s['correct']} | {s['accuracy']:.1f}% |")
    
    report.append("\n## Per-Dataset Breakdown\n")
    for s in stats:
        report.append(f"\n### {s['config']}\n")
        report.append("| Dataset | Total | Correct | Accuracy |")
        report.append("|---------|-------|---------|----------|")
        for ds_name in sorted(s["datasets"].keys()):
            ds = s["datasets"][ds_name]
            report.append(f"| {ds_name} | {ds['total']} | {ds['correct']} | {ds['accuracy']:.1f}% |")
    
    report.append("\n## Conclusions\n")
    if stats:
        best = stats[0]
        report.append(f"- **Best config:** {best['config']} ({best['accuracy']:.1f}% accuracy)")
        report.append(f"- **Total items evaluated:** {best['total']}")
        
        # Find worst config
        worst = stats[-1]
        report.append(f"- **Worst config:** {worst['config']} ({worst['accuracy']:.1f}% accuracy)")
        
        # Compare baseline vs best pipeline
        baseline = next((s for s in stats if s["config"] == "baseline_plain"), None)
        if baseline and best["config"] != "baseline_plain":
            improvement = best["accuracy"] - baseline["accuracy"]
            report.append(f"- **Improvement over baseline:** {improvement:+.1f} percentage points")
    
    return "\n".join(report)


def main():
    parser = argparse.ArgumentParser(description="Generate evaluation report")
    parser.add_argument("--results-dir", type=str, default="evals/results", help="Results directory")
    parser.add_argument("--output", type=str, default="evals/REPORT.md", help="Output file")
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"Results directory not found: {results_dir}")
        return
    
    results = load_results(results_dir)
    report = generate_report(results)
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    
    print(f"Report generated: {output_path}")
    print(f"\n{report}")


if __name__ == "__main__":
    main()