"""Comparison run for v1.0: plain vs tools vs tools+docs on the reviewed fiber set.

Usage:
    python -m evals.compare --items evals/datasets/fiber_reviewed.jsonl \
        --model qwen3.8-4b-distill --docs-db cache/fiber_docs.db \
        --out evals/results/compare_2026-12-21.jsonl

Item formats (JSONL, one per line):
  calculation:  {"id", "type": "calculation", "question", "reference", "tolerance", ...}
                (as produced by superbrain.calc_items)
  concept / troubleshooting:
                {"id", "type": "concept", "question",
                 "must_mention": [["backscatter", "rayleigh"], ["both directions", "average"]],
                 "must_not_say": ["real gain"]}
Every item must have needs_review false (or absent).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

from superbrain import calc_items
from superbrain.answer import answer

CONFIGS: dict[str, dict[str, Any]] = {
    "answer_plain": {"use_tools": False, "docs": False},
    "answer_tools": {"use_tools": True, "docs": False},
    "answer_tools_docs": {"use_tools": True, "docs": True},
}
ISOLATION_ENV = ("SUPERBRAIN_EVAL_ISOLATE_MEMORY", "NEON_EVAL_MODE", "SPECULATIVE_DECODING_OFF")


# --- loading & scoring ----------------------------------------------------------
def load_items(path: str | Path) -> list[dict[str, Any]]:
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("needs_review"):
            raise ValueError(f"line {n} ({item.get('id')}): needs_review is true; review it first")
        if item.get("type") not in {"calculation", "concept", "troubleshooting"}:
            raise ValueError(f"line {n} ({item.get('id')}): unknown type {item.get('type')!r}")
        items.append(item)
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate item ids")
    return items


def score_rubric(item: dict[str, Any], text: str) -> tuple[str, list[list[str]]]:
    """Return ("pass" | "partial" | "fail", missing_points)."""
    low = (text or "").lower()
    if any(bad.lower() in low for bad in item.get("must_not_say", [])):
        return "fail", []
    points = item.get("must_mention", [])
    missing = [p for p in points if not any(s.lower() in low for s in p)]
    if not missing:
        return "pass", []
    return ("partial" if len(missing) < len(points) else "fail"), missing


def score_item(item: dict[str, Any], text: str) -> tuple[str, list[list[str]]]:
    if item["type"] == "calculation":
        return ("pass" if calc_items.score(item, text) else "fail"), []
    return score_rubric(item, text)


# --- running ----------------------------------------------------------------------
def check_isolation() -> None:
    missing = [v for v in ISOLATION_ENV if os.environ.get(v) != "1"]
    if missing:
        print(f"refusing to run: set {', '.join(missing)}=1 (eval isolation)", file=sys.stderr)
        raise SystemExit(2)


def _done_keys(out: Path) -> set[tuple[str, str]]:
    if not out.exists():
        return set()
    keys = set()
    for line in out.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            keys.add((r["config"], r["id"]))
    return keys


def run(items: list[dict[str, Any]], configs: Iterable[str], client: Any, *,
        model_id: str, docs_conn: Any = None, out: Path | None = None,
        answer_fn: Callable[..., Any] = answer) -> list[dict[str, Any]]:
    """Run every item through every config. Appends rows to `out` as it goes and
    skips (config, id) pairs already in `out`, so an interrupted run can resume."""
    configs = list(configs)
    for c in configs:
        if c not in CONFIGS:
            raise ValueError(f"unknown config {c!r}; choose from {sorted(CONFIGS)}")
        if CONFIGS[c]["docs"] and docs_conn is None:
            raise ValueError(f"config {c} needs --docs-db")
    done = _done_keys(out) if out else set()
    rows = []
    for config in configs:
        spec = CONFIGS[config]
        for item in items:
            if (config, item["id"]) in done:
                continue
            a = answer_fn(client, item["question"], model_id=model_id, temperature=0.0,
                          use_tools=spec["use_tools"],
                          docs_conn=docs_conn if spec["docs"] else None)
            result, missing = score_item(item, a.text)
            row = {"config": config, "id": item["id"], "type": item["type"],
                   "result": result, "missing": missing, "badge": a.badge,
                   "final": a.final, "sources": a.sources,
                   "tools_ok": sum(1 for t in a.tool_calls if t["result"].get("ok")),
                   "latency_s": round(a.latency_s, 3), "model": model_id,
                   "temperature": 0.0, "question": item["question"], "answer": a.text}
            rows.append(row)
            if out:
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
    return rows


# --- analysis -----------------------------------------------------------------------
def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    ra = {r["id"]: r["result"] == "pass" for r in rows if r["config"] == a}
    rb = {r["id"]: r["result"] == "pass" for r in rows if r["config"] == b}
    common = sorted(set(ra) & set(rb))
    both = sum(ra[i] and rb[i] for i in common)
    a_only = sum(ra[i] and not rb[i] for i in common)
    b_only = sum(rb[i] and not ra[i] for i in common)
    neither = len(common) - both - a_only - b_only
    return {"a": a, "b": b, "n": len(common), "both_right": both, "a_only": a_only,
            "b_only": b_only, "both_wrong": neither, "p": mcnemar_exact(a_only, b_only)}


def report(rows: list[dict[str, Any]]) -> str:
    configs = [c for c in CONFIGS if any(r["config"] == c for r in rows)]
    types = ["calculation", "concept", "troubleshooting"]
    lines = ["| Config | Calculation | Concept | Troubleshooting | Total | Badges (V/C/!/U) "
             "| Verified but wrong | p50 latency |",
             "|---|---|---|---|---|---|---|---|"]
    for c in configs:
        rs = [r for r in rows if r["config"] == c]
        cells = []
        for t in types:
            sub = [r for r in rs if r["type"] == t]
            cells.append(f"{sum(r['result'] == 'pass' for r in sub)}/{len(sub)}" if sub else "—")
        total = f"{sum(r['result'] == 'pass' for r in rs)}/{len(rs)}"
        badges = "/".join(str(sum(r["badge"] == b for r in rs))
                          for b in ("verified", "cited", "check_this", "unverified"))
        wrong_verified = sum(r["badge"] == "verified" and r["result"] != "pass" for r in rs)
        p50 = statistics.median(r["latency_s"] for r in rs) if rs else 0
        lines.append(f"| {c} | {' | '.join(cells)} | {total} | {badges} | {wrong_verified} | {p50:.1f} s |")
    lines += ["", "| A | B | n | both right | A only | B only | both wrong | p |",
              "|---|---|---|---|---|---|---|---|"]
    for i, a in enumerate(configs):
        for b in configs[i + 1:]:
            p = paired(rows, b, a)   # later config first: "does B beat A?"
            lines.append(f"| {p['a']} | {p['b']} | {p['n']} | {p['both_right']} | {p['a_only']} "
                         f"| {p['b_only']} | {p['both_wrong']} | {p['p']:.3f} |")
    return "\n".join(lines)


def borderline(rows: list[dict[str, Any]]) -> str:
    """Markdown list of partial rubric answers for the owner to judge by eye."""
    parts = ["# Borderline answers (partial). Judge by eye; override in your notes.", ""]
    for r in rows:
        if r["result"] != "partial":
            continue
        missing = "; ".join(" / ".join(p) for p in r["missing"])
        parts += [f"## {r['id']} ({r['config']})", f"**Q:** {r['question']}", "",
                  f"**Missing:** {missing}", "", r["answer"].strip(), "", "---", ""]
    return "\n".join(parts)


# --- CLI ------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    from superbrain.fiber_docs import connect
    from superbrain.tool_loop import LMStudioClient

    p = argparse.ArgumentParser(description="v1.0 comparison run")
    p.add_argument("--items", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
    p.add_argument("--docs-db")
    p.add_argument("--out", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    a = p.parse_args(argv)

    check_isolation()
    items = load_items(a.items)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    docs = connect(a.docs_db) if a.docs_db else None
    run(items, a.configs, LMStudioClient(a.model, a.base_url), model_id=a.model,
        docs_conn=docs, out=out)

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    table = report(rows)
    out.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    out.with_name(out.stem + "_borderline.md").write_text(borderline(rows), encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
