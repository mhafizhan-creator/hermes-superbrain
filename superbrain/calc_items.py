"""Draft generator for fiber CALCULATION eval items (roadmap #7).

Fills question templates with realistic values and computes the reference
answer with fiber_toolkit, so the owner only has to review, edit or delete.
Every item is written with needs_review=True. Concept and troubleshooting
items are NOT generated: they must come from the owner's own experience.

Usage:
    python -m superbrain.calc_items --n 20 --seed 1 --out evals/datasets/fiber_calc_draft.jsonl

Edit TEMPLATES to match the jobs you actually do (lengths, splice spacing,
connector counts, Tx/Rx specs, split ratios).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from typing import Any, Callable

from superbrain.fiber_toolkit import (DEFAULT_ATTEN_DB_PER_KM, DEFAULT_CONNECTOR_DB,
                                      DEFAULT_SPLICE_DB, DEFAULT_SPLITTER_EXCESS_DB, call_tool)


def _assume(wl: int) -> str:
    return (f" Assume {DEFAULT_ATTEN_DB_PER_KM[wl]} dB/km, {DEFAULT_SPLICE_DB} dB per splice "
            f"and {DEFAULT_CONNECTOR_DB} dB per connector.")

FINAL_RE = re.compile(r"^\s*FINAL:\s*(.+?)\s*$", re.MULTILINE)
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")


@dataclass(frozen=True)
class Template:
    key: str
    tool: str
    field: str | None              # dict field to read, or None for scalar results
    unit: str
    tolerance: float
    make: Callable[[random.Random], tuple[str, dict[str, Any]]]


def _budget(rng: random.Random) -> tuple[str, dict[str, Any]]:
    length = round(rng.uniform(1, 40), 1)
    wl = rng.choice([1310, 1550])
    splices = max(0, round(length / rng.choice([2, 4, 6])))
    connectors = rng.choice([2, 2, 4])
    q = (f"A {length} km single-mode link at {wl} nm has {splices} fusion splices and "
         f"{connectors} mated connectors. What is the total link loss in dB?" + _assume(wl))
    return q, {"length_km": length, "wavelength_nm": wl, "splices": splices,
               "connectors": connectors}


def _pon_budget(rng: random.Random) -> tuple[str, dict[str, Any]]:
    length = round(rng.uniform(2, 20), 1)
    split = rng.choice([8, 16, 32, 64])
    splices = rng.randint(2, 8)
    q = (f"A PON drop is {length} km at 1550 nm with a 1:{split} splitter, {splices} "
         f"splices and 2 connectors. What is the total loss in dB?" + _assume(1550)
         + f" Splitter loss is 10*log10(N) plus {DEFAULT_SPLITTER_EXCESS_DB} dB excess.")
    return q, {"length_km": length, "wavelength_nm": 1550, "splices": splices,
               "connectors": 2, "split_ratio": split}


def _margin(rng: random.Random) -> tuple[str, dict[str, Any]]:
    tx = rng.choice([-3, 0, 2, 3, 5])
    rx = rng.choice([-28, -26, -24, -20, -18])
    loss = round(rng.uniform(5, 22), 1)
    q = (f"Transmitter minimum output is {tx} dBm, receiver sensitivity is {rx} dBm and "
         f"total link loss is {loss} dB. With a 3 dB safety margin, what margin remains in dB?")
    return q, {"tx_min_dbm": tx, "rx_sens_dbm": rx, "total_loss_db": loss}


def _reach(rng: random.Random) -> tuple[str, dict[str, Any]]:
    tx = rng.choice([0, 2, 3])
    rx = rng.choice([-26, -24, -20])
    splices = rng.randint(0, 6)
    q = (f"Tx minimum {tx} dBm, Rx sensitivity {rx} dBm, 1550 nm, {splices} splices and "
         f"2 connectors, 3 dB safety margin. What is the maximum fiber length in km?" + _assume(1550))
    return q, {"tx_min_dbm": tx, "rx_sens_dbm": rx, "wavelength_nm": 1550,
               "splices": splices, "connectors": 2}


def _otdr_distance(rng: random.Random) -> tuple[str, dict[str, Any]]:
    us = round(rng.uniform(5, 400), 1)
    q = (f"An OTDR event appears at a round-trip time of {us} microseconds. With a group "
         f"index of 1.468, how far away is the event in metres?")
    return q, {"round_trip_s": us * 1e-6}


def _otdr_resolution(rng: random.Random) -> tuple[str, dict[str, Any]]:
    ns = rng.choice([5, 10, 30, 100, 300, 1000])
    q = (f"Roughly what spatial resolution in metres does a {ns} ns OTDR pulse give "
         f"(group index 1.468)?")
    return q, {"pulse_width_s": ns * 1e-9}


def _bidir(rng: random.Random) -> tuple[str, dict[str, Any]]:
    a = round(rng.uniform(-0.15, 0.10), 2)
    b = round(rng.uniform(0.05, 0.30), 2)
    q = (f"An OTDR reads a splice as {a} dB from end A and {b} dB from end B. What is "
         f"the true splice loss in dB?")
    return q, {"a_to_b_db": a, "b_to_a_db": b}


def _dbm(rng: random.Random) -> tuple[str, dict[str, Any]]:
    dbm = rng.choice([-20, -13, -7, -3, 0, 3, 7, 10])
    return f"Convert {dbm} dBm to milliwatts.", {"dbm": dbm}


TEMPLATES: list[Template] = [
    Template("budget", "link_loss_budget", "total_db", "dB", 0.1, _budget),
    Template("pon_budget", "link_loss_budget", "total_db", "dB", 0.2, _pon_budget),
    Template("margin", "power_margin_db", None, "dB", 0.1, _margin),
    Template("reach", "max_reach_km", None, "km", 0.5, _reach),
    Template("otdr_distance", "otdr_distance_m", None, "m", 5.0, _otdr_distance),
    Template("otdr_resolution", "otdr_resolution_m", None, "m", 0.5, _otdr_resolution),
    Template("bidir_splice", "bidirectional_splice_loss_db", None, "dB", 0.01, _bidir),
    Template("dbm_to_mw", "dbm_to_mw", None, "mW", 0.01, _dbm),
]


def generate(n: int, seed: int = 1, templates: list[Template] | None = None) -> list[dict[str, Any]]:
    """Generate n draft items, cycling through templates. Deterministic for a seed."""
    if n < 1:
        raise ValueError("n must be >= 1")
    templates = templates or TEMPLATES
    rng = random.Random(seed)
    items = []
    for i in range(n):
        t = templates[i % len(templates)]
        question, args = t.make(rng)
        out = call_tool(t.tool, args)
        if not out["ok"]:
            raise RuntimeError(f"template {t.key} produced invalid args: {out['error']}")
        ref = out["result"][t.field] if t.field else out["result"]
        items.append({
            "id": f"fiber_calc_{seed}_{i + 1:03d}",
            "dataset": "fiber",
            "type": "calculation",
            "question": question,
            "reference": ref,
            "unit": t.unit,
            "tolerance": t.tolerance,
            "check": {"tool": t.tool, "args": args, "field": t.field},
            "needs_review": True,
        })
    return items


def score(item: dict[str, Any], answer_text: str) -> bool:
    """True if a number on the answer's FINAL: line is within tolerance of the reference.
    A missing FINAL: line scores as wrong."""
    finals = FINAL_RE.findall(answer_text or "")
    if not finals:
        return False
    nums = [float(x) for x in NUM_RE.findall(THOUSANDS_RE.sub("", finals[-1]))]
    return any(abs(x - item["reference"]) <= item["tolerance"] for x in nums)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="evals/datasets/fiber_calc_draft.jsonl")
    a = p.parse_args(argv)
    items = generate(a.n, a.seed)
    with open(a.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} draft items to {a.out} (all need_review=True)")


if __name__ == "__main__":
    main()
