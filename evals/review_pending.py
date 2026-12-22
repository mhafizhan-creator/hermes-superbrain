"""Review pending eval items from real use.

Reads evals/datasets/from_use_pending.jsonl, lets you keep/edit/delete each
item, then moves kept items into evals/datasets/general_reviewed.jsonl with
needs_review=false.

Usage:
    python -m evals.review_pending
"""

from __future__ import annotations

import json
from pathlib import Path

_EVALS_DIR = Path(__file__).resolve().parent
PENDING = _EVALS_DIR / "datasets" / "from_use_pending.jsonl"
REVIEWED = _EVALS_DIR / "datasets" / "general_reviewed.jsonl"


def _load_jsonl(path: Path) -> list[dict]:
    items: list[dict] = []
    if not path.exists():
        return items
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            items.append(json.loads(line))
    return items


def _save_jsonl(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")


def review() -> None:
    pending = _load_jsonl(PENDING)
    if not pending:
        print("No pending items to review.")
        return

    kept: list[dict] = []
    to_keep_in_pending: list[dict] = []

    for item in pending:
        print("\n" + "=" * 60)
        print(f"ID: {item.get('id')}")
        print(f"Type: {item.get('type')} | Dataset: {item.get('dataset')}")
        print(f"Question: {item.get('question')}")
        print(f"Model answer: {item.get('model_answer')}")
        print(f"Badge: {item.get('badge')} | Path: {item.get('path')}")
        correction = item.get("correct_answer")
        print(f"Correction: {correction if correction else '<none yet>'}")

        choice = input("\n(k)eep / (e)dit / (s)kip / (q)uit: ").strip().lower()

        if choice == "q":
            # Put this item and all remaining unreviewed items back in pending
            to_keep_in_pending.append(item)
            break
        elif choice == "s":
            to_keep_in_pending.append(item)
            continue
        elif choice == "e":
            new_q = input(f"Question [{item.get('question')}]: ").strip()
            new_a = input(f"Correct answer [{item.get('correct_answer') or ''}]: ").strip()
            item["question"] = new_q or item["question"]
            item["correct_answer"] = new_a or item.get("correct_answer")
            item["needs_review"] = False
            kept.append(item)
        else:  # keep
            item["needs_review"] = False
            kept.append(item)

    # Add any items after the quit point back to pending
    current_index = pending.index(item) if item in pending else len(pending) - 1
    to_keep_in_pending.extend(pending[current_index + 1:])

    # Merge kept items into reviewed (avoid duplicates by id)
    reviewed = _load_jsonl(REVIEWED)
    existing_ids = {it.get("id") for it in reviewed}
    for item in kept:
        if item.get("id") not in existing_ids:
            reviewed.append(item)
    _save_jsonl(REVIEWED, reviewed)

    # Write back remaining pending items
    _save_jsonl(PENDING, to_keep_in_pending)

    print(f"\nDone. Kept {len(kept)} items to reviewed, {len(to_keep_in_pending)} remain pending.")


if __name__ == "__main__":
    review()
