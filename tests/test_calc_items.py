import json

import pytest

from superbrain import calc_items as ci
from superbrain.fiber_toolkit import call_tool


def test_deterministic_for_seed():
    assert ci.generate(16, seed=7) == ci.generate(16, seed=7)
    assert ci.generate(16, seed=7) != ci.generate(16, seed=8)


def test_every_template_used_and_all_items_need_review():
    items = ci.generate(len(ci.TEMPLATES) * 2, seed=1)
    tools = {it["check"]["tool"] for it in items}
    assert tools == {t.tool for t in ci.TEMPLATES}
    assert all(it["needs_review"] and it["type"] == "calculation" for it in items)


def test_references_match_toolkit_recomputation():
    for it in ci.generate(40, seed=3):
        out = call_tool(it["check"]["tool"], it["check"]["args"])
        field = it["check"]["field"]
        assert (out["result"][field] if field else out["result"]) == it["reference"]


def test_items_are_json_serialisable_with_unique_ids():
    items = ci.generate(30, seed=2)
    json.dumps(items)
    assert len({it["id"] for it in items}) == 30


def test_many_seeds_never_produce_invalid_args():
    for seed in range(50):
        ci.generate(len(ci.TEMPLATES), seed=seed)


@pytest.mark.parametrize("answer, expected", [
    ("Loss works out to 4.4 dB.\nFINAL: 4.4 dB", True),
    ("FINAL: 4.45 dB", True),
    ("FINAL: 4.6 dB", False),
    ("The loss is 4.4 dB.", False),                 # no FINAL line
    ("FINAL: about 4.4", True),
])
def test_score(answer, expected):
    item = {"reference": 4.4, "tolerance": 0.1}
    assert ci.score(item, answer) is expected


def test_score_handles_thousands_separator():
    assert ci.score({"reference": 10210.9, "tolerance": 5.0}, "FINAL: 10,211 m")


def test_generate_rejects_zero():
    with pytest.raises(ValueError):
        ci.generate(0)


def test_cli_writes_jsonl(tmp_path):
    out = tmp_path / "draft.jsonl"
    ci.main(["--n", "5", "--seed", "1", "--out", str(out)])
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5 and json.loads(lines[0])["needs_review"] is True
