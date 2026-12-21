import json
from types import SimpleNamespace

import pytest

from evals import compare as cmp

CALC = {"id": "c1", "type": "calculation", "question": "loss?", "reference": 4.4, "tolerance": 0.1}
CONCEPT = {"id": "k1", "type": "concept", "question": "why gainer?",
           "must_mention": [["backscatter", "rayleigh"], ["both directions", "average"]],
           "must_not_say": ["real gain"]}


def fake_answer(responses):
    """answer_fn stub: responses[(config_key, id)] -> (text, badge)."""
    def fn(client, question, *, model_id, temperature, use_tools, docs_conn):
        key = ("tools" if use_tools else "plain") + ("+docs" if docs_conn else "")
        item_id = "c1" if question == "loss?" else "k1"
        text, badge = responses[(key, item_id)]
        return SimpleNamespace(text=text, badge=badge, final=None, sources=[],
                               tool_calls=[], latency_s=1.0)
    return fn


# --- scoring --------------------------------------------------------------------
@pytest.mark.parametrize("text, expected", [
    ("Different backscatter; average both directions.", "pass"),
    ("Rayleigh scattering differs.", "partial"),
    ("No idea.", "fail"),
    ("It is a real gain from backscatter, average it.", "fail"),   # must_not_say wins
])
def test_score_rubric(text, expected):
    assert cmp.score_rubric(CONCEPT, text)[0] == expected


def test_score_item_calculation_uses_final_line():
    assert cmp.score_item(CALC, "FINAL: 4.4 dB")[0] == "pass"
    assert cmp.score_item(CALC, "4.4 dB")[0] == "fail"


# --- loading ----------------------------------------------------------------------
def test_load_items_rejects_unreviewed_and_unknown(tmp_path):
    p = tmp_path / "i.jsonl"
    p.write_text(json.dumps({**CALC, "needs_review": True}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs_review"):
        cmp.load_items(p)
    p.write_text(json.dumps({**CALC, "type": "trivia"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown type"):
        cmp.load_items(p)
    p.write_text(json.dumps(CALC) + "\n" + json.dumps(CALC) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        cmp.load_items(p)


# --- running ------------------------------------------------------------------------
RESPONSES = {
    ("plain", "c1"): ("FINAL: 5.0 dB", "unverified"),
    ("plain", "k1"): ("Rayleigh.", "unverified"),
    ("tools", "c1"): ("FINAL: 4.4 dB", "verified"),
    ("tools", "k1"): ("Rayleigh.", "unverified"),
    ("tools+docs", "c1"): ("FINAL: 4.4 dB", "verified"),
    ("tools+docs", "k1"): ("Backscatter differs; average both directions [S1].", "cited"),
}


def test_run_scores_every_config_and_item(tmp_path):
    rows = cmp.run([CALC, CONCEPT], cmp.CONFIGS, None, model_id="m", docs_conn=object(),
                   out=tmp_path / "r.jsonl", answer_fn=fake_answer(RESPONSES))
    got = {(r["config"], r["id"]): r["result"] for r in rows}
    assert got[("answer_plain", "c1")] == "fail"
    assert got[("answer_tools", "c1")] == "pass"
    assert got[("answer_tools_docs", "k1")] == "pass"
    assert got[("answer_plain", "k1")] == "partial"


def test_run_resumes_without_repeating(tmp_path):
    out = tmp_path / "r.jsonl"
    calls = []

    def counting(*args, **kw):
        calls.append(1)
        return fake_answer(RESPONSES)(*args, **kw)

    cmp.run([CALC], ["answer_plain"], None, model_id="m", docs_conn=object(),
            out=out, answer_fn=counting)
    cmp.run([CALC], ["answer_plain"], None, model_id="m", docs_conn=object(),
            out=out, answer_fn=counting)
    assert len(calls) == 1
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1


def test_docs_config_requires_db():
    with pytest.raises(ValueError, match="docs-db"):
        cmp.run([CALC], ["answer_tools_docs"], None, model_id="m", answer_fn=fake_answer(RESPONSES))


def test_unknown_config_rejected():
    with pytest.raises(ValueError, match="unknown config"):
        cmp.run([CALC], ["magic"], None, model_id="m")


# --- analysis -----------------------------------------------------------------------
def test_mcnemar_matches_known_values():
    assert cmp.mcnemar_exact(6, 0) == pytest.approx(0.03125)
    assert cmp.mcnemar_exact(8, 2) == pytest.approx(0.109375)
    assert cmp.mcnemar_exact(0, 0) == 1.0


def test_paired_counts():
    rows = [{"config": "A", "id": str(i), "result": r} for i, r in enumerate(["pass", "pass", "fail", "fail"])]
    rows += [{"config": "B", "id": str(i), "result": r} for i, r in enumerate(["pass", "fail", "pass", "fail"])]
    p = cmp.paired(rows, "A", "B")
    assert (p["both_right"], p["a_only"], p["b_only"], p["both_wrong"]) == (1, 1, 1, 1)


def test_report_and_wrong_verified_count(tmp_path):
    responses = dict(RESPONSES)
    responses[("tools", "c1")] = ("FINAL: 9.9 dB", "verified")   # badge says verified, answer wrong
    rows = cmp.run([CALC, CONCEPT], cmp.CONFIGS, None, model_id="m", docs_conn=object(),
                   answer_fn=fake_answer(responses))
    table = cmp.report(rows)
    tools_line = next(l for l in table.splitlines() if l.startswith("| answer_tools |"))
    assert tools_line.split("|")[7].strip() == "1"          # "Verified but wrong" column
    assert "| answer_tools | answer_plain |" in table   # paired section present


def test_borderline_lists_partial_answers_only(tmp_path):
    rows = cmp.run([CALC, CONCEPT], ["answer_plain"], None, model_id="m",
                   answer_fn=fake_answer(RESPONSES))
    md = cmp.borderline(rows)
    assert "## k1 (answer_plain)" in md and "both directions / average" in md
    assert "c1" not in md


def test_check_isolation_exits_without_env(monkeypatch):
    for v in cmp.ISOLATION_ENV:
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(SystemExit) as e:
        cmp.check_isolation()
    assert e.value.code == 2
