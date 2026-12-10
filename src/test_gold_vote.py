import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gold_vote as g  # noqa: E402

FIELDS = ["uid", "university_qid", "property", "value", "label", "notes", "annotator"]


def make_sheet(path, labels, delim=","):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=delim)
        w.writerow(FIELDS)
        for i, lab in enumerate(labels, 1):
            w.writerow([f"U{i:03d}", f"Q{i}", "students", str(100 * i), lab, "", "x"])


def test_majority():
    assert g.majority(["same", "same", "new"]) == "same"
    assert g.majority(["same", "new", "outdated"]) is None
    assert g.majority(["new", "new", "new"]) == "new"


def test_cohen_perfect_and_chance():
    po, pe, k = g.cohen(["a", "b", "a", "b"], ["a", "b", "a", "b"])
    assert po == 1 and k == 1
    po, pe, k = g.cohen(["a", "a", "b", "b"], ["a", "b", "a", "b"])
    assert po == 0.5 and abs(k) < 1e-9


def test_fleiss_known_value():
    # all agree -> 1.0 (categories vary across subjects so Pe < 1)
    votes = [["a"] * 3, ["b"] * 3, ["a"] * 3, ["b"] * 3]
    assert g.fleiss(votes) == pytest.approx(1.0)
    # perfectly split every time -> negative
    votes = [["a", "a", "b"]] * 4
    assert g.fleiss(votes) < 0.1


def test_vote_and_write(tmp_path):
    a, b, c = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv"
    make_sheet(a, ["same", "new", "outdated", "same"], delim="\t")  # delimiter is detected
    make_sheet(b, ["same", "same", "conflict", "to_check"])
    make_sheet(c, ["same", "new", "new", "outdated"])
    groups = [g.load_group([p]) for p in (a, b, c)]
    rows, skipped = g.vote(groups, ["A", "B", "C"])
    gold = {u: x for u, _, _, x in rows}
    assert skipped == []
    assert gold == {"U001": "same", "U002": "new", "U003": None, "U004": None}
    out = g.write_gold_sheets([a], rows, ["A", "B", "C"], tmp_path)
    _, data, _ = g.read_sheet(out[0])
    by = {r["uid"]: r for r in data}
    assert by["U002"]["label"] == "new" and "votes" in by["U002"]["notes"]
    assert by["U003"]["label"] == ""  # no majority -> left for a human


def test_different_triple_is_refused(tmp_path):
    a, b, c = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv"
    make_sheet(a, ["same"]); make_sheet(b, ["same"]); make_sheet(c, ["same"])
    # change the value in sheet c
    text = c.read_text(encoding="utf-8").replace("100", "999")
    c.write_text(text, encoding="utf-8")
    groups = [g.load_group([p]) for p in (a, b, c)]
    with pytest.raises(ValueError):
        g.vote(groups, ["A", "B", "C"])


def test_invalid_or_missing_label_is_left_out(tmp_path):
    a, b, c = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv"
    make_sheet(a, ["same", "new"]); make_sheet(b, ["same", ""]); make_sheet(c, ["same", "new"])
    groups = [g.load_group([p]) for p in (a, b, c)]
    rows, skipped = g.vote(groups, ["A", "B", "C"])
    assert [r[0] for r in rows] == ["U001"] and skipped == ["U002"]


def test_apply_decisions():
    rows = [("U001", ("Q", "p", "v"), ["a", "a", "b"], "a"), ("U002", ("Q", "p", "w"), ["same", "new", "outdated"], None)]
    out = g.apply_decisions(rows, {"U002": "to_check"})
    assert out[1][3] == "to_check"
    with pytest.raises(ValueError):
        g.apply_decisions(rows, {"U001": "new"})      # already has a majority
    with pytest.raises(ValueError):
        g.apply_decisions(rows, {"U002": "CHECK"})    # invalid label
    with pytest.raises(ValueError):
        g.apply_decisions(rows, {"U099": "same"})     # unknown triple
