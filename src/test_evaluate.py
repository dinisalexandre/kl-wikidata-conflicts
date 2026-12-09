import csv
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest
import evaluate as ev
from naive_bayes import CLASSES, FEATURES


def fake_csv(path, n_univ=20, per=3, seed=1):
    rng = np.random.default_rng(seed)
    cols = ["id", "university_qid", "prompt", "value", "B0", "B2", *FEATURES, "label"]
    rows = []
    for u in range(n_univ):
        for j in range(per):
            lab = str(rng.choice(CLASSES, p=[0.2, 0.15, 0.05, 0.6]))
            r = {n: list(FEATURES[n])[int(rng.integers(len(list(FEATURES[n]))))] for n in FEATURES}
            r.update({"id": f"T{len(rows)}", "value": f"v{u}", "university_qid": f"Q{u}", "prompt": "basic" if j % 2 else "evidence",
                      "B0": "conflict", "B2": lab if rng.random() < 0.8 else "to_check", "label": lab})
            rows.append(r)
    rows.append({**rows[0], "id": "TX", "label": "to_check"})
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def test_load_skips_to_check_and_filters_prompt():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "q.csv"; fake_csv(p)
        rows, skipped = ev.load_labelled(p)
        assert skipped == 1 and len(rows) == 60
        rows_b, _ = ev.load_labelled(p, prompt="basic")
        assert 0 < len(rows_b) < 60 and all(r["prompt"] == "basic" for r in rows_b)


def test_evaluate_shapes_and_b2_to_check_counts_as_error():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "q.csv"; fake_csv(p)
        rows, _ = ev.load_labelled(p)
        res = ev.evaluate(rows, seeds=3, k=5)
        assert res["n"] == 60 and sum(res["support"]) == 60
        assert set(res["methods"]) == {"B0", "B2", "NaiveBayes"}
        b2_wrong = sum(r["B2"] != r["label"] for r in rows)
        assert res["methods"]["B2"]["acc"] == pytest.approx(1 - b2_wrong / 60)
        nb = res["methods"]["NaiveBayes"]
        assert 0 <= nb["ece"][0] <= 1 and len(nb["lambda_sweep"]) == len(ev.LAMBDAS)
        assert res["methods"]["B0"]["confusion"].sum() == 60
        ev.show(res)


def test_ablation_and_unknown_feature():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "q.csv"; fake_csv(p)
        rows, _ = ev.load_labelled(p)
        res = ev.evaluate(rows, seeds=2, drop=["time_gap"])
        assert res["drop"] == ["time_gap"]
        with pytest.raises(ValueError):
            ev.evaluate(rows, seeds=2, drop=["nope"])


def test_wilson_interval():
    lo, hi = ev.wilson(5, 10)
    assert lo < 0.5 < hi and 0 <= lo and hi <= 1


def test_show_errors_prints_wrong_rows(capsys):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "q.csv"; fake_csv(p)
        rows, _ = ev.load_labelled(p)
        res = ev.evaluate(rows, seeds=2)
        ev.show_errors(rows, res)
        out = capsys.readouterr().out
        assert "B2 errors:" in out and "Naive Bayes errors" in out and "gold=" in out
