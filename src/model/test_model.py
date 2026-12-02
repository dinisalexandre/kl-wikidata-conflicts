import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np
from naive_bayes import CategoricalNaiveBayes, decide, group_kfold_indices
from metrics import ece, brier, risk_coverage

TOY = {"f": ["0", "1"]}


def toy_fit():
    # classe A: f=1 em 3 de 4; classe B: f=1 em 1 de 4; alpha=1
    rows = [{"f": "1"}] * 3 + [{"f": "0"}] + [{"f": "1"}] + [{"f": "0"}] * 3
    y = ["A"] * 4 + ["B"] * 4
    return CategoricalNaiveBayes(TOY, ["A", "B"], alpha=1.0).fit(rows, y)


def test_hand_computed_posterior():
    # prior = (4+1)/(8+2)=0.5 ; P(f=1|A)=(3+1)/(4+2)=2/3 ; P(f=1|B)=(1+1)/(4+2)=1/3
    p = toy_fit().predict_proba([{"f": "1"}])[0]
    assert abs(p[0] - 2 / 3) < 1e-9 and abs(p[1] - 1 / 3) < 1e-9


def test_probabilities_sum_to_one_and_smoothing():
    m = toy_fit()
    p = m.predict_proba([{"f": "0"}, {"f": "1"}])
    assert np.allclose(p.sum(axis=1), 1.0) and (p > 0).all()


def test_invalid_value_raises():
    try:
        toy_fit().predict_proba([{"f": "2"}])
        assert False
    except ValueError:
        pass


def test_decide_threshold():
    assert decide(np.array([0.54, 0.46]), 0.25)["action"] == "QUERY"   # 1-0.54=0.46 > 0.25
    assert decide(np.array([0.83, 0.17]), 0.25)["action"] == "DECIDE"  # 1-0.83=0.17 <= 0.25


def test_group_kfold_keeps_groups_together():
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    for tr, te in group_kfold_indices(groups, k=2, seed=1):
        assert not set(groups[tr]) & set(groups[te])


def test_metrics_sanity():
    p = np.array([[0.9, 0.1], [0.2, 0.8]])
    y = np.array([0, 1])
    assert brier(p, y) < 0.1 and ece(p, y) < 0.25
    cov, risk = risk_coverage(p, y)
    assert cov[-1] == 1.0 and risk[-1] == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
