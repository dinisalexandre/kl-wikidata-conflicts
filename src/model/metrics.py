"""Métricas: F1 por classe, Brier, ECE, curva risco–cobertura e varrimento de lambda."""
import numpy as np


def to_index(y, classes):
    return np.array([classes.index(c) for c in y])


def per_class_prf(y_true, y_pred, n_classes):
    out = []
    for k in range(n_classes):
        tp = np.sum((y_pred == k) & (y_true == k))
        fp = np.sum((y_pred == k) & (y_true != k))
        fn = np.sum((y_pred != k) & (y_true == k))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        out.append({"precision": p, "recall": r, "f1": f1, "support": int(np.sum(y_true == k)), "present": bool(tp + fp + fn)})
    return out


def macro_f1(y_true, y_pred, n_classes):
    """Média só das classes que aparecem (no real ou no previsto)."""
    rows = [r for r in per_class_prf(y_true, y_pred, n_classes) if r["present"]]
    return float(np.mean([r["f1"] for r in rows])) if rows else 0.0


def brier(proba, y_true):
    onehot = np.eye(proba.shape[1])[y_true]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def ece(proba, y_true, n_bins=10):
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def risk_coverage(proba, y_true):
    """Ordena por confiança; devolve (cobertura, risco) para cada limiar."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true).astype(float)
    order = np.argsort(-conf, kind="stable")
    cum_correct = np.cumsum(correct[order])
    k = np.arange(1, len(conf) + 1)
    return k / len(conf), 1.0 - cum_correct / k


def lambda_sweep(proba, y_true, lams):
    """Para cada lambda: fração decidida automaticamente, exatidão nessas, nº de consultas."""
    pmax = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true)
    res = []
    for lam in lams:
        decided = (1.0 - pmax) <= lam
        res.append({
            "lambda": lam,
            "coverage": float(decided.mean()),
            "acc_decided": float(correct[decided].mean()) if decided.any() else float("nan"),
            "n_query": int((~decided).sum()),
        })
    return res
