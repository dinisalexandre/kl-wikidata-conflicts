r"""Evaluates B0, B2 and Naive Bayes on the LABELLED queue (output of annotate.py apply).

Usage (project root):
  python src\evaluate.py data\annotations\queue_labelled.csv
  python src\evaluate.py data\annotations\queue_labelled.csv --prompt evidence       (only one prompt)
  python src\evaluate.py data\annotations\queue_labelled.csv --drop time_gap         (ablation: remove a feature)
  python src\evaluate.py data\annotations\queue_labelled.csv --errors                (list the wrong rows)
  python src\evaluate.py data\annotations\queue_labelled.csv --rc-out results\risk_coverage.csv

- Rows whose label is not same/new/conflict/outdated (e.g. to_check) are left out and counted.
- Naive Bayes: grouped cross-validation by university, repeated with several seeds (small data: one split is noise).
  Reported numbers are means over the seeds (+- standard deviation).
- B0 and B2 need no training: they are read from the columns B0 and B2 of the queue. A B2 'to_check' counts as an error.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "model"))
from naive_bayes import CLASSES, FEATURES, cross_val_proba  # noqa: E402
from metrics import per_class_prf, macro_f1, brier, ece, risk_coverage, lambda_sweep  # noqa: E402

K = len(CLASSES)
LAMBDAS = (0.1, 0.2, 0.3, 0.4, 0.5)


def load_labelled(path, prompt=None, label_col="label"):
    rows, skipped = [], 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if prompt and r.get("prompt") != prompt:
                continue
            lab = (r.get(label_col) or "").strip()
            if lab in CLASSES:
                r[label_col] = lab
                rows.append(r)
            else:
                skipped += 1
    return rows, skipped


def to_pred(values):
    """Class index; a value outside CLASSES (e.g. 'to_check') becomes -1 = never correct."""
    return np.array([CLASSES.index(v) if v in CLASSES else -1 for v in values])


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(centre - half), float(centre + half))


def confusion(y_true, y_pred):
    M = np.zeros((K, K), int)
    for t, p in zip(y_true, y_pred):
        if p >= 0:
            M[t, p] += 1
    return M


def summarize_hard(y, yp):
    n = len(y)
    correct = int((yp == y).sum())
    lo, hi = wilson(correct, n)
    prf = per_class_prf(y, yp, K)
    return {"acc": correct / n, "acc_ci": (lo, hi), "macro_f1": macro_f1(y, yp, K),
            "f1": [p["f1"] for p in prf], "confusion": confusion(y, yp)}


def evaluate(rows, label_col="label", seeds=20, k=5, alpha=1.0, drop=(), lambdas=LAMBDAS):
    unknown = set(drop) - set(FEATURES)
    if unknown:
        raise ValueError("unknown feature(s): " + ", ".join(sorted(unknown)) + ". Available: " + ", ".join(FEATURES))
    feats = {n: v for n, v in FEATURES.items() if n not in set(drop)}
    labels = [r[label_col] for r in rows]
    y = np.array([CLASSES.index(c) for c in labels])
    res = {"n": len(rows), "support": np.bincount(y, minlength=K).tolist(), "drop": list(drop), "seeds": seeds, "methods": {}}
    for name in ("B0", "B2"):
        res["methods"][name] = summarize_hard(y, to_pred([r[name] for r in rows]))

    feat_rows = [{n: r[n] for n in feats} for r in rows]
    groups = [r["university_qid"] for r in rows]
    probas = [cross_val_proba(feat_rows, labels, groups, k=k, alpha=alpha, seed=s, features=feats) for s in range(seeds)]
    per_seed = {"acc": [], "macro_f1": [], "brier": [], "ece": [], "f1": []}
    sweeps = []
    for p in probas:
        yp = p.argmax(axis=1)
        per_seed["acc"].append(float((yp == y).mean()))
        per_seed["macro_f1"].append(macro_f1(y, yp, K))
        per_seed["brier"].append(brier(p, y))
        per_seed["ece"].append(ece(p, y))
        per_seed["f1"].append([c["f1"] for c in per_class_prf(y, yp, K)])
        sweeps.append(lambda_sweep(p, y, lambdas))
    mean_p = np.mean(probas, axis=0)
    nb = {n: (float(np.mean(v)), float(np.std(v))) for n, v in per_seed.items() if n != "f1"}
    nb["f1"] = np.mean(per_seed["f1"], axis=0).tolist()
    nb["confusion"] = confusion(y, mean_p.argmax(axis=1))
    nb["lambda_sweep"] = [{
        "lambda": lam,
        "coverage": float(np.mean([s[i]["coverage"] for s in sweeps])),
        "acc_decided": float(np.nanmean([s[i]["acc_decided"] for s in sweeps])),
        "n_query": float(np.mean([s[i]["n_query"] for s in sweeps]))} for i, lam in enumerate(lambdas)]
    nb["risk_coverage"] = risk_coverage(mean_p, y)
    nb["mean_proba"] = mean_p
    res["methods"]["NaiveBayes"] = nb
    return res


def _cm(M):
    head = "true\\pred " + " ".join(f"{c:>9s}" for c in CLASSES)
    lines = [head] + [f"{c:>9s}  " + " ".join(f"{v:9d}" for v in M[i]) for i, c in enumerate(CLASSES)]
    return "\n".join(lines)


def show(res):
    print(f"n = {res['n']} rows | support: " + "  ".join(f"{c}={s}" for c, s in zip(CLASSES, res["support"])))
    if res["drop"]:
        print("features removed (ablation):", ", ".join(res["drop"]))
    print(f"Naive Bayes: grouped CV by university, {res['seeds']} seeds (mean +- sd)\n")
    print(f"{'method':11s} {'accuracy [95% CI]':24s} {'macroF1':>8s}  " + "  ".join(f"F1-{c}" for c in CLASSES))
    for m, r in res["methods"].items():
        if m == "NaiveBayes":
            acc = f"{r['acc'][0]:.3f}+-{r['acc'][1]:.3f}"
            mf = f"{r['macro_f1'][0]:.3f}"
        else:
            acc = f"{r['acc']:.3f} [{r['acc_ci'][0]:.2f},{r['acc_ci'][1]:.2f}]"
            mf = f"{r['macro_f1']:.3f}"
        f1 = "  ".join(f"{v:{3 + len(c)}.2f}" for v, c in zip(r["f1"], CLASSES))
        print(f"{m:11s} {acc:24s} {mf:>8s}  {f1}")
    nb = res["methods"]["NaiveBayes"]
    print(f"\nNaive Bayes calibration: Brier={nb['brier'][0]:.3f}+-{nb['brier'][1]:.3f}  ECE={nb['ece'][0]:.3f}+-{nb['ece'][1]:.3f}")
    print("lambda sweep (QUERY a human when 1 - p_max > lambda):")
    for r in nb["lambda_sweep"]:
        print(f"  lambda={r['lambda']:.2f}  coverage={r['coverage']:.2f}  acc(decided)={r['acc_decided']:.2f}  queries={r['n_query']:.1f}")
    for m in ("B0", "B2", "NaiveBayes"):
        print(f"\nConfusion matrix {m} (rows = gold):")
        print(_cm(res["methods"][m]["confusion"]))
    small = [c for c, s in zip(CLASSES, res["support"]) if 0 < s < 8]
    absent = [c for c, s in zip(CLASSES, res["support"]) if s == 0]
    if small:
        print("\nWARNING: very few examples for:", ", ".join(small), "-> their F1 is unreliable; say so in the report.")
    if absent:
        print("WARNING: no examples at all for:", ", ".join(absent))


def show_errors(rows, res, label_col="label"):
    print("\nB2 errors:")
    n = 0
    for r in rows:
        if r["B2"] != r[label_col]:
            n += 1
            print(f"  {r.get('id', '')} {r['university_qid']} {r['property']} {r.get('prompt', '')} | {r['value']} | gold={r[label_col]} B2={r['B2']}")
    if not n:
        print("  none")
    print("\nNaive Bayes errors (mean probabilities over the seeds):")
    n = 0
    for r, pr in zip(rows, res["methods"]["NaiveBayes"]["mean_proba"]):
        pred = CLASSES[int(pr.argmax())]
        if pred != r[label_col]:
            n += 1
            print(f"  {r.get('id', '')} {r['university_qid']} {r['property']} {r.get('prompt', '')} | {r['value']} | gold={r[label_col]} NB={pred} (p={pr.max():.2f}) B2={r['B2']}")
    if not n:
        print("  none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("--prompt", choices=["basic", "evidence"])
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--errors", action="store_true", help="list the rows B2 and Naive Bayes get wrong")
    ap.add_argument("--rc-out", help="write the risk-coverage curve (mean probabilities) to this CSV")
    a = ap.parse_args()
    rows, skipped = load_labelled(a.csv_path, prompt=a.prompt)
    if not rows:
        sys.exit("No rows with a valid label (same/new/conflict/outdated).")
    print(f"{skipped} rows left out (label missing or 'to_check')")
    try:
        res = evaluate(rows, seeds=a.seeds, k=a.k, alpha=a.alpha, drop=a.drop)
    except ValueError as e:
        sys.exit(str(e))
    show(res)
    if a.errors:
        show_errors(rows, res)
    if a.rc_out:
        cov, risk = res["methods"]["NaiveBayes"]["risk_coverage"]
        Path(a.rc_out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.rc_out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["coverage", "risk"])
            w.writerows(zip(cov.round(4), risk.round(4)))
        print("risk-coverage curve ->", a.rc_out)


if __name__ == "__main__":
    main()
