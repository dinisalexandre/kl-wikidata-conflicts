"""Evaluate baselines B0, B1, and B2 side by side against gold annotation labels.

Usage:
  python src/baselines/eval_b1.py
  python src/baselines/eval_b1.py --queue data/annotations/queue_linked.csv --b1 data/annotations/queue_b1.csv
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "kg"))
from rules import CLASSES  # noqa: E402

DEFAULT_QUEUE_LINKED = ROOT / "data" / "annotations" / "queue_linked.csv"
DEFAULT_QUEUE = ROOT / "data" / "annotations" / "queue.csv"
DEFAULT_B1 = ROOT / "data" / "annotations" / "queue_b1.csv"


def _compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    n = len(y_true)
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n if n else 0.0
    cm = {g: {p: 0 for p in CLASSES} for g in CLASSES}
    for g, p in zip(y_true, y_pred):
        if g in cm and p in cm[g]:
            cm[g][p] += 1

    f1s = []
    for c in CLASSES:
        tp = cm[c][c]
        fp = sum(cm[g][c] for g in CLASSES if g != c)
        fn = sum(cm[c][p] for p in CLASSES if p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
    macro_f1 = sum(f1s) / len(CLASSES)
    return {"n": n, "accuracy": acc, "macro_f1": macro_f1, "cm": cm}


def evaluate(queue_path: Path, b1_path: Path) -> int:
    with open(queue_path, newline="", encoding="utf-8-sig") as f:
        q_rows = list(csv.DictReader(f))

    b1_map: dict[str, str] = {}
    if b1_path.exists():
        with open(b1_path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                b1_map[(r.get("id") or "").strip()] = (r.get("B1") or "").strip().lower()

    labeled = [r for r in q_rows if (r.get("label") or "").strip().lower() in CLASSES]
    if not labeled:
        print("no labels yet")
        return 0

    y_true = [(r["label"]).strip().lower() for r in labeled]
    preds = {
        "B0": [(r.get("B0") or "").strip().lower() for r in labeled],
        "B1": [b1_map.get((r.get("id") or "").strip(), "") for r in labeled],
        "B2": [(r.get("B2") or "").strip().lower() for r in labeled],
    }

    metrics = {name: _compute_metrics(y_true, y_pred) for name, y_pred in preds.items()}
    print(f"Evaluated {len(labeled)} labeled triples")
    print(f"{'Metric':<12} {'B0':>10} {'B1':>10} {'B2':>10}")
    print("-" * 45)
    print(
        f"{'Accuracy':<12} "
        f"{metrics['B0']['accuracy']:>10.4f} "
        f"{metrics['B1']['accuracy']:>10.4f} "
        f"{metrics['B2']['accuracy']:>10.4f}"
    )
    print(
        f"{'Macro-F1':<12} "
        f"{metrics['B0']['macro_f1']:>10.4f} "
        f"{metrics['B1']['macro_f1']:>10.4f} "
        f"{metrics['B2']['macro_f1']:>10.4f}"
    )

    print("\nConfusion Matrices (rows = gold, cols = pred):")
    header = "gold\\pred".ljust(10) + "".join(f"{c:>10}" for c in CLASSES)
    for name in ("B0", "B1", "B2"):
        print(f"\n[{name}]")
        print(header)
        cm = metrics[name]["cm"]
        for g in CLASSES:
            print(g.ljust(10) + "".join(f"{cm[g][p]:>10}" for p in CLASSES))
    return 0


def main() -> None:
    default_q = DEFAULT_QUEUE_LINKED if DEFAULT_QUEUE_LINKED.exists() else DEFAULT_QUEUE
    ap = argparse.ArgumentParser(description="Evaluate B0, B1, and B2 side by side")
    ap.add_argument("--queue", type=Path, default=default_q)
    ap.add_argument("--b1", type=Path, default=DEFAULT_B1)
    args = ap.parse_args()
    raise SystemExit(evaluate(args.queue, args.b1))


if __name__ == "__main__":
    main()
