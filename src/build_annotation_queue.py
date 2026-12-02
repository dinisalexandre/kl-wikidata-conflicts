"""Reads extraction files (JSON Lines in data/extractions/), computes for each triple:
KG state, rules (B2), baseline B0 and the 9 Naive Bayes features, and writes a CSV to ANNOTATE
(empty 'label' column) that model/naive_bayes.load_csv can read afterwards.

Usage (from the project root):
  python src\\build_annotation_queue.py data\\extractions\\*.jsonl --out data\\annotations\\queue.csv
Optional fields in each record (contract with the extraction part):
  evidence_in_text (bool), link_qid (str), link_score (float)
"""
import argparse
import csv
import glob
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
for sub in ("kg", "model", "baselines"):
    sys.path.insert(0, str(SRC / sub))
from kg_bridge import KGSnapshot, parse_date  # noqa: E402
from rules import Triple, features, classify_rules  # noqa: E402
from featurize import nb_features  # noqa: E402
from b0 import b0_predict  # noqa: E402
from naive_bayes import FEATURES  # noqa: E402


def evidence_flag(rec):
    if rec.get("prompt") == "basic":
        return "na"                                   # basic prompt has no supporting sentence
    v = rec.get("evidence_in_text")
    return "na" if v is None else ("yes" if v else "no")


def link_ok(rec, min_score=0.8):
    q, s = rec.get("link_qid"), rec.get("link_score")
    if q is None and s is None:
        return True                                   # no linking info yet -> assume reliable
    return (q in (None, rec["university_qid"])) and (s is None or float(s) >= min_score)


def process(rec, kg_snapshot):
    prop, qid = rec["property"], rec["university_qid"]
    kg = kg_snapshot.state(qid, prop)
    t = Triple(rec["value"], parse_date(rec.get("date_in_text")), parse_date(rec["page_date"]))
    nb = nb_features(prop, kg, t, evidence_valid=evidence_flag(rec), link_reliable=link_ok(rec))
    f = features(kg, t, prop)
    return {
        "id": "", "university_qid": qid, "property": prop, "value": rec["value"],
        "text_date": rec.get("date_in_text") or "", "page_date": rec["page_date"],
        "page_url": rec.get("page_url", ""), "sentence": rec.get("sentence", ""), "prompt": rec.get("prompt", ""),
        "kg_value": kg.current_value or "", "kg_start": kg.start.isoformat() if kg.start else "",
        "B0": b0_predict(kg, t, prop), "B2": classify_rules(f),
        **nb, "label": "",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="data/annotations/queue.csv")
    a = ap.parse_args()
    files = [p for pat in a.inputs for p in glob.glob(pat)]
    recs = [json.loads(line) for p in files for line in open(p, encoding="utf-8") if line.strip()]
    qids = {r["university_qid"] for r in recs}
    snap = KGSnapshot(qids)
    rows = [process(r, snap) for r in recs]
    for i, r in enumerate(rows, 1):
        r["id"] = f"T{i:03d}"
    cols = ["id", "university_qid", "property", "value", "text_date", "page_date", "page_url", "sentence",
            "prompt", "kg_value", "kg_start", "B0", "B2", *FEATURES, "label"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} triples -> {a.out}")


if __name__ == "__main__":
    main()
