"""Tests the rules on the cases in data/annotations/annotation_template.csv."""
import csv, re, sys
from datetime import date
from rules import KGState, Triple, features, classify_rules
from pathlib import Path


ACCESS = date(2026, 11, 28)   # PLACEHOLDER: use the real access date of each page
def d(s):
    m = re.search(r"\d{4}-\d{2}-\d{2}", s or "")
    return date.fromisoformat(m.group()) if m else None

path = Path(__file__).resolve().parents[2] / "data" / "annotations" / "annotation_template.csv"
rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
ok = 0
for r in rows:
    no_current = r["kg_current_value"].startswith("no current")
    kg = KGState(None if no_current else r["kg_current_value"], None if no_current else d(r["kg_value_date_or_note"]))
    t = Triple(r["page_value"], d(r["page_value_date"]), ACCESS)
    f = features(kg, t); pred = classify_rules(f)
    good = pred == r["class"]; ok += good
    print(f'{r["id"]} {r["university"][:28]:28} expected={r["class"]:9} rules={pred:9} {"OK" if good else "ERROR"}  {f["temporal_gap"]}')
print(f"\n{ok}/{len(rows)} correct")
