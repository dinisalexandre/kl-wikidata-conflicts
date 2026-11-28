"""Loads the CSV of reitor_atual.rq -> {qid: (name, KGState)}. Usage: python snapshot.py <csv>"""
import sys, pandas as pd
from datetime import date
from rules import kg_from_statements

def _d(x):
    if pd.isna(x): return None
    if str(x).startswith("http"): return date.max   # Wikidata "unknown value" (genid): the term ENDED, date unknown
    return date.fromisoformat(str(x)[:10])

def load(path):
    df = pd.read_csv(path); df["qid"] = df.uni.str.extract(r"(Q\d+)$")
    out = {}
    for qid, g in df.groupby("qid"):
        stm = [dict(value=r.reitorLabel if pd.notna(r.reitor) else None, start=_d(r.inicio), end=_d(r.fim),
                    rank="preferred" if str(r["rank"]).endswith("PreferredRank") else "normal") for _, r in g.iterrows()]
        out[qid] = (g.uniLabel.iloc[0], kg_from_statements(stm))
    return out

if __name__ == "__main__":
    kgs = load(sys.argv[1])
    for q in ["Q310695", "Q161976", "Q151510", "Q1476364", "Q470487", "Q154561", "Q168426"]:
        n, k = kgs[q]; print(f"{q:9} {n[:30]:30} current={k.current_value!s:28} start={k.start} n_distinct_current={k.n_current}")
