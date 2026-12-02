"""KG bridge: reads the Wikidata snapshots (data/kg_snapshot_*_{rector,students,ranking}.csv)
and builds the KGState of each (university QID, property).

Snapshot columns (as produced by the .rq queries):
  rector : uni, uniLabel, site, reitor, reitorLabel, inicio, fim, rank
  students: uni, uniLabel, valor, data
  ranking : uni, uniLabel, valor, data, metodoLabel
"""
import csv
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import KGState, kg_from_statements, kg_from_series  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_DATE = "2026-11-28"
FILES = {p: ROOT / "data" / f"kg_snapshot_{SNAPSHOT_DATE}_{n}.csv"
         for p, n in {"rector": "rector", "students": "students", "qs_ranking": "ranking"}.items()}
QS_METHOD = "QS World University Rankings"


def qid_of(uri):
    return uri.rsplit("/", 1)[-1].strip()


def parse_date(s):
    """'2021-01-01T00:00:00Z' | '2021-01-01' | '2024' | '2024/25' | '' -> date | None"""
    if not s:
        return None
    s = str(s).strip()
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return date(int(m.group(1)), 1, 1)
    m = re.match(r"(\d{4})", s)
    return date(int(m.group(1)), 1, 1) if m else None


def _rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def load_statements(prop, path=None, qids=None):
    """Returns {qid: [statement dicts]} for one property."""
    path = Path(path) if path else FILES[prop]
    out = {}
    for r in _rows(path):
        q = qid_of(r["uni"])
        if qids is not None and q not in qids:
            continue
        if prop == "rector":
            rank = "preferred" if r.get("rank", "").endswith("PreferredRank") else \
                   "deprecated" if r.get("rank", "").endswith("DeprecatedRank") else "normal"
            if rank == "deprecated":
                continue
            st = {"value": r["reitorLabel"], "start": parse_date(r["inicio"]), "end": parse_date(r["fim"]), "rank": rank}
        elif prop == "students":
            st = {"value": r["valor"], "point_in_time": parse_date(r["data"])}
        elif prop == "qs_ranking":
            if r.get("metodoLabel") != QS_METHOD:
                continue
            st = {"value": r["valor"], "point_in_time": parse_date(r["data"])}
        else:
            raise ValueError(prop)
        out.setdefault(q, []).append(st)
    return out


class KGSnapshot:
    def __init__(self, qids=None, files=None):
        files = files or FILES
        self._st = {p: load_statements(p, files.get(p), qids) for p in FILES}

    def state(self, qid, prop):
        """KGState of (university, property). No statements -> KGState(None, None, 0) (=> class 'new')."""
        stmts = self._st[prop].get(qid, [])
        build = kg_from_statements if prop == "rector" else kg_from_series
        return build(stmts)
