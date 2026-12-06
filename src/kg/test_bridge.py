"""Tests the KG bridge + queue on tiny fake snapshots with the SAME headers as the real ones."""
import csv, json, tempfile, subprocess, sys
from pathlib import Path
from datetime import date
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kg_bridge import KGSnapshot, parse_date

U = "http://www.wikidata.org/entity/"
P = "http://wikiba.se/ontology#"

def write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)

def fake(tmp):
    write(tmp / "r.csv", "uni,uniLabel,site,reitor,reitorLabel,inicio,fim,rank".split(","), [
        [U+"Q310695","TU Darmstadt","",U+"Q1","Tanja Brühl","2019-10-01T00:00:00Z","",P+"NormalRank"],
        [U+"Q310695","TU Darmstadt","",U+"Q1","Tanja Brühl","2019-10-01T00:00:00Z","",P+"NormalRank"],   # duplicate
        [U+"Q310695","TU Darmstadt","",U+"Q2","Hans Jürgen Prömel","2007-01-01T00:00:00Z","2019-09-30T00:00:00Z",P+"NormalRank"],
        [U+"Q168426","Münster","",U+"Q3","Johannes Wessels","","",P+"NormalRank"],
    ])
    write(tmp / "s.csv", "uni,uniLabel,valor,data".split(","), [
        [U+"Q368643","Coimbra","25580","2021-01-01T00:00:00Z"],
        [U+"Q368643","Coimbra","24000","2018-01-01T00:00:00Z"]])
    write(tmp / "k.csv", "uni,uniLabel,valor,data,metodoLabel".split(","), [
        [U+"Q368643","Coimbra","347","2026-01-01T00:00:00Z","QS World University Rankings"],
        [U+"Q368643","Coimbra","355","2025-01-01T00:00:00Z","QS World University Rankings"],
        [U+"Q368643","Coimbra","90","2026-01-01T00:00:00Z","Other ranking"]])
    return {"rector": tmp / "r.csv", "students": tmp / "s.csv", "qs_ranking": tmp / "k.csv"}

def test_bridge():
    with tempfile.TemporaryDirectory() as d:
        snap = KGSnapshot(files=fake(Path(d)))
        dar = snap.state("Q310695", "rector")
        assert dar.current_value == "Tanja Brühl" and dar.n_current == 1 and dar.start == date(2019, 10, 1)
        mun = snap.state("Q168426", "rector")
        assert mun.current_value == "Johannes Wessels" and mun.start is None
        assert snap.state("Q368643", "students").current_value == "25580"
        qs = snap.state("Q368643", "qs_ranking")
        assert qs.current_value == "347" and qs.n_current == 1               # latest QS, ignores other method
        assert snap.state("Q999", "rector").current_value is None             # unknown -> 'new'

def test_parse_date():
    assert parse_date("2021-01-01T00:00:00Z") == date(2021, 1, 1)
    assert parse_date("2024/25") == date(2024, 1, 1) and parse_date("") is None
    assert parse_date("December 2025") == date(2025, 12, 1)
    assert parse_date("winter semester 2025/26") == date(2025, 1, 1)
    assert parse_date("2027") == date(2027, 1, 1)

def test_queue_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); files = fake(d)
        recs = [
            {"university_qid": "Q168426", "page_url": "u", "page_date": "2026-11-28", "property": "rector",
             "value": "Susanne Menzel-Riedl", "date_in_text": "2026-10-01", "sentence": "s", "prompt": "evidence", "evidence_in_text": True},
            {"university_qid": "Q310695", "page_url": "u", "page_date": "2026-11-28", "property": "rector",
             "value": "Prof. Dr. Tanja Brühl", "date_in_text": None, "sentence": "", "prompt": "basic"},
            {"university_qid": "Q368643", "page_url": "u", "page_date": "2026-11-28", "property": "students",
             "value": "28,182", "date_in_text": "2022", "sentence": "s", "prompt": "evidence", "evidence_in_text": True},
        ]
        (d / "e.jsonl").write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
        # run the queue with the fake snapshots by monkeypatching FILES through env-free import
        import build_annotation_queue as q
        import kg_bridge
        snap = KGSnapshot(files=files)
        rows = [q.process(r, snap) for r in recs]
        assert [r["B2"] for r in rows] == ["outdated", "same", "outdated"]
        assert [r["B0"] for r in rows] == ["conflict", "same", "conflict"]     # B0 cannot tell outdated from conflict
        assert rows[1]["evidence_valid"] == "na" and rows[0]["evidence_valid"] == "yes"

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
