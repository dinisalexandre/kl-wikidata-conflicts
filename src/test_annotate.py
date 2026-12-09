import csv
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
import annotate as an

COLS = ["id", "university_qid", "property", "value", "text_date", "page_date", "page_url", "sentence", "prompt",
        "kg_value", "kg_start", "B0", "B2", "label"]


def queue(tmp):
    rows = [
        ["T001", "Q1", "students", "100", "2025", "2026-12-04", "u1", "", "basic", "90", "2021-01-01", "conflict", "outdated", ""],
        ["T002", "Q1", "students", "100", "2025", "2026-12-04", "u1", "100 students", "evidence", "90", "2021-01-01", "conflict", "outdated", ""],
        ["T003", "Q2", "rector", "Ana Sá", "", "2026-12-04", "u2", "", "basic", "", "", "new", "new", ""],
        ["T004", "Q2", "rector", "Ana Sá", "", "2026-12-04", "u2", "Ana Sá, Rector", "evidence", "", "", "new", "new", ""],
        ["T005", "Q3", "qs_ranking", "61", "2026", "2026-12-04", "u3", "", "basic", "54", "2026-01-01", "conflict", "conflict", ""],
    ]
    p = Path(tmp) / "q.csv"
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(COLS); w.writerows(rows)
    return p


def test_make_sheet_is_unique_and_hides_predictions():
    with tempfile.TemporaryDirectory() as d:
        q = queue(d); out = Path(d) / "s.csv"
        n, u, diff = an.make_sheet(q, out)
        assert (n, u, diff) == (5, 3, 0)
        rows, fields = an.read_csv(out)
        assert "B2" not in fields and "B0" not in fields
        r = [x for x in rows if x["property"] == "students"][0]
        assert r["sentence"] == "100 students" and r["prompts"] == "basic+evidence"


def test_apply_copies_label_to_both_prompts():
    with tempfile.TemporaryDirectory() as d:
        q = queue(d); out = Path(d) / "s.csv"
        an.make_sheet(q, out)
        rows, fields = an.read_csv(out)
        for r in rows:
            r["label"] = {"students": "outdated", "rector": "new", "qs_ranking": "to_check"}[r["property"]]
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        lab = Path(d) / "l.csv"
        n, k, stale = an.apply_labels(q, [out], lab)
        assert (n, k, stale) == (5, 5, [])
        got = {r["id"]: r["label"] for r in an.read_csv(lab)[0]}
        assert got == {"T001": "outdated", "T002": "outdated", "T003": "new", "T004": "new", "T005": "to_check"}


def test_apply_rejects_bad_label_and_reports_stale():
    with tempfile.TemporaryDirectory() as d:
        q = queue(d); out = Path(d) / "s.csv"
        an.make_sheet(q, out)
        rows, fields = an.read_csv(out)
        rows[0]["label"] = "outdated "          # trailing space is tolerated
        rows[1]["label"] = "dunno"
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        with pytest.raises(ValueError):
            an.apply_labels(q, [out], Path(d) / "l.csv")
        rows[1]["label"] = ""
        rows[2]["university_qid"] = "QX"; rows[2]["label"] = "same"     # triple not in the queue
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        n, k, stale = an.apply_labels(q, [out], Path(d) / "l.csv")
        assert k == 2 and len(stale) == 1


def test_fill_from_text_file_with_either_delimiter():
    with tempfile.TemporaryDirectory() as d:
        q = queue(d); sheet = Path(d) / "s.csv"
        an.make_sheet(q, sheet)
        uids = [r["uid"] for r in an.read_csv(sheet)[0]]
        for delim in (",", ";"):
            lab = Path(d) / "l.txt"
            lab.write_text(f"uid{delim}label{delim}notes\n{uids[0]}{delim}outdated{delim}approximate\n{uids[1]}{delim}new{delim}\n", encoding="utf-8")
            out = Path(d) / "o.csv"
            n, k, missing = an.fill_sheet(sheet, lab, out, "dinis")
            assert (n, k, missing) == (3, 2, [uids[2]])
            rows = an.read_csv(out)[0]
            assert rows[0]["label"] == "outdated" and rows[0]["notes"] == "approximate" and rows[0]["annotator"] == "dinis"
            assert rows[2]["label"] == ""


def test_fill_rejects_placeholder_and_unknown_uid():
    with tempfile.TemporaryDirectory() as d:
        q = queue(d); sheet = Path(d) / "s.csv"
        an.make_sheet(q, sheet)
        lab = Path(d) / "l.txt"
        lab.write_text("uid,label,notes\nU001,CHECK,\nU999,same,\n", encoding="utf-8")
        with pytest.raises(ValueError) as e:
            an.fill_sheet(sheet, lab, Path(d) / "o.csv")
        assert "CHECK" in str(e.value) and "U999" in str(e.value)


def test_make_second_batch_keeps_uids_and_lists_only_new():
    with tempfile.TemporaryDirectory() as d:
        q = queue(d); s1 = Path(d) / "s1.csv"
        an.make_sheet(q, s1)
        first = {r["uid"]: (r["university_qid"], r["property"], r["value"]) for r in an.read_csv(s1)[0]}
        # the queue grows: one new triple that sorts BEFORE the others
        rows, fields = an.read_csv(q)
        new = dict(rows[0]); new.update({"id": "T006", "university_qid": "Q0", "value": "7", "property": "students"})
        rows.append(new)
        q2 = Path(d) / "q2.csv"
        with open(q2, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        s2 = Path(d) / "s2.csv"
        n, u, diff = an.make_sheet(q2, s2, exclude_path=s1)
        assert u == 1
        r2 = an.read_csv(s2)[0]
        assert r2[0]["uid"] == "U004" and r2[0]["university_qid"] == "Q0"
        assert "U004" not in first
        # labels of both batches apply to the grown queue
        for sheet, lab in ((s1, "outdated"), (s2, "new")):
            rr, ff = an.read_csv(sheet)
            for x in rr:
                x["label"] = lab
            with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=ff); w.writeheader(); w.writerows(rr)
        n, k, stale = an.apply_labels(q2, [s1, s2], Path(d) / "l.csv")
        assert (n, k, stale) == (6, 6, [])


def test_cohen_kappa_hand_computed():
    a = ["same", "same", "new", "outdated"]
    b = ["same", "new", "new", "outdated"]
    po, pe, k = an.cohen_kappa(a, b)
    assert po == 0.75
    # chance agreement: same .5*.25 + new .25*.5 + outdated .25*.25 = .3125
    assert pe == pytest.approx(0.3125)
    assert k == pytest.approx((0.75 - 0.3125) / (1 - 0.3125))


def test_compare_sheets_lists_disagreements_and_checks_same_triples():
    with tempfile.TemporaryDirectory() as d:
        q = queue(d); sheet = Path(d) / "s.csv"
        an.make_sheet(q, sheet)
        uids = [r["uid"] for r in an.read_csv(sheet)[0]]
        def fill(name, labs):
            p = Path(d) / name
            (Path(d) / (name + ".txt")).write_text("uid,label,notes\n" + "\n".join(f"{u},{l}," for u, l in zip(uids, labs)) + "\n", encoding="utf-8")
            an.fill_sheet(sheet, Path(d) / (name + ".txt"), p, name)
            return p
        a = fill("a.csv", ["outdated", "new", "same"])
        b = fill("b.csv", ["outdated", "new", "conflict"])
        r = an.compare_sheets([a], [b])
        assert r["n"] == 3 and r["po"] == pytest.approx(2 / 3) and len(r["disagreements"]) == 1
        assert r["disagreements"][0][1:3] == ("same", "conflict")
        # a sheet built from another queue (different triples, same uids) must be refused
        rows, fields = an.read_csv(a)
        rows[0]["value"] = "999"
        other = Path(d) / "o.csv"
        with open(other, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        with pytest.raises(ValueError):
            an.compare_sheets([a], [other])
