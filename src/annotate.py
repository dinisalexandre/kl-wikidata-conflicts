"""Annotation helper: one row per UNIQUE triple, without model predictions (B0/B2), so annotators are not biased.

  1) make:   python src\\annotate.py make data\\annotations\\queue_dinis.csv --out data\\annotations\\sheet.csv
     (second batch, after the queue grew: add  --exclude data\\annotations\\sheet.csv  and a new --out, e.g. sheet2.csv)
  2) fill the 'label' column (and 'notes', 'annotator') of the sheet
  3) apply:  python src\\annotate.py apply data\\annotations\\queue_dinis.csv data\\annotations\\sheet.csv --out data\\annotations\\queue_labelled.csv

  (alternative to editing the sheet in Excel) fill from a small text file "uid,label,notes" (no Excel needed):
     python src\\annotate.py fill data\\annotations\\sheet.csv data\\annotations\\labels_dinis.txt --annotator dinis --out data\\annotations\\sheet_dinis.csv

  agreement between two annotators (Cohen's kappa), from their filled sheets:
     python src\\annotate.py kappa --a data\\annotations\\sheet_dinis.csv data\\annotations\\sheet2_dinis.csv --b data\\annotations\\sheet_elizabeth.csv data\\annotations\\sheet2_elizabeth.csv

Rows of the queue with the same (university_qid, property, value) share one label (the label depends on the page
and the KG, not on the prompt).
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

LABELS = {"same", "new", "conflict", "outdated", "to_check"}
SHEET_COLS = ["uid", "university_qid", "property", "value", "text_date", "page_url", "sentence",
              "kg_value", "kg_start", "prompts", "label", "link_correct", "notes", "annotator"]


def _key(r):
    return (r["university_qid"], r["property"], r["value"])


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        return list(rd), rd.fieldnames


def make_sheet(queue_path, out_path, exclude_path=None):
    """One row per unique triple. With exclude_path (an earlier sheet), only NEW triples are listed and
    the uids continue after the last uid of that sheet, so earlier labels keep matching."""
    rows, _ = read_csv(queue_path)
    done, start = set(), 1
    if exclude_path:
        old = read_csv(exclude_path)[0]
        done = {_key(r) for r in old}
        nums = [int(r["uid"][1:]) for r in old if r["uid"][1:].isdigit()]
        start = max(nums) + 1 if nums else 1
    groups = defaultdict(list)
    for r in rows:
        if _key(r) not in done:
            groups[_key(r)].append(r)
    out, differ = [], 0
    for i, key in enumerate(sorted(groups), start):
        g = groups[key]
        dates = sorted({r.get("text_date", "") for r in g if r.get("text_date", "")})
        differ += len(dates) > 1
        sentences = [r.get("sentence", "") for r in g if r.get("sentence", "")]
        out.append({
            "uid": f"U{i:03d}", "university_qid": key[0], "property": key[1], "value": key[2],
            "text_date": "; ".join(dates), "page_url": g[0].get("page_url", ""),
            "sentence": sentences[0] if sentences else "",
            "kg_value": g[0].get("kg_value", ""), "kg_start": g[0].get("kg_start", ""),
            "prompts": "+".join(sorted({r.get("prompt", "") for r in g})),
            "label": "", "link_correct": "", "notes": "", "annotator": ""})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLS)
        w.writeheader()
        w.writerows(out)
    return len(rows), len(out), differ


def apply_labels(queue_path, sheet_paths, out_path, label_col="label"):
    rows, fields = read_csv(queue_path)
    labels, bad = {}, []
    for sp in sheet_paths:
        for s in read_csv(sp)[0]:
            lab = (s.get("label") or "").strip()
            if not lab:
                continue
            if lab not in LABELS:
                bad.append((s["uid"], lab))
                continue
            labels[_key(s)] = lab
    if bad:
        raise ValueError("invalid labels (use same/new/conflict/outdated/to_check): " + ", ".join(f"{u}={l}" for u, l in bad))
    n_lab = 0
    for r in rows:
        r[label_col] = labels.get(_key(r), "")
        n_lab += bool(r[label_col])
    qkeys = {_key(r) for r in rows}
    stale = [k for k in labels if k not in qkeys]
    fields = fields if label_col in fields else fields + [label_col]
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return len(rows), n_lab, stale


def fill_sheet(sheet_path, labels_path, out_path, annotator=""):
    rows, fields = read_csv(sheet_path)
    with open(labels_path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    first = text.splitlines()[0] if text.strip() else ""
    delim = ";" if (";" in first and "," not in first) else ","
    import io
    labels = {}
    for r in csv.DictReader(io.StringIO(text), delimiter=delim):
        uid = (r.get("uid") or "").strip()
        if uid:
            labels[uid] = ((r.get("label") or "").strip(), (r.get("notes") or "").strip())
    uids = {r["uid"] for r in rows}
    unknown = sorted(set(labels) - uids)
    bad = [(u, l) for u, (l, _) in labels.items() if l not in LABELS]
    if unknown or bad:
        raise ValueError("; ".join(filter(None, [
            ("unknown uid: " + ", ".join(unknown)) if unknown else "",
            ("invalid label (use same/new/conflict/outdated/to_check): " + ", ".join(f"{u}={l!r}" for u, l in bad)) if bad else ""])))
    for r in rows:
        if r["uid"] in labels:
            r["label"], note = labels[r["uid"]]
            if note:
                r["notes"] = note
            if annotator:
                r["annotator"] = annotator
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return len(rows), len(labels), sorted(uids - set(labels))


def cohen_kappa(a, b):
    """po = observed agreement, pe = expected by chance, kappa = (po - pe) / (1 - pe)."""
    n = len(a)
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return po, pe, kappa


def compare_sheets(a_paths, b_paths):
    """Compare two annotators on the triples that both labelled (same uid, same triple)."""
    def load(paths):
        d = {}
        for p in paths:
            for r in read_csv(p)[0]:
                lab = (r.get("label") or "").strip()
                if not lab:
                    continue
                if lab not in LABELS:
                    raise ValueError(f"invalid label in {p}: {r['uid']}={lab!r}")
                d[r["uid"]] = (lab, (r.get("notes") or "").strip(), _key(r))
        return d
    A, B = load(a_paths), load(b_paths)
    common = sorted(set(A) & set(B))
    for u in common:
        if A[u][2] != B[u][2]:
            raise ValueError(f"{u} is a different triple in the two files; both must come from the same sheet.csv/sheet2.csv")
    if not common:
        raise ValueError("no triple labelled by both annotators")
    la = [A[u][0] for u in common]
    lb = [B[u][0] for u in common]
    po, pe, kappa = cohen_kappa(la, lb)
    dis = [(u, A[u][0], B[u][0], A[u][1], B[u][1], A[u][2][2]) for u in common if A[u][0] != B[u][0]]
    return {"n": len(common), "po": po, "pe": pe, "kappa": kappa, "disagreements": dis,
            "only_a": sorted(set(A) - set(B)), "only_b": sorted(set(B) - set(A))}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("queue")
    m.add_argument("--out", default="data/annotations/sheet.csv")
    m.add_argument("--exclude", help="earlier sheet: list only triples that are not in it (uids continue)")
    kp = sub.add_parser("kappa")
    kp.add_argument("--a", nargs="+", required=True, help="annotator A sheets (filled)")
    kp.add_argument("--b", nargs="+", required=True, help="annotator B sheets (filled)")
    fl = sub.add_parser("fill")
    fl.add_argument("sheet")
    fl.add_argument("labels")
    fl.add_argument("--out", required=True)
    fl.add_argument("--annotator", default="")
    a = sub.add_parser("apply")
    a.add_argument("queue")
    a.add_argument("sheets", nargs="+")
    a.add_argument("--out", default="data/annotations/queue_labelled.csv")
    a.add_argument("--label-col", default="label")
    args = ap.parse_args()
    if args.cmd == "make":
        n, u, d = make_sheet(args.queue, args.out, args.exclude)
        print(f"{n} queue rows -> {u} unique triples -> {args.out}")
        if d:
            print(f"WARNING: {d} triples have different text_date between prompts; check them.")
    elif args.cmd == "kappa":
        try:
            r = compare_sheets(args.a, args.b)
        except ValueError as e:
            sys.exit(str(e))
        print(f"triples labelled by both: {r['n']}")
        print(f"po (observed agreement) = {r['po']:.3f}   pe (by chance) = {r['pe']:.3f}   kappa = {r['kappa']:.3f}")
        if r["only_a"] or r["only_b"]:
            print(f"labelled by only one: A {len(r['only_a'])}, B {len(r['only_b'])}")
        print(f"disagreements: {len(r['disagreements'])}")
        for u, la, lb, na, nb, key in r["disagreements"]:
            print(f"  {u} {key[0]} {key[1]} {key[2]} | A={la} B={lb} | notes A: {na or '-'} | notes B: {nb or '-'}")
        print("Keep these first-pass labels for the kappa you report; discuss the disagreements only afterwards.")
    elif args.cmd == "fill":
        try:
            n, k, missing = fill_sheet(args.sheet, args.labels, args.out, args.annotator)
        except ValueError as e:
            sys.exit(str(e))
        print(f"{k} of {n} triples labelled -> {args.out}")
        if missing:
            print("not labelled yet:", ", ".join(missing))
    else:
        try:
            n, k, stale = apply_labels(args.queue, args.sheets, args.out, args.label_col)
        except ValueError as e:
            sys.exit(str(e))
        print(f"{k} of {n} queue rows labelled -> {args.out}")
        if stale:
            print(f"WARNING: {len(stale)} labelled triples are not in this queue (queue changed?):", stale[:5])


if __name__ == "__main__":
    main()
