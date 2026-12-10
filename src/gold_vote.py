r"""Gold labels by majority vote of three annotators, plus agreement statistics.

Usage (one group of sheets per annotator, same order of sheets for all):
  python src\gold_vote.py ^
      --a data\annotations\sheet_dinis_v4.csv data\annotations\sheet2_dinis_v4.csv ^
      --b data\annotations\sheet_elizabeth_r2.csv data\annotations\sheet2_elizabeth_r2.csv ^
      --c data\annotations\sheet_ai.csv data\annotations\sheet2_ai.csv ^
      --names Dinis Elizabeth AI

For each triple the gold label is the label with at least 2 of the 3 votes.
If the three labels differ there is no majority: the triple is listed and its gold
label is left empty (the sheets written for it have an empty label; decide it by hand).

A triple with no majority can be settled by hand with `--decide U008=to_check`.

Writes, next to each sheet of annotator A, a copy `<name>_gold.csv` with the gold
label in the `label` column and the votes in `notes`. These files can be used with
`annotate.py apply` exactly like any other labelled sheet.

Prints: Cohen's kappa for each pair, Fleiss' kappa for the three, and every triple
on which the three annotators did not all agree.
"""
import argparse
import csv
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

LABELS = ("same", "new", "conflict", "outdated", "to_check")


def read_sheet(path):
    """Return (fieldnames, rows, delimiter). Detects , ; or tab; accepts a BOM."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        head = f.readline()
        f.seek(0)
        delim = csv.Sniffer().sniff(head, delimiters=",;\t").delimiter
        rd = csv.DictReader(f, delimiter=delim)
        return rd.fieldnames, list(rd), delim


def load_group(paths):
    """uid -> (key, label) for a group of sheets; key = (university_qid, property, value)."""
    out = {}
    for p in paths:
        _, rows, _ = read_sheet(p)
        for r in rows:
            uid = (r.get("uid") or "").strip()
            if not uid:
                continue
            label = (r.get("label") or "").strip().lower()
            key = (r.get("university_qid", ""), r.get("property", ""), r.get("value", ""))
            out[uid] = (key, label)
    return out


def cohen(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / (n * n)
    k = 1.0 if pe == 1 else (po - pe) / (1 - pe)
    return po, pe, k


def fleiss(votes):
    """votes: list of lists (one list of labels per triple, same length for all)."""
    n_sub = len(votes)
    n_rat = len(votes[0])
    cats = sorted({v for row in votes for v in row})
    p_i = []
    totals = Counter()
    for row in votes:
        c = Counter(row)
        totals.update(c)
        p_i.append((sum(x * x for x in c.values()) - n_rat) / (n_rat * (n_rat - 1)))
    p_bar = sum(p_i) / n_sub
    p_e = sum((totals[c] / (n_sub * n_rat)) ** 2 for c in cats)
    return 1.0 if p_e == 1 else (p_bar - p_e) / (1 - p_e)


def majority(labels):
    """Label with at least 2 of the 3 votes, else None."""
    lab, n = Counter(labels).most_common(1)[0]
    return lab if n >= 2 else None


def vote(groups, names):
    """groups: list of 3 dicts uid -> (key, label). Returns (rows, skipped).
    rows: list of (uid, key, [labels], gold or None)."""
    uids = sorted(set.intersection(*[set(g) for g in groups]))
    only = set.union(*[set(g) for g in groups]) - set(uids)
    rows, skipped = [], sorted(only)
    for u in uids:
        keys = {g[u][0] for g in groups}
        if len(keys) > 1:
            raise ValueError(f"{u} is a different triple in the three groups: {sorted(keys)}")
        labels = [g[u][1] for g in groups]
        bad = [x for x in labels if x not in LABELS]
        if bad:
            skipped.append(u)
            continue
        rows.append((u, groups[0][u][0], labels, majority(labels)))
    return rows, sorted(set(skipped))


def apply_decisions(rows, decisions):
    """decisions: {uid: label} for triples that have no majority. Refuses anything else."""
    out = []
    pending = dict(decisions)
    for u, key, labels, g in rows:
        if u in pending:
            lab = pending.pop(u)
            if g is not None:
                raise ValueError(f"{u} already has a majority ({g}); it is not changed by hand")
            if lab not in LABELS:
                raise ValueError(f"{u}: invalid label {lab!r}")
            g = lab
        out.append((u, key, labels, g))
    if pending:
        raise ValueError(f"not found among the voted triples: {sorted(pending)}")
    return out


def write_gold_sheets(a_paths, rows, names, out_dir=None):
    gold = {u: (g, labels) for u, _, labels, g in rows}
    written = []
    for p in a_paths:
        fields, data, _ = read_sheet(p)
        for r in data:
            u = (r.get("uid") or "").strip()
            if u in gold:
                g, labels = gold[u]
                r["label"] = g or ""
                r["notes"] = "votes " + " ".join(f"{n}={l}" for n, l in zip(names, labels))
                r["annotator"] = "gold-vote"
        stem = Path(p).stem
        out = Path(out_dir or Path(p).parent) / f"{stem}_gold.csv"
        with open(out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
        written.append(out)
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--c", nargs="+", required=True)
    ap.add_argument("--names", nargs=3, default=["A", "B", "C"])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--decide", nargs="*", default=[], metavar="UID=LABEL",
                    help="label for triples with no majority, e.g. U008=to_check")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    groups = [load_group(args.a), load_group(args.b), load_group(args.c)]
    try:
        rows, skipped = vote(groups, args.names)
    except ValueError as e:
        sys.exit(str(e))
    if args.decide:
        try:
            rows = apply_decisions(rows, dict(d.split("=", 1) for d in args.decide))
        except ValueError as e:
            sys.exit(str(e))
    if skipped:
        print(f"WARNING: left out (missing or invalid label in some group): {', '.join(skipped)}")
    n = len(rows)
    print(f"triples voted: {n}")
    cols = list(zip(*[r[2] for r in rows]))
    for (i, j) in combinations(range(3), 2):
        po, pe, k = cohen(list(cols[i]), list(cols[j]))
        print(f"  {args.names[i]} vs {args.names[j]}: po={po:.3f} pe={pe:.3f} kappa={k:.3f}")
    print(f"  Fleiss kappa (3 annotators) = {fleiss([r[2] for r in rows]):.3f}")
    unanimous = sum(len(set(r[2])) == 1 for r in rows)
    print(f"all three agree: {unanimous} of {n}; majority (2 of 3): {sum(len(set(r[2])) == 2 for r in rows)}; "
          f"no majority: {sum(r[3] is None for r in rows)}")
    print("\nTriples where the annotators did not all agree:")
    print("uid   " + " ".join(f"{x:<10}" for x in args.names) + " gold")
    for u, key, labels, g in rows:
        if len(set(labels)) > 1:
            print(f"{u}  " + " ".join(f"{x:<10}" for x in labels) + f" {g or '*** NO MAJORITY ***'}   {key[1]} {key[2][:30]}")
    print("\nGold distribution:", dict(Counter(r[3] for r in rows if r[3])))
    for p in write_gold_sheets(args.a, rows, args.names, args.out_dir):
        print("written:", p)
    if any(r[3] is None for r in rows):
        print("Decide the 'NO MAJORITY' triples by hand: put a label in the `label` column of the *_gold.csv file.")


if __name__ == "__main__":
    main()
