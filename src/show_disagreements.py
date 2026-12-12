import csv, sys
sys.stdout.reconfigure(encoding="utf-8")
def rd(fn):
    f = open(fn, encoding="utf-8-sig"); h = f.readline(); f.seek(0)
    d = csv.Sniffer().sniff(h, delimiters=",;\t").delimiter
    return list(csv.DictReader(f, delimiter=d))
D = "data/annotations/"
a = {r["uid"]: r for fn in ("sheet_dinis.csv", "sheet2_dinis.csv") for r in rd(D + fn)}
b = {r["uid"]: r for fn in ("sheet_elizabeth_r2.csv", "sheet2_elizabeth_r2.csv") for r in rd(D + fn)}
for u in sorted(a):
    if a[u]["label"] != b[u]["label"]:
        r = a[u]
        print(f"{u} {r['property']} | page: {r['value']} ({r['text_date'] or '-'}) | KG: {r['kg_value'] or '-'} since {r['kg_start'] or '-'}")
        print("    " + " ".join(r["sentence"].split())[:160])
        print(f"    Dinis={a[u]['label']}  Elizabeth={b[u]['label']}")
