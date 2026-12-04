"""Build results/extraction_summary.csv and results/prompt_diff.csv from extraction outputs."""
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "extraction"))
from fetch_pages import slug_from_url  # noqa: E402

INDEX_CSV = ROOT / "data" / "pages" / "index.csv"
CANDIDATES_CSV = ROOT / "data" / "universities_candidates.csv"
EXT_DIR = ROOT / "data" / "extractions"
REJ_DIR = EXT_DIR / "rejected"
LOGS_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "results"


def norm_val(prop: str, val: str) -> str:
    """Normalize value for cross-prompt triple matching."""
    s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode().lower()
    if prop == "students":
        digits = re.sub(r"[^\d]", "", s)
        return digits or s.strip()
    if prop == "qs_ranking":
        return re.sub(r"\s+", "", s).lstrip("#")
    return " ".join(s.replace(".", " ").split())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    qid_to_name: dict[str, str] = {}
    with open(CANDIDATES_CSV, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            qid_to_name[row["qid"].strip()] = row["name"].strip()

    pages = []
    seen: set[str] = set()
    with open(INDEX_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            qid = row["university_qid"].strip()
            stem = slug_from_url(row["url"].strip(), seen, qid)
            pages.append((qid, qid_to_name.get(qid, qid), stem))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    diff_rows = []

    for qid, uni_name, stem in pages:
        for pname in ("basic", "evidence"):
            recs = read_jsonl(EXT_DIR / f"{stem}_{pname}.jsonl")
            rej = read_jsonl(REJ_DIR / f"{stem}_{pname}.jsonl")
            meta_p = LOGS_DIR / f"{stem}_{pname}.meta.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
            summary_rows.append({
                "university_qid": qid,
                "university": uni_name,
                "page": f"{stem}.txt",
                "prompt": pname,
                "num_triples": len(recs),
                "n_rector": sum(1 for r in recs if r["property"] == "rector"),
                "n_students": sum(1 for r in recs if r["property"] == "students"),
                "n_qs_ranking": sum(1 for r in recs if r["property"] == "qs_ranking"),
                "n_rejected": len(rej),
                "evidence_verbatim": sum(1 for r in recs if r.get("evidence_in_text")) if pname == "evidence" else "",
                "tokens_used": meta.get("tokens_used", ""),
                "time_s": meta.get("time_s", ""),
            })

        b_recs = read_jsonl(EXT_DIR / f"{stem}_basic.jsonl")
        e_recs = read_jsonl(EXT_DIR / f"{stem}_evidence.jsonl")
        b_map = {(qid, r["property"], norm_val(r["property"], r["value"])): r["value"] for r in b_recs}
        e_map = {(qid, r["property"], norm_val(r["property"], r["value"])): r["value"] for r in e_recs}
        all_keys = sorted(set(b_map) | set(e_map))
        for k in all_keys:
            in_b, in_e = k in b_map, k in e_map
            status = "both" if (in_b and in_e) else ("only_basic" if in_b else "only_evidence")
            diff_rows.append({
                "university_qid": qid,
                "university": uni_name,
                "page": f"{stem}.txt",
                "property": k[1],
                "normalized_value": k[2],
                "basic_value": b_map.get(k, ""),
                "evidence_value": e_map.get(k, ""),
                "status": status,
            })

    sum_fields = [
        "university_qid", "university", "page", "prompt", "num_triples",
        "n_rector", "n_students", "n_qs_ranking", "n_rejected",
        "evidence_verbatim", "tokens_used", "time_s",
    ]
    with open(RESULTS_DIR / "extraction_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        w.writerows(summary_rows)

    diff_fields = [
        "university_qid", "university", "page", "property",
        "normalized_value", "basic_value", "evidence_value", "status",
    ]
    with open(RESULTS_DIR / "prompt_diff.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=diff_fields)
        w.writeheader()
        w.writerows(diff_rows)

    print(f"Wrote {len(summary_rows)} rows -> results/extraction_summary.csv")
    print(f"Wrote {len(diff_rows)} rows -> results/prompt_diff.csv")


if __name__ == "__main__":
    main()
