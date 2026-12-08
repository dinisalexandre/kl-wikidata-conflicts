"""Lightweight entity linking for extracted university triple subjects.

Links only the subject string of each triple in data/extractions/*.jsonl
against data/universities_candidates.csv (offline similarity in [0, 1]),
falling back to Wikidata wbsearchentities (cached, <= 1 req/s) only when
the best offline score is below 0.8.

Usage:
  python src/linking/link.py
"""
import argparse
import csv
import glob
import json
import re
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
CANDIDATES_CSV = ROOT / "data" / "universities_candidates.csv"
DEFAULT_EXTRACTIONS_GLOB = str(ROOT / "data" / "extractions" / "*.jsonl")
DEFAULT_LINKED_DIR = ROOT / "data" / "extractions_linked"
DEFAULT_LINKS_CSV = ROOT / "data" / "linking" / "links.csv"
DEFAULT_CACHE_FILE = ROOT / "data" / "linking" / "wbsearch_cache.json"

WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"
USER_AGENT = "kl-wikidata-conflicts/1.0 (university entity linking; academic project)"
MIN_OFFLINE_SCORE = 0.8

_STOPWORDS = {"of", "the", "and", "for", "in", "at", "und", "fur", "der", "die", "das", "des", "zu"}
_GERMAN_ENGLISH_REPLACEMENTS = (
    (r"\bfilmuniversitat\b", "film university"),
    (r"\buniversitat\b", "university"),
    (r"\btechnische\b", "technical"),
    (r"\bmedizinische\b", "medical"),
    (r"\bprivatuniversitat\b", "private university"),
    (r"\bhochschule\b", "university"),
    (r"\bwien\b", "vienna"),
    (r"\bmunchen\b", "munich"),
    (r"\bkoln\b", "cologne"),
)


def normalize_subject(text: str) -> str:
    """Normalise a university name (case, accents, ss/ß, German/English variants)."""
    s = (text or "").strip().replace("ß", "ss").replace("ẞ", "SS")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    for pat, repl in _GERMAN_ENGLISH_REPLACEMENTS:
        s = re.sub(pat, repl, s)
    return re.sub(r"\s+", " ", s).strip()


def _content_tokens(norm_text: str) -> list[str]:
    tokens = [t for t in norm_text.split() if t and t not in _STOPWORDS]
    return tokens or norm_text.split()


def subject_similarity(subject: str, candidate_name: str) -> float:
    """Compute a similarity score in [0, 1] between two university names."""
    a = normalize_subject(subject)
    b = normalize_subject(candidate_name)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    ta = _content_tokens(a)
    tb = _content_tokens(b)
    sa, sb = set(ta), set(tb)
    if sa == sb and sa:
        return 1.0

    jaccard = len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0
    sorted_a = " ".join(sorted(ta))
    sorted_b = " ".join(sorted(tb))
    seq_sorted = SequenceMatcher(None, sorted_a, sorted_b).ratio()
    seq_raw = SequenceMatcher(None, a, b).ratio()
    score = 0.45 * jaccard + 0.35 * seq_sorted + 0.20 * seq_raw
    return round(min(1.0, max(0.0, score)), 4)


def load_candidates(path: Path = CANDIDATES_CSV) -> list[tuple[str, str]]:
    """Load (qid, name) pairs from universities_candidates.csv."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [(row["qid"].strip(), row["name"].strip()) for row in csv.DictReader(f)]


def rank_offline(subject: str, candidates: list[tuple[str, str]]) -> list[tuple[str, str, float]]:
    """Return all candidates ranked by descending offline similarity."""
    scored = [(qid, name, subject_similarity(subject, name)) for qid, name in candidates]
    scored.sort(key=lambda x: (-x[2], x[0]))
    return scored


def _load_cache(cache_path: Path) -> dict:
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cache(cache_path: Path, cache: dict) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


class WikidataSearcher:
    """Cached, rate-limited (<= 1 req/s) Wikidata wbsearchentities client."""

    def __init__(self, cache_path: Path = DEFAULT_CACHE_FILE, min_interval_s: float = 1.0):
        self.cache_path = cache_path
        self.min_interval_s = min_interval_s
        self.cache = _load_cache(cache_path)
        self._last_request_t = 0.0

    def search(self, query: str) -> list[dict]:
        key = query.strip()
        if key in self.cache:
            return self.cache[key]

        elapsed = time.monotonic() - self._last_request_t
        if self._last_request_t > 0 and elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)

        params = {
            "action": "wbsearchentities",
            "search": key,
            "language": "en",
            "type": "item",
            "limit": 3,
            "format": "json",
        }
        headers = {"User-Agent": USER_AGENT}
        self._last_request_t = time.monotonic()
        resp = requests.get(WIKIDATA_API_URL, params=params, headers=headers, timeout=15)
        resp.raise_for_status()
        results = resp.json().get("search", [])
        self.cache[key] = results
        _save_cache(self.cache_path, self.cache)
        return results


def link_subject(
    subject: str,
    candidates: list[tuple[str, str]],
    searcher: WikidataSearcher | None = None,
) -> dict:
    """Link one subject string, using Wikidata API only if best offline score < 0.8."""
    ranked = rank_offline(subject, candidates)
    best_qid, best_name, best_score = ranked[0] if ranked else (None, "", 0.0)
    top3 = ranked[:3]
    source = "offline"

    if best_score < MIN_OFFLINE_SCORE and searcher is not None and (subject or "").strip():
        try:
            hits = searcher.search(subject)
        except Exception:
            hits = []
        cand_map = dict(candidates)
        for hit in hits:
            hqid = (hit.get("id") or "").strip()
            hlabel = (hit.get("label") or "").strip()
            if not hqid:
                continue
            label_for_score = cand_map.get(hqid, hlabel)
            hscore = subject_similarity(subject, label_for_score)
            if hqid in cand_map:
                hscore = max(hscore, subject_similarity(subject, hlabel))
            if hscore > best_score:
                best_qid, best_name, best_score = hqid, label_for_score, hscore
                source = "wikidata"

    return {
        "link_qid": best_qid,
        "link_score": best_score,
        "matched_name": best_name,
        "source": source,
        "top3": top3,
    }


def _classify_issue(subject: str, linked_qid: str | None, true_qid: str, score: float) -> str:
    s_low = (subject or "").strip().lower()
    if s_low in {"the university", "university", "the rectorate", "rectorate", "the president", "president"}:
        return "generic_subject"
    if any(tok in s_low for tok in ("faculty", "department", "school of", "institute")):
        return "faculty"
    if len(s_low) <= 6 or s_low.isupper():
        return "abbreviation"
    if linked_qid != true_qid:
        return "wrong_university_or_city"
    if score < MIN_OFFLINE_SCORE:
        return "low_score_variant"
    return "ok"


def link_extractions(
    inputs_glob: str = DEFAULT_EXTRACTIONS_GLOB,
    candidates_path: Path = CANDIDATES_CSV,
    linked_dir: Path = DEFAULT_LINKED_DIR,
    links_csv: Path = DEFAULT_LINKS_CSV,
    cache_path: Path = DEFAULT_CACHE_FILE,
    use_api: bool = True,
) -> dict:
    """Link all extraction JSONL files, write linked JSONL copies and links.csv."""
    candidates = load_candidates(candidates_path)
    searcher = WikidataSearcher(cache_path=cache_path) if use_api else None

    files = sorted(Path(p) for p in glob.glob(inputs_glob))
    linked_dir.mkdir(parents=True, exist_ok=True)
    links_csv.parent.mkdir(parents=True, exist_ok=True)

    link_rows = []
    issues = []
    non_uni_subjects = 0
    correct = 0
    total = 0

    for fpath in files:
        out_lines = []
        with open(fpath, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                total += 1
                rec_id = f"T{total:03d}"
                subj = rec.get("subject", "")
                res = link_subject(subj, candidates, searcher=searcher)

                rec_linked = dict(rec)
                rec_linked["link_qid"] = res["link_qid"]
                rec_linked["link_score"] = res["link_score"]
                out_lines.append(json.dumps(rec_linked, ensure_ascii=False))

                true_qid = rec["university_qid"]
                eq = res["link_qid"] == true_qid
                if eq:
                    correct += 1
                issue = _classify_issue(subj, res["link_qid"], true_qid, res["link_score"])
                if issue == "generic_subject":
                    non_uni_subjects += 1
                if not eq or res["link_score"] < MIN_OFFLINE_SCORE:
                    issues.append({
                        "id": rec_id,
                        "file": fpath.name,
                        "subject": subj,
                        "university_qid": true_qid,
                        "link_qid": res["link_qid"],
                        "link_score": res["link_score"],
                        "reason": issue,
                    })

                top3_str = "; ".join(f"{q} ({n}: {sc:.4f})" for q, n, sc in res["top3"])
                link_rows.append({
                    "id": rec_id,
                    "file": fpath.name,
                    "university_qid": true_qid,
                    "subject": subj,
                    "link_qid": res["link_qid"] or "",
                    "link_score": f"{res['link_score']:.4f}",
                    "equals_university_qid": "yes" if eq else "no",
                    "source": res["source"],
                    "top3_candidates": top3_str,
                })

        out_path = linked_dir / fpath.name
        out_path.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

    cols = [
        "id", "file", "university_qid", "subject", "link_qid",
        "link_score", "equals_university_qid", "source", "top3_candidates",
    ]
    with open(links_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(link_rows)

    return {
        "files": len(files),
        "total": total,
        "correct": correct,
        "accuracy": (correct / total) if total else 0.0,
        "issues": issues,
        "non_uni_subjects": non_uni_subjects,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Link extracted triple subjects to university QIDs")
    ap.add_argument("--inputs", default=DEFAULT_EXTRACTIONS_GLOB)
    ap.add_argument("--candidates", type=Path, default=CANDIDATES_CSV)
    ap.add_argument("--linked-dir", type=Path, default=DEFAULT_LINKED_DIR)
    ap.add_argument("--out-csv", type=Path, default=DEFAULT_LINKS_CSV)
    ap.add_argument("--no-api", action="store_true", help="Disable Wikidata wbsearchentities fallback")
    args = ap.parse_args()

    stats = link_extractions(
        inputs_glob=args.inputs,
        candidates_path=args.candidates,
        linked_dir=args.linked_dir,
        links_csv=args.out_csv,
        use_api=not args.no_api,
    )
    print(
        f"Linked {stats['total']} records from {stats['files']} files -> "
        f"{args.linked_dir} and {args.out_csv}"
    )
    print(
        f"Accuracy vs university_qid: {stats['correct']}/{stats['total']} "
        f"({stats['accuracy'] * 100:.1f}%)"
    )
    print(f"Non-university subjects: {stats['non_uni_subjects']}")
    if stats["issues"]:
        print(f"Wrong or low-score links ({len(stats['issues'])}):")
        for it in stats["issues"]:
            print(f"  {it['id']} {it['subject']!r} -> {it['link_qid']} ({it['link_score']}) "
                  f"[true={it['university_qid']}] reason={it['reason']}")


if __name__ == "__main__":
    main()
