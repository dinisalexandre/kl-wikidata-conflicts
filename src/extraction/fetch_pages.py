"""Fetch official university webpages listed in data/pages/index.csv.

Saves exact extracted page text (no editing, summarizing, or translation) to
data/pages/<QID>_<slug>.txt, detects publication/last-modified dates when
present on the page, updates access_date (YYYY-MM-DD) in index.csv, and writes
data/pages/index_review.csv + a 26x3 coverage table.
"""
import argparse
import csv
import re
import time
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = ROOT / "data" / "pages" / "index.csv"
REVIEW_INDEX = ROOT / "data" / "pages" / "index_review.csv"
CANDIDATES_CSV = ROOT / "data" / "universities_candidates.csv"
PAGES_DIR = ROOT / "data" / "pages"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9,de;q=0.5",
}


def slug_from_url(url: str, seen: set[str], qid: str) -> str:
    """Build a deterministic, filesystem-safe filename stem <QID>_<slug>."""
    parsed = urlparse(url)
    parts = [p for p in parsed.path.split("/") if p and p not in ("en", "de", "cms", "root")]
    raw = "_".join(parts[-2:]) if parts else "home"
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_").lower()[:50] or "page"
    candidate = f"{qid}_{slug}"
    if candidate in seen:
        idx = 2
        while f"{candidate}_{idx}" in seen:
            idx += 1
        candidate = f"{candidate}_{idx}"
    seen.add(candidate)
    return candidate


def _extract_iso_date(raw: str) -> str:
    """Extract YYYY-MM-DD from a string if present, else ''."""
    if not raw:
        return ""
    m = re.search(r"\b(20\d{2}|19\d{2})-(\d{2})-(\d{2})\b", raw)
    if m:
        return m.group(0)
    m = re.search(r"\b(\d{2})\.(\d{2})\.(20\d{2})\b", raw)
    if m:
        return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    return ""


def detect_publication_date(soup: BeautifulSoup, text: str) -> str:
    """Detect publication or last-modified date from meta tags, <time>, or visible text."""
    meta_keys = (
        ("property", "article:published_time"),
        ("property", "article:modified_time"),
        ("name", "date"),
        ("name", "DC.date"),
        ("name", "dcterms.modified"),
        ("name", "last-modified"),
        ("name", "pubdate"),
    )
    for attr, val in meta_keys:
        tag = soup.find("meta", attrs={attr: re.compile(f"^{re.escape(val)}$", re.I)})
        if tag and tag.get("content"):
            d = _extract_iso_date(tag["content"])
            if d:
                return d
    for t in soup.find_all("time", datetime=True):
        d = _extract_iso_date(t["datetime"])
        if d:
            return d
    m = re.search(
        r"(?:published on|last updated|last modified|stand)\s*[:\-]?\s*([^\n]{6,30})",
        text,
        re.I,
    )
    if m:
        return _extract_iso_date(m.group(1))
    return ""


def html_to_text(html: str) -> tuple[str, str]:
    """Return (pure_extracted_text, detected_publication_date)."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text("\n").splitlines()]
    non_empty = [line for line in lines if line]
    text = "\n".join(non_empty) + ("\n" if non_empty else "")
    pub_date = detect_publication_date(soup, text)
    return text, pub_date


def fetch_url(url: str, timeout: int = 20, retries: int = 3) -> tuple[int, str, str, str]:
    """Fetch URL with retries; return (status_code, final_url, text, pub_date)."""
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
            resp.raise_for_status()
            if resp.encoding is None or resp.encoding.lower() == "iso-8859-1":
                resp.encoding = resp.apparent_encoding or "utf-8"
            text, pub_date = html_to_text(resp.text)
            return resp.status_code, resp.url, text, pub_date
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise last_exc


def inspect_text(text: str) -> dict:
    """Inspect saved page text for property signals (conservative heuristic for review)."""
    low = text.lower()
    en_hits = sum(low.count(w) for w in (" the ", " and ", " of ", " university "))
    de_hits = sum(low.count(w) for w in (" und ", " der ", " die ", " für "))
    lang = "en" if en_hits >= de_hits else "de"
    rector = any(k in low for k in ("rector", "president", "rektor", "präsident", "prasident"))
    students = bool(re.search(r"\b\d{1,3}(?:[.,\s]\d{3})+\s+(?:\w+\s+){0,3}students\b|\bstudents\b.{0,40}\b\d{3,6}\b", low))
    qs = "qs world" in low or "qs ranking" in low or "qs-ranking" in low
    yr_m = re.search(r"qs[^.\n]{0,60}\b(202[0-9])\b", low)
    return {
        "language": lang,
        "rector": "yes" if rector else "no",
        "students": "yes" if students else "no",
        "qs": "yes" if qs else "no",
        "qs_edition_year": yr_m.group(1) if yr_m else "",
    }


def run(index_path: Path = DEFAULT_INDEX, skip_fetch: bool = False) -> None:
    """Fetch all rows in index.csv, write .txt files, update index.csv & index_review.csv."""
    with open(index_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    today = date.today().isoformat()
    seen_stems: set[str] = set()
    review_rows = []

    for row in rows:
        qid = row["university_qid"].strip()
        url = row["url"].strip()
        stem = slug_from_url(url, seen_stems, qid)
        out_path = PAGES_DIR / f"{stem}.txt"

        if skip_fetch and out_path.exists():
            text = out_path.read_text(encoding="utf-8")
            pub_date = row.get("publication_date_if_any", "").strip()
            status_str = "ok" if len(text) >= 800 else "needs_manual"
        elif skip_fetch:
            text, pub_date, status_str = "", row.get("publication_date_if_any", "").strip(), "not_found"
        else:
            try:
                _, _, text, detected_pub = fetch_url(url)
                out_path.write_text(text, encoding="utf-8")
                row["access_date"] = today
                if not row.get("publication_date_if_any") and detected_pub:
                    row["publication_date_if_any"] = detected_pub
                pub_date = row.get("publication_date_if_any", "").strip()
                status_str = "ok" if len(text) >= 800 else "needs_manual"
                print(f"[OK] {qid} -> {out_path.name} ({len(text)} chars) | {url}")
            except Exception as exc:
                text, pub_date, status_str = "", row.get("publication_date_if_any", "").strip(), "not_found"
                print(f"[ERR] {qid} | {url} | {exc}")

        info = inspect_text(text) if text else {
            "language": "", "rector": "no", "students": "no", "qs": "no", "qs_edition_year": ""
        }
        review_rows.append({
            "university_qid": qid,
            "url": url,
            "file": out_path.name if text else "",
            "access_date": row.get("access_date", ""),
            "publication_date_if_any": pub_date,
            **info,
            "chars": len(text),
            "status": status_str,
        })

    fieldnames = ["university_qid", "url", "access_date", "publication_date_if_any"]
    with open(index_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    rev_fields = [
        "university_qid", "url", "file", "access_date", "publication_date_if_any",
        "rector", "students", "qs", "qs_edition_year", "language", "chars", "status",
    ]
    with open(REVIEW_INDEX, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rev_fields)
        w.writeheader()
        w.writerows(review_rows)


def print_coverage() -> None:
    """Print 26 universities x 3 properties coverage table from index_review.csv."""
    with open(CANDIDATES_CSV, newline="", encoding="utf-8-sig") as f:
        unis = list(csv.DictReader(f))
    with open(REVIEW_INDEX, newline="", encoding="utf-8") as f:
        rev = list(csv.DictReader(f))

    by_qid: dict[str, list[dict]] = {}
    for r in rev:
        by_qid.setdefault(r["university_qid"], []).append(r)

    print(f"\n{'QID':10s} | {'University':42s} | Pages | Rector | Students | QS  | Status")
    print("-" * 100)
    for u in unis:
        q = u["qid"]
        recs = by_qid.get(q, [])
        ok_recs = [r for r in recs if r["status"] == "ok"]
        rec_yes = "yes" if any(r["rector"] == "yes" for r in ok_recs) else "no"
        stu_yes = "yes" if any(r["students"] == "yes" for r in ok_recs) else "no"
        qs_yes = "yes" if any(r["qs"] == "yes" for r in ok_recs) else "no"
        st = "ok" if ok_recs and all(r["status"] == "ok" for r in recs) else (
            "partial" if ok_recs else (recs[0]["status"] if recs else "not_found")
        )
        print(f"{q:10s} | {u['name'][:42]:42s} | {len(ok_recs):5d} | {rec_yes:6s} | {stu_yes:8s} | {qs_yes:3s} | {st}")

    long_pages = [r for r in rev if int(r["chars"]) > 15000]
    if long_pages:
        print("\nPages > 15,000 chars:")
        for r in long_pages:
            print(f"  - {r['file']} ({r['chars']} chars)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch official university pages from index.csv")
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--skip-fetch", action="store_true", help="Rebuild review & coverage from saved files")
    args = ap.parse_args()
    run(args.index, skip_fetch=args.skip_fetch)
    print_coverage()


if __name__ == "__main__":
    main()
