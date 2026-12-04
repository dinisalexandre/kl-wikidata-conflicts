"""Run LLM triple extraction (basic vs. evidence) on saved university pages.

CLI:
  python src/extraction/extract.py --pages data/pages/Q168426_*.txt --prompt both --out data/extractions/
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from dotenv import load_dotenv

SRC_EXTRACTION = Path(__file__).resolve().parent
ROOT = SRC_EXTRACTION.parents[1]
if str(SRC_EXTRACTION) not in sys.path:
    sys.path.insert(0, str(SRC_EXTRACTION))

from fetch_pages import slug_from_url  # noqa: E402
from prompts import PROMPTS  # noqa: E402

ALLOWED_PROPERTIES = {"rector", "students", "qs_ranking"}
INDEX_CSV = ROOT / "data" / "pages" / "index.csv"
CANDIDATES_CSV = ROOT / "data" / "universities_candidates.csv"
LOGS_DIR = ROOT / "logs"


def normalize_ws(text: str) -> str:
    """Collapse all whitespace runs to single spaces for verbatim matching."""
    return " ".join(str(text).split())


def load_metadata() -> tuple[dict[str, dict], dict[str, str]]:
    """Return ({file_stem: index_row}, {qid: university_name})."""
    stem_to_meta: dict[str, dict] = {}
    seen: set[str] = set()
    with open(INDEX_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            qid = row["university_qid"].strip()
            stem = slug_from_url(row["url"].strip(), seen, qid)
            stem_to_meta[stem] = {
                "university_qid": qid,
                "page_url": row["url"].strip(),
                "page_date": row["access_date"].strip(),
            }

    qid_to_name: dict[str, str] = {}
    with open(CANDIDATES_CSV, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            qid_to_name[row["qid"].strip()] = row["name"].strip()
    return stem_to_meta, qid_to_name


def chunk_text(text: str, max_chars: int = 28000, overlap: int = 1000) -> list[str]:
    """Split long text into overlapping character chunks."""
    if len(text) <= max_chars:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def _call_gemini(prompt_text: str, model: str, api_key: str) -> tuple[str, int]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }
    for attempt in range(1, 6):
        resp = requests.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=90,
        )
        if resp.status_code in (429, 503) and attempt < 5:
            wait_s = 15 * attempt
            print(f"[RATE] {resp.status_code} on {model}, sleeping {wait_s}s...", flush=True)
            time.sleep(wait_s)
            continue
        resp.raise_for_status()
        data = resp.json()
        tokens = int(data.get("usageMetadata", {}).get("totalTokenCount", 0) or 0)
        return data["candidates"][0]["content"]["parts"][0]["text"], tokens
    raise RuntimeError("Gemini API failed after retries")


def _call_openai_compat(prompt_text: str, model: str, api_key: str, base_url: str) -> tuple[str, int]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": prompt_text}],
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=90)
    resp.raise_for_status()
    data = resp.json()
    tokens = int(data.get("usage", {}).get("total_tokens", 0) or 0)
    return data["choices"][0]["message"]["content"], tokens


def call_llm(prompt_text: str, log_stem: str) -> tuple[list[dict], int]:
    """Call configured LLM with max 2 retries on invalid JSON; log raw response."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    model = os.getenv("LLM_MODEL", "gemini-3.5-flash").strip()
    api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip()
    if not api_key:
        raise RuntimeError(
            "Missing API key. Set GEMINI_API_KEY (or LLM_API_KEY) in .env."
        )

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    last_err = None
    total_tokens = 0
    for attempt in range(1, 4):
        if provider == "gemini":
            raw, toks = _call_gemini(prompt_text, model, api_key)
        else:
            base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
            raw, toks = _call_openai_compat(prompt_text, model, api_key, base_url)
        total_tokens += toks

        log_path = LOGS_DIR / f"{log_stem}_attempt{attempt}.txt"
        log_path.write_text(raw, encoding="utf-8")

        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                return parsed, total_tokens
            last_err = ValueError("Expected JSON array")
        except Exception as exc:
            last_err = exc
        time.sleep(1.0)
    raise RuntimeError(f"LLM failed to return valid JSON array after 3 attempts: {last_err}")


def validate_record(
    rec: dict,
    meta: dict,
    prompt_name: str,
    norm_page_text: str,
) -> tuple[dict | None, str | None]:
    """Validate and normalize one extracted record; return (valid_rec, reject_reason)."""
    if not isinstance(rec, dict):
        return None, "record_not_dict"
    prop = str(rec.get("property", "")).strip()
    if prop not in ALLOWED_PROPERTIES:
        return None, f"invalid_property:{prop}"

    val = str(rec.get("value", "")).strip()
    if not val:
        return None, "empty_value"

    method = rec.get("method")
    if prop == "qs_ranking":
        if str(method).strip().upper() != "QS":
            return None, f"non_qs_ranking_method:{method}"
        method = "QS"
    else:
        method = None

    date_in_text = rec.get("date_in_text")
    if date_in_text is not None:
        date_in_text = str(date_in_text).strip() or None

    sentence = str(rec.get("sentence", "")).strip() if prompt_name == "evidence" else ""
    out = {
        "university_qid": meta["university_qid"],
        "page_url": meta["page_url"],
        "page_date": meta["page_date"],
        "subject": str(rec.get("subject", "")).strip(),
        "property": prop,
        "value": val,
        "date_in_text": date_in_text,
        "method": method,
        "sentence": sentence,
        "prompt": prompt_name,
    }
    if prompt_name == "evidence":
        ev_ok = bool(sentence) and (normalize_ws(sentence) in norm_page_text)
        out["evidence_in_text"] = ev_ok
        if not sentence:
            return out, "missing_evidence_sentence"
    return out, None


def format_prompt(template: str, university_name: str, university_qid: str, text: str) -> str:
    """Substitute prompt placeholders safely without choking on JSON braces."""
    return (
        template.replace("{university_name}", university_name)
        .replace("{university_qid}", university_qid)
        .replace("{text}", text)
    )


def extract_page(
    page_path: Path,
    prompt_name: str,
    meta: dict,
    uni_name: str,
    out_dir: Path,
    dry_run: bool = False,
    max_chars: int = 28000,
    force: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Run extraction for one page and prompt; write valid and rejected JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{page_path.stem}_{prompt_name}.jsonl"
    rej_file = out_dir / "rejected" / f"{page_path.stem}_{prompt_name}.jsonl"

    if not dry_run and not force and out_file.exists():
        valid = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        rejected = (
            [json.loads(line) for line in rej_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            if rej_file.exists()
            else []
        )
        print(f"[SKIP] {page_path.name} [{prompt_name}] already extracted ({len(valid)} valid)")
        return valid, rejected

    text = page_path.read_text(encoding="utf-8")
    norm_page = normalize_ws(text)
    chunks = chunk_text(text, max_chars=max_chars)
    if len(chunks) > 1:
        print(f"[INFO] {page_path.name} split into {len(chunks)} overlapping chunks")

    template = PROMPTS[prompt_name]
    if dry_run:
        snippet = chunks[0][:1500] + ("\n...[truncated in dry-run]..." if len(chunks[0]) > 1500 else "")
        prompt_text = format_prompt(template, uni_name, meta["university_qid"], snippet)
        print(f"=== DRY RUN: {page_path.name} [{prompt_name}] ===")
        print(prompt_text)
        return [], []

    t0 = time.perf_counter()
    raw_recs: list[dict] = []
    tokens_used = 0
    for idx, chunk in enumerate(chunks, 1):
        prompt_text = format_prompt(template, uni_name, meta["university_qid"], chunk)
        recs_c, toks_c = call_llm(prompt_text, f"{page_path.stem}_{prompt_name}_c{idx}")
        raw_recs.extend(recs_c)
        tokens_used += toks_c
    elapsed = round(time.perf_counter() - t0, 2)

    valid, rejected = [], []
    seen_keys: set[tuple] = set()
    for r in raw_recs:
        clean, reason = validate_record(r, meta, prompt_name, norm_page)
        if reason is not None:
            rejected.append({**(clean or {"raw": r}), "reject_reason": reason})
            continue
        dedup_key = (clean["property"], clean["value"], clean["date_in_text"], clean["method"])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        valid.append(clean)

    with open(out_file, "w", encoding="utf-8") as f:
        for item in valid:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    if rejected:
        rej_file.parent.mkdir(parents=True, exist_ok=True)
        with open(rej_file, "w", encoding="utf-8") as f:
            for item in rejected:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / f"{page_path.stem}_{prompt_name}.meta.json").write_text(
        json.dumps({"tokens_used": tokens_used, "time_s": elapsed}),
        encoding="utf-8",
    )

    return valid, rejected


def expand_pages(patterns: list[str]) -> list[Path]:
    """Expand glob patterns (needed on Windows PowerShell) into sorted unique Paths."""
    paths: list[Path] = []
    seen: set[Path] = set()
    for pat in patterns:
        matches = glob.glob(pat)
        for m in sorted(matches):
            p = Path(m).resolve()
            if p not in seen and p.suffix == ".txt":
                seen.add(p)
                paths.append(p)
    return paths


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description="Extract triples from saved university pages")
    ap.add_argument("--pages", nargs="+", required=True, help="Page file(s) or glob(s)")
    ap.add_argument("--prompt", choices=["basic", "evidence", "both"], default="both")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "extractions")
    ap.add_argument("--max-chars", type=int, default=28000)
    ap.add_argument("--workers", type=int, default=4, help="Parallel API workers")
    ap.add_argument("--force", action="store_true", help="Re-extract pages even if JSONL exists")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    pages = expand_pages(args.pages)
    if not pages:
        raise SystemExit(f"No .txt files matched: {args.pages}")

    stem_to_meta, qid_to_name = load_metadata()
    prompts_to_run = ["basic", "evidence"] if args.prompt == "both" else [args.prompt]

    jobs = []
    for p in pages:
        meta = stem_to_meta.get(p.stem)
        if not meta:
            raise SystemExit(f"Page {p.name} not found in {INDEX_CSV}")
        uni_name = qid_to_name.get(meta["university_qid"], meta["university_qid"])
        for pname in prompts_to_run:
            jobs.append((p, pname, meta, uni_name))

    def _run_job(job):
        p, pname, meta, uni_name = job
        valid, rejected = extract_page(
            p, pname, meta, uni_name, args.out,
            dry_run=args.dry_run, max_chars=args.max_chars, force=args.force,
        )
        return p, pname, valid, rejected

    if args.dry_run or args.workers <= 1:
        for job in jobs:
            try:
                p, pname, valid, rejected = _run_job(job)
                if not args.dry_run:
                    ev_ok = sum(1 for r in valid if r.get("evidence_in_text"))
                    print(
                        f"[{pname}] {p.name}: {len(valid)} valid"
                        + (f" ({ev_ok} verbatim)" if pname == "evidence" else "")
                        + f", {len(rejected)} rejected",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[ERR] [{job[1]}] {job[0].name}: {exc}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_run_job, job): job for job in jobs}
            for fut in as_completed(futs):
                job = futs[fut]
                try:
                    p, pname, valid, rejected = fut.result()
                    ev_ok = sum(1 for r in valid if r.get("evidence_in_text"))
                    print(
                        f"[{pname}] {p.name}: {len(valid)} valid"
                        + (f" ({ev_ok} verbatim)" if pname == "evidence" else "")
                        + f", {len(rejected)} rejected",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[ERR] [{job[1]}] {job[0].name}: {exc}", flush=True)


if __name__ == "__main__":
    main()
