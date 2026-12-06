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
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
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
ERRORS_DIR = LOGS_DIR / "errors"


class DailyQuotaExceededError(RuntimeError):
    """Raised immediately when Gemini API returns a daily-quota 429."""


class ModelVersionMismatchError(RuntimeError):
    """Raised when two runs in the same batch return different modelVersion values."""


def is_daily_quota_429(status_code: int, body: str) -> bool:
    """Return True if an HTTP 429 response indicates a daily quota exhaustion."""
    if status_code != 429:
        return False
    low = body.lower()
    return any(
        tok in low
        for tok in ("perday", "per_day", "daily", "requestsperday", "per day")
    )


def _save_error_log(
    error_stem: str,
    attempt: int,
    status_code: int | str,
    body: str,
    model: str,
) -> Path:
    """Save raw HTTP error body or failed response text to logs/errors/."""
    ERRORS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    err_path = ERRORS_DIR / f"{error_stem}_attempt{attempt}_http{status_code}_{ts}.txt"
    header = (
        f"# utc_timestamp: {datetime.now(timezone.utc).isoformat()}\n"
        f"# requested_model: {model}\n"
        f"# status_code: {status_code}\n"
        f"# attempt: {attempt}\n\n"
    )
    err_path.write_text(header + body, encoding="utf-8")
    return err_path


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


def _call_gemini(
    prompt_text: str,
    model: str,
    api_key: str,
    error_stem: str = "gemini",
) -> tuple[str, dict]:
    """Call Gemini generateContent and return (text, {modelVersion, usageMetadata, finishReason})."""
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
        if not resp.ok:
            _save_error_log(error_stem, attempt, resp.status_code, resp.text, model)
            if is_daily_quota_429(resp.status_code, resp.text):
                raise DailyQuotaExceededError(
                    f"Daily quota 429 on {model}: {resp.text[:300]}"
                )
            if resp.status_code in (429, 503) and attempt < 5:
                wait_s = 15 * attempt
                print(f"[RATE] {resp.status_code} on {model}, sleeping {wait_s}s...", flush=True)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()

        data = resp.json()
        cand0 = (data.get("candidates") or [{}])[0]
        parts = cand0.get("content", {}).get("parts") or [{}]
        text = parts[0].get("text", "")
        resp_meta = {
            "modelVersion": data.get("modelVersion"),
            "usageMetadata": data.get("usageMetadata", {}),
            "finishReason": cand0.get("finishReason"),
        }
        return text, resp_meta
    raise RuntimeError("Gemini API failed after retries")


def _call_openai_compat(
    prompt_text: str,
    model: str,
    api_key: str,
    base_url: str,
    error_stem: str = "openai",
) -> tuple[str, dict]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": prompt_text}],
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=90)
    if not resp.ok:
        _save_error_log(error_stem, 1, resp.status_code, resp.text, model)
        resp.raise_for_status()
    data = resp.json()
    usage = data.get("usage", {})
    choice0 = (data.get("choices") or [{}])[0]
    resp_meta = {
        "modelVersion": data.get("model"),
        "usageMetadata": usage,
        "finishReason": choice0.get("finish_reason"),
    }
    return choice0["message"]["content"], resp_meta


def call_llm(prompt_text: str, log_stem: str) -> tuple[list[dict], dict]:
    """Call configured LLM with max 2 retries on invalid JSON; log raw response and metadata."""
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
    last_resp_meta: dict = {}
    attempts_used = 0
    for attempt in range(1, 3):
        attempts_used = attempt
        if provider == "gemini":
            raw, resp_meta = _call_gemini(prompt_text, model, api_key, error_stem=log_stem)
        else:
            base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
            raw, resp_meta = _call_openai_compat(
                prompt_text, model, api_key, base_url, error_stem=log_stem
            )
        last_resp_meta = resp_meta
        usage = resp_meta.get("usageMetadata") or {}
        toks = int(usage.get("totalTokenCount") or usage.get("total_tokens") or 0)
        total_tokens += toks

        log_path = LOGS_DIR / f"{log_stem}_attempt{attempt}.txt"
        log_path.write_text(raw, encoding="utf-8")

        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                return parsed, {
                    "model": model,
                    "modelVersion": resp_meta.get("modelVersion"),
                    "tokens_used": total_tokens,
                    "attempts": attempts_used,
                    "usageMetadata": usage,
                    "finishReason": resp_meta.get("finishReason"),
                }
            last_err = ValueError("Expected JSON array")
        except Exception as exc:
            last_err = exc
        _save_error_log(f"{log_stem}_badjson", attempt, "200_badjson", raw, model)
        time.sleep(1.0)
    raise RuntimeError(f"LLM failed to return valid JSON array after {attempts_used} attempts: {last_err}")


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
    check_model_version=None,
) -> tuple[list[dict], list[dict]]:
    """Run extraction for one page and prompt; write valid/rejected JSONL and meta.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{page_path.stem}_{prompt_name}.jsonl"
    rej_file = out_dir / "rejected" / f"{page_path.stem}_{prompt_name}.jsonl"
    meta_file = LOGS_DIR / f"{page_path.stem}_{prompt_name}.meta.json"

    if not dry_run and not force and out_file.exists():
        valid = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        rejected = (
            [json.loads(line) for line in rej_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            if rej_file.exists()
            else []
        )
        if check_model_version is not None and meta_file.exists():
            try:
                prev_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if prev_meta.get("modelVersion"):
                    check_model_version(prev_meta["modelVersion"])
            except ModelVersionMismatchError:
                raise
            except Exception:
                pass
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

    requested_model = os.getenv("LLM_MODEL", "gemini-3.5-flash").strip()
    t0 = time.perf_counter()
    raw_recs: list[dict] = []
    tokens_used = 0
    total_attempts = 0
    model_version = None
    last_usage: dict = {}
    last_finish_reason = None

    try:
        for idx, chunk in enumerate(chunks, 1):
            prompt_text = format_prompt(template, uni_name, meta["university_qid"], chunk)
            recs_c, call_meta = call_llm(prompt_text, f"{page_path.stem}_{prompt_name}_c{idx}")
            mv = call_meta.get("modelVersion")
            if mv:
                if model_version is not None and mv != model_version:
                    raise ModelVersionMismatchError(
                        f"modelVersion changed between chunks on {page_path.name}: {model_version!r} vs {mv!r}"
                    )
                model_version = mv
                if check_model_version is not None:
                    check_model_version(mv)
            raw_recs.extend(recs_c)
            tokens_used += int(call_meta.get("tokens_used") or 0)
            total_attempts += int(call_meta.get("attempts") or 1)
            last_usage = call_meta.get("usageMetadata") or {}
            last_finish_reason = call_meta.get("finishReason")
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        meta_file.write_text(
            json.dumps(
                {
                    "model": requested_model,
                    "modelVersion": model_version,
                    "tokens_used": tokens_used,
                    "time_s": elapsed,
                    "attempts": total_attempts,
                    "utc_timestamp": datetime.now(timezone.utc).isoformat(),
                    "chunk_count": len(chunks),
                    "usageMetadata": last_usage,
                    "finishReason": last_finish_reason,
                    "status": "error",
                    "error": str(exc),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        raise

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
    meta_file.write_text(
        json.dumps(
            {
                "model": requested_model,
                "modelVersion": model_version,
                "tokens_used": tokens_used,
                "time_s": elapsed,
                "attempts": total_attempts,
                "utc_timestamp": datetime.now(timezone.utc).isoformat(),
                "chunk_count": len(chunks),
                "usageMetadata": last_usage,
                "finishReason": last_finish_reason,
                "status": "ok",
            },
            ensure_ascii=False,
        ),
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


def sort_pages_by_priority(pages: list[Path], priority_csv: Path) -> list[Path]:
    """Sort pages by index_review.csv priority: (1) students|qs=yes, (2) rector=yes only, (3) rest."""
    order_map: dict[str, tuple[int, int]] = {}
    with open(priority_csv, newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            fname = row.get("file", "").strip()
            if not fname:
                continue
            has_sq = (
                row.get("students", "").strip().lower() == "yes"
                or row.get("qs", "").strip().lower() == "yes"
            )
            has_rector = row.get("rector", "").strip().lower() == "yes"
            group = 0 if has_sq else (1 if has_rector else 2)
            order_map[fname] = (group, idx)

    return sorted(pages, key=lambda p: order_map.get(p.name, (3, 999999)))


def write_model_provenance(requested_model: str) -> Path:
    """Write results/model_provenance.md summarizing all verified runs in logs/*.meta.json."""
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    prov_path = results_dir / "model_provenance.md"

    mv_counts: dict[str, int] = {}
    timestamps: list[str] = []
    if LOGS_DIR.exists():
        for mp in sorted(LOGS_DIR.glob("*.meta.json")):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if m.get("status") != "ok":
                continue
            mv = m.get("modelVersion") or "(unknown)"
            mv_counts[mv] = mv_counts.get(mv, 0) + 1
            if m.get("utc_timestamp"):
                timestamps.append(m["utc_timestamp"])

    date_range = (
        f"{min(timestamps)} to {max(timestamps)}" if timestamps else "(no completed runs yet)"
    )
    lines = [
        "# Model Provenance",
        "",
        f"- **Requested `LLM_MODEL` (`.env`):** `{requested_model}`",
        f"- **Distinct `modelVersion` values seen:** {', '.join(f'`{k}`' for k in mv_counts) if mv_counts else '(none yet)'}",
        f"- **UTC date range:** {date_range}",
        "",
        "## Runs per `modelVersion`",
        "",
        "| `modelVersion` | Completed runs |",
        "| --- | ---: |",
    ]
    for mv, cnt in sorted(mv_counts.items()):
        lines.append(f"| `{mv}` | {cnt} |")
    if not mv_counts:
        lines.append("| (none) | 0 |")
    lines.extend([
        "",
        "> **Note:** The 17 earlier unverified runs (moved to `data/extractions_unverified/`) did not record `model` or `modelVersion` and are excluded from all results.",
        "",
    ])
    prov_path.write_text("\n".join(lines), encoding="utf-8")
    return prov_path


def load_run_plan_pages(run_plan_csv: Path, max_day: int | None = None) -> list[Path]:
    """Load ordered page paths from run_plan.csv, optionally filtered to day <= max_day."""
    pages: list[Path] = []
    pages_dir = ROOT / "data" / "pages"
    with open(run_plan_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if max_day is not None and int(row["day"]) > max_day:
                continue
            p = (pages_dir / row["file"].strip()).resolve()
            if p.exists():
                pages.append(p)
    return pages


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description="Extract triples from saved university pages")
    ap.add_argument("--pages", nargs="+", default=None, help="Page file(s) or glob(s)")
    ap.add_argument("--run-plan", type=Path, default=None, help="CSV run plan (e.g. data/extractions/run_plan.csv)")
    ap.add_argument("--day", type=int, default=None, help="Max day number to run from --run-plan")
    ap.add_argument("--prompt", choices=["basic", "evidence", "both"], default="both")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "extractions")
    ap.add_argument("--priority-csv", type=Path, default=None, help="Optional index_review.csv for priority ordering")
    ap.add_argument("--max-chars", type=int, default=28000)
    ap.add_argument("--workers", type=int, default=1, help="Parallel API workers (default 1)")
    ap.add_argument("--force", action="store_true", help="Re-extract pages even if JSONL exists")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.run_plan:
        pages = load_run_plan_pages(args.run_plan, max_day=args.day)
        if args.pages:
            allowed = set(expand_pages(args.pages))
            pages = [p for p in pages if p in allowed]
    elif args.pages:
        pages = expand_pages(args.pages)
    else:
        raise SystemExit("Provide --pages or --run-plan")

    if not pages:
        raise SystemExit("No .txt files matched")
    if args.priority_csv and not args.run_plan:
        pages = sort_pages_by_priority(pages, args.priority_csv)

    requested_model = os.getenv("LLM_MODEL", "gemini-3.5-flash").strip()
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

    mv_lock = threading.Lock()
    batch_model_version: list[str | None] = [None]
    first_mv_reported = [False]

    def check_model_version(mv: str) -> None:
        with mv_lock:
            if batch_model_version[0] is None:
                batch_model_version[0] = mv
            elif mv != batch_model_version[0]:
                raise ModelVersionMismatchError(
                    f"Batch modelVersion mismatch: expected {batch_model_version[0]!r}, got {mv!r}"
                )
            if not first_mv_reported[0]:
                first_mv_reported[0] = True
                print(
                    f"[MODEL] First modelVersion={mv!r} (requested LLM_MODEL={requested_model!r})",
                    flush=True,
                )
                if mv != requested_model:
                    print(
                        f"[MODEL] Note: modelVersion {mv!r} differs from LLM_MODEL {requested_model!r}; continuing.",
                        flush=True,
                    )

    def _run_job(job):
        p, pname, meta, uni_name = job
        valid, rejected = extract_page(
            p, pname, meta, uni_name, args.out,
            dry_run=args.dry_run, max_chars=args.max_chars, force=args.force,
            check_model_version=check_model_version,
        )
        return p, pname, valid, rejected

    finished_in_session: list[tuple[str, str]] = []
    stop_reason: str | None = None
    stop_code = 0

    def _print_stop_summary() -> None:
        finished_set = set(finished_in_session)
        remaining = [
            (j[0].name, j[1])
            for j in jobs
            if (j[0].name, j[1]) not in finished_set
            and not (args.out / f"{j[0].stem}_{j[1]}.jsonl").exists()
        ]
        print(f"\n[STOP] {stop_reason}", flush=True)
        print(f"Finished in this session ({len(finished_in_session)}):", flush=True)
        for fname, pname in finished_in_session:
            print(f"  - {fname} [{pname}]", flush=True)
        print(f"Remaining in priority order ({len(remaining)}):", flush=True)
        for fname, pname in remaining:
            print(f"  - {fname} [{pname}]", flush=True)

    if args.dry_run or args.workers <= 1:
        for job in jobs:
            try:
                p, pname, valid, rejected = _run_job(job)
                if not args.dry_run:
                    finished_in_session.append((p.name, pname))
                    if len(finished_in_session) == 1:
                        write_model_provenance(requested_model)
                    ev_ok = sum(1 for r in valid if r.get("evidence_in_text"))
                    print(
                        f"[{pname}] {p.name}: {len(valid)} valid"
                        + (f" ({ev_ok} verbatim)" if pname == "evidence" else "")
                        + f", {len(rejected)} rejected",
                        flush=True,
                    )
            except DailyQuotaExceededError as exc:
                stop_reason = f"Daily-quota 429 encountered: {exc}"
                stop_code = 2
                write_model_provenance(requested_model)
                _print_stop_summary()
                raise SystemExit(stop_code)
            except ModelVersionMismatchError as exc:
                stop_reason = f"ModelVersion mismatch: {exc}"
                stop_code = 3
                write_model_provenance(requested_model)
                _print_stop_summary()
                raise SystemExit(stop_code)
            except Exception as exc:
                print(f"[ERR] [{job[1]}] {job[0].name}: {exc}", flush=True)
        if not args.dry_run:
            write_model_provenance(requested_model)
    else:
        job_iter = iter(jobs)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            in_flight: dict = {}

            def _submit_next() -> bool:
                try:
                    job = next(job_iter)
                except StopIteration:
                    return False
                in_flight[pool.submit(_run_job, job)] = job
                return True

            for _ in range(args.workers):
                if not _submit_next():
                    break

            while in_flight:
                done_futs = []
                for fut in as_completed(list(in_flight)):
                    done_futs.append(fut)
                    break
                fut = done_futs[0]
                job = in_flight.pop(fut)
                try:
                    p, pname, valid, rejected = fut.result()
                    finished_in_session.append((p.name, pname))
                    ev_ok = sum(1 for r in valid if r.get("evidence_in_text"))
                    print(
                        f"[{pname}] {p.name}: {len(valid)} valid"
                        + (f" ({ev_ok} verbatim)" if pname == "evidence" else "")
                        + f", {len(rejected)} rejected",
                        flush=True,
                    )
                except DailyQuotaExceededError as exc:
                    stop_reason = f"Daily-quota 429 encountered: {exc}"
                    stop_code = 2
                    break
                except ModelVersionMismatchError as exc:
                    stop_reason = f"ModelVersion mismatch: {exc}"
                    stop_code = 3
                    break
                except Exception as exc:
                    print(f"[ERR] [{job[1]}] {job[0].name}: {exc}", flush=True)

                if stop_reason is None:
                    _submit_next()

            if stop_reason is not None:
                for fut in in_flight:
                    fut.cancel()
                _print_stop_summary()
                raise SystemExit(stop_code)


if __name__ == "__main__":
    main()
