"""Baseline B1: LLM-as-judge for conflict classification (same / new / conflict / outdated).

Reuses quota guard, retry policy, modelVersion guard, and attempts.csv logging
from src/extraction/extract.py.

Usage:
  python src/baselines/b1.py --dry-run
  python src/baselines/b1.py
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for sub in (SRC / "extraction", SRC / "kg"):
    if str(sub) not in sys.path:
        sys.path.insert(0, str(sub))

import extract  # noqa: E402
from rules import CLASSES  # noqa: E402

DEFAULT_QUEUE_LINKED = ROOT / "data" / "annotations" / "queue_linked.csv"
DEFAULT_QUEUE = ROOT / "data" / "annotations" / "queue.csv"
DEFAULT_OUT = ROOT / "data" / "annotations" / "queue_b1.csv"
DEFAULT_INDEX = ROOT / "data" / "pages" / "index.csv"
EXPECTED_MODEL_VERSION = "gemini-3.6-flash"

CLASS_DEFINITIONS = """\
- `same` – the page value matches the current KG value
- `new` – the KG has no current value and the page provides one
- `conflict` – the value differs and the difference is not explained by time (error in the LLM, the page or the KG)
- `outdated` – the value differs because the KG is out of date (the page is more recent)"""


def default_input_queue() -> Path:
    return DEFAULT_QUEUE_LINKED if DEFAULT_QUEUE_LINKED.exists() else DEFAULT_QUEUE


def load_publication_dates(index_path: Path = DEFAULT_INDEX) -> dict[tuple[str, str], str]:
    """Map (university_qid, url) -> publication_date_if_any from data/pages/index.csv."""
    if not index_path.exists():
        return {}
    mapping: dict[tuple[str, str], str] = {}
    with open(index_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            qid = (row.get("university_qid") or "").strip()
            url = (row.get("url") or "").strip()
            pub = (row.get("publication_date_if_any") or "").strip()
            if qid and url and pub:
                mapping[(qid, url)] = pub
    return mapping


def sanitize_row_for_judge(row: dict, pub_dates: dict[tuple[str, str], str]) -> dict:
    """Return ONLY the fields B1 is allowed to see (never label, B0, B2, or NB features)."""
    qid = (row.get("university_qid") or "").strip()
    url = (row.get("page_url") or "").strip()
    item = {
        "id": (row.get("id") or "").strip(),
        "property": (row.get("property") or "").strip(),
        "value": (row.get("value") or "").strip(),
        "date_in_text": (row.get("text_date") or "").strip() or None,
        "page_access_date": (row.get("page_date") or "").strip(),
        "publication_date": pub_dates.get((qid, url)) or None,
        "kg_value": (row.get("kg_value") or "").strip() or None,
        "kg_start": (row.get("kg_start") or "").strip() or None,
    }
    if (row.get("prompt") or "").strip().lower() == "evidence":
        item["sentence"] = (row.get("sentence") or "").strip()
    return item


def build_batch_prompt(items: list[dict]) -> str:
    """Build the B1 judge prompt for a batch of sanitized triple items."""
    payload = json.dumps(items, ensure_ascii=False, indent=2)
    return (
        "You are an impartial knowledge-graph conflict judge. "
        "Classify each extracted university triple into exactly one of these 4 classes:\n"
        f"{CLASS_DEFINITIONS}\n\n"
        "Notes on the fields:\n"
        "- `property` is one of `rector`, `students`, `qs_ranking`.\n"
        "- `value` is the value extracted from a university web page; `date_in_text` is the date/year mentioned in the text (if any).\n"
        "- `page_access_date` is when the page was accessed; `publication_date` is the page publication date (if any).\n"
        "- `sentence` is included only when available (evidence rows).\n"
        "- `kg_value` and `kg_start` are the current Wikidata KG value and its start/point-in-time date (null if absent).\n\n"
        "Return ONLY a JSON array with one object per input item, in this exact format:\n"
        '[{"id": "...", "class": "same|new|conflict|outdated", "confidence": 0.0, "reason": "one sentence"}]\n\n'
        f"Triples to classify:\n{payload}\n"
    )


def _normalize_judgment(raw: dict) -> dict:
    cls = str(raw.get("class") or "").strip().lower()
    if cls not in CLASSES:
        cls = "conflict"
    try:
        conf = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = round(min(1.0, max(0.0, conf)), 4)
    reason = " ".join(str(raw.get("reason") or "").split())
    return {
        "id": str(raw.get("id") or "").strip(),
        "B1": cls,
        "B1_confidence": f"{conf:.4f}",
        "B1_reason": reason,
    }


def run_b1(
    input_path: Path,
    output_path: Path,
    index_path: Path = DEFAULT_INDEX,
    batch_size: int = 18,
    dry_run: bool = False,
) -> tuple[list[dict], list[str]]:
    """Run B1 judge over input queue CSV and write queue_b1.csv (unless dry_run)."""
    if not (15 <= batch_size <= 20):
        raise ValueError("batch_size must be between 15 and 20")

    with open(input_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    pub_dates = load_publication_dates(index_path)

    sanitized = [sanitize_row_for_judge(r, pub_dates) for r in rows]
    batches = [sanitized[i : i + batch_size] for i in range(0, len(sanitized), batch_size)]
    prompts = [build_batch_prompt(b) for b in batches]

    if dry_run:
        return [], prompts

    extract.check_quota_guard()
    extract.check_free_tier_daily_limit()

    expected_mv: str | None = EXPECTED_MODEL_VERSION
    consecutive_failures = 0
    results_by_id: dict[str, dict] = {}

    for idx, (batch, prompt_text) in enumerate(zip(batches, prompts), 1):
        try:
            parsed, meta = extract.call_llm(
                prompt_text,
                f"b1_batch_{idx}",
                page_name=input_path.name,
                prompt_name="b1_judge",
                chunk_idx=idx,
            )
            mv = meta.get("modelVersion")
            if mv:
                if expected_mv and mv != expected_mv:
                    raise extract.ModelVersionMismatchError(
                        f"modelVersion mismatch in B1 batch {idx}: expected {expected_mv!r}, got {mv!r}"
                    )
                expected_mv = mv

            consecutive_failures = 0
            for item in parsed:
                if isinstance(item, dict):
                    normed = _normalize_judgment(item)
                    if normed["id"]:
                        results_by_id[normed["id"]] = normed
        except extract.DailyQuotaExceededError:
            raise
        except extract.ModelVersionMismatchError:
            raise
        except Exception as exc:
            consecutive_failures += 1
            print(f"[ERR] B1 batch {idx} failed: {exc}", flush=True)
            if consecutive_failures >= extract.CONSECUTIVE_FAILURE_LIMIT:
                raise RuntimeError(
                    f"Stopped cleanly after {consecutive_failures} consecutive failed B1 batches."
                ) from exc

    out_rows = []
    for item in sanitized:
        rid = item["id"]
        out_rows.append(
            results_by_id.get(
                rid,
                {"id": rid, "B1": "", "B1_confidence": "", "B1_reason": ""},
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "B1", "B1_confidence", "B1_reason"]
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)
    return out_rows, prompts


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Run B1 LLM-as-judge baseline")
    ap.add_argument("--input", type=Path, default=default_input_queue())
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--batch-size", type=int, default=18)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_rows, prompts = run_b1(
        input_path=args.input,
        output_path=args.out,
        index_path=args.index,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(f"[DRY-RUN] Input: {args.input}")
        print(f"[DRY-RUN] Requests needed (batch_size={args.batch_size}): {len(prompts)}")
        if prompts:
            print("\n--- EXACT PROMPT (BATCH 1) ---")
            print(prompts[0])
        return
    print(f"Wrote {len(out_rows)} rows -> {args.out} ({len(prompts)} API request(s))")


if __name__ == "__main__":
    main()
