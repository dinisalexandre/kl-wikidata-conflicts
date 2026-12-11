# Answers for Dinis

## 1. B1 (LLM-as-Judge)

Exact prompt text sent to the model (`build_batch_prompt` and `CLASS_DEFINITIONS`, `src/baselines/b1.py:34-38, 79-95`):

```text
You are an impartial knowledge-graph conflict judge. Classify each extracted university triple into exactly one of these 4 classes:
- `same` – the page value matches the current KG value
- `new` – the KG has no current value and the page provides one
- `conflict` – the value differs and the difference is not explained by time (error in the LLM, the page or the KG)
- `outdated` – the value differs because the KG is out of date (the page is more recent)

Notes on the fields:
- `property` is one of `rector`, `students`, `qs_ranking`.
- `value` is the value extracted from a university web page; `date_in_text` is the date/year mentioned in the text (if any).
- `page_access_date` is when the page was accessed; `publication_date` is the page publication date (if any).
- `sentence` is included only when available (evidence rows).
- `kg_value` and `kg_start` are the current Wikidata KG value and its start/point-in-time date (null if absent).

Return ONLY a JSON array with one object per input item, in this exact format:
[{"id": "...", "class": "same|new|conflict|outdated", "confidence": 0.0, "reason": "one sentence"}]

Triples to classify:
<json.dumps(items, ensure_ascii=False, indent=2)>
```

- **Requested model & served `modelVersion`:** Requested `gemini-3.5-flash` (`LLM_MODEL` default in `src/extraction/extract.py:430`; `results/methods_notes_b1_linking.md:44`). `[CHECK]` B1 does not write `logs/*.meta.json` because it calls `extract.call_llm` directly rather than `extract_page` (`src/baselines/b1.py:147-153`, `src/extraction/extract.py:664, 782-799`), so `modelVersion` is not in a B1 `.meta.json`; however, `src/baselines/b1.py:32, 154-160` enforces `EXPECTED_MODEL_VERSION = "gemini-3.6-flash"` (matching extraction `logs/*.meta.json`, e.g. `logs/Q1476364_university_presidents-office_basic.meta.json`, and `results/model_provenance.md:15`).
- **Temperature & batch size:** `temperature = 0.0` (`src/extraction/extract.py:369`); default `batch_size = 18`, enforced to `15 <= batch_size <= 20` (`src/baselines/b1.py:120, 124-125, 205`), producing 3 batches for 53 rows (`results/methods_notes_b1_linking.md:47`).
- **Per-triple inputs (`sanitize_row_for_judge`, `src/baselines/b1.py:60-76`):** Receives `id`, `property`, `value`, `date_in_text` (`text_date` or `null`), `page_access_date` (`page_date`), `publication_date` (`publication_date_if_any` from `data/pages/index.csv` or `null`), `kg_value` (or `null`), `kg_start` (or `null`), and `sentence` (only when `prompt == "evidence"`). Does **not** receive `label`, `B0`, `B2`, Naive Bayes features (`value_comparison`, `kg_has_current`, `kg_has_dates`, `duplicate_current`, `time_gap`, `text_date_known`, `evidence_valid`, `link_reliable`), or `university_qid`, `page_url`, `prompt` (`results/methods_notes_b1_linking.md:18-22`).

---

## 2. `link_reliable` and Entity Linking

- **Entity linking (`src/linking/link.py`):** `normalize_subject` (`lines 48-57`) replaces `ß`/`ẞ` with `ss`/`SS`, applies NFKD + accent stripping, lowercases, replaces `[^a-z0-9]+` with spaces, and applies 9 German-to-English word replacements (`lines 35-45`). `subject_similarity` / `rank_offline` (`lines 65-99`) scores each extracted `subject` against the 26 `(qid, name)` rows in `data/universities_candidates.csv` (`lines 89-92`): `1.0` if normalised strings or non-empty content-token sets (excluding `_STOPWORDS`, `lines 34, 60-62`) match, else `0.45 * jaccard + 0.35 * seq_sorted + 0.20 * seq_raw`. `link_subject` (`lines 32, 152-188`) uses `MIN_OFFLINE_SCORE = 0.8` and queries Wikidata `wbsearchentities` (`WikidataSearcher.search`, `lines 116-149`, cached in `data/linking/wbsearch_cache.json`) **only** when `best_score < 0.8` and `subject` is non-empty, overriding only if an API hit scores higher.
- **`link_reliable` definition:** `link_ok(rec, min_score=0.8)` in `src/build_annotation_queue.py:34-38` returns `True` if `link_qid is None and link_score is None`, otherwise `(q in (None, rec["university_qid"])) and (s is None or float(s) >= min_score)`; `nb_features` in `src/model/featurize.py:8-9, 12-31` maps this boolean to `"yes"` or `"no"`.
- **Evaluation & circularity:** `link_extractions` (`src/linking/link.py:245-248, 292`) evaluates linking accuracy via QID equality `res["link_qid"] == rec["university_qid"]`, while `link_score` is computed by `subject_similarity` against the same 26 names in `data/universities_candidates.csv` that `rank_offline` ranks (`src/linking/link.py:95-99, 158-159`), making the score check circular with respect to those 26 candidate names (though QID accuracy checks ground-truth `university_qid`; `results/methods_notes_b1_linking.md:87-88` reports 53/53 = 100% offline).

---

## 3. Exact LLM Output Formats

### (a) Extraction Output JSON (`src/extraction/prompts.py:20-29`, `src/extraction/extract.py:590-637`)
- **LLM-returned JSON array of objects** (6 keys): `subject` (`str`), `property` (`"rector" | "students" | "qs_ranking"`, `extract.py:31`), `value` (`str`, non-empty, `extract.py:603-605`), `date_in_text` (`str | null`), `method` (`"QS"` when `property == "qs_ranking"`, else `null`, `extract.py:607-613`), and `sentence` (`str`: `""` for `basic` at `prompts.py:51`, or verbatim supporting span filled only for `evidence` at `prompts.py:61`, `extract.py:619`).
- **Added by code afterwards:** `validate_record` (`src/extraction/extract.py:620-637`) adds `university_qid` (`str`), `page_url` (`str`), `page_date` (`str`), `prompt` (`"basic" | "evidence"`), and—for `evidence` only—`evidence_in_text` (`bool`); `link_extractions` (`src/linking/link.py:240-243`) later adds `link_qid` (`str | null`) and `link_score` (`float`).
- **Example (invented data, `evidence` prompt LLM output; for `basic`, `sentence` is `""`):**

```json
[
  {
    "subject": "Westbrook University",
    "property": "students",
    "value": "14200",
    "date_in_text": "2025/26",
    "method": null,
    "sentence": "Westbrook University has 14,200 enrolled students in 2025/26."
  }
]
```

### (b) B1 Output JSON (`src/baselines/b1.py:92-113`, `src/kg/rules.py:17`)
- **LLM-returned JSON array of objects:** `[{"id": str, "class": str, "confidence": float, "reason": str}]`, where allowed `class` values are `"same" | "new" | "conflict" | "outdated"` (`CLASSES` in `src/kg/rules.py:17`), `confidence` is a float in `[0.0, 1.0]`, and `reason` is a one-sentence string (`src/baselines/b1.py:93`).
- **Post-processing (`_normalize_judgment`, `src/baselines/b1.py:98-113`):** Lowercases `class` (defaulting any unrecognized value to `"conflict"`), clamps `confidence` to `[0.0, 1.0]` formatted to 4 decimals (`B1_confidence`), and collapses whitespace in `reason` (`B1_reason`), writing columns `id, B1, B1_confidence, B1_reason` to `data/annotations/queue_b1.csv` (`src/baselines/b1.py:191-195`).
