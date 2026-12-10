# Methods Notes: Baseline B1 (LLM-as-Judge) and Entity Linking

## 1. Baseline B1 Prompt Inputs and Class Definitions

### Exact fields passed per triple
In `sanitize_row_for_judge` (`src/baselines/b1.py:60-76`), each triple in the JSON array under `"Triples to classify"` contains:
- `id` — from `row["id"]` (`src/baselines/b1.py:65`)
- `property` — from `row["property"]` (`src/baselines/b1.py:66`)
- `value` — from `row["value"]` (`src/baselines/b1.py:67`)
- `date_in_text` — from `row["text_date"]`, or `null` if empty (`src/baselines/b1.py:68`)
- `page_access_date` — from `row["page_date"]` (`src/baselines/b1.py:69`)
- `publication_date` — `publication_date_if_any` from `data/pages/index.csv` matched by `(university_qid, page_url)`, or `null` if absent (`src/baselines/b1.py:45-57, 70`)
- `kg_value` — from `row["kg_value"]`, or `null` if empty (`src/baselines/b1.py:71`)
- `kg_start` — from `row["kg_start"]`, or `null` if empty (`src/baselines/b1.py:72`)
- `sentence` — from `row["sentence"]`, included **only** when `row["prompt"]` is `"evidence"` (case-insensitive); omitted for `"basic"` rows (`src/baselines/b1.py:74-75`)

### Fields NOT passed to the judge
Compared with the queue columns (`src/build_annotation_queue.py:69-70`) and verified in `src/baselines/test_b1.py:21-25`, the judge does **not** receive:
- `label`
- `B0`, `B2`
- Naive Bayes features: `value_comparison`, `kg_has_current`, `kg_has_dates`, `duplicate_current`, `time_gap`, `text_date_known`, `evidence_valid`, `link_reliable` (note: `property` is passed as a triple field, not as an NB feature block)
- Metadata columns `university_qid`, `page_url`, and `prompt` (`src/baselines/b1.py:64-76`)

### Class definitions in the prompt
- **Yes**, the 4 class definitions are included in the prompt (`CLASS_DEFINITIONS` at `src/baselines/b1.py:34-38`, interpolated into `build_batch_prompt` at `src/baselines/b1.py:85`).
- They are copied **verbatim** from `data/EXTRACTION_FORMAT.md:13-16` (`## The 4 classes of each extracted triple`), **not** from `data/ANNOTATION_GUIDELINES.md` (which instead defines property-specific criteria in a table in Section 2, `data/ANNOTATION_GUIDELINES.md:14-21`, plus `to_check` and v4 rules at `data/ANNOTATION_GUIDELINES.md:51`).

### Prompt instruction quotes (<= 25 words each)
From `build_batch_prompt` (`src/baselines/b1.py:83-94`):
- `"You are an impartial knowledge-graph conflict judge. Classify each extracted university triple into exactly one of these 4 classes:"` (`src/baselines/b1.py:83-84`)
- ``"- `property` is one of `rector`, `students`, `qs_ranking`."`` (`src/baselines/b1.py:87`)
- ``"- `value` is the value extracted from a university web page; `date_in_text` is the date/year mentioned in the text (if any)."`` (`src/baselines/b1.py:88`)
- ``"- `page_access_date` is when the page was accessed; `publication_date` is the page publication date (if any)."`` (`src/baselines/b1.py:89`)
- ``"- `sentence` is included only when available (evidence rows)."`` (`src/baselines/b1.py:90`)
- ``"- `kg_value` and `kg_start` are the current Wikidata KG value and its start/point-in-time date (null if absent)."`` (`src/baselines/b1.py:91`)
- `"Return ONLY a JSON array with one object per input item, in this exact format:"` (`src/baselines/b1.py:92`)
- `'[{"id": "...", "class": "same|new|conflict|outdated", "confidence": 0.0, "reason": "one sentence"}]'` (`src/baselines/b1.py:93`)

---

## 2. Baseline B1 Execution Configuration and Provenance

- **Provider:** `"gemini"` by default via `os.getenv("LLM_PROVIDER", "gemini")` (`src/extraction/extract.py:429`), calling `_call_gemini_once` at `https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent` (`src/extraction/extract.py:365, 452-453`).
- **Requested model:** `os.getenv("LLM_MODEL", "gemini-3.5-flash")` (`src/extraction/extract.py:430`). In the logged B1 run (`logs/attempts.csv:45-47`, `prompt=b1_judge`, `page=queue_linked.csv`), `model` is `gemini-3.5-flash` (matching `results/model_provenance.md:3`).
- **`modelVersion` actually served:** B1 calls `extract.call_llm` directly (`src/baselines/b1.py:147-153`), which writes raw responses (`logs/b1_batch_1_attempt1.txt`, `logs/b1_batch_2_attempt1.txt`, `logs/b1_batch_3_attempt1.txt`) and `logs/attempts.csv`, **not** `logs/*.meta.json` (only `run_page` in `src/extraction/extract.py:735-792` writes `.meta.json`). However, `src/baselines/b1.py:32, 141, 154-160` enforces `EXPECTED_MODEL_VERSION = "gemini-3.6-flash"` (raising `ModelVersionMismatchError` on any other value). All 3 B1 batches succeeded (`logs/attempts.csv:45-47`), and `results/model_provenance.md:15` records that the 3 B1 batches on 2026-12-09 served `modelVersion` `gemini-3.6-flash`.
- **Temperature:** `0.0` (`src/extraction/extract.py:369`).
- **Batch size:** Default `18`, enforced to `15 <= batch_size <= 20` (`src/baselines/b1.py:120, 124-125, 205`), producing 3 batches for the 53-row queue (`logs/attempts.csv:45-47`).
- **Retry policy:** Reuses `extract.call_llm` (`src/baselines/b1.py:3-4`, `src/extraction/extract.py:39-43, 447-587`) plus B1's consecutive-failure limit:
  - `MAX_ATTEMPTS_PER_CHUNK = 2` (`src/extraction/extract.py:40`), `REQUEST_TIMEOUT_S = 120` (`src/extraction/extract.py:39`).
  - On timeout: retries immediately if `attempt < 2`, else raises `RuntimeError` (`src/extraction/extract.py:459-478`).
  - On `RequestException`: logs and raises immediately without retry (`src/extraction/extract.py:479-494`).
  - On daily-quota HTTP 429 (`is_daily_quota_429`): writes `logs/quota_state.json` and raises `DailyQuotaExceededError` immediately (`src/extraction/extract.py:499-514`; re-raised at `src/baselines/b1.py:168-169`).
  - On non-daily HTTP 429 or 503: sleeps `RETRY_WAIT_503_S = 45` seconds and retries if `attempt < 2` (`src/extraction/extract.py:41, 526-533`).
  - On invalid or non-list JSON: sleeps `1.0` s and retries if `attempt < 2` (`src/extraction/extract.py:544-584`).
  - Across batches: stops with `RuntimeError` after `CONSECUTIVE_FAILURE_LIMIT = 3` consecutive failed batches (`src/baselines/b1.py:172-178`; `src/extraction/extract.py:42`).
  - Pre-flight / per-attempt quota guards: `check_quota_guard()` and `check_free_tier_daily_limit()` (`FREE_TIER_DAILY_LIMIT = 20` on `LLM_TIER=free`, 08:00 UTC window; `src/baselines/b1.py:138-139`, `src/extraction/extract.py:43, 156-179, 282-295`).
- **Output format:**
  - API response: `"responseMimeType": "application/json"` (`src/extraction/extract.py:370`), expected as a JSON array of `{"id", "class", "confidence", "reason"}` (`src/baselines/b1.py:92-93`).
  - Saved file: `data/annotations/queue_b1.csv` (`utf-8-sig`, `src/baselines/b1.py:30, 191-195`) with columns `id, B1, B1_confidence, B1_reason`. `_normalize_judgment` (`src/baselines/b1.py:98-113`) lowercases `class` (defaulting to `"conflict"` if not in `CLASSES`), clamps `confidence` to `[0.0, 1.0]` formatted to 4 decimals (`f"{conf:.4f}"`), and collapses whitespace in `reason`.

---

## 3. Entity Linking (`src/linking/link.py` and `data/linking/links.csv`)

### Normalisations (`normalize_subject`, `src/linking/link.py:48-57`)
1. Strip whitespace and replace `"ß"` -> `"ss"`, `"ẞ"` -> `"SS"` (`src/linking/link.py:50`).
2. Unicode `NFKD` decomposition and removal of combining marks (`src/linking/link.py:51-52`).
3. Lowercase (`src/linking/link.py:53`).
4. Replace non-alphanumeric runs (`[^a-z0-9]+`) with `" "` and strip (`src/linking/link.py:54`).
5. Apply 9 word-boundary German-to-English replacements (`_GERMAN_ENGLISH_REPLACEMENTS`, `src/linking/link.py:35-45, 55-56`): `filmuniversitat` -> `film university`, `universitat` -> `university`, `technische` -> `technical`, `medizinische` -> `medical`, `privatuniversitat` -> `private university`, `hochschule` -> `university`, `wien` -> `vienna`, `munchen` -> `munich`, `koln` -> `cologne`.
6. Collapse whitespace and strip (`src/linking/link.py:57`).

### Offline similarity (`subject_similarity` and `rank_offline`, `src/linking/link.py:65-99`)
- Normalises both `subject` and `candidate_name` (from `data/universities_candidates.csv`, loaded via `load_candidates`, `src/linking/link.py:89-92`).
- Returns `0.0` if either normalised string is empty; `1.0` if they are equal (`src/linking/link.py:67-72`).
- Extracts content tokens (`_content_tokens`, `src/linking/link.py:60-62`) by filtering out `_STOPWORDS = {"of", "the", "and", "for", "in", "at", "und", "fur", "der", "die", "das", "des", "zu"}` (`src/linking/link.py:34`; falls back to all tokens if filtering empties the list).
- Returns `1.0` if the content-token sets `sa` and `sb` are non-empty and equal (`src/linking/link.py:76-78`).
- Otherwise computes `0.45 * jaccard + 0.35 * seq_sorted + 0.20 * seq_raw`, rounded to 4 decimals in `[0.0, 1.0]` (`src/linking/link.py:80-86`), where `jaccard` is set Jaccard on `sa, sb`, `seq_sorted` is `SequenceMatcher.ratio()` on space-joined sorted content tokens, and `seq_raw` is `SequenceMatcher.ratio()` on the full normalised strings.
- `rank_offline` scores all candidates and sorts by `(-score, qid)` (`src/linking/link.py:95-99`).

### The 0.8 threshold and Wikidata API fallback (`link_subject`, `src/linking/link.py:32, 152-188`)
- `MIN_OFFLINE_SCORE = 0.8` (`src/linking/link.py:32`).
- The Wikidata API (`WikidataSearcher.search`, `wbsearchentities` with `language="en"`, `type="item"`, `limit=3`, cached in `data/linking/wbsearch_cache.json`, rate-limited to `>= 1.0` s between requests; `src/linking/link.py:116-149`) is queried **only** if `best_score < 0.8`, `searcher is not None`, and `subject.strip()` is non-empty (`src/linking/link.py:163`).
- API hits are scored with `subject_similarity` (taking `max` with the candidate-list name if the QID is in `data/universities_candidates.csv`) and replace `best_qid` / `best_score` (setting `source = "wikidata"`) only if `hscore > best_score` (`src/linking/link.py:169-180`).

### Evaluation against `university_qid` and accuracy
- `link_extractions` compares `res["link_qid"] == rec["university_qid"]` for every extracted triple (`src/linking/link.py:245-248, 271`) and computes `accuracy = correct / total` (`src/linking/link.py:292`).
- In `data/linking/links.csv` (53 rows, `T001`–`T053`), **53/53 (`100.0%`)** have `equals_university_qid == "yes"`. All 53 rows have `source == "offline"` (0 Wikidata API calls) and `link_score >= 0.8` (minimum `0.8208` on `T001`–`T002` for `"Paracelsus Medical Private University"` -> `Q1476364`; all other 51 rows score `1.0000`).

---

## 4. `link_reliable` and Queue Source

### How `link_reliable` is computed
1. In `src/build_annotation_queue.py`, `link_ok(rec, min_score=0.8)` (`src/build_annotation_queue.py:34-38`) reads `q = rec.get("link_qid")` and `s = rec.get("link_score")`:
   - If `q is None and s is None`, it returns `True` (`src/build_annotation_queue.py:36-37`).
   - Otherwise it returns `(q in (None, rec["university_qid"])) and (s is None or float(s) >= min_score)` (`src/build_annotation_queue.py:38`).
2. `process(rec, kg_snapshot)` passes `link_reliable=link_ok(rec)` to `nb_features(...)` (`src/build_annotation_queue.py:45`).
3. In `src/model/featurize.py`, `nb_features` (`src/model/featurize.py:12-31`) maps the boolean via `_yn(link_reliable)` (`src/model/featurize.py:8-9, 30`) to `"yes"` or `"no"`.

### Whether the queue used the linked files or the default
- `src/baselines/b1.py:41-42, 202` (`default_input_queue()`) defaults to `data/annotations/queue_linked.csv` when it exists (otherwise `data/annotations/queue.csv`). The logged B1 run used `queue_linked.csv` (`logs/attempts.csv:45-47`).
- Both `data/annotations/queue_linked.csv` (53 rows, built from `data/extractions_linked/*.jsonl`) and `data/annotations/queue.csv` (53 rows, built from `data/extractions/*.jsonl`) have `link_reliable = "yes"` on all 53 rows (`0` differences between the two files).

---

## 5. Unclear or Inconsistent Items

1. **`EXPECTED_MODEL_VERSION` vs `LLM_MODEL` / `logs/attempts.csv`** (`src/baselines/b1.py:32`, `src/extraction/extract.py:430`, `logs/attempts.csv:45-47`): `b1.py:32` expects `modelVersion == "gemini-3.6-flash"`, whereas `extract.py:430` defaults `LLM_MODEL` to `"gemini-3.5-flash"` and `logs/attempts.csv:45-47` records `model = gemini-3.5-flash` (because that endpoint serves `modelVersion = "gemini-3.6-flash"`).
2. **No `logs/*.meta.json` written by B1** (`src/baselines/b1.py:147-153`, `src/extraction/extract.py:540-565, 735-792`): B1 calls `extract.call_llm` directly rather than `run_page`, so unlike extraction runs, B1 writes `logs/b1_batch_*_attempt1.txt` and `logs/attempts.csv` entries but does not write a `.meta.json` file with `modelVersion`.
3. **B1 prompt definitions vs `ANNOTATION_GUIDELINES.md`** (`src/baselines/b1.py:34-38`, `data/EXTRACTION_FORMAT.md:13-16`, `data/ANNOTATION_GUIDELINES.md:9, 14-21, 51`): B1 uses the 4-line definitions from `EXTRACTION_FORMAT.md` and omits the property-specific rules and `v4` clarifications in `ANNOTATION_GUIDELINES.md` (e.g., using `page_date` as the reference moment for `rector`, or using `sentence` when `text_date` is empty).
4. **Silent fallback to `"conflict"` on invalid B1 output** (`src/baselines/b1.py:99-101`): `_normalize_judgment` maps any unrecognized or missing `class` value from the LLM to `"conflict"` instead of raising or flagging an error.
5. **Unsorted `glob.glob` in `build_annotation_queue.py`** (`src/build_annotation_queue.py:62, 68` vs `src/linking/link.py:218, 236`): `link.py` explicitly sorts input files (`sorted(...)`) before assigning `T001`–`T053`, whereas `build_annotation_queue.py` iterates over `glob.glob(pat)` without `sorted()`.
