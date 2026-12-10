# Extraction Numbers Summary

## 1. Runs
- **Runs completed:** **60 / 60** (`logs/*.meta.json`: 60 files; `data/extractions/*.jsonl`: 60 files; `results/model_provenance.md`: 60 completed runs; `results/extraction_summary.csv`: 60 rows with `tokens_used` across 30 pages × 2 prompts).
- **Missing runs:** **None** (0 missing). In particular, `Q707272_president.txt` (`evidence`) **was done** (`logs/Q707272_president_evidence.meta.json`, `data/extractions/Q707272_president_evidence.jsonl`, `results/extraction_summary.csv:27` with `num_triples=1`, `tokens_used=3307`, `time_s=10.51`).
- **Requests sent (`logs/attempts.csv`):** **46** logged rows total, of which **43** reached the API (`reached_api == "yes"`): **40** extraction requests (`basic`: 19, `evidence`: 21; 3 `request_error` rows in `evidence` had `reached_api == "no"`) plus **3** `b1_judge` requests (`reached_api == "yes"`). Note: `logs/attempts.csv` begins at `2026-12-07T08:14:53Z`, so earlier runs from `2026-12-05` in `logs/*.meta.json` are not in `attempts.csv`.
- **Excluded unverified runs:** **17** earlier `.jsonl` files in `data/extractions_unverified/` that did not record `model` or `modelVersion` (`results/model_provenance.md:13`).

## 2. Model
- **Requested model:** `gemini-3.5-flash` (`results/model_provenance.md:3`; `src/extraction/extract.py:430`; `model` field in all 60 `logs/*.meta.json` files).
- **`modelVersion` served with run counts:** `gemini-3.6-flash` — **60** completed extraction runs (`results/model_provenance.md:4, 9-11`), plus the 2026-12-09 check of 4 runs (1 extraction + 3 B1 batches) also all `gemini-3.6-flash` (`results/model_provenance.md:15`).
- **Temperature:** `0.0` (`src/extraction/extract.py:369`).
- **UTC date range:** `2026-12-05T19:27:27.675264+00:00` to `2026-12-09T14:12:50.838409+00:00` (`results/model_provenance.md:5`). (Including the 3 B1 batches in `logs/attempts.csv:45-47`, the latest logged request is `2026-12-09T14:15:43.460044+00:00`.)

## 3. Triples (`data/extractions/*.jsonl`, `results/extraction_summary.csv`)
- **Total triples:** **53**
  - `basic`: **27** (`rector`: 12, `students`: 10, `qs_ranking`: 5)
  - `evidence`: **26** (`rector`: 12, `students`: 10, `qs_ranking`: 4)
- **Evidence triples found verbatim:** **26 / 26** (`100%`; `evidence_in_text == True` for all 26 `evidence` records in `data/extractions/*.jsonl`, and `evidence_verbatim` sums to `26` in `results/extraction_summary.csv`).
- **Rejected records:** **0** (`n_rejected = 0` across all 60 runs in `results/extraction_summary.csv`).
- **Duplicates per prompt:** **0** in `basic` and **0** in `evidence` (checked across `data/extractions/*.jsonl` by `(university_qid, property)`, `(university_qid, property, value)`, and `(university_qid, page_url, property, value)`).

## 4. Pages
- **Corpus and run coverage:**
  - Saved corpus (`data/pages/index.csv` and `results/extraction_summary.csv`): **52** pages across **26** universities.
  - Run in the 60 verified runs (`results/extraction_summary.csv` rows with `tokens_used`): **30** pages across **25** universities (`Q690639` has 0 run pages).
- **Run pages with 0 triples per prompt (`results/extraction_summary.csv` & `results/zero_triple_diagnosis.csv`):**
  - `basic` (**5** pages):
    - `Q470487_international_bucerius-at-a-glance.txt` — cause `a`: page only lists exchange students (90) and completed doctorates (511), no total students, rector, or QS ranking (`results/zero_triple_diagnosis.csv:2`).
    - `Q700758_about_ranking_html.txt` — cause `b`: page lists CEWS and CHE subject rankings only (not QS World University Ranking), no rector or student count (`results/zero_triple_diagnosis.csv:4`).
    - `Q896116_home.txt` — cause `a`: homepage contains only news/events and alumni interviews, no rector name, student count, or QS ranking (`results/zero_triple_diagnosis.csv:6`).
    - `Q154804_home.txt` — cause `a`: IT outage notice mentions "Die Rektorin" anonymously without a name, no student count or QS ranking (`results/zero_triple_diagnosis.csv:8`).
    - `Q54096_rankings__awards_index_eng_html.txt` — cause `b`: page lists CEWS Equality Ranking (2nd of 11) and gender awards only (not QS), no rector or student count (`results/zero_triple_diagnosis.csv:10`).
  - `evidence` (**6** pages):
    - Same 5 pages and causes as `basic` (`results/zero_triple_diagnosis.csv:3, 5, 7, 9, 11`), plus:
    - `Q574571_flagships_rankings.txt` — cause `b`: QS #696 (2027) is split across four non-sentence card lines, so the evidence prompt dropped it (`results/zero_triple_diagnosis.csv:13`).

## 5. Prompt Comparison (`results/prompt_diff.csv`)
- **Found by both:** **26** (`status == "both"`)
- **Only `basic`:** **1** (`status == "only_basic"`: `Q574571_flagships_rankings.txt`, `qs_ranking = 696`)
- **Only `evidence`:** **0** (`status == "only_evidence"`)
- **Pages where they differ:** `Q574571_flagships_rankings.txt`

## 6. Linking Accuracy (`data/linking/links.csv`)
- **Accuracy vs `university_qid`:** **53 / 53 (`100.0%`)** (`equals_university_qid == "yes"` for all 53 triples; all `source == "offline"`, `link_score >= 0.8`, minimum `0.8208`, 51 at `1.0000`).

---

## Copy-Paste Message for Dinis (<= 120 words)

Extraction update: 60/60 runs are complete (including Q707272 evidence; 0 missing; 17 old unverified runs excluded). All 60 runs requested `gemini-3.5-flash` at temperature 0.0 and served `gemini-3.6-flash` (2026-12-05 to 2026-12-09). `logs/attempts.csv` logs 43 API-reaching requests (40 extraction, 3 B1; 46 rows total; earlier runs predate `attempts.csv`). Across 30 run pages (25 universities; 52 pages / 26 universities saved), `data/extractions/*.jsonl` has 53 triples: 27 basic (12 rector, 10 students, 5 qs_ranking) and 26 evidence (12 rector, 10 students, 4 qs_ranking), with 26/26 verbatim evidence, 0 rejected, 0 duplicates. Zero-triple run pages: 5 basic, 6 evidence (all diagnosed). Prompt diff: 26 both, 1 only_basic (`Q574571_flagships_rankings.txt`), 0 only_evidence. Linking: 53/53 (100.0%).
