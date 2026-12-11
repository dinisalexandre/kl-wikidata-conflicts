# Model Provenance

- **Requested `LLM_MODEL` (`.env`):** `gemini-3.5-flash`
- **Distinct `modelVersion` values seen:** `gemini-3.6-flash`
- **UTC date range:** 2026-12-05T19:27:27.675264+00:00 to 2026-12-09T14:12:50.838409+00:00

## Runs per `modelVersion`

| `modelVersion` | Completed runs |
| --- | ---: |
| `gemini-3.6-flash` | 60 |

> **Note:** The 17 earlier unverified runs (moved to `data/extractions_unverified/`) did not record `model` or `modelVersion` and are excluded from all results.

- **2026-12-09 check:** 4 runs (1 extraction + 3 B1 batches), distinct `modelVersion`: `gemini-3.6-flash`, unchanged: yes.
- **2026-12-10 check:** 60/60 extraction runs already complete (including `Q707272_president_evidence` from `2026-12-09T14:12:50.838409+00:00`), distinct `modelVersion`: `gemini-3.6-flash`, unchanged: yes (0 new API calls sent).
- **2026-12-11 B1 patch:** 1 B1 request for 1 row (`T053`), `modelVersion`: `gemini-3.6-flash`, reason: queue grew from 52 to 53 triples after the last extraction run.
