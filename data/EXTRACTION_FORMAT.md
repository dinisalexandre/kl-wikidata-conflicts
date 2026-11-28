# KL Project – extraction format, properties and page collection

## Chosen properties (3)
| Code in file | Wikidata | Meaning | Notes |
|---|---|---|---|
| `rector` | P1075 (rector) | **Current** rector/president | Current = statement without end date (P582). Titles vary: Rector, President, Vice-Chancellor, Rektor, Präsident |
| `students` | P2196 (students count) | Number of students | Series with dates (P585). Compare with the most recent value |
| `qs_ranking` | P1352 (ranking) | Position in the QS World University Rankings | Series per year (P585), method QS (P459). Record the ranking edition year |

(Confirm the property codes on Wikidata before hard-coding them.)

## The 4 classes of each extracted triple
- `same` – the page value matches the current KG value
- `new` – the KG has no current value and the page provides one
- `conflict` – the value differs and the difference is not explained by time (error in the LLM, the page or the KG)
- `outdated` – the value differs because the KG is out of date (the page is more recent)

## Extraction output format (one record per triple, JSON Lines)
```json
{"university_qid": "Q168426", "page_url": "https://...", "page_date": "2026-11-28",
 "subject": "University of Münster", "property": "rector",
 "value": "Susanne Menzel-Riedl", "date_in_text": "2026-10-01",
 "method": null, "sentence": "…exact sentence from the page…", "prompt": "basic | evidence"}
```
- `property` ∈ {`rector`, `students`, `qs_ranking`}
- `date_in_text`: year or date the value refers to (e.g. "2024/25" for students, "2026" for the ranking). `null` if it does not appear
- `method`: only for ranking (e.g. "QS"); `null` otherwise
- `sentence`: empty (`""`) for the **basic** prompt; the exact sentence from the page for the **evidence** prompt
- `prompt` ∈ {`basic`, `evidence`}
- One file per university and per prompt, in `data/extractions/`

## Page collection (for each university in the list)
1. **Official** pages (university domain), **in English** whenever possible
2. Where they usually appear: "Rectorate / Presidency / Management", "Facts and figures / About us", "Rankings"
3. Save the page text in `data/pages/<QID>_<slug>.txt` and register it in `data/pages/index.csv` with columns: `university_qid, url, access_date (YYYY-MM-DD), publication_date_if_any`
4. The **access date is mandatory**: it is compared with the temporal qualifiers of the KG
5. Do not edit the page text
6. For rankings, always record the **edition year** shown on the page (not only the date you accessed it)
7. QS ranking exists in the KG for only 16 of the 26 universities (see `universities_candidates.csv`, column `has_qs_in_kg`); for the others, extract it only if the page shows a position (that would be a `new` case)

## Annotation (template in `data/annotations/annotation_template.csv`)
Each extracted triple gets: correct class, whether the supporting sentence justifies the triple (`evidence_valid`), whether the link to Wikidata is correct (`link_correct`) and the annotator. The 40 double-annotated triples are used for Cohen's κ.
