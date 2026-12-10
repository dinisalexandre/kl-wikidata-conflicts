# Annotation guidelines (KL project)

One annotation = one **extracted triple** (one row of `data/annotations/queue.csv`).
Fill these columns: `label`, `evidence_valid`, `link_correct`, `notes`, and your name in `annotator`.

## 1. How to annotate (in this order)
1. Open `page_url` and find the sentence. Check the page date (`page_date_used`; publication date if the page has one, else access date).
2. Decide **which moment the value refers to** (the *reference moment*):
   - `rector`: the page speaks about the present of the page (its date), unless it states a date ("since 1 Oct 2026").
   - `students` / `qs_ranking`: the year/edition **written on the page** (`text_date`). If the page gives no year, the moment is unknown.
3. Compare with the KG value **for that moment** (`kg_value`, `kg_start`; for series, the KG point for that year).
4. Choose the label with the table below. Never guess: if you cannot decide, use `to_check` and write why in `notes`.

## 2. The four classes
| Label | rector | students | qs_ranking |
|---|---|---|---|
| **same** | same person (titles/accents ignored) | same number for the same year (±2%) | same position, same edition |
| **new** | the KG has no current rector and the page names one | the KG has no value for that year (older year it lacks) | the KG has no QS value for that edition (older edition it lacks) |
| **outdated** | different person and the page describes a **later** period than the KG statement | figure for a **later year** than the KG's latest | **later edition** than the KG's latest |
| **conflict** | different person, but both claim the **same period** | different number for the **same year** | different position for the **same edition** |
| **to_check** | cannot decide (no date, ambiguous, page unreadable) | | |

Rule of thumb: **conflict = same moment, different values. Different moments = outdated (or new).**

## 3. Edge cases
- Titles differ (Rector / President / Vice-Chancellor / Rektor / Präsident): same role, compare the **person**.
- "about 25,000", "more than 25,000": compare with the KG number; within ±2% -> same; otherwise follow the table, and say "approximate" in `notes`.
- Ranking given as a range ("351-400") or with "=": use the first number; write it in `notes`.
- Errors **inside the KG** (e.g. Würzburg lists Wilhelm Röntgen as current rector; Bamberg has a wrong end date): label the triple by comparing page vs. KG as above, and add `KG error` in `notes`. They do not change the rules.
- Duplicate current statements in the KG (e.g. Darmstadt): count as one value if it is the same person.
- Two different current values in the KG: compare the page with each; if it matches one -> `same`; add `KG has 2 current values` in `notes`.
- Rector: the KG has a person **without dates** (treated as current) and the page names a **different** person:
  if the page gives a **start date** for that person ("since 2021", "from 1 Oct 2026") -> `outdated` (the undated KG statement is treated as older); add `KG undated` in `notes`, and `KG error` if it is clearly wrong (e.g. Würzburg: Röntgen).
  If the page gives **no date** -> `to_check`.
- The date needed to decide is **not on the page_url but on another official page of the same university** (e.g. the page of the rector with her start date): you may use it; write its URL in `notes`. Never use non-official sources.
- A table with several numbers for one ranking (Germany / Europe / world): use the **world** position and say so in `notes`.
- The KG value looks like a different quantity (e.g. Heidelberg students = 1107): follow the dates as above and add `KG error` in `notes`.
- Page older than the KG statement (e.g. a 2014 press release): `to_check` unless you can compare with the KG value valid at that date; explain in `notes`.

## 4. Other columns
- `evidence_valid` (evidence prompt only): `yes` if the sentence appears **verbatim** in the page and supports the value; `no` otherwise; `na` for the basic prompt.
- `link_correct`: `yes` if the subject of the triple is the university in `university_qid` (not a faculty or another institution); `no` otherwise.

## 5. Double annotation and Cohen's kappa
- 40 triples are chosen **at random** (fixed seed) from the queue and annotated **by both of us independently**. Do not discuss labels before both are finished.
- Save each annotator's file separately (`ann_<name>.csv`, same `id`s) and run:
  `python src\eval\kappa.py data\annotations\ann_dinis.csv data\annotations\ann_elizabeth.csv`
- Report `po`, `pe` and kappa in the paper. **Keep the first-pass labels for kappa.** Only afterwards discuss the disagreements, fix these guidelines if they were unclear, and write the final (adjudicated) gold labels in a separate column `label_gold`.
- Note: if almost all triples have the same label, kappa is misleading (see PL1, Exercise 2e); report `po` as well.

- v4: If the sentence states the year or edition but text_date is empty, the sentence counts as the date. For rectors the page access date counts as the date. Information that is only on another page is not used (label to_check).
