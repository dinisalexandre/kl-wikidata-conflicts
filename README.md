# Knowledge & Language 2026/27 – Project

Keeping Wikidata up to date: LLM triple extraction (with and without supporting evidence) + classification of each
extracted triple against the KG (same / new / conflict / outdated) + uncertainty-guided decision (act or ask for review).

## Structure
- `data/` – extraction format, university list, KG snapshots (2026-11-28)
  - `pages/` – page texts + `index.csv` (URL and access date)
  - `extractions/` – JSON Lines, one file per university and prompt
  - `annotations/` – annotation table
- `src/extraction` – prompts and extraction · `src/linking` – entity linking
- `src/kg` – SPARQL queries, rules, KG state · `src/model` – Naive Bayes, calibration · `src/baselines` – B0, B1, B2
- `notebooks/` – analyses · `report/` – report and project plan

## Quick test of the rules
    cd src/kg
    pip install pandas
    python test_cases.py
