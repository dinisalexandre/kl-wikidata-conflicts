# Keeping Wikidata Current: conflicting and outdated facts in LLM-extracted triples

Project for Knowledge and Language 2026/27 (MEI, University of Coimbra), by Dinis Serra Alexandre and Elizabeth Eva Kokkonen.

An LLM extracts triples (university, property, value) from official university pages. Each triple is classified against Wikidata as `same`, `new`, `outdated` or `conflict` (plus `to_check`, which is not scored). A different value is a conflict only if both sources refer to the same moment. Properties: rector, number of students, QS ranking. 26 universities.

Methods compared: B0 (any different value is a conflict), B1 (LLM as judge), B2 (symbolic rules over Wikidata temporal qualifiers) and a Naive Bayes model that can defer to a human when it is uncertain.

## Final results (47 scored rows)

| Method | Accuracy | Macro-F1 |
|---|---|---|
| B0 value comparison | 0.51 | 0.54 |
| B1 LLM judge | 0.96 | 0.90 |
| B2 rules | 1.00 | 1.00 |
| Naive Bayes (5-fold CV by university, 20 seeds) | 0.90 | 0.70 |

The sample is small (27 unique triples, only one `conflict` triple) and annotator agreement was low, so these numbers describe the behaviour of the methods and are not a general ranking. See the report for the discussion.

## Structure

- `data/pages/`: page texts, with `index.csv` (URL and access date)
- `data/extractions/`: LLM output, JSON Lines, one file per page and prompt (`basic` and `evidence`)
- `data/extractions_linked/`: the same triples after entity linking
- `data/extractions_unverified/`: earlier runs excluded from the study (served model not recorded)
- `data/kg_snapshot_2026-11-28_*.csv`: Wikidata state of the 26 universities (all experiments use this snapshot)
- `data/linking/`: entity linking results
- `data/annotations/`: annotation sheets, first-pass labels of each annotator (never modified), later rounds, and the gold labels
- `data/ANNOTATION_GUIDELINES.md`, `data/EXTRACTION_FORMAT.md`
- `src/extraction/`: prompts and extraction; `src/linking/`: entity linking
- `src/kg/`: SPARQL queries, KG state and the rules (B2)
- `src/model/`: Naive Bayes, calibration metrics
- `src/baselines/`: B0 and B1
- `src/annotate.py`, `src/gold_vote.py`, `src/evaluate.py`: annotation, gold vote and evaluation
- `results/`: evaluation outputs, kappa, gold vote, extraction numbers and prompts
- `report/`: project plan

## Setup and tests

    pip install -r requirements.txt
    python -m pytest -q          # 58 tests

The Gemini key for extraction goes in a local `.env` file (see `.env.example`). Never commit `.env`.

## Reproducing the evaluation

From the repository root:

    python src/annotate.py apply data/annotations/queue_linked.csv data/annotations/sheet_dinis_v4_gold.csv data/annotations/sheet2_dinis_v4_gold.csv --out data/annotations/queue_labelled_gold53.csv
    python src/evaluate.py data/annotations/queue_labelled_gold53.csv --errors
    python src/baselines/eval_b1.py --queue data/annotations/queue_labelled_gold53.csv --b1 data/annotations/queue_b1.csv

The outputs of the final run are in `results/eval_gold53.txt` and `results/eval_b1_gold53.txt`. B1 and the LLM annotator were run once, so their outputs are stored (`data/annotations/queue_b1.csv`) and not regenerated.
