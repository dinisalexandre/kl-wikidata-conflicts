# Draft Extraction Paragraph & Error List

## 1. Draft Paragraph (for rewriting)

We compared two extraction prompts (`basic` and `evidence`) that are identical except for the evidence requirement: `evidence` additionally instructs the model to return the `"exact sentence or text line"` supporting each triple and omit triples lacking such a span, and both prompts were frozen after the pilot `[CHECK]`. Both prompts were run at temperature `0.0` requesting `gemini-3.5-flash`, while the API consistently served `modelVersion` `gemini-3.6-flash` across all 60 final runs (excluding 17 earlier unverified runs). From our 52-page, 26-university corpus, 30 pages across 25 universities were processed in both modes, yielding 53 triples in total: 27 under `basic` (12 `rector`, 10 `students`, 5 `qs_ranking`) and 26 under `evidence` (12 `rector`, 10 `students`, 4 `qs_ranking`). All 26/26 `evidence` triples matched verbatim in the source text (`0` rejected, `0` duplicates). Five `basic` runs and six `evidence` runs returned zero triples.

## 2. Extraction and Linking Errors (from `results/zero_triple_diagnosis.csv` and `data/linking/links.csv`)

- **Linking (`data/linking/links.csv`):** 0 linking errors (`53/53`, `100.0%` matched `university_qid`).

1. **Page:** `Q574571_flagships_rankings.txt` | **Prompt:** `evidence` | **Category:** `evidence dropped a triple that basic found`
   - Quote (`results/zero_triple_diagnosis.csv:13`): `"QS World University Ranking (external link, opens in a new window) #696 worldwide QS World University Ranking 2027"`
2. **Page:** `Q470487_international_bucerius-at-a-glance.txt` | **Prompt:** `basic` & `evidence` | **Category:** `abstention`
   - Quote (`results/zero_triple_diagnosis.csv:2-3`): `"Exchange Students in 2026 90"`
3. **Page:** `Q700758_about_ranking_html.txt` | **Prompt:** `basic` & `evidence` | **Category:** `abstention`
   - Quote (`results/zero_triple_diagnosis.csv:4-5`): `"CEWS Gender Equality at Higher Education Institutions Ranking ... CHE University Ranking 2024"`
4. **Page:** `Q896116_home.txt` | **Prompt:** `basic` & `evidence` | **Category:** `abstention`
   - Quote (`results/zero_triple_diagnosis.csv:6-7`): `"ALUMNI OF HFG - In Conversation with former Students"`
5. **Page:** `Q154804_home.txt` | **Prompt:** `basic` & `evidence` | **Category:** `abstention`
   - Quote (`results/zero_triple_diagnosis.csv:8-9`): `"Die Rektorin informiert aus dem IT-Krisenstab vom 4. Dezember 2026"`
6. **Page:** `Q54096_rankings__awards_index_eng_html.txt` | **Prompt:** `basic` & `evidence` | **Category:** `abstention`
   - Quote (`results/zero_triple_diagnosis.csv:10-11`): `"University Ranking by Equality Aspects 2025 by CEWS ranks the University of Cologne 2nd out of 11"`
