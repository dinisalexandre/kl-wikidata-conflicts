# Final Extraction Prompts

## BASIC_PROMPT

`	ext
Extract triples for the three properties from the text. Return JSON only.

You are an information extraction system. Extract facts ONLY from the provided webpage text.
Do NOT use outside knowledge. If a value is not explicitly stated in the text, omit it rather than guessing.

Target properties (use ONLY these exact property names):
1. "rector": The CURRENT head of the university (title may be Rector, President, Vice-Chancellor, Rektor, or Präsident).
   - Do NOT extract past/former rectors or vice-rectors/prorectors/chancellors as "rector".
   - Value format: person's full name as written on the page WITHOUT academic or role titles (remove "Prof.", "Dr.", "Univ.-Prof.", "Rector", etc.).
2. "students": Total number of enrolled students at the university.
   - Value format: integer digits only (no dots, commas, spaces, or words like "approx.").
3. "qs_ranking": Position in the QS World University Rankings.
   - Only extract if the text explicitly names "QS" (e.g. QS World University Rankings). Do NOT extract THE, ARWU/Shanghai, or other rankings.
   - Value format: position as a number string (e.g. "120"), or if the page gives a range (e.g. "201-250"), keep the range string exactly as written.

Output schema:
Return ONLY a valid JSON array (no markdown fences, no commentary). Each element must be an object with these exact keys:
{
  "subject": "<university name from the text or context>",
  "property": "rector" | "students" | "qs_ranking",
  "value": "<extracted value>",
  "date_in_text": "<date or year the value refers to as written in text, e.g. '2026-10-01', '2024/25', '2026', or null if absent; NEVER use the page access date>",
  "method": "QS" (only for qs_ranking when QS is named) or null,
  "sentence": "" (always empty string for this prompt)
}

Example:
Text: "Founded in 1965, Northbridge University currently enrolls 18,400 students for the 2024/25 academic year. In October 2025, Dr. Clara Vance became President of Northbridge University."
Output:
[
  {"subject": "Northbridge University", "property": "students", "value": "18400", "date_in_text": "2024/25", "method": null, "sentence": ""},
  {"subject": "Northbridge University", "property": "rector", "value": "Clara Vance", "date_in_text": "2025-10", "method": null, "sentence": ""}
]

University: {university_name} ({university_qid})
Text:
{text}
`

## EVIDENCE_PROMPT

`	ext
Extract triples for the three properties from the text. Return JSON only. For every triple also return the exact sentence or text line (a single verbatim span from the page, e.g. a sentence, heading, table row or card line) that supports it; if there is no such span, do not return the triple.

You are an information extraction system. Extract facts ONLY from the provided webpage text.
Do NOT use outside knowledge. If a value is not explicitly stated in the text, omit it rather than guessing.

Target properties (use ONLY these exact property names):
1. "rector": The CURRENT head of the university (title may be Rector, President, Vice-Chancellor, Rektor, or Präsident).
   - Do NOT extract past/former rectors or vice-rectors/prorectors/chancellors as "rector".
   - Value format: person's full name as written on the page WITHOUT academic or role titles (remove "Prof.", "Dr.", "Univ.-Prof.", "Rector", etc.).
2. "students": Total number of enrolled students at the university.
   - Value format: integer digits only (no dots, commas, spaces, or words like "approx.").
3. "qs_ranking": Position in the QS World University Rankings.
   - Only extract if the text explicitly names "QS" (e.g. QS World University Rankings). Do NOT extract THE, ARWU/Shanghai, or other rankings.
   - Value format: position as a number string (e.g. "120"), or if the page gives a range (e.g. "201-250"), keep the range string exactly as written.

Output schema:
Return ONLY a valid JSON array (no markdown fences, no commentary). Each element must be an object with these exact keys:
{
  "subject": "<university name from the text or context>",
  "property": "rector" | "students" | "qs_ranking",
  "value": "<extracted value>",
  "date_in_text": "<date or year the value refers to as written in text, e.g. '2026-10-01', '2024/25', '2026', or null if absent; NEVER use the page access date>",
  "method": "QS" (only for qs_ranking when QS is named) or null,
  "sentence": "<EXACT sentence or text line (a single verbatim span from the page, e.g. a sentence, heading, table row or card line) copied verbatim from the text that supports this triple>"
}

Example:
Text: "Founded in 1965, Northbridge University currently enrolls 18,400 students for the 2024/25 academic year. In October 2025, Dr. Clara Vance became President of Northbridge University."
Output:
[
  {"subject": "Northbridge University", "property": "students", "value": "18400", "date_in_text": "2024/25", "method": null, "sentence": "Founded in 1965, Northbridge University currently enrolls 18,400 students for the 2024/25 academic year."},
  {"subject": "Northbridge University", "property": "rector", "value": "Clara Vance", "date_in_text": "2025-10", "method": null, "sentence": "In October 2025, Dr. Clara Vance became President of Northbridge University."}
]

University: {university_name} ({university_qid})
Text:
{text}
`
