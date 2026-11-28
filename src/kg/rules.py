"""Symbolic rules (baseline B2) + features for the Naive Bayes model.
KG state + extracted triple -> discrete features -> class."""
from dataclasses import dataclass
from datetime import date
import unicodedata

CLASSES = ["same", "new", "conflict", "outdated"]

def norm(s):
    if s is None: return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(s.lower().replace(".", " ").split())

@dataclass
class KGState:
    current_value: str | None    # statement without P582; None if there is none
    start: date | None           # P580 of the current statement (None if missing)
    n_current: int = 1           # number of DISTINCT current values (single-value constraint)

@dataclass
class Triple:
    value: str
    text_date: date | None       # date the value refers to (if it appears in the text)
    page_date: date              # access date (mandatory)

def kg_from_statements(statements):
    """statements: list of dicts {value, start (date|None), end (date|None), rank ('preferred'|'normal')}.
    Current = no end date. Duplicates (same value) count once (e.g. Darmstadt has Tanja Brühl twice).
    If there are distinct values: preferred rank > most recent start. Single-value violation only with DISTINCT values."""
    current = {}
    for x in statements:
        if x["end"] is None and x["value"]:
            current.setdefault(norm(x["value"]), []).append(x)
    if not current: return KGState(None, None, 0)
    def key(xs):
        return (any(a["rank"] == "preferred" for a in xs),
                max((a["start"] for a in xs if a["start"]), default=date.min))
    best = max(current.values(), key=key)[0]
    start = max((a["start"] for a in current[norm(best["value"])] if a["start"]), default=None)
    return KGState(best["value"], start, len(current))

def features(kg: KGState, t: Triple) -> dict:
    ref = t.text_date or t.page_date             # best date of the extracted value
    f = {
        "kg_has_current": kg.current_value is not None,
        "value_equal": kg.current_value is not None and norm(kg.current_value) == norm(t.value),
        "kg_has_start": kg.start is not None,
        "single_value_violation": kg.n_current > 1,
        "text_date_known": t.text_date is not None,
    }
    # temporal gap: is the extracted value later than the start of the KG value?
    if kg.start is None:
        f["temporal_gap"] = "unknown"
    else:
        f["temporal_gap"] = "text_newer" if ref > kg.start else "text_not_newer"
    return f

def classify_rules(f: dict) -> str:
    if not f["kg_has_current"]: return "new"
    if f["value_equal"]: return "same"
    if f["temporal_gap"] == "text_newer": return "outdated"
    if f["temporal_gap"] == "unknown" and f["text_date_known"]: return "outdated"
    return "conflict"
