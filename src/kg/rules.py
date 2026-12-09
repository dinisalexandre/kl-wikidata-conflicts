"""Symbolic rules (baseline B2) + features for the Naive Bayes model.
KG state + extracted triple -> discrete features -> class.

v2 (changes vs v1):
  * kg_from_series(): students and qs_ranking are SERIES with 'point in time' (P585), not
    'current = no end date'. The current value is the one with the latest point in time.
  * features(..., prop=...): per-property value comparison (names, numbers with tolerance, ranks)
    and, for series, comparison by YEAR using only the date that appears in the text
    (the access date of the page says nothing about which year a student count refers to).
  * features() also returns gap_days (used by the Naive Bayes adapter).
"""
from dataclasses import dataclass
from datetime import date
import re
import unicodedata

CLASSES = ["same", "new", "conflict", "outdated"]
SERIES_PROPS = {"students", "qs_ranking"}
TITLE_TOKENS = {"prof", "dr", "univ", "mag", "ing", "dipl", "rer", "nat", "phd", "rector",
                "president", "vice", "chancellor", "rektor", "prasident", "mr", "mrs", "ms"}


def norm(s):
    if s is None: return ""
    s = str(s).casefold()          # ß -> ss, before the accents are stripped
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return " ".join(s.replace(".", " ").split())


@dataclass
class KGState:
    current_value: str | None    # current value; None if there is none
    start: date | None           # P580 (role) or P585 (series) of the current statement
    n_current: int = 1           # number of DISTINCT current values (single-value constraint)


@dataclass
class Triple:
    value: str
    text_date: date | None       # date the value refers to (if it appears in the text)
    page_date: date              # access date (mandatory)


# ---------------------------------------------------------------- KG state
def kg_from_statements(statements):
    """ROLE properties (rector). statements: list of dicts {value, start, end, rank}.
    Current = no end date. Duplicates (same value) count once (e.g. Darmstadt has Tanja Bruhl twice).
    If there are distinct values: preferred rank > most recent start."""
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


def kg_from_series(statements):
    """SERIES properties (students, qs_ranking). statements: list of dicts {value, point_in_time (date|None)}.
    Current = latest point in time. n_current = distinct values AT THAT date (violation if > 1).
    If no statement has a date: current is ambiguous -> start=None, n_current = distinct values."""
    dated = [s for s in statements if s.get("value") and s.get("point_in_time")]
    undated = [s for s in statements if s.get("value") and not s.get("point_in_time")]
    if dated:
        latest = max(s["point_in_time"] for s in dated)
        at_latest = {norm(s["value"]): s for s in dated if s["point_in_time"] == latest}
        return KGState(next(iter(at_latest.values()))["value"], latest, len(at_latest))
    if undated:
        vals = {norm(s["value"]): s for s in undated}
        return KGState(next(iter(vals.values()))["value"], None, len(vals))
    return KGState(None, None, 0)


# ---------------------------------------------------------------- value comparison
_NUM = re.compile(r"\d{1,3}(?:[ ,.\u00a0]\d{3})+|\d+")

def parse_int(s):
    m = _NUM.search(str(s))
    if not m: return None
    return int(re.sub(r"[ ,.\u00a0]", "", m.group()))

def _name_tokens(s):
    return {t for t in norm(s).replace("-", " ").split() if t not in TITLE_TOKENS}

def values_match(prop, kg_value, page_value, tol=0.02):
    if prop == "students":
        a, b = parse_int(kg_value), parse_int(page_value)
        return a is not None and b is not None and abs(a - b) <= tol * max(a, b)
    if prop == "qs_ranking":
        a, b = parse_int(kg_value), parse_int(page_value)
        return a is not None and a == b
    a, b = _name_tokens(kg_value), _name_tokens(page_value)         # rector / default: names
    if not a or not b: return False
    if a == b: return True
    small, big = (a, b) if len(a) <= len(b) else (b, a)
    return len(small) >= 2 and small <= big                          # "Ulrich Rudiger" inside "Prof. Dr. Ulrich Rudiger"


# ---------------------------------------------------------------- features + rules
def features(kg: KGState, t: Triple, prop: str = "rector") -> dict:
    series = prop in SERIES_PROPS
    # role: a page that says "the rector is X" speaks about NOW -> access date is a valid fallback.
    # series: the access date says nothing about which year a number refers to -> only text_date.
    ref = t.text_date if series else (t.text_date or t.page_date)
    f = {
        "kg_has_current": kg.current_value is not None,
        "value_equal": kg.current_value is not None and values_match(prop, kg.current_value, t.value),
        "kg_has_start": kg.start is not None,
        "single_value_violation": kg.n_current > 1,
        "text_date_known": t.text_date is not None,
    }
    if kg.start is None or ref is None:
        f["temporal_gap"], f["gap_days"] = "unknown", None
    else:
        gap = (ref.year - kg.start.year) * 365 if series else (ref - kg.start).days
        f["gap_days"] = gap
        f["temporal_gap"] = "text_newer" if gap > 0 else "text_not_newer"
    return f


def classify_rules(f: dict) -> str:
    if not f["kg_has_current"]: return "new"
    if f["value_equal"]: return "same"
    if f["temporal_gap"] == "text_newer": return "outdated"
    if f["temporal_gap"] == "unknown" and f["text_date_known"]: return "outdated"
    return "conflict"
