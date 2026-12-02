"""Adapter: (KG state + extracted triple + extraction metadata) -> the 9 discrete features of the Naive Bayes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kg"))
from rules import features, KGState, Triple  # noqa: E402


def _yn(b):
    return "yes" if b else "no"


def nb_features(prop, kg: KGState, t: Triple, evidence_valid="na", link_reliable=True):
    """evidence_valid: 'yes' | 'no' | 'na' ('na' in the basic prompt, which has no sentence)."""
    f = features(kg, t, prop)
    if f["temporal_gap"] == "unknown":
        tg = "unknown"
    elif f["temporal_gap"] == "text_not_newer":
        tg = "page_not_newer"
    else:
        tg = "newer_le_1y" if f["gap_days"] <= 365 else "newer_gt_1y"
    return {
        "property": prop,
        "value_comparison": "same" if f["value_equal"] else "different",
        "kg_has_current": _yn(f["kg_has_current"]),
        "kg_has_dates": _yn(f["kg_has_start"]),
        "duplicate_current": _yn(f["single_value_violation"]),
        "time_gap": tg,
        "text_date_known": _yn(f["text_date_known"]),
        "evidence_valid": evidence_valid,
        "link_reliable": _yn(link_reliable),
    }
