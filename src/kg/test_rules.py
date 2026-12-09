"""Unit tests for rules.py v2 (series, value comparison, features)."""
from datetime import date
from rules import (KGState, Triple, kg_from_statements, kg_from_series, values_match,
                   parse_int, features, classify_rules)

def test_values_match_names():
    assert values_match("rector", "Ulrich Rüdiger", "Prof. Dr. Ulrich Rüdiger")
    assert not values_match("rector", "Kai Fischbach", "Joybrato Mukherjee")
    assert not values_match("rector", "Ulrich Rüdiger", "Rüdiger")      # 1 token: conservative

def test_values_match_numbers():
    assert parse_int("25,580 students") == 25580 and parse_int("25 580") == 25580 and parse_int("25.580") == 25580
    assert parse_int("about 28,000") == 28000
    assert values_match("students", "25580", "25,600")                   # within 2%
    assert not values_match("students", "25580", "28,182")
    assert values_match("qs_ranking", "355", "=355") and not values_match("qs_ranking", "355", "347")

def test_series_uses_latest_point_in_time_not_violation():
    st = [{"value": "431", "point_in_time": date(2021, 1, 1)}, {"value": "355", "point_in_time": date(2025, 1, 1)},
          {"value": "347", "point_in_time": date(2026, 1, 1)}]
    kg = kg_from_series(st)
    assert kg.current_value == "347" and kg.start == date(2026, 1, 1) and kg.n_current == 1   # NOT 3 values

def test_series_same_date_two_values_is_violation():
    st = [{"value": "100", "point_in_time": date(2025, 1, 1)}, {"value": "120", "point_in_time": date(2025, 1, 1)}]
    assert kg_from_series(st).n_current == 2

def test_role_duplicate_counts_once():
    st = [{"value": "Tanja Brühl", "start": date(2019, 10, 1), "end": None, "rank": "normal"},
          {"value": "Tanja Brühl", "start": date(2019, 10, 1), "end": None, "rank": "normal"}]
    assert kg_from_statements(st).n_current == 1

def test_students_newer_year_is_outdated():
    kg = KGState("25580", date(2021, 1, 1), 1)
    f = features(kg, Triple("28,182", date(2022, 1, 1), date(2026, 11, 28)), "students")
    assert classify_rules(f) == "outdated"

def test_students_same_year_different_value_is_conflict():
    kg = KGState("25580", date(2021, 1, 1), 1)
    f = features(kg, Triple("31,000", date(2021, 6, 1), date(2026, 11, 28)), "students")
    assert classify_rules(f) == "conflict"

def test_students_without_year_does_not_use_access_date():
    kg = KGState("25580", date(2021, 1, 1), 1)
    f = features(kg, Triple("31,000", None, date(2026, 11, 28)), "students")
    assert f["temporal_gap"] == "unknown" and classify_rules(f) == "conflict"

def test_rector_munster_no_dates_with_text_date_is_outdated():
    kg = KGState("Johannes Wessels", None, 1)
    f = features(kg, Triple("Susanne Menzel-Riedl", date(2026, 10, 1), date(2026, 11, 28)), "rector")
    assert classify_rules(f) == "outdated"

def test_rector_same_and_new():
    kg = KGState("Tanja Brühl", date(2019, 10, 1), 1)
    assert classify_rules(features(kg, Triple("Prof. Dr. Tanja Brühl", None, date(2026, 11, 28)), "rector")) == "same"
    assert classify_rules(features(KGState(None, None, 0), Triple("Andreas Marx", None, date(2026, 11, 28)), "rector")) == "new"
    
def test_norm_eszett():
    from rules import norm
    assert norm("Annemarie Weißenbacher") == norm("Annemarie Weissenbacher")

if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
