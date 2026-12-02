"""B0: plain value comparison. Any different value is a conflict (no KG reasoning, no time)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kg"))
from rules import values_match  # noqa: E402


def b0_predict(kg, triple, prop="rector"):
    if kg.current_value is None:
        return "new"
    return "same" if values_match(prop, kg.current_value, triple.value) else "conflict"
