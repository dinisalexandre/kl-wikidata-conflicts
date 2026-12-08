"""Unit tests for B1 LLM-as-judge and eval_b1 (mocked HTTP, no network)."""
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "baselines"))
sys.path.insert(0, str(ROOT / "src" / "extraction"))

import b1  # noqa: E402
import eval_b1  # noqa: E402
import extract  # noqa: E402

FORBIDDEN_KEYS = {
    "label", "B0", "B2", "value_comparison", "kg_has_current",
    "kg_has_dates", "duplicate_current", "time_gap",
    "text_date_known", "evidence_valid", "link_reliable",
}


def _mock_gemini_resp(payload_list: list[dict], model_version: str = "gemini-3.6-flash"):
    resp = MagicMock()
    resp.ok = True
    resp.status_code = 200
    resp.text = ""
    resp.json.return_value = {
        "modelVersion": model_version,
        "usageMetadata": {"totalTokenCount": 120},
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {"parts": [{"text": json.dumps(payload_list)}]},
            }
        ],
    }
    return resp


class TestBaselineB1(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.logs_dir = self.root / "logs"
        self.logs_dir.mkdir()
        self.patches = [
            patch.object(extract, "LOGS_DIR", self.logs_dir),
            patch.object(extract, "ERRORS_DIR", self.logs_dir / "errors"),
            patch.object(extract, "ATTEMPTS_CSV", self.logs_dir / "attempts.csv"),
            patch.object(extract, "QUOTA_STATE_FILE", self.logs_dir / "quota_state.json"),
            patch.dict(os.environ, {"LLM_API_KEY": "test-key", "LLM_TIER": "free", "LLM_MODEL": "gemini-3.5-flash"}),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def _write_mock_queue(self, path: Path, with_labels: bool = False) -> None:
        cols = [
            "id", "university_qid", "property", "value", "text_date", "page_date",
            "page_url", "sentence", "prompt", "kg_value", "kg_start", "B0", "B2",
            "value_comparison", "kg_has_current", "kg_has_dates", "duplicate_current",
            "time_gap", "text_date_known", "evidence_valid", "link_reliable", "label",
        ]
        rows = [
            {
                "id": "T001", "university_qid": "Q1", "property": "rector",
                "value": "Alice Smith", "text_date": "2026-10-01", "page_date": "2026-12-04",
                "page_url": "https://uni.example/rector", "sentence": "Alice Smith is rector.",
                "prompt": "evidence", "kg_value": "Bob Jones", "kg_start": "2020-01-01",
                "B0": "conflict", "B2": "outdated", "value_comparison": "diff",
                "kg_has_current": "yes", "kg_has_dates": "yes", "duplicate_current": "no",
                "time_gap": "text_newer", "text_date_known": "yes", "evidence_valid": "yes",
                "link_reliable": "yes", "label": "outdated" if with_labels else "",
            },
            {
                "id": "T002", "university_qid": "Q2", "property": "students",
                "value": "10000", "text_date": "2025", "page_date": "2026-12-04",
                "page_url": "https://uni.example/facts", "sentence": "",
                "prompt": "basic", "kg_value": "10000", "kg_start": "2025-01-01",
                "B0": "same", "B2": "same", "value_comparison": "match",
                "kg_has_current": "yes", "kg_has_dates": "yes", "duplicate_current": "no",
                "time_gap": "same_year", "text_date_known": "yes", "evidence_valid": "na",
                "link_reliable": "yes", "label": "same" if with_labels else "",
            },
        ]
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    def test_sanitize_row_hides_forbidden_fields_and_sentence_on_basic(self) -> None:
        q_path = self.root / "mock_queue.csv"
        self._write_mock_queue(q_path, with_labels=True)
        with open(q_path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        pub = {("Q1", "https://uni.example/rector"): "2026-10-01"}

        ev_item = b1.sanitize_row_for_judge(rows[0], pub)
        self.assertIn("sentence", ev_item)
        self.assertEqual(ev_item["publication_date"], "2026-10-01")
        for k in FORBIDDEN_KEYS:
            self.assertNotIn(k, ev_item)

        basic_item = b1.sanitize_row_for_judge(rows[1], pub)
        self.assertNotIn("sentence", basic_item)
        for k in FORBIDDEN_KEYS:
            self.assertNotIn(k, basic_item)

    def test_run_b1_mocked_http_writes_queue_b1_and_logs_attempt(self) -> None:
        q_path = self.root / "mock_queue.csv"
        out_path = self.root / "mock_queue_b1.csv"
        self._write_mock_queue(q_path, with_labels=False)
        before_text = q_path.read_text(encoding="utf-8-sig")

        mock_judgments = [
            {"id": "T001", "class": "outdated", "confidence": 0.95, "reason": "Page rector is newer."},
            {"id": "T002", "class": "same", "confidence": 0.99, "reason": "Values match for 2025."},
        ]
        with patch("requests.post", return_value=_mock_gemini_resp(mock_judgments)) as mock_post:
            out_rows, prompts = b1.run_b1(q_path, out_path, index_path=self.root / "missing.csv", batch_size=18)

        self.assertEqual(mock_post.call_count, 1)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(len(out_rows), 2)
        self.assertEqual(q_path.read_text(encoding="utf-8-sig"), before_text)

        with open(out_path, newline="", encoding="utf-8-sig") as f:
            written = list(csv.DictReader(f))
        self.assertEqual(list(written[0].keys()), ["id", "B1", "B1_confidence", "B1_reason"])
        self.assertEqual(written[0]["B1"], "outdated")
        self.assertEqual(written[1]["B1"], "same")

        attempts = list(csv.DictReader(open(self.logs_dir / "attempts.csv", encoding="utf-8")))
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0]["reached_api"], "yes")

    def test_model_version_mismatch_raises(self) -> None:
        q_path = self.root / "mock_queue.csv"
        out_path = self.root / "mock_queue_b1.csv"
        self._write_mock_queue(q_path, with_labels=False)
        mock_judgments = [
            {"id": "T001", "class": "outdated", "confidence": 0.9, "reason": "Newer."},
            {"id": "T002", "class": "same", "confidence": 0.9, "reason": "Same."},
        ]
        with patch("requests.post", return_value=_mock_gemini_resp(mock_judgments, model_version="gemini-9.9-flash")):
            with self.assertRaises(extract.ModelVersionMismatchError):
                b1.run_b1(q_path, out_path, index_path=self.root / "missing.csv", batch_size=18)

    def test_eval_b1_no_labels_and_with_labels(self) -> None:
        q_nolabel = self.root / "mock_queue_nolabel.csv"
        q_label = self.root / "mock_queue_label.csv"
        b1_path = self.root / "mock_b1.csv"
        self._write_mock_queue(q_nolabel, with_labels=False)
        self._write_mock_queue(q_label, with_labels=True)
        b1_path.write_text(
            "id,B1,B1_confidence,B1_reason\nT001,outdated,0.95,Newer.\nT002,same,0.99,Same.\n",
            encoding="utf-8-sig",
        )

        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            rc1 = eval_b1.evaluate(q_nolabel, b1_path)
        self.assertEqual(rc1, 0)
        self.assertIn("no labels yet", buf1.getvalue())

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = eval_b1.evaluate(q_label, b1_path)
        self.assertEqual(rc2, 0)
        out = buf2.getvalue()
        self.assertIn("Accuracy", out)
        self.assertIn("Macro-F1", out)
        self.assertIn("[B1]", out)


if __name__ == "__main__":
    unittest.main()
