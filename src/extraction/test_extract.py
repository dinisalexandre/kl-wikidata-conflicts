"""Unit tests for src/extraction/extract.py (mocked HTTP layer, zero real API calls)."""
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

SRC_EXTRACTION = Path(__file__).resolve().parent
if str(SRC_EXTRACTION) not in sys.path:
    sys.path.insert(0, str(SRC_EXTRACTION))

import extract  # noqa: E402


DAILY_429_BODY = json.dumps(
    {
        "error": {
            "code": 429,
            "message": "Generate content requests per day limit exceeded on Free Tier.\nPlease retry in 12h4m15s.",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "43455s",
                }
            ],
        }
    }
)


def _mock_response(status_code: int, body: str | dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    if isinstance(body, dict):
        resp.text = json.dumps(body)
        resp.json.return_value = body
    else:
        resp.text = body
        try:
            resp.json.return_value = json.loads(body)
        except Exception:
            resp.json.side_effect = ValueError("not json")
    if not resp.ok:
        err = requests.HTTPError(f"HTTP {status_code}")
        err.response = resp
        resp.raise_for_status.side_effect = err
    return resp


def _gemini_ok_body(records: list[dict], model_version: str = "gemini-3.6-flash") -> dict:
    return {
        "modelVersion": model_version,
        "usageMetadata": {"totalTokenCount": 42},
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {"parts": [{"text": json.dumps(records)}]},
            }
        ],
    }


class TestExtractPolicyAndQuotaGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.logs_dir = self.tmp_path / "logs"
        self.errors_dir = self.logs_dir / "errors"
        self.attempts_csv = self.logs_dir / "attempts.csv"
        self.quota_file = self.logs_dir / "quota_state.json"
        self.out_dir = self.tmp_path / "extractions"
        self.pages_dir = self.tmp_path / "pages"
        self.pages_dir.mkdir(parents=True, exist_ok=True)

        self.patches = [
            patch.object(extract, "LOGS_DIR", self.logs_dir),
            patch.object(extract, "ERRORS_DIR", self.errors_dir),
            patch.object(extract, "ATTEMPTS_CSV", self.attempts_csv),
            patch.object(extract, "QUOTA_STATE_FILE", self.quota_file),
            patch.object(extract, "write_model_provenance", return_value=self.tmp_path / "prov.md"),
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "gemini",
                    "LLM_MODEL": "gemini-3.5-flash",
                    "LLM_TIER": "free",
                    "GEMINI_API_KEY": "fake-test-key",
                },
                clear=False,
            ),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def _read_attempts(self) -> list[dict]:
        with open(self.attempts_csv, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_503_retries_once_after_45s_then_succeeds(self) -> None:
        ok_body = _gemini_ok_body([{"subject": "U", "property": "students", "value": "1000"}])
        with (
            patch("requests.post", side_effect=[_mock_response(503, "unavailable"), _mock_response(200, ok_body)]) as mock_post,
            patch("time.sleep") as mock_sleep,
        ):
            recs, meta = extract.call_llm("prompt", "test_503_ok", page_name="p.txt", prompt_name="basic", chunk_idx=1)

        self.assertEqual(len(recs), 1)
        self.assertEqual(meta["attempts"], 2)
        self.assertEqual(mock_post.call_count, 2)
        self.assertEqual(mock_post.call_args.kwargs["timeout"], 120)
        mock_sleep.assert_called_once_with(45)
        rows = self._read_attempts()
        self.assertEqual([r["status"] for r in rows], ["http_503", "ok"])

    def test_503_stops_at_max_2_attempts(self) -> None:
        with (
            patch("requests.post", side_effect=[_mock_response(503, "err1"), _mock_response(503, "err2")]) as mock_post,
            patch("time.sleep") as mock_sleep,
        ):
            with self.assertRaises(requests.HTTPError):
                extract.call_llm("prompt", "test_503_fail", page_name="p.txt", prompt_name="basic", chunk_idx=1)

        self.assertEqual(mock_post.call_count, 2)
        mock_sleep.assert_called_once_with(45)
        rows = self._read_attempts()
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["status"] for r in rows], ["http_503", "http_503"])

    def test_timeout_retries_once_and_logs_attempt(self) -> None:
        ok_body = _gemini_ok_body([])
        with patch("requests.post", side_effect=[requests.Timeout("read timed out"), _mock_response(200, ok_body)]) as mock_post:
            recs, meta = extract.call_llm("prompt", "test_to_ok", page_name="p.txt", prompt_name="basic", chunk_idx=1)

        self.assertEqual(recs, [])
        self.assertEqual(meta["attempts"], 2)
        self.assertEqual(mock_post.call_count, 2)
        rows = self._read_attempts()
        self.assertEqual([r["status"] for r in rows], ["timeout", "ok"])

    def test_timeout_twice_fails_after_2_attempts(self) -> None:
        with patch("requests.post", side_effect=[requests.Timeout("t1"), requests.Timeout("t2")]) as mock_post:
            with self.assertRaises(RuntimeError):
                extract.call_llm("prompt", "test_to_fail", page_name="p.txt", prompt_name="basic", chunk_idx=1)

        self.assertEqual(mock_post.call_count, 2)
        rows = self._read_attempts()
        self.assertEqual([r["status"] for r in rows], ["timeout", "timeout"])

    def test_daily_429_no_retry_saves_quota_state_and_blocks_next_start(self) -> None:
        with patch("requests.post", return_value=_mock_response(429, DAILY_429_BODY)) as mock_post:
            with self.assertRaises(extract.DailyQuotaExceededError):
                extract.call_llm("prompt", "test_429", page_name="p.txt", prompt_name="basic", chunk_idx=1)

        # No retry at all on daily 429
        self.assertEqual(mock_post.call_count, 1)
        rows = self._read_attempts()
        self.assertEqual([r["status"] for r in rows], ["daily_quota_429"])

        self.assertTrue(self.quota_file.exists())
        state = json.loads(self.quota_file.read_text(encoding="utf-8"))
        self.assertEqual(state["retry_delay"], "43455s")
        self.assertAlmostEqual(state["retry_delay_seconds"], 43455.0)
        self.assertIn("retry_after_utc", state)

        # Next start must refuse BEFORE sending any request and print Portugal local time
        page = self.pages_dir / "p1.txt"
        page.write_text("University of Test has 5000 students.", encoding="utf-8")
        meta_map = {"p1": {"university_qid": "Q1", "page_url": "https://example.org", "page_date": "2026-12-06"}}

        buf = io.StringIO()
        with (
            patch("requests.post") as next_post,
            patch.object(extract, "load_metadata", return_value=(meta_map, {"Q1": "Test Uni"})),
            patch.object(sys, "argv", ["extract.py", "--pages", str(page), "--prompt", "basic", "--out", str(self.out_dir)]),
            redirect_stdout(buf),
        ):
            with self.assertRaises(SystemExit) as cm:
                extract.main()

        self.assertEqual(cm.exception.code, 2)
        self.assertEqual(next_post.call_count, 0)
        self.assertIn("Europe/Lisbon", buf.getvalue())

    def test_free_tier_20_per_day_limit_and_paid_override(self) -> None:
        now = datetime.now(timezone.utc)
        for i in range(20):
            extract.log_attempt(
                page=f"p{i}.txt",
                prompt="basic",
                chunk=1,
                attempt=1,
                model="gemini-3.5-flash",
                status="ok",
                http_status=200,
                now_utc=now,
            )

        with patch("requests.post") as mock_post:
            with self.assertRaises(extract.DailyQuotaExceededError):
                extract.call_llm("prompt", "test_cap", page_name="p20.txt", prompt_name="basic", chunk_idx=1)
        self.assertEqual(mock_post.call_count, 0)

        # Paid tier allows proceeding past 20
        ok_body = _gemini_ok_body([])
        with (
            patch.dict(os.environ, {"LLM_TIER": "paid"}),
            patch("requests.post", return_value=_mock_response(200, ok_body)) as mock_post_paid,
        ):
            recs, _ = extract.call_llm("prompt", "test_paid", page_name="p20.txt", prompt_name="basic", chunk_idx=1)
        self.assertEqual(recs, [])
        self.assertEqual(mock_post_paid.call_count, 1)

    def test_free_tier_0800_utc_quota_window_boundary(self) -> None:
        # 20 attempts at 07:59 UTC belong to the previous window
        before_reset = datetime(2026, 12, 7, 7, 59, 0, tzinfo=timezone.utc)
        for i in range(20):
            extract.log_attempt(
                page=f"old_{i}.txt",
                prompt="basic",
                chunk=1,
                attempt=1,
                model="gemini-3.6-flash",
                status="ok",
                http_status=200,
                now_utc=before_reset,
            )

        # At 07:59:30 UTC it is still blocked
        self.assertEqual(extract.count_today_attempts(datetime(2026, 12, 7, 7, 59, 30, tzinfo=timezone.utc)), 20)
        with self.assertRaises(extract.DailyQuotaExceededError):
            extract.check_free_tier_daily_limit(datetime(2026, 12, 7, 7, 59, 30, tzinfo=timezone.utc))

        # At 08:00:00 UTC the new window starts with 0 used
        at_reset = datetime(2026, 12, 7, 8, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(extract.count_today_attempts(at_reset), 0)
        extract.check_free_tier_daily_limit(at_reset)

        # 20 attempts at 08:15 UTC block later that night and at 07:59 UTC next day, until 08:00 UTC next day
        in_new_window = datetime(2026, 12, 7, 8, 15, 0, tzinfo=timezone.utc)
        for i in range(20):
            extract.log_attempt(
                page=f"new_{i}.txt",
                prompt="basic",
                chunk=1,
                attempt=1,
                model="gemini-3.6-flash",
                status="ok",
                http_status=200,
                now_utc=in_new_window,
            )

        self.assertEqual(extract.count_today_attempts(datetime(2026, 12, 7, 23, 5, 0, tzinfo=timezone.utc)), 20)
        self.assertEqual(extract.count_today_attempts(datetime(2026, 12, 8, 7, 59, 0, tzinfo=timezone.utc)), 20)
        with self.assertRaises(extract.DailyQuotaExceededError):
            extract.check_free_tier_daily_limit(datetime(2026, 12, 8, 7, 59, 0, tzinfo=timezone.utc))

        next_reset = datetime(2026, 12, 8, 8, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(extract.count_today_attempts(next_reset), 0)
        extract.check_free_tier_daily_limit(next_reset)

    def test_request_error_logged_as_reached_api_no_and_excluded_from_quota(self) -> None:
        with patch("requests.post", side_effect=requests.ConnectionError("DNS failed")):
            with self.assertRaises(requests.ConnectionError):
                extract.call_llm("prompt", "test_dns", page_name="p.txt", prompt_name="basic", chunk_idx=1)

        rows = self._read_attempts()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "request_error")
        self.assertEqual(rows[0]["reached_api"], "no")
        self.assertEqual(extract.count_today_attempts(), 0)

        now = datetime.now(timezone.utc)
        for i in range(19):
            extract.log_attempt(
                page=f"ok_{i}.txt",
                prompt="basic",
                chunk=1,
                attempt=1,
                model="gemini-3.6-flash",
                status="ok",
                http_status=200,
                now_utc=now,
            )
        # 19 reached + 1 request_error -> still 19, guard allows
        self.assertEqual(extract.count_today_attempts(now), 19)
        extract.check_free_tier_daily_limit(now)

        # 1 timeout counts as reached_api=yes -> 20/20, guard blocks
        extract.log_attempt(
            page="to.txt",
            prompt="basic",
            chunk=1,
            attempt=1,
            model="gemini-3.6-flash",
            status="timeout",
            http_status="timeout",
            reached_api=True,
            now_utc=now,
        )
        rows = self._read_attempts()
        self.assertEqual(rows[-1]["reached_api"], "yes")
        self.assertEqual(extract.count_today_attempts(now), 20)
        with self.assertRaises(extract.DailyQuotaExceededError):
            extract.check_free_tier_daily_limit(now)

    def test_stops_cleanly_after_3_consecutive_failed_runs(self) -> None:
        pages = []
        meta_map = {}
        for i in range(1, 6):
            p = self.pages_dir / f"p{i}.txt"
            p.write_text(f"University {i} has 1000 students.", encoding="utf-8")
            pages.append(str(p))
            meta_map[f"p{i}"] = {"university_qid": f"Q{i}", "page_url": "https://example.org", "page_date": "2026-12-06"}

        # First 3 jobs fail (2 attempts of 503 each = 6 calls); jobs 4 and 5 must never run
        buf = io.StringIO()
        with (
            patch("requests.post", return_value=_mock_response(503, "down")) as mock_post,
            patch("time.sleep"),
            patch.object(extract, "load_metadata", return_value=(meta_map, {})),
            patch.object(sys, "argv", ["extract.py", "--pages", *pages, "--prompt", "basic", "--out", str(self.out_dir)]),
            redirect_stdout(buf),
        ):
            with self.assertRaises(SystemExit) as cm:
                extract.main()

        self.assertEqual(cm.exception.code, 4)
        self.assertEqual(mock_post.call_count, 6)  # 3 jobs * 2 attempts
        self.assertIn("3 consecutive failed runs", buf.getvalue())

    def test_success_resets_consecutive_failures_counter(self) -> None:
        pages = []
        meta_map = {}
        for i in range(1, 5):
            p = self.pages_dir / f"s{i}.txt"
            p.write_text(f"University {i} has 1000 students.", encoding="utf-8")
            pages.append(str(p))
            meta_map[f"s{i}"] = {"university_qid": f"Q{i}", "page_url": "https://example.org", "page_date": "2026-12-06"}

        # Job 1 fails (2x503), Job 2 fails (2x503), Job 3 succeeds (200), Job 4 fails (2x503) -> completes without hitting 3 consecutive
        ok_body = _gemini_ok_body([{"subject": "U3", "property": "students", "value": "1000"}])
        side_effects = [
            _mock_response(503, "e1"), _mock_response(503, "e2"),
            _mock_response(503, "e3"), _mock_response(503, "e4"),
            _mock_response(200, ok_body),
            _mock_response(503, "e5"), _mock_response(503, "e6"),
        ]
        with (
            patch("requests.post", side_effect=side_effects) as mock_post,
            patch("time.sleep"),
            patch.object(extract, "load_metadata", return_value=(meta_map, {})),
            patch.object(sys, "argv", ["extract.py", "--pages", *pages, "--prompt", "basic", "--out", str(self.out_dir)]),
            redirect_stdout(io.StringIO()),
        ):
            extract.main()

        self.assertEqual(mock_post.call_count, 7)
        self.assertTrue((self.out_dir / "s3_basic.jsonl").exists())
        meta = json.loads((self.logs_dir / "s3_basic.meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(meta["modelVersion"], "gemini-3.6-flash")


if __name__ == "__main__":
    unittest.main()
