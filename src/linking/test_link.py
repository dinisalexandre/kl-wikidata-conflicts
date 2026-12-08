"""Unit tests for lightweight entity linking (mocked, no network)."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

SRC_LINKING = Path(__file__).resolve().parent
if str(SRC_LINKING) not in sys.path:
    sys.path.insert(0, str(SRC_LINKING))

import link  # noqa: E402


class TestEntityLinking(unittest.TestCase):
    def setUp(self) -> None:
        self.candidates = [
            ("Q168426", "University of Münster"),
            ("Q1550192", "Konrad Wolf Film University of Babelsberg"),
            ("Q1476364", "Paracelsus Medical University"),
            ("Q689400", "TU Wien"),
        ]

    def test_normalization_and_variants(self) -> None:
        self.assertEqual(link.subject_similarity("Münster University", "University of Münster"), 1.0)
        self.assertEqual(
            link.subject_similarity(
                "Filmuniversität Babelsberg KONRAD WOLF",
                "Konrad Wolf Film University of Babelsberg",
            ),
            1.0,
        )
        score = link.subject_similarity("Paracelsus Medical Private University", "Paracelsus Medical University")
        self.assertGreaterEqual(score, 0.8)

    def test_offline_match_skips_wikidata_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            searcher = link.WikidataSearcher(cache_path=Path(tmp) / "cache.json")
            with patch("requests.get") as mock_get:
                res = link.link_subject("University of Münster", self.candidates, searcher=searcher)
            self.assertEqual(mock_get.call_count, 0)
            self.assertEqual(res["link_qid"], "Q168426")
            self.assertEqual(res["link_score"], 1.0)
            self.assertEqual(res["source"], "offline")

    def test_low_score_falls_back_to_mocked_wikidata_and_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "cache.json"
            searcher = link.WikidataSearcher(cache_path=cache_path, min_interval_s=0.0)
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {
                "search": [{"id": "Q689400", "label": "Technische Universität Wien"}]
            }
            with patch("requests.get", return_value=resp) as mock_get:
                res = link.link_subject("Technische Universität Wien", self.candidates, searcher=searcher)
                # Second call for same string must hit disk cache, not network
                res2 = link.link_subject("Technische Universität Wien", self.candidates, searcher=searcher)

            self.assertEqual(mock_get.call_count, 1)
            self.assertEqual(res["link_qid"], "Q689400")
            self.assertEqual(res["source"], "wikidata")
            self.assertGreaterEqual(res["link_score"], 0.8)
            self.assertEqual(res2["link_qid"], "Q689400")
            self.assertTrue(cache_path.exists())

    def test_link_extractions_writes_linked_copies_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "extractions"
            linked_dir = root / "extractions_linked"
            links_csv = root / "linking" / "links.csv"
            cand_csv = root / "candidates.csv"
            ext_dir.mkdir()

            cand_csv.write_text("qid,name\nQ168426,University of Münster\n", encoding="utf-8-sig")
            rec = {
                "university_qid": "Q168426",
                "subject": "University of Münster",
                "property": "rector",
                "value": "Johannes Wessels",
                "page_date": "2026-12-05",
                "prompt": "basic",
            }
            src_file = ext_dir / "Q168426_rector_basic.jsonl"
            src_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")

            stats = link.link_extractions(
                inputs_glob=str(ext_dir / "*.jsonl"),
                candidates_path=cand_csv,
                linked_dir=linked_dir,
                links_csv=links_csv,
                use_api=False,
            )
            self.assertEqual(stats["total"], 1)
            self.assertEqual(stats["correct"], 1)

            orig = json.loads(src_file.read_text(encoding="utf-8").strip())
            self.assertNotIn("link_qid", orig)

            linked = json.loads((linked_dir / src_file.name).read_text(encoding="utf-8").strip())
            self.assertEqual(linked["link_qid"], "Q168426")
            self.assertEqual(linked["link_score"], 1.0)

            rows = list(csv.DictReader(open(links_csv, encoding="utf-8-sig")))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["equals_university_qid"], "yes")


if __name__ == "__main__":
    unittest.main()
