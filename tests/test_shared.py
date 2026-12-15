from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from backend.main import bundle, candidates, runs
from backend.tools import ScholarTools
from backend.tools.http import FetchError
from backend.tools.semantic_scholar import crosscheck


class SharedDataTests(unittest.TestCase):
    @patch("backend.tools.http.Client.get", side_effect=AssertionError("unexpected network"))
    def test_offline(self, network):
        tools = ScholarTools()
        self.assertEqual(len(tools.get_author_papers("A5043098653", 10)["works"]), 10)
        self.assertEqual(len(tools.get_citations("W2243491634", 2)["citing"]), 2)
        self.assertEqual(tools.get_citations("W2243491634", 30)["status"], "partial")
        self.assertEqual(tools.get_citations("W9999999")["status"], "missing")
        hit = tools.get_citation_contexts("W2432549722", "W2243491634")
        self.assertEqual(hit["contexts"][0]["page"], 2)
        with TemporaryDirectory() as d, patch("backend.tools.scholar.CACHE", Path(d)):
            self.assertEqual(tools.get_fulltext("W2432549722")["status"], "not_cached")
        network.assert_not_called()

    def test_shared_api(self):
        self.assertGreaterEqual(len(candidates("shared").works), 50)
        ids = {entry["id"] for entry in runs()}
        for work in ["W2243491634", "W2963641152"]:
            self.assertIn(work, ids)
            data = bundle(work)
            self.assertEqual(data.seed.id, work)
            self.assertTrue(all(c.excerpt_only for c in data.contexts))

    def test_auto_fallback(self):
        with TemporaryDirectory() as d, patch("backend.tools.scholar.new_run", return_value=Path(d)), \
                patch("backend.collect.collect", side_effect=FetchError("http_429")) as call:
            tools = ScholarTools("auto")
            self.assertEqual(tools.get_citations("W2243491634", 3)["status"], "ok")
            call.assert_not_called()
            result = tools.get_citations("W2243491634", 31)
            self.assertEqual((result["status"], result["warning"]), ("partial", "http_429"))
            call.assert_called_once()
            self.assertEqual(ScholarTools("online").get_citations("W2243491634")["status"], "unavailable")

    @patch.dict("os.environ", {"S2_API_KEY": "local-test-only"})
    def test_crosscheck(self):
        client = Mock()
        client.get.return_value = {"data": [{"citingPaper": {"externalIds": {"DOI": "10.1/XYZ"},
                                                              "paperId": "abc"}}]}
        data = dict(seed={"doi": "10.2/seed"}, citing=[{"doi": "https://doi.org/10.1/xyz"}, {"doi": None}],
                    coverage={})
        with TemporaryDirectory() as d:
            crosscheck(client, Path(d), data)
            self.assertEqual(data["coverage"]["s2"]["matched"], 1)
            self.assertEqual(data["citing"][0]["s2_paper_id"], "abc")
            self.assertNotIn("local-test-only", (Path(d) / "trace.jsonl").read_text())
            client.get.side_effect = FetchError("http_429")
            crosscheck(client, Path(d), data)
            self.assertEqual(data["coverage"]["s2"]["status"], "unavailable")
