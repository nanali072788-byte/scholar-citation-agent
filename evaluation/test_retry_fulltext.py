"""Exercise the original URL retry without downloading any papers."""
import unittest
from unittest.mock import patch

from evaluation.retry_fulltext import retry


class FrozenRetryTest(unittest.TestCase):
    def test_v32_missing_and_unsupported_sources_are_not_retried(self):
        with patch("evaluation.retry_fulltext.download_authorized_open_pdf") as dl:
            report = retry(download=True)
        self.assertEqual(len(report["rows"]), 9)
        self.assertTrue(all(r["status"] == "skipped" for r in report["rows"]))
        dl.assert_not_called()

    def test_only_original_failure_requested(self):
        from evaluation.analyze import SNAP, read

        # Simulate one failed direct URL without changing the frozen files.
        bundle = read(SNAP / "evidence.json")
        selection = read(SNAP / "selection.json")
        edge = next(e for e in bundle["edges"] if e["access"] != "ok")
        edge["access"] = "download_failed"
        plan = selection["sampling_plans"][edge["target_work_id"]]
        row = next(r for r in plan["initial_sample"] + plan["supplement_sample"]
                   if r["citing_work_id"] == edge["citing_work_id"])
        row["pdf_url"] = "https://arxiv.org/pdf/2507.09862"
        with patch("evaluation.retry_fulltext.read", side_effect=[bundle, selection]), patch("evaluation.retry_fulltext.download_authorized_open_pdf",
                   return_value=(None, {"outcome": "payload_too_large", "http_status": 200})) as dl:
            report = retry(download=True)
        self.assertEqual(len(report["rows"]), 9)
        self.assertEqual(sum(r["status"] == "skipped" for r in report["rows"]), 8)
        self.assertEqual(dl.call_count, 1)
        self.assertEqual(dl.call_args.args, ("https://arxiv.org/pdf/2507.09862",))
        self.assertEqual(report["new_claims"], 0)

    def test_no_discovery_or_network_by_default(self):
        with patch("evaluation.retry_fulltext.download_authorized_open_pdf") as dl:
            with patch("agent.acquisition.fetch_openalex_work_locations") as oa, \
                    patch("agent.acquisition.fetch_s2_open_pdf_by_doi") as s2:
                retry()
        for method in (dl, oa, s2):
            method.assert_not_called()
