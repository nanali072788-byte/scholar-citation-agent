"""Frozen-study regression tests. No external services and no human labels."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.analyze import audit, export, integrity


class AuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = audit()
        cls.rows = cls.data["rows"]
        cls.stats = cls.data["stats"]

    def test_digest_error_is_fatal(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "input.json").write_text("modified")
            (folder / "manifest.json").write_text(json.dumps({
                "files": {"input.json": {"sha256": hashlib.sha256(b"original").hexdigest()}},
                "sidecar_files": {},
            }))
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                integrity(folder)

    def test_counts_and_missing(self):
        self.assertEqual(len(self.rows), 45)
        self.assertEqual(self.stats["claims"], 56)
        self.assertEqual(self.stats["access"], dict(ok=36, no_link=6, unsupported_source=3))
        self.assertFalse(any(r["claims"] for r in self.rows if r["access"] != "ok"))
        self.assertEqual(sum(r["extra"] for r in self.rows), 9)
        self.assertEqual(sum(r["extra"] and r["access"] == "ok" for r in self.rows), 7)
        self.assertEqual(sum(len(r["trace"]) for r in self.rows), 156)

    def test_eligibility(self):
        self.assertEqual(sum(r["used"] for r in self.rows), 9)
        self.assertEqual(sum(r["tier12"] for r in self.rows), 10)
        self.assertEqual(self.stats["used_works"], 9)
        self.assertEqual(self.stats["tier12_works"], 10)
        self.assertEqual(self.stats["strict_use"], 7)
        self.assertEqual(self.stats["strict_independent_use"], 7)
        self.assertEqual(self.stats["strict_tier12"], 7)
        self.assertEqual([r["wid"] for r in self.rows if r["notable"] and r["tier12"]],
                         ["W7166804802", "W7164819714"])
        self.assertEqual(self.stats["verified_notable_coauthor_works"], 10)
        self.assertEqual(self.stats["notable_coauthor_with_substantive_positive_works"], 2)
        self.assertFalse(any(r["notable"] for r in self.rows if r["overlap"] == "self_citation"))
        self.assertEqual(self.stats["people"], dict(prior_or_concurrent=11, subsequent_to_version=5))

    def test_retraction(self):
        fields = ("withdrawn_claim_ids", "withdrawn_attribution_ids", "withdrawn_report_item_ids")
        loss = {e["display_id"]: [len(e["loss"][k]) for k in fields] for e in self.data["evidence"].values()}
        self.assertEqual(len(loss), 233)
        self.assertEqual(loss["[E113]"], [1, 0, 2])
        self.assertEqual(loss["[E187]"], [0, 1, 1])
        self.assertTrue(all(n > 0 for _, _, n in loss.values()))

    def test_l4_downgrade(self):
        s2sql = next(r for r in self.rows if r["wid"] == "W4221161254")
        self.assertEqual([t["sequence"] for t in s2sql["trace"]], list(range(150, 156)))
        claim = next(c for c in s2sql["claims"] if c["review"])
        self.assertEqual((claim["action"], claim["sentiment"]), ("compare", "neutral"))
        self.assertEqual(claim["review"][0]["gate_action"], "l4_evaluation_gate_downgrade")
        self.assertEqual(claim["review"][0]["evaluation_phrase_verbatim"], "the SOTA model LGESQL + ELECTRA")

    def test_v32_sidecars(self):
        impact = self.data["impact"]
        self.assertEqual(impact["counts"]["all"]["tier12"], 10)
        self.assertEqual(impact["counts"]["strict"]["tier12"], 7)
        self.assertEqual(impact["counts"]["non_self"]["tier12"], 9)
        one_hop = self.data["one_hop"]
        self.assertFalse(one_hop["included_in_metrics"])
        self.assertEqual(one_hop["summary"]["works"], 9)
        self.assertEqual(one_hop["summary"]["readable"], 9)
        self.assertEqual(one_hop["summary"]["tier12"], 2)
        self.assertEqual(one_hop["summary"]["claims"], 9)
        self.assertEqual(one_hop["summary"]["evidence_count"], 28)
        self.assertEqual(one_hop["retraction"], dict(results_tested=9, triggers_fired=9))
        acq = self.data["acquisition"]
        self.assertEqual(acq["failure_reasons"], dict(no_authorized_open_pdf_link=6, non_open_or_paywalled_source_url=3))
        self.assertEqual(acq["literature_types"], dict(research=41, survey=3, monograph=1))
        self.assertEqual((acq["formal_edges"], acq["exploratory_edges"]), (45, 9))

    def test_experiments(self):
        self.assertEqual([a["effective_evidence_recovered_count"] for a in self.stats["arms"]], [3, 4, 4])
        self.assertEqual(self.stats["l4"]["dev_diagnostic"], [3, 3, 2])
        self.assertEqual(self.stats["l4"]["extended_high_risk_regression"], [0, 0, 1])
        self.assertEqual((self.stats["blind_total"], self.stats["blind_readable"]), (27, 19))

    def test_exports(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            export(self.data, folder)
            with (folder / "claim_index.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len({r["主张ID"] for r in rows}), 56)
            self.assertEqual(len({r["施引ID"] for r in rows}), 36)
            self.assertTrue(all(r["正文页码"] and r["原文链接"] for r in rows))
