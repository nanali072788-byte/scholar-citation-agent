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
        self.assertEqual(self.stats["strict_use"], 7)
        self.assertEqual(self.stats["strict_independent_use"], 7)
        self.assertEqual([r["wid"] for r in self.rows if r["notable"] and r["used"]],
                         ["W7166804802", "W7164819714"])
        self.assertFalse(any(r["notable"] for r in self.rows if r["overlap"] == "self_citation"))
        self.assertEqual(self.stats["people"], dict(prior_or_concurrent=11, subsequent_to_version=5))

    def test_retraction(self):
        fields = ("withdrawn_claim_ids", "withdrawn_attribution_ids", "withdrawn_report_item_ids")
        loss = {e["display_id"]: [len(e["loss"][k]) for k in fields] for e in self.data["evidence"].values()}
        self.assertEqual(len(loss), 233)
        self.assertEqual(loss["[E113]"], [1, 0, 2])
        self.assertEqual(loss["[E187]"], [0, 1, 1])
        self.assertTrue(all(n > 0 for _, _, n in loss.values()))

    def test_target_evaluation_and_downgrade(self):
        s2sql = next(r for r in self.rows if r["wid"] == "W4221161254")
        self.assertEqual([t["sequence"] for t in s2sql["trace"]], list(range(150, 156)))
        claim = next(c for c in s2sql["claims"] if c["review"])
        self.assertEqual((claim["action"], claim["sentiment"]), ("compare", "neutral"))
        self.assertEqual(claim["review"][0]["gate_action"], "l4_evaluation_gate_downgrade")
        self.assertFalse(s2sql["included"])
        self.assertEqual([w["substantive_positive_citing_works"] for w in self.stats["works"]], [8, 0, 2])
        self.assertEqual(self.stats["included"], 10)
        self.assertEqual([r["wid"] for r in self.rows if r["included"] and not r["used"]], ["W4415540898"])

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
