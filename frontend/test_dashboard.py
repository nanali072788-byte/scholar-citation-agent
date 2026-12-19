"""Regression checks for the 2026-12-18 audit export."""
import json
import tempfile
import unittest
from pathlib import Path

from build import build


class DashboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            html = Path(tmp) / "index.html"
            build(html)
            page = html.read_text(encoding="utf-8")
        cls.groups = json.loads(page.split('id="dataset">')[1].split("</script>")[0])
        cls.papers = [p for g in cls.groups for p in g["papers"]]

    def test_totals(self):
        self.assertEqual([len(g["papers"]) for g in self.groups], [25, 25, 25])
        self.assertEqual(len({p["id"] for p in self.papers}), 75)
        self.assertEqual(sum(bool(p["snippets"]) for p in self.papers), 64)
        self.assertEqual(sum(len(p["snippets"]) for p in self.papers), 149)
        self.assertEqual(sum(len(p.get("excluded", [])) for p in self.papers), 53)
        self.assertFalse(any(p["pending"] for p in self.papers))

    def test_locations(self):
        for p in self.papers:
            for c in p["snippets"]:
                self.assertEqual(c["citing_id"], p["id"])
                self.assertTrue(p["checked_url"].startswith("https://"))
                self.assertGreater(c["page"], 0)
                self.assertIn(c["marker"], c["snippet"])

    def test_qwen(self):
        paper = next(p for p in self.papers if p["id"] == "W4409051416")
        self.assertEqual(len(paper["excluded"]), 7)
        self.assertEqual([(c["page"], c["reference_label"]) for c in paper["snippets"]],
                         [(13, "2024c"), (13, "2024c")])
