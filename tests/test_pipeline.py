import json
import unittest
from pathlib import Path

from examples.reference.agent import analyze
from backend.tools.pdf import locate
from examples.reference.report import render


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(Path("examples/input.json").read_text(encoding="utf8"))

    def test_preview(self):
        result = analyze(self.data)
        self.assertEqual(result["decisions"][0]["action"], "hold_attribution")
        self.assertEqual(result["evidence"], [])
        self.assertEqual(self.data["decisions"], [])
        self.assertIn("#page=2", render(result))

    def test_reference(self):
        self.data["contexts"][0]["title_pages"] = []
        self.assertEqual(analyze(self.data)["decisions"][0]["action"], "verify_reference")

    def test_single(self):
        item = self.data["contexts"][0]
        item["snippet"] = item["marker"]
        self.assertEqual(analyze(self.data)["decisions"][0]["action"], "review_context")

    def test_pages(self):
        hits = locate(["Sun et al.,\n2016", "Poly-\nnomial Network"],
                      "Sun et al., 2016", "Polynomial Network", "w1")
        self.assertEqual((hits[0]["page"], hits[0]["title_pages"]), (1, [2]))

    def test_missing_marker(self):
        self.data["contexts"][0]["snippet"] = ""
        with self.assertRaises(ValueError):
            analyze(self.data)
