import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from backend.audit import verify
from backend.schemas import Bundle
from backend.share import SHARED, export
from backend.storage import load, save
from backend.tools import ScholarTools
from backend.tools.pdf import inspect_pages, locate_numeric, resolve_suffixes, title_span


class AuditTests(unittest.TestCase):
    seed = dict(title="Synthetic test of speech reconstruction", authors=["J Chen", "K Yu", "X Wu"],
                year=2025, alternate_years=[2024], arxiv_id="2410.12345")

    def inspect(self, text, ref, title="Title"):
        row = dict(id="W1", title=title, authors=["Tom Young"])
        hits = inspect_pages(row, self.seed, [text, ref], "hash", "url")
        return row, hits

    def test_title_then_year_and_alternative_system(self):
        ref = ("Chen. Synthetic test of speech recon-\nstruction. arXiv preprint arXiv:2410.12345, 2024c. "
               "Chen. OtherNet: A different speech system, 2025.")
        row, hits = self.inspect("Title. Chen et al., 2024a. OtherNet (Chen et al., 2025). "
                                 "Chen et al., 2024c. Chen et al., 2025.", ref)
        self.assertEqual([h["binding"] for h in hits], ["title_year", "needs_review"])
        self.assertEqual([e["reason"] for e in row["excluded"]],
                         ["reference_suffix_conflict", "competing_reference"])
        self.assertEqual(hits[0]["reference_page"], 2)

    def test_ambiguous_or_wrong_preprint(self):
        ref = self.seed["title"] + ". arXiv:2410.55555, 2024a."
        _, hits = self.inspect("Title Chen et al., 2024c", ref)
        self.assertEqual(hits[0]["binding"], "needs_review")
        pages = ["2024a. " + self.seed["title"] + ".", "2024b. " + self.seed["title"] + "."]
        self.assertFalse(resolve_suffixes(pages, self.seed, hits)[1])

    def test_title_boundary_and_reference_label(self):
        self.assertIsNone(title_span(self.seed["title"] + " with annotations.", self.seed["title"]))
        row, hits = self.inspect("Title", "[Chen et al.2024] J Chen. 2024. " + self.seed["title"] + ".")
        self.assertEqual(hits, [])
        self.assertEqual(row["excluded"][0]["reason"], "bibliography_entry")

    def test_review_tag_needs_author(self):
        with self.assertRaisesRegex(ValueError, "title_mismatch"):
            self.inspect("Title by someone else", "", "Title [Review Article]")
        row, _ = self.inspect("Title by Tom Young", "", "Title [Review Article]")
        self.assertEqual(row["title_check"], "review_suffix_and_author")

    def test_numeric_line_wrap_and_tampering(self):
        pages = ["Models [12, 44,\n17, 45, 14] and [14].", "[14] " + self.seed["title"] + ". 2025."]
        hits = locate_numeric(pages, self.seed, "W1")
        self.assertEqual(len(hits), 2)
        self.assertTrue(all(verify(h, pages) for h in hits))
        self.assertFalse(verify(dict(hits[0], page=2), pages))
        self.assertFalse(verify(dict(hits[0], snippet="invented"), pages))

    def test_cached_file_checksum(self):
        tools = ScholarTools()
        data = load(SHARED / "W4412945617.json")
        row = next(p for p in data["citing"] if p.get("checked_url"))
        with TemporaryDirectory() as folder, patch("backend.tools.scholar.CACHE", Path(folder)):
            path = Path(folder) / (hashlib.sha256(row["checked_url"].encode()).hexdigest() + ".pdf")
            path.write_bytes(b"%PDF-fake")
            self.assertEqual(tools.get_fulltext(row["id"])["error"], "snapshot_hash_mismatch")

    def test_metadata_expansion_and_conflicting_doi(self):
        tools = ScholarTools("auto")
        data = load(SHARED / "W4412945617.json")
        row = next(p for p in data["citing"] if p["status"] == "matched" and p.get("doi"))
        row["status"] = "outside_budget"
        data["contexts"] = []
        tools.recent[data["seed"]["id"]] = data
        def query():
            return tools.get_citation_contexts(row["id"], data["seed"]["id"])
        self.assertEqual(query()["source"], "shared_fallback")
        self.assertTrue(query()["contexts"])
        row["doi"] = "10.0000/different"
        self.assertEqual(query()["contexts"], [])

    def test_formal_handoff(self):
        tools = ScholarTools()
        for wid in ("W4412945617", "W2115101920", "W3175488485"):
            data = load(SHARED / (wid + ".json"))
            Bundle.model_validate(data)
            returned = tools.get_citations(wid, 25)["citing"]
            results = [tools.get_citation_contexts(row["id"], wid) for row in returned]
            self.assertEqual(sum(len(x["contexts"]) for x in results), data["coverage"]["linked_markers"])
            self.assertEqual(sum(len(x["pending"]) for x in results),
                             data["coverage"]["bindings"].get("needs_review", 0))

    def test_other_year_requires_distinct_entry(self):
        target = "Chen, J.; Yu, K. 2024b. " + self.seed["title"] + "."
        other = "Chen, W.; Yang, S. 2025. A different speech model."
        neighbor = "Cho, D.; Wu, B. 2025. Unrelated speech study."
        body = "Title (Chen et al. 2025)."
        row, hits = self.inspect(body, "\n".join([other, target, neighbor]))
        self.assertFalse(hits)
        self.assertEqual(row["excluded"][0]["competing_title"], "A different speech model")
        for ref in [target + "\n" + neighbor, other + "\n" + other + "\n" + target]:
            _, hits = self.inspect(body, ref)
            self.assertEqual(hits[0]["binding"], "needs_review")

    def test_pending_export_and_validation(self):
        data = load(SHARED / "W4412945617.json")
        sample = data["contexts"].pop()
        sample["binding"] = "needs_review"
        data["contexts"].extend(data.pop("pending", []) + [sample])
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "bundle.json"
            save(src, data)
            out = load(export(src, Path(tmp)))
            self.assertIn(sample["id"], [h["id"] for h in out["pending"]])
            self.assertTrue(all(h["binding"] != "needs_review" for h in out["contexts"]))
            out["contexts"].append(out["pending"].pop())
            with self.assertRaises(ValueError):
                Bundle.model_validate(out)
