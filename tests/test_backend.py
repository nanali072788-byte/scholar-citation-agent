from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from backend.collect import scan
from backend.main import app
from backend.schemas import Bundle
from backend.storage import ROOT, load
from backend.tools.http import FetchError
from backend.tools.openalex import identity, unique
from backend.tools.pdf import download, locate, marker_pattern, public_url, resolve_suffixes


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.data = load(ROOT / "examples/input.json")

    def test_author_affiliation_must_belong_to_target(self):
        scholar = self.data["scholar"]
        row = {"authorships": [
            {"author": {"id": "other"}, "raw_affiliation_strings": [scholar["affiliation"]]},
            {"author": {"id": scholar["candidate_author_id"]}}
        ]}
        check = identity(row, scholar)
        self.assertTrue(check["author_id_match"])
        self.assertFalse(check["affiliation_match"])

    def test_dedup(self):
        rows = [dict(id="W1", doi="10.1/AB"), dict(id="W2", doi="https://doi.org/10.1/ab"),
                dict(id="W1", doi=None), dict(id="W3", doi=None)]
        self.assertEqual([p["id"] for p in unique(rows)], ["W1", "W3"])

    def test_same_year_suffix_conflict(self):
        seed = self.data["seed"]
        pages = ["Sun et al., 2016b and Sun et al. (2016a)",
                 "2016a. " + seed["title"] + ". Journal.", seed["title"] + " with mismatched parsers."]
        hits = locate(pages, marker_pattern(seed), seed["title"], "W1")
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0]["title_pages"], [2])
        kept, removed = resolve_suffixes(pages, seed, hits)
        self.assertTrue(kept[0]["marker"].endswith("2016a"))
        self.assertEqual(removed[0]["marker"], "Sun et al., 2016b")
        bracketed = [pages[0], "(2016a). " + seed["title"] + ". Journal."]
        self.assertEqual(resolve_suffixes(bracketed, seed, hits), (kept, removed))
        unresolved, excluded = resolve_suffixes(pages[:1], seed, hits)
        self.assertEqual([h["id"] for h in unresolved], [h["id"] for h in hits])
        self.assertTrue(all(h["binding"] == "needs_review" for h in unresolved))
        self.assertFalse(excluded)

    def test_pdf_cache_and_sources(self):
        self.assertIsNone(public_url("https://example.org/fake.pdf"))
        url = public_url("https://www.aclweb.org/anthology/P17-1163.pdf")
        self.assertEqual(url, "https://aclanthology.org/P17-1163.pdf")
        client = Mock()
        client.get.return_value = b"%PDF-1.4"
        with TemporaryDirectory() as d:
            self.assertFalse(download(client, url, Path(d))[1])
            self.assertTrue(download(client, url, Path(d))[1])
        client.get.assert_called_once()

    def test_failure_and_budget_are_separate(self):
        self.data["contexts"] = []
        with TemporaryDirectory() as d, patch("backend.collect.download", side_effect=FetchError("http_429")):
            scan(self.data, Path(d), Mock(), 1)
        statuses = self.data["coverage"]["statuses"]
        self.assertEqual(statuses, {"download_failed": 1, "no_link": 4, "outside_budget": 5})

    def test_bundle_links(self):
        Bundle.model_validate(self.data)
        self.data["contexts"][0]["citing_id"] = "W999"
        with self.assertRaises(ValidationError):
            Bundle.model_validate(self.data)

    def test_preprint_year_marker_and_suffix(self):
        seed = dict(self.data["seed"], year=2025, alternate_years=[2024])
        pages = ["Method X (Sun et al., 2024c) and Metric Y (Sun et al., 2024a).",
                 "Sun et al., 2025 used it too.",
                 "2024c. " + seed["title"] + ". In ACL."]
        hits = locate(pages, marker_pattern(seed), seed["title"], "W1")
        self.assertEqual([h["marker"] for h in hits],
                         ["Sun et al., 2024c", "Sun et al., 2024a", "Sun et al., 2025"])
        kept, removed = resolve_suffixes(pages, seed, hits)
        self.assertEqual([h["marker"] for h in kept], ["Sun et al., 2024c", "Sun et al., 2025"])
        self.assertEqual([h["marker"] for h in removed], ["Sun et al., 2024a"])

    def test_arxiv_identity(self):
        from backend.tools.openalex import arxiv_id, arxiv_year
        row = {"ids": {"arxiv": "https://arxiv.org/abs/2410.06885"},
               "locations": [{"pdf_url": "https://arxiv.org/pdf/2410.06885"}]}
        self.assertEqual(arxiv_id(row), "2410.06885")
        self.assertEqual(arxiv_year("2410.06885"), 2024)
        self.assertEqual(arxiv_year("0704.0001"), 2007)
        self.assertIsNone(arxiv_id({"locations": [{"pdf_url": "https://example.org/a.pdf"}]}))

    def test_numeric_citation_through_reference_entry(self):
        from backend.tools.pdf import locate_numeric
        seed = self.data["seed"]
        pages = [
            "We follow prior work [3] and compare with [2, 4]. Related lines cite [1-3].",
            "References\n[1] A. Paper. 2020.\n[3] Kai Sun, Qizhe Xie, Kai Yu. "
            + seed["title"] + ". In ACL. 2016.\n[4] B. Paper. 2017.",
        ]
        hits = locate_numeric(pages, seed, "W1")
        self.assertEqual([(h["page"], h["marker"], h["style"]) for h in hits],
                         [(1, "[3]", "numeric"), (1, "[1-3]", "numeric")])
        self.assertEqual(hits[0]["reference_numbers"], [3])
        self.assertEqual(hits[0]["title_pages"], [2])
        self.assertIn(hits[0]["marker"], hits[0]["snippet"])
        self.assertTrue(all(h["id"].startswith("W1-p1-") for h in hits))

    def test_numeric_locate_matches_arxiv_id_and_ignores_reference_anchor(self):
        from backend.tools.pdf import locate_numeric
        seed = dict(self.data["seed"], arxiv_id="2410.06885")
        pages = [
            "As shown in [7], the method improves accuracy.",
            "Bibliography\n[7] Yushen Chen et al. Some renamed title. CoRR, abs/2410.06885, 2024.\n"
            "[8] Unrelated.",
        ]
        hits = locate_numeric(pages, seed, "W2")
        self.assertEqual([(h["page"], h["marker"]) for h in hits], [(1, "[7]")])

    def test_citation_status_marks_unsupported_edges(self):
        from backend.tools.pdf import citation_status
        self.assertEqual(citation_status({}, [{"id": "x"}]), "matched")
        self.assertEqual(citation_status({"citation_check": {"title_in_text": False}}, []), "unverified_edge")
        self.assertEqual(citation_status({"citation_check": {"title_in_text": True}}, []), "no_marker")
        self.assertEqual(citation_status({}, []), "no_marker")

    def test_s2_falls_back_to_arxiv(self):
        from backend.tools import semantic_scholar
        bundle = {"seed": dict(self.data["seed"], doi="https://doi.org/10.1/missing", arxiv_id="2410.06885"),
                  "citing": [dict(id="W2", doi="https://doi.org/10.2/cited")],
                  "coverage": {"s2": {}}}
        client = Mock()
        client.get.side_effect = [FetchError("http_404"),
                                  {"title": "T", "year": 2024},
                                  {"data": [{"citingPaper": {"paperId": "p1", "externalIds": {"DOI": "10.2/cited"}},
                                             "contexts": ["F5-TTS [32] improves naturalness."],
                                             "intents": ["method"], "isInfluential": True}],
                                   "next": None}]
        with TemporaryDirectory() as d, patch.dict("os.environ", {"S2_API_KEY": "k"}):
            semantic_scholar.crosscheck(client, Path(d), bundle)
        self.assertEqual(client.get.call_args_list[1].args[0],
                         "https://api.semanticscholar.org/graph/v1/paper/ARXIV:2410.06885")
        s2 = bundle["coverage"]["s2"]
        self.assertEqual((s2["status"], s2["lookup"], s2["matched"], s2["with_contexts"]),
                         ("ok", "arxiv", 1, 1))
        self.assertEqual(bundle["citing"][0]["s2_paper_id"], "p1")
        self.assertEqual(bundle["citing"][0]["s2_contexts"], ["F5-TTS [32] improves naturalness."])
        self.assertEqual(bundle["citing"][0]["s2_intents"], ["method"])
        self.assertTrue(bundle["citing"][0]["s2_is_influential"])
        self.assertTrue(all(isinstance(y, int) for y in bundle["seed"]["alternate_years"]))

    def test_preferred_public_pdf(self):
        from backend.tools.openalex import paper
        row = {"id": "https://openalex.org/W9", "doi": None, "title": "T", "publication_year": 2025,
               "authorships": [], "cited_by_count": 1,
               "best_oa_location": {"pdf_url": "https://proceedings.iclr.cc/x.pdf"},
               "locations": [{"pdf_url": "https://proceedings.iclr.cc/x.pdf"},
                             {"pdf_url": "https://arxiv.org/pdf/2401.00001"},
                             {"pdf_url": "https://aclanthology.org/2025.acl-long.1.pdf"}]}
        result = paper(row)
        self.assertEqual(result["pdf_url"], "https://arxiv.org/pdf/2401.00001")
        self.assertEqual(result["index_pdf_url"], "https://proceedings.iclr.cc/x.pdf")
        self.assertEqual(result["alternate_pdf_urls"], ["https://aclanthology.org/2025.acl-long.1.pdf"])
        row["locations"] = []
        self.assertEqual(paper(row)["pdf_url"], "https://proceedings.iclr.cc/x.pdf")
        self.assertNotIn("index_pdf_url", paper(row))


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_offline(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
            self.assertEqual((await api.get("/api/v1/scholar")).json()["name"], "俞凯")
            self.assertEqual((await api.get("/api/v1/runs")).json()[0]["id"], "example")
            for path, name in (("bundle", "input"), ("candidates", "candidates")):
                result = await api.get("/api/v1/runs/example/" + path)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json(), load(ROOT / "examples" / (name + ".json")))
            self.assertEqual((await api.get("/api/v1/runs/bad/bundle")).status_code, 404)
            self.assertEqual((await api.get("/api/v1/runs/example/trace")).status_code, 404)
