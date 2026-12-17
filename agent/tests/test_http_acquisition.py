"""Domain tests for `agent/http_clients.py`, `agent/acquisition.py`, and `agent/sources.py`."""
from __future__ import annotations

from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

from agent.acquisition import ingest_pdf_with_strict_identity, verify_document_identity
from agent.audit_norm import normalize_document_pages
from agent.contracts import Work
from agent.http_clients import (
    download_authorized_open_pdf,
    map_doi_to_authorized_open_urls,
    normalize_doi,
    resolve_authorized_open_pdf_url,
)
from agent.sources import ParameterOrderError, ScholarMaterialAdapter


class TestHttpAcquisitionAndSources(unittest.TestCase):
    def test_doi_normalization_and_open_url_mapping(self) -> None:
        self.assertEqual(normalize_doi("https://doi.org/10.18653/v1/P18-1133."), "10.18653/v1/p18-1133")
        # HAL cover pages wrap DOIs in Unicode mathematical angle brackets ⟨...⟩
        self.assertEqual(normalize_doi("⟨10.1016/j.csl.2009.04.001⟩"), "10.1016/j.csl.2009.04.001")
        mapped = map_doi_to_authorized_open_urls("10.18653/v1/p18-1133")
        self.assertEqual(mapped[0][0], "https://aclanthology.org/P18-1133.pdf")
        self.assertEqual(mapped[0][1], "published")

        arx_mapped = map_doi_to_authorized_open_urls("10.48550/arXiv.2410.06885")
        self.assertEqual(arx_mapped[0][0], "https://arxiv.org/pdf/2410.06885.pdf")
        self.assertEqual(arx_mapped[0][1], "preprint")

        self.assertIsNone(resolve_authorized_open_pdf_url("https://ieeexplore.ieee.org/document/12345"))
        self.assertEqual(
            resolve_authorized_open_pdf_url("https://arxiv.org/abs/2501.00001"),
            "https://arxiv.org/pdf/2501.00001",
        )

    def test_offline_download_blocked_and_magic_bytes_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path, meta = download_authorized_open_pdf(
                "https://arxiv.org/pdf/2501.00001.pdf",
                cache_dir=Path(tmp),
                allow_network=False,
            )
            self.assertIsNone(path)
            self.assertEqual(meta["outcome"], "offline_blocked")

            fake_resp = type("Resp", (), {"status_code": 200, "content": b"<html>not a pdf</html>"})()
            with patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"}, clear=False):
                path2, meta2 = download_authorized_open_pdf(
                    "https://arxiv.org/pdf/2501.00001.pdf",
                    cache_dir=Path(tmp),
                    allow_network=True,
                    http_get=lambda *_a, **_kw: fake_resp,
                )
            self.assertIsNone(path2)
            self.assertEqual(meta2["outcome"], "invalid_pdf_response")

    def test_rapidfuzz_5_signal_identity_confirmed_vs_mismatch(self) -> None:
        work = Work(
            work_id="W100",
            source_ids={"doi": "10.48550/arxiv.2501.11111"},
            title="Neural Graph Routing for Structured Query Synthesis",
            authors=["Alice Zhang", "David Miller"],
            year=2025,
            role="citing",
        )
        good_pages = normalize_document_pages(
            ["arXiv:2501.11111v1 [cs.CL] 10 Jan 2025\nNeural Graph Routing for Structured Query Synthesis\nAlice Zhang, David Miller\nAbstract"]
        ).pages
        res_ok = verify_document_identity(work=work, pages=good_pages)
        self.assertEqual(res_ok.verdict, "confirmed")

        bad_pages = normalize_document_pages(
            ["arXiv:2409.99999v1 [cs.CV] 1 Sep 2024\nUnrelated Computer Vision Paper\nOther Person\nAbstract"]
        ).pages
        res_bad = verify_document_identity(work=work, pages=bad_pages)
        self.assertEqual(res_bad.verdict, "mismatch")

        # HAL cover-page Unicode angle brackets around DOI must match, never trigger doi_conflict
        hal_work = Work(
            work_id="W101",
            source_ids={"doi": "10.1016/j.csl.2009.04.001"},
            title="The Hidden Information State model: A practical framework for POMDP-based spoken dialogue management",
            authors=["S.J. Young", "Alex Lin"],
            year=2009,
            role="target",
        )
        hal_pages = normalize_document_pages(
            [
                "HAL Id: hal-00598186\n"
                "The Hidden Information State model: A practical framework for POMDP-based spoken dialogue management\n"
                "S.J. Young, Alex Lin\n"
                "DOI: ⟨10.1016/j.csl.2009.04.001⟩\n"
            ]
        ).pages
        res_hal = verify_document_identity(work=hal_work, pages=hal_pages)
        self.assertEqual(res_hal.verdict, "confirmed")
        self.assertEqual(res_hal.embedded_doi, "10.1016/j.csl.2009.04.001")

    def test_ingest_pdf_freezes_version_and_dual_doc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "paper.pdf"
            doc = pymupdf.open()
            p1 = doc.new_page()
            p1.insert_text(
                (50, 70),
                "arXiv:2502.04321v1 [cs.CL] 14 Feb 2025\n"
                "Structured Query Synthesis with Graph Encoders\n"
                "Alice Zhang, David Miller\nAbstract\nWe evaluate prior methods.",
            )
            doc.save(str(pdf_path))
            doc.close()

            work = Work(
                work_id="W200",
                title="Structured Query Synthesis with Graph Encoders",
                authors=["Alice Zhang", "David Miller"],
                year=2025,
                role="citing",
            )
            ver, snap, pdoc, id_res = ingest_pdf_with_strict_identity(
                pdf_path, work=work, source_url="https://arxiv.org/pdf/2502.04321v1.pdf"
            )
            self.assertEqual(id_res.verdict, "confirmed")
            self.assertEqual(ver.version_id, "arXiv:2502.04321v1")
            self.assertEqual(ver.date_range.date_from, "2025-02-14")
            self.assertTrue(snap.can_support_substantive_claim)
            self.assertIsNotNone(pdoc)
            assert pdoc is not None
            self.assertEqual(pdoc.version_id, ver.version_id)

    def test_scholar_adapter_rejects_swapped_context_args(self) -> None:
        adapter = ScholarMaterialAdapter(mode="shared")
        adapter._known_targets.add("W4412945617")
        with self.assertRaises(ParameterOrderError):
            adapter.get_citation_contexts("W4412945617", "W9999999999")


if __name__ == "__main__":
    unittest.main()
