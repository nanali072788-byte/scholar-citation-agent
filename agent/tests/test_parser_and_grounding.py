"""Domain tests for `agent/audit_norm.py`, `agent/parser.py`, and `agent/grounding.py`."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pymupdf

from agent.audit_norm import NORMALIZER_VERSION, normalize_document_pages, parse_pdf_audit_pages
from agent.grounding import ground_quote
from agent.parser import (
    ParagraphSearchIndex,
    extract_version_and_date,
    parse_pdf_document,
    render_visual_region,
)


def _create_sample_pdf(path: Path) -> None:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 70),
        "arXiv:2505.01234v1 [cs.CL] 12 May 2025\n"
        "Synthetic Benchmark Paper on Neural Alignment\n"
        "Alice Smith, Bob Jones\n"
        "Abstract\n"
        "We adopt AlphaNet [1], a state-of-the-art model, and extend its cross-attention module.\n"
        "We also evaluate tightkerningtext without spaces cleanly.\n",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (50, 70),
        "References\n"
        "[1] Jane Doe and John Roe. 2024. AlphaNet: Fast Neural Synthesis. In Proc. ACL.\n",
    )
    doc.save(str(path))
    doc.close()


class TestParserAndGrounding(unittest.TestCase):
    def test_norm_v2_and_grounder_exact_and_fuzzy_pinning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "sample.pdf"
            _create_sample_pdf(pdf_path)

            doc = parse_pdf_document(pdf_path, work_id="W999", version_id="arXiv:2505.01234v1")
            self.assertEqual(doc.page_count, 2)
            self.assertEqual(doc.audit_pages.normalizer_version, NORMALIZER_VERSION)

            # Ground verbatim Markdown quote -> exact norm-v2 slice
            sl = ground_quote(
                "We adopt AlphaNet [1], a state-of-the-art model, and extend its cross-attention module.",
                doc.audit_pages,
                page_hint=1,
            )
            self.assertIsNotNone(sl)
            assert sl is not None
            pg = doc.audit_pages.pages[sl.page - 1]
            self.assertEqual(pg.normalized_page_text[sl.char_start : sl.char_end], sl.exact_quote)
            self.assertEqual(pg.text_sha256, sl.page_text_sha256)

            # Tight-kerning tolerant grounding
            sl_tight = ground_quote("evaluate tight kerning text without spaces", doc.audit_pages, page_hint=1)
            self.assertIsNotNone(sl_tight)

            # AuditPageIndex parity
            audit_idx = parse_pdf_audit_pages(pdf_path, work_id="W999", version_id="arXiv:2505.01234v1")
            self.assertEqual(audit_idx.pages[0].text_sha256, pg.text_sha256)

            # Visual region deterministic PNG & SHA-256
            png1, loc1 = render_visual_region(pdf_path, page=1, bbox=[40, 40, 400, 200], dpi=150)
            png2, loc2 = render_visual_region(pdf_path, page=1, bbox=[40, 40, 400, 200], dpi=150)
            self.assertTrue(png1.startswith(b"\x89PNG"))
            self.assertEqual(loc1.region_sha256, loc2.region_sha256)

            # Paragraph BM25 search with hyphenated term
            idx = ParagraphSearchIndex(doc)
            hits = idx.search(["cross-attention", "AlphaNet"], top_k=3)
            self.assertTrue(any(h["page"] == 1 for h in hits))

    def test_extract_version_and_date_returns_valid_date_basis(self) -> None:
        label, stage, dr = extract_version_and_date("arXiv:2505.01234v2 [cs.SD] 15 May 2025\nTitle")
        self.assertEqual(label, "arXiv:2505.01234v2")
        self.assertEqual(stage, "preprint")
        self.assertEqual(dr.date_from, "2025-05-15")
        self.assertEqual(dr.date_basis, "submission_history")

        label2, stage2, dr2 = extract_version_and_date(
            "Proceedings of ACL, July 27 - August 1, 2025"
        )
        self.assertEqual(stage2, "published")
        self.assertEqual(dr2.date_basis, "proceedings_month")
        self.assertEqual(dr2.date_from, "2025-07-27")
        self.assertEqual(dr2.date_to, "2025-08-01")

        # Fallback year produces year_bound
        label3, stage3, dr3 = extract_version_and_date("Plain paper text", fallback_year=2023)
        self.assertEqual(dr3.date_basis, "year_bound")
        self.assertEqual(dr3.date_from, "2023-01-01")

        # Rotated vertical arXiv margin stamp near the end of a long page 1 (>4000 chars)
        long_p1 = ("Abstract body text. " * 250) + "\narXiv:2506.02863v2  [eess.AS]  26 Sep 2025"
        label4, stage4, dr4 = extract_version_and_date(long_p1)
        self.assertEqual(label4, "arXiv:2506.02863v2")
        self.assertEqual(stage4, "preprint")
        self.assertEqual(dr4.date_from, "2025-09-26")
        self.assertEqual(dr4.date_basis, "submission_history")

    def test_cross_page_in_references_state_preserved(self) -> None:
        norm = normalize_document_pages(
            [
                "Introduction\nMain body text.\nReferences\n[1] First Ref. 2020.",
                "[2] Second Ref on next page. 2021.",
            ]
        )
        self.assertTrue(norm.final_state.in_references)
        self.assertEqual(len(norm.pages), 2)


if __name__ == "__main__":
    unittest.main()
