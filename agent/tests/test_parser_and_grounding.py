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
    ParsedPage,
    _extract_reference_items_from_pages,
    _is_appendix_heading,
    count_tokens,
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

    def test_single_letter_appendix_heading_and_full_page_search_decoupled_from_paragraphs(self) -> None:
        # 1. Single-letter appendix headings match Markdown/bold headings, never bibliography entries
        self.assertTrue(_is_appendix_heading("## **A Relation Detail**"))
        self.assertTrue(_is_appendix_heading("## **B Multi-granularity type aware pooling**"))
        self.assertTrue(_is_appendix_heading("**A. Experimental Setup**"))
        self.assertFalse(_is_appendix_heading("- A. Smith, B. Jones. 2020. Neural Parsing."))
        self.assertFalse(_is_appendix_heading("**A. Smith, 2021**"))
        self.assertFalse(_is_appendix_heading("## **A. Smith et al. (2020)**"))

        # Mixed page (trailing ref + Appendix A/B) transitions back to body without swallowing appendix pages
        pages = [
            ParsedPage(page_num=1, markdown="# Intro\nMain paper body.", token_count=10),
            ParsedPage(
                page_num=2,
                markdown="## **References**\n\n- Jane Doe. 2024. AlphaNet. ACL.\n\n- Bob Lee. 2023. BetaNet. EMNLP.",
                token_count=20,
            ),
            ParsedPage(
                page_num=3,
                markdown="- Carol Wu. 2022. GammaNet. NeurIPS.\n\n## **A Relation Detail**\n\nAppendix A prose.\n\n## **B Pooling**\n\nInspired by AlphaNet (Doe, 2024).",
                token_count=25,
            ),
            ParsedPage(
                page_num=4,
                markdown="Table 7: Checklist of relations in appendix.",
                token_count=10,
            ),
        ]
        ref_pages, ref_items, body_md = _extract_reference_items_from_pages(pages)
        self.assertEqual(ref_pages, [2, 3])
        self.assertEqual(len(ref_items), 3)
        self.assertIn("Inspired by AlphaNet (Doe, 2024).", body_md)
        self.assertIn("--- Page 4 ---", body_md)
        self.assertFalse(pages[3].is_references_page)

        # 2. ParagraphSearchIndex(include_all_pages=True) searches omitted/reference pages without mutating doc.paragraphs
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "appendix_search.pdf"
            pdoc = pymupdf.open()
            p1 = pdoc.new_page()
            p1.insert_text((50, 70), "Intro\nMain text discussing generic neural graphs.\n")
            p2 = pdoc.new_page()
            p2.insert_text(
                (50, 70),
                "References\n[1] Jane Doe. 2024. AlphaNet.\nHidden appendix note: UniqueAppendixToken inspired by AlphaNet.\n",
            )
            pdoc.save(str(pdf_path))
            pdoc.close()

            doc = parse_pdf_document(pdf_path, work_id="W900", version_id="v1")
            # Default doc.paragraphs stays strictly body-only (page 2 is a references page)
            self.assertTrue(all(p.page == 1 for p in doc.paragraphs))
            body_idx = ParagraphSearchIndex(doc)
            self.assertEqual(body_idx.search(["UniqueAppendixToken"], top_k=5), [])

            # include_all_pages=True lazily indexes page 2 and tags source cleanly without mutating doc.paragraphs
            full_idx = ParagraphSearchIndex(doc, include_all_pages=True)
            hits = full_idx.search(["UniqueAppendixToken"], top_k=5)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["page"], 2)
            self.assertEqual(hits[0]["source"], "references_or_post_ref_page")
            self.assertTrue(all(p.page == 1 for p in doc.paragraphs))

    def test_tiktoken_lazy_init_and_offline_cache_miss_fallback(self) -> None:
        import os
        import subprocess
        import sys

        # Subprocess with AGENT_OFFLINE_ONLY=1 and poisoned tiktoken.get_encoding verifies:
        # (a) importing agent.parser, agent.audit, and running offline replay/audit-snapshot NEVER touches tiktoken;
        # (b) count_tokens falls back deterministically under explicit AGENT_OFFLINE_ONLY=1 when cache is absent.
        code = (
            "import os, pathlib, sys, types\n"
            "calls = []\n"
            "fake_tt = types.ModuleType('tiktoken')\n"
            "def _fail(name):\n"
            "    calls.append(name)\n"
            "    raise RuntimeError('no_tiktoken_cache_offline')\n"
            "fake_tt.get_encoding = _fail\n"
            "sys.modules['tiktoken'] = fake_tt\n"
            "import agent.parser as ap\n"
            "import agent.audit as aa\n"
            "from agent.__main__ import main as cli_main\n"
            "assert calls == [], f'eager tiktoken init detected: {calls}'\n"
            "snap = pathlib.Path('outputs/sjtu_yukai_20261216_f9_final/agent/snap_20261216T131851Z')\n"
            "if snap.is_dir():\n"
            "    rc1 = cli_main(['replay', '--study', 'sjtu_yukai_20261216_f9_final', '--snapshot', 'snap_20261216T131851Z', '--offline'])\n"
            "    assert rc1 == 0, f'replay failed: {rc1}'\n"
            "    rc2 = cli_main(['audit-snapshot', '--study', 'sjtu_yukai_20261216_f9_final', '--snapshot', 'snap_20261216T131851Z'])\n"
            "    assert rc2 == 0, f'audit-snapshot failed: {rc2}'\n"
            "    assert calls == [], f'replay/audit-snapshot unexpectedly touched tiktoken: {calls}'\n"
            "n1 = ap.count_tokens('hello world test string')\n"
            "n2 = ap.count_tokens('second call should reuse cached offline fallback')\n"
            "assert n1 > 0 and n2 > 0 and calls == ['cl100k_base'], f'unexpected fallback probe count: n1={n1}, n2={n2}, calls={calls}'\n"
            "print('OFFLINE_LAZY_TIKTOKEN_OK')\n"
        )
        env = dict(os.environ)
        env["AGENT_OFFLINE_ONLY"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("OFFLINE_LAZY_TIKTOKEN_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
