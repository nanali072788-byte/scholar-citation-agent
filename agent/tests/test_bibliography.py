"""Domain tests for `agent/bibliography.py` (binding, leading zeros, 2024a/2024b conflicts, anchors)."""
from __future__ import annotations

import unittest

from agent.audit_norm import normalize_document_pages
from agent.bibliography import bind_target_reference, find_target_anchor_windows
from agent.contracts import Work
from agent.parser import ParagraphUnit, ParsedPage, ParsedPaperDocument


def _fake_doc(pages_md: list[str], raw_refs: list[tuple[int, str]]) -> ParsedPaperDocument:
    norm = normalize_document_pages(pages_md)
    parsed_pages = [
        ParsedPage(page_num=i + 1, markdown=md, token_count=len(md.split()), is_references_page=(i + 1 == len(pages_md)))
        for i, md in enumerate(pages_md)
    ]
    paras = [
        ParagraphUnit(paragraph_id=f"P_p{i+1}_1", page=i + 1, section="Body", text=md)
        for i, md in enumerate(pages_md[:-1])
    ]
    return ParsedPaperDocument(
        work_id="W2",
        version_id="v1",
        content_sha256="a" * 64,
        parse_mode="pymupdf4llm_layout",
        page_count=len(pages_md),
        pages=parsed_pages,
        references_pages=[len(pages_md)],
        raw_reference_items=raw_refs,
        paragraphs=paras,
        body_markdown="\n\n".join(pages_md[:-1]),
        body_tokens=100,
        total_tokens=120,
        audit_pages=norm,
    )


class TestBibliography(unittest.TestCase):
    def test_author_year_same_base_year_conflict_and_et_al_anchor(self) -> None:
        target = Work(
            work_id="W1",
            source_ids={"doi": "10.48550/arxiv.2410.99999"},
            title="SynthFlow: Fluent Neural Generation via Flow Matching",
            authors=["Yushen Chen", "Jane Doe"],
            year=2024,
            role="target",
        )
        doc = _fake_doc(
            pages_md=[
                "Prior work (Chen et al., 2024a) focused on ASR, whereas SynthFlow (Chen et al., 2024b) handles TTS.",
                "References\n- Chen et al. 2024a. Unrelated ASR Model.\n- Chen et al. 2024b. SynthFlow: Fluent Neural Generation via Flow Matching. arXiv:2410.99999.",
            ],
            raw_refs=[
                (2, "Yushen Chen and A. Other. 2024a. Unrelated ASR Model."),
                (2, "Yushen Chen and Jane Doe. 2024b. SynthFlow: Fluent Neural Generation via Flow Matching. arXiv:2410.99999."),
            ],
        )
        res = bind_target_reference(doc, target)
        self.assertEqual(res.status, "bound")
        self.assertEqual(len(res.matched_refs), 1)
        self.assertEqual(res.matched_refs[0].year_label, "2024b")
        self.assertEqual(len(res.conflict_refs), 1)
        self.assertEqual(res.conflict_refs[0].year_label, "2024a")
        self.assertIn("2024b", " ".join(res.target_markers))
        self.assertIn("2024a", " ".join(res.conflict_markers))

        windows = find_target_anchor_windows(doc, res, target, aliases=["SynthFlow"])
        self.assertTrue(len(windows) >= 1)
        self.assertEqual(windows[0]["page_start"], 1)

    def test_no_4char_surname_prefix_false_collision(self) -> None:
        target = Work(
            work_id="W1",
            title="Graph Parser Model",
            authors=["Alice Zhang"],
            year=2021,
            role="target",
        )
        doc = _fake_doc(
            pages_md=[
                "Body citing [01].",
                "References\n[01] Alice Zhang. 2021. Graph Parser Model.\n[02] Bob Zhao. 2021. Totally Different Paper.",
            ],
            raw_refs=[
                (2, "[01] Alice Zhang. 2021. Graph Parser Model."),
                (2, "[02] Bob Zhao. 2021. Totally Different Paper."),
            ],
        )
        res = bind_target_reference(doc, target)
        self.assertEqual(res.status, "bound")
        self.assertEqual(res.matched_refs[0].ref_number, "1")  # leading zero normalized
        self.assertEqual(res.conflict_refs, [])  # Zhao must NOT collide with Zhang


if __name__ == "__main__":
    unittest.main()
