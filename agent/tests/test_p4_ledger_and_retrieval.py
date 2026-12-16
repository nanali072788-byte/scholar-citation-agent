"""P4 tests: Three-state MaterialLedger, calibrated token estimator, zero-double-delivery, BM25, and Level B/C layout."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from backend.storage import CACHE, ROOT

from agent.audit import index_pdf_cache_by_sha256
from agent.biblio import ReadingFindingsState
from agent.context import (
    MaterialLedger,
    ReadingContextBudget,
    ReadingTaskSpec,
    assemble_context,
    estimate_serialized_tokens,
)
from agent.reading import index_raw_pages, read
from agent.retrieval import (
    CalibratedTokenEstimator,
    DocumentSearchIndex,
    extract_level_b_layout_overlay,
    paginate_sentences_with_token_budget,
    render_pdf_visual_region,
)
from agent.schemas import ReadPassagesAction, Work
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


class P4LedgerAndRetrievalTests(unittest.TestCase):
    def test_three_state_material_ledger_observed_visible_pinned(self) -> None:
        ledger = MaterialLedger(version_id="v1")
        ledger.record_delivered(["S_p4_001", "S_p4_010"], pin=True)
        ledger.record_delivered(["S_p8_001", "S_p8_002", "S_p9_001"], pin=False)

        self.assertFalse(ledger.needs_verbatim_reload("S_p4_001"))
        self.assertFalse(ledger.needs_verbatim_reload("S_p8_001"))

        # Compact visible history keeping only recent S_p9_001 + pinned items
        evicted = ledger.compact_visible(keep_recent_ids=["S_p9_001"])
        self.assertEqual(evicted, ["S_p8_001", "S_p8_002"])
        # Pinned items remain visible!
        self.assertFalse(ledger.needs_verbatim_reload("S_p4_001"))
        self.assertFalse(ledger.needs_verbatim_reload("S_p4_010"))
        # Evicted items are still in observed, NOT in visible -> MUST trigger reload!
        self.assertIn("S_p8_001", ledger.observed_material_ids)
        self.assertTrue(ledger.needs_verbatim_reload("S_p8_001"))
        self.assertEqual(ledger.evicted_cited_ids(["S_p4_001", "S_p8_001"]), ["S_p8_001"])

    def test_calibrated_token_estimator_and_zero_double_delivery(self) -> None:
        est = CalibratedTokenEstimator(initial_scale=1.0)
        raw = est.estimate({"hello": "world" * 20})
        est.calibrate_from_usage(raw, int(raw * 1.25))
        self.assertGreater(est.scale, 1.0)
        self.assertEqual(est.observations, 1)

        # Build a 40-page synthetic monograph (simulating W4399631598)
        pages = [
            f"Section {p} Dialogue Systems\n"
            + " ".join(
                f"Sentence {i} on page {p} discusses user simulation and evaluation benchmarks in detail."
                for i in range(1, 20)
            )
            for p in range(1, 41)
        ]
        doc = index_raw_pages(pages, version_id="book:v1", work_id="W4399631598")

        # Calling read_passages across 15 pages MUST be dual-capped (<=30 sentences & <=4500 tokens)
        res = read(
            ReadPassagesAction(version_id="book:v1", pages=list(range(1, 16)), include_adjacent=False),
            doc,
        )
        self.assertEqual(res.status, "ok")
        self.assertLessEqual(len(res.payload["sentences"]), 30)
        self.assertTrue(res.payload["has_more"])
        self.assertGreater(res.payload["remaining_sentence_count"], 100)

        # assemble_context MUST deduplicate latest_tool_result vs read_passages
        findings = ReadingFindingsState(
            read_sentence_ids=[s["sentence_id"] for s in res.payload["sentences"]],
            latest_action_result=res.model_dump(),
        )
        task = ReadingTaskSpec(
            edge_id="edge:W2115101920<-W4399631598",
            target_work=Work(work_id="W2115101920", title="The Hidden Information State model", role="target"),
        )
        asm = assemble_context(
            task,
            doc,
            findings,
            ReadingContextBudget(short_doc_char_threshold=1000, max_full_delivery_tokens=16000),
        )
        # latest_tool_result must NOT carry a second full copy of `sentences`
        self.assertNotIn("sentences", asm.payload["latest_tool_result"]["payload"])
        self.assertIn(
            "sentence_ids_delivered_in_read_passages",
            asm.payload["latest_tool_result"]["payload"],
        )
        self.assertLess(asm.estimated_serialized_tokens, 20000)

    def test_bm25_section_aware_search_and_token_pagination(self) -> None:
        pages = [
            "1 Introduction\nFlow matching models improve speech synthesis quality.\n",
            "3.3 Data Collection\nWe include synthetic speech from open-source TTS systems (Chen et al., 2024).\nFigure 1: Data collection pipeline using F5-TTS and MaskGCT for synthetic speech.\n",
            "6 Limitations\nF5-TTS exhibits slower inference latency compared to autoregressive codecs.\n",
        ]
        doc = index_raw_pages(pages, version_id="p4:v1", work_id="W7166804802")
        idx = DocumentSearchIndex(doc)
        res = idx.search(["F5-TTS", "limitations"], max_items=10, max_return_tokens=2000)
        self.assertGreaterEqual(res.total_hits, 2)
        self.assertTrue(any(h.exact_match for h in res.hits))

        # Dual token + item pagination on sentences
        pg = paginate_sentences_with_token_budget(
            doc.sentences,
            max_items=2,
            max_return_tokens=120,
            visible_ids={doc.sentences[0].sentence_id},
        )
        self.assertIn("ALREADY_VISIBLE_IN_CURRENT_CONTEXT", pg["sentences"][0]["text"])
        self.assertTrue(pg["has_more"])

    def test_level_b_pymupdf_overlay_and_level_c_visual_region_on_real_pdf(self) -> None:
        t8_ev = json.loads(
            (
                ROOT
                / "outputs"
                / "sjtu_yukai_20261216_t8"
                / "agent"
                / "snap_20261216T060759Z"
                / "evidence.json"
            ).read_text(encoding="utf-8")
        )
        sha_idx = index_pdf_cache_by_sha256(CACHE)
        pdf_path: Path | None = None
        for ev in t8_ev["evidence"]:
            if ev.get("work_id") == "W7166804802" and ev.get("content_sha256") in sha_idx:
                pdf_path = sha_idx[ev["content_sha256"]]
                break
        self.assertIsNotNone(pdf_path)
        assert pdf_path is not None

        overlay = extract_level_b_layout_overlay(pdf_path)
        self.assertGreater(overlay.page_count, 5)
        self.assertGreater(len(overlay.captions), 0)

        png_bytes, vis_loc = render_pdf_visual_region(
            pdf_path,
            page=4,
            bbox=[30.0, 30.0, 560.0, 340.0],
            dpi=150,
            associated_caption="Figure 1: SpeechEval data collection pipeline",
        )
        self.assertTrue(png_bytes.startswith(b"\x89PNG"))
        self.assertEqual(vis_loc.kind, "pdf_visual_region")
        self.assertEqual(vis_loc.page, 4)
        self.assertEqual(len(vis_loc.region_sha256 or ""), 64)


if __name__ == "__main__":
    unittest.main()
