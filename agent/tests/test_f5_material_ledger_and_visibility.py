"""F5 tests: Granular MaterialLedger, 240-char table preview -> full read, zero verbatim duplication, and vision metadata."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from backend.storage import CACHE, ROOT

from agent.audit import index_pdf_cache_by_sha256, verify_pdf_visual_region_against_file
from agent.biblio import ReadingFindingsState
from agent.context import (
    MaterialLedger,
    ReadingContextBudget,
    ReadingTaskSpec,
    assemble_context,
)
from agent.gateway import OpenAICompatibleGateway
from agent.publication import PublicationPolicy, evaluate
from agent.reading import index_raw_pages, read
from agent.retrieval import LayoutBlockOverlay, LevelBLayoutOverlay
from agent.review import investigate_edge
from agent.schemas import (
    CitationEdge,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    ReadPassagesAction,
    Work,
    WorkVersion,
)
from agent.sources import load_study_input
from agent.store import StudyStore
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


class _FakeOpenAIClient:
    def __init__(self, responses: list[dict[str, Any]], vision_text: str = "F5-TTS box feeds Synthetic Audio Pool") -> None:
        self._responses = list(responses)
        self._vision_text = vision_text
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Completions:
            async def create(self, **kwargs: Any) -> dict[str, Any]:
                outer.calls.append(kwargs)
                msgs = kwargs.get("messages") or []
                is_vision = any(isinstance(m.get("content"), list) for m in msgs if isinstance(m, dict))
                if is_vision:
                    txt = outer._vision_text
                else:
                    if not outer._responses:
                        raise AssertionError("Unexpected extra LLM call in _FakeOpenAIClient")
                    txt = json.dumps(outer._responses.pop(0), ensure_ascii=False)
                return {
                    "id": f"chatcmpl_f5_{len(outer.calls)}",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": txt},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 70, "total_tokens": 220},
                }

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


class F5MaterialLedgerAndVisibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_table_240_char_preview_bounces_until_full_read_passages_then_publishes_and_retracts(self) -> None:
        pages = [
            "1 Introduction\nSee Table 1 for zero-shot TTS benchmark results.\n",
            "References\n[1] Y. Chen and K. Yu, F5-TTS: Flow matching speech synthesis, 2024.\n",
        ]
        doc = index_raw_pages(pages, version_id="v_tbl_e2e", work_id="W_TBL_E2E")
        doc.content_sha256 = "c" * 64
        long_table_text = (
            "Model | Dataset | WER | Notes ; "
            + ("BaselineSystem | LibriTTS | 3.50 | standard ; " * 8)
            + "F5-TTS [1] | Emilia 100k | 2.25 | Hidden row beyond 240-char preview"
        )
        self.assertGreater(len(long_table_text), 280)
        overlay = LevelBLayoutOverlay(
            pdf_sha256="c" * 64,
            page_count=2,
            tables=[
                LayoutBlockOverlay(
                    block_id="LVB_TBL_p1_0",
                    page=1,
                    kind="table",
                    bbox=[15.0, 40.0, 520.0, 260.0],
                    text=long_table_text,
                )
            ],
            figure_regions=[
                LayoutBlockOverlay(
                    block_id="LVB_FIG_p1_0",
                    page=1,
                    kind="figure_region",
                    bbox=[20.0, 300.0, 400.0, 480.0],
                    text="Figure image region on page 1",
                )
            ],
        )

        target = Work(work_id="W_TGT", title="F5-TTS", authors=["Yushen Chen", "Kai Yu"], year=2024, role="target")
        citing = Work(work_id="W_TBL_E2E", title="Table Paper", authors=["Bob"], year=2025, role="citing")
        contrib = Contribution(contribution_id="c:f5", work_id="W_TGT", name="F5-TTS", aliases=["F5-TTS"])
        ver = WorkVersion(
            version_id="v_tbl_e2e",
            work_id="W_TBL_E2E",
            date_range=DateRange(date_from="2025-02-01", date_to="2025-02-01", date_basis="exact_day"),
            publication_stage="published",
        )
        target_evs = [
            Evidence(
                evidence_id="ev:tgt:c",
                kind="work_contribution",
                work_id="W_TGT",
                locator=EvidenceLocator(kind="metadata_record", note="c"),
                quote="F5-TTS",
            ),
            Evidence(
                evidence_id="ev:tgt:d",
                kind="date",
                work_id="W_TGT",
                locator=EvidenceLocator(kind="metadata_record", note="d"),
                quote="2024",
            ),
        ]
        edge = CitationEdge(
            edge_id="edge:W_TGT<-W_TBL_E2E",
            target_work_id="W_TGT",
            citing_work_id="W_TBL_E2E",
            version_ids=["v_tbl_e2e"],
            access="fulltext_pdf",
            chronology="strict_post_publication",
        )

        responses = [
            # Round 1: Model prematurely cites `LVB_TBL_p1_0` while only 240-char preview was delivered -> bounces NEEDS_EVIDENCE!
            {
                "call": {
                    "action": "submit",
                    "version_id": "v_tbl_e2e",
                    "proposals": [
                        {
                            "subject": "Table 1",
                            "text": "表1对比了F5-TTS在Emilia 100k训练下的WER为2.25。",
                            "sentence_ids": ["LVB_TBL_p1_0"],
                            "reference_entry_ids": ["REF_1"],
                            "semantics": {
                                "object": "F5-TTS model",
                                "operation": "compare",
                                "purpose": "experimental_baseline",
                                "modification": "none",
                                "evaluation": None,
                                "scope": "Table 1 WER comparison",
                                "evidence_ids": ["LVB_TBL_p1_0"],
                                "limiting_evidence_ids": [],
                            },
                        }
                    ],
                },
                "observed_ids": ["LVB_TBL_p1_0"],
                "gap": "",
                "reason": "Cite table preview prematurely",
            },
            # Round 2: Model calls `read_passages` with `passage_ids=["LVB_TBL_p1_0"]` to inspect full table text!
            {
                "call": {
                    "action": "read_passages",
                    "version_id": "v_tbl_e2e",
                    "passage_ids": ["LVB_TBL_p1_0"],
                    "pages": [],
                    "include_adjacent": False,
                },
                "observed_ids": [],
                "gap": "Inspect full table beyond 240-char preview",
                "reason": "Fulfill preview_only_material_requires_full_read",
            },
            # Round 3: Now full table text is in wire payload (`full_read_tables`), submit succeeds!
            {
                "call": {
                    "action": "submit",
                    "version_id": "v_tbl_e2e",
                    "proposals": [
                        {
                            "subject": "Table 1",
                            "text": "表1对比了F5-TTS在Emilia 100k训练下的WER指标（2.25）。",
                            "sentence_ids": ["LVB_TBL_p1_0"],
                            "reference_entry_ids": ["REF_1"],
                            "semantics": {
                                "object": "F5-TTS model",
                                "operation": "compare",
                                "purpose": "experimental_baseline",
                                "modification": "none",
                                "evaluation": None,
                                "scope": "Table 1 WER benchmark comparison",
                                "evidence_ids": ["LVB_TBL_p1_0"],
                                "limiting_evidence_ids": [],
                            },
                        }
                    ],
                },
                "observed_ids": ["LVB_TBL_p1_0"],
                "gap": "",
                "reason": "Submit after full table read",
            },
            # L4 verifies `SUPPORTED` against `tables_verbatim`
            {
                "verdict": "SUPPORTED",
                "counterexample": None,
                "strongest_alternative_reading": None,
                "reason": "Full Table 1 row explicitly shows F5-TTS [1] | Emilia 100k | 2.25.",
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            contract = load_study_input()
            store = StudyStore(Path(tmp) / "f5_tbl.sqlite3")
            store.init_or_load_study("f5_tbl_study", contract)
            client = _FakeOpenAIClient(responses)
            gw = OpenAICompatibleGateway(
                contract.model,
                store,
                client=client,  # type: ignore[arg-type]
                retry_backoff_seconds=0.0,
            )
            outcome = await investigate_edge(
                study_id="f5_tbl_study",
                edge=edge,
                target_work=target,
                citing_work=citing,
                contributions=[contrib],
                target_evidences=target_evs,
                registered_docs={"v_tbl_e2e": doc},
                registered_versions={"v_tbl_e2e": ver},
                gateway=gw,
                store=store,
                precomputed_layout_overlays_by_version={"v_tbl_e2e": overlay},
            )
            self.assertEqual(len(client.calls), 4)
            assert outcome.material_ledger is not None
            self.assertEqual(outcome.material_ledger.get_visible_granularity("LVB_TBL_p1_0"), "full")
            self.assertEqual(outcome.material_ledger.get_visible_granularity("LVB_FIG_p1_0"), "metadata_only")
            self.assertNotIn("LVB_FIG_p1_0", outcome.material_ledger.visible_material_ids)

            pub_claims = [c for c in outcome.claims if c.status == "published"]
            self.assertEqual(len(pub_claims), 1)
            tbl_evs = [e for e in outcome.evidence if e.kind == "table"]
            self.assertEqual(len(tbl_evs), 1)

            # Retracting the table evidence withdraws the published claim!
            retracted = evaluate(
                outcome.claims,
                outcome.evidence,
                PublicationPolicy(enforce_semantics_projection_consistency=True, require_authoritative_semantics=True),
                removed_evidence_ids=[tbl_evs[0].evidence_id],
                edges=[outcome.edge],
                versions=[ver],
            )
            self.assertEqual(retracted.published_claim_ids, [])

    def test_zero_duplicate_verbatim_text_within_single_request_and_evicted_reread_restores_full_text(self) -> None:
        unique_quote = "UNIQUE_VERBATIM_ANCHOR_SENTENCE_about_F5_TTS_flow_matching_pipeline [1]."
        pages = [
            f"1 Introduction\n{unique_quote}\n"
            + ("Filler sentence in section 1 discussing general background speech synthesis. " * 30),
            "2 Method\nAnother detailed paragraph on acoustic modeling. " * 30,
            "References\n[1] Y. Chen and K. Yu, F5-TTS: Flow matching speech synthesis, 2024.\n",
        ]
        doc = index_raw_pages(pages, version_id="v_dedup_ctx", work_id="W_DEDUP_CTX")
        anchor_sid = doc.sentences[0].sentence_id
        task = ReadingTaskSpec(
            edge_id="edge:W_T<-W_DEDUP_CTX",
            target_work=Work(work_id="W_T", title="F5-TTS", authors=["Yushen Chen", "Kai Yu"], year=2024, role="target"),
            contributions=[Contribution(contribution_id="c1", work_id="W_T", name="F5-TTS", aliases=["F5-TTS"])],
        )

        # Put `anchor_sid` simultaneously into `supporting_sentence_ids`, `limiting_sentence_ids`,
        # `read_sentence_ids`, `explicit_anchor_previews`, AND `latest_action_result`!
        rr = read(ReadPassagesAction(version_id="v_dedup_ctx", passage_ids=[anchor_sid], include_adjacent=False), doc)
        findings = ReadingFindingsState(
            version_id="v_dedup_ctx",
            supporting_sentence_ids=[anchor_sid],
            limiting_sentence_ids=[anchor_sid],
            read_sentence_ids=[anchor_sid],
            latest_action_result=rr.model_dump(),
        )

        # 1. Long-document structured mode: `unique_quote` must appear AT MOST ONCE in serialized JSON!
        asm_long = assemble_context(
            task,
            doc,
            findings,
            ReadingContextBudget(short_doc_char_threshold=100, max_full_delivery_tokens=16000),
        )
        wire_long = json.dumps(asm_long.payload, ensure_ascii=False)
        self.assertEqual(wire_long.count(unique_quote), 1)

        # 2. Short-document full mode: `unique_quote` must ALSO appear AT MOST ONCE in serialized JSON!
        asm_short = assemble_context(
            task,
            doc,
            findings,
            ReadingContextBudget(short_doc_char_threshold=999999, max_full_delivery_tokens=32000),
        )
        wire_short = json.dumps(asm_short.payload, ensure_ascii=False)
        self.assertEqual(wire_short.count(unique_quote), 1)

        # 3. Evicted historical sentence re-read via `read()` always restores full verbatim text (never ALREADY_IN_CONTEXT)
        ledger = MaterialLedger(version_id="v_dedup_ctx")
        ledger.record_delivered([anchor_sid], pin=False)
        ledger.compact_visible(keep_recent_ids=[])
        self.assertTrue(ledger.needs_verbatim_reload(anchor_sid))
        reread_res = read(
            ReadPassagesAction(version_id="v_dedup_ctx", passage_ids=[anchor_sid], include_adjacent=False),
            doc,
        )
        self.assertEqual(reread_res.payload["sentences"][0]["text"], doc.sentences[0].text)

    async def test_visual_evidence_records_pymupdf_renderer_version_caption_relation_and_verifies(self) -> None:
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
        pdf_sha: str | None = None
        for ev in t8_ev["evidence"]:
            if ev.get("work_id") == "W7166804802" and ev.get("content_sha256") in sha_idx:
                pdf_sha = ev["content_sha256"]
                pdf_path = sha_idx[pdf_sha]
                break
        self.assertIsNotNone(pdf_path)
        assert pdf_path is not None and pdf_sha is not None

        pages = [
            "3.3 Data Collection\nFigure 1: SpeechEval synthetic data generation overview.\n"
            "We include synthetic speech from open-source systems [1].\n",
            "References\n[1] Y. Chen and K. Yu, F5-TTS, 2024.\n",
        ]
        doc = index_raw_pages(pages, version_id="v_vis_meta", work_id="W7166804802")
        doc.content_sha256 = pdf_sha
        s_body = doc.sentences[0]

        target = Work(work_id="W_TGT", title="F5-TTS", authors=["Yushen Chen", "Kai Yu"], year=2024, role="target")
        citing = Work(work_id="W7166804802", title="SpeechEval", authors=["Author A"], year=2026, role="citing")
        contrib = Contribution(contribution_id="c:f5", work_id="W_TGT", name="F5-TTS", aliases=["F5-TTS"])
        ver = WorkVersion(
            version_id="v_vis_meta",
            work_id="W7166804802",
            date_range=DateRange(date_from="2026-01-01", date_to="2026-01-01", date_basis="exact_day"),
            publication_stage="published",
        )
        target_evs = [
            Evidence(
                evidence_id="ev:tgt:c",
                kind="work_contribution",
                work_id="W_TGT",
                locator=EvidenceLocator(kind="metadata_record", note="c"),
                quote="F5-TTS",
            ),
            Evidence(
                evidence_id="ev:tgt:d",
                kind="date",
                work_id="W_TGT",
                locator=EvidenceLocator(kind="metadata_record", note="d"),
                quote="2024",
            ),
        ]
        edge = CitationEdge(
            edge_id="edge:W_TGT<-W7166804802",
            target_work_id="W_TGT",
            citing_work_id="W7166804802",
            version_ids=["v_vis_meta"],
            access="fulltext_pdf",
            chronology="strict_post_publication",
        )

        # Precompute expected VIS ID from render_pdf_visual_region
        from agent.retrieval import render_pdf_visual_region

        _, expected_loc = render_pdf_visual_region(pdf_path, page=1, bbox=[40.0, 40.0, 300.0, 200.0], dpi=150)
        vis_id = f"VIS_p1_{(expected_loc.region_sha256 or '')[:10]}"

        responses = [
            {
                "call": {
                    "action": "inspect_visual_region",
                    "version_id": "v_vis_meta",
                    "page": 1,
                    "bbox": [40.0, 40.0, 300.0, 200.0],
                    "question": "Does Figure 1 include F5-TTS in the raw audio pool?",
                },
                "observed_ids": [],
                "gap": "Verify visual box",
                "reason": "Inspect diagram region",
            },
            {
                "call": {
                    "action": "submit",
                    "version_id": "v_vis_meta",
                    "proposals": [
                        {
                            "subject": "Figure 1 & Section 3.3",
                            "text": "图1与3.3节表明作者使用F5-TTS生成合成语音样本。",
                            "sentence_ids": [s_body.sentence_id, vis_id],
                            "reference_entry_ids": ["REF_1"],
                            "semantics": {
                                "object": "F5-TTS synthetic speech",
                                "operation": "use",
                                "purpose": "dataset_generation",
                                "modification": "none",
                                "evaluation": None,
                                "scope": "SpeechEval synthetic audio pool",
                                "evidence_ids": [s_body.sentence_id, vis_id],
                                "limiting_evidence_ids": [],
                            },
                        }
                    ],
                },
                "observed_ids": [s_body.sentence_id, vis_id],
                "gap": "",
                "reason": "Submit corroborated visual + text evidence",
            },
            {
                "verdict": "SUPPORTED",
                "counterexample": None,
                "strongest_alternative_reading": None,
                "reason": "Supported by body sentence and visual region observation.",
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            contract = load_study_input()
            store = StudyStore(Path(tmp) / "f5_vis.sqlite3")
            store.init_or_load_study("f5_vis_study", contract)
            client = _FakeOpenAIClient(responses, vision_text="Figure 1 lists F5-TTS inside the RAW Audio Pool.")
            gw = OpenAICompatibleGateway(
                contract.model,
                store,
                client=client,  # type: ignore[arg-type]
                retry_backoff_seconds=0.0,
            )
            outcome = await investigate_edge(
                study_id="f5_vis_study",
                edge=edge,
                target_work=target,
                citing_work=citing,
                contributions=[contrib],
                target_evidences=target_evs,
                registered_docs={"v_vis_meta": doc},
                registered_versions={"v_vis_meta": ver},
                gateway=gw,
                store=store,
                enable_level_c_visual=True,
                pdf_paths_by_version={"v_vis_meta": pdf_path},
                precomputed_layout_overlays_by_version={
                    "v_vis_meta": LevelBLayoutOverlay(pdf_sha256=pdf_sha, page_count=2)
                },
            )
            vis_evs = [e for e in outcome.evidence if e.kind == "visual_region"]
            self.assertEqual(len(vis_evs), 1)
            vev = vis_evs[0]
            self.assertEqual(vev.content_sha256, pdf_sha)
            self.assertEqual(vev.locator.render_dpi, 150)
            self.assertEqual(vev.metadata.get("renderer"), "pymupdf")
            self.assertTrue(bool(vev.metadata.get("renderer_version")))
            self.assertTrue(bool(vev.metadata.get("request_key")))
            self.assertIn("corroborated_with_captions", str(vev.metadata.get("text_evidence_relation")))
            self.assertIsNone(verify_pdf_visual_region_against_file(vev, pdf_path))


if __name__ == "__main__":
    unittest.main()
