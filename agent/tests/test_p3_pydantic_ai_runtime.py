"""P3 & C2 deterministic offline tests for Scholarly Runtime, ResolvedEvidenceBundle, & Level C Visual Audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agent.audit import verify_pdf_evidence_against_file
from agent.publication import PublicationPolicy, evaluate as evaluate_publication
from agent.reading import index_raw_pages
from agent.retrieval import render_pdf_visual_region
from agent.runtime import (
    ScholarInvestigationDeps,
    investigate_citation,
)
from agent.schemas import (
    CitationEdge,
    CitationSemantics,
    Claim,
    Contribution,
    Evidence,
    EvidenceLocator,
    Work,
    WorkVersion,
)
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


class P3PydanticAIRuntimeTests(unittest.IsolatedAsyncioTestCase):
    def _build_speecheval_fixture(self):
        pages = [
            "1 Introduction\nWe introduce SpeechEval for speech quality evaluation.\n",
            "3.3 Data Collection\nFigure 1: Data collection pipeline using F5-TTS and MaskGCT for synthetic speech.\n"
            "Specifically, we include synthetic speech from open-source TTS systems (Du et al., 2024; Chen et al., 2024; Wang et al., 2024).\n"
            "Note that we do not modify the model architecture of any open-source TTS generator.\n",
            "References\n"
            "Yushen Chen, Zhikang Niu, Ziyang Ma, Kai Yu, and Xie Chen. 2024. F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching.\n"
            "Yuancheng Wang, Haoyue Zhan, Liwei Liu, Ruihong Zeng, Haotian Guo, Jiachen Zheng, Qiang Zhang, Xueyao Zhang, Shunsi Zhang, and Zhizheng Wu. 2024. MaskGCT: Zero-Shot Text-to-Speech with Masked Generative Codec Transformer.\n",
        ]
        doc = index_raw_pages(pages, version_id="acl:2026.acl-long.349", work_id="W7166804802")
        grouped_sid = next(s.sentence_id for s in doc.sentences if "Chen et al., 2024" in s.text)
        limit_sid = next(s.sentence_id for s in doc.sentences if "do not modify" in s.text)
        fig_cid = next(c.caption_id for c in doc.captions if "F5-TTS" in c.text)
        f5_ref_id = next(r.entry_id for r in doc.references if "F5-TTS" in r.effective_text)
        wrong_ref_id = next(r.entry_id for r in doc.references if "MaskGCT" in r.effective_text)
        deps = ScholarInvestigationDeps(
            edge=CitationEdge(
                edge_id="edge:W4412945617<-W7166804802",
                target_work_id="W4412945617",
                citing_work_id="W7166804802",
                version_ids=["acl:2026.acl-long.349"],
                access="ok",
                binding="bound",
            ),
            target_work=Work(
                work_id="W4412945617",
                title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
                authors=["Yushen Chen", "Kai Yu", "Xie Chen"],
                year=2024,
                role="target",
            ),
            citing_work=Work(work_id="W7166804802", title="SpeechLLM-as-Judges", role="citing"),
            contributions=[
                Contribution(
                    contribution_id="contrib:f5tts",
                    work_id="W4412945617",
                    name="F5-TTS",
                    aliases=["F5-TTS"],
                )
            ],
            doc=doc,
            target_aliases=["F5-TTS"],
        )
        return doc, deps, grouped_sid, limit_sid, fig_cid, f5_ref_id, wrong_ref_id

    async def test_declarative_explorer_with_tools_directed_gap_and_verbatim_l4_caption_delivery(
        self,
    ) -> None:
        _doc, deps, grouped_sid, limit_sid, fig_cid, ref_id, _wrong_ref_id = (
            self._build_speecheval_fixture()
        )
        call_counter = {"n": 0}
        l4_received_prompts: list[str] = []

        def explorer_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            call_counter["n"] += 1
            n = call_counter["n"]
            if n == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="read_passages", args={"page": 2})]
                )
            if n == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="submit_findings",
                            args={
                                "proposals": [
                                    {
                                        "semantics": {
                                            "object": "F5-TTS generated synthetic speech",
                                            "operation": "use",
                                            "purpose": "dataset_generation",
                                            "modification": "none",
                                            "evaluation": None,
                                            "scope": "Used to generate synthetic speech for SpeechEval dataset",
                                            "evidence_ids": [grouped_sid],
                                            "limiting_evidence_ids": [],
                                        },
                                        "summary_zh": "使用 F5-TTS 生成合成语音用于 SpeechEval 数据集。",
                                        "sentence_ids": [grouped_sid],
                                        "reference_entry_ids": [ref_id],
                                        "limiting_sentence_ids": [],
                                        "subject": "Section 3.3",
                                    }
                                ],
                                "abstained": False,
                                "stop_reason": "initial_submit",
                            },
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="submit_findings",
                        args={
                            "proposals": [
                                {
                                    "semantics": {
                                        "object": "F5-TTS generated synthetic speech",
                                        "operation": "use",
                                        "purpose": "dataset_generation",
                                        "modification": "none",
                                        "evaluation": None,
                                        "scope": "Figure 1 + Section 3.3 confirm F5-TTS generates synthetic speech for SpeechEval",
                                        "evidence_ids": [grouped_sid, fig_cid],
                                        "limiting_evidence_ids": [limit_sid],
                                    },
                                    "summary_zh": "结合图 1 与 3.3 节确认仅使用未修改的 F5-TTS 生成合成语音构建 SpeechEval 数据集。",
                                    "sentence_ids": [grouped_sid],
                                    "reference_entry_ids": [ref_id],
                                    "limiting_sentence_ids": [limit_sid],
                                    "subject": "Section 3.3 & Figure 1",
                                }
                            ],
                            "abstained": False,
                            "stop_reason": "resolved_directed_gap",
                        },
                    )
                ]
            )

        def verifier_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            serialized = json.dumps([str(m) for m in messages], ensure_ascii=False)
            l4_received_prompts.append(serialized)
            return ModelResponse(
                parts=[
                    TextPart(
                        content=json.dumps(
                            {
                                "verdict": "SUPPORTED",
                                "counterexample": None,
                                "strongest_alternative_reading": None,
                                "reason": "Figure 1 caption and Section 3.3 confirm dataset generation resource reuse.",
                            }
                        )
                    )
                ]
            )

        result = await investigate_citation(
            deps,
            initial_prompt="Investigate how SpeechLLM-as-Judges cites F5-TTS.",
            explorer_model=FunctionModel(explorer_fn),
            verifier_model=FunctionModel(verifier_fn),
            request_limit=6,
            enable_directed_gap_followup=True,
        )

        self.assertEqual(len(result.tool_executions), 1)
        self.assertEqual(result.tool_executions[0].tool_name, "read_passages")
        self.assertIn(grouped_sid, result.material_ledger.observed_material_ids)
        self.assertIn(fig_cid, result.material_ledger.observed_material_ids)
        self.assertTrue(
            any(d.verdict == "NEEDS_EVIDENCE" and d.directed_gap is not None for d in result.decisions)
        )
        self.assertTrue(any(d.verdict == "PASS" for d in result.decisions))
        self.assertEqual(len(result.proposals), 1)
        self.assertEqual(result.proposals[0].action, "reuse_resource")
        self.assertEqual(len(result.resolved_bundles), 1)
        self.assertEqual(len(result.resolved_bundles[0].captions), 1)
        self.assertEqual(len(result.resolved_bundles[0].limiting_sentences), 1)

        # C2 Critical Gate: L4 MUST actually receive real verbatim caption text AND limiting sentence text!
        self.assertEqual(len(l4_received_prompts), 1)
        self.assertIn(
            "Figure 1: Data collection pipeline using F5-TTS and MaskGCT",
            l4_received_prompts[0],
        )
        self.assertIn(
            "do not modify the model architecture",
            l4_received_prompts[0],
        )

    async def test_adversarial_nonexistent_and_wrong_reference_or_caption_ids_rejected(
        self,
    ) -> None:
        """C2 Adversarial Regression (reproducing Codex review finding 4.1):
        `REF_NONEXISTENT`, wrong bound reference (`MaskGCT`), and `CAP_NONEXISTENT` MUST be
        deterministically REJECTED before L4 even when L4 is mocked to return SUPPORTED!
        """
        for bad_ref, bad_cap in [
            ("REF_NONEXISTENT", None),
            ("WRONG_EXISTING_REF", None),
            (None, "CAP_NONEXISTENT"),
        ]:
            _doc, deps, grouped_sid, _limit_sid, fig_cid, f5_ref_id, wrong_ref_id = (
                self._build_speecheval_fixture()
            )
            eff_ref = (
                wrong_ref_id
                if bad_ref == "WRONG_EXISTING_REF"
                else (bad_ref if bad_ref is not None else f5_ref_id)
            )
            eff_cap = bad_cap if bad_cap is not None else fig_cid
            l4_calls = {"count": 0}
            step = {"n": 0}

            def explorer_fn(
                messages: list[ModelMessage],
                info: AgentInfo,
                _grouped_sid: str = grouped_sid,
                _eff_cap: str = eff_cap,
                _eff_ref: str = eff_ref,
                _step: dict = step,
            ) -> ModelResponse:
                _step["n"] += 1
                if _step["n"] == 1:
                    return ModelResponse(
                        parts=[ToolCallPart(tool_name="read_passages", args={"page": 2})]
                    )
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="submit_findings",
                            args={
                                "proposals": [
                                    {
                                        "semantics": {
                                            "object": "F5-TTS",
                                            "operation": "use",
                                            "purpose": "dataset_generation",
                                            "modification": "none",
                                            "evaluation": None,
                                            "scope": "SpeechEval",
                                            "evidence_ids": [_grouped_sid, _eff_cap],
                                            "limiting_evidence_ids": [],
                                        },
                                        "summary_zh": "使用 F5-TTS 生成数据。",
                                        "sentence_ids": [_grouped_sid],
                                        "reference_entry_ids": [_eff_ref],
                                        "limiting_sentence_ids": [],
                                        "subject": "Section 3.3",
                                    }
                                ],
                                "abstained": False,
                                "stop_reason": "adversarial_submit",
                            },
                        )
                    ]
                )

            def lenient_verifier_fn(
                messages: list[ModelMessage],
                info: AgentInfo,
                _l4_calls: dict = l4_calls,
            ) -> ModelResponse:
                _l4_calls["count"] += 1
                return ModelResponse(
                    parts=[
                        TextPart(
                            content=json.dumps(
                                {
                                    "verdict": "SUPPORTED",
                                    "counterexample": None,
                                    "strongest_alternative_reading": None,
                                    "reason": "Mock lenient verifier would have approved.",
                                }
                            )
                        )
                    ]
                )

            result = await investigate_citation(
                deps,
                initial_prompt="Adversarial reference test.",
                explorer_model=FunctionModel(explorer_fn),
                verifier_model=FunctionModel(lenient_verifier_fn),
                request_limit=4,
                enable_directed_gap_followup=False,
            )

            self.assertEqual(
                result.proposals,
                [],
                f"Adversarial case ({bad_ref}, {bad_cap}) leaked through deterministic verification!",
            )
            self.assertEqual(l4_calls["count"], 0)
            self.assertEqual(result.decisions[-1].verdict, "REJECT")

    async def test_compacted_evicted_material_requires_real_verbatim_reload(self) -> None:
        """C2 Visibility Gate: Evicted material IDs cannot pass via fake ledger flip;
        with follow-up disabled they ABSTAIN, and with follow-up enabled their verbatim text
        is actually serialized into the follow-up prompt before confirmation.
        """
        # Case A: Follow-up disabled -> deterministic ABSTAIN (`evicted_from_visible_context_guard`)
        _doc, deps_no_fu, grouped_sid, _limit_sid, fig_cid, f5_ref_id, _ = (
            self._build_speecheval_fixture()
        )
        turn_a = {"n": 0}

        def explorer_evicted_no_fu(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            turn_a["n"] += 1
            if turn_a["n"] == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="read_passages", args={"page": 2})]
                )
            # Simulate context compaction having evicted Turn-1 materials before submission
            deps_no_fu.material_ledger.compact_visible(keep_recent_ids=[])
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="submit_findings",
                        args={
                            "proposals": [
                                {
                                    "semantics": {
                                        "object": "F5-TTS",
                                        "operation": "use",
                                        "purpose": "dataset_generation",
                                        "modification": "none",
                                        "evaluation": None,
                                        "scope": "SpeechEval",
                                        "evidence_ids": [grouped_sid, fig_cid],
                                        "limiting_evidence_ids": [],
                                    },
                                    "summary_zh": "使用 F5-TTS 生成语音。",
                                    "sentence_ids": [grouped_sid],
                                    "reference_entry_ids": [f5_ref_id],
                                    "limiting_sentence_ids": [],
                                    "subject": "Section 3.3",
                                }
                            ],
                            "abstained": False,
                            "stop_reason": "submit_on_evicted",
                        },
                    )
                ]
            )

        res_no_fu = await investigate_citation(
            deps_no_fu,
            initial_prompt="Eviction test without follow-up.",
            explorer_model=FunctionModel(explorer_evicted_no_fu),
            verifier_model=None,
            request_limit=4,
            enable_directed_gap_followup=False,
        )
        self.assertEqual(res_no_fu.proposals, [])
        self.assertEqual(res_no_fu.decisions[-1].verdict, "ABSTAIN")
        self.assertTrue(
            any(
                r.check_name == "evicted_from_visible_context_guard"
                for r in res_no_fu.verification_records
            )
        )

        # Case B: Follow-up enabled -> follow-up request receives real reloaded verbatim text!
        _doc2, deps_fu, grouped_sid2, _l2, fig_cid2, f5_ref_id2, _ = (
            self._build_speecheval_fixture()
        )
        turn_b = {"n": 0}
        turn3_seen_text: list[str] = []

        def explorer_evicted_with_fu(
            messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            turn_b["n"] += 1
            if turn_b["n"] == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="read_passages", args={"page": 2})]
                )
            if turn_b["n"] == 2:
                deps_fu.material_ledger.compact_visible(keep_recent_ids=[])
            else:
                turn3_seen_text.append(json.dumps([str(m) for m in messages], ensure_ascii=False))
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="submit_findings",
                        args={
                            "proposals": [
                                {
                                    "semantics": {
                                        "object": "F5-TTS",
                                        "operation": "use",
                                        "purpose": "dataset_generation",
                                        "modification": "none",
                                        "evaluation": None,
                                        "scope": "SpeechEval",
                                        "evidence_ids": [grouped_sid2, fig_cid2],
                                        "limiting_evidence_ids": [],
                                    },
                                    "summary_zh": "使用 F5-TTS 生成语音。",
                                    "sentence_ids": [grouped_sid2],
                                    "reference_entry_ids": [f5_ref_id2],
                                    "limiting_sentence_ids": [],
                                    "subject": "Section 3.3",
                                }
                            ],
                            "abstained": False,
                            "stop_reason": "confirmed_after_verbatim_reload",
                        },
                    )
                ]
            )

        res_fu = await investigate_citation(
            deps_fu,
            initial_prompt="Eviction test with verbatim reload follow-up.",
            explorer_model=FunctionModel(explorer_evicted_with_fu),
            verifier_model=None,
            request_limit=5,
            enable_directed_gap_followup=True,
        )
        self.assertEqual(len(turn3_seen_text), 1)
        self.assertIn("Reloaded verbatim text", turn3_seen_text[0])
        self.assertIn("Data collection pipeline using F5-TTS", turn3_seen_text[0])
        self.assertEqual(len(res_fu.proposals), 1)

    def test_level_c_pdf_visual_region_publication_offline_rerender_audit_and_retraction(
        self,
    ) -> None:
        """C2 Level C Gate: `pdf_visual_region` passes offline bit-exact re-render verification,
        publishes cleanly in L5 DNF support sets, fails on hash tamper, and retracts cleanly.
        """
        with TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "speecheval_fig1.pdf"
            doc_pdf = pymupdf.open()
            pg = doc_pdf.new_page(width=400, height=300)
            pg.insert_text((30, 60), "Figure 1: F5-TTS -> Synthetic Audio Pool")
            doc_pdf.save(pdf_path)
            doc_pdf.close()

            pdf_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            _png, vis_loc = render_pdf_visual_region(
                pdf_path,
                page=1,
                bbox=[20.123, 30.456, 360.789, 120.321],
                dpi=150,
                associated_caption="Figure 1",
            )
            vis_ev = Evidence(
                evidence_id="ev:vis:W7166804802:p1",
                kind="visual_region",
                work_id="W7166804802",
                version_id="acl:2026.acl-long.349",
                locator=vis_loc,
                quote="[Visual Region p.1]: F5-TTS -> Synthetic Audio Pool",
                content_sha256=pdf_sha,
                metadata={"visual_question": "Does Figure 1 list F5-TTS?"},
            )

            # 1. Offline re-render verification passes with rounded bbox bit-exact match
            self.assertIsNone(verify_pdf_evidence_against_file(vis_ev, pdf_path))

            # 2. Tampered region_sha256 explicitly fails with `visual_region_hash_mismatch`
            tampered_loc = vis_loc.model_copy(update={"region_sha256": "0" * 64})
            tampered_ev = vis_ev.model_copy(update={"locator": tampered_loc})
            fail = verify_pdf_evidence_against_file(tampered_ev, pdf_path)
            self.assertIsNotNone(fail)
            assert fail is not None
            self.assertEqual(fail.error_kind, "visual_region_hash_mismatch")

            # 3. L5 publication & single-evidence retraction on `visual_region`
            edge = CitationEdge(
                edge_id="edge:W4412945617<-W7166804802",
                target_work_id="W4412945617",
                citing_work_id="W7166804802",
                version_ids=["acl:2026.acl-long.349"],
                access="ok",
                binding="bound",
                chronology="strict_post_publication",
                overlap="no_overlap_found",
            )
            ver = WorkVersion(
                version_id="acl:2026.acl-long.349",
                work_id="W7166804802",
                publication_stage="published",
            )
            contrib_ev = Evidence(
                evidence_id="ev:contrib:f5",
                kind="work_contribution",
                work_id="W4412945617",
                version_id="ver:f5:2024",
                locator=EvidenceLocator(kind="metadata_record", note="F5-TTS"),
                quote="F5-TTS flow matching TTS model",
            )
            ref_ev = Evidence(
                evidence_id="ev:ref:f5",
                kind="reference_entry",
                work_id="W7166804802",
                version_id="acl:2026.acl-long.349",
                locator=EvidenceLocator(kind="pdf_page_note", page=3, note="ref"),
                quote="Chen et al. 2024. F5-TTS.",
            )
            claim = Claim(
                claim_id="claim:speecheval:1",
                edge_id=edge.edge_id,
                subject="Figure 1",
                action="reuse_resource",
                object="F5-TTS generated synthetic speech",
                scope="SpeechEval dataset generation",
                sentiment="neutral",
                text="图 1 流程使用 F5-TTS 生成合成语音数据。",
                support_sets=[["ev:contrib:f5", "ev:ref:f5", "ev:vis:W7166804802:p1"]],
                semantics=CitationSemantics(
                    object="F5-TTS generated synthetic speech",
                    operation="use",
                    purpose="dataset_generation",
                    modification="none",
                    scope="SpeechEval dataset generation",
                    evidence_ids=["ev:vis:W7166804802:p1"],
                ),
            )
            pub_ok = evaluate_publication(
                claims=[claim],
                attributions=[],
                report_items=[],
                evidence=[contrib_ev, ref_ev, vis_ev],
                edges=[edge],
                versions=[ver],
                policy=PublicationPolicy(),
            )
            self.assertEqual(pub_ok.published_claim_ids, ["claim:speecheval:1"])
            self.assertIsNotNone(pub_ok.claims[0].semantics)

            # Retract `vis_ev` -> claim MUST immediately withdraw!
            pub_retracted = evaluate_publication(
                claims=pub_ok.claims,
                attributions=[],
                report_items=[],
                evidence=[contrib_ev, ref_ev, vis_ev],
                edges=[edge],
                versions=[ver],
                policy=PublicationPolicy(),
                removed_evidence_ids=["ev:vis:W7166804802:p1"],
            )
            self.assertEqual(pub_retracted.published_claim_ids, [])
            self.assertEqual(pub_retracted.claims[0].status, "withdrawn")


if __name__ == "__main__":
    unittest.main()
