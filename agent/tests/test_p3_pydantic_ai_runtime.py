"""P3 & C2 deterministic offline tests for Scholarly Runtime, ResolvedEvidenceBundle, & Level C Visual Audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import httpx
import pymupdf
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agent.audit import verify_pdf_evidence_against_file
from agent.publication import PublicationPolicy, evaluate as evaluate_publication
from agent.reading import index_raw_pages
from agent.retrieval import render_pdf_visual_region
from agent.runtime import (
    AuditedTransportRecorder,
    ScholarInvestigationDeps,
    build_openai_chat_model,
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
from agent.sources import load_study_input
from agent.store import EdgeBudgetExhaustedError, StudyStore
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

    async def test_c3_sqlite_three_tier_ledger_resume_429_and_shared_hard_budget(
        self,
    ) -> None:
        """C3 Ledger & Budget Gate:
        1. HTTP requests, tool executions, and academic decisions persist in SQLite `StudyStore`
           with exact foreign-key correlation (`source_request_key`, `source_request_ids`, `dependent_tool_call_ids`).
        2. 429 rate-limit HTTP response is settled in `llm_requests` and retried cleanly.
        3. Checkpoint resume reuses `completed` rows with ZERO network hits and ZERO double-billing.
        4. Mid-flight crash leaves `in_flight` row on disk and isolates it as `needs_reconciliation`.
        5. Shared per-edge hard budget blocks follow-up budget refill when initial explorer used full limit.
        """
        contract = load_study_input("agent/config/sjtu.json")
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "study.sqlite3"
            store = StudyStore(db_path)
            study_id = "study_c3_test"
            store.init_or_load_study(study_id, contract)

            _doc, deps, grouped_sid, _limit_sid, fig_cid, f5_ref_id, _ = (
                self._build_speecheval_fixture()
            )
            deps.store = store
            deps.study_id = study_id

            wire_calls = {"n": 0}

            def mock_handler(request: httpx.Request) -> httpx.Response:
                wire_calls["n"] += 1
                n = wire_calls["n"]
                # Call 1: Simulate SJTU 10-RPM 429 rate-limit on first HTTP attempt!
                if n == 1:
                    return httpx.Response(
                        429,
                        json={"error": {"message": "Rate limit 10 RPM exceeded"}},
                    )
                # Call 2 (retry_1 of Step 1): Explorer calls `read_passages(page=2)`
                if n == 2:
                    return httpx.Response(
                        200,
                        json={
                            "id": "chatcmpl-1",
                            "object": "chat.completion",
                            "created": 1700000000,
                            "model": "deepseek-chat",
                            "choices": [
                                {
                                    "index": 0,
                                    "finish_reason": "tool_calls",
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [
                                            {
                                                "id": "call_rp_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "read_passages",
                                                    "arguments": json.dumps({"page": 2}),
                                                },
                                            }
                                        ],
                                    },
                                }
                            ],
                            "usage": {"prompt_tokens": 310, "completion_tokens": 25, "total_tokens": 335},
                        },
                    )
                # Call 3 (Step 2): Explorer calls `submit_findings` citing grouped_sid + fig_cid
                if n == 3:
                    submit_args = {
                        "proposals": [
                            {
                                "semantics": {
                                    "object": "F5-TTS synthetic speech",
                                    "operation": "use",
                                    "purpose": "dataset_generation",
                                    "modification": "none",
                                    "evaluation": None,
                                    "scope": "SpeechEval dataset generation",
                                    "evidence_ids": [grouped_sid, fig_cid],
                                    "limiting_evidence_ids": [],
                                },
                                "summary_zh": "使用 F5-TTS 生成合成语音数据。",
                                "sentence_ids": [grouped_sid],
                                "reference_entry_ids": [f5_ref_id],
                                "limiting_sentence_ids": [],
                                "subject": "Section 3.3 & Figure 1",
                            }
                        ],
                        "abstained": False,
                        "stop_reason": "done",
                    }
                    return httpx.Response(
                        200,
                        json={
                            "id": "chatcmpl-2",
                            "object": "chat.completion",
                            "created": 1700000001,
                            "model": "deepseek-chat",
                            "choices": [
                                {
                                    "index": 0,
                                    "finish_reason": "tool_calls",
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [
                                            {
                                                "id": "call_sub_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "submit_findings",
                                                    "arguments": json.dumps(submit_args, ensure_ascii=False),
                                                },
                                            }
                                        ],
                                    },
                                }
                            ],
                            "usage": {"prompt_tokens": 620, "completion_tokens": 90, "total_tokens": 710},
                        },
                    )
                # Call 4 (L4 Verifier NativeOutput): returns SUPPORTED JSON
                return httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl-3",
                        "object": "chat.completion",
                        "created": 1700000002,
                        "model": "deepseek-chat",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        {
                                            "verdict": "SUPPORTED",
                                            "counterexample": None,
                                            "strongest_alternative_reading": None,
                                            "reason": "Confirmed by Figure 1 caption and Section 3.3.",
                                        }
                                    ),
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 410, "completion_tokens": 40, "total_tokens": 450},
                    },
                )

            rec = AuditedTransportRecorder(
                prefix="c3_att",
                store=store,
                study_id=study_id,
                edge_id=deps.edge.edge_id,
                secrets=("sk-secret-test-key-123456",),
                inner_transport=httpx.MockTransport(mock_handler),
                rate_limit_backoff_seconds=0.0,
                max_rate_limit_retries=2,
            )
            async with rec.build_httpx_client() as http_cli:
                chat_model = build_openai_chat_model(
                    model_name="deepseek-chat",
                    api_key="sk-secret-test-key-123456",
                    base_url="https://models.sjtu.edu.cn/api/v1",
                    http_client=http_cli,
                )
                res1 = await investigate_citation(
                    deps,
                    initial_prompt="Investigate SpeechEval citation of F5-TTS.",
                    explorer_model=chat_model,
                    verifier_model=chat_model,
                    transport_recorder=rec,
                    request_limit=4,
                )

            self.assertEqual(len(res1.proposals), 1)
            self.assertEqual(wire_calls["n"], 4)  # 1x 429 + 2x explorer + 1x L4

            # Verify Tier 1 (`llm_requests`), Tier 2 (`tool_executions`), Tier 3 (`events`) in SQLite!
            stored_reqs = store.list_llm_requests(study_id)
            self.assertEqual(len(stored_reqs), 4)
            self.assertEqual(stored_reqs[0].status, "failed_settled")
            self.assertEqual(stored_reqs[0].outcome_kind, "rate_limited")
            self.assertEqual(stored_reqs[1].status, "completed")
            self.assertEqual(stored_reqs[1].role, "explorer")
            self.assertEqual(stored_reqs[2].status, "completed")
            self.assertEqual(stored_reqs[3].status, "completed")
            self.assertEqual(stored_reqs[3].role, "l4_falsifier")

            stored_tools = store.list_tool_executions(study_id, edge_id=deps.edge.edge_id)
            self.assertEqual(len(stored_tools), 1)
            self.assertEqual(stored_tools[0].tool_name, "read_passages")
            self.assertEqual(stored_tools[0].source_request_key, stored_reqs[1].request_key)
            self.assertIn(":r1:tc001", stored_tools[0].tool_call_id)

            stored_events = store.list_events(study_id)
            self.assertGreaterEqual(len(stored_events), 1)
            pass_ev = stored_events[-1]
            self.assertIn(stored_reqs[2].request_key, pass_ev.source_request_ids)
            self.assertIn(stored_reqs[3].request_key, pass_ev.source_request_ids)
            self.assertIn(stored_tools[0].tool_call_id, pass_ev.dependent_tool_call_ids)

            budget_before_resume = store.get_budget_snapshot(study_id)
            self.assertEqual(budget_before_resume.used_input_tokens, 310 + 620 + 410)

            # 2. Checkpoint Resume: re-run Step 2+ on a clean retry_0 path where completed rows exist!
            study_resume = "study_c3_resume"
            store.init_or_load_study(study_resume, contract)
            _d2, deps2, *_ = self._build_speecheval_fixture()
            deps2.store = store
            deps2.study_id = study_resume

            def ok_only_handler(req: httpx.Request) -> httpx.Response:
                # Directly replay calls 2, 3, 4 (no initial 429)
                wire_calls["n"] += 1
                idx = wire_calls["n"] - 4  # 1, 2, 3
                if idx == 1:
                    return mock_handler_step(2, req)
                if idx == 2:
                    return mock_handler_step(3, req)
                return mock_handler_step(4, req)

            def mock_handler_step(target_n: int, req: httpx.Request) -> httpx.Response:
                saved = wire_calls["n"]
                wire_calls["n"] = target_n - 1
                try:
                    return mock_handler(req)
                finally:
                    wire_calls["n"] = saved

            rec_first = AuditedTransportRecorder(
                store=store,
                study_id=study_resume,
                edge_id=deps2.edge.edge_id,
                inner_transport=httpx.MockTransport(ok_only_handler),
                rate_limit_backoff_seconds=0.0,
            )
            async with rec_first.build_httpx_client() as cli_a:
                m_a = build_openai_chat_model(
                    model_name="deepseek-chat",
                    api_key="sk-test",
                    base_url="https://models.sjtu.edu.cn/api/v1",
                    http_client=cli_a,
                )
                await investigate_citation(
                    deps2,
                    initial_prompt="Resume test prompt.",
                    explorer_model=m_a,
                    verifier_model=m_a,
                    transport_recorder=rec_first,
                    request_limit=4,
                )
            snap_after_first = store.get_budget_snapshot(study_resume)

            # Now resume with a transport that explodes if ANY HTTP request hits the wire!
            def forbidden_wire(_req: httpx.Request) -> httpx.Response:
                raise AssertionError("Resume hit network instead of reusing completed StudyStore rows!")

            _d3, deps3, *_ = self._build_speecheval_fixture()
            deps3.store = store
            deps3.study_id = study_resume
            rec_resume = AuditedTransportRecorder(
                store=store,
                study_id=study_resume,
                edge_id=deps3.edge.edge_id,
                inner_transport=httpx.MockTransport(forbidden_wire),
                rate_limit_backoff_seconds=0.0,
            )
            async with rec_resume.build_httpx_client() as cli_b:
                m_b = build_openai_chat_model(
                    model_name="deepseek-chat",
                    api_key="sk-test",
                    base_url="https://models.sjtu.edu.cn/api/v1",
                    http_client=cli_b,
                )
                res_resumed = await investigate_citation(
                    deps3,
                    initial_prompt="Resume test prompt.",
                    explorer_model=m_b,
                    verifier_model=m_b,
                    transport_recorder=rec_resume,
                    request_limit=4,
                )
            self.assertEqual(len(res_resumed.proposals), 1)
            self.assertEqual(store.get_budget_snapshot(study_resume), snap_after_first)

            # 3. Mid-flight crash leaves `in_flight` row on disk & halts on retry as `needs_reconciliation`
            study_crash = "study_c3_crash"
            store.init_or_load_study(study_crash, contract)
            _dc, deps_crash, *_ = self._build_speecheval_fixture()
            deps_crash.store = store
            deps_crash.study_id = study_crash

            def crash_handler(_req: httpx.Request) -> httpx.Response:
                raise RuntimeError("Simulated sudden process/socket crash mid-flight")

            rec_crash = AuditedTransportRecorder(
                store=store,
                study_id=study_crash,
                edge_id=deps_crash.edge.edge_id,
                inner_transport=httpx.MockTransport(crash_handler),
            )
            async with rec_crash.build_httpx_client() as cli_c:
                m_c = build_openai_chat_model(
                    model_name="deepseek-chat",
                    api_key="sk-test",
                    base_url="https://models.sjtu.edu.cn/api/v1",
                    http_client=cli_c,
                )
                with self.assertRaises(RuntimeError):
                    await investigate_citation(
                        deps_crash,
                        initial_prompt="Crash test prompt.",
                        explorer_model=m_c,
                        transport_recorder=rec_crash,
                        request_limit=3,
                    )
            crash_reqs = store.list_llm_requests(study_crash)
            self.assertEqual(len(crash_reqs), 1)
            self.assertEqual(crash_reqs[0].status, "in_flight")

            # Subsequent attempt on same study_crash isolates `in_flight` -> `needs_reconciliation` and halts!
            _dc2, deps_crash2, *_ = self._build_speecheval_fixture()
            deps_crash2.store = store
            deps_crash2.study_id = study_crash
            rec_crash2 = AuditedTransportRecorder(
                store=store,
                study_id=study_crash,
                edge_id=deps_crash2.edge.edge_id,
                inner_transport=httpx.MockTransport(forbidden_wire),
            )
            async with rec_crash2.build_httpx_client() as cli_c2:
                m_c2 = build_openai_chat_model(
                    model_name="deepseek-chat",
                    api_key="sk-test",
                    base_url="https://models.sjtu.edu.cn/api/v1",
                    http_client=cli_c2,
                )
                res_halted = await investigate_citation(
                    deps_crash2,
                    initial_prompt="Crash test prompt.",
                    explorer_model=m_c2,
                    transport_recorder=rec_crash2,
                    request_limit=3,
                )
            self.assertTrue(res_halted.abstained)
            self.assertEqual(res_halted.stop_reason, "budget_exhausted")
            self.assertEqual(store.list_llm_requests(study_crash)[0].status, "needs_reconciliation")

            # 4. Shared per-edge hard budget prevents follow-up budget refill (`request_limit=2` exhausted in Turn 1+2)
            _db, deps_b, g_sid_b, _lb, _fc_b, ref_b, _ = self._build_speecheval_fixture()
            calls_b = {"n": 0}

            def exhausted_explorer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                calls_b["n"] += 1
                if calls_b["n"] == 1:
                    return ModelResponse(
                        parts=[ToolCallPart(tool_name="read_passages", args={"page": 2})]
                    )
                if calls_b["n"] == 2:
                    # Submits ONLY grouped_sid (omitting observed fig_cid), which would trigger follow-up if budget remained!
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
                                                "evidence_ids": [g_sid_b],
                                                "limiting_evidence_ids": [],
                                            },
                                            "summary_zh": "使用 F5-TTS。",
                                            "sentence_ids": [g_sid_b],
                                            "reference_entry_ids": [ref_b],
                                            "limiting_sentence_ids": [],
                                            "subject": "Section 3.3",
                                        }
                                    ],
                                    "abstained": False,
                                    "stop_reason": "submit_at_limit",
                                },
                            )
                        ]
                    )
                raise AssertionError("Follow-up refilled budget beyond request_limit=2!")

            res_no_refill = await investigate_citation(
                deps_b,
                initial_prompt="No budget refill test.",
                explorer_model=FunctionModel(exhausted_explorer),
                request_limit=2,
                enable_directed_gap_followup=True,
            )
            self.assertEqual(calls_b["n"], 2)
            assert deps_b.budget_controller is not None
            self.assertEqual(deps_b.budget_controller.remaining_explorer_requests, 0)


if __name__ == "__main__":
    unittest.main()
