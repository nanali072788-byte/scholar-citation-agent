"""C2/C3/C4 deterministic offline tests for the Single Converged AsyncOpenAI Scholarly Runtime."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import httpx
import pymupdf

from agent.audit import verify_pdf_evidence_against_file
from agent.gateway import OpenAICompatibleGateway
from agent.publication import PublicationPolicy, evaluate as evaluate_publication
from agent.reading import index_raw_pages
from agent.retrieval import render_pdf_visual_region
from agent.review import investigate_edge
from agent.runtime import (
    AuditedTransportRecorder,
    ScholarInvestigationDeps,
    build_openai_client,
    investigate_citation,
)
from agent.schemas import (
    CitationEdge,
    CitationSemantics,
    Claim,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    Work,
    WorkVersion,
)
from agent.sources import load_study_input
from agent.store import StudyStore
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


def _json_chat_response(call_id: str, payload: dict, *, pt: int = 200, ct: int = 40) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "application/json"},
        json={
            "id": call_id,
            "object": "chat.completion",
            "created": 1700000000,
            "model": "deepseek-chat",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(payload, ensure_ascii=False),
                    },
                }
            ],
            "usage": {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
            },
        },
    )


class ConvergedScholarlyRuntimeTests(unittest.IsolatedAsyncioTestCase):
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
        doc, deps, grouped_sid, limit_sid, fig_cid, ref_id, _wrong_ref_id = (
            self._build_speecheval_fixture()
        )
        call_counter = {"n": 0}
        l4_received_prompts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body_txt = request.content.decode("utf-8")
            if "independent academic proposition falsifier" in body_txt:
                l4_received_prompts.append(body_txt)
                return _json_chat_response(
                    "l4_1",
                    {
                        "verdict": "SUPPORTED",
                        "counterexample": None,
                        "strongest_alternative_reading": None,
                        "reason": "Figure 1 caption and Section 3.3 confirm dataset generation resource reuse.",
                    },
                )
            call_counter["n"] += 1
            n = call_counter["n"]
            if n == 1:
                return _json_chat_response(
                    "exp_1",
                    {
                        "call": {
                            "action": "read_passages",
                            "version_id": doc.version_id,
                            "pages": [2],
                        },
                        "reason": "Read page 2 data collection section.",
                    },
                )
            if n == 2:
                return _json_chat_response(
                    "exp_2",
                    {
                        "call": {
                            "action": "submit",
                            "version_id": doc.version_id,
                            "proposals": [
                                {
                                    "subject": "Section 3.3",
                                    "text": "使用 F5-TTS 生成合成语音用于 SpeechEval 数据集。",
                                    "sentence_ids": [grouped_sid],
                                    "reference_entry_ids": [ref_id],
                                    "limiting_sentence_ids": [],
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
                                }
                            ],
                        },
                        "reason": "Initial grouped submit.",
                    },
                )
            return _json_chat_response(
                "exp_3",
                {
                    "call": {
                        "action": "submit",
                        "version_id": doc.version_id,
                        "proposals": [
                            {
                                "subject": "Section 3.3 & Figure 1",
                                "text": "结合图 1 与 3.3 节确认仅使用未修改的 F5-TTS 生成合成语音构建 SpeechEval 数据集。",
                                "sentence_ids": [grouped_sid],
                                "reference_entry_ids": [ref_id],
                                "limiting_sentence_ids": [limit_sid],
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
                            }
                        ],
                    },
                    "reason": "Resolved directed gap by adding Figure 1 caption.",
                },
            )

        rec = AuditedTransportRecorder(inner_transport=httpx.MockTransport(handler))
        async with rec.build_httpx_client() as http_cli:
            cli = build_openai_client(
                api_key="sk-test",
                base_url="https://models.sjtu.edu.cn/api/v1",
                http_client=http_cli,
            )
            try:
                result = await investigate_citation(
                    deps,
                    initial_prompt="Investigate how SpeechLLM-as-Judges cites F5-TTS.",
                    explorer_client=cli,
                    verifier_client=cli,
                    transport_recorder=rec,
                    request_limit=6,
                    enable_directed_gap_followup=True,
                )
            finally:
                await cli.close()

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
            doc, deps, grouped_sid, _limit_sid, fig_cid, f5_ref_id, wrong_ref_id = (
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

            def handler(
                request: httpx.Request,
                _doc=doc,
                _grouped_sid: str = grouped_sid,
                _eff_cap: str = eff_cap,
                _eff_ref: str = eff_ref,
                _step: dict = step,
                _l4_calls: dict = l4_calls,
            ) -> httpx.Response:
                body_txt = request.content.decode("utf-8")
                if "independent academic proposition falsifier" in body_txt:
                    _l4_calls["count"] += 1
                    return _json_chat_response(
                        "l4_bad",
                        {
                            "verdict": "SUPPORTED",
                            "counterexample": None,
                            "strongest_alternative_reading": None,
                            "reason": "Mock lenient verifier would have approved.",
                        },
                    )
                _step["n"] += 1
                if _step["n"] == 1:
                    return _json_chat_response(
                        "exp_1",
                        {
                            "call": {
                                "action": "read_passages",
                                "version_id": _doc.version_id,
                                "pages": [2],
                            }
                        },
                    )
                return _json_chat_response(
                    "exp_2",
                    {
                        "call": {
                            "action": "submit",
                            "version_id": _doc.version_id,
                            "proposals": [
                                {
                                    "subject": "Section 3.3",
                                    "text": "使用 F5-TTS 生成数据。",
                                    "sentence_ids": [_grouped_sid],
                                    "reference_entry_ids": [_eff_ref],
                                    "limiting_sentence_ids": [],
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
                                }
                            ],
                        }
                    },
                )

            rec = AuditedTransportRecorder(inner_transport=httpx.MockTransport(handler))
            async with rec.build_httpx_client() as http_cli:
                cli = build_openai_client(
                    api_key="sk-test",
                    base_url="https://models.sjtu.edu.cn/api/v1",
                    http_client=http_cli,
                )
                try:
                    result = await investigate_citation(
                        deps,
                        initial_prompt="Adversarial reference test.",
                        explorer_client=cli,
                        verifier_client=cli,
                        transport_recorder=rec,
                        request_limit=4,
                        enable_directed_gap_followup=False,
                    )
                finally:
                    await cli.close()

            self.assertEqual(
                result.proposals,
                [],
                f"Adversarial case ({bad_ref}, {bad_cap}) leaked through deterministic verification!",
            )
            self.assertEqual(l4_calls["count"], 0)
            self.assertEqual(result.decisions[-1].verdict, "REJECT")

    async def test_compacted_evicted_material_requires_real_verbatim_reload(self) -> None:
        """C2 Visibility Gate: Evicted material IDs cannot pass via fake ledger flip."""
        doc, deps_no_fu, grouped_sid, _limit_sid, fig_cid, f5_ref_id, _ = (
            self._build_speecheval_fixture()
        )
        turn_a = {"n": 0}

        def handler_no_fu(request: httpx.Request) -> httpx.Response:
            turn_a["n"] += 1
            if turn_a["n"] == 1:
                return _json_chat_response(
                    "a1",
                    {
                        "call": {
                            "action": "read_passages",
                            "version_id": doc.version_id,
                            "pages": [2],
                        }
                    },
                )
            deps_no_fu.material_ledger.compact_visible(keep_recent_ids=[])
            return _json_chat_response(
                "a2",
                {
                    "call": {
                        "action": "submit",
                        "version_id": doc.version_id,
                        "proposals": [
                            {
                                "subject": "Section 3.3",
                                "text": "使用 F5-TTS 生成语音。",
                                "sentence_ids": [grouped_sid],
                                "reference_entry_ids": [f5_ref_id],
                                "semantics": {
                                    "object": "F5-TTS",
                                    "operation": "use",
                                    "purpose": "dataset_generation",
                                    "modification": "none",
                                    "scope": "SpeechEval",
                                    "evidence_ids": [grouped_sid, fig_cid],
                                },
                            }
                        ],
                    }
                },
            )

        rec_a = AuditedTransportRecorder(inner_transport=httpx.MockTransport(handler_no_fu))
        async with rec_a.build_httpx_client() as cli_h:
            cli = build_openai_client(api_key="sk-test", base_url="https://models.sjtu.edu.cn/api/v1", http_client=cli_h)
            try:
                res_no_fu = await investigate_citation(
                    deps_no_fu,
                    initial_prompt="Eviction test without follow-up.",
                    explorer_client=cli,
                    transport_recorder=rec_a,
                    request_limit=4,
                    enable_directed_gap_followup=False,
                )
            finally:
                await cli.close()

        self.assertEqual(res_no_fu.proposals, [])
        self.assertEqual(res_no_fu.decisions[-1].verdict, "ABSTAIN")
        self.assertTrue(
            any(
                r.check_name == "evicted_from_visible_context_guard"
                for r in res_no_fu.verification_records
            )
        )

        # Case B: Follow-up enabled -> follow-up request receives real reloaded verbatim text!
        doc2, deps_fu, grouped_sid2, _l2, fig_cid2, f5_ref_id2, _ = (
            self._build_speecheval_fixture()
        )
        turn_b = {"n": 0}
        turn3_seen_text: list[str] = []

        def handler_with_fu(request: httpx.Request) -> httpx.Response:
            turn_b["n"] += 1
            if turn_b["n"] == 1:
                return _json_chat_response(
                    "b1",
                    {
                        "call": {
                            "action": "read_passages",
                            "version_id": doc2.version_id,
                            "pages": [2],
                        }
                    },
                )
            if turn_b["n"] == 2:
                deps_fu.material_ledger.compact_visible(keep_recent_ids=[])
            else:
                turn3_seen_text.append(request.content.decode("utf-8"))
            return _json_chat_response(
                f"b{turn_b['n']}",
                {
                    "call": {
                        "action": "submit",
                        "version_id": doc2.version_id,
                        "proposals": [
                            {
                                "subject": "Section 3.3",
                                "text": "使用 F5-TTS 生成语音。",
                                "sentence_ids": [grouped_sid2],
                                "reference_entry_ids": [f5_ref_id2],
                                "semantics": {
                                    "object": "F5-TTS",
                                    "operation": "use",
                                    "purpose": "dataset_generation",
                                    "modification": "none",
                                    "scope": "SpeechEval",
                                    "evidence_ids": [grouped_sid2, fig_cid2],
                                },
                            }
                        ],
                    }
                },
            )

        rec_b = AuditedTransportRecorder(inner_transport=httpx.MockTransport(handler_with_fu))
        async with rec_b.build_httpx_client() as cli_h2:
            cli2 = build_openai_client(api_key="sk-test", base_url="https://models.sjtu.edu.cn/api/v1", http_client=cli_h2)
            try:
                res_fu = await investigate_citation(
                    deps_fu,
                    initial_prompt="Eviction test with verbatim reload follow-up.",
                    explorer_client=cli2,
                    transport_recorder=rec_b,
                    request_limit=5,
                    enable_directed_gap_followup=True,
                )
            finally:
                await cli2.close()

        self.assertEqual(len(turn3_seen_text), 1)
        self.assertIn("Reloaded verbatim text", turn3_seen_text[0])
        self.assertIn("Data collection pipeline using F5-TTS", turn3_seen_text[0])
        self.assertEqual(len(res_fu.proposals), 1)

    async def test_level_c_pdf_visual_region_end_to_end_in_investigate_edge_audit_and_retraction(
        self,
    ) -> None:
        """C2 & C4 Production Gate: `investigate_edge` executes `inspect_visual_region` via
        `gateway.invoke_vision_text`, persists `tool_executions` & `visual_region` evidence,
        passes offline bit-exact re-render verification, and retracts cleanly.
        """
        contract = load_study_input("agent/config/sjtu.json")
        with TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "speecheval_fig1.pdf"
            doc_pdf = pymupdf.open()
            pg = doc_pdf.new_page(width=400, height=300)
            pg.insert_text((30, 60), "Figure 1: F5-TTS -> Synthetic Audio Pool")
            doc_pdf.save(pdf_path)
            doc_pdf.close()

            pdf_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            doc, deps, grouped_sid, _limit_sid, fig_cid, f5_ref_id, _ = (
                self._build_speecheval_fixture()
            )
            doc.content_sha256 = pdf_sha

            store = StudyStore(Path(tmp) / "prod_vis.sqlite3")
            sid = "study_c4_prod_vis"
            store.init_or_load_study(sid, contract)

            step = {"n": 0}
            vis_id_seen: list[str] = []

            def prod_handler(request: httpx.Request) -> httpx.Response:
                body_txt = request.content.decode("utf-8")
                req_obj = json.loads(body_txt)
                if req_obj.get("model") == "qwen3.8-27b":
                    return _json_chat_response(
                        "vis_1",
                        {"observation": "F5-TTS arrow points to Synthetic Audio Pool"},
                        pt=800,
                        ct=30,
                    )
                if "independent academic proposition falsifier" in body_txt:
                    return _json_chat_response(
                        "l4_vis",
                        {
                            "verdict": "SUPPORTED",
                            "counterexample": None,
                            "strongest_alternative_reading": None,
                            "reason": "Supported jointly by Section 3.3, Figure 1 caption, and visual region.",
                        },
                    )
                step["n"] += 1
                if step["n"] == 1:
                    return _json_chat_response(
                        "e1",
                        {
                            "call": {
                                "action": "inspect_visual_region",
                                "version_id": doc.version_id,
                                "page": 1,
                                "bbox": [20.123, 30.456, 360.789, 120.321],
                                "question": "Does Figure 1 show F5-TTS feeding the audio pool?",
                            },
                            "reason": "Inspect Figure 1 flowchart arrows.",
                        },
                    )
                # Extract the generated `VIS_p1_...` ID from the wire prompt!
                import re
                m = re.search(r"VIS_p1_[0-9a-f]{10}", body_txt)
                assert m is not None, f"VIS_p1_... missing in Round 2 prompt: {body_txt[:500]}"
                vis_id = m.group(0)
                vis_id_seen.append(vis_id)
                return _json_chat_response(
                    "e2",
                    {
                        "call": {
                            "action": "submit",
                            "version_id": doc.version_id,
                            "proposals": [
                                {
                                    "subject": "Figure 1 & Section 3.3",
                                    "text": "图 1 流程图与 3.3 节确认使用 F5-TTS 生成合成语音数据。",
                                    "sentence_ids": [grouped_sid],
                                    "reference_entry_ids": [f5_ref_id],
                                    "semantics": {
                                        "object": "F5-TTS generated synthetic speech",
                                        "operation": "use",
                                        "purpose": "dataset_generation",
                                        "modification": "none",
                                        "scope": "SpeechEval dataset generation",
                                        "evidence_ids": [grouped_sid, fig_cid, vis_id],
                                    },
                                }
                            ],
                        }
                    },
                )

            async with httpx.AsyncClient(transport=httpx.MockTransport(prod_handler)) as hcli:
                oai_cli = build_openai_client(
                    api_key="sk-test",
                    base_url="https://models.sjtu.edu.cn/api/v1",
                    http_client=hcli,
                )
                gw = OpenAICompatibleGateway(
                    contract.model, store, client=oai_cli, retry_backoff_seconds=0.0
                )
                try:
                    outcome = await investigate_edge(
                        study_id=sid,
                        edge=deps.edge.model_copy(
                            update={"chronology": "strict_post_publication", "overlap": "no_overlap_found"}
                        ),
                        target_work=deps.target_work,
                        citing_work=deps.citing_work,
                        contributions=deps.contributions,
                        target_evidences=[
                            Evidence(
                                evidence_id="ev:contrib:f5",
                                kind="work_contribution",
                                work_id="W4412945617",
                                version_id="ver:f5:2024",
                                locator=EvidenceLocator(kind="metadata_record", note="F5-TTS"),
                                quote="F5-TTS flow matching TTS model",
                            )
                        ],
                        registered_docs={doc.version_id: doc},
                        registered_versions={
                            doc.version_id: WorkVersion(
                                version_id=doc.version_id,
                                work_id="W7166804802",
                                publication_stage="published",
                                date_range=DateRange(date_from="2026-01-01", date_to="2026-01-01"),
                            )
                        },
                        gateway=gw,
                        store=store,
                        enable_level_c_visual=True,
                        pdf_paths_by_version={doc.version_id: pdf_path},
                    )
                finally:
                    await gw.aclose()

            self.assertEqual(len(outcome.publication.published_claim_ids), 1)
            self.assertIsNotNone(outcome.claims[0].semantics)
            vis_evs = [e for e in outcome.evidence if e.kind == "visual_region"]
            self.assertEqual(len(vis_evs), 1)
            vis_ev = vis_evs[0]

            # Offline bit-exact re-render passes, and fails on tampered region_sha256!
            self.assertIsNone(verify_pdf_evidence_against_file(vis_ev, pdf_path))
            tampered = vis_ev.model_copy(
                update={"locator": vis_ev.locator.model_copy(update={"region_sha256": "0" * 64})}
            )
            fail = verify_pdf_evidence_against_file(tampered, pdf_path)
            self.assertIsNotNone(fail)
            assert fail is not None
            self.assertEqual(fail.error_kind, "visual_region_hash_mismatch")

            # Verify Tier-2 `tool_executions` recorded `inspect_visual_region` in StudyStore!
            tools_stored = store.list_tool_executions(sid, edge_id=deps.edge.edge_id)
            self.assertEqual(len(tools_stored), 1)
            self.assertEqual(tools_stored[0].tool_name, "inspect_visual_region")

            # Retracting `vis_ev` alongside text evidences withdraws claim cleanly when sole support
            sole_vis_claim = Claim(
                claim_id="claim:vis_only",
                edge_id=outcome.edge.edge_id,
                subject="Figure 1",
                action="reuse_resource",
                object="F5-TTS",
                scope="SpeechEval",
                sentiment="neutral",
                text="图 1 使用 F5-TTS。",
                support_sets=[["ev:contrib:f5", f"ev:ref:{deps.edge.edge_id}:{doc.version_id}:{f5_ref_id}", vis_ev.evidence_id]],
            )
            pub_ret = evaluate_publication(
                claims=[sole_vis_claim],
                evidence=outcome.evidence,
                edges=[outcome.edge],
                removed_evidence_ids=[vis_ev.evidence_id],
            )
            self.assertEqual(pub_ret.published_claim_ids, [])
            self.assertEqual(pub_ret.claims[0].status, "withdrawn")

    async def test_c3_sqlite_three_tier_ledger_resume_429_and_shared_hard_budget(
        self,
    ) -> None:
        """C3 Ledger & Budget Gate on the Single Converged Runtime:
        1. HTTP requests, tool executions, and academic decisions persist in SQLite `StudyStore`
           with exact foreign-key correlation.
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

            doc, deps, grouped_sid, _limit_sid, fig_cid, f5_ref_id, _ = (
                self._build_speecheval_fixture()
            )
            deps.store = store
            deps.study_id = study_id

            wire_calls = {"n": 0}

            def mock_handler(request: httpx.Request) -> httpx.Response:
                wire_calls["n"] += 1
                n = wire_calls["n"]
                if n == 1:
                    return httpx.Response(
                        429,
                        json={"error": {"message": "Rate limit 10 RPM exceeded"}},
                    )
                if n == 2:
                    return _json_chat_response(
                        "cmpl_1",
                        {
                            "call": {
                                "action": "read_passages",
                                "version_id": doc.version_id,
                                "pages": [2],
                            }
                        },
                        pt=310,
                        ct=25,
                    )
                if n == 3:
                    return _json_chat_response(
                        "cmpl_2",
                        {
                            "call": {
                                "action": "submit",
                                "version_id": doc.version_id,
                                "proposals": [
                                    {
                                        "subject": "Section 3.3 & Figure 1",
                                        "text": "使用 F5-TTS 生成合成语音数据。",
                                        "sentence_ids": [grouped_sid],
                                        "reference_entry_ids": [f5_ref_id],
                                        "semantics": {
                                            "object": "F5-TTS synthetic speech",
                                            "operation": "use",
                                            "purpose": "dataset_generation",
                                            "modification": "none",
                                            "scope": "SpeechEval dataset generation",
                                            "evidence_ids": [grouped_sid, fig_cid],
                                        },
                                    }
                                ],
                            }
                        },
                        pt=620,
                        ct=90,
                    )
                return _json_chat_response(
                    "cmpl_3",
                    {
                        "verdict": "SUPPORTED",
                        "counterexample": None,
                        "strongest_alternative_reading": None,
                        "reason": "Confirmed by Figure 1 caption and Section 3.3.",
                    },
                    pt=410,
                    ct=40,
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
                cli = build_openai_client(
                    api_key="sk-secret-test-key-123456",
                    base_url="https://models.sjtu.edu.cn/api/v1",
                    http_client=http_cli,
                )
                try:
                    res1 = await investigate_citation(
                        deps,
                        initial_prompt="Investigate SpeechEval citation of F5-TTS.",
                        explorer_client=cli,
                        verifier_client=cli,
                        transport_recorder=rec,
                        request_limit=4,
                    )
                finally:
                    await cli.close()

            self.assertEqual(len(res1.proposals), 1)
            self.assertEqual(wire_calls["n"], 4)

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
            self.assertEqual(store.get_budget_snapshot(study_id).used_input_tokens, 310 + 620 + 410)

            # 2. Checkpoint Resume with zero wire hits & zero double-billing
            study_resume = "study_c3_resume"
            store.init_or_load_study(study_resume, contract)
            _d2, deps2, *_ = self._build_speecheval_fixture()
            deps2.store = store
            deps2.study_id = study_resume
            seq_ok = {"n": 1}

            def ok_only_handler(req: httpx.Request) -> httpx.Response:
                seq_ok["n"] += 1
                saved = wire_calls["n"]
                wire_calls["n"] = seq_ok["n"] - 1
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
                c_a = build_openai_client(api_key="sk-test", base_url="https://models.sjtu.edu.cn/api/v1", http_client=cli_a)
                try:
                    await investigate_citation(
                        deps2,
                        initial_prompt="Resume test prompt.",
                        explorer_client=c_a,
                        verifier_client=c_a,
                        transport_recorder=rec_first,
                        request_limit=4,
                    )
                finally:
                    await c_a.close()
            snap_after_first = store.get_budget_snapshot(study_resume)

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
                c_b = build_openai_client(api_key="sk-test", base_url="https://models.sjtu.edu.cn/api/v1", http_client=cli_b)
                try:
                    res_resumed = await investigate_citation(
                        deps3,
                        initial_prompt="Resume test prompt.",
                        explorer_client=c_b,
                        verifier_client=c_b,
                        transport_recorder=rec_resume,
                        request_limit=4,
                    )
                finally:
                    await c_b.close()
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
                c_c = build_openai_client(api_key="sk-test", base_url="https://models.sjtu.edu.cn/api/v1", http_client=cli_c)
                try:
                    with self.assertRaises(RuntimeError):
                        await investigate_citation(
                            deps_crash,
                            initial_prompt="Crash test prompt.",
                            explorer_client=c_c,
                            transport_recorder=rec_crash,
                            request_limit=3,
                        )
                finally:
                    await c_c.close()
            self.assertEqual(store.list_llm_requests(study_crash)[0].status, "in_flight")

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
                c_c2 = build_openai_client(api_key="sk-test", base_url="https://models.sjtu.edu.cn/api/v1", http_client=cli_c2)
                try:
                    res_halted = await investigate_citation(
                        deps_crash2,
                        initial_prompt="Crash test prompt.",
                        explorer_client=c_c2,
                        transport_recorder=rec_crash2,
                        request_limit=3,
                    )
                finally:
                    await c_c2.close()
            self.assertTrue(res_halted.abstained)
            self.assertEqual(res_halted.stop_reason, "budget_exhausted")
            self.assertEqual(store.list_llm_requests(study_crash)[0].status, "needs_reconciliation")

            # 4. Shared per-edge hard budget blocks follow-up budget refill (`request_limit=2` used in Turn 1+2)
            doc_b, deps_b, g_sid_b, _lb, _fc_b, ref_b, _ = self._build_speecheval_fixture()
            calls_b = {"n": 0}

            def exhausted_handler(_req: httpx.Request) -> httpx.Response:
                calls_b["n"] += 1
                if calls_b["n"] == 1:
                    return _json_chat_response(
                        "ex1",
                        {
                            "call": {
                                "action": "read_passages",
                                "version_id": doc_b.version_id,
                                "pages": [2],
                            }
                        },
                    )
                if calls_b["n"] == 2:
                    return _json_chat_response(
                        "ex2",
                        {
                            "call": {
                                "action": "submit",
                                "version_id": doc_b.version_id,
                                "proposals": [
                                    {
                                        "subject": "Section 3.3",
                                        "text": "使用 F5-TTS。",
                                        "sentence_ids": [g_sid_b],
                                        "reference_entry_ids": [ref_b],
                                        "semantics": {
                                            "object": "F5-TTS",
                                            "operation": "use",
                                            "purpose": "dataset_generation",
                                            "modification": "none",
                                            "scope": "SpeechEval",
                                            "evidence_ids": [g_sid_b],
                                        },
                                    }
                                ],
                            }
                        },
                    )
                raise AssertionError("Follow-up refilled budget beyond request_limit=2!")

            rec_ex = AuditedTransportRecorder(inner_transport=httpx.MockTransport(exhausted_handler))
            async with rec_ex.build_httpx_client() as cli_ex_h:
                c_ex = build_openai_client(api_key="sk-test", base_url="https://models.sjtu.edu.cn/api/v1", http_client=cli_ex_h)
                try:
                    await investigate_citation(
                        deps_b,
                        initial_prompt="No budget refill test.",
                        explorer_client=c_ex,
                        transport_recorder=rec_ex,
                        request_limit=2,
                        enable_directed_gap_followup=True,
                    )
                finally:
                    await c_ex.close()
            self.assertEqual(calls_b["n"], 2)
            assert deps_b.budget_controller is not None
            self.assertEqual(deps_b.budget_controller.remaining_explorer_requests, 0)


if __name__ == "__main__":
    unittest.main()
