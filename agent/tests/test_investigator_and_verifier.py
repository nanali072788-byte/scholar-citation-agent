"""Domain tests for `agent/investigator.py` and `agent/verifier.py`."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pymupdf

from agent.bibliography import bind_target_reference
from agent.contracts import BudgetConfig, CitationEdge, Contribution, DateRange, Evidence, EvidenceLocator, Work, WorkVersion
from agent.investigator import investigate_paper
from agent.ledger import StudyLedger
from agent.llm import EndpointConfig, GatewayConfig, LLMGateway
from agent.parser import parse_pdf_document
from agent.run import investigate_edge_clean
from agent.verifier import (
    L4ExtractedEvaluation,
    L4VerifierOutput,
    _has_quantitative_comparison_risk,
    _has_unbound_metric_numbers,
    _sanitize_internal_placeholders,
    _subject_conflicts_with_target,
    verify_investigation_findings,
)


class _FakeResp:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def model_dump(self, mode: str = "json") -> dict:
        return self._payload


class _SequencedClient:
    def __init__(self, payloads: list[dict]) -> None:
        self.calls: list[dict] = []
        self._payloads = list(payloads)

        async def _create(**kwargs):
            self.calls.append(kwargs)
            return _FakeResp(self._payloads.pop(0))

        self.chat = type("Chat", (), {"completions": type("Comp", (), {"create": staticmethod(_create)})()})()

    async def close(self) -> None:
        pass


class TestInvestigatorAndVerifier(unittest.IsolatedAsyncioTestCase):
    async def test_append_only_prefix_grounding_retry_and_l4_restrict_fill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "citing.pdf"
            pdf = pymupdf.open()
            p1 = pdf.new_page()
            p1.insert_text(
                (50, 70),
                "System Paper\n"
                "We adopt AlphaNet [1], a state-of-the-art model, and replace its decoder with our streaming module.\n"
                "In Table 1 we also compare against vanilla AlphaNet [1] as a baseline.\n",
            )
            p2 = pdf.new_page()
            p2.insert_textbox(
                pymupdf.Rect(40, 110, 550, 760),
                "References\n\n[1] Jane Doe. 2024. AlphaNet: Fast Synthesis. In Proc. ACL.\n",
                fontsize=12,
            )
            pdf.save(str(pdf_path))
            pdf.close()

            target = Work(work_id="W1", title="AlphaNet: Fast Synthesis", authors=["Jane Doe"], year=2024, role="target")
            citing = Work(work_id="W2", title="System Paper", authors=["Bob Lee"], year=2025, role="citing")
            doc = parse_pdf_document(pdf_path, work_id="W2", version_id="v1")
            binding = bind_target_reference(doc, target)

            # Turn 1: bad quote triggers grounding tail retry; Turn 2: valid quote + redundant mention;
            # Turn 3 (L4): RESTRICT_SCOPE omitting revised_semantics -> triggers fast auto-fill Turn 4!
            bad_submit = {
                "claims": [
                    {
                        "object": "AlphaNet",
                        "operation": "adapt",
                        "purpose": "proposed_system_backbone",
                        "modification": "partial_component",
                        "scope": "Method",
                        "statement_zh": "该论文改造了 AlphaNet 的解码器。",
                        "evidence_quotes": [{"page": 1, "quote": "This completely fabricated quote does not exist"}],
                    }
                ]
            }
            good_submit = {
                "claims": [
                    {
                        "object": "AlphaNet",
                        "operation": "adapt",
                        "purpose": "proposed_system_backbone",
                        "modification": "partial_component",
                        "evaluation": {"polarity": "positive", "target": "target_work", "basis": "state-of-the-art"},
                        "scope": "Method",
                        "statement_zh": "该论文采用 state-of-the-art 模型 AlphaNet 并替换其解码器。",
                        "evidence_quotes": [{"page": 1, "quote": "We adopt AlphaNet [1], a state-of-the-art model, and replace its decoder with our streaming module."}],
                    },
                    {
                        "object": "AlphaNet",
                        "operation": "mention",
                        "purpose": "literature_context",
                        "modification": "not_applicable",
                        "scope": "Intro",
                        "statement_zh": "该论文提及 AlphaNet。",
                        "evidence_quotes": [{"page": 1, "quote": "In Table 1 we also compare against vanilla AlphaNet [1] as a baseline."}],
                    },
                ]
            }
            l4_incomplete = {
                "verdict": "RESTRICT_SCOPE",
                "reason": "Narrow statement slightly.",
                "extracted_evaluation": {
                    "polarity": "positive",
                    "phrase_verbatim": "state-of-the-art",
                    "subject_verbatim": "AlphaNet",
                    "alignment": "target_only",
                    "is_objective_ranking": False,
                    "attribution_type": "explicit",
                    "evidence_page": 1,
                },
            }
            l4_filled = {
                "verdict": "RESTRICT_SCOPE",
                "reason": "Narrow statement slightly.",
                "revised_semantics": {
                    "object": "AlphaNet",
                    "operation": "adapt",
                    "purpose": "proposed_system_backbone",
                    "modification": "partial_component",
                    "evaluation": {"polarity": "positive", "target": "target_work", "basis": "state-of-the-art"},
                    "scope": "Method section",
                },
                "revised_statement_zh": "该论文将 AlphaNet 作为骨干模型并称其为 state-of-the-art，替换了其解码器为流式模块。",
            }

            client = _SequencedClient(
                [
                    {
                        "choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(bad_submit)}}]}}],
                        "usage": {"prompt_tokens": 500, "completion_tokens": 50},
                    },
                    {
                        "choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(good_submit)}}]}}],
                        "usage": {"prompt_tokens": 600, "completion_tokens": 80, "prompt_tokens_details": {"cached_tokens": 490}},
                    },
                    {
                        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(l4_incomplete)}}],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 25},
                    },
                    {
                        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(l4_filled)}}],
                        "usage": {"prompt_tokens": 250, "completion_tokens": 55},
                    },
                ]
            )
            ledger = StudyLedger(Path(tmp) / "led.sqlite3")
            ledger.init_ephemeral_study(
                "s1",
                BudgetConfig(
                    max_llm_requests=20,
                    reserved_l4_review_requests=0,
                    reserved_report_synthesis_requests=0,
                ),
            )
            gw = LLMGateway(
                GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")),
                ledger,
                study_id="s1",
                text_client=client,  # type: ignore[arg-type]
            )

            inv = await investigate_paper(
                edge_id="edge:W1<-W2",
                target=target,
                citing=citing,
                doc=doc,
                binding=binding,
                gateway=gw,
                ledger=ledger,
                study_id="s1",
                aliases=["AlphaNet"],
            )
            self.assertEqual(inv.status, "submitted")
            self.assertEqual(len(inv.telemetry), 2)
            # Prefix immutability: turn 1 & turn 2 share identical system, initial user, and tools array!
            self.assertEqual(client.calls[0]["messages"][:2], client.calls[1]["messages"][:2])
            self.assertEqual(client.calls[0]["tools"], client.calls[1]["tools"])

            ver = await verify_investigation_findings(
                investigation=inv, target=target, citing=citing, doc=doc, gateway=gw
            )
            # Redundant neutral `mention` is automatically suppressed when `extend` is approved!
            self.assertEqual(len(ver), 1)
            self.assertTrue(ver[0].approved)
            self.assertTrue(ver[0].l4_revision_applied)
            self.assertEqual(ver[0].action, "extend")
            self.assertEqual(ver[0].sentiment, "positive")
            self.assertEqual(ver[0].l4_verdict, "RESTRICT_SCOPE")

    async def test_restrict_scope_revision_publishes_end_to_end_and_equal_budget_packs_pages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "long_citing.pdf"
            pdf = pymupdf.open()
            for p_idx in range(1, 7):
                pg = pdf.new_page()
                if p_idx == 1:
                    pg.insert_textbox(
                        pymupdf.Rect(50, 50, 540, 760),
                        "System Comparison Paper\nBob Lee\nAbstract\n"
                        + ("General background on synthesis models. " * 20)
                        + "\nWe compare against AlphaNet [1] as a baseline in Table 1.\n",
                    )
                elif p_idx == 6:
                    pg.insert_textbox(
                        pymupdf.Rect(50, 50, 540, 760),
                        "References\n[1] Jane Doe. 2024. AlphaNet: Fast Synthesis.\n",
                    )
                else:
                    pg.insert_textbox(
                        pymupdf.Rect(50, 50, 540, 760),
                        f"Section {p_idx}\n" + (f"Detailed methodology paragraph {p_idx} discussing encoder layers and training schedules. " * 30),
                    )
            pdf.save(str(pdf_path))
            pdf.close()

            target = Work(work_id="W1", title="AlphaNet: Fast Synthesis", authors=["Jane Doe"], year=2024, role="target")
            citing = Work(work_id="W2", title="System Comparison Paper", authors=["Bob Lee"], year=2025, role="citing")
            ver_obj = WorkVersion(
                version_id="v1",
                work_id="W2",
                date_range=DateRange(date_from="2025-05-01", date_to="2025-05-01", date_basis="exact_day"),
            )
            doc = parse_pdf_document(pdf_path, work_id="W2", version_id="v1")
            binding = bind_target_reference(doc, target)

            submit_compare = {
                "claims": [
                    {
                        "object": "AlphaNet",
                        "operation": "compare",
                        "purpose": "experimental_baseline",
                        "modification": "none",
                        "evaluation": {"polarity": "positive", "target": "target_work", "basis": "implied baseline"},
                        "scope": "Table 1",
                        "statement_zh": "该论文将 AlphaNet 作为基线进行对比，隐含认可其性能。",
                        "evidence_quotes": [{"page": 1, "quote": "We compare against AlphaNet [1] as a baseline in Table 1."}],
                    }
                ]
            }
            l4_restrict_empty = {
                "verdict": "RESTRICT_SCOPE",
                "reason": "Remove unsupported implied praise.",
                "extracted_evaluation": {
                    "polarity": "none",
                    "phrase_verbatim": None,
                    "subject_verbatim": None,
                    "alignment": "none",
                    "is_objective_ranking": False,
                    "attribution_type": "none",
                    "evidence_page": None,
                },
            }
            l4_restrict_fill = {
                "revised_semantics": {
                    "object": "AlphaNet",
                    "operation": "compare",
                    "purpose": "experimental_baseline",
                    "modification": "none",
                    "evaluation": {"polarity": "none"},
                    "scope": "Table 1",
                },
                "revised_statement_zh": "该论文在 Table 1 中将 AlphaNet 作为实验对比基线。",
            }

            client = _SequencedClient(
                [
                    {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(submit_compare)}}]}}], "usage": {"prompt_tokens": 900, "completion_tokens": 80}},
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(l4_restrict_empty)}}], "usage": {"prompt_tokens": 300, "completion_tokens": 25}},
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(l4_restrict_fill)}}], "usage": {"prompt_tokens": 320, "completion_tokens": 60}},
                    # Group A (`fixed_window`) vs Group B (`equal_budget_window`) static prompt comparison
                    {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "ca", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(submit_compare)}}]}}], "usage": {"prompt_tokens": 500, "completion_tokens": 60}},
                    {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "cb", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(submit_compare)}}]}}], "usage": {"prompt_tokens": 2500, "completion_tokens": 60}},
                ]
            )
            ledger = StudyLedger(Path(tmp) / "led2.sqlite3")
            ledger.init_ephemeral_study(
                "s2",
                BudgetConfig(max_llm_requests=30, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0),
            )
            gw = LLMGateway(
                GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")),
                ledger,
                study_id="s2",
                text_client=client,  # type: ignore[arg-type]
            )

            edge = CitationEdge(
                edge_id="edge:W1<-W2",
                target_work_id="W1",
                citing_work_id="W2",
                version_ids=["v1"],
                access="ok",
                chronology="strict_post_publication",
                overlap="no_overlap_found",
            )
            t_ev = Evidence(
                evidence_id="ev:contrib:W1:1",
                kind="work_contribution",
                work_id="W1",
                locator=EvidenceLocator(kind="metadata_record"),
                quote="AlphaNet",
                verified=True,
            )
            outcome = await investigate_edge_clean(
                study_id="s2",
                edge=edge,
                target_work=target,
                citing_work=citing,
                citing_version=ver_obj,
                doc=doc,
                contributions=[Contribution(contribution_id="c1", work_id="W1", name="AlphaNet", aliases=["AlphaNet"], evidence_ids=["ev:contrib:W1:1"])],
                target_evidences=[t_ev],
                gateway=gw,
                ledger=ledger,
                enable_l4_verifier=True,
            )
            # RESTRICT_SCOPE revision MUST close cleanly and PUBLISH (not abstain as l4_unresolved:RESTRICT_SCOPE!)
            self.assertEqual(len(outcome.claims), 1)
            cl = outcome.claims[0]
            self.assertEqual(cl.status, "published")
            self.assertEqual(cl.action, "compare")
            self.assertEqual(cl.sentiment, "neutral")
            self.assertEqual(cl.text, "该论文在 Table 1 中将 AlphaNet 作为实验对比基线。")
            l4_verdicts = [r.verdict for r in cl.review if r.layer == "L4_semantic"]
            self.assertEqual(l4_verdicts, ["RESTRICT_SCOPE", "SUPPORTED"])

            # Verify Group B (`equal_budget_window`) packs substantially more static page context than Group A (`fixed_window`)
            await investigate_paper(
                edge_id="edge:W1<-W2:A",
                target=target,
                citing=citing,
                doc=doc,
                binding=binding,
                gateway=gw,
                ledger=ledger,
                study_id="s2",
                allow_exploration_tools=False,
                static_window_token_budget=None,
            )
            await investigate_paper(
                edge_id="edge:W1<-W2:B",
                target=target,
                citing=citing,
                doc=doc,
                binding=binding,
                gateway=gw,
                ledger=ledger,
                study_id="s2",
                allow_exploration_tools=False,
                static_window_token_budget=8000,
            )
            prompt_a = client.calls[3]["messages"][1]["content"]
            prompt_b = client.calls[4]["messages"][1]["content"]
            self.assertGreater(len(prompt_b), len(prompt_a) + 2000)
            self.assertIn("Additional Static Context Pages", prompt_b)

    async def test_truncated_conference_pdf_switches_to_arxiv_and_locks_single_version_sha(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            cache_dir.mkdir()
            # Primary conference PDF omits References section completely (like truncated proceedings PDFs)
            conf_pdf_path = Path(tmp) / "conf_no_refs.pdf"
            pdf1 = pymupdf.open()
            p1 = pdf1.new_page()
            p1.insert_text(
                (50, 70),
                "Structured Query Parsing via Prompting\nAlice Zhang, Bob Senior\nMIT CSAIL\n"
                "We build directly upon AlphaNet (Doe et al., 2024) as our core graph encoder.\n",
            )
            pdf1.save(str(conf_pdf_path))
            pdf1.close()

            # Alternate arXiv preprint cached locally under its URL hash with full References
            arx_url = "https://arxiv.org/pdf/2405.12345.pdf"
            arx_key = hashlib.sha256(arx_url.encode("utf-8")).hexdigest()
            arx_pdf_path = cache_dir / f"{arx_key}.pdf"
            pdf2 = pymupdf.open()
            ap1 = pdf2.new_page()
            ap1.insert_text(
                (50, 70),
                "arXiv:2405.12345v1 [cs.CL] 20 May 2025\n"
                "Structured Query Parsing via Prompting\nAlice Zhang, Bob Senior, IEEE Fellow\nMIT CSAIL\n"
                "We build directly upon AlphaNet [1] as our core graph encoder.\n",
            )
            ap2 = pdf2.new_page()
            ap2.insert_text((50, 70), "References\n[1] Jane Doe. 2024. AlphaNet: Fast Synthesis.\n")
            pdf2.save(str(arx_pdf_path))
            pdf2.close()

            target = Work(work_id="W1", title="AlphaNet: Fast Synthesis", authors=["Jane Doe"], year=2024, role="target")
            citing = Work(
                work_id="W2",
                title="Structured Query Parsing via Prompting",
                authors=["Alice Zhang", "Bob Senior"],
                year=2025,
                role="citing",
            )
            conf_ver = WorkVersion(
                version_id="ver:W2:2025",
                work_id="W2",
                source_url="https://proceedings.neurips.cc/paper/2025/Paper-Conference.pdf",
                date_range=DateRange(date_from="2025-12-01", date_to="2025-12-01", date_basis="exact_day"),
            )
            conf_doc = parse_pdf_document(conf_pdf_path, work_id="W2", version_id="ver:W2:2025")
            arx_sha = hashlib.sha256(arx_pdf_path.read_bytes()).hexdigest()

            submit_adopt = {
                "claims": [
                    {
                        "object": "AlphaNet",
                        "operation": "use",
                        "purpose": "proposed_system_backbone",
                        "modification": "none",
                        "scope": "Method",
                        "statement_zh": "该论文直接采用 AlphaNet 作为核心图编码器。",
                        "evidence_quotes": [{"page": 1, "quote": "We build directly upon AlphaNet [1] as our core graph encoder."}],
                    }
                ]
            }
            client = _SequencedClient(
                [
                    {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(submit_adopt)}}]}}], "usage": {"prompt_tokens": 400, "completion_tokens": 50}},
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                        "verdict": "SUPPORTED",
                        "reason": "Exact backbone adoption.",
                        "extracted_evaluation": {
                            "polarity": "none",
                            "phrase_verbatim": None,
                            "subject_verbatim": None,
                            "alignment": "none",
                            "is_objective_ranking": False,
                            "attribution_type": "none",
                            "evidence_page": None,
                        },
                    })}}], "usage": {"prompt_tokens": 200, "completion_tokens": 20}},
                ]
            )
            ledger = StudyLedger(Path(tmp) / "led_alt.sqlite3")
            ledger.init_ephemeral_study("s_alt", BudgetConfig(max_llm_requests=10, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw = LLMGateway(GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")), ledger, study_id="s_alt", text_client=client)  # type: ignore[arg-type]

            edge = CitationEdge(
                edge_id="edge:W1<-W2",
                target_work_id="W1",
                citing_work_id="W2",
                version_ids=["ver:W2:2025"],
                access="ok",
                chronology="strict_post_publication",
                overlap="no_overlap_found",
            )
            t_ev = Evidence(evidence_id="ev:contrib:W1:1", kind="work_contribution", work_id="W1", locator=EvidenceLocator(kind="metadata_record"), quote="AlphaNet", verified=True)

            outcome = await investigate_edge_clean(
                study_id="s_alt",
                edge=edge,
                target_work=target,
                citing_work=citing,
                citing_version=conf_ver,
                doc=conf_doc,
                contributions=[Contribution(contribution_id="c1", work_id="W1", name="AlphaNet", aliases=["AlphaNet"], evidence_ids=["ev:contrib:W1:1"])],
                target_evidences=[t_ev],
                gateway=gw,
                ledger=ledger,
                raw_citing_row={"id": "W2", "arxiv_id": "2405.12345"},
                allow_network=False,
                cache_dir=cache_dir,
            )
            self.assertEqual(outcome.edge.binding, "bound")
            self.assertEqual(outcome.edge.version_ids, ["arXiv:2405.12345v1"])
            self.assertIsNotNone(outcome.citing_version)
            assert outcome.citing_version is not None
            self.assertEqual(outcome.citing_version.version_id, "arXiv:2405.12345v1")
            self.assertTrue(any(e.action == "switch_to_alternate_version" for e in outcome.events))
            self.assertEqual(len(outcome.claims), 1)
            self.assertEqual(outcome.claims[0].status, "published")

            # CRITICAL INVARIANT: zero version_id or content_sha256 leakage from discarded conference PDF!
            citing_evs = [ev for ev in outcome.evidence if ev.work_id == "W2"]
            self.assertTrue(all(ev.version_id == "arXiv:2405.12345v1" for ev in citing_evs))
            citing_pdf_shas = {ev.content_sha256 for ev in outcome.evidence if ev.content_sha256}
            self.assertEqual(citing_pdf_shas, {arx_sha})

    async def test_l4_verifier_downgrades_cross_sentence_baseline_praise_misattribution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "multi_baseline.pdf"
            pdf = pymupdf.open()
            p1 = pdf.new_page()
            p1.insert_text(
                (50, 70),
                "Parser Comparison Study\n"
                "Our model achieves 2.1% higher accuracy than the strong baseline MethodA + RoBERTa. "
                "Similarly, the accuracy of the SOTA model AlphaNet [1] is surpassed by our approach on the benchmark.\n",
            )
            p2 = pdf.new_page()
            p2.insert_textbox(
                pymupdf.Rect(40, 110, 550, 760),
                "References\n\n[1] Jane Doe. 2024. AlphaNet: Fast Synthesis. In Proc. ACL.\n",
                fontsize=12,
            )
            pdf.save(str(pdf_path))
            pdf.close()

            target = Work(work_id="W1", title="AlphaNet: Fast Synthesis", authors=["Jane Doe"], year=2024, role="target")
            citing = Work(work_id="W2", title="Parser Comparison Study", authors=["Bob Lee"], year=2025, role="citing")
            ver_obj = WorkVersion(version_id="v1", work_id="W2", date_range=DateRange(date_from="2025-05-01", date_to="2025-05-01", date_basis="exact_day"))
            doc = parse_pdf_document(pdf_path, work_id="W2", version_id="v1")

            # Initial Explorer wrongly attributes "strong baseline" + "SOTA" as positive evaluation of AlphaNet
            wrong_praise_submit = {
                "claims": [
                    {
                        "object": "AlphaNet",
                        "operation": "compare",
                        "purpose": "experimental_baseline",
                        "modification": "none",
                        "evaluation": {"polarity": "positive", "target": "target_work", "basis": "strong baseline and SOTA model"},
                        "scope": "Experiments",
                        "statement_zh": "该论文称 AlphaNet 为强基线和 SOTA 模型并进行对比。",
                        "evidence_quotes": [
                            {
                                "page": 1,
                                "quote": "Our model achieves 2.1% higher accuracy than the strong baseline MethodA + RoBERTa. Similarly, the accuracy of the SOTA model AlphaNet [1] is surpassed by our approach on the benchmark.",
                            }
                        ],
                    }
                ]
            }
            l4_downgrade = {
                "verdict": "RESTRICT_SCOPE",
                "reason": "'strong baseline' modifies MethodA + RoBERTa, not AlphaNet; 'SOTA model' is an objective leaderboard status, not subjective praise.",
                "extracted_evaluation": {
                    "polarity": "positive",
                    "phrase_verbatim": "strong baseline",
                    "subject_verbatim": "MethodA + RoBERTa",
                    "alignment": "other_work_or_baseline",
                    "is_objective_ranking": False,
                    "attribution_type": "explicit",
                    "evidence_page": 1,
                },
                "revised_semantics": {
                    "object": "AlphaNet",
                    "operation": "compare",
                    "purpose": "experimental_baseline",
                    "modification": "none",
                    "evaluation": None,
                    "scope": "Experiments",
                },
                "revised_statement_zh": "该论文在基准实验中将作为此前 SOTA 模型的 AlphaNet 列为对比基线。",
            }

            client = _SequencedClient(
                [
                    {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(wrong_praise_submit)}}]}}], "usage": {"prompt_tokens": 500, "completion_tokens": 80}},
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(l4_downgrade)}}], "usage": {"prompt_tokens": 300, "completion_tokens": 90}},
                ]
            )
            ledger = StudyLedger(Path(tmp) / "led_l4.sqlite3")
            ledger.init_ephemeral_study("s_l4", BudgetConfig(max_llm_requests=10, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw = LLMGateway(GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")), ledger, study_id="s_l4", text_client=client)  # type: ignore[arg-type]

            edge = CitationEdge(
                edge_id="edge:W1<-W2",
                target_work_id="W1",
                citing_work_id="W2",
                version_ids=["v1"],
                access="ok",
                chronology="strict_post_publication",
                overlap="no_overlap_found",
            )
            t_ev = Evidence(evidence_id="ev:contrib:W1:1", kind="work_contribution", work_id="W1", locator=EvidenceLocator(kind="metadata_record"), quote="AlphaNet", verified=True)

            outcome = await investigate_edge_clean(
                study_id="s_l4",
                edge=edge,
                target_work=target,
                citing_work=citing,
                citing_version=ver_obj,
                doc=doc,
                contributions=[Contribution(contribution_id="c1", work_id="W1", name="AlphaNet", aliases=["AlphaNet"], evidence_ids=["ev:contrib:W1:1"])],
                target_evidences=[t_ev],
                gateway=gw,
                ledger=ledger,
                enable_l4_verifier=True,
            )
            self.assertEqual(len(outcome.claims), 1)
            cl = outcome.claims[0]
            self.assertEqual(cl.status, "published")
            self.assertEqual(cl.action, "compare")
            self.assertEqual(cl.sentiment, "neutral")
            self.assertIsNone(cl.semantics.evaluation if cl.semantics else None)

    async def test_phase2_blind_l4_withholds_explorer_eval_and_enforces_deterministic_gate(self) -> None:
        """Phase 2 regression: blind L4 prompt, deterministic grounding & alignment gates, neutral rewrite, and hetero L4 endpoint."""
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "phase2_citing.pdf"
            pdf = pymupdf.open()
            p1 = pdf.new_page()
            p1.insert_textbox(
                pymupdf.Rect(40, 40, 550, 760),
                "Comparative Study\nBob Lee\n"
                "Our model outperforms the strong baseline MethodA + RoBERTa by 2.1 points. "
                "Similarly, the accuracy of AlphaNet [1], a prior SOTA model on Benchmark B, is 75.1%. "
                "In Section 4 we also praise AlphaNet [1] as a remarkably efficient architecture.\n",
            )
            p2 = pdf.new_page()
            p2.insert_textbox(
                pymupdf.Rect(40, 110, 550, 760),
                "References\n\n[1] Jane Doe. 2024. AlphaNet: Fast Synthesis. In Proc. ACL.\n",
                fontsize=12,
            )
            pdf.save(str(pdf_path))
            pdf.close()

            target = Work(work_id="W1", title="AlphaNet: Fast Synthesis", authors=["Jane Doe"], year=2024, role="target")
            citing = Work(work_id="W2", title="Comparative Study", authors=["Bob Lee"], year=2025, role="citing")
            ver_obj = WorkVersion(
                version_id="v1",
                work_id="W2",
                date_range=DateRange(date_from="2025-05-01", date_to="2025-05-01", date_basis="exact_day"),
            )
            doc = parse_pdf_document(pdf_path, work_id="W2", version_id="v1")
            edge = CitationEdge(
                edge_id="edge:W1<-W2",
                target_work_id="W1",
                citing_work_id="W2",
                version_ids=["v1"],
                access="ok",
                chronology="strict_post_publication",
                overlap="no_overlap_found",
            )
            t_ev = Evidence(
                evidence_id="ev:contrib:W1:1",
                kind="work_contribution",
                work_id="W1",
                locator=EvidenceLocator(kind="metadata_record"),
                quote="AlphaNet",
                verified=True,
            )

            # 4 candidate claims testing:
            # (1) alignment="other_work_or_baseline" + verdict=SUPPORTED -> deterministic gate revokes praise, keeps compare, rewrites statement_zh
            # (2) is_objective_ranking=True + verdict=SUPPORTED -> deterministic gate revokes praise, keeps compare
            # (3) ungrounded fabricated phrase_verbatim + verdict=SUPPORTED -> deterministic gate revokes praise
            # (4) grounded same-page phrase outside grounded_body + alignment="target_only" -> pins extra norm-v2 slice & approves praise!
            explorer_submit = {
                "claims": [
                    {
                        "object": "AlphaNet",
                        "operation": "compare",
                        "purpose": "experimental_baseline",
                        "modification": "none",
                        "evaluation": {"polarity": "positive", "target": "target_work", "basis": "UNIQUE_BASIS_LEAK_TOKEN_1"},
                        "scope": "Table 1",
                        "statement_zh": "UNIQUE_EXPLORER_STMT_1 称赞 AlphaNet 为强基线。",
                        "evidence_quotes": [{"page": 1, "quote": "Similarly, the accuracy of AlphaNet [1], a prior SOTA model on Benchmark B, is 75.1%."}],
                    },
                    {
                        "object": "AlphaNet",
                        "operation": "use",
                        "purpose": "evaluation_protocol",
                        "modification": "none",
                        "evaluation": {"polarity": "positive", "target": "target_work", "basis": "UNIQUE_BASIS_LEAK_TOKEN_2"},
                        "scope": "Section 3",
                        "statement_zh": "UNIQUE_EXPLORER_STMT_2 高度赞扬 AlphaNet。",
                        "evidence_quotes": [{"page": 1, "quote": "Similarly, the accuracy of AlphaNet [1], a prior SOTA model on Benchmark B, is 75.1%."}],
                    },
                    {
                        "object": "AlphaNet",
                        "operation": "adapt",
                        "purpose": "proposed_system_backbone",
                        "modification": "partial_component",
                        "evaluation": {"polarity": "positive", "target": "target_work", "basis": "UNIQUE_BASIS_LEAK_TOKEN_3"},
                        "scope": "Method",
                        "statement_zh": "UNIQUE_EXPLORER_STMT_3 认为 AlphaNet 极其出色。",
                        "evidence_quotes": [{"page": 1, "quote": "Similarly, the accuracy of AlphaNet [1], a prior SOTA model on Benchmark B, is 75.1%."}],
                    },
                    {
                        "object": "AlphaNet",
                        "operation": "use",
                        "purpose": "module_or_inference",
                        "modification": "none",
                        "evaluation": {"polarity": "positive", "target": "target_work", "basis": "remarkably efficient"},
                        "scope": "Section 4",
                        "statement_zh": "该论文采用 AlphaNet 并称赞其架构极其高效。",
                        "evidence_quotes": [{"page": 1, "quote": "Similarly, the accuracy of AlphaNet [1], a prior SOTA model on Benchmark B, is 75.1%."}],
                    },
                ]
            }

            text_client = _SequencedClient(
                [
                    {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(explorer_submit)}}]}}], "usage": {"prompt_tokens": 500, "completion_tokens": 120}},
                ]
            )
            l4_client = _SequencedClient(
                [
                    # Claim 1: L4 returns SUPPORTED + alignment=other_work_or_baseline
                    {
                        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                            "verdict": "SUPPORTED",
                            "reason": "Objective baseline comparison is supported.",
                            "extracted_evaluation": {
                                "polarity": "positive",
                                "phrase_verbatim": "strong baseline",
                                "subject_verbatim": "MethodA + RoBERTa",
                                "alignment": "other_work_or_baseline",
                                "is_objective_ranking": False,
                                "attribution_type": "explicit",
                                "evidence_page": 1,
                            },
                        })}}],
                        "usage": {"prompt_tokens": 300, "completion_tokens": 70},
                    },
                    # Claim 1 neutral rewrite
                    {
                        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                            "revised_statement_zh": "该论文在 Table 1 中将 AlphaNet 作为实验对比基线报告了其准确率。"
                        })}}],
                        "usage": {"prompt_tokens": 150, "completion_tokens": 30},
                    },
                    # Claim 2: L4 returns SUPPORTED + is_objective_ranking=True
                    {
                        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                            "verdict": "SUPPORTED",
                            "reason": "Objective protocol usage supported.",
                            "extracted_evaluation": {
                                "polarity": "positive",
                                "phrase_verbatim": "prior SOTA model",
                                "subject_verbatim": "AlphaNet",
                                "alignment": "target_only",
                                "is_objective_ranking": True,
                                "attribution_type": "explicit",
                                "evidence_page": 1,
                            },
                        })}}],
                        "usage": {"prompt_tokens": 300, "completion_tokens": 70},
                    },
                    # Claim 2 neutral rewrite
                    {
                        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                            "revised_statement_zh": "该论文在 Section 3 中按评测协议记录了 AlphaNet 的基准表现。"
                        })}}],
                        "usage": {"prompt_tokens": 150, "completion_tokens": 30},
                    },
                    # Claim 3: L4 returns SUPPORTED + fabricated phrase not in PDF
                    {
                        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                            "verdict": "SUPPORTED",
                            "reason": "Objective adaptation supported.",
                            "extracted_evaluation": {
                                "polarity": "positive",
                                "phrase_verbatim": "groundbreaking revolutionary miracle",
                                "subject_verbatim": "AlphaNet",
                                "alignment": "target_only",
                                "is_objective_ranking": False,
                                "attribution_type": "explicit",
                                "evidence_page": 1,
                            },
                        })}}],
                        "usage": {"prompt_tokens": 300, "completion_tokens": 70},
                    },
                    # Claim 3 neutral rewrite
                    {
                        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                            "revised_statement_zh": "该论文在方法部分基于 AlphaNet 进行了部分组件改造。"
                        })}}],
                        "usage": {"prompt_tokens": 150, "completion_tokens": 30},
                    },
                    # Claim 4: Genuine explicit praise grounded on SAME page outside initial grounded_body!
                    {
                        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                            "verdict": "SUPPORTED",
                            "reason": "Objective module usage supported.",
                            "extracted_evaluation": {
                                "polarity": "positive",
                                "phrase_verbatim": "remarkably efficient architecture",
                                "subject_verbatim": "AlphaNet",
                                "alignment": "target_only",
                                "is_objective_ranking": False,
                                "attribution_type": "explicit",
                                "evidence_page": 1,
                            },
                        })}}],
                        "usage": {"prompt_tokens": 300, "completion_tokens": 70},
                    },
                ]
            )

            ledger = StudyLedger(Path(tmp) / "led_p2.sqlite3")
            ledger.init_ephemeral_study("s_p2", BudgetConfig(max_llm_requests=20, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw_cfg = GatewayConfig(
                text=EndpointConfig(base_url="http://mock-main/v1", api_key="EMPTY", model_name="main-model"),
                l4_verifier=EndpointConfig(base_url="http://mock-l4/v1", api_key="EMPTY", model_name="hetero-l4-model"),
            )
            gw = LLMGateway(
                gw_cfg,
                ledger,
                study_id="s_p2",
                text_client=text_client,  # type: ignore[arg-type]
                l4_verifier_client=l4_client,  # type: ignore[arg-type]
            )

            outcome = await investigate_edge_clean(
                study_id="s_p2",
                edge=edge,
                target_work=target,
                citing_work=citing,
                citing_version=ver_obj,
                doc=doc,
                contributions=[Contribution(contribution_id="c1", work_id="W1", name="AlphaNet", aliases=["AlphaNet"], evidence_ids=["ev:contrib:W1:1"])],
                target_evidences=[t_ev],
                gateway=gw,
                ledger=ledger,
                enable_l4_verifier=True,
            )

            # 1. Verify blind L4 prompt NEVER leaked Explorer's evaluation.basis or statement_zh!
            l4_verify_calls = [c for c in l4_client.calls if "Candidate Objective Citation Role" in c["messages"][1]["content"]]
            self.assertEqual(len(l4_verify_calls), 4)
            for call in l4_verify_calls:
                u_msg = call["messages"][1]["content"]
                self.assertNotIn("UNIQUE_BASIS_LEAK_TOKEN", u_msg)
                self.assertNotIn("UNIQUE_EXPLORER_STMT", u_msg)
                self.assertNotIn("projected_action", u_msg)
                self.assertEqual(call["model"], "hetero-l4-model")

            # 2. Verify ledger recorded distinct heterogeneous L4 model name!
            reqs = ledger.list_llm_requests("s_p2")
            l4_models = {r.model_name for r in reqs if str(r.role).startswith("l4_verifier")}
            self.assertEqual(l4_models, {"hetero-l4-model"})

            # 3. Verify claims 1-3 had praise deterministically revoked & rewritten while preserving objective roles,
            #    and claim 4 approved genuine praise + pinned extra same-page norm-v2 slice!
            self.assertEqual(len(outcome.claims), 4)
            by_scope = {c.scope: c for c in outcome.claims}

            c1 = by_scope["Table 1"]
            self.assertEqual(c1.status, "published")
            self.assertEqual(c1.action, "compare")
            self.assertEqual(c1.sentiment, "neutral")
            self.assertIsNone(c1.semantics.evaluation if c1.semantics else None)
            self.assertNotIn("UNIQUE_EXPLORER_STMT_1", c1.text)
            l4_recs_1 = [r for r in c1.review if r.layer == "L4_semantic"]
            self.assertEqual(l4_recs_1[0].evaluated_subject, "MethodA + RoBERTa")
            self.assertEqual(l4_recs_1[0].evaluation_subject_alignment, "other_work_or_baseline")
            self.assertEqual(l4_recs_1[0].gate_action, "l4_evaluation_gate_downgrade")

            c2 = by_scope["Section 3"]
            self.assertEqual(c2.status, "published")
            self.assertEqual(c2.sentiment, "neutral")
            self.assertIsNone(c2.semantics.evaluation if c2.semantics else None)
            self.assertNotIn("UNIQUE_EXPLORER_STMT_2", c2.text)

            c3 = by_scope["Method"]
            self.assertEqual(c3.status, "published")
            self.assertEqual(c3.action, "extend")
            self.assertEqual(c3.sentiment, "neutral")
            self.assertIsNone(c3.semantics.evaluation if c3.semantics else None)
            self.assertNotIn("UNIQUE_EXPLORER_STMT_3", c3.text)

            c4 = by_scope["Section 4"]
            self.assertEqual(c4.status, "published")
            self.assertEqual(c4.action, "adopt")
            self.assertEqual(c4.sentiment, "positive")
            self.assertEqual(c4.semantics.evaluation.basis if (c4.semantics and c4.semantics.evaluation) else None, "remarkably efficient architecture")
            # Extra same-page slice for "remarkably efficient architecture" was pinned into outcome.evidence!
            ev_quotes = [e.quote for e in outcome.evidence if e.kind == "body"]
            self.assertTrue(any("remarkably efficient architecture" in q for q in ev_quotes))

    async def test_round2_l4_required_schema_incomplete_retry_subject_conflict_same_page_quant_and_survey(self) -> None:
        """Round 2 regressions: required 7-field Task B schema, incomplete eval retry/flagging,
        subject-target conflict revocation, strict same-page grounding (no adjacent-page drift),
        quantitative metric-direction risk L4 trigger, and third-party survey compare->discuss normalization."""
        # 1. Schema MUST require `extracted_evaluation` and all 7 subfields
        outer_schema = L4VerifierOutput.model_json_schema()
        self.assertIn("extracted_evaluation", outer_schema.get("required", []))
        inner_schema = L4ExtractedEvaluation.model_json_schema()
        self.assertEqual(
            set(inner_schema.get("required", [])),
            {
                "polarity",
                "phrase_verbatim",
                "subject_verbatim",
                "alignment",
                "is_objective_ranking",
                "attribution_type",
                "evidence_page",
            },
        )

        # 2. Subject-target conflict helper rejects unrelated proper names, allows target/aliases/pronouns
        target = Work(work_id="W1", title="AlphaNet: Fast Graph Encoder", authors=["Jane Doe"], year=2024, role="target")
        self.assertTrue(
            _subject_conflicts_with_target("OtherSys", target=target, aliases=["AlphaNet"], target_markers=["[1]"])
        )
        self.assertFalse(
            _subject_conflicts_with_target("AlphaNet", target=target, aliases=["AlphaNet"], target_markers=["[1]"])
        )
        self.assertFalse(
            _subject_conflicts_with_target("this method", target=target, aliases=["AlphaNet"], target_markers=["[1]"])
        )

        # 3. Quantitative comparison risk helper catches multi-metric directional assertions
        self.assertTrue(_has_quantitative_comparison_risk("AlphaNet 在各项指标上均低于 OurSys，且其 WER/CER 也高于 BetaSys。"))
        self.assertFalse(_has_quantitative_comparison_risk("该论文在 Table 1 中将 AlphaNet 列为对比基线。"))

        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "round2_cases.pdf"
            pdf = pymupdf.open()
            p1 = pdf.new_page()
            p1.insert_textbox(
                pymupdf.Rect(40, 40, 550, 760),
                "Round2 Stress Study\nBob Lee\n"
                "Page 1: AlphaNet [1] is compared in Table 1 (WER lower is better: AlphaNet 2.95 vs OurSys 3.19). "
                "OtherSys is a strong baseline. "
                "In the survey section, ThirdPartyModel adopts AlphaNet [1] as its encoder.\n",
            )
            p2 = pdf.new_page()
            p2.insert_textbox(
                pymupdf.Rect(40, 40, 550, 760),
                "Page 2: Separate ablation notes that AlphaNet [1] is a brilliantly scalable model.\n"
                "References\n[1] Jane Doe. 2024. AlphaNet: Fast Graph Encoder.\n",
            )
            pdf.save(str(pdf_path))
            pdf.close()

            citing = Work(work_id="W2", title="Round2 Stress Study", authors=["Bob Lee"], year=2025, role="citing")
            ver_obj = WorkVersion(
                version_id="v1",
                work_id="W2",
                date_range=DateRange(date_from="2025-05-01", date_to="2025-05-01", date_basis="exact_day"),
            )
            doc = parse_pdf_document(pdf_path, work_id="W2", version_id="v1")
            edge = CitationEdge(
                edge_id="edge:W1<-W2",
                target_work_id="W1",
                citing_work_id="W2",
                version_ids=["v1"],
                access="ok",
                chronology="strict_post_publication",
                overlap="no_overlap_found",
            )
            t_ev = Evidence(
                evidence_id="ev:contrib:W1:1",
                kind="work_contribution",
                work_id="W1",
                locator=EvidenceLocator(kind="metadata_record"),
                quote="AlphaNet",
                verified=True,
            )

            # 4 claims in one submission:
            # (A) Subject conflict counterexample: L4 claims alignment=target_only, subject_verbatim="OtherSys" -> deterministically revoked
            # (B) Adjacent-page counterexample: claim grounded on Page 1, phrase "brilliantly scalable model" only on Page 2, evidence_page=1 -> rejected!
            # (C) Incomplete evaluation retry fails -> tagged `l4_evaluation_incomplete` (NOT `l4_evaluation_confirmed_none`)!
            # (D) Neutral quantitative compare risk ("均低于", "WER/CER") -> triggers blind L4 & adopts table-verified revised_statement_zh!
            # (E) Third-party survey claim: L4 returns RESTRICT_SCOPE with compare+literature_context -> deterministically normalized to discuss+literature_context (`background`)!
            explorer_submit = {
                "claims": [
                    {
                        "object": "AlphaNet",
                        "operation": "compare",
                        "purpose": "experimental_baseline",
                        "modification": "none",
                        "evaluation": {"polarity": "positive", "target": "target_work", "basis": "strong baseline"},
                        "scope": "CaseA_SubjectConflict",
                        "statement_zh": "该论文称 AlphaNet 为强基线。",
                        "evidence_quotes": [{"page": 1, "quote": "AlphaNet [1] is compared in Table 1"}],
                    },
                    {
                        "object": "AlphaNet",
                        "operation": "use",
                        "purpose": "module_or_inference",
                        "modification": "none",
                        "evaluation": {"polarity": "positive", "target": "target_work", "basis": "brilliantly scalable"},
                        "scope": "CaseB_AdjacentPage",
                        "statement_zh": "该论文称赞 AlphaNet 高度可扩展。",
                        "evidence_quotes": [{"page": 1, "quote": "AlphaNet [1] is compared in Table 1"}],
                    },
                    {
                        "object": "AlphaNet",
                        "operation": "use",
                        "purpose": "evaluation_protocol",
                        "modification": "none",
                        "evaluation": {"polarity": "positive", "target": "target_work", "basis": "great"},
                        "scope": "CaseC_IncompleteEval",
                        "statement_zh": "该论文高度肯定 AlphaNet。",
                        "evidence_quotes": [{"page": 1, "quote": "AlphaNet [1] is compared in Table 1"}],
                    },
                    {
                        "object": "AlphaNet",
                        "operation": "compare",
                        "purpose": "experimental_baseline",
                        "modification": "none",
                        "evaluation": None,
                        "scope": "CaseD_QuantRisk",
                        "statement_zh": "AlphaNet 在各项指标上均低于 OurSys，且其 WER 更高。",
                        "evidence_quotes": [{"page": 1, "quote": "AlphaNet [1] is compared in Table 1 (WER lower is better: AlphaNet 2.95 vs OurSys 3.19)."}],
                    },
                    {
                        "object": "AlphaNet",
                        "operation": "use",
                        "purpose": "proposed_system_backbone",
                        "modification": "none",
                        "evaluation": None,
                        "scope": "CaseE_ThirdPartySurvey",
                        "statement_zh": "该综述采用 AlphaNet 作为编码器。",
                        "evidence_quotes": [{"page": 1, "quote": "In the survey section, ThirdPartyModel adopts AlphaNet [1] as its encoder."}],
                    },
                ]
            }

            client = _SequencedClient(
                [
                    # Explorer submit
                    {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(explorer_submit)}}]}}], "usage": {"prompt_tokens": 500, "completion_tokens": 150}},
                    # Case A L4: claims alignment=target_only with subject_verbatim="OtherSys"
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                        "verdict": "SUPPORTED",
                        "reason": "Compared in Table 1.",
                        "extracted_evaluation": {
                            "polarity": "positive",
                            "phrase_verbatim": "strong baseline",
                            "subject_verbatim": "OtherSys",
                            "alignment": "target_only",
                            "is_objective_ranking": False,
                            "attribution_type": "explicit",
                            "evidence_page": 1,
                        },
                    })}}], "usage": {"prompt_tokens": 200, "completion_tokens": 60}},
                    # Case A neutral rewrite
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"revised_statement_zh": "该论文在 Table 1 中将 AlphaNet 列为对比基线。"})}}], "usage": {"prompt_tokens": 100, "completion_tokens": 25}},
                    # Case B L4: phrase only exists on Page 2, but claim is grounded on Page 1 and evidence_page=1
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                        "verdict": "SUPPORTED",
                        "reason": "Used in protocol.",
                        "extracted_evaluation": {
                            "polarity": "positive",
                            "phrase_verbatim": "brilliantly scalable model",
                            "subject_verbatim": "AlphaNet",
                            "alignment": "target_only",
                            "is_objective_ranking": False,
                            "attribution_type": "explicit",
                            "evidence_page": 1,
                        },
                    })}}], "usage": {"prompt_tokens": 200, "completion_tokens": 60}},
                    # Case B neutral rewrite
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"revised_statement_zh": "该论文在第 1 页的实验流程中使用了 AlphaNet。"})}}], "usage": {"prompt_tokens": 100, "completion_tokens": 25}},
                    # Case C L4: non-none polarity missing phrase_verbatim -> triggers 1 eval_fill retry, which ALSO returns incomplete!
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                        "verdict": "SUPPORTED",
                        "reason": "Protocol usage supported.",
                        "extracted_evaluation": {
                            "polarity": "positive",
                            "phrase_verbatim": None,
                            "subject_verbatim": None,
                            "alignment": "target_only",
                            "is_objective_ranking": False,
                            "attribution_type": "explicit",
                            "evidence_page": 1,
                        },
                    })}}], "usage": {"prompt_tokens": 200, "completion_tokens": 50}},
                    # Case C eval_fill retry (still missing phrase_verbatim!)
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                        "extracted_evaluation": {
                            "polarity": "positive",
                            "phrase_verbatim": None,
                            "subject_verbatim": "AlphaNet",
                            "alignment": "target_only",
                            "is_objective_ranking": False,
                            "attribution_type": "explicit",
                            "evidence_page": 1,
                        },
                    })}}], "usage": {"prompt_tokens": 150, "completion_tokens": 40}},
                    # Case C neutral rewrite
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"revised_statement_zh": "该论文在评测流程中使用了 AlphaNet。"})}}], "usage": {"prompt_tokens": 100, "completion_tokens": 25}},
                    # Case D L4: quantitative comparison risk triggered on neutral compare!
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                        "verdict": "SUPPORTED",
                        "reason": "Baseline comparison supported; WER lower is better so AlphaNet 2.95 outperforms OurSys 3.19.",
                        "extracted_evaluation": {
                            "polarity": "none",
                            "phrase_verbatim": None,
                            "subject_verbatim": None,
                            "alignment": "none",
                            "is_objective_ranking": False,
                            "attribution_type": "none",
                            "evidence_page": None,
                        },
                        "revised_statement_zh": "该论文在 Table 1 中将 AlphaNet 作为对比基线，结果显示 AlphaNet 的 WER (2.95) 低于 OurSys (3.19)。",
                    })}}], "usage": {"prompt_tokens": 220, "completion_tokens": 70}},
                    # Case E L4: RESTRICT_SCOPE with compare + literature_context -> normalized to discuss + literature_context (`background`)
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                        "verdict": "RESTRICT_SCOPE",
                        "reason": "Survey describes ThirdPartyModel adopting AlphaNet.",
                        "extracted_evaluation": {
                            "polarity": "none",
                            "phrase_verbatim": None,
                            "subject_verbatim": None,
                            "alignment": "none",
                            "is_objective_ranking": False,
                            "attribution_type": "none",
                            "evidence_page": None,
                        },
                        "revised_semantics": {
                            "object": "AlphaNet",
                            "operation": "compare",
                            "purpose": "literature_context",
                            "modification": "none",
                            "evaluation": None,
                            "scope": "CaseE_ThirdPartySurvey",
                        },
                        "revised_statement_zh": "该综述介绍第三方模型 ThirdPartyModel 采用 AlphaNet 作为编码器。",
                    })}}], "usage": {"prompt_tokens": 220, "completion_tokens": 70}},
                ]
            )
            ledger = StudyLedger(Path(tmp) / "led_r2.sqlite3")
            ledger.init_ephemeral_study("s_r2", BudgetConfig(max_llm_requests=30, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw = LLMGateway(
                GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")),
                ledger,
                study_id="s_r2",
                text_client=client,  # type: ignore[arg-type]
            )

            outcome = await investigate_edge_clean(
                study_id="s_r2",
                edge=edge,
                target_work=target,
                citing_work=citing,
                citing_version=ver_obj,
                doc=doc,
                contributions=[Contribution(contribution_id="c1", work_id="W1", name="AlphaNet", aliases=["AlphaNet"], evidence_ids=["ev:contrib:W1:1"])],
                target_evidences=[t_ev],
                gateway=gw,
                ledger=ledger,
                enable_l4_verifier=True,
            )

            by_scope = {c.scope: c for c in outcome.claims}
            self.assertEqual(len(by_scope), 5)

            # Case A: subject_verbatim="OtherSys" deterministically revoked
            ca = by_scope["CaseA_SubjectConflict"]
            self.assertEqual(ca.sentiment, "neutral")
            self.assertEqual(ca.action, "compare")
            l4_a = [r for r in ca.review if r.layer == "L4_semantic"]
            self.assertEqual(l4_a[0].gate_action, "l4_evaluation_gate_downgrade")
            self.assertIn("subject_target_conflict", l4_a[1].reason)

            # Case B: Page-2 phrase NOT drifted onto Page-1 claim!
            cb = by_scope["CaseB_AdjacentPage"]
            self.assertEqual(cb.sentiment, "neutral")
            l4_b = [r for r in cb.review if r.layer == "L4_semantic"]
            self.assertEqual(l4_b[0].gate_action, "l4_evaluation_gate_downgrade")
            self.assertIn("evaluation_phrase_not_grounded_on_exact_page", l4_b[1].reason)

            # Case C: incomplete evaluation explicitly recorded as `l4_evaluation_incomplete`
            cc = by_scope["CaseC_IncompleteEval"]
            self.assertEqual(cc.sentiment, "neutral")
            l4_c = [r for r in cc.review if r.layer == "L4_semantic"]
            self.assertEqual(l4_c[0].gate_action, "l4_evaluation_incomplete")
            self.assertEqual(l4_c[1].check_name, "l4_evaluation_incomplete")

            # Case D: quantitative comparison risk triggered blind L4 and corrected reversed WER direction
            cd = by_scope["CaseD_QuantRisk"]
            self.assertEqual(cd.action, "compare")
            self.assertIn("2.95", cd.text)
            self.assertIn("低于 OurSys (3.19)", cd.text)

            # Case E: third-party survey compare+literature_context normalized to discuss+literature_context (`background`)
            ce = by_scope["CaseE_ThirdPartySurvey"]
            self.assertEqual(ce.action, "background")
            self.assertEqual(ce.semantics.operation if ce.semantics else None, "discuss")
            self.assertEqual(ce.semantics.purpose if ce.semantics else None, "literature_context")

    async def test_restrict_scope_four_field_combinations_and_rewrite_evidence_boundary(self) -> None:
        """Final freeze regressions:
        1. RESTRICT_SCOPE requires BOTH revised_semantics AND revised_statement_zh (all 4 combinations tested).
        2. L4 rewrite cannot introduce unbound table numbers outside bound verbatim quotes.
        3. Internal placeholders ('论文Y', 'Paper Y', 'Target X') are never leaked into statements.
        """
        # Helper checks
        self.assertTrue(_has_unbound_metric_numbers("WER 为 2.95%，低于基线的 3.19%。", "AlphaNet is evaluated on Benchmark B."))
        self.assertFalse(_has_unbound_metric_numbers("WER 为 2.95%，高于基线的 3.19%。", "Table 2: AlphaNet WER 2.95, Baseline 3.19."))
        self.assertEqual(
            _sanitize_internal_placeholders("论文Y 在实验部分将 Target X 作为基线，Paper Y 未采用目标论文X。", target_label="AlphaNet"),
            "该论文 在实验部分将 AlphaNet 作为基线，该论文 未采用AlphaNet。",
        )

        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "restrict_4combos.pdf"
            pdf = pymupdf.open()
            p1 = pdf.new_page()
            p1.insert_textbox(
                pymupdf.Rect(40, 40, 550, 760),
                "Ablation Study\nBob Lee\n"
                "We evaluate AlphaNet [1] on Benchmark B in Table 2.\n"
                "Table 2: SystemA WER 1.85 SIM 0.72; SystemB WER 4.10 SIM 0.61; AlphaNet [1] evaluated as baseline.\n"
                "We also mention AlphaNet [1] in Section 1.\n",
            )
            p2 = pdf.new_page()
            p2.insert_textbox(
                pymupdf.Rect(40, 110, 550, 760),
                "References\n\n[1] Jane Doe. 2024. AlphaNet: Fast Synthesis. In Proc. ACL.\n",
                fontsize=12,
            )
            pdf.save(str(pdf_path))
            pdf.close()

            target = Work(work_id="W1", title="AlphaNet: Fast Synthesis", authors=["Jane Doe"], year=2024, role="target")
            citing = Work(work_id="W2", title="Ablation Study", authors=["Bob Lee"], year=2025, role="citing")
            doc = parse_pdf_document(pdf_path, work_id="W2", version_id="v1")
            binding = bind_target_reference(doc, target)

            none_eval = {
                "polarity": "none",
                "phrase_verbatim": None,
                "subject_verbatim": None,
                "alignment": "none",
                "is_objective_ranking": False,
                "attribution_type": "none",
                "evidence_page": None,
            }
            valid_rev_sem = {
                "object": "AlphaNet",
                "operation": "compare",
                "purpose": "experimental_baseline",
                "modification": "none",
                "evaluation": None,
                "scope": "Table 2",
            }
            bad_fill_resp = {"choices": [{"finish_reason": "stop", "message": {"content": "not valid json"}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10}}

            # Test all 4 combinations of (revised_semantics, revised_statement_zh) on RESTRICT_SCOPE:
            # 1: (present, present) -> approved=True
            # 2: (present, None) + fill fails -> approved=False
            # 3: (None, present) + fill fails -> approved=False
            # 4: (None, None) + fill fails -> approved=False
            combos = [
                ("both_present", valid_rev_sem, "该论文在 Table 2 中将 AlphaNet 作为实验对比基线。", True, False),
                ("sem_only_no_stmt", valid_rev_sem, None, False, True),
                ("stmt_only_no_sem", None, "该论文并未采用 AlphaNet，仅在表格中对比。", False, True),
                ("both_missing", None, None, False, True),
            ]
            for idx, (label, rev_sem, rev_stmt, expect_approved, expect_fill_call) in enumerate(combos, 1):
                explorer_submit = {
                    "claims": [
                        {
                            "object": "AlphaNet",
                            "operation": "use",
                            "purpose": "proposed_system_backbone",
                            "modification": "none",
                            "scope": f"Combo_{label}",
                            "statement_zh": "论文Y 采用 Target X 作为主干模型。",
                            "evidence_quotes": [{"page": 1, "quote": "We evaluate AlphaNet [1] on Benchmark B in Table 2."}],
                        }
                    ]
                }
                l4_payload = {
                    "verdict": "RESTRICT_SCOPE",
                    "reason": "Actually baseline comparison, not adoption.",
                    "extracted_evaluation": none_eval,
                    "revised_semantics": rev_sem,
                    "revised_statement_zh": rev_stmt,
                }
                payloads = [
                    {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": f"c{idx}", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(explorer_submit)}}]}}], "usage": {"prompt_tokens": 300, "completion_tokens": 60}},
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(l4_payload)}}], "usage": {"prompt_tokens": 200, "completion_tokens": 50}},
                ]
                if expect_fill_call:
                    # chat_structured retries once on malformed JSON; provide 3 bad responses so fill cleanly fails
                    payloads.extend([bad_fill_resp, bad_fill_resp, bad_fill_resp])

                client = _SequencedClient(payloads)
                ledger = StudyLedger(Path(tmp) / f"led_combo_{idx}.sqlite3")
                ledger.init_ephemeral_study(f"sc_{idx}", BudgetConfig(max_llm_requests=20, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
                gw = LLMGateway(
                    GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")),
                    ledger,
                    study_id=f"sc_{idx}",
                    text_client=client,  # type: ignore[arg-type]
                )
                inv = await investigate_paper(
                    edge_id=f"edge:W1<-W2:{idx}",
                    target=target,
                    citing=citing,
                    doc=doc,
                    binding=binding,
                    gateway=gw,
                    ledger=ledger,
                    study_id=f"sc_{idx}",
                    aliases=["AlphaNet"],
                )
                ver = await verify_investigation_findings(
                    investigation=inv, target=target, citing=citing, doc=doc, gateway=gw, aliases=["AlphaNet"]
                )
                self.assertEqual(len(ver), 1, msg=f"combo={label}")
                self.assertEqual(ver[0].approved, expect_approved, msg=f"combo={label}")
                if expect_approved:
                    self.assertEqual(ver[0].action, "compare")
                    self.assertEqual(ver[0].statement_zh, rev_stmt)

            # Test unbound table numbers in L4 rewrite + placeholder sanitization on both L4 and non-L4 claims
            explorer_unbound = {
                "claims": [
                    {
                        "object": "AlphaNet",
                        "operation": "compare",
                        "purpose": "experimental_baseline",
                        "modification": "none",
                        "scope": "Table 2",
                        "statement_zh": "论文Y 在 Table 2 中对比 Target X，其 WER 低于 SystemB 且 SIM 高于 SystemA。",
                        "evidence_quotes": [{"page": 1, "quote": "We evaluate AlphaNet [1] on Benchmark B in Table 2."}],
                    },
                    {
                        "object": "AlphaNet",
                        "operation": "discuss",
                        "purpose": "literature_context",
                        "modification": "not_applicable",
                        "scope": "Section 1",
                        "statement_zh": "Paper Y 在背景部分讨论了 Target X。",
                        "evidence_quotes": [{"page": 1, "quote": "We also mention AlphaNet [1] in Section 1."}],
                    },
                ]
            }
            # L4 tries to inject unbound numbers (1.85 / 4.10) from the surrounding table outside the bound quote!
            l4_with_unbound_nums = {
                "verdict": "SUPPORTED",
                "reason": "Baseline comparison in Table 2.",
                "extracted_evaluation": none_eval,
                "revised_statement_zh": "论文Y 在 Table 2 中将 Target X 与其他模型对比，WER 为 1.85，低于 SystemB 的 4.10。",
            }
            # Neutral rewrite also stubbornly outputs an unbound number -> must deterministically fall back without unbound numbers!
            rw_still_unbound = {
                "revised_statement_zh": "该论文在 Table 2 中对比 AlphaNet，其 SIM 为 0.72。"
            }
            client_ub = _SequencedClient(
                [
                    {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "cub", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(explorer_unbound)}}]}}], "usage": {"prompt_tokens": 300, "completion_tokens": 80}},
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(l4_with_unbound_nums)}}], "usage": {"prompt_tokens": 200, "completion_tokens": 60}},
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(rw_still_unbound)}}], "usage": {"prompt_tokens": 120, "completion_tokens": 30}},
                ]
            )
            ledger_ub = StudyLedger(Path(tmp) / "led_ub.sqlite3")
            ledger_ub.init_ephemeral_study("sub", BudgetConfig(max_llm_requests=20, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw_ub = LLMGateway(
                GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")),
                ledger_ub,
                study_id="sub",
                text_client=client_ub,  # type: ignore[arg-type]
            )
            inv_ub = await investigate_paper(
                edge_id="edge:W1<-W2:ub",
                target=target,
                citing=citing,
                doc=doc,
                binding=binding,
                gateway=gw_ub,
                ledger=ledger_ub,
                study_id="sub",
                aliases=["AlphaNet"],
            )
            ver_ub = await verify_investigation_findings(
                investigation=inv_ub, target=target, citing=citing, doc=doc, gateway=gw_ub, aliases=["AlphaNet"]
            )
            self.assertEqual(len(ver_ub), 2)
            by_act = {v.action: v for v in ver_ub}
            # Compare claim: unbound numbers 1.85 / 4.10 / 0.72 are completely absent; no placeholders!
            cmp_stmt = by_act["compare"].statement_zh
            for bad_tok in ("1.85", "4.10", "0.72", "论文Y", "Paper Y", "Target X"):
                self.assertNotIn(bad_tok, cmp_stmt)
            # Non-L4 background claim: placeholders sanitized deterministically!
            bg_stmt = by_act["background"].statement_zh
            self.assertNotIn("Paper Y", bg_stmt)
            self.assertNotIn("Target X", bg_stmt)
            self.assertIn("该论文", bg_stmt)
            self.assertIn("AlphaNet", bg_stmt)

    async def test_model_harness_env_observability_observations_l4_fallback_and_scope_number_guard(self) -> None:
        """Model–Harness boundary regressions:
        1. Tier-1 shares full toolset (`search_paper`, `read_pages`, `inspect_visual_region`, `submit_findings`)
           and exposes honest environment state (total pages, included pages, omitted pages).
        2. Weakly attributed `mention` claim emits objective `observations` JSON on first submission,
           and repeated submission sets `attribution_needs_l4_check=True` (NO auto-exemption!) routing to blind L4
           — verified for BOTH `submit_findings` tool call AND plain-JSON fallback path.
        3. Fabricated metric number placed only inside `scope` is NOT accepted as bound evidence.
        4. `use + literature_context` normalizes to `discuss + literature_context` (`background`).
        """
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "obs_guard.pdf"
            pdf = pymupdf.open()
            p1 = pdf.new_page()
            p1.insert_textbox(
                pymupdf.Rect(40, 40, 550, 760),
                "Model Harness Test Paper\nBob Lee\n"
                "Section 1: We evaluate a generic graph module on standard benchmarks.\n"
                + ("Background prose on neural graph attention and optimization schedules across datasets. " * 6)
                + "\nSection 2: ThirdPartySys uses AlphaNet [1] as its encoder in the survey.\n"
                "Section 3: We compare AlphaNet [1] on Benchmark B.\n",
            )
            p2 = pdf.new_page()
            p2.insert_textbox(
                pymupdf.Rect(40, 110, 550, 760),
                "References\n\n[1] Jane Doe. 2024. AlphaNet: Fast Synthesis. In Proc. ACL.\n",
                fontsize=12,
            )
            pdf.save(str(pdf_path))
            pdf.close()

            target = Work(work_id="W1", title="AlphaNet: Fast Synthesis", authors=["Jane Doe"], year=2024, role="target")
            citing = Work(work_id="W2", title="Model Harness Test Paper", authors=["Bob Lee"], year=2025, role="citing")
            doc = parse_pdf_document(pdf_path, work_id="W2", version_id="v1")
            binding = bind_target_reference(doc, target)

            # Part A: `submit_findings` tool path with unrelated mention -> receives `observations` JSON -> repeats -> flagged for L4 -> L4 rejects!
            weak_mention = {
                "claims": [
                    {
                        "object": "AlphaNet",
                        "operation": "mention",
                        "purpose": "literature_context",
                        "modification": "not_applicable",
                        "scope": "Section 1",
                        "statement_zh": "该论文在 Section 1 中提及 AlphaNet。",
                        "evidence_quotes": [{"page": 1, "quote": "We evaluate a generic graph module on standard benchmarks."}],
                    }
                ]
            }
            none_eval = {
                "polarity": "none",
                "phrase_verbatim": None,
                "subject_verbatim": None,
                "alignment": "none",
                "is_objective_ranking": False,
                "attribution_type": "none",
                "evidence_page": None,
            }
            l4_reject_weak = {
                "verdict": "CONTRADICTED",
                "reason": "The quoted sentence in Section 1 discusses a generic graph module and does not cite AlphaNet.",
                "extracted_evaluation": none_eval,
            }
            client_a = _SequencedClient(
                [
                    {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(weak_mention)}}]}}], "usage": {"prompt_tokens": 300, "completion_tokens": 60}},
                    {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(weak_mention)}}]}}], "usage": {"prompt_tokens": 360, "completion_tokens": 60}},
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(l4_reject_weak)}}], "usage": {"prompt_tokens": 220, "completion_tokens": 50}},
                ]
            )
            ledger_a = StudyLedger(Path(tmp) / "led_mh_a.sqlite3")
            ledger_a.init_ephemeral_study("smha", BudgetConfig(max_llm_requests=20, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw_a = LLMGateway(
                GatewayConfig(
                    text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1"),
                    vision=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1-vision"),
                ),
                ledger_a,
                study_id="smha",
                text_client=client_a,  # type: ignore[arg-type]
                vision_client=client_a,  # type: ignore[arg-type]
            )
            inv_a = await investigate_paper(
                edge_id="edge:W1<-W2:mha",
                target=target,
                citing=citing,
                doc=doc,
                binding=binding,
                gateway=gw_a,
                ledger=ledger_a,
                study_id="smha",
                aliases=["AlphaNet"],
            )
            # Tier-1 exposes ALL 4 tools + honest environment block
            tool_names = [t["function"]["name"] for t in client_a.calls[0]["tools"]]
            self.assertEqual(tool_names, ["search_paper", "read_pages", "inspect_visual_region", "submit_findings"])
            init_user = client_a.calls[0]["messages"][1]["content"]
            self.assertIn("Document Environment & Initial Context State", init_user)
            self.assertIn("Total PDF pages: 2", init_user)
            self.assertIn("Pages omitted", init_user)
            # First submission returned objective `observations_for_review` JSON (msg index 3 in append-only history)
            obs_tool_msg = client_a.calls[1]["messages"][3]["content"]
            obs_parsed = json.loads(obs_tool_msg)
            self.assertEqual(obs_parsed["status"], "observations_for_review")
            self.assertFalse(obs_parsed["observations"][0]["local_target_marker_found"])
            self.assertEqual(obs_parsed["observations"][0]["initial_context_missing_pages"], [2])
            # Repeated submission did NOT auto-exempt: flagged `attribution_needs_l4_check=True`
            self.assertEqual(len(inv_a.grounded_findings), 1)
            self.assertTrue(inv_a.grounded_findings[0].attribution_needs_l4_check)
            # Verifier MUST send this `mention` claim to blind L4, which rejects it!
            ver_a = await verify_investigation_findings(
                investigation=inv_a, target=target, citing=citing, doc=doc, gateway=gw_a, aliases=["AlphaNet"]
            )
            self.assertEqual(len(ver_a), 1)
            self.assertTrue(ver_a[0].l4_checked)
            self.assertFalse(ver_a[0].approved)

            # Part B: Plain-JSON content fallback path uses identical observation + L4-flagging logic!
            client_b = _SequencedClient(
                [
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(weak_mention)}}], "usage": {"prompt_tokens": 300, "completion_tokens": 60}},
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(weak_mention)}}], "usage": {"prompt_tokens": 360, "completion_tokens": 60}},
                ]
            )
            ledger_b = StudyLedger(Path(tmp) / "led_mh_b.sqlite3")
            ledger_b.init_ephemeral_study("smhb", BudgetConfig(max_llm_requests=20, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw_b = LLMGateway(
                GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")),
                ledger_b,
                study_id="smhb",
                text_client=client_b,  # type: ignore[arg-type]
            )
            inv_b = await investigate_paper(
                edge_id="edge:W1<-W2:mhb",
                target=target,
                citing=citing,
                doc=doc,
                binding=binding,
                gateway=gw_b,
                ledger=ledger_b,
                study_id="smhb",
                aliases=["AlphaNet"],
            )
            self.assertEqual(len(inv_b.telemetry), 2)
            self.assertTrue(inv_b.grounded_findings[0].attribution_needs_l4_check)

            # Part C: `use + literature_context` normalizes to `discuss` (`background`), AND number smuggled in `scope` is caught!
            smuggled_submit = {
                "claims": [
                    {
                        "object": "AlphaNet",
                        "operation": "use",
                        "purpose": "literature_context",
                        "modification": "not_applicable",
                        "scope": "Section 2 survey",
                        "statement_zh": "该综述指出 ThirdPartySys 使用了 AlphaNet 作为编码器。",
                        "evidence_quotes": [{"page": 1, "quote": "ThirdPartySys uses AlphaNet [1] as its encoder in the survey."}],
                    },
                    {
                        "object": "AlphaNet",
                        "operation": "compare",
                        "purpose": "experimental_baseline",
                        "modification": "none",
                        "scope": "Benchmark B (WER 1.42%)",
                        "statement_zh": "该论文对比 AlphaNet，其 WER 高于其他基线达到 1.42%。",
                        "evidence_quotes": [{"page": 1, "quote": "We compare AlphaNet [1] on Benchmark B."}],
                    },
                ]
            }
            l4_cmp_smuggled = {
                "verdict": "SUPPORTED",
                "reason": "Baseline comparison.",
                "extracted_evaluation": none_eval,
                "revised_statement_zh": "该论文在 Benchmark B 上对比 AlphaNet，WER 为 1.42%。",
            }
            rw_clean = {"revised_statement_zh": "该论文在 Benchmark B 上将 AlphaNet 作为实验对比基线。"}
            client_c = _SequencedClient(
                [
                    {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "submit_findings", "arguments": json.dumps(smuggled_submit)}}]}}], "usage": {"prompt_tokens": 300, "completion_tokens": 80}},
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(l4_cmp_smuggled)}}], "usage": {"prompt_tokens": 200, "completion_tokens": 50}},
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(rw_clean)}}], "usage": {"prompt_tokens": 120, "completion_tokens": 30}},
                ]
            )
            ledger_c = StudyLedger(Path(tmp) / "led_mh_c.sqlite3")
            ledger_c.init_ephemeral_study("smhc", BudgetConfig(max_llm_requests=20, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw_c = LLMGateway(
                GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")),
                ledger_c,
                study_id="smhc",
                text_client=client_c,  # type: ignore[arg-type]
            )
            inv_c = await investigate_paper(
                edge_id="edge:W1<-W2:mhc",
                target=target,
                citing=citing,
                doc=doc,
                binding=binding,
                gateway=gw_c,
                ledger=ledger_c,
                study_id="smhc",
                aliases=["AlphaNet"],
            )
            ver_c = await verify_investigation_findings(
                investigation=inv_c, target=target, citing=citing, doc=doc, gateway=gw_c, aliases=["AlphaNet"]
            )
            self.assertEqual(len(ver_c), 2)
            by_act_c = {v.action: v for v in ver_c}
            self.assertIn("background", by_act_c)
            self.assertNotIn("adopt", by_act_c)
            # Smuggled number 1.42% in `scope` was NOT allowed through the numeric bound check!
            self.assertNotIn("1.42", by_act_c["compare"].statement_zh)

    async def test_l4_prompt_includes_target_contributions_metadata(self) -> None:
        from agent.contracts import Contribution

        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "contrib_l4.pdf"
            pdf = pymupdf.open()
            p1 = pdf.new_page()
            p1.insert_textbox(
                pymupdf.Rect(40, 40, 550, 760),
                "Follow-up Study\nBob Lee\n"
                "We directly adopt AlphaNet [1] as the synthesis backbone in Section 3.\n",
            )
            p2 = pdf.new_page()
            p2.insert_textbox(
                pymupdf.Rect(40, 110, 550, 760),
                "References\n\n[1] Jane Doe. 2024. AlphaNet: Fast Synthesis. In Proc. ACL.\n",
                fontsize=12,
            )
            pdf.save(str(pdf_path))
            pdf.close()

            target = Work(work_id="W1", title="AlphaNet: Fast Synthesis", authors=["Jane Doe"], year=2024, role="target")
            citing = Work(work_id="W2", title="Follow-up Study", authors=["Bob Lee"], year=2025, role="citing")
            doc = parse_pdf_document(pdf_path, work_id="W2", version_id="v1")
            binding = bind_target_reference(doc, target)

            seen_l4_prompts: list[str] = []
            none_eval = {
                "polarity": "none",
                "phrase_verbatim": None,
                "subject_verbatim": None,
                "alignment": "none",
                "is_objective_ranking": False,
                "attribution_type": "none",
                "evidence_page": None,
            }
            submit_payload = {
                "claims": [
                    {
                        "object": "AlphaNet backbone",
                        "operation": "use",
                        "purpose": "proposed_system_backbone",
                        "modification": "none",
                        "scope": "Section 3",
                        "statement_zh": "该论文直接采用 AlphaNet 作为主干模型。",
                        "evidence_quotes": [{"page": 1, "quote": "We directly adopt AlphaNet [1] as the synthesis backbone in Section 3."}],
                    }
                ]
            }
            l4_resp_payload = {"verdict": "SUPPORTED", "reason": "Confirmed.", "extracted_evaluation": none_eval}

            class _CaptureClient:
                def __init__(self) -> None:
                    self.chat = self
                    self.completions = self

                async def create(self, **kwargs):  # type: ignore[no-untyped-def]
                    if kwargs.get("tools"):
                        raw = {
                            "choices": [
                                {
                                    "finish_reason": "tool_calls",
                                    "message": {
                                        "content": "",
                                        "tool_calls": [
                                            {
                                                "id": "call_sub",
                                                "type": "function",
                                                "function": {"name": "submit_findings", "arguments": json.dumps(submit_payload)},
                                            }
                                        ],
                                    },
                                }
                            ],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 40},
                        }
                    else:
                        seen_l4_prompts.append(kwargs["messages"][-1]["content"])
                        raw = {
                            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(l4_resp_payload)}}],
                            "usage": {"prompt_tokens": 120, "completion_tokens": 30},
                        }
                    return type("Resp", (), {"model_dump": lambda self, mode="json": raw})()

                async def close(self) -> None:
                    return None

            ledger = StudyLedger(Path(tmp) / "contrib_l4.sqlite3")
            ledger.init_ephemeral_study(
                "s_contrib",
                BudgetConfig(max_llm_requests=10, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0),
            )
            gw = LLMGateway(
                GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")),
                ledger,
                study_id="s_contrib",
                text_client=_CaptureClient(),  # type: ignore[arg-type]
            )
            inv = await investigate_paper(
                edge_id="edge:W1<-W2",
                target=target,
                citing=citing,
                doc=doc,
                binding=binding,
                gateway=gw,
                ledger=ledger,
                study_id="s_contrib",
                aliases=["AlphaNet"],
            )
            contribs = [
                Contribution(
                    contribution_id="contrib:W1:1",
                    work_id="W1",
                    name="AlphaNet",
                    kind="model",
                    aliases=["AlphaNet", "ANet"],
                    generic_mechanisms=["diffusion", "Transformer"],
                )
            ]
            ver = await verify_investigation_findings(
                investigation=inv,
                target=target,
                citing=citing,
                doc=doc,
                gateway=gw,
                aliases=["AlphaNet"],
                contributions=contribs,
            )
            self.assertEqual(len(ver), 1)
            self.assertEqual(len(seen_l4_prompts), 1)
            self.assertIn("Declared Primary Technical Contributions:", seen_l4_prompts[0])
            self.assertIn("AlphaNet (kind=model; aliases=AlphaNet, ANet; generic_mechanisms=diffusion, Transformer)", seen_l4_prompts[0])


if __name__ == "__main__":
    unittest.main()
