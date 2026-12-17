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
from agent.verifier import verify_investigation_findings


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
            p2.insert_text((50, 70), "References\n[1] Jane Doe. 2024. AlphaNet: Fast Synthesis.\n")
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
            l4_incomplete = {"verdict": "RESTRICT_SCOPE", "reason": "Narrow statement slightly."}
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
            l4_restrict_empty = {"verdict": "RESTRICT_SCOPE", "reason": "Remove unsupported implied praise."}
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
                    {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"verdict": "SUPPORTED", "reason": "Exact backbone adoption."})}}], "usage": {"prompt_tokens": 200, "completion_tokens": 20}},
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


if __name__ == "__main__":
    unittest.main()
