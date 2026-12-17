"""Domain tests for `agent/experiments.py` and `agent/blind_eval.py`."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest

import pymupdf

from backend.storage import ROOT as REPO_ROOT

from agent.blind_eval import compare_locked_evaluations, evaluate_locked_predictions, predict_locked_blind_set
from agent.contracts import BudgetConfig, CitationEdge, Contribution, DateRange, Evidence, EvidenceLocator, Work, WorkVersion
from agent.experiments import (
    EXPERIMENT_MODE_SPECS,
    PairedEdgeCaseInput,
    investigate_edge_external_baseline,
    load_paired_cases_from_snapshot,
    run_deterministic_retraction_experiment,
    run_paired_ablation_experiment,
)
from agent.sources import load_study_input
from agent.ledger import StudyLedger
from agent.llm import EndpointConfig, GatewayConfig, LLMGateway
from agent.parser import parse_pdf_document


class TestExperimentsAndBlindEval(unittest.TestCase):
    def test_deterministic_retraction_on_f9_final_snapshot(self) -> None:
        f9_snap = REPO_ROOT / "outputs" / "sjtu_yukai_20261216_f9_final" / "agent" / "snap_20261216T131851Z"
        if not f9_snap.is_dir():
            self.skipTest("f9_final snapshot not present")
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "retraction.json"
            rep = run_deterministic_retraction_experiment(
                f9_snap,
                evidence_ids_to_test=["[E001]", "[E010]"],
                output_path=out_file,
            )
            self.assertEqual(rep.total_evidences_tested, 2)
            self.assertTrue(out_file.is_file())
            self.assertEqual(
                set(EXPERIMENT_MODE_SPECS.keys()),
                {
                    "fixed_window",
                    "equal_budget_window",
                    "autonomous_no_verifier",
                    "full_agent",
                    "vanilla_single_turn_llm",
                    "bm25_top5_rag_no_biblio",
                },
            )

        # Stratified paired case selection MUST span all 3 target directions rather than 3 edges from 1 target
        cases = load_paired_cases_from_snapshot(f9_snap, max_cases=3)
        self.assertEqual(len(cases), 3)
        self.assertEqual(len({c.edge.target_work_id for c in cases}), 3)

    def test_predict_locked_rejects_nested_human_gold_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_lock = Path(tmp) / "lock.json"
            bad_lock.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "items": [
                            {
                                "edge_id": "edge:W1<-W2",
                                "target_work_id": "W1",
                                "citing_work_id": "W2",
                                "adjudicated_gold": {"adjudicator_id": "C1", "gold_claim_units": [{"action": "adopt"}]},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                predict_locked_blind_set(lock_path=bad_lock, study_id="bad_test")

    def test_evaluate_locked_strict_pairing_and_bipartite_matching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            preds_p = Path(tmp) / "preds.json"
            gold_p = Path(tmp) / "gold.json"
            preds_p.write_text(
                json.dumps(
                    {
                        "prediction_partition": "locked_blind_predictions",
                        "study_id": "blind_test",
                        "items": [
                            {
                                "edge_id": "edge:W1<-W2",
                                "target_work_id": "W1",
                                "citing_work_id": "W2",
                                "locked_version_id": "v1",
                                "content_sha256": "a" * 64,
                                "readable_for_annotation": True,
                                "access_status": "ok",
                                "binding": "bound",
                                "published_predictions": [
                                    {
                                        "action": "extend",
                                        "semantics": {"operation": "adapt", "purpose": "proposed_system_backbone"},
                                        "evidence_locators": [
                                            {"kind": "reference_entry", "locator": {"page": 9}},
                                            {"kind": "body", "locator": {"page": 4, "char_start": 10, "char_end": 80}, "quote": "We adapt AlphaNet."},
                                        ],
                                    }
                                ],
                                "edge_cost": {"llm_requests": 2, "prompt_tokens": 1000, "completion_tokens": 100},
                            },
                            {
                                "edge_id": "edge:W1<-W3",
                                "target_work_id": "W1",
                                "citing_work_id": "W3",
                                "locked_version_id": "v1",
                                "content_sha256": None,
                                "readable_for_annotation": False,
                                "access_status": "no_link",
                                "published_predictions": [],
                                "edge_cost": {"llm_requests": 0, "prompt_tokens": 0, "completion_tokens": 0},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            gold_p.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "sheet_kind": "adjudicated_blind_gold",
                        "human_labels_populated": True,
                        "items": [
                            {
                                "edge_id": "edge:W1<-W2",
                                "target_work_id": "W1",
                                "citing_work_id": "W2",
                                "locked_version_id": "v1",
                                "content_sha256": "a" * 64,
                                "adjudicated_gold": {
                                    "adjudicator_id": "annotator_adj",
                                    "gold_claim_units": [
                                        {
                                            "action": "extend",
                                            "operation": "adapt",
                                            "purpose": "proposed_system_backbone",
                                            "evidence_pages": [4],
                                            "evidence_spans": [{"page": 4, "char_start": 20, "char_end": 60}],
                                        }
                                    ],
                                },
                            },
                            {
                                "edge_id": "edge:W1<-W3",
                                "target_work_id": "W1",
                                "citing_work_id": "W3",
                                "locked_version_id": "v1",
                                "content_sha256": None,
                                "adjudicated_gold": {"adjudicator_id": "annotator_adj", "gold_claim_units": []},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            rep = evaluate_locked_predictions(predictions_path=preds_p, gold_path=gold_p)
            self.assertEqual(rep.readable_evaluated_items, 1)
            self.assertEqual(rep.coverage_loss_items, 1)
            self.assertEqual(rep.overall_action_metrics["f1"], 1.0)
            self.assertEqual(rep.evidence_alignment_metrics["f1"], 1.0)
            self.assertEqual(rep.per_action_metrics["critique"]["f1"], "not_applicable")

            # Verify multi-baseline side-by-side comparison catches ungrounded hallucinated external baseline predictions
            vanilla_preds_p = Path(tmp) / "vanilla_preds.json"
            vanilla_doc = json.loads(preds_p.read_text(encoding="utf-8"))
            vanilla_doc["study_id"] = "vanilla_baseline"
            vanilla_doc["experiment_mode"] = "vanilla_single_turn_llm"
            vanilla_doc["experiment_group_code"] = "E1"
            vanilla_doc["items"][0]["published_predictions"][0]["evidence_locators"] = [
                {"kind": "body", "locator": {"kind": "metadata_record", "note": "ungrounded"}, "quote": "Fabricated quote"}
            ]
            vanilla_preds_p.write_text(json.dumps(vanilla_doc), encoding="utf-8")

            comp = compare_locked_evaluations([vanilla_preds_p, preds_p], gold_p)
            self.assertEqual(len(comp["comparison_table"]), 2)
            self.assertEqual(comp["comparison_table"][0]["unsupported_claim_rate"], 1.0)
            self.assertEqual(comp["comparison_table"][1]["unsupported_claim_rate"], 0.0)

    def test_external_baselines_e1_vanilla_and_e2_bm25_execute_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "rag.pdf"
            doc_pdf = pymupdf.open()
            p1 = doc_pdf.new_page()
            p1.insert_text((50, 70), "System Paper\nAbstract\nGeneral introduction without mentioning the method.")
            p2 = doc_pdf.new_page()
            p2.insert_text((50, 70), "Method\nWe extend AlphaNet by adding a sparse routing head.")
            doc_pdf.save(str(pdf_path))
            doc_pdf.close()

            pdoc = parse_pdf_document(pdf_path, work_id="W2", version_id="v1")
            target = Work(work_id="W1", title="AlphaNet: Fast Synthesis", authors=["Jane Doe"], year=2024, role="target")
            citing = Work(work_id="W2", title="System Paper", authors=["Bob Lee"], year=2025, role="citing")
            ver = WorkVersion(version_id="v1", work_id="W2", date_range=DateRange(date_from="2025-01-01", date_to="2025-01-01", date_basis="exact_day"))
            edge = CitationEdge(edge_id="edge:W1<-W2", target_work_id="W1", citing_work_id="W2")
            t_ev = Evidence(evidence_id="ev:c1", kind="work_contribution", work_id="W1", locator=EvidenceLocator(kind="metadata_record"), quote="AlphaNet", verified=True)

            payloads = [
                {
                    "claims": [
                        {
                            "object": "AlphaNet",
                            "operation": "extend",
                            "purpose": "proposed_system_backbone",
                            "modification": "partial_component",
                            "evaluation": None,
                            "scope": "Abstract guess",
                            "statement_zh": "猜测扩展了 AlphaNet。",
                            "evidence_quote": "This quote does not exist anywhere in the paper.",
                            "page_hint": 1,
                        }
                    ]
                },
                {
                    "claims": [
                        {
                            "object": "AlphaNet",
                            "operation": "extend",
                            "purpose": "proposed_system_backbone",
                            "modification": "partial_component",
                            "evaluation": None,
                            "scope": "Method",
                            "statement_zh": "扩展了 AlphaNet 的稀疏路由头。",
                            "evidence_quote": "We extend AlphaNet by adding a sparse routing head.",
                            "page_hint": 2,
                        }
                    ]
                },
            ]

            async def _fake_create(**_kw):
                pl = payloads.pop(0)
                return type("R", (), {"model_dump": lambda self, mode="json": {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(pl)}}], "usage": {"prompt_tokens": 150, "completion_tokens": 40}}})()

            fake_client = type("C", (), {"chat": type("Ch", (), {"completions": type("Cp", (), {"create": staticmethod(_fake_create)})()})(), "close": staticmethod(lambda: asyncio.sleep(0))})()
            ledger = StudyLedger(Path(tmp) / "eb.sqlite3")
            ledger.init_ephemeral_study("s_eb", BudgetConfig(max_llm_requests=10, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw = LLMGateway(GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")), ledger, study_id="s_eb", text_client=fake_client)  # type: ignore[arg-type]

            out_e1 = asyncio.run(
                investigate_edge_external_baseline(
                    mode="vanilla_single_turn_llm",
                    study_id="s_eb",
                    edge=edge,
                    target_work=target,
                    citing_work=citing,
                    citing_version=ver,
                    doc=pdoc,
                    contributions=[Contribution(contribution_id="c1", work_id="W1", name="AlphaNet")],
                    target_evidences=[t_ev],
                    gateway=gw,
                )
            )
            self.assertEqual(len(out_e1.claims), 1)
            self.assertEqual(out_e1.evidence[-1].locator.kind, "metadata_record")
            self.assertFalse(out_e1.evidence[-1].verified)

            out_e2 = asyncio.run(
                investigate_edge_external_baseline(
                    mode="bm25_top5_rag_no_biblio",
                    study_id="s_eb",
                    edge=edge,
                    target_work=target,
                    citing_work=citing,
                    citing_version=ver,
                    doc=pdoc,
                    contributions=[Contribution(contribution_id="c1", work_id="W1", name="AlphaNet")],
                    target_evidences=[t_ev],
                    gateway=gw,
                )
            )
            self.assertEqual(len(out_e2.claims), 1)
            self.assertEqual(out_e2.evidence[-1].locator.kind, "pdf_char_range")
            self.assertTrue(out_e2.evidence[-1].verified)

            # Verify `run_paired_ablation_experiment` distinguishes grounded vs ungrounded claims in aggregate_by_mode
            payloads.extend(
                [
                    {
                        "claims": [
                            {
                                "object": "AlphaNet",
                                "operation": "extend",
                                "purpose": "proposed_system_backbone",
                                "modification": "partial_component",
                                "evaluation": None,
                                "scope": "Abstract guess",
                                "statement_zh": "猜测扩展了 AlphaNet。",
                                "evidence_quote": "This quote does not exist anywhere in the paper.",
                                "page_hint": 1,
                            }
                        ]
                    },
                    {
                        "claims": [
                            {
                                "object": "AlphaNet",
                                "operation": "extend",
                                "purpose": "proposed_system_backbone",
                                "modification": "partial_component",
                                "evaluation": None,
                                "scope": "Method",
                                "statement_zh": "扩展了 AlphaNet 的稀疏路由头。",
                                "evidence_quote": "We extend AlphaNet by adding a sparse routing head.",
                                "page_hint": 2,
                            }
                        ]
                    },
                ]
            )
            paired_rep = asyncio.run(
                run_paired_ablation_experiment(
                    experiment_id="exp_grounded_split",
                    cases=[
                        PairedEdgeCaseInput(
                            edge=edge,
                            target_work=target,
                            citing_work=citing,
                            citing_version=ver,
                            parsed_doc=pdoc,
                            contributions=[Contribution(contribution_id="c1", work_id="W1", name="AlphaNet")],
                            target_evidences=[t_ev],
                        )
                    ],
                    contract=load_study_input(),
                    output_dir=Path(tmp) / "ablation_out",
                    modes=("vanilla_single_turn_llm", "bm25_top5_rag_no_biblio"),
                    gateway_client=fake_client,
                )
            )
            self.assertEqual(paired_rep.aggregate_by_mode["vanilla_single_turn_llm"]["published_claims_total"], 1)
            self.assertEqual(paired_rep.aggregate_by_mode["vanilla_single_turn_llm"]["grounded_claims_total"], 0)
            self.assertEqual(paired_rep.aggregate_by_mode["vanilla_single_turn_llm"]["ungrounded_claims_total"], 1)
            self.assertEqual(paired_rep.aggregate_by_mode["bm25_top5_rag_no_biblio"]["published_claims_total"], 1)
            self.assertEqual(paired_rep.aggregate_by_mode["bm25_top5_rag_no_biblio"]["grounded_claims_total"], 1)
            self.assertEqual(paired_rep.aggregate_by_mode["bm25_top5_rag_no_biblio"]["ungrounded_claims_total"], 0)


if __name__ == "__main__":
    unittest.main()
