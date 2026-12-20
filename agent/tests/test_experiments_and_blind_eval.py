"""Domain tests for `agent/experiments.py` and `agent/blind_eval.py`."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

from backend.storage import ROOT as REPO_ROOT

from agent.blind_eval import (
    _predicted_claim_matches_gold_evidence,
    compare_locked_evaluations,
    evaluate_locked_predictions,
    predict_locked_blind_set,
)
from agent.contracts import BudgetConfig, CitationEdge, Contribution, DateRange, Evidence, EvidenceLocator, Work, WorkVersion
from agent.experiments import (
    EXPERIMENT_MODE_SPECS,
    PairedEdgeCaseInput,
    _quote_is_target_anchored,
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
    def test_deterministic_retraction_on_showcase_snapshot(self) -> None:
        showcase = REPO_ROOT / "outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z"
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "retraction.json"
            rep = run_deterministic_retraction_experiment(
                showcase,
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
        # Exercise stratification without requiring the private paper cache.
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_paired_cases_from_snapshot(showcase, cache_dir=tmp), [])
            pdf = Path(tmp) / "sample.pdf"
            with pymupdf.open() as doc:
                doc.new_page().insert_text((72, 72), "Synthetic document for sampling tests.")
                doc.save(pdf)
            evidence = json.loads((showcase / "evidence.json").read_bytes())["evidence"]
            index = {e["content_sha256"]: pdf for e in evidence if e.get("content_sha256")}
            with patch("agent.experiments.index_pdf_cache_by_sha256", return_value=index):
                cases = load_paired_cases_from_snapshot(showcase, max_cases=3, cache_dir=tmp)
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
                                    "reviewed": True,
                                    "gold_claim_units": [
                                        {
                                            "action": "extend",
                                            "operation": "adapt",
                                            "purpose": "proposed_system_backbone",
                                            "modification": "partial_component",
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

    def test_blind_eval_rejects_blank_gold_fixes_fake_attribution_accuracy_and_checks_fine_semantics(self) -> None:
        # Unannotated gold evidence (empty spans/quotes/pages) MUST NEVER match!
        pred_sample = {
            "action": "extend",
            "sentiment": "neutral",
            "semantics": {"operation": "extend", "purpose": "proposed_system_backbone", "modification": "full_system"},
            "evidence_locators": [
                {"kind": "reference_entry", "locator": {"page": 9}},
                {"kind": "body", "locator": {"page": 4, "char_start": 10, "char_end": 80}, "quote": "We extend AlphaNet."},
            ],
        }
        empty_gold_unit = {
            "action": "extend",
            "operation": "extend",
            "purpose": "proposed_system_backbone",
            "modification": "full_system",
            "sentiment": "neutral",
            "eval_target": None,
            "pages": set(),
            "spans": [],
            "quotes": [],
        }
        self.assertFalse(_predicted_claim_matches_gold_evidence(pred_sample, empty_gold_unit))

        with tempfile.TemporaryDirectory() as tmp:
            preds_p = Path(tmp) / "preds.json"
            preds_p.write_text(
                json.dumps(
                    {
                        "prediction_partition": "locked_blind_predictions",
                        "study_id": "blind_guard",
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
                                "published_predictions": [pred_sample],
                                "edge_cost": {"llm_requests": 2, "prompt_tokens": 500, "completion_tokens": 50},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # 1. Completely blank human gold MUST be rejected!
            blank_gold_p = Path(tmp) / "blank_gold.json"
            blank_gold_p.write_text(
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
                                "adjudicated_gold": {"adjudicator_id": "adj1", "gold_claim_units": [], "rationale": ""},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                evaluate_locked_predictions(predictions_path=preds_p, gold_path=blank_gold_p)

            # 2. Explicitly unreviewed readable item (`reviewed: False`) MUST be rejected!
            unrev_gold_p = Path(tmp) / "unrev_gold.json"
            unrev_gold_p.write_text(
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
                                    "adjudicator_id": "adj1",
                                    "reviewed": False,
                                    "gold_claim_units": [],
                                    "rationale": "not done",
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                evaluate_locked_predictions(predictions_path=preds_p, gold_path=unrev_gold_p)

            # 3. Legitimately reviewed 0-claim gold: citation_attribution_accuracy MUST be 0.0 (NOT fake 1.0!)
            zero_gold_p = Path(tmp) / "zero_gold.json"
            zero_gold_p.write_text(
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
                                    "adjudicator_id": "adj1",
                                    "reviewed": True,
                                    "gold_claim_units": [],
                                    "adjudication_rationale": "Target appears only in bibliography without body citation.",
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            rep_zero = evaluate_locked_predictions(predictions_path=preds_p, gold_path=zero_gold_p)
            self.assertEqual(rep_zero.overall_action_metrics["precision"], 0.0)
            self.assertEqual(rep_zero.citation_attribution_accuracy["rate"], 0.0)
            self.assertEqual(rep_zero.structural_binding_completeness["rate"], 1.0)

            # 4. Coarse action matches ("extend"), but operation ("adapt" vs "extend") & modification ("partial_component" vs "full_system") differ:
            #    coarse overall_action_metrics == 1.0, while fine_semantics == 0.0 and per_operation["adapt"]["tp"] == 0!
            mismatch_gold_p = Path(tmp) / "mismatch_gold.json"
            mismatch_gold_p.write_text(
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
                                    "adjudicator_id": "adj1",
                                    "reviewed": True,
                                    "gold_claim_units": [
                                        {
                                            "action": "extend",
                                            "operation": "adapt",
                                            "purpose": "proposed_system_backbone",
                                            "modification": "partial_component",
                                            "evidence_pages": [4],
                                            "evidence_spans": [{"page": 4, "char_start": 15, "char_end": 65}],
                                        }
                                    ],
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            rep_mm = evaluate_locked_predictions(predictions_path=preds_p, gold_path=mismatch_gold_p)
            self.assertEqual(rep_mm.overall_action_metrics["f1"], 1.0)
            self.assertEqual(rep_mm.overall_fine_semantics_metrics["tp"], 0)
            self.assertEqual(rep_mm.overall_fine_semantics_metrics["f1"], 0.0)
            self.assertEqual(rep_mm.per_operation_metrics["adapt"]["tp"], 0)
            self.assertEqual(rep_mm.per_operation_metrics["extend"]["fp"], 1)

    def test_external_baseline_e1_rejects_unanchored_verbatim_page1_abstract_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "e1_anchor.pdf"
            doc_pdf = pymupdf.open()
            p1 = doc_pdf.new_page()
            p1.insert_text((50, 70), "System Paper\nAbstract\nGeneral introduction without mentioning the method at all.")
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

            # E1 copies a verbatim Page-1 sentence that never mentions AlphaNet or Jane Doe!
            unanchored_payload = {
                "claims": [
                    {
                        "object": "AlphaNet",
                        "operation": "extend",
                        "purpose": "proposed_system_backbone",
                        "modification": "partial_component",
                        "evaluation": None,
                        "scope": "Abstract",
                        "statement_zh": "基于摘要猜测扩展了 AlphaNet。",
                        "evidence_quote": "General introduction without mentioning the method at all.",
                        "page_hint": 1,
                    }
                ]
            }

            async def _fake_create(**_kw):
                return type("R", (), {"model_dump": lambda self, mode="json": {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(unanchored_payload)}}], "usage": {"prompt_tokens": 120, "completion_tokens": 35}}})()

            fake_client = type("C", (), {"chat": type("Ch", (), {"completions": type("Cp", (), {"create": staticmethod(_fake_create)})()})(), "close": staticmethod(lambda: asyncio.sleep(0))})()
            ledger = StudyLedger(Path(tmp) / "eb2.sqlite3")
            ledger.init_ephemeral_study("s_eb2", BudgetConfig(max_llm_requests=10, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw = LLMGateway(GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")), ledger, study_id="s_eb2", text_client=fake_client)  # type: ignore[arg-type]

            out_e1 = asyncio.run(
                investigate_edge_external_baseline(
                    mode="vanilla_single_turn_llm",
                    study_id="s_eb2",
                    edge=edge,
                    target_work=target,
                    citing_work=citing,
                    citing_version=ver,
                    doc=pdoc,
                    contributions=[Contribution(contribution_id="c1", work_id="W1", name="AlphaNet", aliases=["AlphaNet"])],
                    target_evidences=[t_ev],
                    gateway=gw,
                )
            )
            ev = out_e1.evidence[-1]
            self.assertFalse(ev.verified)
            self.assertTrue(ev.metadata.get("span_exists_in_pdf"))
            self.assertFalse(ev.metadata.get("target_anchored"))

            paired_rep = asyncio.run(
                run_paired_ablation_experiment(
                    experiment_id="exp_unanchored_e1",
                    cases=[
                        PairedEdgeCaseInput(
                            edge=edge,
                            target_work=target,
                            citing_work=citing,
                            citing_version=ver,
                            parsed_doc=pdoc,
                            contributions=[Contribution(contribution_id="c1", work_id="W1", name="AlphaNet", aliases=["AlphaNet"])],
                            target_evidences=[t_ev],
                        )
                    ],
                    contract=load_study_input(),
                    output_dir=Path(tmp) / "ablation_e1_out",
                    modes=("vanilla_single_turn_llm",),
                    gateway_client=fake_client,
                )
            )
            agg = paired_rep.aggregate_by_mode["vanilla_single_turn_llm"]
            self.assertEqual(agg["grounded_claims_total"], 0)
            self.assertEqual(agg["ungrounded_claims_total"], 1)
            self.assertEqual(agg["span_only_unanchored_claims_total"], 1)

    def test_phase1_blind_eval_closes_all_five_audit_loopholes(self) -> None:
        """Phase 1 regression: per-item review/rationale, lock hash, fine semantics N/A, strict evidence hierarchy."""
        lock_sha = "f" * 64
        pred_claim = {
            "action": "extend",
            "sentiment": "neutral",
            "semantics": {"operation": "adapt", "purpose": "proposed_system_backbone", "modification": "partial_component"},
            "evidence_locators": [
                {"kind": "reference_entry", "locator": {"page": 9}},
                {"kind": "body", "locator": {"page": 4, "char_start": 20, "char_end": 50}, "quote": "We adapt AlphaNet for decoding."},
            ],
        }

        # 5a. Same-page disjoint spans [20, 50) vs [230, 300) MUST return False (never degrade to page match!)
        disjoint_gold = {
            "action": "extend",
            "operation": "adapt",
            "purpose": "proposed_system_backbone",
            "modification": "partial_component",
            "sentiment": "neutral",
            "eval_target": None,
            "has_fine_semantics": True,
            "evidence_granularity": "char_span",
            "pages": {4},
            "spans": [(4, 230, 300)],
            "quotes": [],
        }
        self.assertFalse(_predicted_claim_matches_gold_evidence(pred_claim, disjoint_gold))

        # 5b. Empty predicted quote MUST return False against gold quote (no `"" in gq` vacuous True!)
        empty_quote_pred = {
            "action": "extend",
            "evidence_locators": [{"kind": "body", "locator": {"page": 4}, "quote": ""}],
        }
        quote_gold = {
            "action": "extend",
            "operation": "adapt",
            "purpose": "proposed_system_backbone",
            "modification": "partial_component",
            "sentiment": "neutral",
            "eval_target": None,
            "has_fine_semantics": True,
            "evidence_granularity": "verbatim_quote",
            "pages": {4},
            "spans": [],
            "quotes": ["We adapt AlphaNet for decoding."],
        }
        self.assertFalse(_predicted_claim_matches_gold_evidence(empty_quote_pred, quote_gold))
        self.assertTrue(_predicted_claim_matches_gold_evidence(pred_claim, quote_gold))

        with tempfile.TemporaryDirectory() as tmp:
            # Build 3-item locked predictions with artifact_kind & lock_manifest_sha256
            pred_items = []
            for idx in range(1, 4):
                pred_items.append(
                    {
                        "edge_id": f"edge:W1<-W{idx}",
                        "target_work_id": "W1",
                        "citing_work_id": f"W{idx}",
                        "locked_version_id": "v1",
                        "content_sha256": f"{idx}" * 64,
                        "readable_for_annotation": True,
                        "access_status": "ok",
                        "binding": "bound",
                        "published_predictions": [pred_claim] if idx == 1 else [],
                        "edge_cost": {"llm_requests": 1, "prompt_tokens": 100, "completion_tokens": 20},
                    }
                )
            preds_p = Path(tmp) / "frozen_preds.json"
            preds_p.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "artifact_kind": "frozen_locked_blind_predictions",
                        "prediction_partition": "locked_blind_predictions",
                        "study_id": "phase1_lock_test",
                        "provenance": {"lock_manifest_sha256": lock_sha},
                        "items": pred_items,
                    }
                ),
                encoding="utf-8",
            )

            def _make_gold(items_override: list[dict], *, gold_lock: str | None = lock_sha) -> Path:
                doc = {
                    "schema_version": 2,
                    "sheet_kind": "adjudicated_blind_gold_27",
                    "human_labels_populated": True,
                    "items": items_override,
                }
                if gold_lock is not None:
                    doc["lock_manifest_sha256"] = gold_lock
                p = Path(tmp) / f"gold_{abs(hash(json.dumps(doc, sort_keys=True)))}.json"
                p.write_text(json.dumps(doc), encoding="utf-8")
                return p

            valid_items = [
                {
                    "edge_id": "edge:W1<-W1",
                    "target_work_id": "W1",
                    "citing_work_id": "W1",
                    "locked_version_id": "v1",
                    "content_sha256": "1" * 64,
                    "adjudicated_gold": {
                        "adjudicator_id": "c_adj",
                        "reviewed": True,
                        "gold_claim_units": [
                            {
                                "action": "extend",
                                "operation": "adapt",
                                "purpose": "proposed_system_backbone",
                                "modification": "partial_component",
                                "evidence_pages": [4],
                                "evidence_quotes": ["We adapt AlphaNet for decoding."],
                            }
                        ],
                    },
                },
                {
                    "edge_id": "edge:W1<-W2",
                    "target_work_id": "W1",
                    "citing_work_id": "W2",
                    "locked_version_id": "v1",
                    "content_sha256": "2" * 64,
                    "adjudicated_gold": {
                        "adjudicator_id": "c_adj",
                        "reviewed": True,
                        "gold_claim_units": [],
                        "adjudication_rationale": "Checked full text; target only appears in references.",
                    },
                },
                {
                    "edge_id": "edge:W1<-W3",
                    "target_work_id": "W1",
                    "citing_work_id": "W3",
                    "locked_version_id": "v1",
                    "content_sha256": "3" * 64,
                    "adjudicated_gold": {
                        "adjudicator_id": "c_adj",
                        "reviewed": True,
                        "gold_claim_units": [],
                        "adjudication_rationale": "Verified no substantive citation to target.",
                    },
                },
            ]

            # 1. Partial review (item 2 missing `reviewed: True`) MUST raise ValueError
            partial_items = json.loads(json.dumps(valid_items))
            del partial_items[1]["adjudicated_gold"]["reviewed"]
            with self.assertRaises(ValueError):
                evaluate_locked_predictions(predictions_path=preds_p, gold_path=_make_gold(partial_items))

            # 2. Zero-claim item missing `adjudication_rationale` MUST raise ValueError
            no_rat_items = json.loads(json.dumps(valid_items))
            no_rat_items[2]["adjudicated_gold"]["adjudication_rationale"] = "   "
            with self.assertRaises(ValueError):
                evaluate_locked_predictions(predictions_path=preds_p, gold_path=_make_gold(no_rat_items))

            # 3. Missing or mismatched top-level `lock_manifest_sha256` MUST raise ValueError
            with self.assertRaises(ValueError):
                evaluate_locked_predictions(predictions_path=preds_p, gold_path=_make_gold(valid_items, gold_lock=None))
            with self.assertRaises(ValueError):
                evaluate_locked_predictions(predictions_path=preds_p, gold_path=_make_gold(valid_items, gold_lock="0" * 64))

            # 4. Omitting fine semantics (`operation`/`purpose`/`modification`) returns `not_applicable`, NEVER 1.0!
            coarse_only_items = json.loads(json.dumps(valid_items))
            coarse_only_items[0]["adjudicated_gold"]["gold_claim_units"] = [
                {"action": "extend", "evidence_pages": [4]}  # page_only & no fine semantics
            ]
            rep_coarse = evaluate_locked_predictions(predictions_path=preds_p, gold_path=_make_gold(coarse_only_items))
            self.assertEqual(rep_coarse.overall_action_metrics["f1"], 1.0)
            self.assertEqual(rep_coarse.overall_fine_semantics_metrics["status"], "not_applicable")
            self.assertEqual(rep_coarse.overall_fine_semantics_metrics["reason"], "incomplete_fine_semantics_gold_coverage")
            self.assertEqual(rep_coarse.overall_fine_semantics_metrics["f1"], "not_applicable")
            self.assertEqual(rep_coarse.fine_semantics_annotation_coverage["annotated_gold_units"], 0)
            self.assertEqual(rep_coarse.per_operation_metrics["adapt"]["tp"], 0)
            self.assertEqual(rep_coarse.evidence_granularity_breakdown["page_only"], 1)
            self.assertEqual(rep_coarse.span_or_quote_evidence_alignment_metrics["status"], "not_applicable")
            self.assertEqual(rep_coarse.page_only_evidence_alignment_metrics["f1"], 1.0)

            # 5. Fully valid gold with quote passes and splits span_or_quote vs page_only
            rep_ok = evaluate_locked_predictions(predictions_path=preds_p, gold_path=_make_gold(valid_items))
            self.assertEqual(rep_ok.overall_action_metrics["f1"], 1.0)
            self.assertEqual(rep_ok.overall_fine_semantics_metrics["f1"], 1.0)
            self.assertEqual(rep_ok.evidence_granularity_breakdown["verbatim_quote"], 1)
            self.assertEqual(rep_ok.span_or_quote_evidence_alignment_metrics["f1"], 1.0)
            self.assertEqual(rep_ok.page_only_evidence_alignment_metrics["status"], "not_applicable")

        # 6. Verify workbench renderer does not hardcode `reviewed: true` when importing JSON
        workbench_src = (REPO_ROOT / "scripts" / "render_blind_annotator.py").read_text(encoding="utf-8")
        self.assertIn("reviewed: Boolean(ag.reviewed)", workbench_src)
        self.assertNotIn("reviewed: true,", workbench_src)

    def test_phase4_his_short_acronym_case_sensitive_and_stopword_guard(self) -> None:
        """Phase 4 regression: short uppercase acronym HIS must never collide with English pronoun `his`."""
        target = Work(
            work_id="W_HIS",
            title="HIS: Hidden Information State Spoken Dialogue Manager",
            authors=["Steve Young", "Milica Gasic"],
            year=2010,
            role="target",
        )
        contribs = [Contribution(contribution_id="c1", work_id="W_HIS", name="HIS", aliases=["HIS"])]
        # Lowercase pronoun 'his' -> False
        self.assertFalse(
            _quote_is_target_anchored(
                "In his study, the author used a separate dataset.",
                surrounding_text="",
                target_work=target,
                contributions=contribs,
            )
        )
        # All-caps heading containing 'HIS' without any citation marker / title clue / author surname -> False
        self.assertFalse(
            _quote_is_target_anchored(
                "IN HIS STUDY WE TESTED A DATASET.",
                surrounding_text="",
                target_work=target,
                contributions=contribs,
            )
        )
        # All-caps acronym 'HIS' with explicit citation marker and domain clue -> True
        self.assertTrue(
            _quote_is_target_anchored(
                "We compare against HIS [12] on spoken dialogue.",
                surrounding_text="",
                target_work=target,
                contributions=contribs,
            )
        )

    def test_round2_blind_eval_quote_negation_fair_attribution_and_granularity_fp_isolation(self) -> None:
        """Round 2 regressions: negation-flipped quote rejected, fair target_attribution_accuracy for E1/E2 vs
        complete_evidence_chain_rate, and page_only FP does not contaminate span_or_quote precision."""
        # 1. Negation-flipped same-page quote MUST return False
        pred_pos = {
            "action": "compare",
            "evidence_locators": [
                {"kind": "body", "locator": {"page": 2}, "quote": "We adopt Alpha as a baseline."}
            ],
        }
        gold_neg = {
            "action": "compare",
            "operation": "compare",
            "purpose": "experimental_baseline",
            "modification": "none",
            "sentiment": "neutral",
            "eval_target": None,
            "has_fine_semantics": True,
            "evidence_granularity": "verbatim_quote",
            "pages": {2},
            "spans": [],
            "quotes": ["We do not adopt Beta as a baseline."],
        }
        self.assertFalse(_predicted_claim_matches_gold_evidence(pred_pos, gold_neg))

        lock_sha = "e" * 64
        with tempfile.TemporaryDirectory() as tmp:
            # 2. Fair attribution for E2 (binding=unbound, no reference_entry) vs Full Agent (binding=bound + reference_entry),
            #    AND granularity FP isolation (paper 1 exact quote matched, paper 2 wrong page_only prediction)
            gold_doc = {
                "schema_version": 2,
                "sheet_kind": "adjudicated_blind_gold_27",
                "human_labels_populated": True,
                "lock_manifest_sha256": lock_sha,
                "items": [
                    {
                        "edge_id": "edge:W1<-W1",
                        "target_work_id": "W1",
                        "citing_work_id": "W1",
                        "locked_version_id": "v1",
                        "content_sha256": "1" * 64,
                        "adjudicated_gold": {
                            "adjudicator_id": "adj",
                            "reviewed": True,
                            "gold_claim_units": [
                                {
                                    "action": "extend",
                                    "operation": "adapt",
                                    "purpose": "proposed_system_backbone",
                                    "modification": "partial_component",
                                    "evidence_pages": [3],
                                    "evidence_quotes": ["We adapt AlphaNet by replacing its vocoder head."],
                                }
                            ],
                        },
                    },
                    {
                        "edge_id": "edge:W1<-W2",
                        "target_work_id": "W1",
                        "citing_work_id": "W2",
                        "locked_version_id": "v1",
                        "content_sha256": "2" * 64,
                        "adjudicated_gold": {
                            "adjudicator_id": "adj",
                            "reviewed": True,
                            "gold_claim_units": [
                                {
                                    "action": "compare",
                                    "operation": "compare",
                                    "purpose": "experimental_baseline",
                                    "modification": "none",
                                    "evidence_pages": [5],
                                }
                            ],
                        },
                    },
                ],
            }
            gold_p = Path(tmp) / "gold.json"
            gold_p.write_text(json.dumps(gold_doc), encoding="utf-8")

            # E2 prediction: matches W1 exact quote (unbound, no ref_entry), misses W2 page (predicts page 8 vs gold page 5)
            e2_preds = {
                "schema_version": 2,
                "artifact_kind": "frozen_locked_blind_predictions",
                "prediction_partition": "locked_blind_predictions",
                "study_id": "e2_fair_test",
                "experiment_mode": "bm25_top5_rag_no_biblio",
                "experiment_group_code": "E2",
                "provenance": {"lock_manifest_sha256": lock_sha},
                "items": [
                    {
                        "edge_id": "edge:W1<-W1",
                        "target_work_id": "W1",
                        "citing_work_id": "W1",
                        "locked_version_id": "v1",
                        "content_sha256": "1" * 64,
                        "readable_for_annotation": True,
                        "access_status": "ok",
                        "binding": "unbound",
                        "published_predictions": [
                            {
                                "action": "extend",
                                "semantics": {"operation": "adapt", "purpose": "proposed_system_backbone", "modification": "partial_component"},
                                "evidence_locators": [
                                    {"kind": "body", "locator": {"page": 3, "char_start": 10, "char_end": 60}, "quote": "We adapt AlphaNet by replacing its vocoder head."}
                                ],
                            }
                        ],
                        "edge_cost": {"llm_requests": 1, "prompt_tokens": 300, "completion_tokens": 50},
                    },
                    {
                        "edge_id": "edge:W1<-W2",
                        "target_work_id": "W1",
                        "citing_work_id": "W2",
                        "locked_version_id": "v1",
                        "content_sha256": "2" * 64,
                        "readable_for_annotation": True,
                        "access_status": "ok",
                        "binding": "unbound",
                        "published_predictions": [
                            {
                                "action": "compare",
                                "semantics": {"operation": "compare", "purpose": "experimental_baseline", "modification": "none"},
                                "evidence_locators": [
                                    {"kind": "body", "locator": {"page": 8}, "quote": "Unrelated table on page 8."}
                                ],
                            }
                        ],
                        "edge_cost": {"llm_requests": 1, "prompt_tokens": 300, "completion_tokens": 50},
                    },
                ],
            }
            e2_p = Path(tmp) / "e2_preds.json"
            e2_p.write_text(json.dumps(e2_preds), encoding="utf-8")

            rep_e2 = evaluate_locked_predictions(predictions_path=e2_p, gold_path=gold_p)
            # Fair target_attribution_accuracy = 1/2 = 0.5 (NOT 0.0!)
            self.assertEqual(rep_e2.target_attribution_accuracy["rate"], 0.5)
            # Complete evidence chain rate = 0.0 (E2 has no bibliography binding)
            self.assertEqual(rep_e2.complete_evidence_chain_rate["rate"], 0.0)
            # Granularity FP isolation: W1 exact quote matched -> span_or_quote precision MUST be 1.0 (not 0.5!)
            self.assertEqual(rep_e2.span_or_quote_evidence_alignment_metrics["precision"], 1.0)
            self.assertEqual(rep_e2.span_or_quote_evidence_alignment_metrics["f1"], 1.0)
            # W2 missed page_only -> page_only precision = 0.0, fp = 1
            self.assertEqual(rep_e2.page_only_evidence_alignment_metrics["fp"], 1)
            self.assertEqual(rep_e2.page_only_evidence_alignment_metrics["precision"], 0.0)


if __name__ == "__main__":
    unittest.main()
