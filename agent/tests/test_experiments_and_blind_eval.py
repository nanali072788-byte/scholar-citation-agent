"""Domain tests for `agent/experiments.py` and `agent/blind_eval.py`."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from backend.storage import ROOT as REPO_ROOT

from agent.blind_eval import evaluate_locked_predictions, predict_locked_blind_set
from agent.experiments import (
    EXPERIMENT_MODE_SPECS,
    load_paired_cases_from_snapshot,
    run_deterministic_retraction_experiment,
)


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
            self.assertEqual(set(EXPERIMENT_MODE_SPECS.keys()), {"fixed_window", "equal_budget_window", "autonomous_no_verifier", "full_agent"})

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


if __name__ == "__main__":
    unittest.main()
