"""T7 offline tests: 4-mode paired ablation (`A/B/C/D`), Harness constraint tiers, deterministic retraction, raw-material masking (`E03`), and Layer C blind-evaluation handoff export."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock

from backend.storage import ROOT as REPO_ROOT

from agent.__main__ import main as cli_main
from agent.experiments import (
    EXPERIMENT_MODE_SPECS,
    ExperimentMode,
    HarnessConstraintTier,
    PairedEdgeCaseInput,
    RawMaterialMaskingSpec,
    export_c_evaluation_bundle,
    resolve_experiment_mode_kwargs,
    run_deterministic_retraction_experiment,
    run_harness_constraint_experiment,
    run_paired_ablation_experiment,
    run_raw_material_masking_experiment,
)
from agent.reading import index_raw_pages
from agent.review import load_honor_registry
from agent.schemas import (
    CitationEdge,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    Work,
    WorkVersion,
)
from agent.sources import load_study_input
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()

FROZEN_SNAP_DIR = (
    REPO_ROOT
    / "outputs"
    / "sjtu_yukai_20261215"
    / "agent"
    / "snap_20261215T160540Z"
)


def _chat_json(payload: dict | str, prompt_tokens: int = 320, completion_tokens: int = 75) -> dict:
    content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return {
        "id": "chatcmpl-t7-test",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _mock_client(*responses: dict) -> object:
    create_mock = AsyncMock(side_effect=list(responses))
    completions = type("Completions", (), {"create": create_mock})()
    chat = type("Chat", (), {"completions": completions})()
    return type("FakeClient", (), {"chat": chat})()


class ExperimentsAndEvalHandoffTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.contract = load_study_input()
        self.registry = load_honor_registry()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_long_multi_anchor_case(self) -> tuple[PairedEdgeCaseInput, str, str, str]:
        filler = " ".join(
            f"Detailed acoustic modeling background paragraph sentence number {i} discussing general prosody."
            for i in range(1, 35)
        )
        pages = [
            (
                "Long-Context Dialectal Speech Synthesis\n"
                "Shrikanth Narayanan, Fellow, IEEE, University of Southern California\n"
                "1 Introduction\n"
                "Flow-matching TTS systems have progressed rapidly [11, 12, 13].\n"
                "Recent surveys summarize non-autoregressive TTS models [11, 12].\n"
                "Zero-shot cloning remains an active research direction [11, 13].\n"
                + filler
            ),
            (
                "2 Background\n"
                + filler
                + "\n4 Dialectal Adapter Method\n"
                "Specifically, we extend F5-TTS [11] by inserting a pitch-contour adapter into its Sway Sampling loop.\n"
            ),
            (
                "References\n"
                "[11] Yushen Chen, Kai Yu, F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching, 2025.acl-long.313.\n"
                "[12] Other Author, Vocoder Baseline, 2024.\n"
                "[13] Third Author, Codec TTS, 2024.\n"
            ),
        ]
        doc = index_raw_pages(
            pages,
            version_id="isca:2026-long",
            work_id="W9400000001",
            content_sha256="f" * 64,
            source_url="https://www.isca-archive.org/interspeech_2026/long1.pdf",
        )
        intro_sid = next(
            s.sentence_id for s in doc.sentences if "progressed rapidly" in s.text
        )
        extend_sid = next(
            s.sentence_id for s in doc.sentences if "pitch-contour adapter" in s.text
        )
        ref_id = next(r.entry_id for r in doc.references if r.ref_number == "11")

        target = Work(
            work_id="W4412945617",
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Kai Yu"],
            year=2025,
            role="target",
        )
        citing = Work(
            work_id="W9400000001",
            title="Long-Context Dialectal Speech Synthesis",
            authors=["Shrikanth Narayanan"],
            year=2026,
            role="citing",
        )
        contribs = [
            Contribution(
                contribution_id="contrib:f5tts",
                work_id="W4412945617",
                name="F5-TTS",
                kind="model",
                aliases=["Sway Sampling"],
            )
        ]
        target_evs = [
            Evidence(
                evidence_id="ev:target:f5",
                kind="work_contribution",
                work_id="W4412945617",
                source_url="https://aclanthology.org/2025.acl-long.313.pdf",
                locator=EvidenceLocator(kind="pdf_page_note", page=1),
                quote="F5-TTS flow-matching TTS with Sway Sampling.",
                verified=True,
            ),
            Evidence(
                evidence_id="ev:target:date",
                kind="date",
                work_id="W4412945617",
                source_url="https://aclanthology.org/2025.acl-long.313.pdf",
                locator=EvidenceLocator(kind="metadata_record", note="date"),
                quote="2025-07",
                verified=True,
            ),
        ]
        edge = CitationEdge(
            edge_id="edge:W4412945617<-W9400000001",
            target_work_id="W4412945617",
            citing_work_id="W9400000001",
            version_ids=["isca:2026-long"],
            access="ok",
            chronology="strict_post_publication",
            overlap="no_overlap_found",
        )
        ver = WorkVersion(
            version_id="isca:2026-long",
            work_id="W9400000001",
            date_range=DateRange(
                date_from="2026-08-01",
                date_to="2026-08-01",
                date_basis="proceedings_month",
            ),
            publication_stage="published",
            source_url="https://www.isca-archive.org/interspeech_2026/long1.pdf",
            snapshot_ref="snap:long1",
        )
        case = PairedEdgeCaseInput(
            edge=edge,
            target_work=target,
            citing_work=citing,
            contributions=contribs,
            target_evidences=target_evs,
            registered_docs={"isca:2026-long": doc},
            registered_versions={"isca:2026-long": ver},
        )
        return case, intro_sid, extend_sid, ref_id

    async def test_paired_abcd_ablation_equal_budget_matching_and_group_c_isolation(self) -> None:
        case, _intro_sid, extend_sid, ref_id = self._make_long_multi_anchor_case()
        # Force `short_doc_char_threshold` small on D/C via contract-consistent behavior?
        # Even simpler: check mode specs & run paired A/B/C/D!
        self.assertEqual(set(EXPERIMENT_MODE_SPECS.keys()), {
            "fixed_window",
            "equal_budget_window",
            "autonomous_no_verifier",
            "full_agent",
        })
        c_kw = resolve_experiment_mode_kwargs("autonomous_no_verifier")
        self.assertIs(c_kw["extra_manifest_meta"]["formal_report_eligible"], False)
        self.assertIs(c_kw["extra_manifest_meta"]["experimental_isolated"], True)

        submit_extend = {
            "call": {
                "action": "submit",
                "version_id": "isca:2026-long",
                "proposals": [
                    {
                        "contribution_id": "contrib:f5tts",
                        "subject": "Section 4 Dialectal Adapter",
                        "action": "extend",
                        "object": "F5-TTS",
                        "scope": "pitch-contour adapter in Sway Sampling",
                        "sentiment": "neutral",
                        "sentiment_target": None,
                        "text": "在 Sway Sampling 循环中加入音高轮廓适配器以扩展 F5-TTS。",
                        "sentence_ids": [extend_sid],
                        "reference_entry_ids": [ref_id],
                        "limiting_sentence_ids": [],
                    }
                ],
            },
            "observed_ids": [extend_sid],
            "gap": "",
            "reason": "submit extend",
        }
        abstain_fixed = {
            "call": {
                "action": "abstain",
                "unresolved_gap": "Fixed 3-anchor window only shows grouped intro citations",
            },
            "observed_ids": [],
            "gap": "unread anchor 4",
            "reason": "abstain in fixed window",
        }
        l4_ok = {
            "verdict": "SUPPORTED",
            "counterexample": None,
            "strongest_alternative_reading": None,
            "reason": "Directly supported by Section 4 sentence.",
        }

        def _factory(mode: ExperimentMode, _eid: str) -> object:
            if mode == "fixed_window":
                return _mock_client(_chat_json(abstain_fixed, prompt_tokens=450))
            if mode == "equal_budget_window":
                return _mock_client(_chat_json(submit_extend, prompt_tokens=1180), _chat_json(l4_ok, prompt_tokens=220))
            if mode == "autonomous_no_verifier":
                # Notice: 0 L4 responses queued — L4 verifier is disabled in Group C!
                return _mock_client(_chat_json(submit_extend, prompt_tokens=1200))
            # Group D (`full_agent`)
            return _mock_client(_chat_json(submit_extend, prompt_tokens=1200), _chat_json(l4_ok, prompt_tokens=220))

        report = await run_paired_ablation_experiment(
            experiment_id="exp_t7_abcd",
            cases=[case],
            contract=self.contract,
            output_dir=self.tmp_path / "ablation_abcd",
            gateway_client_factory=_factory,
            honor_registry=self.registry,
        )
        eid = case.edge.edge_id
        rec_a = report.per_edge_results[eid]["fixed_window"]
        rec_b = report.per_edge_results[eid]["equal_budget_window"]
        rec_c = report.per_edge_results[eid]["autonomous_no_verifier"]
        rec_d = report.per_edge_results[eid]["full_agent"]

        # Group B's static equal budget tokens matched Group D's measured Explorer prompt tokens (1200)!
        self.assertEqual(rec_b.static_equal_budget_tokens_applied, 1200)
        self.assertEqual(len(rec_a.published_claims), 0)
        self.assertEqual(len(rec_b.published_claims), 1)
        # Group C (`autonomous_no_verifier`): L4 skipped, `experiment_unverified=True`, `formal_report_eligible=False`!
        self.assertEqual(rec_c.l4_prompt_tokens, 0)
        self.assertFalse(rec_c.formal_report_eligible)
        self.assertTrue(rec_c.published_claims[0]["experiment_unverified"])
        # Group D (`full_agent`): L4 active, `experiment_unverified=False`, `formal_report_eligible=True`!
        self.assertGreater(rec_d.l4_prompt_tokens, 0)
        self.assertTrue(rec_d.formal_report_eligible)
        self.assertFalse(rec_d.published_claims[0]["experiment_unverified"])
        self.assertEqual(
            report.independent_human_eval_status,
            "awaiting_layer_c_blind_annotation",
        )

    async def test_harness_constraint_strength_three_tier_ablation(self) -> None:
        case, _intro_sid, extend_sid, ref_id = self._make_long_multi_anchor_case()
        # Over-claimed Chinese praise under `sentiment="descriptive"` -> passes minimal_safety_only
        # (marked unverified), but blocked by L3 semantic alignment in `l2_l3_deterministic_only` & `full_l1_to_l5_harness`!
        overclaim_submit = {
            "call": {
                "action": "submit",
                "version_id": "isca:2026-long",
                "proposals": [
                    {
                        "contribution_id": "contrib:f5tts",
                        "subject": "Section 4",
                        "action": "compare",
                        "object": "F5-TTS",
                        "scope": "Section 4",
                        "sentiment": "descriptive",
                        "sentiment_target": None,
                        "text": "施引论文盛赞 F5-TTS 具有卓越优越性。",
                        "sentence_ids": [extend_sid],
                        "reference_entry_ids": [ref_id],
                        "limiting_sentence_ids": [],
                    }
                ],
            },
            "observed_ids": [extend_sid],
            "gap": "",
            "reason": "submit overclaim",
        }
        abstain_followup = {
            "call": {"action": "abstain", "unresolved_gap": "cannot support strong praise"},
            "observed_ids": [],
            "gap": "overclaim",
            "reason": "abstain",
        }

        def _tier_factory(tier: HarnessConstraintTier) -> object:
            if tier == "minimal_safety_only":
                return _mock_client(_chat_json(overclaim_submit))
            return _mock_client(_chat_json(overclaim_submit), _chat_json(abstain_followup))

        res = await run_harness_constraint_experiment(
            experiment_id="exp_t7_harness",
            case=case,
            contract=self.contract,
            output_dir=self.tmp_path / "harness",
            gateway_client_factory=_tier_factory,
            honor_registry=self.registry,
        )
        self.assertEqual(len(res["tiers"]["minimal_safety_only"]["published_claim_ids"]), 1)
        self.assertTrue(
            res["tiers"]["minimal_safety_only"]["claims"][0]["experiment_unverified"]
        )
        self.assertFalse(res["tiers"]["minimal_safety_only"]["formal_report_eligible"])
        self.assertEqual(res["tiers"]["l2_l3_deterministic_only"]["published_claim_ids"], [])
        self.assertEqual(res["tiers"]["full_l1_to_l5_harness"]["published_claim_ids"], [])

    async def test_raw_material_masking_experiment_clears_indices_and_isolated_store(self) -> None:
        case, _intro_sid, extend_sid, ref_id = self._make_long_multi_anchor_case()
        unmasked_client = _mock_client(
            _chat_json(
                {
                    "call": {
                        "action": "submit",
                        "version_id": "isca:2026-long",
                        "proposals": [
                            {
                                "contribution_id": "contrib:f5tts",
                                "subject": "Section 4",
                                "action": "extend",
                                "object": "F5-TTS",
                                "scope": "pitch-contour adapter",
                                "sentiment": "neutral",
                                "sentiment_target": None,
                                "text": "为 F5-TTS 增加音高轮廓适配器。",
                                "sentence_ids": [extend_sid],
                                "reference_entry_ids": [ref_id],
                                "limiting_sentence_ids": [],
                            }
                        ],
                    },
                    "observed_ids": [extend_sid],
                    "gap": "",
                    "reason": "submit unmasked",
                }
            ),
            _chat_json(
                {
                    "verdict": "SUPPORTED",
                    "counterexample": None,
                    "strongest_alternative_reading": None,
                    "reason": "Supported.",
                }
            ),
        )
        masked_client = _mock_client(
            _chat_json(
                {
                    "call": {
                        "action": "abstain",
                        "unresolved_gap": "Target clues and reference masked from raw material",
                    },
                    "observed_ids": [],
                    "gap": "masked",
                    "reason": "abstain after raw masking",
                }
            )
        )
        mask = RawMaterialMaskingSpec(
            mask_label="strip_f5tts_and_byline",
            masked_phrases=["F5-TTS", "Sway Sampling", "[11]", "Shrikanth Narayanan", "Fellow, IEEE"],
        )
        rep = await run_raw_material_masking_experiment(
            experiment_id="exp_t7_mask",
            case=case,
            mask=mask,
            contract=self.contract,
            output_dir=self.tmp_path / "masking",
            unmasked_gateway_client=unmasked_client,
            masked_gateway_client=masked_client,
            honor_registry=self.registry,
        )
        self.assertNotEqual(rep.unmasked_text_sha256, rep.masked_text_sha256)
        self.assertEqual(len(rep.unmasked_published_claims), 1)
        self.assertEqual(rep.unmasked_attributions_count, 1)
        self.assertEqual(len(rep.masked_published_claims), 0)
        self.assertEqual(rep.masked_attributions_count, 0)

    def test_deterministic_retraction_and_c_evaluation_export_on_frozen_snapshot(self) -> None:
        # 1. Deterministic retraction on `[E024]` (`W4412944803` body evidence) via CLI & API
        ret_out = self.tmp_path / "retraction_e024.json"
        rc_ret = cli_main(
            [
                "run-retraction",
                "--study",
                "sjtu_yukai_20261215",
                "--snapshot",
                "snap_20261215T160540Z",
                "--evidence-ids",
                "[E024]",
                "--out-file",
                str(ret_out),
            ]
        )
        self.assertEqual(rc_ret, 0)
        ret_data = json.loads(ret_out.read_text(encoding="utf-8"))
        self.assertEqual(ret_data["total_evidences_tested"], 1)
        t0 = ret_data["transitions"][0]
        self.assertEqual(t0["removed_display_id"], "[E024]")
        self.assertEqual(t0["published_claims_before"], 34)
        self.assertEqual(t0["published_claims_after"], 33)
        self.assertEqual(t0["substantive_usage_or_reuse_works_before"], 3)
        self.assertEqual(t0["substantive_usage_or_reuse_works_after"], 2)

        # 2. Layer C evaluation handoff export via CLI & API
        eval_dir = self.tmp_path / "c_eval_bundle"
        rc_ev = cli_main(
            [
                "export-eval",
                "--study",
                "sjtu_yukai_20261215",
                "--snapshot",
                "snap_20261215T160540Z",
                "--out-dir",
                str(eval_dir),
            ]
        )
        self.assertEqual(rc_ev, 0)
        blind_man = json.loads((eval_dir / "blind_set_manifest.json").read_text(encoding="utf-8"))
        blank_sheet = json.loads(
            (eval_dir / "c_human_annotation_sheet_blank.json").read_text(encoding="utf-8")
        )
        preds = json.loads(
            (eval_dir / "predictions_and_locators.json").read_text(encoding="utf-8")
        )

        self.assertEqual(blind_man["counts"]["total_edges"], 41)
        self.assertEqual(blind_man["counts"]["coverage_loss_unreadable_edges"], 14)
        self.assertGreater(blind_man["counts"]["dev_contact_isolated_edges"], 0)
        self.assertEqual(
            blind_man["counts"]["dev_contact_isolated_edges"]
            + blind_man["counts"]["blind_test_eligible_readable_edges"]
            + blind_man["counts"]["coverage_loss_unreadable_edges"],
            41,
        )
        # Disjoint citing_work_id guarantee between dev and blind sets!
        dev_wids = {r["citing_work_id"] for r in blind_man["dev_contact_isolated_edges"]}
        blind_wids = {r["citing_work_id"] for r in blind_man["blind_test_eligible_readable_edges"]}
        self.assertEqual(dev_wids & blind_wids, set())

        # Strictly blank human labels (`human_labels_populated == False` — zero fabricated human data!)
        self.assertIs(blank_sheet["human_labels_populated"], False)
        for row in blank_sheet["items"]:
            self.assertIsNone(row["adjudicated_gold"])
            self.assertIsNone(row["annotator_1"]["usage_actions"])
            self.assertIsNone(row["annotator_2"]["usage_actions"])
        self.assertEqual(len(preds["edges"]), 41)

    def test_load_paired_cases_from_snapshot_reconstructs_indexed_documents(self) -> None:
        from agent.experiments import load_paired_cases_from_snapshot

        snap_dir = (
            Path(__file__).resolve().parents[2]
            / "outputs"
            / "sjtu_yukai_20261215"
            / "agent"
            / "snap_20261215T160540Z"
        )
        cases = load_paired_cases_from_snapshot(snap_dir, max_cases=2)
        self.assertEqual(len(cases), 2)
        for case in cases:
            self.assertEqual(case.edge.access, "ok")
            self.assertGreater(len(case.registered_docs), 0)
            for vid, doc_idx in case.registered_docs.items():
                self.assertEqual(doc_idx.version_id, vid)
                self.assertEqual(doc_idx.work_id, case.citing_work.work_id)
                self.assertGreater(len(doc_idx.pages), 0)
                self.assertGreater(len(doc_idx.sentences), 0)


if __name__ == "__main__":
    unittest.main()
