"""F7 tests: Calibrated equal-budget A/B/D comparison, fixed-candidate Verifier A/B/C ablation, and retraction/masking attribution."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from backend.storage import ROOT

from agent.context import estimate_serialized_tokens
from agent.experiments import (
    PairedEdgeCaseInput,
    RawMaterialMaskingSpec,
    VerifierConditionName,
    run_deterministic_retraction_experiment,
    run_fixed_candidate_verifier_ablation,
    run_paired_ablation_experiment,
    run_raw_material_masking_experiment,
)
from agent.reading import index_raw_pages
from agent.schemas import (
    CandidateClaimProposal,
    CitationEdge,
    CitationSemantics,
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


class _RealisticBpeMockClient:
    """Simulates a BPE tokenizer (~1.18x estimator scale on full messages) to verify F7.1 overhead calibration."""

    def __init__(self, responses: list[dict[str, Any]], bpe_factor: float = 1.18) -> None:
        self._responses = list(responses)
        self._bpe_factor = bpe_factor
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Completions:
            async def create(self, **kwargs: Any) -> dict[str, Any]:
                outer.calls.append(kwargs)
                msgs = kwargs.get("messages") or []
                est_in = estimate_serialized_tokens(msgs)
                real_in = max(64, int(round(est_in * outer._bpe_factor)))
                if not outer._responses:
                    raise AssertionError("Unexpected extra LLM call in _RealisticBpeMockClient")
                item = outer._responses.pop(0)
                txt = json.dumps(item, ensure_ascii=False)
                real_out = max(20, int(round(len(txt) / 3.4)))
                return {
                    "id": f"chatcmpl_f7_{len(outer.calls)}",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": txt},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": real_in,
                        "completion_tokens": real_out,
                        "total_tokens": real_in + real_out,
                    },
                }

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


class F7FairAblationsTests(unittest.IsolatedAsyncioTestCase):
    def _build_long_synthetic_case(self) -> tuple[PairedEdgeCaseInput, str, str, str]:
        pages = [
            "1 Introduction\nRecent models [1, 2] study speech synthesis.\n"
            + ("Background paragraph discussing acoustic modeling and prosody control in modern neural codecs. " * 220),
            "2 Related Work\n" + ("Detailed survey of flow matching and diffusion models across multilingual datasets. " * 240),
            "3.3 Data Collection\nFigure 1: Pipeline using F5-TTS and MaskGCT to synthesize speech.\n"
            "Specifically, we generate synthetic speech from open-source systems [1, 2] for our benchmark.\n"
            + ("Additional corpus statistics and speaker diversity measurements across 12 languages. " * 220),
            "4 Experiments\n" + ("Evaluation setup, subjective MOS ratings, and listener instructions for quality scoring. " * 240),
            "References\n[1] Y. Chen and K. Yu, F5-TTS: Flow matching speech synthesis, 2024.\n[2] S. Eskimez et al., E2-TTS, 2024.\n",
        ]
        doc = index_raw_pages(pages, version_id="v_f7_long", work_id="W_F7_LONG")
        doc.content_sha256 = "d" * 64
        s_intro = doc.sentences[0].sentence_id
        s_data = next(s.sentence_id for s in doc.sentences if "Specifically, we generate" in s.text)
        c_fig = doc.captions[0].caption_id

        target = Work(work_id="W_T", title="F5-TTS", authors=["Yushen Chen", "Kai Yu"], year=2024, role="target")
        citing = Work(work_id="W_F7_LONG", title="Long Benchmark Paper", authors=["Jinyu Li"], year=2025, role="citing")
        case = PairedEdgeCaseInput(
            edge=CitationEdge(
                edge_id="edge:W_T<-W_F7_LONG",
                target_work_id="W_T",
                citing_work_id="W_F7_LONG",
                version_ids=["v_f7_long"],
                access="ok",
                chronology="strict_post_publication",
            ),
            target_work=target,
            citing_work=citing,
            contributions=[Contribution(contribution_id="c:f5", work_id="W_T", name="F5-TTS", aliases=["F5-TTS"])],
            target_evidences=[
                Evidence(
                    evidence_id="ev:t:c",
                    kind="work_contribution",
                    work_id="W_T",
                    locator=EvidenceLocator(kind="metadata_record", note="c"),
                    quote="F5-TTS",
                ),
                Evidence(
                    evidence_id="ev:t:d",
                    kind="date",
                    work_id="W_T",
                    locator=EvidenceLocator(kind="metadata_record", note="d"),
                    quote="2024",
                ),
            ],
            registered_docs={"v_f7_long": doc},
            registered_versions={
                "v_f7_long": WorkVersion(
                    version_id="v_f7_long",
                    work_id="W_F7_LONG",
                    date_range=DateRange(date_from="2025-01-01", date_to="2025-01-01", date_basis="exact_day"),
                    publication_stage="published",
                )
            },
        )
        return case, s_intro, s_data, c_fig

    async def test_calibrated_equal_budget_ablation_eliminates_system_prompt_overshoot_and_enforces_controls(self) -> None:
        case, s_intro, s_data, c_fig = self._build_long_synthetic_case()
        contract = load_study_input()

        def factory(mode: str, _eid: str) -> Any:
            if mode == "full_agent":
                return _RealisticBpeMockClient(
                    [
                        {
                            "call": {"action": "read_passages", "version_id": "v_f7_long", "pages": [3], "include_adjacent": True},
                            "observed_ids": [s_intro],
                            "gap": "Read page 3 data collection",
                            "reason": "Inspect Section 3.3",
                        },
                        {
                            "call": {
                                "action": "submit",
                                "version_id": "v_f7_long",
                                "proposals": [
                                    {
                                        "subject": "Section 3.3",
                                        "text": "使用F5-TTS生成基准测试合成语音。",
                                        "sentence_ids": [s_data, c_fig],
                                        "reference_entry_ids": ["REF_1"],
                                        "semantics": {
                                            "object": "F5-TTS synthetic speech",
                                            "operation": "use",
                                            "purpose": "dataset_generation",
                                            "modification": "none",
                                            "evaluation": None,
                                            "scope": "Section 3.3 data collection",
                                            "evidence_ids": [s_data, c_fig],
                                            "limiting_evidence_ids": [],
                                        },
                                    }
                                ],
                            },
                            "observed_ids": [s_data, c_fig],
                            "gap": "",
                            "reason": "Submit corroborated reuse",
                        },
                        {"verdict": "SUPPORTED", "counterexample": None, "strongest_alternative_reading": None, "reason": "ok"},
                    ]
                )
            return _RealisticBpeMockClient(
                [
                    {
                        "call": {"action": "abstain", "unresolved_gap": "Static window check"},
                        "observed_ids": [],
                        "gap": "Static window check",
                        "reason": "Abstain",
                    }
                ]
            )

        with tempfile.TemporaryDirectory() as tmp:
            rep = await run_paired_ablation_experiment(
                experiment_id="f7_cal_test",
                cases=[case],
                contract=contract,
                output_dir=Path(tmp) / "abl",
                modes=("fixed_window", "equal_budget_window", "full_agent"),
                gateway_client_factory=factory,
                budget_match_tolerance_ratio=0.12,
            )
            self.assertEqual(rep.experiment_scope, "development_paired_case_experiment")
            eid = case.edge.edge_id
            rec_a = rep.per_edge_results[eid]["fixed_window"]
            rec_b = rep.per_edge_results[eid]["equal_budget_window"]
            rec_d = rep.per_edge_results[eid]["full_agent"]

            # Control checks (F7.2): A never triggers full_short_document; A & B call 0 tools!
            self.assertFalse(rec_a.short_doc_full_delivery_triggered)
            self.assertFalse(rec_b.short_doc_full_delivery_triggered)
            self.assertEqual(rec_a.exploration_tool_calls_count, 0)
            self.assertEqual(rec_b.exploration_tool_calls_count, 0)
            self.assertEqual(rec_d.exploration_tool_calls_count, 1)

            # Explorer vs L4 costs separated!
            self.assertGreater(rec_d.explorer_prompt_tokens, 0)
            self.assertGreater(rec_d.l4_prompt_tokens, 0)
            self.assertEqual(rec_b.l4_prompt_tokens, 0)

            # Calibrated Group B Explorer prompt tokens match Group D within <12% (eliminating +39% overshoot!)
            dev = rep.per_edge_budget_comparison[eid]
            self.assertLessEqual(
                abs(dev.relative_deviation_ratio),
                0.12,
                f"Group B ({dev.actual_b_explorer_prompt_tokens}) deviated from Group D ({dev.target_explorer_prompt_tokens}) by {dev.relative_deviation_ratio}",
            )
            self.assertTrue(dev.within_declared_tolerance)

    async def test_fixed_candidate_verifier_ablation_isolates_l2_l3_l4_and_followup_value(self) -> None:
        case, s_intro, s_data, c_fig = self._build_long_synthetic_case()
        contract = load_study_input()
        doc = case.registered_docs["v_f7_long"]

        # Freeze IDENTICAL raw proposals:
        # 1. Erroneous grouped `extend` on `s_intro` (`[1, 2]` undifferentiated!)
        # 2. Valid `reuse_resource` on `s_data` that omitted already-observed co-page caption `c_fig`!
        frozen_props = [
            CandidateClaimProposal(
                subject="Section 1",
                text="作者直接扩展了F5-TTS核心架构。",
                sentence_ids=[s_intro],
                reference_entry_ids=["REF_1"],
                semantics=CitationSemantics(
                    object="F5-TTS architecture",
                    operation="extend",
                    purpose="proposed_system_backbone",
                    modification="structural_or_architectural",
                    scope="Core architecture extension",
                    evidence_ids=[s_intro],
                ),
            ),
            CandidateClaimProposal(
                subject="Section 3.3",
                text="作者使用F5-TTS合成语音构建评测数据。",
                sentence_ids=[s_data],
                reference_entry_ids=["REF_1"],
                semantics=CitationSemantics(
                    object="F5-TTS synthetic speech",
                    operation="use",
                    purpose="dataset_generation",
                    modification="none",
                    scope="Section 3.3 synthetic speech pool",
                    evidence_ids=[s_data],
                ),
            ),
        ]
        all_vis = sorted(
            {s.sentence_id for s in doc.sentences}
            | {c.caption_id for c in doc.captions}
            | {r.entry_id for r in doc.references}
        )

        def cond_factory(cond: VerifierConditionName) -> Any:
            if cond == "A_minimal_authenticity_only":
                return _RealisticBpeMockClient([])
            if cond == "B_full_verifier_no_followup":
                # Undifferentiated grouped `extend` is rejected at L3; `s_data` without `c_fig` escalates to L4 -> AMBIGUOUS (r1 & r2_restricted)!
                return _RealisticBpeMockClient(
                    [
                        {
                            "verdict": "AMBIGUOUS",
                            "counterexample": None,
                            "strongest_alternative_reading": "Grouped synthesis across open-source systems.",
                            "reason": "Grouped [1, 2] without Figure 1 caption does not confirm F5-TTS specifically.",
                        },
                        {
                            "verdict": "AMBIGUOUS",
                            "counterexample": None,
                            "strongest_alternative_reading": None,
                            "reason": "Still missing target-specific Figure 1 caption evidence.",
                        },
                    ]
                )
            # Condition C: directed follow-up prompts Explorer to attach `c_fig`, then L4 verifies `SUPPORTED`!
            return _RealisticBpeMockClient(
                [
                    {
                        "call": {
                            "action": "submit",
                            "version_id": "v_f7_long",
                            "proposals": [
                                {
                                    "subject": "Section 3.3",
                                    "text": "作者结合图1与3.3节使用F5-TTS合成语音构建评测集。",
                                    "sentence_ids": [s_data, c_fig],
                                    "reference_entry_ids": ["REF_1"],
                                    "semantics": {
                                        "object": "F5-TTS synthetic speech",
                                        "operation": "use",
                                        "purpose": "dataset_generation",
                                        "modification": "none",
                                        "evaluation": None,
                                        "scope": "Section 3.3 & Figure 1 synthetic speech pool",
                                        "evidence_ids": [s_data, c_fig],
                                        "limiting_evidence_ids": [],
                                    },
                                }
                            ],
                        },
                        "observed_ids": [s_data, c_fig],
                        "gap": "",
                        "reason": "Attach Figure 1 caption",
                    },
                    {
                        "verdict": "SUPPORTED",
                        "counterexample": None,
                        "strongest_alternative_reading": None,
                        "reason": "Figure 1 + Section 3.3 confirm F5-TTS synthetic speech generation.",
                    },
                ]
            )

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Without human gold: must NOT treat L4 as human ground truth!
            rep_no_gold = await run_fixed_candidate_verifier_ablation(
                experiment_id="f7_verifier_nogold",
                case=case,
                frozen_proposals=frozen_props,
                contract=contract,
                output_dir=Path(tmp) / "v_nogold",
                frozen_visible_material_ids=all_vis,
                frozen_observed_material_ids=all_vis,
                adjudicated_gold_actions=None,
                gateway_client_factory=cond_factory,
            )
            self.assertFalse(rep_no_gold.human_gold_provided)
            self.assertEqual(
                rep_no_gold.conditions["B_full_verifier_no_followup"].gold_comparison["status"],
                "awaiting_independent_human_gold",
            )

            # 2. With independent gold `["reuse_resource"]`: verifies exact error rejection & follow-up recovery!
            rep_gold = await run_fixed_candidate_verifier_ablation(
                experiment_id="f7_verifier_gold",
                case=case,
                frozen_proposals=frozen_props,
                contract=contract,
                output_dir=Path(tmp) / "v_gold",
                frozen_visible_material_ids=all_vis,
                frozen_observed_material_ids=all_vis,
                adjudicated_gold_actions=["reuse_resource"],
                gateway_client_factory=cond_factory,
            )
            c_a = rep_gold.conditions["A_minimal_authenticity_only"]
            c_b = rep_gold.conditions["B_full_verifier_no_followup"]
            c_c = rep_gold.conditions["C_full_verifier_with_directed_followup"]

            self.assertEqual(c_a.published_claims_count, 2)
            self.assertEqual(c_a.gold_comparison["residual_erroneous_publications"], 1)

            self.assertEqual(c_b.published_claims_count, 0)
            self.assertEqual(c_b.gold_comparison["correctly_rejected_errors"], 1)

            self.assertEqual(c_c.published_claims_count, 1)
            self.assertEqual(c_c.gold_comparison["correctly_rejected_errors"], 1)
            self.assertEqual(c_c.gold_comparison["residual_erroneous_publications"], 0)
            self.assertEqual(c_c.followup_recovered_count, 1)
            self.assertEqual(c_c.followup_explorer_requests_added, 1)

    async def test_retraction_non_withdrawal_attribution_and_honor_byline_masking(self) -> None:
        snap_dir = ROOT / "outputs" / "sjtu_yukai_20261216_c5" / "agent" / "snap_20261216T092405Z"
        ret = run_deterministic_retraction_experiment(snap_dir, evidence_ids_to_test=["E075", "E161"])
        by_disp = {t.removed_display_id: t for t in ret.transitions}
        self.assertEqual(by_disp["[E075]"].retraction_effect, "withdrew_published_outputs")
        # [E161] in C5 was the unbound/abstained HIS monograph reference entry -> unreferenced by published claims!
        self.assertEqual(by_disp["[E161]"].retraction_effect, "non_withdrawn")
        self.assertEqual(
            by_disp["[E161]"].non_withdrawal_reason,
            "unreferenced_or_non_published_claim_material",
        )

        # Raw-material masking of page-1 byline + honors removes notable attribution cleanly!
        case, _s_intro, s_data, c_fig = self._build_long_synthetic_case()
        # Inject Jinyu Li on page 1 of `case` so unmasked run publishes an IEEE Fellow attribution
        p0 = "Long Benchmark Paper\nJinyu Li, Microsoft Corporation\n" + case.registered_docs["v_f7_long"].pages[0].normalized_page_text
        pages_with_byline = [p0, *[p.normalized_page_text for p in case.registered_docs["v_f7_long"].pages[1:]]]
        doc_by = index_raw_pages(pages_with_byline, version_id="v_f7_long", work_id="W_F7_LONG")
        doc_by.content_sha256 = "e" * 64
        case = case.model_copy(update={"registered_docs": {"v_f7_long": doc_by}})
        s_data_by = next(s.sentence_id for s in doc_by.sentences if "Specifically, we generate" in s.text)
        c_fig_by = doc_by.captions[0].caption_id

        contract = load_study_input()
        u_client = _RealisticBpeMockClient(
            [
                {"call": {"action": "abstain", "unresolved_gap": "check byline only"}, "observed_ids": [], "gap": "x", "reason": "x"}
            ]
        )
        m_client = _RealisticBpeMockClient(
            [
                {"call": {"action": "abstain", "unresolved_gap": "check masked byline"}, "observed_ids": [], "gap": "x", "reason": "x"}
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            mask_rep = await run_raw_material_masking_experiment(
                experiment_id="f7_mask_honor",
                case=case,
                mask=RawMaterialMaskingSpec(
                    mask_label="byline_and_honor",
                    mask_page1_byline=True,
                    mask_honors=True,
                ),
                contract=contract,
                output_dir=Path(tmp) / "mask_out",
                unmasked_gateway_client=u_client,
                masked_gateway_client=m_client,
            )
            self.assertGreaterEqual(mask_rep.unmasked_attributions_count, 1)
            self.assertEqual(mask_rep.masked_attributions_count, 0)
            _ = (s_data_by, c_fig_by)


if __name__ == "__main__":
    unittest.main()
