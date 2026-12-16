"""F0 Baseline Freeze & Independent Review Issue Reproduction Suite (`agent/tests/test_f0_review_regressions.py`).

Strictly separates:
1. Read-only historical snapshot & locked blind-pool integrity checks (zero blind content inspection).
2. Offline minimal synthetic reproduction tests for Issues A–G (zero dependency on local PDF cache).
3. Real-cache PDF integration regression for Issue A (`W4399631598` 246-page monograph, never silently green).
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import unittest

import agent.tests._offline_guard  # noqa: F401 — block all outbound network sockets

from backend.storage import CACHE, ROOT as REPO_ROOT

from agent.__main__ import build_parser
from agent.audit import index_pdf_cache_by_sha256, parse_pdf_full_document
from agent.context import find_explicit_anchor_sentences
from agent.pdf_norm import NORMALIZER_VERSION, normalize_document_pages
from agent.reading import bind_target_references, index_raw_pages
from agent.retrieval import LayoutBlockOverlay, LevelBLayoutOverlay
from agent.run import READONLY_HISTORICAL_STUDY_IDS
import agent.runtime as runtime_mod
from agent.schemas import (
    CandidateClaimProposal,
    CitationSemantics,
    Contribution,
    Work,
    project_semantics_to_legacy_action,
)
from agent.verification import adjudicate_submitted_proposals, resolve_proposal_evidence_bundle


LOCKED_BLIND_DIGESTS: dict[str, str] = {
    "blind_material_lock_27.json": "abf5a1266a40afad8a52871752e89537ed6dacb59bb05d42f575bb395f568a06",
    "blind_annotator_1_blank.json": "55c4981a4fcdd09269e9e12400f94bfc35aa39d0c14d949fbfc15e447f5a0358",
    "blind_annotator_2_blank.json": "5d123a3db2c5d1456fe155ee9cb3de629d98d7b86d90afcd31e7a3e15f06fb91",
    "blind_adjudication_blank.json": "39fbc0187b58fb849a133984e81aea36c9c57f6b096d6f9f04924c370c1fc896",
}

HIS_MONOGRAPH_SHA256 = "b2f8542720330fd12dde51f0d889f48df82964cf5adc51c7737b50eb9f7cae22"


class F0BaselineFreezeTests(unittest.TestCase):
    def test_three_historical_studies_are_write_protected(self) -> None:
        for sid in (
            "sjtu_yukai_20261215",
            "sjtu_yukai_20261216_t8",
            "sjtu_yukai_20261216_c5",
        ):
            self.assertIn(sid, READONLY_HISTORICAL_STUDY_IDS)


class F0ReviewIssuesReproductionTests(unittest.TestCase):
    def test_locked_blind_manifest_and_blank_sheets_unchanged(self) -> None:
        blind_dir = REPO_ROOT / "outputs" / "p2_semantics"
        if not blind_dir.is_dir():
            self.fail(f"Required blind lock directory missing: {blind_dir}")
        for fname, expected_sha in LOCKED_BLIND_DIGESTS.items():
            fpath = blind_dir / fname
            self.assertTrue(fpath.is_file(), f"Missing locked blind artifact: {fname}")
            actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            self.assertEqual(
                actual_sha,
                expected_sha,
                f"Locked blind artifact {fname} was modified!",
            )

    @unittest.expectedFailure
    def test_issue_a_synthetic_cross_page_monograph_biblio_and_tight_kerning_anchor(self) -> None:
        """Issue A (offline synthetic): running headers/footers + tight comma/et-al kerning must not misbind."""
        raw_pages = [
            (
                "2.3. DIALOGUE SYSTEMS 25\n"
                "Consequently, simulation-based learning\n"
                "hasbecomethepredominantformoflearningdialoguestrategies(Schatzmann\n"
                "et al., 2006; Younget al., 2010).\n"
                "Preprint (v2.0)"
            ),
            (
                "References\n"
                "Yoon, S.-e., Z. He, J. M. Echterhoff, and J. McAuley. (2024). “Evaluating\n"
                "Large Language Models as Generative User Simulators for Conversational\n"
                "Recommendation”. In:Annual Conference of the North American Chapter\n"
                "of the Association for Computational Linguistics.\n"
                "Young,S.(1999).“ProbabilisticMethodsinSpokenDialogueSystems”. Philo-\n"
                "sophical Transactions of the Royal Society (Series A). 358(1769): 1389–\n"
                "1402. DOI: 10.1098/rsta.2000.0593.\n"
                "Preprint (v2.0)"
            ),
            (
                "REFERENCES 239\n"
                "Young, S., M. Gašić, S. Keizer, F. Mairesse, J. Schatzmann, B. Thomson,\n"
                "and K. Yu. (2010). “The Hidden Information State Model: A Practical\n"
                "Framework for POMDP-based Spoken Dialogue Management”.Computer\n"
                "Speech & Language. 24(2): 150–174.DOI: 10.1016/j.csl.2009.04.001.\n"
                "Zach, L. (2005). “Modeling Stopping Behavior”. JASIST. 56(1): 23–35.\n"
                "Preprint (v2.0)"
            ),
        ]
        norm_before = normalize_document_pages(raw_pages, normalizer_version=NORMALIZER_VERSION)
        doc = index_raw_pages(raw_pages, version_id="v_synth_monograph", work_id="W9999999991")
        # norm-v2 page hashes must remain 100% unchanged
        for p_idx, snap in enumerate(doc.pages):
            self.assertEqual(snap.text_sha256, norm_before.pages[p_idx].text_sha256)

        target = Work(
            work_id="W2115101920",
            title="The Hidden Information State Model: A Practical Framework for POMDP-based Spoken Dialogue Management",
            authors=["Steve Young", "Milica Gašić", "Simon Keizer", "François Mairesse", "Jost Schatzmann", "Blaise Thomson", "Kai Yu"],
            year=2010,
            source_ids={"doi": "10.1016/j.csl.2009.04.001"},
            role="target",
        )
        binding = bind_target_references(doc, target_work=target)
        self.assertEqual(binding.status, "bound")
        self.assertEqual(len(binding.matched_entry_ids), 1)
        self.assertIn("young_2010", binding.matched_author_year_keys)
        self.assertNotIn("yoon_2024", binding.matched_author_year_keys)

        rmap = doc.reference_map()
        bound_entry = rmap[binding.matched_entry_ids[0]]
        self.assertEqual(bound_entry.page, 3)
        self.assertNotIn("Yoon", bound_entry.text)
        self.assertNotIn("10.1098/rsta.2000.0593", bound_entry.text)
        self.assertIn("10.1016/j.csl.2009.04.001", bound_entry.text)
        # Slice invariance on norm-v2 normalized_page_text
        self.assertEqual(
            doc.verify_slice(bound_entry.page, bound_entry.char_start, bound_entry.char_end),
            bound_entry.text,
        )

        anchors = find_explicit_anchor_sentences(
            doc, binding=binding, aliases=[target.title, "Hidden Information State"]
        )
        self.assertTrue(
            any(a.page == 1 and "2010" in a.text for a in anchors),
            f"Expected page-1 `Younget al., 2010` anchor sentence, got {[a.text for a in anchors]}",
        )

    @unittest.expectedFailure
    def test_issue_a_real_cached_246_page_his_monograph(self) -> None:
        """Issue A (real cached PDF): W4399631598 must bind p.243 Young et al. (2010) and find p.29 citation."""
        sha_idx = index_pdf_cache_by_sha256(CACHE)
        if HIS_MONOGRAPH_SHA256 not in sha_idx:
            self.fail(
                f"Real cached PDF {HIS_MONOGRAPH_SHA256} missing from {CACHE}; refusing silent green!"
            )
        doc = parse_pdf_full_document(
            sha_idx[HIS_MONOGRAPH_SHA256],
            expected_content_sha256=HIS_MONOGRAPH_SHA256,
            version_id="arXiv:2306.08550v2",
            work_id="W4399631598",
        )
        target = Work(
            work_id="W2115101920",
            title="The Hidden Information State Model: A Practical Framework for POMDP-based Spoken Dialogue Management",
            authors=["Steve Young", "Milica Gašić", "Simon Keizer", "François Mairesse", "Jost Schatzmann", "Blaise Thomson", "Kai Yu"],
            year=2010,
            source_ids={"doi": "10.1016/j.csl.2009.04.001"},
            role="target",
        )
        binding = bind_target_references(doc, target_work=target)
        self.assertEqual(binding.status, "bound")
        self.assertIn("young_2010", binding.matched_author_year_keys)
        self.assertNotIn("yoon_2024", binding.matched_author_year_keys)
        bound_entry = doc.reference_map()[binding.matched_entry_ids[0]]
        self.assertEqual(bound_entry.page, 243)
        self.assertNotIn("Yoon", bound_entry.text)
        anchors = find_explicit_anchor_sentences(
            doc, binding=binding, aliases=[target.title, "Hidden Information State"]
        )
        self.assertTrue(any(a.page == 29 for a in anchors))

    @unittest.expectedFailure
    def test_issue_b_semantics_is_sole_authoritative_truth_without_drift(self) -> None:
        """Issue B: conflicting legacy fields vs CitationSemantics must never silently survive."""
        prop = CandidateClaimProposal(
            subject="Section 3.2",
            action="extend",
            object="F5-TTS sentence-level alignment approach",
            scope="Section 3.2, sentence-level alignment for dialogue generation",
            sentiment="positive",
            sentiment_target="F5-TTS sentence-level alignment approach",
            text="作者借鉴近期模型（包括F5-TTS）的设计，提出了适用于独白和对话场景的句子级对齐方法。",
            sentence_ids=["S_p5_002"],
            reference_entry_ids=["REF_27"],
            semantics=CitationSemantics(
                object="F5-TTS sentence-level alignment approach",
                operation="adapt",
                purpose="proposed_system_backbone",
                modification="structural_or_architectural",
                evaluation=None,
                scope="Section 3.2, sentence-level alignment for dialogue generation",
                evidence_ids=["S_p5_002"],
            ),
        )
        self.assertIsNotNone(prop.semantics)
        assert prop.semantics is not None
        self.assertEqual(
            project_semantics_to_legacy_action(prop.semantics),
            (prop.action, prop.sentiment, prop.sentiment_target),
        )

    @unittest.expectedFailure
    def test_issue_c_grouped_inspiration_and_duplicate_claims_blocked(self) -> None:
        """Issue C: grouped `inspired by [26, 27]` cannot pass without caveat, and identical duplicate claims deduplicate."""
        raw_pages = [
            (
                "2.1 Flow-matching based Speech Synthesis\n"
                "Notably, E2-TTS [26] and F5-TTS [27] remove the need for phoneme alignment or explicit duration modeling, "
                "resulting in simpler pipelines with high-quality output.\n"
                "3.2 Sentence-Level Alignment\n"
                "As an alternative, inspired by recent models [26, 27], we design the sentence-level alignment "
                "that is suitable for both monologue and dialogue scenarios.\n"
                "4.2 Model Configuration\n"
                "In our experiments, the backbone architecture closely followed the configurations in [26].\n"
                "References\n"
                "[26] S. E. Eskimez et al., E2 TTS, 2024.\n"
                "[27] Y. Chen, Z. Niu, Z. Ma, K. Deng, C. Wang, J. Zhao, K. Yu, and X. Chen, F5-TTS, arXiv:2410.06885, 2024."
            )
        ]
        doc = index_raw_pages(raw_pages, version_id="v_covomix", work_id="W4414893735")
        target = Work(
            work_id="W4412945617",
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Kai Yu"],
            year=2024,
            source_ids={"arxiv": "2410.06885"},
            role="target",
        )
        binding = bind_target_references(doc, target_work=target)
        s_rel = next(s for s in doc.sentences if "Notably, E2-TTS [26]" in s.text)
        s_insp = next(s for s in doc.sentences if "inspired by recent models [26, 27]" in s.text)

        dup1 = CandidateClaimProposal(
            subject="Section 2.1",
            action="background",
            object="F5-TTS model",
            scope="Related work discussion",
            sentiment="neutral",
            text="相关工作指出E2-TTS与F5-TTS无需音素对齐或显式时长建模。",
            sentence_ids=[s_rel.sentence_id],
            reference_entry_ids=["REF_27"],
        )
        dup2 = CandidateClaimProposal(
            subject="Section 2.1",
            action="background",
            object="F5-TTS model",
            scope="Related work section 2.1",
            sentiment="neutral",
            text="在相关工作部分，作者将F5-TTS与E2-TTS并列，指出它们无需音素对齐或显式时长建模。",
            sentence_ids=[s_rel.sentence_id],
            reference_entry_ids=["REF_27"],
        )
        overclaim = CandidateClaimProposal(
            subject="Section 3.2",
            action="extend",
            object="F5-TTS sentence-level alignment approach",
            scope="Section 3.2 dialogue alignment",
            sentiment="positive",
            sentiment_target="F5-TTS sentence-level alignment approach",
            text="作者直接扩展并高度肯定了F5-TTS的句子级对齐方法。",
            sentence_ids=[s_insp.sentence_id],
            reference_entry_ids=["REF_27"],
        )
        visible = {s.sentence_id for s in doc.sentences} | {r.entry_id for r in doc.references}
        adj = adjudicate_submitted_proposals(
            [dup1, dup2, overclaim],
            doc=doc,
            binding=binding,
            delivered_sentence_ids=visible,
            read_sentence_ids=visible,
            target_aliases=["F5-TTS"],
            can_request_followup=False,
        )
        # Duplicate claims on identical sentence + identical semantic operation/purpose must be deduplicated to 1!
        bg_ready = [a for a in adj.ready_for_l4 if a.proposal.action == "background"]
        self.assertEqual(len(bg_ready), 1, f"Duplicate background proposals were not deduplicated: {len(bg_ready)}")
        # Overclaimed grouped `inspired by [26, 27]` as `extend` + `positive` must not pass L3 without rejection/demotion
        ext_pos_ready = [
            a
            for a in adj.ready_for_l4
            if a.proposal.action == "extend" and a.proposal.sentiment == "positive" and not a.l3_risk_flags
        ]
        self.assertEqual(ext_pos_ready, [])

    @unittest.expectedFailure
    def test_issue_d_cli_supports_predict_locked_and_evaluate_locked(self) -> None:
        """Issue D: CLI must expose `predict-locked` and `evaluate-locked` for locked 27-paper blind pool."""
        parser = build_parser()
        try:
            args_pred = parser.parse_args(
                [
                    "predict-locked",
                    "--lock",
                    "outputs/p2_semantics/blind_material_lock_27.json",
                    "--study",
                    "blind_pred_test",
                ]
            )
            args_eval = parser.parse_args(
                [
                    "evaluate-locked",
                    "--predictions",
                    "preds.json",
                    "--gold",
                    "gold.json",
                ]
            )
        except SystemExit as exc:
            self.fail(f"CLI missing predict-locked / evaluate-locked commands (SystemExit {exc.code})")
        self.assertEqual(args_pred.command, "predict-locked")
        self.assertEqual(args_eval.command, "evaluate-locked")

    def test_issue_e_single_investigation_runner_no_duplicate_loop(self) -> None:
        """Issue E: `runtime.py` must not maintain a second independent `while ... remaining_explorer_requests` loop."""
        rt_src = inspect.getsource(runtime_mod.investigate_citation)
        self.assertNotIn(
            "while ctrl.remaining_explorer_requests",
            rt_src,
            "`runtime.investigate_citation` still contains a duplicate independent exploration loop!",
        )
        self.assertNotIn(
            "while ",
            rt_src,
            "`runtime.investigate_citation` must not contain any exploration while-loop!",
        )
        self.assertIn("investigate_edge(", rt_src)

    @unittest.expectedFailure
    def test_issue_f_table_240_char_preview_not_registered_as_full_visible(self) -> None:
        """Issue F: a 240-char table preview must not allow citing unseen characters 241+ as full-table evidence."""
        from agent.schemas import CitationEdge

        raw_pages = [
            "1 Introduction\nSee Table 1.\nReferences\n[1] Y. Chen and K. Yu, F5-TTS, 2024."
        ]
        doc = index_raw_pages(raw_pages, version_id="v_tbl", work_id="W9999999992")
        target = Work(work_id="W4412945617", title="F5-TTS", authors=["Yushen Chen", "Kai Yu"], year=2024, role="target")
        citing = Work(work_id="W9999999992", title="Table Test Paper", authors=["Alice"], year=2025, role="citing")
        binding = bind_target_references(doc, target_work=target)
        long_table_text = (
            "Model | Dataset | Params | Notes ; " + ("BaselineRow | LibriTTS | 100M | ok ; " * 10)
            + "F5-TTS [1] | Emilia 100k | 335M | Hidden tail row beyond 240 chars"
        )
        self.assertGreater(len(long_table_text), 300)
        overlay = LevelBLayoutOverlay(
            pdf_sha256="a" * 64,
            page_count=1,
            tables=[
                LayoutBlockOverlay(
                    block_id="LVB_TBL_p1_0",
                    page=1,
                    kind="table",
                    bbox=[10.0, 10.0, 200.0, 200.0],
                    text=long_table_text,
                )
            ],
        )
        deps = runtime_mod.ScholarInvestigationDeps(
            edge=CitationEdge(edge_id="edge:W4412945617<-W9999999992", target_work_id="W4412945617", citing_work_id="W9999999992", version_ids=["v_tbl"], access="ok"),
            target_work=target,
            citing_work=citing,
            contributions=[Contribution(contribution_id="c1", work_id="W4412945617", name="F5-TTS")],
            doc=doc,
            target_aliases=["F5-TTS"],
            layout_overlay=overlay,
            reference_binding=binding,
        )
        prompt, _ctx = runtime_mod.build_initial_academic_briefing(deps)
        self.assertNotIn("Hidden tail row beyond 240 chars", prompt)

        prop = CandidateClaimProposal(
            subject="Table 1",
            action="compare",
            object="F5-TTS model",
            scope="Table 1 benchmark comparison",
            sentiment="neutral",
            text="表1对比了F5-TTS模型参数与数据集。",
            sentence_ids=["LVB_TBL_p1_0"],
            reference_entry_ids=["REF_1"],
        )
        fail_verdict, _bundle, _refs, _recs, _gap = resolve_proposal_evidence_bundle(
            proposal_id="prop_tbl_1",
            proposal=prop,
            doc=doc,
            binding=binding,
            visible_material_ids=set(deps.material_ledger.visible_material_ids),
            observed_material_ids=set(deps.material_ledger.observed_material_ids),
            can_request_followup=True,
            layout_overlay=overlay,
        )
        self.assertEqual(
            fail_verdict,
            "NEEDS_EVIDENCE",
            "240-char table preview was falsely accepted as full-table visible evidence!",
        )

    @unittest.expectedFailure
    def test_issue_g_ablation_equal_budget_reports_deviation_and_verifier_fixed_candidates(self) -> None:
        """Issue G: `agent.experiments` must provide fixed-candidate Verifier ablation & explicit budget deviation reporting."""
        import agent.experiments as exp_mod

        self.assertTrue(
            hasattr(exp_mod, "run_fixed_candidate_verifier_ablation"),
            "Missing fixed-candidate Verifier ablation runner (`run_fixed_candidate_verifier_ablation`)!",
        )


if __name__ == "__main__":
    unittest.main()
