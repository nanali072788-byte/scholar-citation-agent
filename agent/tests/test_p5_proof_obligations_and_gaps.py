"""P5 tests: Nine proof obligations, 3-tier verification risk signals, directed gap, and 7 hard cases."""
from __future__ import annotations

import unittest

from agent.reading import index_raw_pages
from agent.schemas import (
    CandidateClaimProposal,
    CitationEvaluation,
    CitationSemantics,
    project_semantics_to_legacy_action,
)
from agent.tests._offline_guard import install_offline_network_guard
from agent.verification import (
    PROOF_OBLIGATIONS,
    check_claim_proof_obligations,
    detect_claim_risk_signals,
    detect_directed_evidence_gap,
)

install_offline_network_guard()


class P5ProofObligationsAndGapsTests(unittest.TestCase):
    def test_nine_proof_obligations_and_footnote_url_guard(self) -> None:
        self.assertEqual(
            set(PROOF_OBLIGATIONS.keys()),
            {
                "mention",
                "background",
                "compare",
                "adopt",
                "adapt",
                "extend",
                "reuse_resource",
                "positive_evaluation",
                "critique",
                "joint_evaluation",
                "notable_coauthor",
                "personal_endorsement",
            },
        )

        # Footnote URL alone CANNOT prove resource reuse or operational adoption
        reuse_prop = CandidateClaimProposal(
            subject="Footnote 3",
            action="reuse_resource",
            object="F5-TTS checkpoint",
            scope="GitHub URL mentioned in footnote",
            sentiment="neutral",
            text="论文脚注给出了 F5-TTS 仓库地址。",
            sentence_ids=["S_p3_001"],
            reference_entry_ids=["REF_1"],
        )
        ok_fn, missing_fn = check_claim_proof_obligations(
            reuse_prop, evidence_kinds_present=["footnote", "reference_entry"]
        )
        self.assertFalse(ok_fn)
        self.assertIn("footnote_url_alone_cannot_prove_operational_usage", missing_fn)

        # With body usage + reference_entry, proof obligation passes
        ok_body, missing_body = check_claim_proof_obligations(
            reuse_prop, evidence_kinds_present=["body", "footnote", "reference_entry"]
        )
        self.assertTrue(ok_body)
        self.assertEqual(missing_body, [])

        # Adapt proposal requires specific modification scope (not generic default `cited_context`)
        adapt_prop = CandidateClaimProposal(
            subject="Section 4",
            action="adopt",
            object="F5-TTS",
            scope="cited_context",
            sentiment="neutral",
            text="采用并改造 F5-TTS。",
            sentence_ids=["S_p4_001"],
            reference_entry_ids=["REF_1"],
            semantics=CitationSemantics(
                object="F5-TTS",
                operation="adapt",
                purpose="experimental_baseline",
                modification="structural_or_architectural",
                scope="cited_context",
            ),
        )
        ok_ad, miss_ad = check_claim_proof_obligations(
            adapt_prop, evidence_kinds_present=["body", "reference_entry"]
        )
        self.assertFalse(ok_ad)
        self.assertIn("missing_specific_modification_or_inheritance_scope", miss_ad)

    def test_negation_aware_tier2_risk_signals_never_false_flag_negated_statements(self) -> None:
        negated = CandidateClaimProposal(
            subject="Section 5",
            action="compare",
            object="LGESQL",
            scope="Spider dev comparison",
            sentiment="neutral",
            text="施引论文并未证明该方法全面优于其他方案。",
            sentence_ids=["S_p5_001"],
            reference_entry_ids=["REF_1"],
        )
        self.assertEqual(detect_claim_risk_signals(negated), [])

        unnegated = CandidateClaimProposal(
            subject="Section 5",
            action="evaluate",
            object="LGESQL",
            scope="Spider dev comparison",
            sentiment="positive",
            sentiment_target="LGESQL",
            text="施引论文指出 LGESQL 全面优于所有基线方法。",
            sentence_ids=["S_p5_001"],
            reference_entry_ids=["REF_1"],
        )
        flags = detect_claim_risk_signals(unnegated)
        self.assertIn("risk:absolute_comparison_requires_l4_review", flags)

    def test_speecheval_anti_confirmation_bias_directed_evidence_gap(self) -> None:
        pages = [
            "1 Introduction\nWe study speech quality evaluation.\n",
            "3.3 Data Collection\nFigure 1: Data collection pipeline with F5-TTS and MaskGCT generating synthetic speech.\n"
            "Specifically, we include synthetic speech from open-source TTS systems (Du et al., 2024; Chen et al., 2024; Wang et al., 2024).\n",
        ]
        doc = index_raw_pages(pages, version_id="acl:2026.acl-long.349", work_id="W7166804802")
        grouped_sent = next(s for s in doc.sentences if "Chen et al., 2024" in s.text)
        fig_cap = next(c for c in doc.captions if "F5-TTS" in c.text)

        prop = CandidateClaimProposal(
            subject="Section 3.3",
            action="reuse_resource",
            object="F5-TTS synthetic speech",
            scope="SpeechEval dataset generation",
            sentiment="neutral",
            text="使用 F5-TTS 生成合成语音用于 SpeechEval 数据集。",
            sentence_ids=[grouped_sent.sentence_id],
            reference_entry_ids=["REF_p9_006"],
        )
        # Model observed BOTH fig_cap and grouped_sent, but omitted fig_cap on submit
        gap = detect_directed_evidence_gap(
            prop,
            doc=doc,
            observed_material_ids=[fig_cap.caption_id, grouped_sent.sentence_id],
            target_aliases=["F5-TTS"],
        )
        self.assertIsNotNone(gap)
        assert gap is not None
        self.assertEqual(gap.verdict, "NEEDS_EVIDENCE")
        self.assertIn(fig_cap.caption_id, gap.candidate_material_ids)
        self.assertEqual(gap.allowed_outcomes, ["add_evidence", "restrict_scope", "withdraw"])
        # Proposal itself MUST NOT be mutated / auto-attached!
        self.assertEqual(prop.sentence_ids, [grouped_sent.sentence_id])

    def test_seven_evaluation_critique_and_extension_hard_cases(self) -> None:
        hard_cases = [
            # 1. Explicit target praise -> evaluate + positive
            (
                CitationSemantics(
                    object="F5-TTS",
                    operation="discuss",
                    purpose="literature_context",
                    modification="not_applicable",
                    evaluation=CitationEvaluation(
                        polarity="positive", target="target_work", basis="pioneering flow-matching TTS"
                    ),
                ),
                ("evaluate", "positive"),
            ),
            # 2. Qualified / mixed evaluation -> background + mixed
            (
                CitationSemantics(
                    object="F5-TTS",
                    operation="discuss",
                    purpose="literature_context",
                    modification="not_applicable",
                    evaluation=CitationEvaluation(
                        polarity="mixed", target="target_work", basis="high quality but slow multi-step ODE"
                    ),
                ),
                ("background", "mixed"),
            ),
            # 3. Citing system self-praise -> compare + neutral (NOT positive on target!)
            (
                CitationSemantics(
                    object="F5-TTS",
                    operation="compare",
                    purpose="experimental_baseline",
                    modification="not_applicable",
                    evaluation=CitationEvaluation(
                        polarity="positive", target="citing_own_system", basis="our model is 2x faster"
                    ),
                ),
                ("compare", "neutral"),
            ),
            # 4. SOTA characterization in background -> background + neutral when evaluation is None
            (
                CitationSemantics(
                    object="F5-TTS",
                    operation="discuss",
                    purpose="literature_context",
                    modification="not_applicable",
                    evaluation=None,
                ),
                ("background", "neutral"),
            ),
            # 5. Critique of target weakness -> critique + negative
            (
                CitationSemantics(
                    object="LGESQL",
                    operation="discuss",
                    purpose="literature_context",
                    modification="not_applicable",
                    evaluation=CitationEvaluation(
                        polarity="negative", target="target_work", basis="erroneous SQL clause generation"
                    ),
                ),
                ("critique", "negative"),
            ),
            # 6. Outperforming target in baseline comparison -> compare + neutral
            (
                CitationSemantics(
                    object="F5-TTS",
                    operation="compare",
                    purpose="experimental_baseline",
                    modification="not_applicable",
                    evaluation=None,
                ),
                ("compare", "neutral"),
            ),
            # 7. Adopt/extend target while criticizing a limitation -> extend + negative (or separate critique)
            (
                CitationSemantics(
                    object="F5-TTS",
                    operation="extend",
                    purpose="proposed_system_backbone",
                    modification="structural_or_architectural",
                    evaluation=CitationEvaluation(
                        polarity="negative", target="target_work", basis="lacks fine-grained emphasis control"
                    ),
                ),
                ("extend", "negative"),
            ),
        ]
        for sem, expected in hard_cases:
            act, sent, _ = project_semantics_to_legacy_action(sem)
            self.assertEqual((act, sent), expected)


if __name__ == "__main__":
    unittest.main()
