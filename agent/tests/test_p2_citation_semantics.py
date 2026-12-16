"""P2 orthogonal `CitationSemantics` domain contract, lossy legacy projection, and visual locator tests."""
from __future__ import annotations

import unittest

from pydantic import ValidationError

from agent.schemas import (
    CitationEvaluation,
    CitationSemantics,
    Claim,
    EvidenceLocator,
    infer_semantics_from_legacy_fields,
    project_semantics_to_legacy_action,
)
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


class P2CitationSemanticsTests(unittest.TestCase):
    def test_orthogonal_semantics_and_lossy_legacy_projection(self) -> None:
        # 1. CapSpeech: adapted experimental baseline with structural modification
        capspeech = CitationSemantics(
            object="F5-TTS model",
            operation="adapt",
            purpose="experimental_baseline",
            modification="structural_or_architectural",
            evaluation=None,
            scope="Removed audio-prompt masking and added cross-attention for caption style conditioning",
            evidence_ids=["E101", "E102", "E103"],
        )
        act, sent, target = project_semantics_to_legacy_action(capspeech)
        self.assertEqual(act, "adopt")
        self.assertEqual(sent, "neutral")
        self.assertIsNone(target)

        # 2. SpeechEval / QualiSpeech: synthetic speech generation -> reuse_resource
        speecheval = CitationSemantics(
            object="F5-TTS generated synthetic speech",
            operation="use",
            purpose="dataset_generation",
            modification="none",
            evaluation=None,
            scope="One of the open-source TTS models used to synthesize samples for SpeechEval",
            evidence_ids=["E104", "E105"],
        )
        act2, sent2, _ = project_semantics_to_legacy_action(speecheval)
        self.assertEqual(act2, "reuse_resource")
        self.assertEqual(sent2, "neutral")

        # 3. PALLE: single formula module use -> adopt (while object preserves exact formula granularity)
        palle = CitationSemantics(
            object="F5-TTS linear duration estimation formula",
            operation="use",
            purpose="module_or_inference",
            modification="none",
            evaluation=None,
            scope="Inference stage target speech token length estimation only",
            evidence_ids=["E089"],
        )
        act3, _, _ = project_semantics_to_legacy_action(palle)
        self.assertEqual(act3, "adopt")

        # 4. Explicit extension -> extend
        ext = CitationSemantics(
            object="F5-TTS flow-matching architecture",
            operation="extend",
            purpose="proposed_system_backbone",
            modification="structural_or_architectural",
            evaluation=None,
            scope="Adds controllable emphasis conditioning module on top of F5-TTS",
            evidence_ids=["E201"],
        )
        self.assertEqual(project_semantics_to_legacy_action(ext)[0], "extend")

        # 5. Critique of target work -> critique + negative
        crit = CitationSemantics(
            object="LGESQL+ELECTRA",
            operation="discuss",
            purpose="literature_context",
            modification="not_applicable",
            evaluation=CitationEvaluation(
                polarity="negative",
                target="target_work",
                basis="Generates erroneous SQL clause on Spider example",
            ),
            scope="Error analysis comparing GL against LGESQL+ELECTRA",
            evidence_ids=["E016"],
        )
        act5, sent5, tgt5 = project_semantics_to_legacy_action(crit)
        self.assertEqual(act5, "critique")
        self.assertEqual(sent5, "negative")
        self.assertEqual(tgt5, "LGESQL+ELECTRA")

        # 6. Praise aimed at citing paper's OWN system must NOT project to positive target sentiment!
        self_praise = CitationSemantics(
            object="F5-TTS",
            operation="compare",
            purpose="experimental_baseline",
            modification="not_applicable",
            evaluation=CitationEvaluation(
                polarity="positive",
                target="citing_own_system",
                basis="Citing system PALLE is 2x faster than F5-TTS",
            ),
            scope="LibriSpeech test-clean baseline comparison",
            evidence_ids=["E088"],
        )
        act6, sent6, tgt6 = project_semantics_to_legacy_action(self_praise)
        self.assertEqual(act6, "compare")
        self.assertEqual(sent6, "neutral")
        self.assertIsNone(tgt6)

    def test_legacy_claim_roundtrip_and_visual_region_locator(self) -> None:
        inferred = infer_semantics_from_legacy_fields(
            action="reuse_resource",
            object_text="F5-TTS synthetic speech",
            scope="QualiSpeech dataset generation",
            sentiment="neutral",
            evidence_ids=["E024"],
        )
        self.assertEqual(inferred.operation, "use")
        self.assertEqual(inferred.purpose, "dataset_generation")
        self.assertEqual(project_semantics_to_legacy_action(inferred)[0], "reuse_resource")

        claim = Claim(
            claim_id="claim:test:1",
            edge_id="edge:W4412945617<-W7166804802",
            subject="Section 3.3",
            action="reuse_resource",
            object="F5-TTS synthetic speech",
            scope="SpeechEval dataset generation",
            sentiment="neutral",
            text="使用 F5-TTS 生成合成语音用于 SpeechEval 数据集。",
            semantics=inferred,
        )
        self.assertIsNotNone(claim.semantics)
        self.assertEqual(claim.semantics.purpose, "dataset_generation")

        # pdf_visual_region requires 1-based page & 4-element bbox
        with self.assertRaises(ValidationError):
            EvidenceLocator(kind="pdf_visual_region", page=4, bbox=[0.0, 0.0, 100.0])

        vis_loc = EvidenceLocator(
            kind="pdf_visual_region",
            page=4,
            bbox=[42.0, 60.0, 520.0, 280.0],
            render_dpi=150,
            region_sha256="a" * 64,
            associated_caption="Figure 1: Data collection pipeline of SpeechEval.",
        )
        self.assertEqual(vis_loc.kind, "pdf_visual_region")
        self.assertEqual(vis_loc.page, 4)


if __name__ == "__main__":
    unittest.main()
