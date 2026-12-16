"""F3 Single Authoritative `CitationSemantics` & Full-Lifecycle Projection Invariant Tests."""
from __future__ import annotations

import itertools
import json
import unittest

from backend.storage import RUNS

from agent.metrics import build_edge_fact_row
from agent.publication import PublicationPolicy, evaluate
from agent.schemas import (
    CandidateClaimProposal,
    CitationEdge,
    CitationEvaluation,
    CitationSemantics,
    Claim,
    Evidence,
    EvidenceLocator,
    L4FalsificationResult,
    Work,
    check_claim_semantics_projection_consistency,
    project_semantics_to_legacy_action,
)
from agent.tests._offline_guard import install_offline_network_guard
from agent.verification import narrow_proposal_scope_once

install_offline_network_guard()


class F3SemanticsSingleTruthTests(unittest.TestCase):
    def test_all_six_historical_c5_conflicts_reconcile_deterministically(self) -> None:
        """All 6 historical C5 dual-truth conflicts reconcile to authoritative CitationSemantics."""
        c5_ev_path = (
            RUNS
            / "sjtu_yukai_20261216_c5"
            / "agent"
            / "snap_20261216T092405Z"
            / "evidence.json"
        )
        if not c5_ev_path.is_file():
            self.fail(f"Missing frozen C5 evidence.json at {c5_ev_path}")
        eb = json.loads(c5_ev_path.read_text(encoding="utf-8"))
        mismatches_found = 0
        for cl in eb["claims"]:
            if cl["status"] != "published" or not cl.get("semantics"):
                continue
            sem = CitationSemantics.model_validate(cl["semantics"])
            proj = project_semantics_to_legacy_action(sem)
            actual = (cl["action"], cl["sentiment"], cl.get("sentiment_target"))
            if proj != actual:
                mismatches_found += 1
                prop = CandidateClaimProposal(
                    subject=cl["subject"],
                    action=cl["action"],
                    object=cl["object"],
                    scope=cl["scope"],
                    sentiment=cl["sentiment"],
                    sentiment_target=cl.get("sentiment_target"),
                    text=cl["text"],
                    sentence_ids=["S_p1_001"],
                    semantics=sem,
                )
                self.assertTrue(prop.legacy_projection_reconciled)
                self.assertIn("reconciled_legacy_drift", prop.legacy_projection_conflict_note or "")
                assert prop.semantics is not None
                self.assertEqual(
                    project_semantics_to_legacy_action(prop.semantics),
                    (prop.action, prop.sentiment, prop.sentiment_target),
                )
        self.assertEqual(mismatches_found, 6)

    def test_combinatorial_projection_invariants_across_all_operations_purposes_and_evaluations(
        self,
    ) -> None:
        """Property test over all operations x purposes x modifications x evaluations."""
        operations = [
            "use",
            "adapt",
            "extend",
            "compare",
            "inspired_by",
            "discuss",
            "mention",
        ]
        purposes = [
            "proposed_system_backbone",
            "module_or_inference",
            "experimental_baseline",
            "dataset_generation",
            "resource_or_weights_reuse",
            "evaluation_protocol",
            "conceptual_or_methodological_inspiration",
            "literature_context",
            "other",
        ]
        modifications = [
            "none",
            "config_or_hyperparam",
            "partial_component",
            "structural_or_architectural",
            "unknown",
            "not_applicable",
        ]
        evaluations = [
            None,
            CitationEvaluation(polarity="positive", target="target_work", basis="praise"),
            CitationEvaluation(polarity="negative", target="target_work", basis="flaw"),
            CitationEvaluation(polarity="mixed", target="target_work", basis="tradeoff"),
            CitationEvaluation(polarity="positive", target="joint_cited_works", basis="shared property"),
            CitationEvaluation(polarity="positive", target="citing_own_system", basis="our model wins"),
            CitationEvaluation(polarity="negative", target="general_paradigm", basis="paradigm limit"),
        ]

        checked = 0
        for op, purp, mod, ev_obj in itertools.product(
            operations, purposes, modifications[:2], evaluations
        ):
            with self.subTest(op=op, purp=purp, mod=mod, ev=ev_obj):
                sem = CitationSemantics(
                    object="Target Method X",
                    operation=op,  # type: ignore[arg-type]
                    purpose=purp,  # type: ignore[arg-type]
                    modification=mod,  # type: ignore[arg-type]
                    evaluation=ev_obj,
                    scope="Section 3 experimental condition",
                    evidence_ids=["S_p3_005"],
                    limiting_evidence_ids=["S_p3_006"],
                )
                # Semantics-first wire input (omitting action/sentiment/object/scope/sentence_ids)
                prop = CandidateClaimProposal.model_validate(
                    {
                        "subject": "Section 3",
                        "summary_zh": "基于原文证据的中文事实总结。",
                        "semantics": sem.model_dump(mode="json"),
                    }
                )
                assert prop.semantics is not None
                proj = project_semantics_to_legacy_action(prop.semantics)
                self.assertEqual(proj, (prop.action, prop.sentiment, prop.sentiment_target))
                self.assertEqual(prop.object, "Target Method X")
                self.assertEqual(prop.scope, "Section 3 experimental condition")
                self.assertEqual(prop.sentence_ids, ["S_p3_005"])
                self.assertEqual(prop.limiting_sentence_ids, ["S_p3_006"])

                # Invariant: evaluation=None or target != 'target_work' MUST NEVER project positive!
                if ev_obj is None or ev_obj.target != "target_work":
                    self.assertEqual(prop.sentiment, "neutral")
                    self.assertIsNone(prop.sentiment_target)
                # Invariant: inspired_by MUST NEVER project to adopt or extend!
                if op == "inspired_by":
                    self.assertNotIn(prop.action, {"adopt", "extend"})
                checked += 1

        self.assertGreater(checked, 800)

    def test_model_copy_update_and_restrict_scope_never_break_projection_invariant(
        self,
    ) -> None:
        base_prop = CandidateClaimProposal.model_validate(
            {
                "subject": "Section 3.2",
                "text": "采用 F5-TTS 并表现优越。",
                "semantics": {
                    "object": "F5-TTS model",
                    "operation": "use",
                    "purpose": "proposed_system_backbone",
                    "modification": "none",
                    "evaluation": {
                        "polarity": "positive",
                        "target": "target_work",
                        "basis": "high quality",
                    },
                    "scope": "Section 3.2",
                    "evidence_ids": ["S_p3_001"],
                },
            }
        )
        # 1. `model_copy(update={"scope": ...})` keeps `semantics.scope` synchronized
        copied = base_prop.model_copy(update={"scope": "Section 3.2 monologue only"})
        assert copied.semantics is not None
        self.assertEqual(copied.semantics.scope, "Section 3.2 monologue only")
        self.assertEqual(
            project_semantics_to_legacy_action(copied.semantics),
            (copied.action, copied.sentiment, copied.sentiment_target),
        )

        # 2. `narrow_proposal_scope_once` (`RESTRICT_SCOPE`) updates `CitationSemantics` first
        for l4_reason, exp_act, exp_sent in [
            ("Used only as an experimental baseline without causal praise", "compare", "neutral"),
            ("Used only as a dataset resource generator", "reuse_resource", "neutral"),
        ]:
            narrowed = narrow_proposal_scope_once(
                base_prop,
                L4FalsificationResult(verdict="AMBIGUOUS", reason=l4_reason),
            )
            self.assertIsNotNone(narrowed)
            assert narrowed is not None and narrowed.semantics is not None
            self.assertEqual(narrowed.action, exp_act)
            self.assertEqual(narrowed.sentiment, exp_sent)
            self.assertEqual(
                project_semantics_to_legacy_action(narrowed.semantics),
                (narrowed.action, narrowed.sentiment, narrowed.sentiment_target),
            )

    def test_l5_publication_gate_rejects_drifted_claim_and_metrics_tags_legacy_fallback(
        self,
    ) -> None:
        edge = CitationEdge(
            edge_id="edge:W1<-W2",
            target_work_id="W1",
            citing_work_id="W2",
            version_ids=["v1"],
            access="ok",
            chronology="strict_post_publication",
        )
        evs = [
            Evidence(
                evidence_id="ev:c",
                kind="work_contribution",
                work_id="W1",
                locator=EvidenceLocator(kind="metadata_record", note="m"),
                quote="Method",
            ),
            Evidence(
                evidence_id="ev:r",
                kind="reference_entry",
                work_id="W2",
                version_id="v1",
                locator=EvidenceLocator(kind="pdf_char_range", page=1, char_start=0, char_end=5, page_text_sha256="a" * 64),
                quote="[1] A",
            ),
            Evidence(
                evidence_id="ev:b",
                kind="body",
                work_id="W2",
                version_id="v1",
                locator=EvidenceLocator(kind="pdf_char_range", page=1, char_start=6, char_end=12, page_text_sha256="a" * 64),
                quote="Text 1",
            ),
        ]
        drifted_claim = Claim(
            claim_id="cl:drift",
            edge_id="edge:W1<-W2",
            subject="Sec 3",
            action="extend",
            object="Method",
            scope="Sec 3",
            sentiment="positive",
            sentiment_target="Method",
            text="篡改的拔高结论。",
            support_sets=[["ev:c", "ev:r", "ev:b"]],
            semantics=CitationSemantics(
                object="Method",
                operation="adapt",
                purpose="proposed_system_backbone",
                evaluation=None,
                scope="Sec 3",
                evidence_ids=["ev:b"],
            ),
        )
        self.assertIsNotNone(check_claim_semantics_projection_consistency(drifted_claim))
        pub = evaluate(
            [drifted_claim],
            evs,
            PublicationPolicy(enforce_semantics_projection_consistency=True),
            edges=[edge],
        )
        self.assertEqual(pub.published_claim_ids, [])
        self.assertEqual(pub.claims[0].status, "rejected")
        self.assertIn("semantics_projection_drift", pub.claims[0].reason or "")

        # Legacy claim without `semantics` (historical pre-P2 compat): `claim.semantics` remains None,
        # and `ClaimLocationFact.semantics_source` explicitly tags `legacy_compat_inferred`!
        legacy_claim = Claim(
            claim_id="cl:legacy",
            edge_id="edge:W1<-W2",
            subject="Sec 1",
            action="mention",
            object="Method",
            scope="Sec 1",
            sentiment="neutral",
            text="提及方法。",
            support_sets=[["ev:b"]],
            semantics=None,
        )
        pub_legacy = evaluate(
            [legacy_claim],
            evs,
            PublicationPolicy(enforce_semantics_projection_consistency=False),
            edges=[edge],
        )
        self.assertIsNone(pub_legacy.claims[0].semantics)
        row = build_edge_fact_row(
            edge=edge,
            works_map={
                "W1": Work(work_id="W1", title="T", role="target"),
                "W2": Work(work_id="W2", title="C", role="citing"),
            },
            versions_map={},
            ev_map={e.evidence_id: e for e in evs},
            active_evidence_ids=set(pub_legacy.active_evidence_ids),
            edge_claims=pub_legacy.claims,
            edge_attributions=[],
        )
        self.assertEqual(row.claim_locations[0].semantics_source, "legacy_compat_inferred")


if __name__ == "__main__":
    unittest.main()
