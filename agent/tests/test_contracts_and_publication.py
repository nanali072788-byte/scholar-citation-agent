"""Domain tests for `agent/contracts.py` and `agent/publication.py`."""
from __future__ import annotations

import unittest

from agent.contracts import (
    CitationEdge,
    CitationEvaluation,
    CitationSemantics,
    Claim,
    DateRange,
    Evidence,
    EvidenceLocator,
    PersonAttribution,
    ReportItem,
    VerificationRecord,
    Work,
    WorkVersion,
    check_claim_semantics_projection_consistency,
    project_semantics_to_legacy,
)
from agent.metrics import build_study_fact_table, is_explicit_target_positive_evaluation
from agent.publication import PublicationPolicy, evaluate


def _make_ev(eid: str, kind: str, *, work_id: str | None = "W2", version_id: str | None = "v1", quote: str = "sample text") -> Evidence:
    return Evidence(
        evidence_id=eid,
        kind=kind,  # type: ignore[arg-type]
        work_id=work_id,
        version_id=version_id,
        locator=EvidenceLocator(kind="metadata_record", note="test"),
        quote=quote,
        verified=True,
    )


class TestContractsAndPublication(unittest.TestCase):
    def test_project_semantics_fixes_baseline_false_adopt(self) -> None:
        sem = CitationSemantics(
            object="TargetMethod",
            operation="use",
            purpose="experimental_baseline",
            modification="none",
        )
        act, sent, stgt = project_semantics_to_legacy(sem)
        self.assertEqual(act, "compare")
        self.assertEqual(sent, "neutral")
        self.assertIsNone(stgt)

    def test_project_semantics_separates_extend_and_preserves_target_praise(self) -> None:
        sem = CitationSemantics(
            object="TargetMethod",
            operation="adapt",
            purpose="proposed_system_backbone",
            modification="partial_component",
            evaluation=CitationEvaluation(
                polarity="positive",
                target="target_work",
                basis="explicit state-of-the-art praise",
            ),
        )
        act, sent, stgt = project_semantics_to_legacy(sem)
        self.assertEqual(act, "extend")
        self.assertEqual(sent, "positive")
        self.assertEqual(stgt, "explicit state-of-the-art praise")

    def test_project_semantics_neutralizes_joint_and_own_praise(self) -> None:
        for tgt in ("joint_cited_works", "citing_own_system"):
            sem = CitationSemantics(
                object="TargetMethod",
                operation="discuss",
                purpose="literature_context",
                modification="not_applicable",
                evaluation=CitationEvaluation(polarity="positive", target=tgt, basis="group praise"),  # type: ignore[arg-type]
            )
            act, sent, stgt = project_semantics_to_legacy(sem)
            self.assertEqual(act, "background")
            self.assertEqual(sent, "neutral")
            self.assertIsNone(stgt)

    def test_project_semantics_literature_context_never_projects_to_adopt_or_extend(self) -> None:
        for op in ("use", "adapt", "extend"):
            sem = CitationSemantics(
                object="TargetMethod",
                operation="adapt" if op == "extend" else op,  # type: ignore[arg-type]
                purpose="literature_context",
                modification="partial_component" if op != "use" else "not_applicable",
            )
            act, sent, _ = project_semantics_to_legacy(sem, raw_operation=op)
            self.assertEqual(act, "background", msg=f"op={op} with literature_context must project to background")
            self.assertEqual(sent, "neutral")
        # Ensure experimental_baseline still cleanly projects to compare
        cmp_sem = CitationSemantics(
            object="TargetMethod",
            operation="compare",
            purpose="experimental_baseline",
            modification="not_applicable",
        )
        self.assertEqual(project_semantics_to_legacy(cmp_sem)[0], "compare")

    def test_dnf_report_item_keeps_winning_branch_when_first_branch_retracted(self) -> None:
        evs = [
            _make_ev("e_contrib", "work_contribution", work_id="W1", version_id="tv1"),
            _make_ev("e_date1", "date", work_id="W2", version_id="v1", quote="2025-01-01"),
            _make_ev("e_ref1", "reference_entry", work_id="W2", version_id="v1"),
            _make_ev("e_body1", "body", work_id="W2", version_id="v1"),
            _make_ev("e_date2", "date", work_id="W2", version_id="v2", quote="2025-05-01"),
            _make_ev("e_ref2", "reference_entry", work_id="W2", version_id="v2"),
            _make_ev("e_body2", "body", work_id="W2", version_id="v2"),
        ]
        sem = CitationSemantics(
            object="TargetMethod",
            operation="use",
            purpose="dataset_generation",
            modification="none",
        )
        claim = Claim(
            claim_id="c1",
            edge_id="edge:W1<-W2",
            subject="Citing",
            action="reuse_resource",
            object="TargetMethod",
            scope="cited_context",
            sentiment="neutral",
            text="使用目标方法生成合成数据。",
            support_sets=[
                ["e_contrib", "e_date1", "e_ref1", "e_body1"],
                ["e_contrib", "e_date2", "e_ref2", "e_body2"],
            ],
            review=[
                VerificationRecord(
                    target_object_id="c1",
                    layer="L4_semantic",
                    check_name="debiased_l4",
                    verdict="SUPPORTED",
                    reason="supported",
                )
            ],
            semantics=sem,
        )
        item = ReportItem(
            item_id="item:c1",
            edge_id="edge:W1<-W2",
            kind="claim_statement",
            text=claim.text,
            claim_ids=["c1"],
            evidence_ids=["e_contrib", "e_date1", "e_ref1", "e_body1"],
            support_sets=claim.support_sets,
        )
        edge = CitationEdge(
            edge_id="edge:W1<-W2",
            target_work_id="W1",
            citing_work_id="W2",
            version_ids=["v1", "v2"],
            access="ok",
            binding="bound",
            chronology="strict_post_publication",
            overlap="no_overlap_found",
        )
        res = evaluate(
            [claim],
            evs,
            PublicationPolicy(require_l4_for_strong_claims=True, enforce_semantics_projection_consistency=True),
            report_items=[item],
            edges=[edge],
            removed_evidence_ids=["e_body1"],
        )
        self.assertIn("c1", res.published_claim_ids)
        self.assertIn("item:c1", res.published_report_item_ids)
        self.assertEqual(res.report_items[0].evidence_ids, ["e_contrib", "e_date2", "e_ref2", "e_body2"])
        self.assertIsNone(check_claim_semantics_projection_consistency(res.claims[0]))

    def test_retroactive_honor_uses_conservative_earliest_version_year(self) -> None:
        evs = [
            _make_ev("e_byline", "byline", work_id="W2", version_id="arXiv:2022.00001v2"),
            _make_ev("e_date", "date", work_id="W2", version_id="arXiv:2022.00001v2", quote="Submitted 2022, revised 2024"),
            _make_ev("e_honor", "honor", work_id=None, version_id=None, quote="Dr. Example — IEEE Fellow (2023)"),
        ]
        ver = WorkVersion(
            version_id="arXiv:2022.00001v2",
            work_id="W2",
            date_range=DateRange(date_from="2022-03-01", date_to="2024-05-01", date_basis="submission_history"),
        )
        attr = PersonAttribution(
            attribution_id="a1",
            edge_id="edge:W1<-W2",
            person_id="p1",
            person_name="Dr. Example",
            version_id="arXiv:2022.00001v2",
            honor="IEEE Fellow",
            awarded_at="2023",
            temporal_relation="prior_or_concurrent",
            support_sets=[["e_byline", "e_date", "e_honor"]],
        )
        res = evaluate(
            [],
            evs,
            PublicationPolicy(forbid_retroactive_honor_projection=True),
            attributions=[attr],
            versions=[ver],
        )
        # Earliest version year is 2022 < award year 2023 -> retroactive claim must NOT publish!
        self.assertEqual(res.published_attribution_ids, [])
        self.assertEqual(res.attributions[0].status, "rejected")

    def test_subsequent_honor_excluded_from_contemporaneous_metrics_and_explicit_praise_counted(self) -> None:
        evs = [
            _make_ev("e_contrib", "work_contribution", work_id="W1", version_id="tv1"),
            _make_ev("e_byline", "byline", work_id="W2", version_id="v2015"),
            _make_ev("e_date", "date", work_id="W2", version_id="v2015", quote="2015-06-01"),
            _make_ev("e_ref", "reference_entry", work_id="W2", version_id="v2015"),
            _make_ev("e_body", "body", work_id="W2", version_id="v2015"),
            _make_ev("e_honor", "honor", work_id=None, version_id=None, quote="Dr. Example — IEEE Fellow (2020)"),
        ]
        ver = WorkVersion(
            version_id="v2015",
            work_id="W2",
            date_range=DateRange(date_from="2015-06-01", date_to="2015-06-01", date_basis="exact_day"),
        )
        sem = CitationSemantics(
            object="TargetMethod",
            operation="use",
            purpose="proposed_system_backbone",
            modification="none",
            evaluation=CitationEvaluation(polarity="positive", target="target_work", basis="remarkable accuracy"),
        )
        claim = Claim(
            claim_id="c_pos",
            edge_id="edge:W1<-W2",
            subject="Citing",
            action="adopt",
            object="TargetMethod",
            scope="Method",
            sentiment="positive",
            sentiment_target="remarkable accuracy",
            text="采用目标方法并高度评价其精度。",
            support_sets=[["e_contrib", "e_date", "e_ref", "e_body"]],
            semantics=sem,
        )
        attr_subseq = PersonAttribution(
            attribution_id="a_sub",
            edge_id="edge:W1<-W2",
            person_id="p1",
            person_name="Dr. Example",
            version_id="v2015",
            honor="IEEE Fellow",
            awarded_at="2020",
            temporal_relation="subsequent_to_version",
            support_sets=[["e_byline", "e_date", "e_honor"]],
        )
        edge = CitationEdge(
            edge_id="edge:W1<-W2",
            target_work_id="W1",
            citing_work_id="W2",
            version_ids=["v2015"],
            access="ok",
            binding="bound",
            chronology="strict_post_publication",
            overlap="no_overlap_found",
        )
        res = evaluate(
            [claim],
            evs,
            PublicationPolicy(forbid_retroactive_honor_projection=True, require_l4_for_strong_claims=False),
            attributions=[attr_subseq],
            edges=[edge],
            versions=[ver],
        )
        self.assertEqual(res.published_attribution_ids, ["a_sub"])
        self.assertEqual(res.notable_scholar_positive_citing_work_ids, [])
        self.assertTrue(is_explicit_target_positive_evaluation(res.claims[0]))

        fact_table = build_study_fact_table(
            study_id="s_test",
            snapshot_id="snap_test",
            selected_target_ids=["W1"],
            works=[
                Work(work_id="W1", title="Target", authors=["Alice"], year=2014, role="target"),
                Work(work_id="W2", title="Citing", authors=["Dr. Example"], year=2015, role="citing"),
            ],
            versions=[ver],
            edges=[edge],
            evidences=evs,
            publication=res,
        )
        sf = fact_table.global_stratified
        self.assertEqual(sf.verified_notable_coauthor_edges, 0)
        self.assertEqual(sf.subsequent_honor_disclosure_edges, 1)
        self.assertEqual(sf.explicit_positive_evaluation_edges, 1)


if __name__ == "__main__":
    unittest.main()
