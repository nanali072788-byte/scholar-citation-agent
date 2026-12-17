"""Domain tests for `agent/report.py`, `agent/metrics.py`, `agent/audit.py`, and `agent/run.py` replay."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from backend.storage import ROOT as REPO_ROOT

from agent.audit import check_blind_test_isolation, compute_agent_source_sha256, verify_snapshot_pdf_slices
from agent.contracts import (
    AgentEvent,
    CitationEdge,
    CitationSemantics,
    Claim,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    Work,
    WorkVersion,
)
from agent.ledger import BudgetSnapshot
from agent.publication import PublicationPolicy, derive_atomic_report_items, evaluate
from agent.report import (
    SnapshotValidationError,
    export_frozen_snapshot,
    validate_snapshot_directory,
    validate_tiered_summary_citations,
)
from agent.run import replay
from agent.selection import DirectionSelectionSummary, RepresentativeSelectionPlan, TargetCitationSamplingPlan
from agent.tests.test_selection_and_sampling import _make_third_party_contract


class TestReportAndAudit(unittest.TestCase):
    def test_third_party_jinja2_snapshot_zero_sjtu_hardcoding_and_xss_escaped(self) -> None:
        contract = _make_third_party_contract()
        target = Work(work_id="W1", title="GraspFlow: Dexterous Manipulation", authors=["Lin Chen"], year=2023, role="target")
        citing = Work(work_id="W2", title="Safe <script>alert(1)</script> Grasping", authors=["Bob Lee"], year=2025, role="citing")
        ver = WorkVersion(version_id="v1", work_id="W2", date_range=DateRange(date_from="2025-01-01", date_to="2025-01-01", date_basis="exact_day"))
        edge = CitationEdge(
            edge_id="edge:W1<-W2",
            target_work_id="W1",
            citing_work_id="W2",
            version_ids=["v1"],
            access="ok",
            binding="bound",
            chronology="strict_post_publication",
            overlap="no_overlap_found",
            review_status="completed",
        )
        evs = [
            Evidence(evidence_id="ev:c1", kind="work_contribution", work_id="W1", locator=EvidenceLocator(kind="metadata_record"), quote="GraspFlow", verified=True),
            Evidence(evidence_id="ev:d1", kind="date", work_id="W2", version_id="v1", locator=EvidenceLocator(kind="metadata_record"), quote="2025-01-01", verified=True),
            Evidence(evidence_id="ev:r1", kind="reference_entry", work_id="W2", version_id="v1", locator=EvidenceLocator(kind="metadata_record"), quote="[1] Lin Chen. GraspFlow.", verified=True),
            Evidence(evidence_id="ev:b1", kind="body", work_id="W2", version_id="v1", locator=EvidenceLocator(kind="metadata_record"), quote="We compare against GraspFlow [1].", verified=True),
            Evidence(
                evidence_id="ev:web1",
                kind="honor",
                work_id=None,
                version_id=None,
                content_sha256="a" * 64,
                locator=EvidenceLocator(kind="web_snapshot", url="https://example.org/profile"),
                quote="Bob Lee is an IEEE Fellow.",
                verified=True,
            ),
        ]
        sem = CitationSemantics(object="GraspFlow", operation="compare", purpose="experimental_baseline", modification="none", scope="Table 1")
        claim = Claim(
            claim_id="claim:1",
            edge_id="edge:W1<-W2",
            subject=citing.title,
            action="compare",
            object="GraspFlow",
            scope="Table 1",
            sentiment="neutral",
            text="该论文在实验表 1 中将 GraspFlow 作为对比基线。",
            support_sets=[["ev:c1", "ev:d1", "ev:r1", "ev:b1"]],
            semantics=sem,
        )
        pub = evaluate(
            [claim],
            evs,
            PublicationPolicy(enforce_semantics_projection_consistency=True),
            report_items=derive_atomic_report_items([claim], [], {edge.edge_id: edge}),
            edges=[edge],
            versions=[ver],
        )
        sel_plan = RepresentativeSelectionPlan(
            index_total=1,
            evaluated_prefix_count=1,
            confirmed_count=1,
            held_ambiguous_count=0,
            excluded_count=0,
            direction_selections=[
                DirectionSelectionSummary(
                    direction_id="robot_manipulation",
                    direction_name="Dexterous Manipulation",
                    basis="Faculty homepage",
                    candidate_count=1,
                    selected_work_id="W1",
                    selected_title=target.title,
                    selected_cited_by_count=180,
                    selection_reason="Top cited in direction",
                )
            ],
            selected_work_ids=["W1"],
        )
        sp = TargetCitationSamplingPlan(
            target_work_id="W1",
            raw_recalled_count=1,
            deduplicated_pool_count=1,
            random_seed=42,
            strata_pool_counts={"remainder_random": 1},
            initial_sample=[],
        )
        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = export_frozen_snapshot(
                output_root=tmp,
                study_id="third_party_study",
                snapshot_id="snap_20261217T000000Z",
                git_commit="abc1234",
                upstream_run_ids=["run_1"],
                prompt_sha256="0" * 64,
                contract=contract,
                selection_plan=sel_plan,
                contributions=[Contribution(contribution_id="c1", work_id="W1", name="GraspFlow", evidence_ids=["ev:c1"])],
                sampling_plans={"W1": sp},
                upstream_index_totals={"W1": 10},
                works=[target, citing],
                versions=[ver],
                edges=[edge],
                evidences=evs,
                publication=pub,
                events=[AgentEvent(event_id="evt:1", sequence=1, edge_id=edge.edge_id, source="model", action="submit_findings", reason="done")],
                budget_used=BudgetSnapshot(),
            )
            manifest = validate_snapshot_directory(snap_dir)
            self.assertEqual(manifest["architecture"], "clean_tool_calling")
            # Non-PDF web_snapshot evidence sha must NOT pollute unique_evidence_pdf_sha256s
            self.assertEqual(manifest["input_material_fingerprints"]["unique_evidence_pdf_sha256s"], [])
            # Sidecar evidence_table.csv exists with UTF-8 BOM and is tracked in manifest["sidecar_files"]
            csv_path = snap_dir / "evidence_table.csv"
            self.assertTrue(csv_path.is_file())
            self.assertTrue(csv_path.read_bytes().startswith(b"\xef\xbb\xbf"))
            self.assertIn("evidence_table.csv", manifest.get("sidecar_files", {}))
            # Tiered citation validator rejects cross-tier [E03] leakage when [E03] is Tier 3 baseline compare
            with self.assertRaises(SnapshotValidationError):
                validate_tiered_summary_citations(
                    target_work_id="W1",
                    positive_clause="代表性外部正向采用包括 Bob Lee 等对方法的直接采用 [E03]",
                    filtered_clause="其余为基线对比。",
                    tier12_display_ids={"[E01]", "[E02]"},
                    tier34_display_ids={"[E03]"},
                )
            html_txt = (snap_dir / "report.html").read_text(encoding="utf-8")
            # Zero Kai Yu / SJTU / CUED hardcoding in third-party scholar report!
            for forbidden in ("俞凯", "Kai Yu", "上海交通大学", "Shanghai Jiao Tong", "CUED", "<script>alert(1)</script>"):
                self.assertNotIn(forbidden, html_txt)
            self.assertIn("Lin Chen", html_txt)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_txt)

            # Offline replay parity
            rep = replay("third_party_study", "snap_20261217T000000Z", output_root=tmp, offline=True)
            self.assertTrue(rep.manifest_valid)
            self.assertTrue(rep.coverage_matches_snapshot)
            self.assertEqual(rep.published_claim_ids, ["claim:1"])

    def test_historical_f9_final_passes_offline_replay_and_audit_snapshot(self) -> None:
        f9_snap = REPO_ROOT / "outputs" / "sjtu_yukai_20261216_f9_final" / "agent" / "snap_20261216T131851Z"
        if not f9_snap.is_dir():
            self.skipTest("f9_final historical snapshot not present")
        rep = replay("sjtu_yukai_20261216_f9_final", "snap_20261216T131851Z", offline=True)
        self.assertTrue(rep.manifest_valid)
        self.assertTrue(rep.coverage_matches_snapshot)
        self.assertEqual(len(rep.published_claim_ids), 35)

        audit = verify_snapshot_pdf_slices("sjtu_yukai_20261216_f9_final", "snap_20261216T131851Z", strict=True, offline=True)
        self.assertTrue(audit.ok)
        self.assertEqual(audit.verified_pdf_evidences, audit.total_pdf_evidences)

    def test_source_digest_and_blind_isolation_manifest(self) -> None:
        sha, files = compute_agent_source_sha256()
        self.assertEqual(len(sha), 64)
        self.assertIn("agent/templates/report.html.j2", files)
        ok, reason = check_blind_test_isolation(citing_work_id="W7164819714", identifiers=["2506.02863"])
        self.assertFalse(ok)
        self.assertIsNotNone(reason)


if __name__ == "__main__":
    unittest.main()
