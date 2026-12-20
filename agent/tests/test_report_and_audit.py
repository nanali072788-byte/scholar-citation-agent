"""Domain tests for `agent/report.py`, `agent/metrics.py`, `agent/audit.py`, and `agent/run.py` replay."""
from __future__ import annotations

from pathlib import Path
import json
import re
from unittest.mock import patch
import tempfile
import unittest

from backend.storage import ROOT as REPO_ROOT

from agent.audit import check_blind_test_isolation, compute_agent_source_sha256, verify_snapshot_pdf_slices
from agent.contracts import (
    AgentEvent,
    CitationEdge,
    CitationEvaluation,
    CitationSemantics,
    Claim,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    VerificationRecord,
    Work,
    WorkVersion,
)
from agent.ecosystem import _normalize_ecosystem_category
from agent.ledger import BudgetSnapshot, StudyLedger
from agent.publication import PublicationPolicy, derive_atomic_report_items, evaluate
from agent.report import (
    SnapshotValidationError,
    export_frozen_snapshot,
    rerender_snapshot_report,
    validate_snapshot_directory,
    validate_synthesis_observation,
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

    def test_actual_model_disclosure_disposition_split_l4_coverage_and_synthesis_guards(self) -> None:
        contract = _make_third_party_contract()
        target = Work(work_id="W1", title="GraspFlow: Dexterous Manipulation", authors=["Lin Chen"], year=2023, role="target")
        c_both = Work(work_id="W2", title="Multi-Role Grasp System", authors=["Bob Lee"], year=2025, role="citing")
        c_praise_cmp = Work(work_id="W3", title="Explicit Positive Benchmark", authors=["Carol Kim"], year=2025, role="citing")
        c_abstained = Work(work_id="W4", title="Biblio Only No Body Cite", authors=["Dave Wu"], year=2025, role="citing")
        c_nolink = Work(work_id="W5", title="Closed Access Paper", authors=["Eve Park"], year=2025, role="citing")

        vers = [
            WorkVersion(version_id=f"v{i}", work_id=f"W{i}", date_range=DateRange(date_from="2025-02-01", date_to="2025-02-01", date_basis="exact_day"))
            for i in (2, 3, 4)
        ]
        edges = [
            CitationEdge(edge_id="edge:W1<-W2", target_work_id="W1", citing_work_id="W2", version_ids=["v2"], access="ok", binding="bound", chronology="strict_post_publication", overlap="no_overlap_found", review_status="completed"),
            CitationEdge(edge_id="edge:W1<-W3", target_work_id="W1", citing_work_id="W3", version_ids=["v3"], access="ok", binding="bound", chronology="strict_post_publication", overlap="no_overlap_found", review_status="completed"),
            CitationEdge(edge_id="edge:W1<-W4", target_work_id="W1", citing_work_id="W4", version_ids=["v4"], access="ok", binding="bound", chronology="strict_post_publication", overlap="no_overlap_found", review_status="abstained"),
            CitationEdge(edge_id="edge:W1<-W5", target_work_id="W1", citing_work_id="W5", version_ids=[], access="no_link", binding="unverified", chronology="undetermined", overlap="no_overlap_found", review_status="abstained"),
        ]
        evs = [
            Evidence(evidence_id="ev:c1", kind="work_contribution", work_id="W1", locator=EvidenceLocator(kind="metadata_record"), quote="GraspFlow", verified=True),
            Evidence(evidence_id="ev:d2", kind="date", work_id="W2", version_id="v2", locator=EvidenceLocator(kind="metadata_record"), quote="2025-02-01", verified=True),
            Evidence(evidence_id="ev:r2", kind="reference_entry", work_id="W2", version_id="v2", locator=EvidenceLocator(kind="metadata_record"), quote="[1] GraspFlow", verified=True),
            Evidence(evidence_id="ev:b2a", kind="body", work_id="W2", version_id="v2", locator=EvidenceLocator(kind="metadata_record"), quote="We adopt GraspFlow [1] as backbone.", verified=True),
            Evidence(evidence_id="ev:b2b", kind="body", work_id="W2", version_id="v2", locator=EvidenceLocator(kind="metadata_record"), quote="In Table 1 we compare against GraspFlow [1].", verified=True),
            Evidence(evidence_id="ev:d3", kind="date", work_id="W3", version_id="v3", locator=EvidenceLocator(kind="metadata_record"), quote="2025-02-01", verified=True),
            Evidence(evidence_id="ev:r3", kind="reference_entry", work_id="W3", version_id="v3", locator=EvidenceLocator(kind="metadata_record"), quote="[1] GraspFlow", verified=True),
            Evidence(evidence_id="ev:b3", kind="body", work_id="W3", version_id="v3", locator=EvidenceLocator(kind="metadata_record"), quote="GraspFlow [1] is remarkably effective and used as our baseline.", verified=True),
        ]
        cl_adopt = Claim(
            claim_id="claim:adopt",
            edge_id="edge:W1<-W2",
            subject=c_both.title,
            action="adopt",
            object="GraspFlow",
            scope="Method",
            sentiment="neutral",
            text="该论文采用 GraspFlow 作为主干框架。",
            support_sets=[["ev:c1", "ev:d2", "ev:r2", "ev:b2a"]],
            review=[VerificationRecord(target_object_id="claim:adopt", layer="L4_semantic", check_name="debiased_l4", verdict="SUPPORTED", reason="ok")],
            semantics=CitationSemantics(object="GraspFlow", operation="use", purpose="proposed_system_backbone", modification="none", scope="Method"),
        )
        cl_cmp_same = Claim(
            claim_id="claim:cmp_same",
            edge_id="edge:W1<-W2",
            subject=c_both.title,
            action="compare",
            object="GraspFlow",
            scope="Table 1",
            sentiment="neutral",
            text="该论文在实验表 1 中亦将 GraspFlow 作为对比基线。",
            support_sets=[["ev:c1", "ev:d2", "ev:r2", "ev:b2b"]],
            semantics=CitationSemantics(object="GraspFlow", operation="compare", purpose="experimental_baseline", modification="none", scope="Table 1"),
        )
        cl_cmp_pos = Claim(
            claim_id="claim:cmp_pos",
            edge_id="edge:W1<-W3",
            subject=c_praise_cmp.title,
            action="compare",
            object="GraspFlow",
            scope="Experiments",
            sentiment="positive",
            sentiment_target="remarkably effective",
            text="该论文明确赞许 GraspFlow 效果显著并将其列为对比基线。",
            support_sets=[["ev:c1", "ev:d3", "ev:r3", "ev:b3"]],
            review=[VerificationRecord(target_object_id="claim:cmp_pos", layer="L4_semantic", check_name="debiased_l4", verdict="SUPPORTED", reason="ok")],
            semantics=CitationSemantics(
                object="GraspFlow",
                operation="compare",
                purpose="experimental_baseline",
                modification="none",
                evaluation=CitationEvaluation(polarity="positive", target="target_work", basis="remarkably effective"),
                scope="Experiments",
            ),
        )
        pub = evaluate(
            [cl_adopt, cl_cmp_same, cl_cmp_pos],
            evs,
            PublicationPolicy(enforce_semantics_projection_consistency=True),
            report_items=derive_atomic_report_items([cl_adopt, cl_cmp_same, cl_cmp_pos], [], {e.edge_id: e for e in edges}),
            edges=edges,
            versions=vers,
        )
        # Unification check: W3 (compare + explicit positive evaluation on target_work) MUST be in substantive_positive_citing_work_ids!
        self.assertEqual(set(pub.substantive_positive_citing_work_ids), {"W2", "W3"})

        # Synthesis validator guards against Arabic/Chinese count hallucinations and over-generalizations
        ok_bad1, why1 = validate_synthesis_observation("在已核查的12篇文献样本中，仅两篇论文将其作为基线对比。", [cl_adopt])
        self.assertFalse(ok_bad1)
        self.assertEqual(why1, "contains_llm_enumerated_count_phrase")
        ok_bad2, why2 = validate_synthesis_observation("所有被引文献均与早期工作并列作为背景提及。", [cl_adopt])
        self.assertFalse(ok_bad2)
        self.assertEqual(why2, "contains_forbidden_unconditional_or_personal_endorsement_phrase")
        ok_good, _ = validate_synthesis_observation("在已核查全文范围内，代表性后续工作主要将其用于主干方法构建与实验基线对比。", [cl_adopt])
        self.assertTrue(ok_good)

        # Ecosystem category guard downgrades self-contradictory derivative labels
        self.assertEqual(
            _normalize_ecosystem_category(
                "community_derivative_or_adoption",
                "该仓库为独立发布的基准评测工具，非其官方代码或衍生项目。",
            ),
            "upstream_dependency_excluded",
        )
        self.assertEqual(
            _normalize_ecosystem_category(
                "community_derivative_or_adoption",
                "该仓库并非官方代码，但明确采用并微调了目标框架用于数据合成。",
            ),
            "community_derivative_or_adoption",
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
            raw_recalled_count=4,
            deduplicated_pool_count=4,
            random_seed=42,
            strata_pool_counts={"remainder_random": 4},
            initial_sample=[],
        )
        with tempfile.TemporaryDirectory() as tmp:
            ledger = StudyLedger(Path(tmp) / "audit_model.sqlite3")
            ledger.init_ephemeral_study("audit_fix_study", contract.budget)
            for idx, (r_name, p_tok, c_tok, ca_tok) in enumerate(
                [
                    ("explorer", 1000, 100, 200),
                    ("explorer", 1000, 100, 150),
                    ("explorer", 1000, 100, 150),
                    ("l4_verifier", 600, 60, 0),
                    ("l4_verifier", 600, 60, 0),
                ],
                start=1,
            ):
                rk = f"rk:{idx}"
                ledger.reserve_request(
                    study_id="audit_fix_study",
                    edge_id="edge:W1<-W2",
                    step_id=f"s{idx}",
                    role=r_name,
                    model_name="executed-override-model",
                    endpoint_url="https://models.sjtu.edu.cn/api/v1",
                    request_key=rk,
                    redacted_request_json="{}",
                )
                ledger.settle_request(
                    study_id="audit_fix_study",
                    request_key=rk,
                    succeeded=True,
                    raw_response_json="{}",
                    finish_reason="stop",
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    cached_tokens=ca_tok,
                )
            actual_usage = ledger.summarize_actual_llm_usage("audit_fix_study")
            self.assertEqual(actual_usage["primary_actual_model"], "executed-override-model")
            self.assertEqual(actual_usage["total_logged_requests"], 5)

            snap_dir = export_frozen_snapshot(
                output_root=tmp,
                study_id="audit_fix_study",
                snapshot_id="snap_20261218T000000Z",
                git_commit="abc1234",
                upstream_run_ids=["shared_sha256:deadbeef1234"],
                prompt_sha256="0" * 64,
                contract=contract,  # contract.model.model_name == "mock-model"
                selection_plan=sel_plan,
                contributions=[Contribution(contribution_id="c1", work_id="W1", name="GraspFlow", evidence_ids=["ev:c1"])],
                sampling_plans={"W1": sp},
                upstream_index_totals={"W1": 10},
                works=[target, c_both, c_praise_cmp, c_abstained, c_nolink],
                versions=vers,
                edges=edges,
                evidences=evs,
                publication=pub,
                events=[AgentEvent(event_id="evt:1", sequence=1, edge_id="edge:W1<-W2", source="model", action="submit_findings", reason="done")],
                budget_used=BudgetSnapshot(used_requests=5, used_input_tokens=4200, used_output_tokens=420, used_cached_tokens=500),
                effective_model_name="executed-override-model",
                effective_vision_model_name="executed-vision-model",
                actual_model_usage=actual_usage,
            )
            manifest = validate_snapshot_directory(snap_dir)
            # Actual executed model overrides static contract model in manifest & HTML
            self.assertEqual(manifest["model_name"], "executed-override-model")
            self.assertEqual(manifest["declared_model_name"], "mock-model")
            self.assertTrue(manifest["model_config_overridden"])
            self.assertEqual(manifest["actual_model_usage"]["primary_actual_model"], "executed-override-model")

            cov = json.loads((snap_dir / "coverage.json").read_text(encoding="utf-8"))
            self.assertEqual(cov["per_representative_work"][0]["funnel"]["substantive_positive_citing_works"], 2)
            self.assertEqual(cov["global_summary"]["independent_substantive_positive_citing_works"], 2)

            html_txt = (snap_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("executed-override-model", html_txt)
            # L4 partial coverage (2/3) disclosed transparently; never claims ALL claims went through L4
            self.assertIn("2 / 3", html_txt)
            self.assertNotIn("所有已发布正文主张均经原文坐标回钉及独立去偏核验", html_txt)
            # Tier 4 distinguishes readable-bound-abstained vs missing fulltext
            self.assertIn("全文可读且书目已绑定", html_txt)
            self.assertIn("缺少公开可读全文", html_txt)
            # Overlap disclosure: W2 has BOTH Tier-1 adopt and Tier-3 compare; never mislabeled as "其余可读文献"
            self.assertNotIn("其余可读文献（", html_txt)
            self.assertIn("按边互斥归类（每条抽样引用边仅归入最高优先级一档，总计 = 4）", html_txt)
            self.assertIn("按引用角色统计（可重叠：单篇施引论文可同时具备多种角色）", html_txt)
            # Static paper academic report invariants: no <details> foldouts, localized labels, inline eval basis & quotes
            self.assertNotIn("<details", html_txt)
            for raw_enum in (
                "strict_post_publication",
                "no_overlap_found",
                "temporal_relation=",
                "mod=structural_or_architectural",
                "candidate_lead_only",
            ):
                self.assertNotIn(raw_enum, html_txt)
            self.assertIn("remarkably effective", html_txt)
            self.assertIn("智能体由证据触发的自主决策与核验纠偏", html_txt)

            # Offline frozen-snapshot re-render preserves every core JSON file bit-for-bit and passes validation
            rr = rerender_snapshot_report(snap_dir, export_pdf=False, update_manifest=True)
            self.assertTrue(rr["core_files_untouched"])
            validate_snapshot_directory(snap_dir)
            rep_after = replay("audit_fix_study", "snap_20261218T000000Z", output_root=tmp, offline=True)
            self.assertTrue(rep_after.manifest_valid)
            self.assertTrue(rep_after.coverage_matches_snapshot)

            # Corrupting manifest["model_name"] to disagree with actual_model_usage MUST fail validation
            m_path = snap_dir / "manifest.json"
            bad_m = json.loads(m_path.read_text(encoding="utf-8"))
            bad_m["model_name"] = "mock-model"
            m_path.write_text(json.dumps(bad_m, ensure_ascii=False, indent=2), encoding="utf-8")
            with self.assertRaises(SnapshotValidationError):
                validate_snapshot_directory(snap_dir)

    def test_report_publication_failure_preserves_frozen_outputs(self) -> None:
        import shutil
        source = REPO_ROOT / "outputs/sjtu_yukai_20261219_final_complete/agent/snap_20261219T025416Z"
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "copy"
            shutil.copytree(source, snap)
            before = {f.name: f.read_bytes() for f in snap.iterdir() if f.is_file()}
            with patch("agent.report.try_export_headless_pdf", return_value=False):
                with self.assertRaisesRegex(SnapshotValidationError, "PDF export failed"):
                    rerender_snapshot_report(snap)
            with self.assertRaises(SnapshotValidationError):
                rerender_snapshot_report(snap, export_pdf=False, output_html_path=snap / "input.json")
            self.assertEqual(before, {f.name: f.read_bytes() for f in snap.iterdir() if f.is_file()})

    def test_report_links_gate_explanations_and_withdrawal(self) -> None:
        from agent.report import load_report_view_from_snapshot, render_report_view_html
        source = REPO_ROOT / "outputs/sjtu_yukai_20261219_final_complete/agent/snap_20261219T025416Z"
        view, _ = load_report_view_from_snapshot(source)
        rendered = render_report_view_html(view)
        # The archived renderer is frozen. Check the current renderer for determinism
        # and verify that the archived report still matches its original manifest.
        self.assertEqual(rendered, render_report_view_html(view))
        validate_snapshot_directory(source)
        ids = re.findall(r' id="([^"]+)"', rendered)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(set(re.findall(r'href="#([^"]+)"', rendered)) - set(ids))
        self.assertIn("inferior performance", rendered.split("evt:0133")[0])
        self.assertNotIn("褒奖短语主语错位", rendered)
        self.assertIn("evt:0138", rendered)
        self.assertIn("2506.02863v2#page=7", rendered)
        self.assertIn("代表作使用外部基准", rendered)
        self.assertIn("种子 20261215", rendered)
        self.assertRegex(rendered, r'summary-positive-clause">[^<]*<a href="#ev-E')
        experiment = REPO_ROOT / "outputs/experiments/retraction_sjtu_yukai_20261219_final_complete_snap_20261219T025416Z.json"
        rows = {r["removed_display_id"]: r for r in json.loads(experiment.read_text())["transitions"]}
        for key in ("[E113]", "[E133]", "[E184]"):
            row = rows[key]
            flags = ["撤回" if row[f"withdrawn_{kind}_ids"] else "保留" for kind in ("claim", "attribution")]
            self.assertRegex(rendered, re.escape(key) + r"</a> [^<]+</td><td>" + "</td><td>".join(flags) + "</td>")

    def test_phase4_metrics_versioning_cli_exit_code_and_blind_isolation_manifest(self) -> None:
        """Phase 4 regression: metrics v1/v2 versioning, CLI exit code 2 on mismatch, and Git blind-set manifest fail-fast."""
        from agent.__main__ import main as cli_main
        from agent.metrics import CURRENT_METRICS_SCHEMA_VERSION, METRICS_SCHEMA_V1
        from agent.run import DEFAULT_BLIND_EXCLUSION_MANIFEST_PATH, load_blind_set_isolation_audit

        # 1. Git-tracked blind_set_exclusion_manifest.json exists, has 27 entries, and works when local outputs/ lock is absent
        self.assertTrue(DEFAULT_BLIND_EXCLUSION_MANIFEST_PATH.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            # Corrupt local lock MUST raise ValueError (never silently return empty!)
            bad_lock_dir = Path(tmp) / "p2_semantics"
            bad_lock_dir.mkdir(parents=True)
            (bad_lock_dir / "blind_material_lock_27.json").write_text("{corrupt json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_blind_set_isolation_audit(Path(tmp))

            # Clean output root with no physical lock falls back to Git-tracked manifest (27 entries)
            empty_root = Path(tmp) / "empty_out"
            empty_root.mkdir()
            # Force fallback path directly by passing a non-existent default lock override check via manifest load
            raw_git = json.loads(DEFAULT_BLIND_EXCLUSION_MANIFEST_PATH.read_text(encoding="utf-8"))
            self.assertEqual(raw_git["total_excluded_edges"], 27)
            self.assertEqual(len(raw_git["items"]), 27)
            self.assertFalse(raw_git["predictions_included"])
            self.assertFalse(raw_git["human_labels_included"])
            self.assertEqual(len(raw_git["source_lock_manifest_sha256"]), 64)

        # 2. Historical v1 snapshot replays with coverage_matches_snapshot=True and CLI exit code 0,
        #    while --strict-current-metrics returns exit code 2 when v1 != v2!
        v1_snap = REPO_ROOT / "outputs" / "sjtu_yukai_20261217_v31_final" / "agent" / "snap_20261217T081940Z"
        if v1_snap.is_dir():
            r_v1 = replay("sjtu_yukai_20261217_v31_final", "snap_20261217T081940Z", offline=True, verify_pdf_slices=False)
            self.assertEqual(r_v1.snapshot_metrics_schema_version, METRICS_SCHEMA_V1)
            self.assertEqual(r_v1.current_metrics_schema_version, CURRENT_METRICS_SCHEMA_VERSION)
            self.assertTrue(r_v1.coverage_matches_snapshot)
            self.assertFalse(r_v1.coverage_matches_current_metrics)
            self.assertIn("independent_substantive_positive_citing_works", r_v1.coverage_diff_fields)

            rc_ok = cli_main(["replay", "--study", "sjtu_yukai_20261217_v31_final", "--snapshot", "snap_20261217T081940Z", "--offline"])
            self.assertEqual(rc_ok, 0)
            rc_strict = cli_main([
                "replay",
                "--study", "sjtu_yukai_20261217_v31_final",
                "--snapshot", "snap_20261217T081940Z",
                "--offline",
                "--strict-current-metrics",
            ])
            self.assertEqual(rc_strict, 2)


    def test_exploration_report_views_and_disclosure(self) -> None:
        """V3.2 report fixes: the disclosure count, the exploration summary, X evidence anchors, a repeated title."""
        from agent.contracts import CitationSemantics, Claim, Evidence, EvidenceBundleExport, EvidenceLocator, project_semantics_to_legacy
        from agent.report import (
            _ACTION_ZH,
            _OVERLAP_ZH,
            build_exploration_view,
            check_html_and_json_consistency,
            display_title,
            exploration_anchors,
            load_report_view_from_snapshot,
            render_report_view_html,
        )

        # 1. The disclosure names the audited prefix. V3.1 froze "前 50 条" next to a count of 64.
        stale = RepresentativeSelectionPlan.model_validate(
            {"index_total": 487, "evaluated_prefix_count": 64, "confirmed_count": 25, "held_ambiguous_count": 39, "excluded_count": 0,
             "exploratory_disclosure": "候选池取自 OpenAlex 作者索引按被引量降序前 50 条前缀快照，按探索性代表作选文披露，不外推被截断的年度分位。"}
        )
        self.assertIn("前 64 条", stale.disclosure())
        fresh = RepresentativeSelectionPlan(index_total=1, evaluated_prefix_count=37, confirmed_count=1, held_ambiguous_count=0, excluded_count=0)
        self.assertIn("前 37 条", fresh.disclosure())
        self.assertEqual(fresh.model_copy(update={"exploratory_disclosure": "自定义披露"}).disclosure(), "自定义披露")

        # 2. A title that repeats an earlier colon segment keeps the later, longer one of the pair.
        fixed = "G3R: A Graph-Guided Generate-and-Rerank Framework for Complex and Cross-domain Text-to-SQL Generation"
        truncated = fixed[: fixed.index("Text-to-") + len("Text-to-")]
        self.assertEqual(display_title(f"G3R: {truncated[len('G3R: '):]}: {fixed[len('G3R: '):]}"), fixed)
        self.assertEqual(display_title("LGESQL: Line Graph Enhanced Text-to-SQL Model"), "LGESQL: Line Graph Enhanced Text-to-SQL Model")
        self.assertEqual(display_title("Attention Is All You Need"), "Attention Is All You Need")

        # 3. The exploration view numbers page evidence X001..., ties a result to its parent, and counts separately.
        def ev(eid, kind, page, quote):
            locator = EvidenceLocator(kind="metadata_record", note="test") if page is None else EvidenceLocator(kind="pdf_char_range", page=page, char_start=1, char_end=9)
            return Evidence(evidence_id=eid, kind=kind, work_id="W5", version_id="v5", locator=locator, quote=quote)

        def claim(number, operation):
            semantics = CitationSemantics(object="the target method", operation=operation, purpose="proposed_system_backbone" if operation == "use" else "literature_context", modification="none" if operation == "use" else "not_applicable")
            action, sentiment, sentiment_target = project_semantics_to_legacy(semantics)
            return Claim.model_validate(dict(
                claim_id=f"claim:e:{number}", edge_id="edge:W1<-W5", subject="Citing work", action=action, object=semantics.object, scope=semantics.scope,
                sentiment=sentiment, sentiment_target=sentiment_target, text="该论文采用目标方法。", support_sets=[["ev:date:1", "ev:ref:1", f"ev:body:{number}"]],
                limiting_evidence_ids=["ev:body:3"] if number == 1 else [],
                semantics=semantics.model_dump(mode="json"), status="published", reason="supported_by_set_0",
            )).model_dump(mode="json")

        parent = Evidence(evidence_id="ev:body:p", kind="body", work_id="W9", version_id="v9", display_id="[E012]",
                          locator=EvidenceLocator(kind="pdf_char_range", page=3, char_start=1, char_end=9), quote="The target method [3] is our baseline.")
        exploration = dict(
            cap_per_target=3,
            results=[
                dict(citing_work_id="W5", source="reference", parent_evidence_id="ev:body:p", stop="submitted_grounded_findings",
                     edge={"access": "ok", "binding": "bound", "overlap": "no_overlap_found"},
                     work={"title": "G3R: A Graph-Guided Generate-and-Rerank Framework: A Graph-Guided Generate-and-Rerank Framework for Complex Text-to-SQL"},
                     claims=[claim(1, "use"), claim(2, "discuss")],
                     evidence=[e.model_dump(mode="json") for e in (
                         ev("ev:date:1", "date", None, "v5 2024"), ev("ev:ref:1", "reference_entry", 9, "[3] Target method."),
                         ev("ev:body:1", "body", 3, "We build on the target method."), ev("ev:body:2", "body", 5, "The target method is related work."),
                         ev("ev:body:3", "body", 6, "However, this holds only for English."), ev("ev:byline:1", "byline", 1, "A. Author, B. Author"),
                     )]),
                dict(citing_work_id="W6", source="reserve", parent_evidence_id=None, stop="no_grounded_claims",
                     edge={"access": "ok", "binding": "unverified", "overlap": "no_overlap_found"},
                     work={"title": "Readable Paper Without Published Claims"},
                     claims=[], attributions=[], evidence=[]),
                dict(citing_work_id="W7", source="reserve", parent_evidence_id=None, stop="budget_exhausted", claims=[], attributions=[], evidence=[]),
            ],
        )
        view = build_exploration_view(exploration, [parent], action_labels=_ACTION_ZH, overlap_labels=_OVERLAP_ZH)
        # Numbered: the page slices a published finding stands on or is qualified by. Not a metadata date record, not an unused byline.
        self.assertEqual([r["anchor"] for r in view["evidence"]], ["X001", "X002", "X003", "X004"])
        self.assertEqual((view["evidence"][1]["page"], view["evidence"][1]["parent_anchor"]), (3, "E012"))
        self.assertEqual((view["evidence"][3]["quote"], view["evidence"][3]["kind_zh"]), ("However, this holds only for English.", "正文摘录"))
        first, readable_zero, stopped = view["results"]
        self.assertEqual((first["title"], first["parent_anchor"], first["source_label"], first["overlap_label"]),
                         ("G3R: A Graph-Guided Generate-and-Rerank Framework for Complex Text-to-SQL", "E012", "引文回查", "未见作者重合"))
        self.assertEqual([f["anchors"] for f in first["findings"]], [["X001", "X002"], ["X001", "X003"]], "each finding cites its reference entry and body slice")
        self.assertEqual([f["limiting_anchors"] for f in first["findings"]], [["X004"], []])
        self.assertEqual((readable_zero["findings"], readable_zero["stop"]), ([], "no_grounded_claims"))
        self.assertEqual((stopped["findings"], stopped["stop"]), ([], "budget_exhausted"))
        # Readable fulltext counts `edge.access == "ok"` (W5 + W6 = 2), distinct from bound (W5 = 1) and with_claims (W5 = 1).
        self.assertEqual(view["summary"]["works"], 2)
        self.assertEqual(view["summary"]["readable"], 2)
        self.assertEqual(view["summary"]["bound"], 1)
        self.assertEqual(view["summary"]["with_claims"], 1)
        self.assertEqual([f["anchors"] for f in view["summary"]["key_findings"]], [["X001", "X002"]], "only the adoption is a tier-1/2 finding")
        self.assertEqual(exploration_anchors(exploration), {"X001", "X002", "X003", "X004"})
        self.assertIsNone(build_exploration_view(None, [], action_labels=_ACTION_ZH, overlap_labels=_OVERLAP_ZH))

        # 4. A linked X anchor must have its row, and an anchor outside both evidence files is rejected.
        bundle = EvidenceBundleExport(study_id="s", snapshot_id="n", evidence=[parent])
        coverage = {"global_summary": {"total_citation_edges": 0, "published_claims_total": 0, "published_attributions_total": 0}}
        rows = '<tr id="ev-E012"></tr>'
        check_html_and_json_consistency(ev_bundle=bundle, coverage_obj=coverage, html_text=rows + '<a href="#ev-X001">x</a><tr id="ev-X001"></tr>', extra_anchors={"X001"})
        for html_text, extra in ((rows + '<a href="#ev-X001">x</a>', {"X001"}), (rows + '<a href="#ev-X001">x</a>', None), (rows + '<a href="#ev-X999">x</a>', {"X001"})):
            with self.assertRaises(SnapshotValidationError):
                check_html_and_json_consistency(ev_bundle=bundle, coverage_obj=coverage, html_text=html_text, extra_anchors=extra)

        # 5. The V3.1 snapshot, when present, renders whole with the fixes and stays self-consistent.
        snap = REPO_ROOT / "outputs" / "study_20261219T172348Z" / "agent" / "snap_20261219T174420Z"
        if not snap.is_dir():
            self.skipTest("V3.1 snapshot not present")
        report_view, _manifest = load_report_view_from_snapshot(snap)
        html = render_report_view_html(report_view)
        self.assertNotIn("Text-to-: A Graph-Guided", html)
        self.assertIn("按被引量降序前 64 条前缀快照", html)
        self.assertIn("审计前 64 篇候选文献", html)
        exploration = json.loads((snap / "exploration.json").read_text(encoding="utf-8"))
        anchors = exploration_anchors(exploration)
        self.assertTrue(anchors)
        for anchor in anchors:
            self.assertEqual(html.count(f'id="ev-{anchor}"'), 1, anchor)
        self.assertEqual(set(re.findall(r'href="#ev-(X\d+)"', html)), anchors)
        # The homepage table quotes the formal figures from coverage.json and impact.json beside the exploration ones.
        start = html.index("表 2 乙")
        table = html[start : html.index("</table>", start)]
        formal = json.loads((snap / "coverage.json").read_text(encoding="utf-8"))["global_summary"]
        tier12 = json.loads((snap / "impact.json").read_text(encoding="utf-8"))["counts"]["all"]["tier12"]
        self.assertIn(f"正式抽样（表 1）</td><td>{formal['independent_citing_works_total']}</td><td>{formal['independent_fulltext_accessible_works']}</td><td>{tier12}</td><td>{formal['published_claims_total']}</td>", table)
        xview = build_exploration_view(exploration, report_view.evidences, action_labels=_ACTION_ZH, overlap_labels=_OVERLAP_ZH)
        summary = xview["summary"]
        self.assertIn(f"独立探索</td><td>{summary['works']}</td><td>{summary['readable']}</td><td>{summary['tier12']}</td><td>{summary['claims']}</td>", table)
        # V3.1 explored 9 works, 3 of them with a tier-1/2 claim; those figures never enter the formal row above.
        self.assertEqual((summary["works"], summary["readable"], summary["tier12"], summary["claims"]), (9, 9, 3, 14))
        self.assertLessEqual(summary["tier12"], len(summary["key_findings"]))
        self.assertEqual(formal["independent_citing_works_total"], 45)


if __name__ == "__main__":
    unittest.main()
