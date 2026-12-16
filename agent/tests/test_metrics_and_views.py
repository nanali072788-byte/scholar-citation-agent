"""T1 Unit & Historical Regression Tests for Unified `EdgeFactRow`, Stratified Metrics, & Views.

Verifies:
1. Zero circular dependency between `publication.py`, `metrics.py`, and `report.py`.
2. Multi-claim / multi-location / multi-purpose edge projection & deduplicated citing-work vs
   citation-edge accounting (`1` paper citing `2` representative works = `2` edges, `1` work).
3. Exact historical frozen snapshot metrics on `sjtu_yukai_20261215 / snap_20261215T160540Z`
   (scoped strictly to the frozen historical archive):
   - 41 total edges
   - 31 `strict_post_publication` AND `no_overlap_found` edges
   - 3 substantive usage or resource-reuse works (`W4412944803`, `W4414973390`, `W7117158752`)
   - 2 of those 3 are `strict_post_publication`
   - 0 of those 2 have verified notable coauthor participation
   - Honest 6-category event breakdown (`0` model exploration, `27` model submissions,
     `9` model semantic reviews, `31` rule actions, `0` external fetches, `14` failures/stops).
4. Three-way retraction linkage on `[E024]` (`W4412945617<-W4412944803` QualiSpeech):
   retracting body evidence vs byline evidence vs honor evidence updates `PublicationResult`,
   `StudyFactTable`, `coverage.json`, and rendered `report.html` identically from a single source.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest

from backend.storage import ROOT, RUNS

from agent.metrics import (
    build_study_fact_table,
    compute_supplement_diagnostic,
    summarize_agent_events,
)
from agent.publication import PublicationPolicy, evaluate
from agent.report import compute_coverage_summary, render_chinese_html_report
from agent.schemas import (
    AgentEvent,
    CitationEdge,
    Claim,
    Contribution,
    DateRange,
    Evidence,
    EvidenceBundleExport,
    EvidenceLocator,
    PersonAttribution,
    StudyInputContract,
    Work,
    WorkVersion,
)
from agent.selection import (
    RepresentativeSelectionPlan,
    TargetCitationSamplingPlan,
)
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()

HIST_STUDY_ID = "sjtu_yukai_20261215"
HIST_SNAPSHOT_ID = "snap_20261215T160540Z"


class UnifiedFactModelAndViewTests(unittest.TestCase):
    def test_module_dependency_dag_has_no_circular_imports(self) -> None:
        agent_dir = ROOT / "agent"
        pub_tree = ast.parse((agent_dir / "publication.py").read_text(encoding="utf-8"))
        metrics_tree = ast.parse((agent_dir / "metrics.py").read_text(encoding="utf-8"))

        def _imported_modules(tree: ast.AST) -> set[str]:
            mods: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    mods.add(node.module)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        mods.add(alias.name)
            return mods

        pub_imports = _imported_modules(pub_tree)
        self.assertNotIn("metrics", pub_imports)
        self.assertNotIn("report", pub_imports)

        metrics_imports = _imported_modules(metrics_tree)
        self.assertNotIn("report", metrics_imports)
        self.assertNotIn("run", metrics_imports)
        self.assertNotIn("review", metrics_imports)

    def test_multi_claim_multi_location_and_deduplicated_citing_work_accounting(
        self,
    ) -> None:
        t1 = Work(work_id="W100", title="Target One", authors=["Kai Yu"], year=2021, role="target")
        t2 = Work(work_id="W200", title="Target Two", authors=["Kai Yu"], year=2022, role="target")
        c1 = Work(
            work_id="W900",
            title="Citing Paper Citing Both Targets Across Multiple Sections",
            authors=["Alice Smith", "Famous Fellow"],
            year=2025,
            role="citing",
        )
        v900 = WorkVersion(
            version_id="arXiv:2501.00001v1",
            work_id="W900",
            version_label="v1",
            publication_stage="preprint",
            date_range=DateRange(date_from="2025-01-10", date_to="2025-01-10", date_basis="exact_day"),
            snapshot_ref="snapdoc:W900:v1",
        )

        e1 = CitationEdge(
            edge_id="edge:W100<-W900",
            target_work_id="W100",
            citing_work_id="W900",
            version_ids=["arXiv:2501.00001v1"],
            access="ok",
            binding="bound",
            chronology="strict_post_publication",
            overlap="no_overlap_found",
            review_status="completed",
        )
        e2 = CitationEdge(
            edge_id="edge:W200<-W900",
            target_work_id="W200",
            citing_work_id="W900",
            version_ids=["arXiv:2501.00001v1"],
            access="ok",
            binding="bound",
            chronology="strict_post_publication",
            overlap="no_overlap_found",
            review_status="completed",
        )

        sha = "a" * 64
        evs = [
            Evidence(
                evidence_id="ev:contrib:t1",
                kind="work_contribution",
                work_id="W100",
                version_id="ver:W100",
                locator=EvidenceLocator(kind="metadata_record", note="Target One contrib"),
                quote="Target One encoder module",
            ),
            Evidence(
                evidence_id="ev:contrib:t2",
                kind="work_contribution",
                work_id="W200",
                version_id="ver:W200",
                locator=EvidenceLocator(kind="metadata_record", note="Target Two contrib"),
                quote="Target Two baseline framework",
            ),
            Evidence(
                evidence_id="ev:ref:1",
                kind="reference_entry",
                work_id="W900",
                version_id="arXiv:2501.00001v1",
                locator=EvidenceLocator(
                    kind="pdf_char_range",
                    page=10,
                    section="References",
                    char_start=0,
                    char_end=25,
                    page_text_sha256=sha,
                ),
                quote="[1] Yu et al. Target One.",
                content_sha256=sha,
            ),
            Evidence(
                evidence_id="ev:body:p3",
                kind="body",
                work_id="W900",
                version_id="arXiv:2501.00001v1",
                locator=EvidenceLocator(
                    kind="pdf_char_range",
                    page=3,
                    section="3 Methodology",
                    sentence_ids=["S_p3_004"],
                    char_start=10,
                    char_end=65,
                    page_text_sha256=sha,
                ),
                quote="We adopt Target One's encoder module in our pipeline [1].",
                content_sha256=sha,
            ),
            Evidence(
                evidence_id="ev:body:p7",
                kind="body",
                work_id="W900",
                version_id="arXiv:2501.00001v1",
                locator=EvidenceLocator(
                    kind="pdf_char_range",
                    page=7,
                    section="5 Experiments",
                    sentence_ids=["S_p7_012"],
                    char_start=20,
                    char_end=95,
                    page_text_sha256=sha,
                ),
                quote="Target One [1] achieves strong robustness on noisy speech, though slower.",
                content_sha256=sha,
            ),
            Evidence(
                evidence_id="ev:ref:2",
                kind="reference_entry",
                work_id="W900",
                version_id="arXiv:2501.00001v1",
                locator=EvidenceLocator(
                    kind="pdf_char_range",
                    page=10,
                    section="References",
                    char_start=26,
                    char_end=51,
                    page_text_sha256=sha,
                ),
                quote="[2] Yu et al. Target Two.",
                content_sha256=sha,
            ),
            Evidence(
                evidence_id="ev:body:t2",
                kind="body",
                work_id="W900",
                version_id="arXiv:2501.00001v1",
                locator=EvidenceLocator(
                    kind="pdf_char_range",
                    page=6,
                    section="4 Baselines",
                    sentence_ids=["S_p6_002"],
                    char_start=0,
                    char_end=52,
                    page_text_sha256=sha,
                ),
                quote="We compare against Target Two [2] as a baseline.",
                content_sha256=sha,
            ),
            Evidence(
                evidence_id="ev:byline:900",
                kind="byline",
                work_id="W900",
                version_id="arXiv:2501.00001v1",
                locator=EvidenceLocator(
                    kind="pdf_char_range",
                    page=1,
                    section="Byline",
                    char_start=0,
                    char_end=26,
                    page_text_sha256=sha,
                ),
                quote="Alice Smith, Famous Fellow",
                content_sha256=sha,
            ),
            Evidence(
                evidence_id="ev:honor:ff",
                kind="honor",
                locator=EvidenceLocator(kind="web_snapshot", note="ACL Fellows"),
                quote="Famous Fellow — ACL Fellow (2020)",
            ),
        ]

        claims = [
            Claim(
                claim_id="cl:e1:adopt",
                edge_id="edge:W100<-W900",
                subject="W900",
                action="adopt",
                object="Target One encoder",
                scope="3 Methodology",
                sentiment="descriptive",
                text="W900 在方法部分采用 Target One 编码器。",
                support_sets=[["ev:contrib:t1", "ev:ref:1", "ev:body:p3"]],
            ),
            Claim(
                claim_id="cl:e1:eval",
                edge_id="edge:W100<-W900",
                subject="W900",
                action="evaluate",
                object="Target One robustness",
                scope="5 Experiments",
                sentiment="positive",
                sentiment_target="Target One robustness",
                text="W900 在实验分析中肯定 Target One 在噪声语音上的鲁棒性，同时指出推理较慢。",
                support_sets=[["ev:contrib:t1", "ev:ref:1", "ev:body:p7"]],
                limiting_evidence_ids=["ev:body:p7"],
            ),
            Claim(
                claim_id="cl:e2:compare",
                edge_id="edge:W200<-W900",
                subject="W900",
                action="compare",
                object="Target Two",
                scope="4 Baselines",
                sentiment="neutral",
                text="W900 将 Target Two 列为对比基线。",
                support_sets=[["ev:contrib:t2", "ev:ref:2", "ev:body:t2"]],
            ),
        ]
        attrs = [
            PersonAttribution(
                attribution_id="attr:e1:ff",
                edge_id="edge:W100<-W900",
                person_id="person:famous_fellow",
                person_name="Famous Fellow",
                version_id="arXiv:2501.00001v1",
                role="coauthor",
                honor="ACL Fellow",
                awarded_at="2020",
                temporal_relation="prior_or_concurrent",
                text="共同作者 Famous Fellow（ACL Fellow，2020）",
                support_sets=[["ev:byline:900", "ev:honor:ff"]],
            )
        ]

        pub = evaluate(
            claims,
            evs,
            PublicationPolicy(require_l4_for_strong_claims=False),
            attributions=attrs,
            edges=[e1, e2],
            versions=[v900],
        )
        ft = build_study_fact_table(
            study_id="unit_s",
            snapshot_id="unit_snap",
            selected_target_ids=["W100", "W200"],
            works=[t1, t2, c1],
            versions=[v900],
            edges=[e1, e2],
            evidences=evs,
            publication=pub,
        )

        # 2 citation edges, 1 deduplicated citing work!
        self.assertEqual(ft.global_stratified.total_citation_edges, 2)
        self.assertEqual(ft.global_stratified.deduplicated_citing_works, 1)
        self.assertEqual(ft.global_stratified.substantive_usage_works, 1)
        self.assertEqual(ft.global_stratified.explicit_positive_evaluation_works, 1)
        self.assertEqual(ft.global_stratified.baseline_comparison_works, 1)
        self.assertEqual(ft.global_stratified.critique_or_limitation_works, 1)

        row1 = ft.row_by_edge_id()["edge:W100<-W900"]
        self.assertEqual(row1.citation_actions, ["adopt", "evaluate"])
        self.assertEqual(row1.sentiments, ["descriptive", "positive"])
        self.assertEqual(row1.sentiment_targets, ["Target One robustness"])
        self.assertEqual(len(row1.claim_locations), 2)
        self.assertEqual(row1.claim_locations[0].pages, [3])
        self.assertEqual(row1.claim_locations[1].pages, [7])
        self.assertTrue(row1.has_substantive_usage)
        self.assertTrue(row1.has_explicit_positive_evaluation)
        self.assertTrue(row1.has_critique_or_limitation)
        self.assertTrue(row1.has_verified_notable_coauthor)
        self.assertEqual(row1.version_identity.snapshot_ref, "snapdoc:W900:v1")

        # Supplement diagnostic recognizes substantive findings properly
        diag = compute_supplement_diagnostic("W100", ft.rows)
        self.assertEqual(diag.substantive_finding_edges_count, 1)
        self.assertEqual(diag.critique_or_negative_edges_count, 1)

    def test_six_category_event_breakdown_accounting(self) -> None:
        evs = [
            AgentEvent(event_id="e1", sequence=1, source="rule", action="freeze_representative_selection", reason="freeze"),
            AgentEvent(event_id="e2", sequence=2, source="rule", action="acquire_pdf_fulltext", reason="fetch pdf"),
            AgentEvent(event_id="e3", sequence=3, source="model", action="search_document", reason="search alias"),
            AgentEvent(event_id="e4", sequence=4, source="model", action="read_passages", reason="read method"),
            AgentEvent(event_id="e5", sequence=5, source="model", action="submit", reason="submit claims", stop_reason="completed"),
            AgentEvent(event_id="e6", sequence=6, source="model", action="l4_falsification:r1", reason="verify claim"),
            AgentEvent(event_id="e7", sequence=7, source="rule", action="halt_missing_readable_fulltext", reason="no link", stop_reason="no_link"),
        ]
        bk = summarize_agent_events(evs)
        self.assertEqual(bk.total_events, 7)
        self.assertEqual(bk.model_exploration_actions, 2)
        self.assertEqual(bk.model_submissions, 1)
        self.assertEqual(bk.model_semantic_reviews, 1)
        self.assertEqual(bk.external_material_fetches, 1)
        self.assertEqual(bk.failures_and_stops, 1)
        self.assertEqual(bk.rule_actions, 1)
        self.assertEqual(bk.terminal_stop_events, 2)
        self.assertEqual(
            bk.model_exploration_actions
            + bk.model_submissions
            + bk.model_semantic_reviews
            + bk.rule_actions
            + bk.external_material_fetches
            + bk.failures_and_stops,
            bk.total_events,
        )

    def test_frozen_historical_snapshot_metrics_and_e024_three_way_retraction_linkage(
        self,
    ) -> None:
        """Frozen baseline verification on `sjtu_yukai_20261215 / snap_20261215T160540Z`."""
        snap_dir = RUNS / HIST_STUDY_ID / "agent" / HIST_SNAPSHOT_ID
        if not snap_dir.is_dir():
            self.fail(f"Historical snapshot missing: {snap_dir}")

        inp_raw = json.loads((snap_dir / "input.json").read_text(encoding="utf-8"))
        sel_raw = json.loads((snap_dir / "selection.json").read_text(encoding="utf-8"))
        ev_raw = json.loads((snap_dir / "evidence.json").read_text(encoding="utf-8"))
        events_raw = json.loads((snap_dir / "events.json").read_text(encoding="utf-8"))
        cov_raw = json.loads((snap_dir / "coverage.json").read_text(encoding="utf-8"))

        contract = StudyInputContract.model_validate(inp_raw["contract"])
        selection_plan = RepresentativeSelectionPlan.model_validate(
            sel_raw["selection_plan"]
        )
        contributions = [
            Contribution.model_validate(c) for c in (sel_raw.get("contributions") or [])
        ]
        sampling_plans = {
            tid: TargetCitationSamplingPlan.model_validate(sp)
            for tid, sp in (sel_raw.get("sampling_plans") or {}).items()
        }
        upstream_totals = {
            r["target_work_id"]: r["funnel"]["upstream_index_total"]
            for r in cov_raw["per_representative_work"]
        }
        bundle = EvidenceBundleExport.model_validate(ev_raw)
        events = [AgentEvent.model_validate(e) for e in events_raw["events"]]
        works_map = {w.work_id: w for w in bundle.works}

        def _evaluate_and_render(exclude_eids: set[str] = frozenset()):
            pub = evaluate(
                bundle.claims,
                bundle.evidence,
                PublicationPolicy(require_l4_for_strong_claims=True),
                attributions=bundle.attributions,
                report_items=bundle.report_items,
                edges=bundle.edges,
                versions=bundle.versions,
                removed_evidence_ids=exclude_eids,
            )
            ft = build_study_fact_table(
                study_id=HIST_STUDY_ID,
                snapshot_id=HIST_SNAPSHOT_ID,
                selected_target_ids=selection_plan.selected_work_ids,
                works=works_map,
                versions=bundle.versions,
                edges=bundle.edges,
                evidences=bundle.evidence,
                publication=pub,
                events=events,
            )
            cov = compute_coverage_summary(
                study_id=HIST_STUDY_ID,
                snapshot_id=HIST_SNAPSHOT_ID,
                selected_target_ids=selection_plan.selected_work_ids,
                works_map=works_map,
                sampling_plans=sampling_plans,
                upstream_index_totals=upstream_totals,
                edges=bundle.edges,
                publication=pub,
                versions=bundle.versions,
                evidences=bundle.evidence,
                events=events,
                fact_table=ft,
                include_extended_metrics=True,
            )
            html_out = render_chinese_html_report(
                study_id=HIST_STUDY_ID,
                snapshot_id=HIST_SNAPSHOT_ID,
                contract=contract,
                selection_plan=selection_plan,
                contributions=contributions,
                coverage=cov,
                works=bundle.works,
                versions=bundle.versions,
                edges=bundle.edges,
                evidences=bundle.evidence,
                publication=pub,
                events=events,
                fact_table=ft,
            )
            return pub, ft, cov, html_out

        # --- Baseline check (0 retractions) ---
        pub0, ft0, cov0, html0 = _evaluate_and_render()
        gs0 = ft0.global_stratified
        self.assertEqual(gs0.total_citation_edges, 41)
        self.assertEqual(gs0.strict_post_pub_and_no_overlap_edges, 31)
        self.assertEqual(gs0.substantive_usage_works, 2)
        self.assertEqual(gs0.resource_reuse_works, 1)
        self.assertEqual(gs0.substantive_usage_or_reuse_works, 3)
        self.assertEqual(gs0.strict_post_pub_substantive_usage_or_reuse_works, 2)
        self.assertEqual(
            gs0.strict_post_pub_substantive_usage_or_reuse_with_verified_honor_works,
            0,
        )
        self.assertEqual(gs0.notable_coauthor_with_substantive_positive_works, 1)

        # Event breakdown on historical snapshot
        eb0 = ft0.event_breakdown
        self.assertEqual(eb0.total_events, 81)
        self.assertEqual(eb0.model_exploration_actions, 0)
        self.assertEqual(eb0.model_submissions, 27)
        self.assertEqual(eb0.model_semantic_reviews, 9)
        self.assertEqual(eb0.rule_actions, 31)
        self.assertEqual(eb0.external_material_fetches, 0)
        self.assertEqual(eb0.failures_and_stops, 14)

        self.assertIn("模型调查动作 <strong>0</strong> 条", html0)
        self.assertIn("模型提交 <strong>27</strong> 条", html0)
        self.assertIn("模型语义复核 <strong>9</strong> 条", html0)
        self.assertIn("严格晚于正式发表 <strong>36</strong> 条（其中未发现作者重叠 <strong>31</strong> 条）", html0)

        # Locate the three E024 / W4412944803 evidence IDs
        e024_body_id = "ev:body:edge:W4412945617<-W4412944803:1"
        e024_byline_id = "ev:byline:edge:W4412945617<-W4412944803:7"
        e024_honor_id = "ev:honor:edge:W4412945617<-W4412944803:person:junichi_yamagishi"
        e024_edge_id = "edge:W4412945617<-W4412944803"

        # Verify `[E024]` really is `e024_body_id` in the frozen historical snapshot
        ev_by_id = {e.evidence_id: e for e in bundle.evidence}
        self.assertEqual(ev_by_id[e024_body_id].display_id, "[E024]")

        # --- Retraction 1: Retract `[E024]` body evidence ---
        pub_b, ft_b, cov_b, html_b = _evaluate_and_render({e024_body_id})
        row_b = ft_b.row_by_edge_id()[e024_edge_id]
        self.assertEqual(len(pub_b.published_claim_ids), 33)
        self.assertEqual(len(pub_b.published_attribution_ids), 13)  # Honor/byline still valid!
        self.assertFalse(row_b.publication_eligibility.has_published_claims)
        self.assertTrue(row_b.has_verified_notable_coauthor)
        self.assertFalse(row_b.publication_eligibility.is_notable_scholar_positive)
        self.assertEqual(ft_b.global_stratified.substantive_usage_or_reuse_works, 2)
        self.assertEqual(ft_b.global_stratified.resource_reuse_works, 0)
        self.assertEqual(
            cov_b["global_summary"]["independent_substantive_positive_citing_works"],
            2,
        )
        self.assertEqual(
            cov_b["global_summary"]["independent_notable_scholar_positive_citing_works"],
            0,
        )
        self.assertIn("实质正向独立施引作 <strong>2</strong> 篇", html_b)
        self.assertIn("知名学者参与的实质正向独立施引作 <strong>0</strong> 篇", html_b)
        self.assertIn("缺正文支持不计入正向引用", html_b)

        # --- Retraction 2: Retract `W4412944803` byline evidence ---
        pub_by, ft_by, cov_by, html_by = _evaluate_and_render({e024_byline_id})
        row_by = ft_by.row_by_edge_id()[e024_edge_id]
        self.assertEqual(len(pub_by.published_claim_ids), 34)  # Content claim still valid!
        self.assertEqual(len(pub_by.published_attribution_ids), 12)
        self.assertTrue(row_by.has_resource_reuse)
        self.assertFalse(row_by.has_verified_notable_coauthor)
        self.assertFalse(row_by.publication_eligibility.is_notable_scholar_positive)
        self.assertEqual(ft_by.global_stratified.substantive_usage_or_reuse_works, 3)
        self.assertEqual(
            cov_by["global_summary"]["independent_substantive_positive_citing_works"],
            3,
        )
        self.assertEqual(
            cov_by["global_summary"]["independent_notable_scholar_positive_citing_works"],
            0,
        )
        self.assertIn("实质正向独立施引作 <strong>3</strong> 篇", html_by)
        self.assertIn("知名学者参与的实质正向独立施引作 <strong>0</strong> 篇", html_by)
        # W4412944803 content claim remains rendered under Section 2 ("其他已核验评价...")
        sec1_by = html_by.split("<h4>1. 知名学者参与的实质正向引用</h4>", 1)[1].split(
            "<h4>2. 其他已核验评价", 1
        )[0]
        sec2_by = html_by.split("<h4>2. 其他已核验评价", 1)[1].split(
            "<h4>3. 缺文、过滤与未决记录", 1
        )[0]
        self.assertNotIn("W4412944803", sec1_by)
        self.assertIn("W4412944803", sec2_by)

        # --- Retraction 3: Retract `W4412944803` honor evidence ---
        pub_h, ft_h, cov_h, html_h = _evaluate_and_render({e024_honor_id})
        row_h = ft_h.row_by_edge_id()[e024_edge_id]
        self.assertEqual(len(pub_h.published_claim_ids), 34)
        self.assertEqual(len(pub_h.published_attribution_ids), 12)
        self.assertTrue(row_h.has_resource_reuse)
        self.assertFalse(row_h.has_verified_notable_coauthor)
        self.assertEqual(
            cov_h["global_summary"]["independent_notable_scholar_positive_citing_works"],
            0,
        )
        sec1_h = html_h.split("<h4>1. 知名学者参与的实质正向引用</h4>", 1)[1].split(
            "<h4>2. 其他已核验评价", 1
        )[0]
        sec2_h = html_h.split("<h4>2. 其他已核验评价", 1)[1].split(
            "<h4>3. 缺文、过滤与未决记录", 1
        )[0]
        self.assertNotIn("W4412944803", sec1_h)
        self.assertIn("W4412944803", sec2_h)


if __name__ == "__main__":
    unittest.main()
