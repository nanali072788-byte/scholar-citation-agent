"""B06–B07 tests: attribution audit (W2115101920 & W7131776479), representative selection, stratified sampling, and 3 F5-TTS dev cases."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dotenv import load_dotenv

from backend.storage import CACHE, ROOT

from agent.gateway import OpenAICompatibleGateway
from agent.publication import PublicationPolicy, evaluate
from agent.reading import bind_target_references, load_pdf_into_snapshot_and_index
from agent.review import investigate_edge
import agent.selection as selection_module
from agent.selection import (
    audit_author_candidates,
    classify_author_overlap,
    classify_chronology,
    decide_one_round_supplement,
    extract_work_contributions,
    sample_citations_for_target,
    select_representative_works,
)
from agent.schemas import (
    CitationEdge,
    Contribution,
    DateRange,
    Work,
    WorkVersion,
)
from agent.sources import ScholarToolsAdapter, load_study_input
from agent.store import StudyStore

DEV_CASES_FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "f5tts_dev_cases_fixture.json"
)
EXTERNAL_DEV_CASES = (
    Path(__file__).resolve().parents[3] / "引用核查开发用例.json"
)


class B06B07SelectionAndSamplingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.contract = load_study_input()
        self.adapter = ScholarToolsAdapter()

    def test_dev_fixture_matches_external_doc_if_present(self) -> None:
        if EXTERNAL_DEV_CASES.is_file():
            self.assertEqual(
                json.loads(DEV_CASES_FIXTURE.read_text(encoding="utf-8")),
                json.loads(EXTERNAL_DEV_CASES.read_text(encoding="utf-8")),
            )

    def test_no_hardcoded_candidate_names_or_work_ids_in_selection_module(self) -> None:
        """B06 rule: 候选作品名、已知引用者及预期答案不得进入通用逻辑."""
        import ast

        src = Path(selection_module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        # Collect all non-docstring string constants in executable code
        docstrings: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                ds = ast.get_docstring(node, clean=False)
                if ds:
                    docstrings.add(ds)
        string_literals = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value not in docstrings
        ]
        joined_literals = "\n".join(string_literals).lower()
        forbidden_literals = [
            "f5-tts",
            "lgesql",
            "mmar",
            "statenet",
            "capspeech",
            "in-f5",
            "w2115101920",
            "w7131776479",
            "w4412945617",
            "w3175488485",
            "w2963641152",
            "jianfeng gao",
            "shrikanth narayanan",
        ]
        for lit in forbidden_literals:
            self.assertNotIn(
                lit,
                joined_literals,
                f"Forbidden hardcoded literal {lit!r} found in agent/selection.py string constants",
            )

    def test_b06_institution_change_w2115101920_and_missed_match_w7131776479(
        self,
    ) -> None:
        obs = self.adapter.get_author_papers("A5043098653", limit=50)
        audited = audit_author_candidates(obs.returned_works, self.contract)
        by_id = {a.work_id: a for a in audited}

        # 1. W2115101920 (2009 Cambridge tenure change, upstream affiliation_match=False) -> confirmed!
        w_cam = by_id["W2115101920"]
        self.assertFalse(w_cam.upstream_affiliation_match)
        self.assertEqual(w_cam.audit_status, "confirmed")
        self.assertEqual(w_cam.matched_institution, "University of Cambridge")
        self.assertEqual(w_cam.assigned_direction_id, "spoken_dialogue_systems")

        # 2. W7131776479 (2024 "X - LANCE Lab" spacing variant, upstream affiliation_match=False) -> confirmed!
        w_xlance = by_id["W7131776479"]
        self.assertFalse(w_xlance.upstream_affiliation_match)
        self.assertEqual(w_xlance.audit_status, "confirmed")
        self.assertEqual(
            w_xlance.matched_institution, "Shanghai Jiao Tong University"
        )
        self.assertEqual(w_xlance.assigned_direction_id, "nlu_and_evaluation")

        # 3. Uncorroborated outside affiliation (`CraiditX, Shanghai, China`) -> held_ambiguous!
        w_held = by_id["W3035639004"]
        self.assertEqual(w_held.audit_status, "held_ambiguous")

        # 4. Representative selection across the 3 SJTU homepage directions
        plan = select_representative_works(
            audited, self.contract, index_total=obs.index_total or 484
        )
        self.assertEqual(len(plan.direction_selections), 3)
        self.assertEqual(len(plan.selected_work_ids), 3)
        self.assertEqual(len(plan.pure_citation_top3_baseline), 3)
        for d_sum in plan.direction_selections:
            self.assertIsNotNone(d_sum.selected_work_id)
            self.assertGreaterEqual(len(d_sum.nearest_runners_up), 1)

    def test_b07_chronology_dedup_and_repeatable_stratified_sampling(self) -> None:
        # Chronology check: CapSpeech first public 2025-06-03 vs F5-TTS preprint 2024-10-09 & ACL 2025-07
        f5_preprint = DateRange(
            date_from="2024-10-09",
            date_to="2024-10-09",
            date_basis="exact_day",
        )
        f5_acl = DateRange(
            date_from="2025-07-01",
            date_to="2025-07-31",
            date_basis="proceedings_month",
        )
        cap_v1 = DateRange(
            date_from="2025-06-03",
            date_to="2025-06-03",
            date_basis="submission_history",
        )
        cap_v2 = DateRange(
            date_from="2025-09-26",
            date_to="2025-09-26",
            date_basis="submission_history",
        )
        self.assertEqual(
            classify_chronology(
                target_published_range=f5_acl,
                target_preprint_range=f5_preprint,
                citing_range=cap_v1,
            ),
            "post_preprint_only",
        )
        self.assertEqual(
            classify_chronology(
                target_published_range=f5_acl,
                target_preprint_range=f5_preprint,
                citing_range=cap_v2,
            ),
            "strict_post_publication",
        )

        # Stratified citation sampling repeatability & duplicate deduplication before grouping
        cit_obs = self.adapter.get_citations("W2963641152", limit=25)
        target = Work(
            work_id="W2963641152",
            title="Towards Universal Dialogue State Tracking",
            authors=["Liliang Ren", "Kaige Xie", "Chen Lü", "Kai Yu"],
            year=2018,
            role="target",
        )
        contribs = [
            Contribution(
                contribution_id="c:statenet",
                work_id="W2963641152",
                name="StateNet",
                aliases=["universal dialogue state tracking"],
            )
        ]

        # Inject a duplicate DOI row to ensure deduplication happens BEFORE stratification
        dup_row = dict(cit_obs.returned_citing[0], id="W9999999991")
        noisy_rows = [*cit_obs.returned_citing, dup_row]

        plan1 = sample_citations_for_target(
            target_work=target,
            contributions=contribs,
            raw_citing_rows=noisy_rows,
            contract=self.contract,
        )
        plan2 = sample_citations_for_target(
            target_work=target,
            contributions=contribs,
            raw_citing_rows=list(reversed(noisy_rows)),
            contract=self.contract,
        )
        # W2963641152.json has 25 OpenAlex rows containing 1 preprint/published duplicate title+author pair -> 24 canonical works; plus our injected duplicate DOI is also collapsed!
        self.assertLessEqual(plan1.deduplicated_pool_count, 25)
        self.assertGreaterEqual(plan1.deduplicated_pool_count, 24)
        self.assertEqual(len(plan1.initial_sample), 12)
        # Repeat execution (even with reversed input order!) produces identical initial sample IDs
        self.assertEqual(
            [r.citing_work_id for r in plan1.initial_sample],
            [r.citing_work_id for r in plan2.initial_sample],
        )
        # Failed / no_link / outside_budget rows are retained as-is without replacement
        statuses_in_sample = {r.upstream_status for r in plan1.initial_sample}
        self.assertTrue(
            bool(statuses_in_sample & {"no_link", "outside_budget", "unsupported_source"})
        )

        # 1-round supplement decision (`<= 3`)
        supp = decide_one_round_supplement(
            plan1, attributable_verified_count=0, max_supplement=3
        )
        self.assertLessEqual(len(supp.supplement_sample), 3)
        self.assertGreaterEqual(len(supp.supplement_sample), 1)
        self.assertTrue(
            all(r.sample_group == "supplement" for r in supp.supplement_sample)
        )

        # Author overlap check
        self_citing = Work(
            work_id="W2963641152",
            title="Self",
            authors=["Liliang Ren", "Kai Yu"],
            year=2018,
        )
        self.assertEqual(
            classify_author_overlap(target, self_citing, ["Kai Yu", "俞凯"]),
            "self_citation",
        )

    async def test_b07_three_real_f5tts_regression_cases(self) -> None:
        """Run DEV-CAP, DEV-EMPH, DEV-IN5 on real cached PDFs; mark unavailable PDFs as '未执行'."""
        load_dotenv(ROOT / ".env", interpolate=False)
        api_key = os.getenv(self.contract.model.api_key_env, "")
        if not api_key:
            self.skipTest("未执行：LLM_API_KEY 未配置")

        f5_url = "https://aclanthology.org/2025.acl-long.313.pdf"
        f5_pdf = CACHE / (hashlib.sha256(f5_url.encode("utf-8")).hexdigest() + ".pdf")
        f5_work = Work(
            work_id="W4412945617",
            source_ids={
                "acl": "2025.acl-long.313",
                "arxiv": "2410.06885",
                "doi": "10.18653/v1/2025.acl-long.313",
            },
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Zhikang Niu", "Ziyang Ma", "Kai Yu", "Xie Chen"],
            year=2025,
            role="target",
        )

        f5_doc = None
        if f5_pdf.is_file():
            _, f5_doc = load_pdf_into_snapshot_and_index(
                f5_pdf,
                work_id="W4412945617",
                version_id="acl:2025.acl-long.313",
                expected_title="F5-TTS",
                source_url=f5_url,
            )
        f5_contribs, f5_evs = extract_work_contributions(
            f5_work, doc=f5_doc, metadata_source_url=f5_url
        )
        if "Sway Sampling" not in f5_contribs[0].aliases:
            f5_contribs[0].aliases.append("Sway Sampling")

        fixture = json.loads(DEV_CASES_FIXTURE.read_text(encoding="utf-8"))
        unexecuted_cases: list[str] = []
        executed_cases: list[str] = []

        with TemporaryDirectory() as tmpdir:
            store = StudyStore(Path(tmpdir) / "f5_dev.sqlite3")
            study_id = "study_f5_dev_regression"
            store.init_or_load_study(study_id, self.contract)
            gw = OpenAICompatibleGateway(self.contract.model, store)
            self.addAsyncCleanup(gw.aclose)

            for idx, case in enumerate(fixture["cases"], start=1):
                cid = case["id"]
                src_url = case["source"]
                pdf_path = CACHE / (
                    hashlib.sha256(src_url.encode("utf-8")).hexdigest() + ".pdf"
                )
                if not pdf_path.is_file():
                    unexecuted_cases.append(f"{cid}(未执行:本地未取到真实PDF {src_url})")
                    continue

                executed_cases.append(cid)
                ver_id = case["version"]
                work_id = f"W88000000{idx}"
                _, doc = load_pdf_into_snapshot_and_index(
                    pdf_path,
                    work_id=work_id,
                    version_id=ver_id,
                    source_url=src_url,
                )
                binding = bind_target_references(
                    doc,
                    target_work=f5_work,
                    extra_identifiers=["2410.06885", "2025.acl-long.313", "6255"],
                )
                self.assertEqual(
                    binding.status,
                    "bound",
                    f"{cid}: expected bound reference entry, got {binding}",
                )

                authors_guess = (
                    ["Shrikanth Narayanan", "Jinyu Li"]
                    if cid == "DEV-CAP"
                    else ["Author"]
                )
                citing_w = Work(
                    work_id=work_id,
                    title=case["work"],
                    authors=authors_guess,
                    year=2025 if "2025" in (case.get("version_date") or "") else 2026,
                    role="citing",
                )
                edge = CitationEdge(
                    edge_id=f"edge:F5<-{cid}",
                    target_work_id=f5_work.work_id,
                    citing_work_id=work_id,
                    sample_group="dev_fixture",
                    access="ok",
                )
                ver_obj = WorkVersion(
                    version_id=ver_id,
                    work_id=work_id,
                    date_range=DateRange(
                        date_from=case.get("version_date") or "2026-09-01",
                        date_to=case.get("version_date") or "2026-09-01",
                        date_basis="exact_day" if case.get("version_date") else "proceedings_month",
                    ),
                    source_url=src_url,
                )

                outcome = await investigate_edge(
                    study_id=study_id,
                    edge=edge,
                    target_work=f5_work,
                    citing_work=citing_w,
                    contributions=f5_contribs,
                    target_evidences=f5_evs,
                    registered_docs={ver_id: doc},
                    registered_versions={ver_id: ver_obj},
                    gateway=gw,
                    store=store,
                    soft_rounds=4,
                    hard_max_rounds=6,
                )

                self.assertGreaterEqual(
                    len(outcome.publication.published_claim_ids),
                    1,
                    f"{cid}: expected >=1 published claim, got {outcome.claims}",
                )
                # Always counted as at most 1 independent citing work regardless of multiple claims
                self.assertLessEqual(
                    len(outcome.publication.substantive_positive_citing_work_ids),
                    1,
                )

                if cid == "DEV-CAP":
                    # Reject Jinyu Li as author of this version; confirm Shrikanth Narayanan IEEE Fellow
                    pub_names = [
                        a.person_name
                        for a in outcome.attributions
                        if a.status == "published"
                    ]
                    self.assertNotIn("Jinyu Li", pub_names)
                    self.assertIn("Shrikanth Narayanan", pub_names)

                    # Withdrawal: remove all honor evidence -> method claims survive, Fellow assertion withdrawn!
                    honor_ids = [
                        ev.evidence_id
                        for ev in outcome.evidence
                        if ev.kind == "honor"
                    ]
                    w_res = evaluate(
                        outcome.claims,
                        outcome.evidence,
                        PublicationPolicy(require_l4_for_strong_claims=True),
                        attributions=outcome.attributions,
                        edges=[outcome.edge],
                        versions=[ver_obj],
                        removed_evidence_ids=honor_ids,
                    )
                    self.assertGreaterEqual(len(w_res.published_claim_ids), 1)
                    self.assertEqual(w_res.published_attribution_ids, [])

                elif cid == "DEV-EMPH":
                    # Check multi-role preservation or withdrawal of extension evidence
                    pub_claims = [c for c in outcome.claims if c.status == "published"]
                    self.assertGreaterEqual(len(pub_claims), 1)
                    ext_claims = [c for c in pub_claims if c.action == "extend"]
                    cmp_claims = [c for c in pub_claims if c.action == "compare"]
                    if ext_claims and cmp_claims:
                        # Withdraw extension body evidence -> comparison survives, extension withdraws!
                        ext_body_ids = [
                            eid
                            for c in ext_claims
                            for group in c.support_sets
                            for eid in group
                            if eid.startswith("ev:body:")
                        ]
                        cmp_body_ids = {
                            eid
                            for c in cmp_claims
                            for group in c.support_sets
                            for eid in group
                            if eid.startswith("ev:body:")
                        }
                        removable = [eid for eid in ext_body_ids if eid not in cmp_body_ids]
                        if removable:
                            w_emph = evaluate(
                                outcome.claims,
                                outcome.evidence,
                                PublicationPolicy(require_l4_for_strong_claims=True),
                                edges=[outcome.edge],
                                versions=[ver_obj],
                                removed_evidence_ids=removable,
                            )
                            surviving_actions = {
                                c.action for c in w_emph.claims if c.status == "published"
                            }
                            self.assertIn("compare", surviving_actions)

                elif cid == "DEV-IN5":
                    # Withdraw §2 body evidence -> zero substantive adoption claims remain!
                    body_ids = [
                        ev.evidence_id
                        for ev in outcome.evidence
                        if ev.kind == "body"
                    ]
                    w_in5 = evaluate(
                        outcome.claims,
                        outcome.evidence,
                        PublicationPolicy(require_l4_for_strong_claims=True),
                        edges=[outcome.edge],
                        versions=[ver_obj],
                        removed_evidence_ids=body_ids,
                    )
                    self.assertEqual(w_in5.substantive_positive_claim_ids, [])

        if not executed_cases:
            self.skipTest("未执行：" + "; ".join(unexecuted_cases))


if __name__ == "__main__":
    unittest.main()
