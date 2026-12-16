"""Offline deterministic tests: attribution audit (W2115101920 & W7131776479), representative selection, stratified sampling.

Live 3 F5-TTS regression cases are isolated in `agent/tests/live/test_live_gateway.py`.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import agent.selection as selection_module
from agent.selection import (
    audit_author_candidates,
    classify_author_overlap,
    classify_chronology,
    decide_one_round_supplement,
    sample_citations_for_target,
    select_representative_works,
)
from agent.schemas import (
    Contribution,
    DateRange,
    Work,
)
from agent.sources import ScholarToolsAdapter, load_study_input
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()

DEV_CASES_FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "f5tts_dev_cases_fixture.json"
)


class SelectionAndSamplingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.contract = load_study_input()
        self.adapter = ScholarToolsAdapter()

    def test_dev_fixture_cases_integrity(self) -> None:
        payload = json.loads(DEV_CASES_FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(len(payload.get("cases", [])), 3)

    def test_no_hardcoded_candidate_names_or_work_ids_in_selection_module(self) -> None:
        """Selection rule: candidate titles, known citing authors, and expected answers must not be hardcoded."""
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

    def test_institution_change_w2115101920_and_missed_match_w7131776479(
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

    def test_chronology_dedup_and_repeatable_stratified_sampling(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
