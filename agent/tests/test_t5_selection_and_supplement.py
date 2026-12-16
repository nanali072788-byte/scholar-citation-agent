"""T5 offline tests: Multi-label `CandidateFeatures`, budgeted/cached abstract enrichment, honor identity audit denominators, and multi-factor 1-round supplement.

Covers:
1. Multi-label `CandidateFeatures`: `honor_leads` hit never overwrites `contribution_leads`, and dual-hit candidates overflowing `honor_lead` quota fill `contribution_lead` quota before random backfill.
2. Optional, cached, external-query-budgeted abstract enrichment (`enrich_citing_candidates_abstracts`) with strict `--offline` zero-network behavior.
3. Candidate-byline-driven honor audit denominators (`total_byline_author_slots`, `candidate_matched_count`, `verified_identity_count`, `verified_honor_count`, `homonym_or_affiliation_ambiguities`, `verified_sources_and_dates`, `awarded_at` temporal relation, `uncovered_scope_notes`).
4. 1-round supplement decision covering LGESQL weak (`background`-only) findings, HIS uninvestigated high-value leads, existing `critique` findings (never chasing positive praise!), insufficient readable fulltexts, exhausted reserve pool, and exhausted LLM/fetch budget.
"""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import unittest

from agent.metrics import SupplementDiagnosticInput
from agent.reading import index_raw_pages
from agent.review import (
    audit_person_attributions_for_version,
    load_honor_registry,
)
from agent.schemas import (
    CitationEdge,
    Contribution,
    DateRange,
    Work,
    WorkVersion,
)
from agent.selection import (
    decide_one_round_supplement,
    enrich_citing_candidates_abstracts,
    sample_citations_for_target,
)
from agent.sources import load_study_input
from agent.store import StudyStore
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


class _FakeHttpResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


class T5SelectionAndSupplementTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.contract = load_study_input()
        self.registry = load_honor_registry()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_multi_label_candidate_features_never_overwrites_contribution_lead(self) -> None:
        target_his = Work(
            work_id="W2115101920",
            title="The Hidden Information State model: A practical framework for POMDP-based spoken dialogue management",
            authors=["Steve Young", "Milica Gašić", "Simon Keizer", "François Mairesse", "Jost Schatzmann", "Blaise Thomson", "Kai Yu"],
            year=2010,
            role="target",
        )
        contribs_his = [
            Contribution(
                contribution_id="contrib:W2115101920:primary",
                work_id="W2115101920",
                name="The Hidden Information State model",
                kind="framework",
                aliases=["Hidden Information State", "HIS model"],
                generic_mechanisms=["POMDP", "POMDPs"],
            )
        ]

        # Build 5 honor-lead papers where the 5th (`W2080045301`, lowest cited among the 5 honor hits)
        # ALSO hits `Hidden Information State` (`contribution_leads`), plus 10 remainder papers.
        raw_rows: list[dict[str, Any]] = [
            {
                "id": f"W800000000{i}",
                "title": f"Spoken Dialogue Policy Study {i}",
                "year": 2015,
                "authors": ["Dan Jurafsky"],
                "cited_by_count": 200 - i * 10,
                "pdf_url": f"https://aclanthology.org/2015.acl-long.{i}.pdf",
            }
            for i in range(1, 5)
        ]
        raw_rows.append(
            {
                "id": "W2080045301",
                "title": "Effective handling of dialogue state in the hidden information state POMDP-based dialogue manager",
                "year": 2011,
                "authors": ["Milica Gašić", "S.J. Young"],
                "cited_by_count": 45,
                "doi": "https://doi.org/10.18653/v1/p11-1010",
                "pdf_url": None,
            }
        )
        for j in range(1, 10):
            raw_rows.append(
                {
                    "id": f"W810000000{j}",
                    "title": f"Conversational Agent Overview {j}",
                    "year": 2018,
                    "authors": [f"Researcher {j}"],
                    "cited_by_count": 10 + j,
                    "pdf_url": None,
                }
            )

        plan = sample_citations_for_target(
            target_work=target_his,
            contributions=contribs_his,
            raw_citing_rows=raw_rows,
            contract=self.contract,
            honor_registry=self.registry,
        )
        # Multi-label feature counts record BOTH honor_leads=5 AND contribution_leads=1 (dual=1)!
        self.assertEqual(plan.feature_hit_counts["honor_leads"], 5)
        self.assertEqual(plan.feature_hit_counts["contribution_leads"], 1)
        self.assertEqual(plan.feature_hit_counts["dual_honor_and_contribution_leads"], 1)

        # Furthermore, because W2080045301 ranked 5th in honor_leads (overflowing q_h=4) AND carried
        # contribution_leads, it is selected into `contribution_lead` instead of being masked!
        by_id = {r.citing_work_id: r for r in plan.initial_sample}
        self.assertIn("W2080045301", by_id)
        dual_row = by_id["W2080045301"]
        self.assertEqual(dual_row.sample_group, "contribution_lead")
        self.assertTrue(dual_row.features.honor_leads)
        self.assertIn("hidden information state", dual_row.features.contribution_leads)
        self.assertIn("hidden information state", dual_row.features.alias_matches)
        self.assertEqual(dual_row.features.author_overlap, "coauthor_overlap")
        self.assertEqual(dual_row.features.source_availability, "doi_mappable_open_url")

        # Test general hyphenated-acronym derivative detection (`F5-TTS` -> `F5R-TTS`, NOT `E2-TTS`)
        target_f5 = Work(
            work_id="W4412945617",
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Kai Yu"],
            year=2025,
            role="target",
        )
        contribs_f5 = [
            Contribution(
                contribution_id="contrib:f5",
                work_id="W4412945617",
                name="F5-TTS",
                kind="model",
                aliases=["Sway Sampling"],
            )
        ]
        f5_plan = sample_citations_for_target(
            target_work=target_f5,
            contributions=contribs_f5,
            raw_citing_rows=[
                {
                    "id": "W4416526676",
                    "title": "F5R-TTS: Improving Flow-Matching based Text-to-Speech with Group Relative Policy Optimization",
                    "year": 2026,
                    "authors": ["Xiaohui Sun"],
                    "cited_by_count": 5,
                    "pdf_url": "https://arxiv.org/pdf/2601.12345.pdf",
                },
                {
                    "id": "W4416000001",
                    "title": "E2-TTS Baseline Study",
                    "year": 2026,
                    "authors": ["Bob Smith"],
                    "cited_by_count": 3,
                    "pdf_url": None,
                },
            ],
            contract=self.contract,
            honor_registry=self.registry,
        )
        f5_by_id = {r.citing_work_id: r for r in f5_plan.initial_sample}
        self.assertEqual(f5_by_id["W4416526676"].sample_group, "contribution_lead")
        self.assertTrue(
            any("derivative:f5r-tts" in c for c in f5_by_id["W4416526676"].features.contribution_leads)
        )
        self.assertEqual(f5_by_id["W4416000001"].features.contribution_leads, [])

    def test_abstract_enrichment_disk_cache_budget_and_offline_zero_network(self) -> None:
        contract_tight = self.contract.model_copy(deep=True)
        contract_tight.budget.max_external_queries = 1
        store = StudyStore(self.tmp_path / "enrichment.sqlite3")
        study_id = "study_t5_enrich"
        store.init_or_load_study(study_id, contract_tight)

        rows = [
            {"id": "W7000000001", "title": "Paper One", "authors": ["A"]},
            {"id": "W7000000002", "title": "Paper Two", "authors": ["B"]},
            {"id": "W7000000003", "title": "Paper Three", "authors": ["C"]},
        ]

        calls: list[dict[str, Any]] = []

        def _fake_get(url: str, params: dict[str, Any], timeout: int = 20) -> _FakeHttpResponse:
            calls.append({"url": url, "params": params})
            return _FakeHttpResponse(
                200,
                {
                    "results": [
                        {
                            "id": "https://openalex.org/W7000000001",
                            "abstract_inverted_index": {
                                "We": [0],
                                "extend": [1],
                                "LGESQL": [2],
                                "with": [3],
                                "graph": [4],
                                "pruning.": [5],
                            },
                        },
                        {
                            "id": "https://openalex.org/W7000000002",
                            "abstract_inverted_index": None,
                        },
                    ]
                },
            )

        # 1. Offline mode: strictly 0 HTTP calls
        res_off = enrich_citing_candidates_abstracts(
            rows,
            allow_network=False,
            cache_dir=self.tmp_path,
            store=store,
            study_id=study_id,
            http_get=_fake_get,
        )
        self.assertEqual(res_off.mode, "offline_cache_only")
        self.assertEqual(len(calls), 0)
        self.assertEqual(res_off.external_queries_used, 0)

        # 2. Online mode with `batch_size=2` and `max_external_queries=1`:
        #    First chunk (`W7000000001`, `W7000000002`) succeeds & writes cache; second chunk (`W7000000003`) stops on budget!
        res_on = enrich_citing_candidates_abstracts(
            rows,
            allow_network=True,
            cache_dir=self.tmp_path,
            store=store,
            study_id=study_id,
            target_work_id="W3175488485",
            max_queries=3,
            batch_size=2,
            http_get=_fake_get,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(res_on.external_queries_used, 1)
        self.assertTrue(res_on.budget_exhausted)
        self.assertEqual(
            res_on.abstracts_by_citing["W7000000001"],
            "We extend LGESQL with graph pruning.",
        )
        self.assertEqual(store.get_budget_snapshot(study_id).used_external_queries, 1)

        # 3. Subsequent offline run hits local disk cache (`W7000000001` abstract + `W7000000002` negative cache) with 0 queries!
        res_cached = enrich_citing_candidates_abstracts(
            rows,
            allow_network=False,
            cache_dir=self.tmp_path,
            http_get=_fake_get,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(res_cached.cache_hit_count, 2)
        self.assertIn("LGESQL", res_cached.abstracts_by_citing["W7000000001"])

        # Enriched abstract promotes `W7000000001` into `contribution_lead` (for ranking/discovery only)
        target_lge = Work(
            work_id="W3175488485",
            title="LGESQL: Line Graph Enhanced Text-to-SQL Model",
            authors=["Ruisheng Cao", "Kai Yu"],
            year=2021,
            role="target",
        )
        contribs_lge = [
            Contribution(
                contribution_id="contrib:lgesql",
                work_id="W3175488485",
                name="LGESQL",
                kind="model",
            )
        ]
        s_plan = sample_citations_for_target(
            target_work=target_lge,
            contributions=contribs_lge,
            raw_citing_rows=rows,
            enriched_abstracts_by_citing=res_cached.abstracts_by_citing,
            abstract_enrichment_audit=res_cached.model_dump(mode="json"),
            contract=self.contract,
            honor_registry=self.registry,
        )
        w1_row = next(r for r in s_plan.initial_sample if r.citing_work_id == "W7000000001")
        self.assertEqual(w1_row.sample_group, "contribution_lead")
        self.assertEqual(w1_row.features.abstract_availability, "enriched_abstract")
        self.assertIn("lgesql", w1_row.features.contribution_leads)

    def test_honor_verification_audit_denominators_ambiguities_and_chronology(self) -> None:
        pages = [
            (
                "Belief Tracking in Spoken Dialogue Systems\n"
                "J. D. Williams, AT&T Labs Research\n"
                "Qiang Yang, Unknown Independent Studio\n"
                "Alice Student, University of Somewhere\n"
                "1 Introduction\n"
                "Dialogue tracking text.\n"
            )
        ]
        doc = index_raw_pages(
            pages,
            version_id="sigdial:2013-01",
            work_id="W7200000001",
            content_sha256="e" * 64,
            source_url="https://aclanthology.org/W13-4001.pdf",
        )
        citing = Work(
            work_id="W7200000001",
            title="Belief Tracking in Spoken Dialogue Systems",
            # Metadata has 4 non-target authors; Jinyu Li is absent from page 1!
            authors=["J. D. Williams", "Qiang Yang", "Alice Student", "Jinyu Li"],
            year=2013,
            role="citing",
        )
        citing_ver = WorkVersion(
            version_id="sigdial:2013-01",
            work_id="W7200000001",
            date_range=DateRange(date_from="2013-08-01", date_to="2013-08-01", date_basis="proceedings_month"),
            publication_stage="published",
            source_url="https://aclanthology.org/W13-4001.pdf",
            snapshot_ref="snap:sigdial",
        )
        edge = CitationEdge(
            edge_id="edge:W2115101920<-W7200000001",
            target_work_id="W2115101920",
            citing_work_id="W7200000001",
        )

        evs, attrs, audit = audit_person_attributions_for_version(
            edge=edge,
            citing_work=citing,
            citing_version=citing_ver,
            doc=doc,
            version_date_evidence_id=None,
            honor_registry=self.registry,
            excluded_scholar_names=["Kai Yu", "俞凯"],
        )
        self.assertEqual(audit.total_byline_author_slots, 4)
        self.assertEqual(audit.checked_non_target_author_slots, 4)
        self.assertEqual(audit.candidate_matched_count, 3)  # J. D. Williams, Qiang Yang, Jinyu Li
        self.assertEqual(audit.pdf_byline_located_count, 3)  # J. D. Williams, Qiang Yang, Alice Student
        self.assertEqual(audit.verified_identity_count, 1)  # Only J. D. Williams corroborated on page 1 + AT&T
        self.assertEqual(audit.verified_honor_count, 1)
        self.assertEqual(len(attrs), 1)
        self.assertEqual(attrs[0].person_name, "Jason D. Williams")
        # 2013 paper vs 2023 IEEE Fellow -> subsequent_to_version (never retroactively projected!)
        self.assertEqual(attrs[0].temporal_relation, "subsequent_to_version")
        self.assertEqual(len(audit.homonym_or_affiliation_ambiguities), 2)
        amb_names = {a["author_name"] for a in audit.homonym_or_affiliation_ambiguities}
        self.assertEqual(amb_names, {"Qiang Yang", "Jinyu Li"})
        self.assertEqual(len(audit.verified_sources_and_dates), 1)
        self.assertEqual(audit.verified_sources_and_dates[0]["awarded_at"], "2023")
        self.assertTrue(evs)

    def test_supplement_lgesql_his_critique_pool_empty_and_budget_exhausted(self) -> None:
        target = Work(
            work_id="W3175488485",
            title="LGESQL: Line Graph Enhanced Text-to-SQL Model",
            authors=["Ruisheng Cao", "Kai Yu"],
            year=2021,
            role="target",
        )
        contribs = [
            Contribution(
                contribution_id="contrib:lgesql",
                work_id="W3175488485",
                name="LGESQL",
                kind="model",
            )
        ]
        # 16 ordinary candidates -> 12 initial + 4 reserve_remainder
        base_rows = [
            {
                "id": f"W73000000{i:02d}",
                "title": f"Text-to-SQL Parsing Paper {i}",
                "year": 2023,
                "authors": [f"Author {i}"],
                "cited_by_count": 50 - i,
                "pdf_url": "https://aclanthology.org/2023.acl-long.1.pdf" if i == 15 else None,
            }
            for i in range(1, 17)
        ]
        plan_lge = sample_citations_for_target(
            target_work=target,
            contributions=contribs,
            raw_citing_rows=base_rows,
            contract=self.contract,
            honor_registry=self.registry,
        )
        self.assertEqual(len(plan_lge.initial_sample), 12)
        self.assertEqual(len(plan_lge.reserve_remainder), 4)

        # 1. LGESQL weak findings: 6 readable papers, 5 published claims, ALL background/mention (0 substantive)!
        diag_lge_weak = SupplementDiagnosticInput(
            target_work_id="W3175488485",
            initial_edges_total=12,
            readable_fulltext_count=6,
            attributable_published_edges_count=5,
            substantive_finding_edges_count=0,
            critique_or_negative_edges_count=0,
            background_or_mention_only_edges_count=5,
            unresolved_conflict_edges_count=0,
        )
        supp_lge = decide_one_round_supplement(
            plan_lge,
            diagnostic=diag_lge_weak,
            remaining_llm_requests=20,
            max_supplement=3,
        )
        self.assertEqual(len(supp_lge.supplement_sample), 3)
        self.assertIn("only_background_or_mention_findings", supp_lge.supplement_reason or "")
        self.assertTrue(all(r.sample_group == "supplement" for r in supp_lge.supplement_sample))

        # Enforce max 1 supplement round per target work
        second_round = decide_one_round_supplement(
            supp_lge,
            diagnostic=diag_lge_weak,
            already_supplemented_rounds=1,
            max_supplement_rounds=1,
            max_supplement=3,
        )
        self.assertEqual(second_round.supplement_reason, "max_supplement_rounds_reached")

        # 2. Existing substantive CRITIQUE / negative finding with no reserve high-value leads:
        #    MUST NOT supplement (prohibits oversampling to chase positive praise!)
        diag_critique = SupplementDiagnosticInput(
            target_work_id="W3175488485",
            initial_edges_total=12,
            readable_fulltext_count=7,
            attributable_published_edges_count=4,
            substantive_finding_edges_count=1,
            critique_or_negative_edges_count=1,
            background_or_mention_only_edges_count=3,
            unresolved_conflict_edges_count=0,
        )
        supp_critique = decide_one_round_supplement(
            plan_lge,
            diagnostic=diag_critique,
            remaining_llm_requests=30,
            max_supplement=3,
        )
        self.assertEqual(supp_critique.supplement_sample, [])
        self.assertEqual(
            supp_critique.supplement_reason,
            "no_supplement_needed:substantive_critique_or_limiting_findings_present",
        )

        # 3. HIS uninvestigated high-value honor/contribution leads in reserve pool -> supplements <= 3 high-value leads!
        his_rows = [
            {
                "id": f"W74000000{i:02d}",
                "title": f"Dialogue Management {i}",
                "year": 2016,
                "authors": ["S.J. Young"] if i <= 6 else [f"Other {i}"],
                "cited_by_count": 100 - i,
            }
            for i in range(1, 16)
        ]
        plan_his = sample_citations_for_target(
            target_work=target,
            contributions=contribs,
            raw_citing_rows=his_rows,
            contract=self.contract,
            honor_registry=self.registry,
        )
        self.assertEqual(len(plan_his.reserve_honor_leads), 2)
        diag_his_ok = SupplementDiagnosticInput(
            target_work_id="W3175488485",
            initial_edges_total=12,
            readable_fulltext_count=8,
            attributable_published_edges_count=4,
            substantive_finding_edges_count=2,
        )
        supp_his = decide_one_round_supplement(
            plan_his,
            diagnostic=diag_his_ok,
            remaining_llm_requests=20,
            max_supplement=3,
        )
        self.assertEqual(len(supp_his.supplement_sample), 2)
        self.assertIn("uninvestigated_high_value_honor_leads", supp_his.supplement_reason or "")

        # 4. Budget insufficient (`remaining_llm_requests=1` < 2 requests needed for 1 pair)
        supp_no_budget = decide_one_round_supplement(
            plan_lge,
            diagnostic=diag_lge_weak,
            remaining_llm_requests=1,
            max_supplement=3,
        )
        self.assertEqual(supp_no_budget.supplement_sample, [])
        self.assertIn("supplement_skipped_insufficient_llm_budget", supp_no_budget.supplement_reason or "")

        # 5. Candidate pool exhausted (`10` rows total -> `0` reserve rows)
        plan_small = sample_citations_for_target(
            target_work=target,
            contributions=contribs,
            raw_citing_rows=base_rows[:10],
            contract=self.contract,
            honor_registry=self.registry,
        )
        supp_empty = decide_one_round_supplement(
            plan_small,
            diagnostic=diag_lge_weak,
            remaining_llm_requests=20,
            max_supplement=3,
        )
        self.assertEqual(supp_empty.supplement_sample, [])
        self.assertIn("supplement_triggered_but_reserve_pool_empty", supp_empty.supplement_reason or "")


if __name__ == "__main__":
    unittest.main()
