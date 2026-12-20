"""Domain tests for `agent/selection.py` (config-driven selection, 3rd-party scholar, stratified sampling)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest

import pymupdf

from agent.parser import parse_pdf_document

from agent.contracts import (
    BackendScholarSeedConfig,
    BudgetConfig,
    CitationSamplingConfig,
    Contribution,
    DirectionDefinition,
    DisambiguationConfig,
    InstitutionTenure,
    ModelGatewayConfig,
    NotableScholarPolicyConfig,
    RepresentativeSelectionConfig,
    ScopeConfig,
    StrataQuotas,
    StudyInputContract,
    Work,
)
from agent.honors import AuthoritativeHonorRecord, HonorAuditRegistry
from agent.ledger import StudyLedger
from agent.llm import EndpointConfig, GatewayConfig, LLMGateway
from agent.metrics import SupplementDiagnosticInput
from agent.selection import (
    audit_author_candidates,
    classify_primary_direction,
    decide_one_round_supplement,
    enrich_citing_candidates_abstracts,
    extract_work_contributions_deterministic,
    sample_citations_for_target,
    sample_citations_for_target_async,
    select_representative_works,
    text_mentions_any_alias,
)
from agent.sources import ScholarMaterialAdapter, load_study_input


def _make_third_party_contract() -> StudyInputContract:
    return StudyInputContract(
        study_label="mit_lin_chen_robotics",
        scholar_seed=BackendScholarSeedConfig(
            name="Lin Chen",
            english_name="Lin Chen",
            affiliation="Massachusetts Institute of Technology",
            profile="https://example.edu/linchen",
            candidate_author_id="A1234567890",
        ),
        disambiguation=DisambiguationConfig(
            primary_name="Lin Chen",
            english_names=["Lin Chen"],
            candidate_author_ids=["A1234567890"],
            official_homepage="https://example.edu/linchen",
            known_institutions=[
                InstitutionTenure(institution="Massachusetts Institute of Technology", aliases=["MIT CSAIL"], year_from=2018),
            ],
        ),
        scope=ScopeConfig(year_from=2018, year_to=2026, citation_cutoff_date="2026-12-01"),
        representative_selection=RepresentativeSelectionConfig(
            per_direction_quota=1,
            directions=[
                DirectionDefinition(
                    direction_id="robot_manipulation",
                    name="Dexterous Manipulation",
                    description="Robotic grasping and manipulation",
                    basis="Faculty homepage",
                    keywords=["manipulation", "grasping", "dexterous"],
                    priority=1,
                ),
                DirectionDefinition(
                    direction_id="embodied_navigation",
                    name="Embodied Navigation",
                    description="Visual SLAM and embodied navigation",
                    basis="Faculty homepage",
                    keywords=["navigation", "slam", "embodied"],
                    priority=0,
                ),
            ],
        ),
        citation_sampling=CitationSamplingConfig(
            initial_pairs_per_work=6,
            strata_quotas=StrataQuotas(honor_lead=2, contribution_lead=2, remainder_random=2),
            random_seed=42,
        ),
        notable_scholar_policy=NotableScholarPolicyConfig(recognized_honors=["IEEE Fellow"]),
        budget=BudgetConfig(),
        model=ModelGatewayConfig(model_name="mock-model"),
    )


class TestSelectionAndSampling(unittest.TestCase):
    def test_sjtu_config_deterministically_selects_expected_three_targets(self) -> None:
        contract = load_study_input()
        adapter = ScholarMaterialAdapter(mode="shared")
        ap = adapter.get_author_papers(contract.scholar_seed.candidate_author_id, limit=50)
        audited = audit_author_candidates(ap["works"], contract)
        plan = select_representative_works(audited, contract, index_total=int(ap.get("index_total") or len(ap["works"])))
        self.assertEqual(set(plan.selected_work_ids), {"W4412945617", "W2115101920", "W3175488485"})

    def test_third_party_scholar_works_with_zero_sjtu_config(self) -> None:
        contract = _make_third_party_contract()
        raw_works = [
            {
                "id": "W1",
                "title": "GraspFlow: Dexterous Manipulation under Occlusion",
                "year": 2023,
                "cited_by_count": 180,
                "authors": ["Lin Chen", "Co A"],
                "identity": {"author_id_match": True, "affiliations": ["MIT CSAIL"]},
            },
            {
                "id": "W2",
                "title": "Embodied Navigation via Sparse SLAM",
                "year": 2022,
                "cited_by_count": 95,
                "authors": ["Lin Chen", "Co B"],
                "identity": {"author_id_match": True, "affiliations": ["Massachusetts Institute of Technology"]},
            },
            {
                "id": "W3",
                "title": "Unrelated Homonym Paper",
                "year": 2024,
                "cited_by_count": 500,
                "authors": ["Lin Chen"],
                "identity": {"author_id_match": True, "affiliations": ["Unknown Other Institute"]},
            },
        ]
        d_id, _d_name, _why = classify_primary_direction("GraspFlow: Dexterous Manipulation", contract)
        self.assertEqual(d_id, "robot_manipulation")
        audited = audit_author_candidates(raw_works, contract)
        plan = select_representative_works(audited, contract, index_total=3)
        self.assertEqual(plan.selected_work_ids, ["W1", "W2"])
        self.assertEqual(plan.held_ambiguous_count, 1)

        contribs, evs = extract_work_contributions_deterministic(
            Work(work_id="W1", title="GraspFlow: Dexterous Manipulation under Occlusion", year=2023, role="target")
        )
        self.assertEqual(contribs[0].name, "GraspFlow")
        self.assertIn("GraspFlow", contribs[0].aliases)
        self.assertEqual(len(evs), 1)

    def test_stratified_sampling_deduplicates_and_supplements(self) -> None:
        contract = _make_third_party_contract()
        target = Work(work_id="W1", title="GraspFlow: Dexterous Manipulation", authors=["Lin Chen"], year=2023, role="target")
        contribs = [Contribution(contribution_id="c1", work_id="W1", name="GraspFlow", aliases=["GraspFlow"])]
        raw_cits = [
            {"id": f"W10{i}", "title": f"GraspFlow Extension {i}" if i < 4 else f"Other Robotics Work {i}", "year": 2025, "cited_by_count": 20 - i, "authors": [f"Auth {i}"]}
            for i in range(10)
        ]
        # Add duplicate DOI row that must deduplicate BEFORE stratification
        raw_cits.append({"id": "W999", "title": "GraspFlow Extension 0", "year": 2025, "cited_by_count": 5, "authors": ["Auth 0"]})

        plan = sample_citations_for_target(
            target_work=target,
            contributions=contribs,
            raw_citing_rows=raw_cits,
            contract=contract,
            honor_registry=HonorAuditRegistry(),
        )
        self.assertEqual(plan.deduplicated_pool_count, 10)
        self.assertEqual(len(plan.initial_sample), 6)

        updated = decide_one_round_supplement(plan, attributable_verified_count=0, max_supplement=2)
        self.assertLessEqual(len(updated.supplement_sample), 2)
        self.assertTrue(len(updated.supplement_sample) >= 1)

    def test_contribution_grounding_handles_cover_page_pdf_abstract_on_page3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "cover_paper.pdf"
            pdf = pymupdf.open()
            p1 = pdf.new_page()
            p1.insert_text((50, 70), "Repository Cover Page\nArchive ID: rep-12345")
            p2 = pdf.new_page()
            p2.insert_text((50, 70), "License and submission notice.")
            p3 = pdf.new_page()
            p3.insert_text(
                (50, 70),
                "Abstract\nThis paper introduces the Dexterous Manipulation Control (DMC) framework. A prototype DMC system is evaluated.",
            )
            pdf.save(str(pdf_path))
            pdf.close()

            doc = parse_pdf_document(pdf_path, work_id="W1", version_id="ver:W1:2023")
            w = Work(work_id="W1", title="Dexterous Manipulation Control: A Practical Approach", year=2023, role="target")
            contribs, evs = extract_work_contributions_deterministic(w, doc, source_url="https://example.org/p.pdf")
            self.assertEqual(evs[0].locator.kind, "pdf_char_range")
            self.assertEqual(evs[0].locator.page, 3)
            self.assertIn("DMC", contribs[0].aliases)
            self.assertIn("DMC system", contribs[0].aliases)

        # Short all-caps acronyms (<=4 chars) must match case-sensitively so "HIS" never matches pronoun "his"
        self.assertFalse(text_mentions_any_alias("The author evaluated his dialogue system on benchmarks.", ["HIS"]))
        self.assertTrue(text_mentions_any_alias("The prototype HIS system scales to practical domains.", ["HIS"]))

    def test_llm_semantic_lead_selection_and_zero_adoption_supplement(self) -> None:
        contract = _make_third_party_contract()
        target = Work(work_id="W1", title="GraspFlow: Dexterous Manipulation", authors=["Lin Chen"], year=2023, role="target")
        contribs = [Contribution(contribution_id="c1", work_id="W1", name="GraspFlow", aliases=["GraspFlow"])]
        raw_cits = [
            {
                "id": f"W20{i}",
                "title": f"Robotic Policy Learning Study {i}",
                "year": 2025,
                "cited_by_count": 10 + i,
                "authors": [f"Researcher {i}"],
                "s2_contexts": ["We extend the kinematic solver introduced in [12] to bimanual tasks."] if i in {3, 5, 7} else [],
                "s2_intents": ["methodology"] if i in {3, 5, 7} else ["background"],
                "pdf_url": f"https://arxiv.org/pdf/2501.0000{i}.pdf",
            }
            for i in range(8)
        ]
        llm_payload = {
            "selected_leads": [
                {"citing_work_id": "W9999999", "predicted_role": "adopt_or_extend", "rationale": "Hallucinated ID must be dropped"},
                {"citing_work_id": "W205", "predicted_role": "adopt_or_extend", "rationale": "Extends kinematic solver"},
                {"citing_work_id": "W203", "predicted_role": "reuse_resource", "rationale": "Reuses bimanual setup"},
                {"citing_work_id": "W207", "predicted_role": "adopt_or_extend", "rationale": "Adapts solver"},
            ]
        }
        fake_resp = type(
            "R",
            (),
            {
                "model_dump": lambda self, mode="json": {
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(llm_payload)}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 40},
                }
            },
        )()
        fake_client = type(
            "C",
            (),
            {
                "chat": type("Ch", (), {"completions": type("Cp", (), {"create": staticmethod(lambda **kw: asyncio.sleep(0, result=fake_resp))})()})(),
                "close": staticmethod(lambda: asyncio.sleep(0)),
            },
        )()
        with tempfile.TemporaryDirectory() as tmp:
            ledger = StudyLedger(Path(tmp) / "lead.sqlite3")
            ledger.init_ephemeral_study("s_lead", BudgetConfig(max_llm_requests=5, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw = LLMGateway(GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")), ledger, study_id="s_lead", text_client=fake_client)  # type: ignore[arg-type]
            plan = asyncio.run(
                sample_citations_for_target_async(
                    target_work=target,
                    contributions=contribs,
                    raw_citing_rows=raw_cits,
                    contract=contract,
                    honor_registry=HonorAuditRegistry(),
                    gateway=gw,
                )
            )
        sampled_ids = {r.citing_work_id for r in plan.initial_sample}
        self.assertNotIn("W9999999", sampled_ids)
        contrib_picked = [r.citing_work_id for r in plan.initial_sample if r.sample_group == "contribution_lead"]
        self.assertEqual(contrib_picked, ["W205", "W203"])
        self.assertEqual([r.citing_work_id for r in plan.reserve_contribution_leads], ["W207"])

        # Even if baseline comparisons gave substantive_finding_edges_count=2, zero adoption/reuse triggers 1-round supplement!
        diag = SupplementDiagnosticInput(
            target_work_id="W1",
            initial_edges_total=6,
            readable_fulltext_count=5,
            attributable_published_edges_count=2,
            substantive_finding_edges_count=2,
            substantive_usage_or_reuse_edges_count=0,
            critique_or_negative_edges_count=0,
        )
        supp = decide_one_round_supplement(plan, diagnostic=diag, max_supplement=2)
        self.assertEqual([r.citing_work_id for r in supp.supplement_sample[:1]], ["W207"])
        self.assertIn("zero_substantive_adoption_or_reuse_in_initial_sample", supp.supplement_reason or "")

    def test_compiled_contract_graph_gate_rejects_homonyms_and_backfills_legacy_abstract_cache(self) -> None:
        base = _make_third_party_contract()
        compiled_seed = BackendScholarSeedConfig(
            name="Lin Chen",
            english_name="Lin Chen",
            affiliation="Massachusetts Institute of Technology",
            profile="https://example.edu/linchen",
            candidate_author_id="A1234567890",
            compiled_by_llm=True,
            compiled_work_directions={
                "W101": "robot_manipulation",
                "W102": "robot_manipulation",
                "W103": "embodied_navigation",
                "W104": "embodied_navigation",
                "W105": "robot_manipulation",
            },
        )
        compiled_contract = base.model_copy(
            update={
                "scholar_seed": compiled_seed,
                "scope": ScopeConfig(year_from=2014, year_to=2026, citation_cutoff_date="2026-12-01"),
                "disambiguation": base.disambiguation.model_copy(
                    update={
                        "known_institutions": [
                            InstitutionTenure(institution="Massachusetts Institute of Technology", aliases=["MIT CSAIL"], year_from=2019),
                            InstitutionTenure(institution="Carnegie Mellon University", aliases=["CMU RI"], year_from=2014, year_to=2018),
                            InstitutionTenure(institution="Omega Megacorp", aliases=[], year_from=2020, year_to=2024),
                        ]
                    }
                ),
            }
        )
        raw_works = [
            # Seed institution anchor (year=2019, MIT, co-author Maya Patel)
            {
                "id": "W101",
                "title": "Dexterous Grasping at MIT",
                "year": 2019,
                "cited_by_count": 300,
                "authors": ["Lin Chen", "Maya Patel"],
                "identity": {"author_id_match": True, "affiliations": ["Massachusetts Institute of Technology"]},
            },
            # Pre-seed prior PhD tenure (year=2016 <= 2019, CMU) -> MUST be confirmed!
            {
                "id": "W102",
                "title": "Early Robotic Grasping Primitives",
                "year": 2016,
                "cited_by_count": 250,
                "authors": ["Lin Chen", "PhD Advisor"],
                "identity": {"author_id_match": True, "affiliations": ["Carnegie Mellon University"]},
            },
            # Missing affiliation preprint in 2024 sharing seed co-author Maya Patel -> MUST be confirmed!
            {
                "id": "W103",
                "title": "Embodied Navigation Preprint",
                "year": 2024,
                "cited_by_count": 180,
                "authors": ["Maya Patel", "Lin Chen"],
                "identity": {"author_id_match": True, "affiliations": []},
            },
            # Merged-bucket homonym at Omega Megacorp in 2022 (> 2019) with 0 shared seed co-authors -> MUST be held_ambiguous!
            {
                "id": "W104",
                "title": "Industrial Navigation Homonym Paper",
                "year": 2022,
                "cited_by_count": 900,
                "authors": ["Other Person", "Lin Chen"],
                "identity": {"author_id_match": True, "affiliations": ["Omega Megacorp"]},
            },
            # Merged-bucket homonym with missing affiliation in 2023 (> 2019) and 0 shared seed co-authors -> MUST be held_ambiguous!
            {
                "id": "W105",
                "title": "Unrelated Manipulation Homonym Preprint",
                "year": 2023,
                "cited_by_count": 600,
                "authors": ["Stranger One", "Lin Chen"],
                "identity": {"author_id_match": True, "affiliations": []},
            },
        ]
        audited = {r.work_id: r for r in audit_author_candidates(raw_works, compiled_contract)}
        self.assertEqual(audited["W101"].audit_status, "confirmed")
        self.assertEqual(audited["W102"].audit_status, "confirmed")
        self.assertEqual(audited["W103"].audit_status, "confirmed")
        self.assertEqual(audited["W104"].audit_status, "held_ambiguous")
        self.assertEqual(audited["W105"].audit_status, "held_ambiguous")

        # Legacy metadata_abstracts cache lacking `authorships` must backfill when allow_network=True
        with tempfile.TemporaryDirectory() as tmp:
            m_dir = Path(tmp) / "metadata_abstracts"
            m_dir.mkdir(parents=True)
            (m_dir / "W555.json").write_text(json.dumps({"work_id": "W555", "abstract": "Legacy cached abstract"}), encoding="utf-8")

            def _fake_oa_get(url, params=None, timeout=20, headers=None):  # type: ignore[no-untyped-def]
                payload = {
                    "results": [
                        {
                            "id": "https://openalex.org/W555",
                            "title": "Citing Paper",
                            "abstract_inverted_index": {"Updated": [0], "abstract": [1]},
                            "ids": {"arxiv": "https://arxiv.org/abs/2405.12345"},
                            "locations": [],
                            "authorships": [
                                {
                                    "author": {"id": "https://openalex.org/A9", "display_name": "Clara Sterling"},
                                    "institutions": [{"display_name": "Johns Hopkins University"}],
                                    "raw_affiliation_strings": [],
                                }
                            ],
                        }
                    ]
                }
                return type("Resp", (), {"status_code": 200, "json": staticmethod(lambda: payload)})()

            rows = [{"id": "W555", "title": "Citing Paper"}]
            with unittest.mock.patch.dict("os.environ", {"AGENT_OFFLINE_ONLY": "0"}, clear=False):
                enr = enrich_citing_candidates_abstracts(rows, allow_network=True, cache_dir=Path(tmp), http_get=_fake_oa_get)
            self.assertEqual(enr.external_queries_used, 1)
            self.assertEqual(rows[0].get("arxiv_id"), "2405.12345")
            self.assertEqual(rows[0]["authorships_detail"][0]["institutions"], ["Johns Hopkins University"])

    def test_sampling_enforces_citation_cutoff_blind_exclusion_and_verified_honor_lead_gate(self) -> None:
        contract = _make_third_party_contract()
        target = Work(work_id="W1", title="GraspFlow: Dexterous Manipulation", authors=["Lin Chen"], year=2023, role="target")
        contribs = [Contribution(contribution_id="c1", work_id="W1", name="GraspFlow", aliases=["GraspFlow"])]
        reg = HonorAuditRegistry(
            records=[
                AuthoritativeHonorRecord(
                    person_id="p_unverified",
                    canonical_name="Unverified Scholar",
                    affiliation_keywords=["MIT"],
                    honor="IEEE Fellow",
                    awarded_at=None,
                    source_url="https://ieee.org",
                    source_locator="Candidate only",
                    verbatim_quote="",
                    quote_verified_against_source=False,
                    verification_status="candidate_lead_only",
                ),
                AuthoritativeHonorRecord(
                    person_id="p_verified",
                    canonical_name="Verified Fellow",
                    affiliation_keywords=["MIT"],
                    honor="IEEE Fellow",
                    awarded_at="2020",
                    source_url="https://ieee.org/fellows",
                    source_locator="IEEE Fellows 2020",
                    verbatim_quote="Verified Fellow (MIT) elevated to IEEE Fellow in 2020 for robotics.",
                    fact_summary="Verified Fellow (MIT) elevated to IEEE Fellow in 2020 for robotics.",
                    quote_verified_against_source=True,
                    source_page_sha256="3" * 64,
                    verification_status="verified_official",
                ),
            ]
        )
        raw_cits = [
            # Exceeds citation_cutoff_date (2026-12-01) -> MUST be excluded!
            {"id": "W_AFTER_CUTOFF", "title": "Future 2027 Paper", "year": 2027, "publication_date": "2027-01-15", "cited_by_count": 999, "authors": ["Verified Fellow"]},
            # Locked blind-test citing work -> MUST be excluded!
            {"id": "W_BLIND_LOCKED", "title": "Blind Locked Paper", "year": 2025, "publication_date": "2025-03-01", "cited_by_count": 800, "authors": ["Verified Fellow"]},
            # Unverified candidate_lead_only author -> MUST NOT enter honor_lead stratum!
            {"id": "W_UNVERIFIED_H", "title": "Paper by Candidate Lead", "year": 2025, "publication_date": "2025-04-01", "cited_by_count": 30, "authors": ["Unverified Scholar"]},
            # Verified official Fellow -> enters honor_lead stratum!
            {"id": "W_VERIFIED_H", "title": "Paper by Official Fellow", "year": 2025, "publication_date": "2025-05-01", "cited_by_count": 20, "authors": ["Verified Fellow"]},
            # Ordinary remainder paper
            {"id": "W_NORMAL", "title": "Ordinary Robotics Paper", "year": 2025, "publication_date": "2025-06-01", "cited_by_count": 10, "authors": ["Regular Author"]},
        ]
        plan = sample_citations_for_target(
            target_work=target,
            contributions=contribs,
            raw_citing_rows=raw_cits,
            contract=contract,
            honor_registry=reg,
            excluded_citing_work_ids={"W_BLIND_LOCKED"},
        )
        sampled_ids = {r.citing_work_id for r in plan.initial_sample}
        self.assertNotIn("W_AFTER_CUTOFF", sampled_ids)
        self.assertNotIn("W_BLIND_LOCKED", sampled_ids)
        self.assertEqual(plan.strata_pool_counts["honor_lead"], 1)
        by_id = {r.citing_work_id: r for r in plan.initial_sample}
        self.assertEqual(by_id["W_VERIFIED_H"].sample_group, "honor_lead")
        self.assertNotEqual(by_id["W_UNVERIFIED_H"].sample_group, "honor_lead")
        self.assertEqual(plan.abstract_enrichment_audit.get("cutoff_date_excluded_count"), 1)
        self.assertEqual(plan.abstract_enrichment_audit.get("locked_blind_excluded_count"), 1)


class TestLiteratureType(unittest.TestCase):
    """Three signals: work type, venue name, title. The shapes are the V3.1 rows that motivated them."""

    TKDE_SURVEY = "A Survey of Text-to-SQL in the Era of LLMs: Where Are We, and Where Are We Going?"
    FNT_MONOGRAPH = "User Simulation for Evaluating Information Access Systems"

    def test_three_signals_decide_survey_and_monograph(self):
        from agent.selection import literature_type

        # OpenAlex types both as `article`: the survey is caught by its title, the monograph only by its venue.
        self.assertEqual(
            literature_type(self.TKDE_SURVEY, work_type="article", source_name="IEEE Transactions on Knowledge and Data Engineering"), "survey"
        )
        self.assertEqual(
            literature_type(self.FNT_MONOGRAPH, work_type="article", source_name="Foundations and Trends in Information Retrieval"), "monograph"
        )
        self.assertEqual(literature_type(self.FNT_MONOGRAPH, work_type="article"), "research", "without the venue there is no signal")
        self.assertEqual(literature_type("Graph Neural Networks for Databases", source_name="ACM Computing Surveys"), "survey")
        self.assertEqual(literature_type("Speech Communication", work_type="review"), "survey")
        self.assertEqual(literature_type("Dialog State Tracking: A Tutorial", source_name="NeurIPS"), "survey")
        self.assertEqual(literature_type("Handbook of Dialog Systems", work_type="book"), "monograph")
        for title in (
            "Attention Is All You Need",
            "Speech Synthesis with Token-Wise Flow Matching",
            "Program Synthesis from Natural Language",
            "Does Peer Review Improve Papers?",
        ):
            self.assertEqual(literature_type(title, work_type="article", source_name="Proceedings of NeurIPS"), "research", title)

    def test_openalex_row_carries_the_signals_and_the_reserve_queue_reads_them(self):
        from agent.discovery import reserve_queue
        from agent.http_clients import _openalex_work_to_paper_dict
        from agent.selection import SampledCitationRow, TargetCitationSamplingPlan, row_literature_type

        def openalex(wid, title, venue):
            return {
                "id": f"https://openalex.org/{wid}", "type": "article", "title": title, "publication_year": 2024,
                "primary_location": {"source": {"display_name": venue}, "pdf_url": None}, "locations": [],
            }

        paper = _openalex_work_to_paper_dict(openalex("W4399631598", self.FNT_MONOGRAPH, "Foundations and Trends in Information Retrieval"))
        self.assertEqual((paper["work_type"], paper["source_name"]), ("article", "Foundations and Trends in Information Retrieval"))
        self.assertIsNone(_openalex_work_to_paper_dict({"id": "https://openalex.org/W1", "title": "T", "type": "article"})["source_name"])

        def row(cid, title, literature=None):
            return SampledCitationRow(
                citing_work_id=cid, title=title, year=2024, sample_group="remainder_random", selection_rationale="test", literature_type=literature
            )

        plan = TargetCitationSamplingPlan(
            target_work_id="W1", initial_sample=[], raw_recalled_count=0, deduplicated_pool_count=0, random_seed=1, strata_pool_counts={},
            reserve_remainder=[row("W9", self.FNT_MONOGRAPH, "monograph"), row("W3", "Primary research on a method"), row("W5", self.TKDE_SURVEY)],
        )
        self.assertEqual([r.citing_work_id for r in reserve_queue(plan)], ["W3", "W5", "W9"])
        # A row frozen before the venue was recorded falls back to its title.
        self.assertEqual(row_literature_type(row("W5", self.TKDE_SURVEY)), "survey")
        self.assertEqual(row_literature_type(row("W3", "Primary research on a method")), "research")
        old = row("W3", "Primary research").model_dump()
        old.pop("literature_type")
        self.assertIsNone(SampledCitationRow.model_validate(old).literature_type)

    def test_enrichment_backfills_work_type_and_source_name_from_legacy_cache(self):
        from agent.selection import literature_type

        with tempfile.TemporaryDirectory() as tmp:
            m_dir = Path(tmp) / "metadata_abstracts"
            m_dir.mkdir(parents=True)
            # Legacy cache has authorships + alternate_pdf_urls, but lacks `work_type` and `source_name`.
            (m_dir / "W4399631598.json").write_text(
                json.dumps(
                    {
                        "work_id": "W4399631598",
                        "abstract": "Cached monograph abstract.",
                        "arxiv_id": None,
                        "alternate_pdf_urls": [],
                        "authorships": [{"display_name": "K. Balog", "author_id": "A1", "orcid": None, "institutions": []}],
                        "checked_empty": False,
                    }
                ),
                encoding="utf-8",
            )
            # Complete new cache record already carries `work_type` and `source_name`.
            (m_dir / "W9999000001.json").write_text(
                json.dumps(
                    {
                        "work_id": "W9999000001",
                        "abstract": "Survey abstract.",
                        "arxiv_id": None,
                        "alternate_pdf_urls": [],
                        "authorships": [],
                        "work_type": "review",
                        "source_name": "ACM Computing Surveys",
                        "checked_empty": False,
                    }
                ),
                encoding="utf-8",
            )

            # 1. Offline: reads legacy + new cache cleanly without network; new record populates fields on row.
            rows_off = [
                {"id": "W4399631598", "title": self.FNT_MONOGRAPH},
                {"id": "W9999000001", "title": "Graph Systems"},
            ]
            enr_off = enrich_citing_candidates_abstracts(rows_off, allow_network=False, cache_dir=Path(tmp))
            self.assertEqual(enr_off.external_queries_used, 0)
            self.assertEqual(literature_type(rows_off[0]["title"], work_type=rows_off[0].get("work_type"), source_name=rows_off[0].get("source_name")), "research")
            self.assertEqual(literature_type(rows_off[1]["title"], work_type=rows_off[1].get("work_type"), source_name=rows_off[1].get("source_name")), "survey")

            # 2. Online: only the legacy record lacking `work_type`/`source_name` is refreshed; complete record is skipped.
            queried_filters: list[str] = []

            def _fake_oa_get(url, params=None, timeout=20, headers=None):
                queried_filters.append(str((params or {}).get("filter") or ""))
                payload = {
                    "results": [
                        {
                            "id": "https://openalex.org/W4399631598",
                            "type": "article",
                            "title": self.FNT_MONOGRAPH,
                            "abstract_inverted_index": {"Monograph": [0], "abstract": [1]},
                            "primary_location": {"source": {"display_name": "Foundations and Trends in Information Retrieval"}},
                            "locations": [],
                            "ids": {},
                            "authorships": [{"author": {"id": "https://openalex.org/A1", "display_name": "K. Balog"}, "institutions": [], "raw_affiliation_strings": []}],
                        }
                    ]
                }
                return type("Resp", (), {"status_code": 200, "json": staticmethod(lambda: payload)})()

            rows_on = [
                {"id": "W4399631598", "title": self.FNT_MONOGRAPH},
                {"id": "W9999000001", "title": "Graph Systems"},
            ]
            with unittest.mock.patch.dict("os.environ", {"AGENT_OFFLINE_ONLY": "0"}, clear=False):
                enr_on = enrich_citing_candidates_abstracts(rows_on, allow_network=True, cache_dir=Path(tmp), http_get=_fake_oa_get)
                self.assertEqual(enr_on.external_queries_used, 1)
                self.assertEqual(queried_filters, ["openalex:W4399631598"])
                self.assertEqual(rows_on[0]["work_type"], "article")
                self.assertEqual(rows_on[0]["source_name"], "Foundations and Trends in Information Retrieval")
                self.assertEqual(
                    literature_type(rows_on[0]["title"], work_type=rows_on[0].get("work_type"), source_name=rows_on[0].get("source_name")),
                    "monograph",
                )
                # Second online call hits refreshed cache with zero queries.
                rows_on2 = [{"id": "W4399631598", "title": self.FNT_MONOGRAPH}]
                enr_on2 = enrich_citing_candidates_abstracts(rows_on2, allow_network=True, cache_dir=Path(tmp), http_get=_fake_oa_get)
                self.assertEqual(enr_on2.external_queries_used, 0)
                self.assertEqual(rows_on2[0]["source_name"], "Foundations and Trends in Information Retrieval")


if __name__ == "__main__":
    unittest.main()
