"""Offline, synthetic regressions for acquisition, independent probing and display."""

from __future__ import annotations

import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from agent.acquisition import acquire_and_register_work_material
from agent.contracts import CitationEdge, DateRange, Evidence, EvidenceBundleExport, EvidenceLocator, Work, WorkVersion
from agent.discovery import (
    identity_keys,
    validate_exploration,
    lookup_reference,
    plan_exploration,
    reference_signals,
    reference_title,
    trace_leads,
)
from agent.ecosystem import repository_direction
from agent.experiments import run_deterministic_retraction_experiment, run_exploration_retraction_experiment
from agent.honors import (
    AuthoritativeHonorRecord,
    HonorAuditRegistry,
    audit_person_attributions_for_version,
    _independent_page,
)
from agent.http_clients import fetch_bibliographic_open_urls
from agent.impact import project
from agent.preview import build_preview
from agent.run import run_study_async, replay
from agent.selection import (
    classify_author_overlap,
    classify_chronology,
    SampledCitationRow,
    TargetCitationSamplingPlan,
)
from agent.sources import ZeroConfigScholarSeed
from agent.tests.test_honors import _make_audit_pages
from agent.tests.test_selection_and_sampling import _make_third_party_contract

TITLE = "Reliable control for a flexible robot"


class TestEvidencePolicy(TestCase):
    def test_roster_alias_requires_unique_identity_and_affiliation(self):
        record = AuthoritativeHonorRecord(
            person_id="one",
            canonical_name="Amy Liu",
            name_aliases=["A. R. Liu"],
            affiliation_keywords=["Delta Institute"],
            honor="ACL Fellow",
            awarded_at="2021",
            source_url="https://example.org/roster",
            source_locator="Directory 2021",
            verbatim_quote="Amy Liu elected ACL Fellow in 2021.",
            quote_verified_against_source=True,
            source_page_sha256="a" * 64,
        )

        def check(records, aff, date=None):
            return audit_person_attributions_for_version(
                edge=CitationEdge(edge_id="e", target_work_id="W1", citing_work_id="W2"),
                citing_work=Work(
                    work_id="W2", title="Paper", authors=["A. R. Liu"], role="citing", year=2025
                ),
                citing_version=WorkVersion(version_id="v1", work_id="W2", date_range=date or DateRange()),
                version_date_evidence_id=None,
                audit_pages=_make_audit_pages(f"Paper\nAmy Liu\n{aff}\nAbstract"),
                honor_registry=HonorAuditRegistry(records=records),
            )[1]

        self.assertFalse(check([record], "Other College"))
        self.assertFalse(check([record, record.model_copy(update={"person_id": "two"})], "Delta Institute"))
        self.assertEqual(check([record], "Delta Institute")[0].temporal_relation, "unknown_award_date")
        self.assertEqual(
            check(
                [record],
                "Delta Institute",
                DateRange(date_from="2020-01-01", date_to="2020-01-01", date_basis="exact_day"),
            )[0].temporal_relation,
            "subsequent_to_version",
        )

    def test_body_name_does_not_count_as_byline(self):
        from agent.honors import _locate_author_on_page1
        pages = _make_audit_pages("A Paper\nAda Curry\nAbstract\nWe cite Ada Cur in this paper.")
        self.assertIsNone(_locate_author_on_page1("Ada Cur", pages))
        self.assertIsNotNone(_locate_author_on_page1("Ada Curry", pages))

    def test_primary_source_only(self):
        for provider in (
            "wikipedia_extract",
            "wikidata_reference_url",
            "serper_web_search",
            "openalex_author_profile",
        ):
            self.assertFalse(
                _independent_page({"provider": provider, "source_url": "https://example.org"}, None)
            )
        self.assertFalse(
            _independent_page(
                {"provider": "society_directory", "source_url": "https://example.org/x#1"},
                "https://example.org/x",
            )
        )

    def test_uncertain_overlap_preprint_and_dependency(self):
        target = Work(work_id="W1", role="target", title=TITLE, authors=["Amy Liu"])
        author = Work(work_id="W2", role="citing", title="New work", authors=["A. Liu"])
        self.assertEqual(classify_author_overlap(target, author, ["Amy Liu"]), "unknown")
        day = DateRange(date_from="2022-01-01", date_to="2022-01-01", date_basis="exact_day")
        later = DateRange(date_from="2024-01-01", date_to="2024-01-01", date_basis="exact_day")
        self.assertEqual(
            classify_chronology(target_published_range=later, target_preprint_range=day, citing_range=day),
            "undetermined",
        )
        repo = {"category": "community_derivative_or_adoption", "rationale_zh": "代表作使用的外部评测基准"}
        self.assertEqual(repository_direction(repo), "upstream")
        self.assertEqual(repository_direction({**repo, "rationale_zh": "归属不清"}), "uncertain")


class TestDiscovery(TestCase):
    @patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"})
    def test_title_lookup_filters_and_offline(self):
        def get(*a, **kw):
            hits = [
                {"info": dict(title=t, year=y, ee=u)}
                for t, y, u in [
                    (TITLE + ".", 2020, "https://aclanthology.org/P20-1001/"),
                    (TITLE, 2010, "https://aclanthology.org/P10-1001/"),
                    (TITLE, 2020, "https://unsupported.invalid/abc.pdf"),
                    ("Other work", 2020, "https://aclanthology.org/P20-1002/"),
                ]
            ]
            return NS(status_code=200, json=lambda: {"result": {"hits": {"hit": hits}}})

        result = fetch_bibliographic_open_urls(TITLE, 2020, http_get=get, allow_network=True)
        self.assertEqual([r[0] for r in result[0]], ["https://aclanthology.org/P20-1001.pdf"])
        self.assertEqual(fetch_bibliographic_open_urls(TITLE, 2020, http_get=self.fail)[1], None)

    @patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"})
    def test_bad_openalex_download_does_not_suppress_later_providers(self):
        work = Work(
            work_id="W123", title=TITLE, authors=["L. Lin"], role="citing", source_ids={"doi": "10.1234/ex"}
        )
        with TemporaryDirectory() as tmp, patch(
            "agent.acquisition.fetch_openalex_work_locations",
            return_value=([("https://arxiv.org/pdf/2112.12345", "preprint", "source")], 200, "ok"),
        ), patch(
            "agent.acquisition.download_authorized_open_pdf",
            return_value=(None, {"outcome": "invalid_pdf_response"}),
        ), patch(
            "agent.acquisition.fetch_unpaywall_open_pdf_by_doi", return_value=([], 404, "none")
        ) as upw, patch(
            "agent.acquisition.fetch_s2_open_pdf_by_doi", return_value=([], 404, "none")
        ) as s2, patch(
            "agent.acquisition.fetch_arxiv_open_pdf_by_title", return_value=([], 200, "none")
        ) as arx, patch(
            "agent.acquisition.fetch_openreview_open_pdf_by_title", return_value=([], 200, "none")
        ) as orv, patch(
            "agent.acquisition.fetch_bibliographic_open_urls", return_value=([], 200, "none")
        ) as db:
            result = acquire_and_register_work_material(work, cache_dir=Path(tmp), allow_network=True)
            self.assertEqual(result.external_queries_used, 6)
            self.assertNotEqual(result.access_status, "ok")
            upw.assert_called_once()
            s2.assert_called_once()
            arx.assert_called_once()
            orv.assert_called_once()
            db.assert_called_once()

    def test_same_page_marker_and_primary_reference_only(self):
        self.assertEqual(list(reference_signals("A [12] challenges B [7].")), [("12",)])
        self.assertEqual(list(reference_signals("Lee et al. (2022) extends a baseline.")), [("Lee", "2022")])
        self.assertEqual(reference_title("Lee. 2022. " + TITLE + ". In Advances."), TITLE)
        self.assertIsNone(reference_title("Fig. 2 a graph"))
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "p"
            f.write_bytes(b"sample")
            digest = sha256(f.read_bytes()).hexdigest()
            ev = NS(
                evidence_id="k",
                kind="body",
                verified=True,
                quote="Project [12] uses a method [7].",
                work_id="W2",
                content_sha256=digest,
                version_id="v",
            )
            claim = NS(edge_id="e", status="published", support_sets=[["k"]])
            edge = NS(edge_id="e", binding="bound", target_work_id="W1", citing_work_id="W2")
            ref = NS(
                raw_text="[12] Lee. “" + TITLE + ".”",
                page=5,
                base_year=2022,
                ref_number="12",
                first_author_surname="Lee",
                year_label="2022",
            )
            with patch("agent.discovery.parse_pdf_document"), patch(
                "agent.discovery.parse_references", return_value=[ref]
            ):

                def leads():
                    return trace_leads([claim], {"e": edge}, [ev], {digest: f})

                self.assertEqual(leads()[0]["title"], TITLE)
                f.write_bytes(b"wrong")
                self.assertEqual(leads()[0]["status"], "hash_mismatch")
                edge.binding = "ambiguous"
                self.assertEqual(leads(), [])

    @patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"})
    def test_metadata_search_abstains_on_ambiguity(self):
        row = dict(
            id="W2",
            publication_year=2022,
            title=TITLE,
            authorships=[{"author": {"display_name": "T Farmer"}}],
        )
        lead = dict(title=TITLE, year=2022, first_author="farmer")

        def match(rows, **lead_changes):
            return lookup_reference(
                {**lead, **lead_changes},
                allow_network=True,
                http_get=lambda *a, **kw: NS(status_code=200, json=lambda: {"results": rows}),
            )

        self.assertEqual(match([row])[0]["id"], "W2")
        self.assertIsNone(match([row, {**row, "id": "W3"}])[0])
        self.assertIsNone(match([{**row, "title": "Another paper"}])[0])
        dup_row = dict(
            id="W4385569961",
            publication_year=2023,
            title="G3R: A Graph-Guided Generate-and-Rerank Framework for Complex and Cross-domain Text-to-: A Graph-Guided Generate-and-Rerank Framework for Complex and Cross-domain Text-to-SQL Generation",
            authorships=[{"author": {"display_name": "Y Xiang"}}],
        )
        g3r_lead = dict(
            title="G3r: A graph-guided generate-and-rerank framework for complex and cross-domain text-tosql generation",
            year=2023,
            first_author="xiang",
        )
        matched_g3r, status_g3r = lookup_reference(
            g3r_lead,
            allow_network=True,
            http_get=lambda *a, **kw: NS(status_code=200, json=lambda: {"results": [dup_row]}),
        )
        self.assertEqual(status_g3r, "matched")
        self.assertEqual(matched_g3r["id"], "W4385569961")

    @patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"})
    def test_reference_lookup_needs_author_year_and_a_title_segment(self):
        english = dict(
            id="W5",
            publication_year=2021,
            title="Automatic Speech Recognition for English Children",
            authorships=[{"author": {"display_name": "A Baevski"}}],
        )
        french = {**english, "id": "W6", "title": "Automatic Speech Recognition for French Children"}

        def search(rows, **lead_changes):
            lead = dict(title="Automatic Speech Recognition for English Children", year=2021, first_author="baevski")
            row, status = lookup_reference(
                {**lead, **lead_changes},
                allow_network=True,
                http_get=lambda *a, **kw: NS(status_code=200, json=lambda: {"results": rows}),
            )
            return (row["id"] if row else None), status

        # A near-identical title is not a match: no token-overlap fallback remains.
        self.assertEqual(search([french]), (None, "ambiguous_or_missing_metadata"))
        self.assertEqual(search([english]), ("W5", "matched"))
        self.assertEqual(search([english], first_author="lee"), (None, "ambiguous_or_missing_metadata"))
        self.assertEqual(search([english], year=2019), (None, "ambiguous_or_missing_metadata"))
        self.assertEqual(search([english], year=2022), ("W5", "matched"))
        # A lead without a parsed first author cannot be confirmed and is not accepted.
        self.assertEqual(search([english], first_author=""), (None, "ambiguous_or_missing_metadata"))

        lead = dict(title="Automatic Speech Recognition for English Children", year=2021, first_author="baevski")
        lookup_reference(lead, allow_network=True, http_get=lambda *a, **kw: NS(status_code=200, json=lambda: {"results": [french]}))
        self.assertEqual(lead["lookup"]["method"], "first_author+year_within_1+title_segment")
        self.assertEqual(lead["lookup"]["candidates"][0]["id"], "W6")
        self.assertFalse(lead["lookup"]["candidates"][0]["three_fields_ok"])

        # Same author, same year, same main title, different subtitle (`Part I` vs `Part II` / distinct subtitles) MUST be rejected.
        part1 = dict(
            id="W7",
            publication_year=2022,
            title="Neural Dialog State Tracking: Part I - Representation Learning",
            authorships=[{"author": {"display_name": "A Baevski"}}],
        )
        part2 = {**part1, "id": "W8", "title": "Neural Dialog State Tracking: Part II - Policy Optimization"}
        alt_sub = {**part1, "id": "W9", "title": "Neural Dialog State Tracking: A Large-Scale Benchmark"}
        lead_p1 = dict(title="Neural Dialog State Tracking: Part I - Representation Learning", year=2022, first_author="baevski")
        self.assertEqual(
            lookup_reference(lead_p1, allow_network=True, http_get=lambda *a, **kw: NS(status_code=200, json=lambda: {"results": [part2]})),
            (None, "ambiguous_or_missing_metadata"),
        )
        self.assertEqual(
            lookup_reference(lead_p1, allow_network=True, http_get=lambda *a, **kw: NS(status_code=200, json=lambda: {"results": [alt_sub]})),
            (None, "ambiguous_or_missing_metadata"),
        )
        self.assertEqual(
            lookup_reference(lead_p1, allow_network=True, http_get=lambda *a, **kw: NS(status_code=200, json=lambda: {"results": [part1, part2]}))[0]["id"],
            "W7",
        )

    def test_reference_link_is_re_resolved_in_the_parent_pdf(self):
        entry = NS(
            raw_text="[73] Y. Xiang, Q.-W. Zhang, X. Zhang, and et al., “G3r: A graph-guided generate-and-rerank "
            "framework for complex and cross-domain text-tosql generation,” in Findings of ACL , 2023.",
            page=19,
            base_year=2023,
            ref_number="73",
            first_author_surname="xiang",
            year_label="2023",
        )
        work = dict(
            work_id="W4385569961",
            title="G3R: A Graph-Guided Generate-and-Rerank Framework for Complex and Cross-domain Text-to-: A Graph-Guided "
            "Generate-and-Rerank Framework for Complex and Cross-domain Text-to-SQL Generation",
            authors=["Yanzheng Xiang", "Qianwen Zhang"],
            year=2023,
        )
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "p"
            f.write_bytes(b"sample")
            digest = sha256(f.read_bytes()).hexdigest()
            parent = Evidence(
                evidence_id="ev:body:p",
                kind="body",
                work_id="W9",
                version_id="v9",
                verified=True,
                quote="Project [73] uses a method [7].",
                content_sha256=digest,
                locator=EvidenceLocator(kind="pdf_char_range", page=3),
            )
            edge = CitationEdge(edge_id="edge:W1<-W9", target_work_id="W1", citing_work_id="W9")
            bundle = NS(edges=[edge], evidence=[parent], works=[NS(work_id="W1", role="target")])
            lead = dict(
                edge_id="edge:W1<-W9",
                target_id="W1",
                evidence_id="ev:body:p",
                marker=["73"],
                source_sha256=digest,
                status="queued",
            )
            record = dict(target_id="W1", citing_work_id="W4385569961", source="reference", parent_evidence_id="ev:body:p",
                          stop="budget_exhausted", work=work)

            def check(data, paths):
                with patch("agent.discovery.parse_pdf_document"), patch("agent.discovery.parse_references", return_value=[entry]):
                    return validate_exploration(data, bundle, paths_by_sha=paths)["W4385569961"]

            data = dict(included_in_metrics=False, cohort="exploratory", cap_per_target=3, leads=[lead], results=[record])
            self.assertEqual(check(data, {digest: f}), dict(status="verified", error_kind=None, detail=""))
            # Without a PDF cache the link is reported, not silently passed.
            self.assertEqual(check(data, None)["status"], "not_reverified")
            self.assertEqual(check(data, None)["error_kind"], "cache_missing")
            self.assertEqual(check(data, {})["error_kind"], "missing_pdf")

            # A replaced marker, title, year and entry content contradict the parent PDF.
            tampered = dict(
                data,
                leads=[{**lead, "marker": ["999"], "title": "A different paper: nothing in common with the entry",
                        "year": 2015, "reference": "[999] A. Nother, A different paper, 2015."}],
            )
            with self.assertRaises(ValueError):
                check(tampered, {digest: f})
            # An entry that resolves but contradicts the matched work record is a bibliographic mismatch.
            other_work = {**record, "work": {**work, "authors": ["Someone Else", "Qianwen Zhang"]}}
            with self.assertRaises(ValueError):
                check({**data, "results": [other_work]}, {digest: f})
            # A result naming a parent marker that no lead holds is unlinked.
            with self.assertRaises(ValueError):
                check({**data, "results": [{**record, "parent_marker": ["42"]}]}, {digest: f})

            # Swapping parent evidence from E047 (contains `[73]`) to another body quote E048 in the same PDF
            # that lacks `[73]` MUST be rejected even though work_id, edge_id, and content_sha256 match.
            unrelated_parent = Evidence(
                evidence_id="ev:body:e048",
                kind="body",
                work_id="W9",
                version_id="v9",
                verified=True,
                quote="This unrelated sentence from the same PDF mentions only [12] and never cites the traced work.",
                content_sha256=digest,
                locator=EvidenceLocator(kind="pdf_char_range", page=4),
            )
            bundle_two = NS(edges=[edge], evidence=[parent, unrelated_parent], works=[NS(work_id="W1", role="target")])
            swapped_data = dict(
                data,
                leads=[{**lead, "evidence_id": "ev:body:e048"}],
                results=[{**record, "parent_evidence_id": "ev:body:e048", "parent_marker": ["73"]}],
            )
            with patch("agent.discovery.parse_pdf_document"), patch("agent.discovery.parse_references", return_value=[entry]):
                with self.assertRaises(ValueError):
                    validate_exploration(swapped_data, bundle_two, paths_by_sha={digest: f})
                with self.assertRaises(ValueError):
                    validate_exploration(swapped_data, bundle_two, paths_by_sha=None)
                from agent.discovery import verify_reference_links

                with self.assertRaises(ValueError):
                    verify_reference_links(
                        swapped_data,
                        {"ev:body:p": parent, "ev:body:e048": unrelated_parent},
                        {digest: f},
                    )

    @patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"})
    def test_isolation_time_budget_and_order(self):
        raw = {
            "W1": {
                str(i): dict(title=f"Paper {i}", id=str(i), year=2030 if i == 4 else 2022)
                for i in range(2, 8)
            }
        }
        reserve = [
            SampledCitationRow(
                citing_work_id=k,
                title=r["title"],
                sample_group="remainder_random",
                year=r["year"],
                selection_rationale="random",
            )
            for k, r in raw["W1"].items()
        ]
        plan = TargetCitationSamplingPlan(
            target_work_id="W1",
            initial_sample=[],
            reserve_remainder=reserve,
            random_seed=42,
            raw_recalled_count=6,
            deduplicated_pool_count=6,
            strata_pool_counts={},
        )

        def run(budget):
            return asyncio.run(
                plan_exploration(
                    plans={"W1": plan},
                    raw=raw,
                    works={"2": NS(title="Paper 2")},
                    excluded={"3"},
                    cutoff="2025-12-01",
                    cap=2,
                    allow_network=True,
                    reserve_query=lambda: budget,
                    leads=[dict(status="pending_lookup", evidence_id="k", target_id="W1", title=TITLE)],
                    lookup=lambda *a, **kw: (dict(id="W33", title=TITLE, year=2021), "matched"),
                )
            )

        self.assertEqual([q["row"]["id"] for q in run(True)["queue"]], ["W33", "5"])
        self.assertEqual([q["row"]["id"] for q in run(False)["queue"]], ["5", "6"])
        self.assertEqual(len(plan.reserve_remainder), 6)

    def test_lock_metadata_blocks_alternate_ids(self):
        self.assertTrue(
            identity_keys({"doi": "https://doi.org/10.1111/TEST"}) & identity_keys({"doi": "10.1111/test"})
        )
        self.assertTrue(
            identity_keys({"pdf_url": "https://arxiv.org/pdf/2401.10101v2"})
            & identity_keys({"arxiv_id": "2401.10101v4"})
        )
        self.assertTrue(
            identity_keys({"title": "The Long Title: A New Method"})
            & identity_keys({"title": "the long title - a new method"})
        )

    def test_impact_snapshot_invariants(self):
        from agent.audit import REPO_ROOT

        source = REPO_ROOT / "outputs/sjtu_yukai_20261219_final_complete/agent/snap_20261219T025416Z"
        bundle = EvidenceBundleExport.model_validate_json((source / "evidence.json").read_bytes())
        impact = project(bundle, json.loads((source / "ecosystem.json").read_bytes()))
        self.assertEqual(len(impact["edges"]), 45)
        self.assertEqual(len(impact["claims"]), 52)
        self.assertEqual(impact["direction_counts"], {"official": 2, "upstream": 1, "downstream": 1})
        self.assertEqual([impact["counts"][k]["tier12"] for k in ("all", "non_self", "strict")], [6, 5, 3])
        self.assertEqual(impact["counts"]["all"]["limitation_flag"], 10)
        self.assertEqual(impact["counts"]["all"]["semantic_negative"], 2)
        self.assertTrue(
            all(
                not a["award_year"]
                for a in impact["attributions"].values()
                if a["source_status"] == "independent_source_required"
            )
        )
        self.assertTrue(
            all(
                r["tier"] == 3
                for r in impact["claims"].values()
                if r["path"] in {"inspiration", "reported_use", "joint_limit", "prior_rank"}
            )
        )

    def test_isolated_synthetic_study_and_resume(self):
        contract = _make_third_party_contract()
        contract.citation_sampling.max_supplement_pairs_per_work = 0
        seed = ZeroConfigScholarSeed(
            name=contract.scholar_seed.name, affiliation=contract.scholar_seed.affiliation
        )
        works = [
            dict(
                id="W1",
                title="Dexterous manipulation by robots",
                authors=[seed.name],
                year=2022,
                cited_by_count=50,
                identity=dict(author_id_match=True, affiliations=["MIT CSAIL"]),
            )
        ]
        citations = [
            dict(id=f"W{i}", title=f"Follow up study of manipulators {i}", year=2024, authors=["B Liu"])
            for i in range(50, 60)
        ]
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "1"}), patch(
            "agent.run.compile_study_contract_with_llm_async", return_value=contract
        ), patch("agent.run.ScholarMaterialAdapter") as adapter, patch(
            "agent.run.extract_work_contributions_async", return_value=([], [])
        ):
            tools = adapter.return_value
            tools.get_author_papers.return_value = {"works": works}
            tools.get_citations.return_value = {"citing": citations}
            tools.get_seed_metadata.return_value = {}
            tools.load_shared_snippets_by_citing.return_value = {}
            tools.get_recorded_upstream_run_ids.return_value = []
            args = dict(
                study_id="synthetic",
                output_root=tmp,
                source_mode="offline",
                allow_pdf_network=False,
                cache_dir=Path(tmp) / "cache",
                gateway_client=NS(),
                zero_config_seed=seed,
                explore_per_target=2,
            )
            result = asyncio.run(run_study_async(**args))
            folder = Path(result.snapshot_dir)

            def read(name):
                return json.loads((folder / name).read_text())

            discovery = read("exploration.json")
            self.assertEqual(len(discovery["results"]), 2)
            self.assertFalse(discovery["included_in_metrics"])
            self.assertEqual(result.total_edges, 6)
            bundle = EvidenceBundleExport.model_validate(read("evidence.json"))
            self.assertEqual(project(bundle), read("impact.json"))
            with self.assertRaises(ValueError):
                validate_exploration({**discovery, "included_in_metrics": True}, bundle)
            with self.assertRaises(ValueError):
                validate_exploration({**discovery, "results": discovery["results"][:1] * 2}, bundle)
            with self.assertRaises(ValueError):
                validate_exploration(
                    {**discovery, "leads": [dict(edge_id="missing", evidence_id="bad")]}, bundle
                )
            self.assertTrue(
                set(w.work_id for w in bundle.works).isdisjoint(
                    r["citing_work_id"] for r in discovery["results"]
                )
            )
            self.assertTrue(
                replay("synthetic", result.snapshot_id, output_root=tmp, offline=True).manifest_valid
            )
            with self.assertRaises(FileExistsError):
                asyncio.run(run_study_async(**args))
            with self.assertRaises(ValueError):
                build_preview(folder, folder / "inside", pdf=False)
            with patch("agent.run.datetime") as dt:
                dt.now.return_value.strftime.return_value = "snap_synthetic_resume"
                resumed = asyncio.run(run_study_async(**args, is_resume=True))
            saved = json.loads((Path(resumed.snapshot_dir) / "exploration.json").read_text())
            self.assertEqual(saved["results"], discovery["results"])


class TestExplorationRetraction(TestCase):
    """`run-retraction --exploration`: three triggers per exploration result, each outcome computed."""

    @staticmethod
    def _snapshot(root):
        """A frozen snapshot with two formal claims and one exploration claim resting on first-hand evidence."""
        target, formal, discovered = "W1", "W9", "W5"
        formal_version, discovered_version = "arXiv:2401.00001v1", "arXiv:2402.00002v1"

        def ev(eid, kind, work, version, quote, page=1):
            locator = (
                EvidenceLocator(kind="pdf_char_range", page=page, char_start=10, char_end=10 + len(quote))
                if kind != "date"
                else EvidenceLocator(kind="metadata_record", note="test")
            )
            return Evidence(evidence_id=eid, kind=kind, work_id=work, version_id=version, locator=locator, quote=quote)

        def edge(citing, version):
            return CitationEdge(
                edge_id=f"edge:{target}<-{citing}", target_work_id=target, citing_work_id=citing, version_ids=[version],
                access="ok", binding="bound", chronology="strict_post_publication", overlap="no_overlap_found",
            )

        def claim(edge_id, number, semantics, support):
            from agent.contracts import VerificationRecord, project_semantics_to_legacy

            claim_id = f"claim:{edge_id}:{number}"
            action, sentiment, sentiment_target = project_semantics_to_legacy(semantics)
            return dict(
                claim_id=claim_id, edge_id=edge_id, subject="Citing work", action=action, object=semantics.object,
                scope=semantics.scope, sentiment=sentiment, sentiment_target=sentiment_target, text="该论文引用了目标工作。",
                support_sets=[support], semantics=semantics.model_dump(mode="json"), status="published", reason="supported_by_set_0",
                review=[VerificationRecord(target_object_id=claim_id, layer="L4_semantic", check_name="debiased_l4_verifier",
                                           verdict="SUPPORTED", reason="supported").model_dump(mode="json")],
            )

        def support(stem, *names):
            return [f"ev:contrib:{target}:1", f"ev:date:{stem}", f"ev:ref:{stem}:1", *(f"ev:body:{stem}:{n}" for n in names)]

        from agent.contracts import CitationSemantics, Claim

        formal_stem, discovered_stem = f"{target}<-{formal}", f"{target}<-{discovered}"
        parent, other = f"ev:body:{formal_stem}:parent", f"ev:body:{formal_stem}:other"
        mention = CitationSemantics(object="The target method", operation="discuss", purpose="literature_context", modification="not_applicable")
        formal_claims = [
            Claim.model_validate(claim(f"edge:{formal_stem}", n, mention, support(formal_stem, name)))
            for n, name in ((1, "parent"), (2, "other"))
        ]
        primary = [
            ev(f"ev:date:{discovered_stem}", "date", discovered, discovered_version, f"version={discovered_version} date_range=2024-01-01..2024-01-01"),
            ev(f"ev:ref:{discovered_stem}:1", "reference_entry", discovered, discovered_version, "[3] A. Author. The target method, 2020.", page=9),
            ev(f"ev:body:{discovered_stem}:1", "body", discovered, discovered_version, "The target method [3] is discussed as related work."),
        ]
        discovered_claim = claim(f"edge:{discovered_stem}", 1, mention, support(discovered_stem, "1"))
        bundle = EvidenceBundleExport(
            study_id="synthetic", snapshot_id="snap",
            works=[Work(work_id=target, title="Target", role="target"), Work(work_id=formal, title="Formal", role="citing")],
            versions=[WorkVersion(version_id=formal_version, work_id=formal)],
            edges=[edge(formal, formal_version)],
            evidence=[
                ev(f"ev:contrib:{target}:1", "work_contribution", target, "ver:W1:2020", "The target method is introduced."),
                ev(f"ev:date:{formal_stem}", "date", formal, formal_version, f"version={formal_version} date_range=2024-01-01..2024-01-01"),
                ev(f"ev:ref:{formal_stem}:1", "reference_entry", formal, formal_version, "[3] A. Author. The target method, 2020.", page=9),
                ev(parent, "body", formal, formal_version, "The target method [3] is the backbone of our system."),
                ev(other, "body", formal, formal_version, "The target method [3] was evaluated on benchmark B."),
            ],
            claims=formal_claims,
        )
        exploration = dict(
            cohort="exploratory", included_in_metrics=False, cap_per_target=3, leads=[],
            results=[
                dict(target_id=target, citing_work_id=discovered, source="reserve", parent_evidence_id=None, stop="submitted_grounded_findings",
                     edge=edge(discovered, discovered_version).model_dump(mode="json"), claims=[discovered_claim], attributions=[],
                     evidence=[e.model_dump(mode="json") for e in primary], version=WorkVersion(version_id=discovered_version, work_id=discovered).model_dump(mode="json")),
                dict(target_id=target, citing_work_id="W7", source="reserve", parent_evidence_id=None, stop="budget_exhausted", claims=[], attributions=[]),
            ],
        )
        folder = Path(root) / "synthetic" / "agent" / "snap"
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps({"architecture": "clean_tool_calling", "experiment_mode": "full_agent", "honor_source_policy": "independent_v1"}))
        (folder / "evidence.json").write_text(bundle.model_dump_json())
        (folder / "exploration.json").write_text(json.dumps(exploration))
        return folder, exploration, parent

    def test_triggers_report_what_actually_depends_on_each_evidence(self):
        from agent.__main__ import main as cli_main

        with TemporaryDirectory() as tmp:
            folder, exploration, parent = self._snapshot(tmp)

            # Reserve-pool results have no parent evidence: only the first-hand trigger can withdraw.
            report = run_exploration_retraction_experiment(folder, output_path=Path(tmp) / "reserve.json")
            self.assertEqual((report.results_tested, report.triggers_fired), (1, 1), "a budget stop without findings is not a result")
            (result,) = report.results
            triggers = {t.trigger: t for t in result.triggers}
            self.assertIs(triggers["parent_evidence_retraction"].lead_source_valid, None)
            self.assertIs(triggers["bibliographic_mismatch"].lead_source_valid, None)
            first_hand = triggers["first_hand_evidence_retraction"]
            self.assertEqual((first_hand.lead_source_valid, first_hand.exploration_claims_before, first_hand.exploration_claims_after), (True, 1, 0))
            self.assertEqual(first_hand.withdrawn_claim_ids, ["claim:edge:W1<-W5:1"])
            self.assertEqual(first_hand.removed_evidence_ids, [e["evidence_id"] for e in exploration["results"][0]["evidence"]])
            self.assertTrue((Path(tmp) / "reserve.json").is_file())

            # Re-source the result through a formal body slice: its lead is now a real dependency.
            exploration["results"][0].update(source="reference", parent_evidence_id=parent)
            (folder / "exploration.json").write_text(json.dumps(exploration))
            expected_formal = run_deterministic_retraction_experiment(folder, evidence_ids_to_test=[parent]).transitions[0]
            self.assertEqual((expected_formal.published_claims_before, expected_formal.withdrawn_claim_ids), (2, ["claim:edge:W1<-W9:1"]))

            report = run_exploration_retraction_experiment(folder)
            self.assertEqual(report.triggers_fired, 3)
            triggers = {t.trigger: t for t in report.results[0].triggers}
            parent_trigger = triggers["parent_evidence_retraction"]
            self.assertIs(parent_trigger.lead_source_valid, False)
            self.assertEqual(parent_trigger.formal_claims_withdrawn, expected_formal.withdrawn_claim_ids)
            self.assertEqual((parent_trigger.exploration_claims_before, parent_trigger.exploration_claims_after), (1, 1))
            self.assertEqual(parent_trigger.withdrawn_claim_ids, [])
            self.assertIs(triggers["bibliographic_mismatch"].lead_source_valid, False)
            self.assertEqual(triggers["bibliographic_mismatch"].exploration_claims_after, 1)
            self.assertEqual(triggers["first_hand_evidence_retraction"].withdrawn_claim_ids, ["claim:edge:W1<-W5:1"])

            # The formal experiment and its output are untouched, and the CLI writes its own file.
            formal_before = run_deterministic_retraction_experiment(folder).model_dump(mode="json")
            formal_before.pop("created_at")
            cli_out = Path(tmp) / "cli.json"
            code = cli_main(["run-retraction", "--study", "synthetic", "--snapshot", "snap", "--output-root", tmp, "--exploration", "--out-file", str(cli_out)])
            self.assertEqual(code, 0)
            self.assertEqual(set(json.loads(cli_out.read_text())), {"study_id", "snapshot_id", "created_at", "results_tested", "triggers_fired", "results"})
            formal_after = run_deterministic_retraction_experiment(folder).model_dump(mode="json")
            formal_after.pop("created_at")
            self.assertEqual(formal_after, formal_before)
            self.assertEqual(
                cli_main(["run-retraction", "--study", "synthetic", "--snapshot", "snap", "--output-root", tmp, "--exploration", "--evidence-ids", "[E001]"]),
                2,
            )
            experiments = Path(tmp) / "experiments"
            with patch("agent.__main__.DEFAULT_OUTPUTS_DIR", Path(tmp)):
                cli_main(["run-retraction", "--study", "synthetic", "--snapshot", "snap", "--output-root", tmp, "--exploration"])
            self.assertEqual([p.name for p in experiments.iterdir()], ["exploration_retraction_synthetic_snap.json"])

    @patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"})
    def test_unpaywall_arxiv_openreview_open_pdf_providers(self):
        from agent.http_clients import (
            fetch_arxiv_open_pdf_by_title,
            fetch_openreview_open_pdf_by_title,
            fetch_unpaywall_open_pdf_by_doi,
        )

        # 1. Unpaywall rewrites Cambridge Apollo legacy bitstream URL to API host
        def fake_unpaywall(url, **kw):
            return NS(
                status_code=200,
                json=lambda: {
                    "best_oa_location": {
                        "url_for_pdf": "https://www.repository.cam.ac.uk/bitstreams/70f2e93a-731a-4c93-926c-2c9782b73c4c/download",
                        "version": "acceptedVersion",
                        "host_type": "repository",
                    },
                    "oa_locations": [],
                },
            )

        urls, code, _ = fetch_unpaywall_open_pdf_by_doi(
            "10.1109/tasl.2013.2282190", allow_network=True, http_get=fake_unpaywall
        )
        self.assertEqual(code, 200)
        self.assertEqual(
            urls[0][0],
            "https://api.repository.cam.ac.uk/server/api/core/bitstreams/70f2e93a-731a-4c93-926c-2c9782b73c4c/content",
        )

        # 2. arXiv title lookup matches exact title and rejects mismatched titles
        xml = (
            "<feed><entry><title>Gaussian Processes for POMDP Dialogue Management</title>"
            "<id>http://arxiv.org/abs/1301.1234v1</id><published>2013-01-10T00:00:00Z</published></entry></feed>"
        )
        urls_a, code_a, _ = fetch_arxiv_open_pdf_by_title(
            "Gaussian Processes for POMDP Dialogue Management",
            2013,
            allow_network=True,
            http_get=lambda *a, **kw: NS(status_code=200, text=xml),
        )
        self.assertEqual(code_a, 200)
        self.assertEqual(urls_a[0][0], "https://arxiv.org/pdf/1301.1234v1")

        # 3. OpenReview title lookup matches exact title
        urls_o, code_o, _ = fetch_openreview_open_pdf_by_title(
            "Gaussian Processes for POMDP Dialogue Management",
            2013,
            allow_network=True,
            http_get=lambda *a, **kw: NS(
                status_code=200,
                json=lambda: {"notes": [{"id": "abc123", "content": {"title": {"value": "Gaussian Processes for POMDP Dialogue Management"}}}]},
            ),
        )
        self.assertEqual(code_o, 200)
        self.assertEqual(urls_o[0][0], "https://openreview.net/pdf?id=abc123")
