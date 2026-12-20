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
from agent.contracts import CitationEdge, DateRange, EvidenceBundleExport, Work, WorkVersion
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
            "agent.acquisition.fetch_s2_open_pdf_by_doi", return_value=([], 404, "none")
        ) as s2, patch(
            "agent.acquisition.fetch_bibliographic_open_urls", return_value=([], 200, "none")
        ) as db:
            result = acquire_and_register_work_material(work, cache_dir=Path(tmp), allow_network=True)
            self.assertEqual(result.external_queries_used, 3)
            self.assertNotEqual(result.access_status, "ok")
            s2.assert_called_once()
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
        lead = dict(title=TITLE, year=2022)

        def match(rows):
            return lookup_reference(
                lead,
                allow_network=True,
                http_get=lambda *a, **kw: NS(status_code=200, json=lambda: {"results": rows}),
            )[0]

        self.assertEqual(match([row])["id"], "W2")
        self.assertIsNone(match([row, {**row, "id": "W3"}]))
        self.assertIsNone(match([{**row, "title": "Another paper"}]))
        dup_row = dict(
            id="W4385569961",
            publication_year=2023,
            title="G3R: A Graph-Guided Generate-and-Rerank Framework for Complex and Cross-domain Text-to-: A Graph-Guided Generate-and-Rerank Framework for Complex and Cross-domain Text-to-SQL Generation",
            authorships=[{"author": {"display_name": "Y Xiang"}}],
        )
        g3r_lead = dict(
            title="G3r: A graph-guided generate-and-rerank framework for complex and cross-domain text-tosql generation",
            year=2023,
        )
        matched_g3r, status_g3r = lookup_reference(
            g3r_lead,
            allow_network=True,
            http_get=lambda *a, **kw: NS(status_code=200, json=lambda: {"results": [dup_row]}),
        )
        self.assertEqual(status_g3r, "matched")
        self.assertEqual(matched_g3r["id"], "W4385569961")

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
