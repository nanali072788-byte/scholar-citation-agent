"""Domain tests for `agent/honors.py` (role shift fix, multi-society Fellow detection, homonym guard)."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.audit_norm import AuditPageIndex, normalize_document_pages
from agent.contracts import BudgetConfig, CitationEdge, DateRange, Work, WorkVersion
from agent.honors import (
    AuthoritativeHonorRecord,
    HonorAuditRegistry,
    EdgeIdentityAuditSummary,
    _extract_author_affiliation_hint,
    audit_person_attributions_for_version,
    load_honor_registry,
    verify_core_authors_online_honors_async,
)
from agent.ledger import StudyLedger
from agent.llm import EndpointConfig, GatewayConfig, LLMGateway


def _make_audit_pages(p1_text: str) -> AuditPageIndex:
    norm = normalize_document_pages([p1_text])
    return AuditPageIndex(
        work_id="W2",
        version_id="v1",
        content_sha256="b" * 64,
        normalizer_version=norm.normalizer_version,
        pages=norm.pages,
        text_sha256=norm.text_sha256,
        source_url="https://arxiv.org/pdf/2501.00001.pdf",
    )


class TestHonors(unittest.TestCase):
    def test_excluded_first_author_does_not_shift_second_author_to_first_author(self) -> None:
        reg = HonorAuditRegistry(
            records=[
                AuthoritativeHonorRecord(
                    person_id="p_bob",
                    canonical_name="Bob Senior",
                    affiliation_keywords=["MIT"],
                    honor="ACL Fellow",
                    awarded_at="2020",
                    source_url="https://www.aclweb.org/aclwiki/ACL_Fellows",
                    source_locator="ACL Fellows 2020",
                    verbatim_quote="2020 ACL Fellows: Bob Senior (MIT) for contributions to language parsing.",
                    fact_summary="Bob Senior (MIT) was elected ACL Fellow in 2020.",
                    quote_verified_against_source=True,
                    source_page_sha256="1" * 64,
                    verification_status="verified_official",
                )
            ]
        )
        edge = CitationEdge(edge_id="edge:W1<-W2", target_work_id="W1", citing_work_id="W2")
        citing = Work(work_id="W2", title="Paper", authors=["Target Scholar", "Bob Senior"], year=2025, role="citing")
        ver = WorkVersion(version_id="v1", work_id="W2", date_range=DateRange(date_from="2025-01-01", date_to="2025-01-01", date_basis="exact_day"))
        pages = _make_audit_pages("Paper Title\nTarget Scholar, Bob Senior\nMIT CSAIL\nAbstract")

        evs, attrs, summary = audit_person_attributions_for_version(
            edge=edge,
            citing_work=citing,
            citing_version=ver,
            audit_pages=pages,
            version_date_evidence_id="ev:date:1",
            honor_registry=reg,
            excluded_scholar_names=["Target Scholar"],
        )
        self.assertEqual(len(attrs), 1)
        # Critical fix: Bob Senior was index 1 -> MUST remain `coauthor`, NEVER shifted to `first_author`!
        self.assertEqual(attrs[0].role, "coauthor")
        self.assertEqual(attrs[0].honor, "ACL Fellow")
        self.assertEqual(attrs[0].temporal_relation, "prior_or_concurrent")
        self.assertTrue(any(e.kind == "byline" and e.locator.kind == "pdf_char_range" for e in evs))
        self.assertEqual(summary.verified_honor_count, 1)

    def test_printed_acl_and_acm_fellow_detected_without_registry(self) -> None:
        edge = CitationEdge(edge_id="edge:W1<-W2", target_work_id="W1", citing_work_id="W2")
        citing = Work(work_id="W2", title="Paper", authors=["Alice Lead", "Carol Coauthor"], year=2024, role="citing")
        ver = WorkVersion(version_id="v1", work_id="W2", date_range=DateRange(date_from="2024-06-01", date_to="2024-06-01", date_basis="exact_day"))
        pages = _make_audit_pages("Title\nAlice Lead, ACL Fellow, Carol Coauthor, ACM Fellow\nAbstract")

        _evs, attrs, _sum = audit_person_attributions_for_version(
            edge=edge,
            citing_work=citing,
            citing_version=ver,
            audit_pages=pages,
            version_date_evidence_id=None,
            honor_registry=HonorAuditRegistry(),
        )
        by_name = {a.person_name: (a.role, a.honor) for a in attrs}
        self.assertEqual(by_name["Alice Lead"], ("first_author", "ACL Fellow"))
        self.assertEqual(by_name["Carol Coauthor"], ("coauthor", "ACM Fellow"))

    def test_homonym_without_corroborating_affiliation_is_held_ambiguous(self) -> None:
        reg = HonorAuditRegistry(
            records=[
                AuthoritativeHonorRecord(
                    person_id="p_jli",
                    canonical_name="Jian Li",
                    affiliation_keywords=["Stanford"],
                    honor="IEEE Fellow",
                    awarded_at="2019",
                    source_url="https://ieee.org/fellows",
                    source_locator="IEEE Fellows 2019",
                    verbatim_quote="Jian Li (Stanford University) elevated to IEEE Fellow in 2019.",
                    fact_summary="Jian Li (Stanford University) elevated to IEEE Fellow in 2019.",
                    quote_verified_against_source=True,
                    source_page_sha256="2" * 64,
                    verification_status="verified_official",
                )
            ]
        )
        edge = CitationEdge(edge_id="edge:W1<-W2", target_work_id="W1", citing_work_id="W2")
        citing = Work(work_id="W2", title="Paper", authors=["Jian Li"], year=2024, role="citing")
        ver = WorkVersion(version_id="v1", work_id="W2", date_range=DateRange(date_from="2024-01-01", date_to="2024-12-31", date_basis="year_bound"))
        pages = _make_audit_pages("Title\nJian Li\nUnrelated University\nAbstract")

        _evs, attrs, summary = audit_person_attributions_for_version(
            edge=edge,
            citing_work=citing,
            citing_version=ver,
            audit_pages=pages,
            version_date_evidence_id=None,
            honor_registry=reg,
        )
        self.assertEqual(attrs, [])
        self.assertEqual(len(summary.homonym_or_affiliation_ambiguities), 1)

    def test_post_l4_online_honor_verification_verbatim_and_temporal_hard_checks(self) -> None:
        wiki_bio = (
            "Elena Vance is a professor of computer science at Stanford University. "
            "Elena Vance was elected an ACM Fellow in 2019 for contributions to distributed systems."
        )

        def _fake_http_get(url: str, params=None, timeout=15.0, headers=None):
            p = params or {}
            if "wbsearchentities" in str(p.get("action")):
                body = {"search": [{"id": "Q99901"}]}
            elif "wbgetentities" in str(p.get("action")) and p.get("props") == "labels":
                body = {"entities": {"Q111": {"labels": {"en": {"value": "Stanford University"}}}, "Q222": {"labels": {"en": {"value": "ACM Fellow"}}}}}
            elif "wbgetentities" in str(p.get("action")):
                body = {
                    "entities": {
                        "Q99901": {
                            "labels": {"en": {"value": "Elena Vance"}},
                            "descriptions": {"en": {"value": "computer scientist"}},
                            "claims": {
                                "P108": [{"mainsnak": {"datavalue": {"value": {"id": "Q111"}}}}],
                                "P166": [{"mainsnak": {"datavalue": {"value": {"id": "Q222"}}}, "qualifiers": {"P585": [{"datavalue": {"value": {"time": "+2019-00-00T00:00:00Z"}}}]}}],
                            },
                            "sitelinks": {"enwiki": {"title": "Elena Vance"}},
                        }
                    }
                }
            elif "wikipedia.org" in url:
                body = {"query": {"pages": {"1": {"extract": wiki_bio}}}}
            else:
                body = {"results": []}
            return type("Resp", (), {"status_code": 200, "json": lambda self=None: body, "text": "", "headers": {}})()

        good_judgment = {
            "person_matched": True,
            "holds_recognized_honor": True,
            "honor_title": "ACM Fellow",
            "awarded_year": 2019,
            "source_index": 1,
            "verbatim_quote": "Elena Vance was elected an ACM Fellow in 2019 for contributions to distributed systems.",
            "rationale": "Exact Stanford computer science faculty profile match.",
        }
        bad_fabricated_judgment = {
            "person_matched": True,
            "holds_recognized_honor": True,
            "honor_title": "IEEE Fellow",
            "awarded_year": 2021,
            "source_index": 1,
            "verbatim_quote": "This fabricated sentence does not appear anywhere in the source text.",
            "rationale": "Fabricated quote test.",
        }

        responses = [bad_fabricated_judgment, good_judgment]

        async def _fake_create(**_kw):
            payload = responses.pop(0)
            return type(
                "R",
                (),
                {
                    "model_dump": lambda self, mode="json": {
                        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}],
                        "usage": {"prompt_tokens": 180, "completion_tokens": 45},
                    }
                },
            )()

        fake_client = type(
            "C",
            (),
            {
                "chat": type("Ch", (), {"completions": type("Cp", (), {"create": staticmethod(_fake_create)})()})(),
                "close": staticmethod(lambda: asyncio.sleep(0)),
            },
        )()

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0", "TAVILY_API_KEY": "", "SERPER_API_KEY": ""}, clear=False):
            ledger = StudyLedger(Path(tmp) / "h.sqlite3")
            ledger.init_ephemeral_study("sh", BudgetConfig(max_llm_requests=10, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw = LLMGateway(GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")), ledger, study_id="sh", text_client=fake_client)  # type: ignore[arg-type]

            edge = CitationEdge(edge_id="edge:W1<-W2", target_work_id="W1", citing_work_id="W2")
            citing = Work(work_id="W2", title="Distributed Consensus", authors=["First Student", "Elena Vance"], year=2025, role="citing")
            ver_2025 = WorkVersion(version_id="v2025", work_id="W2", date_range=DateRange(date_from="2025-02-01", date_to="2025-02-01", date_basis="exact_day"))
            pages = _make_audit_pages("Distributed Consensus\nFirst Student, Elena Vance*\nStanford University\nAbstract")
            session_cache: dict = {}

            evs, attrs, summary, q_cnt = asyncio.run(
                verify_core_authors_online_honors_async(
                    edge=edge,
                    citing_work=citing,
                    citing_version=ver_2025,
                    audit_pages=pages,
                    version_date_evidence_id="ev:date:1",
                    existing_attributions=[],
                    existing_summary=EdgeIdentityAuditSummary(total_byline_author_slots=2),
                    gateway=gw,
                    ledger=ledger,
                    study_id="sh",
                    recognized_honors=["ACM Fellow", "IEEE Fellow"],
                    allow_network=True,
                    cache_dir=Path(tmp),
                    session_cache=session_cache,
                    http_get=_fake_http_get,
                )
            )
            # First Student had fabricated quote -> rejected by deterministic Hard Check 1!
            # Elena Vance (last/corresponding author) had verbatim quote & 2019 <= 2025 -> prior_or_concurrent!
            self.assertEqual(len(attrs), 1)
            self.assertEqual(attrs[0].person_name, "Elena Vance")
            self.assertEqual(attrs[0].role, "coauthor")
            self.assertEqual(attrs[0].honor, "ACM Fellow")
            self.assertEqual(attrs[0].temporal_relation, "prior_or_concurrent")
            web_evs = [e for e in evs if e.locator.kind == "web_snapshot"]
            self.assertEqual(len(web_evs), 1)
            self.assertIsNone(web_evs[0].content_sha256)
            self.assertEqual(len(str(web_evs[0].metadata.get("page_sha256") or "")), 64)
            self.assertEqual(summary.verified_honor_count, 1)
            self.assertGreaterEqual(q_cnt, 1)

            # Re-evaluating cached person on an earlier 2017 paper MUST deterministically classify 2019 > 2017 as subsequent_to_version with 0 extra network queries!
            ver_2017 = WorkVersion(version_id="v2017", work_id="W2", date_range=DateRange(date_from="2017-05-01", date_to="2017-05-01", date_basis="exact_day"))
            _evs2, attrs2, _sum2, q_cnt2 = asyncio.run(
                verify_core_authors_online_honors_async(
                    edge=edge,
                    citing_work=citing,
                    citing_version=ver_2017,
                    audit_pages=pages,
                    version_date_evidence_id="ev:date:1",
                    existing_attributions=[],
                    existing_summary=EdgeIdentityAuditSummary(total_byline_author_slots=2),
                    gateway=gw,
                    ledger=ledger,
                    study_id="sh",
                    recognized_honors=["ACM Fellow"],
                    allow_network=True,
                    cache_dir=Path(tmp),
                    session_cache=session_cache,
                    http_get=_fake_http_get,
                )
            )
            self.assertEqual(q_cnt2, 0)
            self.assertEqual(len(attrs2), 1)
            self.assertEqual(attrs2[0].temporal_relation, "subsequent_to_version")

    def test_affiliation_hint_skips_proceedings_header_and_empty_sources_never_poison_disk_cache(self) -> None:
        collapsed_p1 = (
            "Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics "
            "Robust Graph Reasoning Alice Researcher 1 , Clara Sterling 2* "
            "1 Johns Hopkins University 2 Carnegie Mellon University "
            "Abstract We propose a graph method at Oxford University benchmark."
        )
        span_end = collapsed_p1.index("Clara Sterling") + len("Clara Sterling")
        hint = _extract_author_affiliation_hint("Clara Sterling", None, collapsed_p1, author_span_end=span_end)
        self.assertEqual(hint, "Johns Hopkins University")

        def _http_403(*args, **kwargs):  # type: ignore[no-untyped-def]
            return type("Resp", (), {"status_code": 403, "headers": {}, "text": "", "json": staticmethod(lambda: {})})()

        fake_client = type(
            "C",
            (),
            {
                "chat": type("Ch", (), {"completions": type("Cp", (), {"create": staticmethod(lambda **kw: None)})()})(),
                "close": staticmethod(lambda: asyncio.sleep(0)),
            },
        )()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"}, clear=False):
            ledger = StudyLedger(Path(tmp) / "h_neg.sqlite3")
            ledger.init_ephemeral_study(
                "s_neg",
                BudgetConfig(max_llm_requests=5, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0),
            )
            gw = LLMGateway(
                GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")),
                ledger,
                study_id="s_neg",
                text_client=fake_client,  # type: ignore[arg-type]
            )
            edge = CitationEdge(edge_id="edge:W1<-W9", target_work_id="W1", citing_work_id="W9")
            citing = Work(work_id="W9", title="Robust Graph Reasoning", authors=["Clara Sterling"], year=2025, role="citing")
            ver = WorkVersion(version_id="v1", work_id="W9", date_range=DateRange(date_from="2025-01-01", date_to="2025-01-01", date_basis="exact_day"))
            pages = _make_audit_pages(collapsed_p1)
            evs, attrs, _sum, q_cnt = asyncio.run(
                verify_core_authors_online_honors_async(
                    edge=edge,
                    citing_work=citing,
                    citing_version=ver,
                    audit_pages=pages,
                    version_date_evidence_id="ev:date:1",
                    existing_attributions=[],
                    existing_summary=EdgeIdentityAuditSummary(total_byline_author_slots=1),
                    gateway=gw,
                    ledger=ledger,
                    study_id="s_neg",
                    allow_network=True,
                    cache_dir=Path(tmp),
                    http_get=_http_403,
                )
            )
            self.assertEqual(q_cnt, 1)
            self.assertEqual(evs, [])
            self.assertEqual(attrs, [])
            cache_files = list((Path(tmp) / "honors_online").glob("*.json")) if (Path(tmp) / "honors_online").exists() else []
            self.assertEqual(cache_files, [], "Empty/403 online retrieval must NEVER persist a negative cache file on disk")

    def test_candidate_lead_only_and_missing_official_quote_never_publish(self) -> None:
        reg = HonorAuditRegistry(
            records=[
                AuthoritativeHonorRecord(
                    person_id="p_unverified",
                    canonical_name="Chris LeadOnly",
                    affiliation_keywords=["MIT"],
                    honor="ISCA Fellow",
                    awarded_at=None,
                    source_url="https://isca-speech.org/ISCA-Fellow-Program",
                    source_locator="Unverified candidate lead",
                    verbatim_quote="",
                    fact_summary="Unverified candidate lead summary.",
                    quote_verified_against_source=False,
                    verification_status="candidate_lead_only",
                ),
                AuthoritativeHonorRecord(
                    person_id="p_noquote",
                    canonical_name="Dana NoQuote",
                    affiliation_keywords=["MIT"],
                    honor="ACM Fellow",
                    awarded_at="2020",
                    source_url="https://awards.acm.org/fellows",
                    source_locator="Summary only without verbatim quote",
                    verbatim_quote="",
                    fact_summary="Dana NoQuote was named an ACM Fellow in 2020 (human summary only, never publishable).",
                    official_quote="Dana NoQuote — ACM Fellow (2020) legacy summary",
                    quote_verified_against_source=False,
                    verification_status="verified_official",
                ),
                AuthoritativeHonorRecord(
                    person_id="p_unverified_quote_flag",
                    canonical_name="Evan UnverifiedFlag",
                    affiliation_keywords=["MIT"],
                    honor="IEEE Fellow",
                    awarded_at="2021",
                    source_url="https://www.ieee.org/membership/fellows/index.html",
                    source_locator="Quote not verified against source",
                    verbatim_quote="Evan UnverifiedFlag was elected IEEE Fellow in 2021 for systems.",
                    fact_summary="Evan UnverifiedFlag (IEEE Fellow 2021).",
                    quote_verified_against_source=False,
                    verification_status="verified_official",
                ),
            ]
        )
        edge = CitationEdge(edge_id="edge:W1<-W2", target_work_id="W1", citing_work_id="W2")
        citing = Work(work_id="W2", title="Paper", authors=["Chris LeadOnly", "Dana NoQuote", "Evan UnverifiedFlag"], year=2025, role="citing")
        ver = WorkVersion(version_id="v1", work_id="W2", date_range=DateRange(date_from="2025-01-01", date_to="2025-01-01", date_basis="exact_day"))
        pages = _make_audit_pages("Paper Title\nChris LeadOnly, Dana NoQuote, Evan UnverifiedFlag\nMIT CSAIL\nAbstract")

        evs, attrs, summary = audit_person_attributions_for_version(
            edge=edge,
            citing_work=citing,
            citing_version=ver,
            audit_pages=pages,
            version_date_evidence_id="ev:date:1",
            honor_registry=reg,
        )
        self.assertEqual(attrs, [])
        self.assertEqual(summary.verified_honor_count, 0)
        self.assertEqual([e for e in evs if e.kind == "honor"], [])
        reasons = {a.get("reason") for a in summary.homonym_or_affiliation_ambiguities}
        self.assertIn("candidate_lead_only_missing_verified_official_quote", reasons)

    def test_default_honor_registry_official_verification_and_temporal_accuracy(self) -> None:
        reg = load_honor_registry()
        by_name = {r.canonical_name: r for r in reg.records}
        # Verify corrected official years and unverified demotions
        self.assertEqual(by_name["Dan Jurafsky"].awarded_at, "2020")
        self.assertTrue(by_name["Dan Jurafsky"].is_publishable_official_evidence())
        self.assertEqual(by_name["Dan Roth"].awarded_at, "2012")
        self.assertTrue(by_name["Dan Roth"].is_publishable_official_evidence())
        self.assertEqual(by_name["Junichi Yamagishi"].verification_status, "candidate_lead_only")
        self.assertFalse(by_name["Junichi Yamagishi"].is_publishable_official_evidence())
        self.assertIn("microsoft.com", by_name["Jinyu Li"].source_url)
        self.assertIn("tsinghua.org.cn", by_name["Xiaodong He"].source_url)

        for rec in reg.records:
            if rec.verification_status == "verified_official":
                self.assertTrue(rec.is_publishable_official_evidence(), f"{rec.canonical_name} must pass publishable official gate")
                self.assertTrue(rec.quote_verified_against_source)
                self.assertIsNotNone(rec.source_page_sha256)
                self.assertEqual(len(rec.source_page_sha256 or ""), 64)
                synthetic = f"{rec.canonical_name} — {rec.honor} ({rec.awarded_at})"
                self.assertNotEqual(rec.verbatim_quote.strip(), synthetic)
                self.assertNotIn("……", rec.verbatim_quote)
            else:
                self.assertFalse(rec.is_publishable_official_evidence())

        # Dan Jurafsky co-authoring a 2016 paper MUST classify as subsequent_to_version (2020 > 2016)
        edge = CitationEdge(edge_id="edge:W1<-W2016", target_work_id="W1", citing_work_id="W2016")
        citing = Work(work_id="W2016", title="Early NLP Paper", authors=["Student A", "Dan Jurafsky"], year=2016, role="citing")
        ver_2016 = WorkVersion(version_id="v2016", work_id="W2016", date_range=DateRange(date_from="2016-08-01", date_to="2016-08-01", date_basis="exact_day"))
        pages = _make_audit_pages("Early NLP Paper\nStudent A, Dan Jurafsky\nStanford University\nAbstract")
        evs, attrs, _sum = audit_person_attributions_for_version(
            edge=edge,
            citing_work=citing,
            citing_version=ver_2016,
            audit_pages=pages,
            version_date_evidence_id="ev:date:1",
            honor_registry=reg,
        )
        self.assertEqual(len(attrs), 1)
        self.assertEqual(attrs[0].temporal_relation, "subsequent_to_version")
        honor_evs = [e for e in evs if e.kind == "honor"]
        self.assertEqual(len(honor_evs), 1)
        self.assertEqual(honor_evs[0].quote, by_name["Dan Jurafsky"].verbatim_quote.strip())
        self.assertEqual(honor_evs[0].metadata.get("quote_type"), "verbatim_official_quote")
        self.assertEqual(honor_evs[0].metadata.get("source_page_sha256"), by_name["Dan Jurafsky"].source_page_sha256)
        self.assertTrue(bool(honor_evs[0].metadata.get("fact_summary")))

    def test_online_honor_verification_enforces_study_query_cap(self) -> None:
        calls = 0

        def _http_empty(*args, **kwargs):  # type: ignore[no-untyped-def]
            nonlocal calls
            calls += 1
            return type("Resp", (), {"status_code": 200, "headers": {}, "text": "", "json": staticmethod(lambda: {"search": [], "results": []})})()

        fake_client = type(
            "C",
            (),
            {
                "chat": type("Ch", (), {"completions": type("Cp", (), {"create": staticmethod(lambda **kw: None)})()})(),
                "close": staticmethod(lambda: asyncio.sleep(0)),
            },
        )()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0", "TAVILY_API_KEY": "", "SERPER_API_KEY": ""}, clear=False):
            ledger = StudyLedger(Path(tmp) / "h_cap.sqlite3")
            ledger.init_ephemeral_study("s_cap", BudgetConfig(max_llm_requests=5, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw = LLMGateway(GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")), ledger, study_id="s_cap", text_client=fake_client)  # type: ignore[arg-type]
            edge = CitationEdge(edge_id="edge:W1<-W9", target_work_id="W1", citing_work_id="W9")
            citing = Work(work_id="W9", title="Cap Paper", authors=["Author One", "Author Two", "Author Three"], year=2025, role="citing")
            ver = WorkVersion(version_id="v1", work_id="W9", date_range=DateRange(date_from="2025-01-01", date_to="2025-01-01", date_basis="exact_day"))
            pages = _make_audit_pages("Cap Paper\nAuthor One, Author Two, Author Three\nStanford University\nAbstract")
            session_cache: dict = {}
            _evs, _attrs, _sum, q_cnt = asyncio.run(
                verify_core_authors_online_honors_async(
                    edge=edge,
                    citing_work=citing,
                    citing_version=ver,
                    audit_pages=pages,
                    version_date_evidence_id="ev:date:1",
                    existing_attributions=[],
                    existing_summary=EdgeIdentityAuditSummary(total_byline_author_slots=3),
                    gateway=gw,
                    ledger=ledger,
                    study_id="s_cap",
                    allow_network=True,
                    cache_dir=Path(tmp),
                    session_cache=session_cache,
                    http_get=_http_empty,
                    max_online_queries_per_study=1,
                )
            )
            self.assertEqual(q_cnt, 1)
            self.assertEqual(session_cache.get("__meta_online_queries__"), {"count": 1})
            # Second call with same session_cache must make 0 additional queries because cap=1 is reached
            _evs2, _attrs2, _sum2, q_cnt2 = asyncio.run(
                verify_core_authors_online_honors_async(
                    edge=edge,
                    citing_work=Work(work_id="W10", title="Cap Paper 2", authors=["Author Four"], year=2025, role="citing"),
                    citing_version=ver,
                    audit_pages=_make_audit_pages("Cap Paper 2\nAuthor Four\nMIT\nAbstract"),
                    version_date_evidence_id="ev:date:1",
                    existing_attributions=[],
                    existing_summary=EdgeIdentityAuditSummary(total_byline_author_slots=1),
                    gateway=gw,
                    ledger=ledger,
                    study_id="s_cap",
                    allow_network=True,
                    cache_dir=Path(tmp),
                    session_cache=session_cache,
                    http_get=_http_empty,
                    max_online_queries_per_study=1,
                )
            )
            self.assertEqual(q_cnt2, 0)

    def test_online_honor_query_counter_increments_linearly_not_triangularly(self) -> None:
        """Phase 4 regression: 3 uncached core authors on one paper must count 1->2->3 (NEVER 1->3->6!)."""
        def _http_empty(*args, **kwargs):  # type: ignore[no-untyped-def]
            return type("Resp", (), {"status_code": 200, "headers": {}, "text": "", "json": staticmethod(lambda: {"search": [], "results": []})})()

        fake_client = type(
            "C",
            (),
            {
                "chat": type("Ch", (), {"completions": type("Cp", (), {"create": staticmethod(lambda **kw: None)})()})(),
                "close": staticmethod(lambda: asyncio.sleep(0)),
            },
        )()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0", "TAVILY_API_KEY": "", "SERPER_API_KEY": ""}, clear=False):
            ledger = StudyLedger(Path(tmp) / "h_lin.sqlite3")
            ledger.init_ephemeral_study("s_lin", BudgetConfig(max_llm_requests=10, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw = LLMGateway(GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")), ledger, study_id="s_lin", text_client=fake_client)  # type: ignore[arg-type]
            edge = CitationEdge(edge_id="edge:W1<-W11", target_work_id="W1", citing_work_id="W11")
            citing = Work(work_id="W11", title="Tri Author Paper", authors=["Alice First", "Bob Middle*", "Carol Last"], year=2025, role="citing")
            ver = WorkVersion(version_id="v1", work_id="W11", date_range=DateRange(date_from="2025-01-01", date_to="2025-01-01", date_basis="exact_day"))
            pages = _make_audit_pages("Tri Author Paper\nAlice First, Bob Middle*, Carol Last\nStanford University\nAbstract")
            session_cache: dict = {}
            _evs, _attrs, _sum, q_cnt = asyncio.run(
                verify_core_authors_online_honors_async(
                    edge=edge,
                    citing_work=citing,
                    citing_version=ver,
                    audit_pages=pages,
                    version_date_evidence_id="ev:date:1",
                    existing_attributions=[],
                    existing_summary=EdgeIdentityAuditSummary(total_byline_author_slots=3),
                    gateway=gw,
                    ledger=ledger,
                    study_id="s_lin",
                    allow_network=True,
                    cache_dir=Path(tmp),
                    session_cache=session_cache,
                    http_get=_http_empty,
                    max_online_queries_per_study=10,
                )
            )
            self.assertEqual(q_cnt, 3)
            self.assertEqual(session_cache.get("__meta_online_queries__"), {"count": 3})


if __name__ == "__main__":
    unittest.main()
