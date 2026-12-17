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
                    source_url="https://aclweb.org/fellows",
                    source_locator="ACL Fellows 2020",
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
                    source_url="https://ieee.org",
                    source_locator="IEEE 2019",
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


if __name__ == "__main__":
    unittest.main()
