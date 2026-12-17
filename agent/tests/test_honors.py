"""Domain tests for `agent/honors.py` (role shift fix, multi-society Fellow detection, homonym guard)."""
from __future__ import annotations

import unittest

from agent.audit_norm import AuditPageIndex, normalize_document_pages
from agent.contracts import CitationEdge, DateRange, Work, WorkVersion
from agent.honors import (
    AuthoritativeHonorRecord,
    HonorAuditRegistry,
    audit_person_attributions_for_version,
)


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


if __name__ == "__main__":
    unittest.main()
