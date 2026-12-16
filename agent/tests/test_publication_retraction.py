"""Offline `publication` retraction, cross-version anti-mixing, and schema guard tests."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from pydantic import ValidationError

import agent.publication as publication_module
from agent.publication import PublicationPolicy, evaluate
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()
from agent.schemas import (
    AccessRecord,
    CitationEdge,
    Claim,
    DateRange,
    DocumentIdentityRecord,
    DocumentSnapshot,
    Evidence,
    EvidenceLocator,
    ParseRecord,
    PersonAttribution,
    ReportItem,
    WorkVersion,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "statenet_contract_fixture.json"
)


def _build_statenet_objects_from_fixture(
    fixture: dict,
) -> tuple[
    list[Evidence],
    list[Claim],
    list[PersonAttribution],
    list[ReportItem],
    list[CitationEdge],
    list[WorkVersion],
]:
    evidences: list[Evidence] = []
    for row in fixture["source_checks"]:
        evidences.append(
            Evidence(
                evidence_id=row["id"],
                kind=row["kind"],
                work_id=(
                    "W2963641152"
                    if row["id"] in {"target", "published"}
                    else ("W4205671217" if row.get("version") or row["id"] == "version" else None)
                ),
                version_id=row.get("version"),
                source_url=row["url"],
                locator=EvidenceLocator(
                    kind=(
                        "web_snapshot"
                        if row["kind"] in {"honor", "date"} and "pdf" not in row["url"]
                        else "pdf_page_note"
                    ),
                    note=row["locator"],
                ),
                quote=row.get("normalized_excerpt") or row["observation"],
                excerpt_only=False,
                verified=True,
            )
        )

    checks_by_id = {c["id"]: c for c in fixture["test_only"]["checks"]}
    edge = CitationEdge(
        edge_id="edge:W2963641152<-W4205671217",
        target_work_id="W2963641152",
        citing_work_id="W4205671217",
        version_ids=["arXiv:1809.08267v3"],
        sample_group="dev_fixture",
        access="ok",
        binding="bound",
        chronology="strict_post_publication",
    )
    versions = [
        WorkVersion(
            version_id="arXiv:1809.08267v3",
            work_id="W4205671217",
            version_label="v3",
            date_range=DateRange(
                date_from="2019-09-10",
                date_to="2019-09-10",
                date_basis="submission_history",
            ),
            publication_stage="preprint",
            source_url="https://arxiv.org/abs/1809.08267",
        )
    ]

    use_claim = Claim(
        claim_id="use",
        edge_id=edge.edge_id,
        contribution_id="contrib:statenet",
        subject="Neural Approaches to Conversational AI (2019 v3)",
        action="evaluate",
        object="StateNet",
        scope="domain size scalability (number of slots and number of slot values)",
        sentiment="positive",
        sentiment_target="StateNet scalability with domain size",
        text=checks_by_id["use"]["claim"],
        support_sets=checks_by_id["use"]["support_sets"],
    )

    person_attr = PersonAttribution(
        attribution_id="person",
        edge_id=edge.edge_id,
        person_id="person:jianfeng_gao",
        person_name="Jianfeng Gao",
        version_id="arXiv:1809.08267v3",
        role="first_author",
        affiliation_in_version="Microsoft Research",
        honor="ACL Fellow",
        awarded_at="2024",
        temporal_relation="subsequent_to_version",
        text=checks_by_id["person"]["claim"],
        support_sets=checks_by_id["person"]["support_sets"],
    )

    combined_item = ReportItem(
        item_id="combined",
        edge_id=edge.edge_id,
        target_work_id="W2963641152",
        citing_work_id="W4205671217",
        kind="combined_statement",
        text=checks_by_id["combined"]["claim"],
        claim_ids=["use"],
        attribution_ids=["person"],
        support_sets=checks_by_id["combined"]["support_sets"],
    )

    return evidences, [use_claim], [person_attr], [combined_item], [edge], versions


class PublicationRetractionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    def test_embedded_fixture_schema_integrity(self) -> None:
        self.assertIn("source_checks", self.fixture)
        self.assertIn("test_only", self.fixture)
        self.assertGreaterEqual(len(self.fixture["test_only"]["ablations"]), 6)

    def test_publication_module_has_zero_llm_or_network_imports(self) -> None:
        src = Path(publication_module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {
            "openai",
            "requests",
            "httpx",
            "urllib",
            "socket",
            "aiohttp",
        }
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(imported.isdisjoint(forbidden), f"Forbidden imports: {imported & forbidden}")

    @patch(
        "socket.socket",
        side_effect=AssertionError("offline publication must never open sockets"),
    )
    def test_statenet_six_ablation_cases_and_non_destructive_inputs(
        self, _mock_sock: object
    ) -> None:
        evidences, claims, attributions, report_items, edges, versions = (
            _build_statenet_objects_from_fixture(self.fixture)
        )
        original_claim_dump = claims[0].model_dump()
        original_attr_dump = attributions[0].model_dump()
        original_item_dump = report_items[0].model_dump()

        for ablation in self.fixture["test_only"]["ablations"]:
            case_name = ablation["case"]
            removed = ablation["removed"]
            expected_ids = ablation["expect"]

            with self.subTest(case=case_name):
                result = evaluate(
                    claims,
                    evidences,
                    PublicationPolicy(),
                    attributions=attributions,
                    report_items=report_items,
                    edges=edges,
                    versions=versions,
                    removed_evidence_ids=removed,
                )
                self.assertEqual(result.all_published_ids, expected_ids)

                # Crucial invariant: remaining identity facts alone NEVER count as a
                # substantive positive citation!
                if "use" in expected_ids:
                    self.assertEqual(
                        result.substantive_positive_citing_work_ids,
                        ["W4205671217"],
                    )
                else:
                    self.assertEqual(
                        result.substantive_positive_citing_work_ids, []
                    )

                if "use" in expected_ids and "person" in expected_ids:
                    self.assertEqual(
                        result.notable_scholar_positive_citing_work_ids,
                        ["W4205671217"],
                    )
                else:
                    self.assertEqual(
                        result.notable_scholar_positive_citing_work_ids, []
                    )

        # Caller inputs must remain untouched across all ablations
        self.assertEqual(claims[0].model_dump(), original_claim_dump)
        self.assertEqual(attributions[0].model_dump(), original_attr_dump)
        self.assertEqual(report_items[0].model_dump(), original_item_dump)

    def test_cross_version_support_set_mixing_forbidden(self) -> None:
        """甲版条目与乙版正文不可混拼 (e.g. v1 reference entry + v3 body quote)."""
        evidences, claims, attributions, _, edges, versions = (
            _build_statenet_objects_from_fixture(self.fixture)
        )
        ref_v1 = Evidence(
            evidence_id="ref_v1",
            kind="reference_entry",
            work_id="W4205671217",
            version_id="arXiv:1809.08267v1",
            source_url="https://arxiv.org/pdf/1809.08267v1#page=85",
            locator=EvidenceLocator(kind="pdf_page_note", page=85, note="v1 ref"),
            quote="L. Ren et al. 2018b. Towards Universal Dialogue State Tracking.",
            verified=True,
        )
        byline_v1 = Evidence(
            evidence_id="byline_v1",
            kind="byline",
            work_id="W4205671217",
            version_id="arXiv:1809.08267v1",
            source_url="https://arxiv.org/pdf/1809.08267v1#page=1",
            locator=EvidenceLocator(kind="pdf_page_note", page=1, note="v1 byline"),
            quote="Jianfeng Gao, Michel Galley, Lihong Li",
            verified=True,
        )
        all_ev = [*evidences, ref_v1, byline_v1]
        multi_ver_edge = edges[0].model_copy(
            update={"version_ids": ["arXiv:1809.08267v1", "arXiv:1809.08267v3"]}
        )

        # 1. Pure mixed v1 reference + v3 body support set -> REJECTED
        mixed_claim = claims[0].model_copy(
            update={
                "claim_id": "mixed_v1_ref_v3_body",
                "support_sets": [["target", "published", "version", "ref_v1", "p43"]],
            }
        )
        res_mixed = evaluate([mixed_claim], all_ev, edges=[multi_ver_edge])
        self.assertEqual(res_mixed.published_claim_ids, [])
        self.assertEqual(res_mixed.claims[0].status, "rejected")
        self.assertIn("cross_version_", res_mixed.claims[0].reason or "")

        # 2. DNF with [mixed_v1_v3, pure_v3]: passes while pure_v3 holds, MUST NOT fall back
        #    to mixed_v1_v3 when pure_v3's `ref` is withdrawn!
        dnf_claim = claims[0].model_copy(
            update={
                "claim_id": "dnf_claim",
                "support_sets": [
                    ["target", "published", "version", "ref_v1", "p43"],
                    ["target", "published", "version", "ref", "p43"],
                ],
            }
        )
        res_ok = evaluate([dnf_claim], all_ev, edges=[multi_ver_edge])
        self.assertEqual(res_ok.published_claim_ids, ["dnf_claim"])

        res_withdrawn = evaluate(
            [dnf_claim],
            all_ev,
            edges=[multi_ver_edge],
            removed_evidence_ids=["ref"],
        )
        self.assertEqual(res_withdrawn.published_claim_ids, [])
        self.assertEqual(res_withdrawn.claims[0].status, "withdrawn")

        # 3. PersonAttribution on v3 cannot use v1's byline
        mixed_attr = attributions[0].model_copy(
            update={
                "attribution_id": "attr_wrong_byline_version",
                "version_id": "arXiv:1809.08267v3",
                "support_sets": [["byline_v1", "version", "honor"]],
            }
        )
        res_attr = evaluate(
            [], all_ev, attributions=[mixed_attr], versions=versions
        )
        self.assertEqual(res_attr.published_attribution_ids, [])
        self.assertEqual(res_attr.attributions[0].status, "rejected")

    def test_never_allow_guards_and_synthesis_propagation(self) -> None:
        evidences, claims, attributions, _, edges, versions = (
            _build_statenet_objects_from_fixture(self.fixture)
        )

        # 1. Retroactively projecting 2024 Fellow honor onto 2019 v3 -> REJECTED
        retro_attr = attributions[0].model_copy(
            update={
                "attribution_id": "retro_fellow",
                "temporal_relation": "prior_or_concurrent",
            }
        )
        res_retro = evaluate(
            [], evidences, attributions=[retro_attr], versions=versions
        )
        self.assertEqual(res_retro.published_attribution_ids, [])
        self.assertEqual(res_retro.attributions[0].status, "rejected")
        self.assertIn(
            "retroactive_honor_projection_forbidden",
            res_retro.attributions[0].reason or "",
        )

        # 2. Missing award date cannot infer contemporaneous honor
        undated_ev = [
            ev.model_copy(update={"quote": "ACL Fellow Jianfeng Gao"})
            if ev.evidence_id == "honor"
            else ev
            for ev in evidences
        ]
        undated_attr = attributions[0].model_copy(
            update={
                "awarded_at": None,
                "temporal_relation": "prior_or_concurrent",
            }
        )
        res_undated = evaluate(
            [], undated_ev, attributions=[undated_attr], versions=versions
        )
        self.assertEqual(res_undated.published_attribution_ids, [])
        self.assertEqual(res_undated.attributions[0].status, "rejected")

        # 3. Inferring personal recommendation / team endorsement from byline -> REJECTED
        endorse_attr = attributions[0].model_copy(
            update={"implies_personal_endorsement": True}
        )
        res_endorse = evaluate(
            [], evidences, attributions=[endorse_attr], versions=versions
        )
        self.assertEqual(res_endorse.published_attribution_ids, [])
        self.assertEqual(res_endorse.attributions[0].status, "rejected")

        # 4. Excluded 2018a marker cannot support target claim
        conflict_p33 = Evidence(
            evidence_id="p33_2018a",
            kind="body",
            work_id="W4205671217",
            version_id="arXiv:1809.08267v3",
            source_url="https://arxiv.org/pdf/1809.08267#page=33",
            locator=EvidenceLocator(kind="pdf_page_note", page=33),
            quote="Ren et al., 2018a",
            excluded_reason="reference_suffix_conflict",
            verified=True,
        )
        bad_2018a_claim = claims[0].model_copy(
            update={
                "support_sets": [
                    ["target", "published", "version", "ref", "p33_2018a"]
                ]
            }
        )
        res_2018a = evaluate(
            [bad_2018a_claim], [*evidences, conflict_p33], edges=edges
        )
        self.assertEqual(res_2018a.published_claim_ids, [])

        # 5. Removing limiting qualifier evidence withdraws the scoped claim rather than upgrading
        lim_ev = Evidence(
            evidence_id="lim_scope",
            kind="body",
            work_id="W4205671217",
            version_id="arXiv:1809.08267v3",
            source_url="https://arxiv.org/pdf/1809.08267#page=43",
            locator=EvidenceLocator(kind="pdf_page_note", page=43),
            quote="survey comparison without new experimental causal benchmark",
            verified=True,
        )
        scoped_claim = claims[0].model_copy(
            update={"limiting_evidence_ids": ["lim_scope"]}
        )
        self.assertEqual(
            evaluate([scoped_claim], [*evidences, lim_ev], edges=edges).published_claim_ids,
            ["use"],
        )
        res_lim_removed = evaluate(
            [scoped_claim],
            [*evidences, lim_ev],
            edges=edges,
            removed_evidence_ids=["lim_scope"],
        )
        self.assertEqual(res_lim_removed.published_claim_ids, [])
        self.assertEqual(res_lim_removed.claims[0].status, "withdrawn")

        # 6. Evidence retraction automatically propagates to synthesis ReportItem
        synthesis = ReportItem(
            item_id="synth_dst",
            kind="synthesis_observation",
            text="在所核查的对话综述样本中，StateNet 因领域规模可扩展性受到正面讨论。",
            claim_ids=["use"],
        )
        self.assertEqual(
            evaluate(
                claims, evidences, report_items=[synthesis], edges=edges
            ).published_report_item_ids,
            ["synth_dst"],
        )
        self.assertEqual(
            evaluate(
                claims,
                evidences,
                report_items=[synthesis],
                edges=edges,
                removed_evidence_ids=["p43"],
            ).published_report_item_ids,
            [],
        )

    def test_schema_separation_and_slice_validators(self) -> None:
        # Half-open slice [char_start, char_end) requires char_end > char_start
        with self.assertRaises(ValidationError):
            EvidenceLocator(kind="pdf_char_range", page=1, char_start=10, char_end=10)

        # URL cache key must never be stored as content_sha256
        same_digest = "a" * 64
        with self.assertRaises(ValidationError):
            DocumentSnapshot(
                snapshot_doc_id="snap:1",
                source_run_id="run:1",
                source_kind="shared_snapshot",
                provider_work_id="W4205671217",
                access=AccessRecord(status="not_cached"),
                identity=DocumentIdentityRecord(status="unverified"),
                parse=ParseRecord(status="not_attempted", readable_fulltext=False),
                content_sha256=same_digest,
                url_cache_key=same_digest,
            )

    def test_chronology_order_gate_and_self_citation_notable_exclusion(self) -> None:
        evidences, claims, attributions, _, edges, versions = (
            _build_statenet_objects_from_fixture(self.fixture)
        )

        # 1. Substantive claim on an `invalid_order` edge is rejected by L5 `chronology_order_gate`
        invalid_chron_edge = edges[0].model_copy(update={"chronology": "invalid_order"})
        res_chron = evaluate(
            claims,
            evidences,
            PublicationPolicy(forbid_invalid_chronology=True),
            attributions=attributions,
            edges=[invalid_chron_edge],
            versions=versions,
        )
        self.assertEqual(res_chron.published_claim_ids, [])
        self.assertEqual(res_chron.claims[0].status, "abstained")
        self.assertIn("chronology_invalid_order", res_chron.claims[0].reason or "")

        # 2. `self_citation` edge is excluded from `notable_scholar_positive_citing_work_ids`
        self_cite_edge = edges[0].model_copy(update={"overlap": "self_citation"})
        res_self = evaluate(
            claims,
            evidences,
            PublicationPolicy(exclude_self_citations_from_notable_positive=True),
            attributions=attributions,
            edges=[self_cite_edge],
            versions=versions,
        )
        self.assertEqual(res_self.published_claim_ids, ["use"])
        self.assertEqual(res_self.substantive_positive_citing_work_ids, ["W4205671217"])
        self.assertEqual(res_self.notable_scholar_positive_citing_work_ids, [])


if __name__ == "__main__":
    unittest.main()
