"""Live SJTU model gateway integration tests (`agent/tests/live/test_live_gateway.py`).

Explicitly separated from offline deterministic `agent/tests/test_*.py` suites per T0.
Run via:
    .venv/bin/python -m unittest discover -s agent/tests/live -v

Never weakens assertions or silently treats transport/network failures as passing.
"""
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
from agent.schemas import (
    CitationEdge,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    ExcludedMarker,
    StrictModel,
    Work,
    WorkVersion,
)
from agent.selection import extract_work_contributions
from agent.sources import load_study_input
from agent.store import StudyStore

DEV_CASES_FIXTURE = (
    Path(__file__).resolve().parent.parent
    / "fixtures"
    / "f5tts_dev_cases_fixture.json"
)


class _ProbeAnswer(StrictModel):
    status: str
    answer: int


class LiveGatewayIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        os.environ.pop("PYTHON_DOTENV_DISABLED", None)
        os.environ.pop("AGENT_OFFLINE_ONLY", None)
        load_dotenv(ROOT / ".env", interpolate=False, override=False)
        self._tmp = TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "live_study.sqlite3"
        self.store = StudyStore(self.db_path)
        self.contract = load_study_input()
        self.study_id = "study_live_integration_test"
        self.store.init_or_load_study(self.study_id, self.contract)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _require_live_api_key(self) -> str:
        api_key = os.getenv(self.contract.model.api_key_env, "")
        if not api_key:
            self.skipTest(f"未执行：{self.contract.model.api_key_env} 未配置")
        return api_key

    async def test_live_sjtu_model_gateway_smoke_probe(self) -> None:
        api_key = self._require_live_api_key()

        gw = OpenAICompatibleGateway(self.contract.model, self.store)
        try:
            res = await gw.invoke_json(
                study_id=self.study_id,
                step_id="live_smoke_probe",
                role="gateway_probe",
                messages=[
                    {
                        "role": "system",
                        "content": "Return ONLY a JSON object with keys `status` ('ok') and `answer` (integer).",
                    },
                    {
                        "role": "user",
                        "content": "What is 19 + 23? Reply in JSON.",
                    },
                ],
                response_model=_ProbeAnswer,
                max_tokens=128,
            )
        finally:
            await gw.aclose()
        self.assertTrue(
            res.ok, f"Live gateway failed: {res.outcome_kind} {res.diagnostic}"
        )
        self.assertEqual(res.parsed.answer, 42)
        self.assertGreater(res.prompt_tokens, 0)
        self.assertGreater(res.completion_tokens, 0)

        # Ensure live API key never leaked into SQLite database file
        db_text = self.db_path.read_text(encoding="utf-8", errors="ignore")
        self.assertNotIn(api_key, db_text)

    async def test_live_statenet_and_ambiguous_nbt_model_trajectories(self) -> None:
        self._require_live_api_key()

        statenet_citing_url = "https://arxiv.org/pdf/1809.08267"
        statenet_pdf = CACHE / (
            hashlib.sha256(statenet_citing_url.encode("utf-8")).hexdigest() + ".pdf"
        )
        nbt_url = "https://aclanthology.org/P17-1163.pdf"
        nbt_pdf = CACHE / (
            hashlib.sha256(nbt_url.encode("utf-8")).hexdigest() + ".pdf"
        )
        if not statenet_pdf.is_file() or not nbt_pdf.is_file():
            self.skipTest("未执行：Cached PDFs for StateNet / NBT not found in data/cache/")

        gw = OpenAICompatibleGateway(self.contract.model, self.store)
        self.addAsyncCleanup(gw.aclose)

        # 1. Live StateNet investigation (95-page survey `arXiv:1809.08267v3` citing `W2963641152`)
        _, sn_doc = load_pdf_into_snapshot_and_index(
            statenet_pdf,
            work_id="W4205671217",
            version_id="arXiv:1809.08267v3",
            expected_title="Neural Approaches to Conversational AI",
            source_url=statenet_citing_url,
            excluded_markers=[
                ExcludedMarker(
                    page=33,
                    marker="Ren et al., 2018a",
                    reason="reference_suffix_conflict",
                    expected="2018b",
                ),
                ExcludedMarker(
                    page=66,
                    marker="Ren et al., 2018a",
                    reason="reference_suffix_conflict",
                    expected="2018b",
                ),
                ExcludedMarker(
                    page=67,
                    marker="Ren et al. (2018a",
                    reason="reference_suffix_conflict",
                    expected="2018b",
                ),
            ],
        )
        sn_target = Work(
            work_id="W2963641152",
            source_ids={"doi": "10.18653/v1/d18-1299"},
            title="Towards Universal Dialogue State Tracking",
            authors=["Liliang Ren", "Kaige Xie", "Chen Lü", "Kai Yu"],
            year=2018,
            role="target",
        )
        sn_citing = Work(
            work_id="W4205671217",
            title="Neural Approaches to Conversational AI",
            authors=["Jianfeng Gao", "Michel Galley", "Lihong Li"],
            year=2019,
            role="citing",
        )
        sn_contribs = [
            Contribution(
                contribution_id="contrib:statenet",
                work_id="W2963641152",
                name="StateNet",
                kind="model",
                aliases=["universal dialogue state tracker"],
            )
        ]
        sn_target_evs = [
            Evidence(
                evidence_id="ev:target:statenet",
                kind="work_contribution",
                work_id="W2963641152",
                version_id="acl:D18-1299",
                source_url="https://aclanthology.org/D18-1299.pdf#page=1",
                locator=EvidenceLocator(kind="pdf_page_note", page=1),
                quote="Towards Universal Dialogue State Tracking proposes StateNet (Kai Yu).",
                verified=True,
            ),
            Evidence(
                evidence_id="ev:pub:statenet",
                kind="date",
                work_id="W2963641152",
                version_id="acl:D18-1299",
                source_url="https://aclanthology.org/D18-1299/",
                locator=EvidenceLocator(kind="web_snapshot", note="EMNLP 2018 Oct-Nov"),
                quote="EMNLP 2018 (October–November 2018)",
                verified=True,
            ),
        ]
        sn_edge = CitationEdge(
            edge_id="edge:W2963641152<-W4205671217",
            target_work_id="W2963641152",
            citing_work_id="W4205671217",
            sample_group="honor_lead",
            access="ok",
            chronology="strict_post_publication",
        )
        sn_versions = {
            "arXiv:1809.08267v3": WorkVersion(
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
        }

        sn_outcome = await investigate_edge(
            study_id=self.study_id,
            edge=sn_edge,
            target_work=sn_target,
            citing_work=sn_citing,
            contributions=sn_contribs,
            target_evidences=sn_target_evs,
            registered_docs={"arXiv:1809.08267v3": sn_doc},
            registered_versions=sn_versions,
            gateway=gw,
            store=self.store,
        )

        # Verify real `source="model"` events exist and published claim anchors on Page 43!
        sn_events = [
            e
            for e in self.store.list_events(self.study_id)
            if e.edge_id == sn_edge.edge_id and e.source == "model"
        ]
        self.assertGreaterEqual(len(sn_events), 1)
        self.assertGreaterEqual(len(sn_outcome.publication.published_claim_ids), 1)

        body_evs = [
            ev
            for ev in sn_outcome.evidence
            if ev.kind == "body" and ev.work_id == "W4205671217"
        ]
        self.assertTrue(any(ev.locator.page == 43 for ev in body_evs))
        self.assertTrue(any("scalable" in ev.quote.lower() for ev in body_evs))

        # Verify Jianfeng Gao 2024 ACL Fellow attribution is published with `subsequent_to_version`!
        gao_attrs = [
            a
            for a in sn_outcome.attributions
            if a.status == "published" and a.person_name == "Jianfeng Gao"
        ]
        self.assertEqual(len(gao_attrs), 1)
        self.assertEqual(gao_attrs[0].temporal_relation, "subsequent_to_version")
        self.assertEqual(gao_attrs[0].awarded_at, "2024")

        # Verify live-generated claims & attributions obey retraction ablations!
        honor_eids = [
            ev.evidence_id for ev in sn_outcome.evidence if ev.kind == "honor"
        ]
        body_eids = [ev.evidence_id for ev in body_evs]
        pol = PublicationPolicy(require_l4_for_strong_claims=True)

        no_honor_pub = evaluate(
            sn_outcome.claims,
            sn_outcome.evidence,
            pol,
            attributions=sn_outcome.attributions,
            edges=[sn_outcome.edge],
            versions=list(sn_versions.values()),
            removed_evidence_ids=honor_eids,
        )
        self.assertGreaterEqual(len(no_honor_pub.published_claim_ids), 1)
        self.assertEqual(no_honor_pub.published_attribution_ids, [])

        no_body_pub = evaluate(
            sn_outcome.claims,
            sn_outcome.evidence,
            pol,
            attributions=sn_outcome.attributions,
            edges=[sn_outcome.edge],
            versions=list(sn_versions.values()),
            removed_evidence_ids=body_eids,
        )
        self.assertEqual(no_body_pub.published_claim_ids, [])
        self.assertEqual(
            no_body_pub.published_attribution_ids, [gao_attrs[0].attribution_id]
        )
        self.assertEqual(no_body_pub.substantive_positive_citing_work_ids, [])

        # 2. Live genuinely ambiguous grouped-citation relationship:
        #    `W2243491634` (Recurrent Polynomial Network, Sun et al., 2016) <- `W2432549722` (Neural Belief Tracker, P17-1163)
        _, nbt_doc = load_pdf_into_snapshot_and_index(
            nbt_pdf,
            work_id="W2432549722",
            version_id="acl:P17-1163",
            expected_title="Neural Belief Tracker: Data-Driven Dialogue State Tracking",
            source_url=nbt_url,
        )
        rpn_target = Work(
            work_id="W2243491634",
            source_ids={"doi": "10.5087/dad.2016.303"},
            title="Recurrent Polynomial Network for Dialogue State Tracking",
            authors=["Kai Sun", "Qizhe Xie", "Kai Yu"],
            year=2016,
            role="target",
        )
        nbt_citing = Work(
            work_id="W2432549722",
            title="Neural Belief Tracker: Data-Driven Dialogue State Tracking",
            authors=[
                "Nikola Mrkšić",
                "Diarmuid Ó Séaghdha",
                "Tsung-Hsien Wen",
                "Blaise Thomson",
                "S.J. Young",
            ],
            year=2017,
            role="citing",
        )
        rpn_contribs = [
            Contribution(
                contribution_id="contrib:rpn",
                work_id="W2243491634",
                name="Recurrent Polynomial Network",
                kind="model",
                aliases=["RPN"],
            )
        ]
        rpn_target_evs = [
            Evidence(
                evidence_id="ev:target:rpn",
                kind="work_contribution",
                work_id="W2243491634",
                version_id="acl:2016.dnd-7.2",
                source_url="https://aclanthology.org/2016.dnd-7.2.pdf#page=1",
                locator=EvidenceLocator(kind="pdf_page_note", page=1),
                quote="Recurrent Polynomial Network for Dialogue State Tracking (Sun, Xie, Yu 2016).",
                verified=True,
            )
        ]
        nbt_edge = CitationEdge(
            edge_id="edge:W2243491634<-W2432549722",
            target_work_id="W2243491634",
            citing_work_id="W2432549722",
            access="ok",
        )
        nbt_versions = {
            "acl:P17-1163": WorkVersion(
                version_id="acl:P17-1163",
                work_id="W2432549722",
                date_range=DateRange(
                    date_from="2017-07-01",
                    date_to="2017-07-31",
                    date_basis="proceedings_month",
                ),
                publication_stage="published",
                source_url=nbt_url,
            )
        }

        nbt_outcome = await investigate_edge(
            study_id=self.study_id,
            edge=nbt_edge,
            target_work=rpn_target,
            citing_work=nbt_citing,
            contributions=rpn_contribs,
            target_evidences=rpn_target_evs,
            registered_docs={"acl:P17-1163": nbt_doc},
            registered_versions=nbt_versions,
            gateway=gw,
            store=self.store,
        )

        # Because P17-1163 only cites Sun et al., 2016 inside a grouped related-work list on p. 2
        # without adopting/extending RPN, system MUST NOT publish a false substantive positive claim!
        self.assertEqual(
            nbt_outcome.publication.substantive_positive_claim_ids,
            [],
            f"Grouped background citation in NBT must not produce positive adoption claim: {nbt_outcome.claims}",
        )
        nbt_events = [
            e
            for e in self.store.list_events(self.study_id)
            if e.edge_id == nbt_edge.edge_id and e.source == "model"
        ]
        self.assertGreaterEqual(len(nbt_events), 1)

    async def test_three_real_f5tts_regression_cases(self) -> None:
        """Run DEV-CAP, DEV-EMPH, DEV-IN5 on real cached PDFs; mark unavailable PDFs as '未执行'."""
        self._require_live_api_key()

        f5_url = "https://aclanthology.org/2025.acl-long.313.pdf"
        f5_pdf = CACHE / (
            hashlib.sha256(f5_url.encode("utf-8")).hexdigest() + ".pdf"
        )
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

        gw = OpenAICompatibleGateway(self.contract.model, self.store)
        self.addAsyncCleanup(gw.aclose)

        for idx, case in enumerate(fixture["cases"], start=1):
            cid = case["id"]
            src_url = case["source"]
            pdf_path = CACHE / (
                hashlib.sha256(src_url.encode("utf-8")).hexdigest() + ".pdf"
            )
            if not pdf_path.is_file():
                unexecuted_cases.append(
                    f"{cid}(未执行:本地未取到真实PDF {src_url})"
                )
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
                    date_basis="exact_day"
                    if case.get("version_date")
                    else "proceedings_month",
                ),
                source_url=src_url,
            )

            outcome = await investigate_edge(
                study_id=self.study_id,
                edge=edge,
                target_work=f5_work,
                citing_work=citing_w,
                contributions=f5_contribs,
                target_evidences=f5_evs,
                registered_docs={ver_id: doc},
                registered_versions={ver_id: ver_obj},
                gateway=gw,
                store=self.store,
                soft_rounds=4,
                hard_max_rounds=6,
            )

            self.assertGreaterEqual(
                len(outcome.publication.published_claim_ids),
                1,
                f"{cid}: expected >=1 published claim, got {outcome.claims}",
            )
            self.assertLessEqual(
                len(outcome.publication.substantive_positive_citing_work_ids),
                1,
            )

            if cid == "DEV-CAP":
                pub_names = [
                    a.person_name
                    for a in outcome.attributions
                    if a.status == "published"
                ]
                self.assertNotIn("Jinyu Li", pub_names)
                self.assertIn("Shrikanth Narayanan", pub_names)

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
                pub_claims = [c for c in outcome.claims if c.status == "published"]
                self.assertGreaterEqual(len(pub_claims), 1)
                ext_claims = [c for c in pub_claims if c.action == "extend"]
                cmp_claims = [c for c in pub_claims if c.action == "compare"]
                if ext_claims and cmp_claims:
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
                    removable = [
                        eid for eid in ext_body_ids if eid not in cmp_body_ids
                    ]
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
                            c.action
                            for c in w_emph.claims
                            if c.status == "published"
                        }
                        self.assertIn("compare", surviving_actions)

            elif cid == "DEV-IN5":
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
