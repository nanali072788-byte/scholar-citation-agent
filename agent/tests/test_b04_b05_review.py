"""B04–B05 tests: bounded state machine, 8 actions, L3 group-citation bounce, L4 debiased falsification, and live StateNet + NBT runs."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock

from dotenv import load_dotenv

from backend.storage import CACHE, ROOT

from agent.gateway import OpenAICompatibleGateway
from agent.publication import PublicationPolicy, evaluate
from agent.reading import (
    ReadingContextBudget,
    ReadingFindingsState,
    ReadingTaskSpec,
    build_context,
    index_raw_pages,
    load_pdf_into_snapshot_and_index,
)
from agent.review import investigate_edge
from agent.schemas import (
    CitationEdge,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    ExcludedMarker,
    Work,
    WorkVersion,
)
from agent.sources import load_study_input
from agent.store import StudyStore


def _chat_json(payload_str: str, prompt_tokens: int = 120, completion_tokens: int = 60) -> dict:
    return {
        "id": "chatcmpl-review-test",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": payload_str},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _mock_client(*responses: dict) -> tuple[object, AsyncMock]:
    create_mock = AsyncMock(side_effect=list(responses))
    completions = type("Completions", (), {"create": create_mock})()
    chat = type("Chat", (), {"completions": completions})()
    return type("FakeClient", (), {"chat": chat})(), create_mock


class B04B05StateMachineAndL4Tests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "review.sqlite3"
        self.store = StudyStore(self.db_path)
        self.contract = load_study_input()
        self.study_id = "study_b04_b05"
        self.store.init_or_load_study(self.study_id, self.contract)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_synthetic_citing_case(self):
        # Long-ish multi-section synthetic paper (force long-doc or test explicit actions)
        pages = [
            (
                "IN-F5: Multilingual Speech Adaptation\n"
                "Shrikanth Narayanan, Fellow, IEEE, University of Southern California\n"
                "1 Introduction\n"
                "Flow-matching speech synthesis has advanced rapidly [11, 12, 2].\n"
            ),
            (
                "2.1 Adaptation Method\n"
                "To adapt F5-TTS for Indian languages, we extend its vocabulary and add an Emphasis Encoder [11].\n"
                "3.2 Experimental Baselines\n"
                "We also compare our system against the vanilla F5-TTS base model [11] on WER.\n"
            ),
            (
                "References\n"
                "[11] Yushen Chen et al., F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching, 2025.acl-long.313.\n"
                "[12] Another Author, Vocoder Baseline, 2024.\n"
            ),
        ]
        doc = index_raw_pages(
            pages,
            version_id="isca:2026-3366",
            work_id="W9000000001",
            content_sha256="b" * 64,
            source_url="https://example.org/inf5.pdf",
        )
        target = Work(
            work_id="W4412945617",
            source_ids={"acl": "2025.acl-long.313"},
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Kai Yu"],
            year=2025,
            role="target",
        )
        citing = Work(
            work_id="W9000000001",
            title="IN-F5: Multilingual Speech Adaptation",
            authors=["Shrikanth Narayanan", "Jinyu Li"],  # Jinyu Li NOT on page 1 -> must NOT be attributed!
            year=2026,
            role="citing",
        )
        contribs = [
            Contribution(
                contribution_id="contrib:f5tts",
                work_id="W4412945617",
                name="F5-TTS",
                kind="model",
                aliases=["Sway Sampling"],
            )
        ]
        target_evs = [
            Evidence(
                evidence_id="ev:target:f5tts",
                kind="work_contribution",
                work_id="W4412945617",
                version_id="acl:2025.acl-long.313",
                source_url="https://aclanthology.org/2025.acl-long.313.pdf#page=1",
                locator=EvidenceLocator(kind="pdf_page_note", page=1),
                quote="F5-TTS flow-matching speech synthesis model (Kai Yu).",
                verified=True,
            )
        ]
        edge = CitationEdge(
            edge_id="edge:W4412945617<-W9000000001",
            target_work_id="W4412945617",
            citing_work_id="W9000000001",
            access="ok",
        )
        versions = {
            "isca:2026-3366": WorkVersion(
                version_id="isca:2026-3366",
                work_id="W9000000001",
                date_range=DateRange(
                    date_from="2026-09-01",
                    date_to="2026-09-01",
                    date_basis="proceedings_month",
                ),
                publication_stage="published",
                source_url="https://example.org/inf5.pdf",
            )
        }
        return doc, target, citing, contribs, target_evs, edge, versions

    async def test_grouped_citation_l3_bounce_dual_role_and_person_isolation(
        self,
    ) -> None:
        doc, target, citing, contribs, target_evs, edge, versions = (
            self._build_synthetic_citing_case()
        )
        intro_group_sid = next(
            s.sentence_id for s in doc.sentences if "[11, 12, 2]" in s.text
        )
        extend_sid = next(
            s.sentence_id for s in doc.sentences if "extend its vocabulary" in s.text
        )
        compare_sid = next(
            s.sentence_id for s in doc.sentences if "vanilla F5-TTS base model" in s.text
        )

        # Round 1: Model prematurely tries to submit `adopt` using ONLY grouped citation `[11, 12, 2]` -> L3 bounces `NEEDS_EVIDENCE`!
        # Round 2: Model searches document for `F5-TTS` -> finds §2.1 & §3.2
        # Round 3: Model submits BOTH `extend` (§2.1) and `compare` (§3.2)
        # Plus 2 L4 debiased falsification calls -> both `SUPPORTED` (counterexample=null)!
        client, _ = _mock_client(
            _chat_json(
                f'{{"call":{{"action":"submit","version_id":"isca:2026-3366","proposals":[{{"contribution_id":"contrib:f5tts","subject":"IN-F5","action":"adopt","object":"F5-TTS","scope":"speech synthesis","sentiment":"neutral","sentiment_target":null,"text":"采用 F5-TTS。","sentence_ids":["{intro_group_sid}"],"reference_entry_ids":["REF_11"],"limiting_sentence_ids":[]}}]}},"observed_ids":["{intro_group_sid}"],"gap":"","reason":"try grouped intro"}}'
            ),
            _chat_json(
                '{"call":{"action":"search_document","version_id":"isca:2026-3366","queries":["F5-TTS"]},"observed_ids":[],"gap":"grouped intro insufficient, search body sections","reason":"resolve L3 grouped citation gap"}'
            ),
            _chat_json(
                f'{{"call":{{"action":"submit","version_id":"isca:2026-3366","proposals":['
                f'{{"contribution_id":"contrib:f5tts","subject":"IN-F5 (§2.1)","action":"extend","object":"F5-TTS","scope":"Indian languages vocabulary extension and Emphasis Encoder","sentiment":"neutral","sentiment_target":null,"text":"作者针对印度语言扩充 F5-TTS 词表并加入重音编码器进行扩展。","sentence_ids":["{extend_sid}"],"reference_entry_ids":["REF_11"],"limiting_sentence_ids":[]}},'
                f'{{"contribution_id":"contrib:f5tts","subject":"IN-F5 (§3.2)","action":"compare","object":"F5-TTS","scope":"WER comparison against vanilla F5-TTS base model","sentiment":"neutral","sentiment_target":null,"text":"实验部分以原版 vanilla F5-TTS base model 作为 WER 比较基线。","sentence_ids":["{compare_sid}"],"reference_entry_ids":["REF_11"],"limiting_sentence_ids":[]}}'
                f']}},"observed_ids":["{extend_sid}","{compare_sid}"],"gap":"","reason":"found both extension and baseline comparison"}}'
            ),
            _chat_json(
                '{"verdict":"SUPPORTED","counterexample":null,"strongest_alternative_reading":null,"reason":"Sentence explicitly states extending F5-TTS vocabulary and adding Emphasis Encoder."}'
            ),
            _chat_json(
                '{"verdict":"SUPPORTED","counterexample":null,"strongest_alternative_reading":null,"reason":"Sentence explicitly compares against vanilla F5-TTS base model on WER."}'
            ),
        )
        gw = OpenAICompatibleGateway(
            self.contract.model, self.store, client=client, retry_backoff_seconds=0.0
        )

        outcome = await investigate_edge(
            study_id=self.study_id,
            edge=edge,
            target_work=target,
            citing_work=citing,
            contributions=contribs,
            target_evidences=target_evs,
            registered_docs={"isca:2026-3366": doc},
            registered_versions=versions,
            gateway=gw,
            store=self.store,
        )

        # Both distinct roles (`extend` and `compare`) published, counted as ONE independent citing work!
        self.assertEqual(len(outcome.publication.published_claim_ids), 2)
        actions_pub = {c.action for c in outcome.claims if c.status == "published"}
        self.assertEqual(actions_pub, {"extend", "compare"})
        self.assertEqual(
            outcome.publication.substantive_positive_citing_work_ids,
            ["W9000000001"],
        )

        # Shrikanth Narayanan (verified on page 1 + USC affiliation) attributed as IEEE Fellow;
        # Jinyu Li (NOT on page 1) was NOT attributed!
        pub_attrs = [
            a for a in outcome.attributions if a.status == "published"
        ]
        self.assertEqual(len(pub_attrs), 1)
        self.assertEqual(pub_attrs[0].person_name, "Shrikanth Narayanan")
        self.assertEqual(pub_attrs[0].honor, "IEEE Fellow")
        self.assertEqual(pub_attrs[0].temporal_relation, "prior_or_concurrent")

        # Events log includes `submit_needs_evidence` -> `search_document` -> `submit` -> `l4_falsification`
        events = self.store.list_events(self.study_id)
        model_actions = [e.action for e in events if e.source == "model"]
        self.assertIn("submit_needs_evidence", model_actions)
        self.assertIn("search_document", model_actions)
        self.assertIn("submit", model_actions)

    async def test_l4_disagreement_restricts_scope_once_then_abstains_without_looping(
        self,
    ) -> None:
        doc, target, citing, contribs, target_evs, edge, versions = (
            self._build_synthetic_citing_case()
        )
        extend_sid = next(
            s.sentence_id for s in doc.sentences if "extend its vocabulary" in s.text
        )

        # Explorer submits 1 claim; L4 round 1 returns AMBIGUOUS; code restricts scope ONCE and re-runs L4 round 2;
        # L4 round 2 STILL returns AMBIGUOUS -> must ABSTAIN immediately without looping!
        client, create_mock = _mock_client(
            _chat_json(
                f'{{"call":{{"action":"submit","version_id":"isca:2026-3366","proposals":[{{"contribution_id":"contrib:f5tts","subject":"IN-F5","action":"extend","object":"F5-TTS","scope":"all languages","sentiment":"positive","sentiment_target":"F5-TTS","text":"全面优于所有模型。","sentence_ids":["{extend_sid}"],"reference_entry_ids":["REF_11"],"limiting_sentence_ids":[]}}]}},"observed_ids":["{extend_sid}"],"gap":"","reason":"submit"}}'
            ),
            _chat_json(
                '{"verdict":"AMBIGUOUS","counterexample":"Only Indian languages mentioned, no superiority claim","strongest_alternative_reading":"Neutral adaptation only","reason":"Over-broad scope and unsupported positive praise."}'
            ),
            _chat_json(
                '{"verdict":"AMBIGUOUS","counterexample":"Positive praise still unsupported","strongest_alternative_reading":"Neutral adaptation","reason":"Still ambiguous on positive praise."}'
            ),
        )
        gw = OpenAICompatibleGateway(
            self.contract.model, self.store, client=client, retry_backoff_seconds=0.0
        )
        outcome = await investigate_edge(
            study_id=self.study_id,
            edge=edge,
            target_work=target,
            citing_work=citing,
            contributions=contribs,
            target_evidences=target_evs,
            registered_docs={"isca:2026-3366": doc},
            registered_versions=versions,
            gateway=gw,
            store=self.store,
        )
        self.assertEqual(outcome.publication.published_claim_ids, [])
        self.assertEqual(outcome.claims[0].status, "abstained")
        # Strictly 3 LLM calls total: 1 explorer + 1 L4 initial + 1 L4 restricted (no endless rewrite!)
        self.assertEqual(create_mock.await_count, 3)

    async def test_live_statenet_and_ambiguous_nbt_model_trajectories(self) -> None:
        load_dotenv(ROOT / ".env", interpolate=False)
        if not os.getenv(self.contract.model.api_key_env):
            self.skipTest("LLM_API_KEY not configured in .env")

        statenet_citing_url = "https://arxiv.org/pdf/1809.08267"
        statenet_pdf = CACHE / (
            hashlib.sha256(statenet_citing_url.encode("utf-8")).hexdigest() + ".pdf"
        )
        nbt_url = "https://aclanthology.org/P17-1163.pdf"
        nbt_pdf = CACHE / (
            hashlib.sha256(nbt_url.encode("utf-8")).hexdigest() + ".pdf"
        )
        if not statenet_pdf.is_file() or not nbt_pdf.is_file():
            self.skipTest("Cached PDFs for StateNet / NBT not found in data/cache/")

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
                ExcludedMarker(page=33, marker="Ren et al., 2018a", reason="reference_suffix_conflict", expected="2018b"),
                ExcludedMarker(page=66, marker="Ren et al., 2018a", reason="reference_suffix_conflict", expected="2018b"),
                ExcludedMarker(page=67, marker="Ren et al. (2018a", reason="reference_suffix_conflict", expected="2018b"),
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
        self.assertTrue(
            any("scalable" in ev.quote.lower() for ev in body_evs)
        )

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
        honor_eids = [ev.evidence_id for ev in sn_outcome.evidence if ev.kind == "honor"]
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
        self.assertEqual(no_body_pub.published_attribution_ids, [gao_attrs[0].attribution_id])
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
            authors=["Nikola Mrkšić", "Diarmuid Ó Séaghdha", "Tsung-Hsien Wen", "Blaise Thomson", "S.J. Young"],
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

    async def test_numeric_citation_never_triggers_vacuous_author_year_suffix_conflict(
        self,
    ) -> None:
        """Regression #1: numeric `[3]` with same-surname same-year `[27]` in bibliography must NOT trigger suffix conflict."""
        pages = [
            (
                "UniAVGen: Unified Audio and Video Generation\n"
                "1 Method\n"
                "Following the common practice in text-to-audio (TTS) [3], audios are first sampled at 24,000 Hz.\n"
            ),
            (
                "References\n"
                "[3] Yushen Chen, Zhikang Niu, Kai Yu, F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching, 2025.\n"
                "[27] C. Wu, Y. Chen et al., Another Vision Model, 2025.\n"
                "[28] Yushen Chen, Another Speech System, 2025a.\n"
            ),
        ]
        doc = index_raw_pages(
            pages,
            version_id="cvpr:2026-uniavgen",
            work_id="W4416019625",
            content_sha256="c" * 64,
            source_url="https://example.org/uniavgen.pdf",
        )
        target = Work(
            work_id="W4412945617",
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Kai Yu"],
            year=2025,
            role="target",
        )
        citing = Work(
            work_id="W4416019625",
            title="UniAVGen: Unified Audio and Video Generation",
            authors=["Author A"],
            year=2026,
            role="citing",
        )
        contribs = [
            Contribution(
                contribution_id="contrib:f5tts",
                work_id="W4412945617",
                name="F5-TTS",
            )
        ]
        target_evs = [
            Evidence(
                evidence_id="ev:target:f5",
                kind="work_contribution",
                work_id="W4412945617",
                locator=EvidenceLocator(kind="metadata_record"),
                quote="F5-TTS",
            )
        ]
        sid = next(s.sentence_id for s in doc.sentences if "[3]" in s.text)
        # Also test Regression #4 here: omit outer `reason` on `submit`!
        client, create_mock = _mock_client(
            _chat_json(
                f'{{"call":{{"action":"submit","version_id":"cvpr:2026-uniavgen","proposals":['
                f'{{"contribution_id":"contrib:f5tts","subject":"Audio branch","action":"background",'
                f'"object":"F5-TTS","scope":"24kHz audio sampling practice","sentiment":"neutral",'
                f'"text":"音频分支遵循 [3] 等 TTS 常见做法采用 24kHz 采样率。","sentence_ids":["{sid}"],'
                f'"reference_entry_ids":["REF_3"],"explanation":"numeric [3] cites F5-TTS"}}]'
                f'}}}}'
            )
        )
        gw = OpenAICompatibleGateway(
            self.contract.model, self.store, client=client, retry_backoff_seconds=0.0
        )
        outcome = await investigate_edge(
            study_id=self.study_id,
            edge=CitationEdge(
                edge_id="edge:W4412945617<-W4416019625",
                target_work_id="W4412945617",
                citing_work_id="W4416019625",
                access="ok",
            ),
            target_work=target,
            citing_work=citing,
            contributions=contribs,
            target_evidences=target_evs,
            registered_docs={"cvpr:2026-uniavgen": doc},
            registered_versions={
                "cvpr:2026-uniavgen": WorkVersion(
                    version_id="cvpr:2026-uniavgen", work_id="W4416019625"
                )
            },
            gateway=gw,
            store=self.store,
        )
        self.assertEqual(len(outcome.publication.published_claim_ids), 1)
        body_evs = [e for e in outcome.evidence if e.kind == "body"]
        self.assertIsNone(body_evs[0].excluded_reason)
        # Zero format_repair turns wasted when outer `reason` omitted on `submit`!
        self.assertEqual(create_mock.await_count, 1)

    def test_short_doc_threshold_75k_delivers_standard_paper_in_full_and_survey_structured(
        self,
    ) -> None:
        """Regression #2: 45k-char standard conference paper uses full_short_document; 95k survey uses structured_long_document."""
        target = Work(work_id="W1", title="Target Paper", authors=["Kai Yu"], year=2024, role="target")
        task = ReadingTaskSpec(edge_id="e1", target_work=target)

        conf_pages = [f"Section {i}\n" + ("Standard conference prose sentence. " * 125) for i in range(1, 11)]
        conf_doc = index_raw_pages(conf_pages, version_id="v_conf", work_id="W2")
        conf_chars = sum(len(p.normalized_page_text) for p in conf_doc.pages)
        self.assertGreater(conf_chars, 40000)
        self.assertLess(conf_chars, 75000)
        conf_ctx = build_context(task, conf_doc, ReadingFindingsState(), ReadingContextBudget())
        self.assertEqual(conf_ctx["delivery_mode"], "full_short_document")

        survey_pages = [f"Chapter {i}\n" + ("Long monograph survey text sentence. " * 135) for i in range(1, 22)]
        survey_doc = index_raw_pages(survey_pages, version_id="v_survey", work_id="W3")
        survey_chars = sum(len(p.normalized_page_text) for p in survey_doc.pages)
        self.assertGreater(survey_chars, 85000)
        survey_ctx = build_context(task, survey_doc, ReadingFindingsState(), ReadingContextBudget())
        self.assertEqual(survey_ctx["delivery_mode"], "structured_long_document")

    async def test_calibrated_l3_grouped_citation_escalates_to_l4_when_all_anchors_read(
        self,
    ) -> None:
        """Regression #3: hypernym comparison on sole grouped citation flags L3 NEEDS_REVIEW and lets L4 adjudicate."""
        pages = [
            (
                "Neural Dialogue State Tracker\n"
                "2 Related Work\n"
                "Unlike prior POMDP dialogue trackers (Williams, 2007; Young et al., 2010) that require "
                "hand-crafted state partitions, our neural model learns continuous representations.\n"
            ),
            (
                "References\n"
                "Williams, J. (2007). Partially observable Markov decision processes. In Spoken Dialogue.\n"
                "\n"
                "Young, S., Gasic, M., Thomson, B., and Yu, K. (2010). The Hidden Information State model: "
                "A practical framework for POMDP-based spoken dialogue management. CSL.\n"
            ),
        ]
        doc = index_raw_pages(
            pages,
            version_id="acl:neural-dst",
            work_id="W7000000001",
            content_sha256="d" * 64,
            source_url="https://example.org/ndst.pdf",
        )
        target = Work(
            work_id="W2115101920",
            title="The Hidden Information State model: A practical framework for POMDP-based spoken dialogue management",
            authors=["S.J. Young", "Milica Gasic", "Blaise Thomson", "Kai Yu"],
            year=2010,
            role="target",
        )
        citing = Work(
            work_id="W7000000001",
            title="Neural Dialogue State Tracker",
            authors=["Author B"],
            year=2018,
            role="citing",
        )
        sid = next(s.sentence_id for s in doc.sentences if "Young et al., 2010" in s.text)
        rid = doc.references[-1].entry_id

        client, create_mock = _mock_client(
            _chat_json(
                f'{{"call":{{"action":"submit","version_id":"acl:neural-dst","proposals":['
                f'{{"contribution_id":null,"subject":"Related Work contrast","action":"compare",'
                f'"object":"POMDP dialogue trackers including Young et al. (2010)","scope":"hand-crafted state partitions vs continuous neural representations",'
                f'"sentiment":"neutral","text":"相关工作将包括 Young et al. (2010) 在内的 POMDP 对话跟踪方法作为依赖人工状态划分的对比基线类。",'
                f'"sentence_ids":["{sid}"],"reference_entry_ids":["{rid}"]}}]}}}}'
            ),
            _chat_json(
                '{"verdict":"SUPPORTED","counterexample":null,"strongest_alternative_reading":null,'
                '"reason":"Class-level contrast explicitly applies to the cited POMDP trackers including Young et al. (2010)."}'
            ),
        )
        gw = OpenAICompatibleGateway(
            self.contract.model, self.store, client=client, retry_backoff_seconds=0.0
        )
        outcome = await investigate_edge(
            study_id=self.study_id,
            edge=CitationEdge(
                edge_id="edge:W2115101920<-W7000000001",
                target_work_id="W2115101920",
                citing_work_id="W7000000001",
                access="ok",
            ),
            target_work=target,
            citing_work=citing,
            contributions=[],
            target_evidences=[
                Evidence(
                    evidence_id="ev:target:his",
                    kind="work_contribution",
                    work_id="W2115101920",
                    locator=EvidenceLocator(kind="metadata_record"),
                    quote="HIS POMDP model",
                )
            ],
            registered_docs={"acl:neural-dst": doc},
            registered_versions={
                "acl:neural-dst": WorkVersion(
                    version_id="acl:neural-dst", work_id="W7000000001"
                )
            },
            gateway=gw,
            store=self.store,
        )
        # Not hard-blocked by L3: escalated to L4 with L3 risk record and published upon L4 SUPPORTED!
        self.assertEqual(len(outcome.publication.published_claim_ids), 1)
        layers = [(r.layer, r.verdict) for r in outcome.claims[0].review]
        self.assertIn(("L3_attribution", "NEEDS_REVIEW"), layers)
        self.assertIn(("L4_semantic", "SUPPORTED"), layers)
        self.assertEqual(create_mock.await_count, 2)


if __name__ == "__main__":
    unittest.main()
