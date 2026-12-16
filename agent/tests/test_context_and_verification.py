"""T4 offline tests: Context Manager (`agent/context`), per-proposal verification (`agent/verification`), and modular single-edge loop (`agent/review`).

Covers all 7 T4.3 core verification regressions:
1. Explicit wrong `reference_entry_ids` NEVER silently fall back to `binding.matched_entry_ids`;
   omitted `reference_entry_ids` auto-fills ONLY when binding is unique, conflict-free, and deterministic.
2. Multi-proposal `SubmitAction` batch isolation: passing proposals are banked & published even when a
   sibling proposal fails or triggers follow-up.
3. Retry / round exhaustion NEVER allows failed or unresolved `NEEDS_EVIDENCE` proposals to leak into L4/L5 publication.
4. `undelivered_evidence_guard` catches sentences present in `ParsedDocumentIndex` that were NEVER delivered
   to the model's context, succeeding only after `read_passages` delivers them.
5. Cross-version workspace & proposal isolation on `request_version` + dynamic alias discovery on `search_document`.
6. Complete persistence of L2/L3/L4 `VerificationRecord` chains and L5 `l2_l3_gate` enforcement.
7. Semantic-expansion check between structured `(action, sentiment, sentiment_target)` and final Chinese `text`.
"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock

from agent.context import (
    ReadingContextBudget,
    ReadingTaskSpec,
    assemble_context,
)
from agent.gateway import OpenAICompatibleGateway
from agent.publication import PublicationPolicy, evaluate
from agent.reading import (
    ReadingFindingsState,
    bind_target_references,
    index_raw_pages,
)
from agent.review import investigate_edge
from agent.schemas import (
    CandidateClaimProposal,
    CitationEdge,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    Work,
    WorkVersion,
)
from agent.sources import load_study_input
from agent.store import StudyStore
from agent.tests._offline_guard import install_offline_network_guard
from agent.verification import (
    adjudicate_submitted_proposals,
    check_statement_vs_structured_fields,
)

install_offline_network_guard()


def _chat_json(payload: dict | str, prompt_tokens: int = 120, completion_tokens: int = 60) -> dict:
    content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return {
        "id": "chatcmpl-t4-test",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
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


class ContextAndVerificationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "t4.sqlite3"
        self.store = StudyStore(self.db_path)
        self.contract = load_study_input()
        self.study_id = "study_t4_test"
        self.store.init_or_load_study(self.study_id, self.contract)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_base_case(self, *, duplicate_ref: bool = False):
        refs_text = (
            "References\n"
            "[11] Yushen Chen, Zhikang Niu, Kai Yu, F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching, 2025.acl-long.313.\n"
            "[12] Another Team, Generic Speech Vocoder Baseline, 2024.\n"
        )
        if duplicate_ref:
            refs_text += (
                "[25] Yushen Chen, Kai Yu, F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching (Preprint), 2024.\n"
            )
        pages = [
            (
                "Adaptive Speech Synthesis Benchmark\n"
                "Alice Researcher, MIT\n"
                "1 Introduction\n"
                "Recent flow-matching TTS systems [11, 12] synthesize natural speech.\n"
            ),
            (
                "2 Method\n"
                "We extend F5-TTS [11] with a prosody adapter for dialectal synthesis.\n"
                "3 Experiments\n"
                "Table 1 compares our system against vanilla F5-TTS [11] on LibriSpeech-PC.\n"
            ),
            refs_text,
        ]
        doc = index_raw_pages(
            pages,
            version_id="ver:v1",
            work_id="W9100000001",
            content_sha256="d" * 64,
            source_url="https://example.org/adaptive.pdf",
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
            work_id="W9100000001",
            title="Adaptive Speech Synthesis Benchmark",
            authors=["Alice Researcher"],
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
                generic_mechanisms=["DiT", "Flow Matching"],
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
                quote="F5-TTS flow-matching speech synthesis model.",
                verified=True,
            ),
            Evidence(
                evidence_id="ev:target:date",
                kind="date",
                work_id="W4412945617",
                version_id="acl:2025.acl-long.313",
                source_url="https://aclanthology.org/2025.acl-long.313.pdf",
                locator=EvidenceLocator(kind="metadata_record", note="target_date"),
                quote="2025-07",
                verified=True,
            ),
        ]
        edge = CitationEdge(
            edge_id="edge:W4412945617<-W9100000001",
            target_work_id="W4412945617",
            citing_work_id="W9100000001",
            version_ids=["ver:v1"],
            access="ok",
            chronology="strict_post_publication",
            overlap="no_overlap_found",
        )
        versions = {
            "ver:v1": WorkVersion(
                version_id="ver:v1",
                work_id="W9100000001",
                version_label="published_2026",
                date_range=DateRange(
                    date_from="2026-02-01",
                    date_to="2026-02-01",
                    date_basis="month_bound",
                ),
                publication_stage="published",
                source_url="https://example.org/adaptive.pdf",
                snapshot_ref="snap:ver:v1",
            )
        }
        return doc, target, citing, contribs, target_evs, edge, versions

    def test_context_serialized_token_budget_and_delivered_ids(self) -> None:
        doc, target, _citing, contribs, *_ = self._make_base_case()
        binding = bind_target_references(doc, target_work=target)
        task = ReadingTaskSpec(
            edge_id="edge:test",
            target_work=target,
            contributions=contribs,
            available_versions=[doc.version_id],
        )
        # 1. Standard short budget delivers full document without withholding material
        asm_short = assemble_context(
            task,
            doc,
            ReadingFindingsState(version_id=doc.version_id, binding=binding),
            ReadingContextBudget(),
            role="explorer",
        )
        self.assertEqual(asm_short.delivery_mode, "full_short_document")
        self.assertEqual(
            set(asm_short.delivered_sentence_ids),
            {s.sentence_id for s in doc.sentences},
        )
        self.assertEqual(asm_short.unread_anchor_sentence_ids, [])

        # 2. Tight serialized-token budget switches to `structured_long_document` even when char threshold is large
        asm_long = assemble_context(
            task,
            doc,
            ReadingFindingsState(version_id=doc.version_id, binding=binding),
            ReadingContextBudget(
                short_doc_char_threshold=500000,
                max_full_delivery_tokens=200,
                safety_margin_tokens=50,
                max_anchor_previews=1,
            ),
            role="explorer",
        )
        self.assertEqual(asm_long.delivery_mode, "structured_long_document")
        self.assertLess(len(asm_long.delivered_sentence_ids), len(doc.sentences))
        self.assertGreaterEqual(len(asm_long.unread_anchor_sentence_ids), 1)
        for unread_sid in asm_long.unread_anchor_sentence_ids:
            self.assertNotIn(unread_sid, asm_long.delivered_sentence_ids)

    async def test_batch_submit_isolates_passing_from_failing_proposals(self) -> None:
        """T4.3 #1 & #2: 1 valid proposal + 1 proposal with explicit wrong reference_entry_ids in one batch."""
        doc, target, citing, contribs, target_evs, edge, versions = self._make_base_case()
        extend_sid = next(s.sentence_id for s in doc.sentences if "prosody adapter" in s.text)
        compare_sid = next(s.sentence_id for s in doc.sentences if "Table 1 compares" in s.text)
        ref_target = next(r.entry_id for r in doc.references if r.ref_number == "11")
        ref_wrong = next(r.entry_id for r in doc.references if r.ref_number == "12")

        # Round 1: batch of 2 proposals:
        #   Proposal 1 (`extend`, REF_11) -> PASS & banked!
        #   Proposal 2 (`compare`, explicit wrong REF_12) -> NEEDS_EVIDENCE (never silently falls back to REF_11!)
        # Round 2: explorer calls `abstain` on the remaining gap -> Proposal 1 MUST STILL proceed to L4 and publish,
        #          while Proposal 2 is persisted as `abstained` and NEVER published!
        client, create_mock = _mock_client(
            _chat_json(
                {
                    "call": {
                        "action": "submit",
                        "version_id": "ver:v1",
                        "proposals": [
                            {
                                "contribution_id": "contrib:f5tts",
                                "subject": "Adaptive Speech System",
                                "action": "extend",
                                "object": "F5-TTS",
                                "scope": "dialectal prosody adapter",
                                "sentiment": "neutral",
                                "sentiment_target": None,
                                "text": "施引论文在方言语音合成中为 F5-TTS 增加了韵律适配器。",
                                "sentence_ids": [extend_sid],
                                "reference_entry_ids": [ref_target],
                                "limiting_sentence_ids": [],
                            },
                            {
                                "contribution_id": "contrib:f5tts",
                                "subject": "Table 1 Benchmark",
                                "action": "compare",
                                "object": "F5-TTS",
                                "scope": "LibriSpeech-PC",
                                "sentiment": "descriptive",
                                "sentiment_target": None,
                                "text": "表 1 在 LibriSpeech-PC 上与原始 F5-TTS 进行了对比。",
                                "sentence_ids": [compare_sid],
                                "reference_entry_ids": [ref_wrong],
                                "limiting_sentence_ids": [],
                            },
                        ],
                    },
                    "observed_ids": [extend_sid, compare_sid],
                    "gap": "",
                    "reason": "submit two findings",
                }
            ),
            _chat_json(
                {
                    "call": {
                        "action": "abstain",
                        "unresolved_gap": "Dropping second proposal with wrong ref",
                    },
                    "observed_ids": [],
                    "gap": "wrong ref",
                    "reason": "abstain remaining",
                }
            ),
            _chat_json(
                {
                    "verdict": "SUPPORTED",
                    "counterexample": None,
                    "strongest_alternative_reading": None,
                    "reason": "Directly supported by extend_sid.",
                }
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
            registered_docs={"ver:v1": doc},
            registered_versions=versions,
            gateway=gw,
            store=self.store,
        )
        self.assertEqual(create_mock.await_count, 3)
        self.assertEqual(len(outcome.publication.published_claim_ids), 1)
        pub_claims = [c for c in outcome.claims if c.status == "published"]
        non_pub_claims = [c for c in outcome.claims if c.status != "published"]
        self.assertEqual(len(pub_claims), 1)
        self.assertEqual(pub_claims[0].action, "extend")
        self.assertEqual(len(non_pub_claims), 1)
        self.assertEqual(non_pub_claims[0].action, "compare")
        self.assertIn(non_pub_claims[0].status, {"abstained", "rejected"})
        self.assertTrue(
            any(r.check_name == "explicit_reference_entry_check" for r in non_pub_claims[0].review)
        )

    def test_explicit_wrong_reference_vs_unique_autofill_rules(self) -> None:
        """T4.3 #1: Omitted reference_entry_ids auto-fills ONLY when unique & conflict-free."""
        doc_unique, target, *_ = self._make_base_case(duplicate_ref=False)
        binding_unique = bind_target_references(doc_unique, target_work=target)
        extend_sid = next(s.sentence_id for s in doc_unique.sentences if "prosody adapter" in s.text)

        prop_omitted = CandidateClaimProposal(
            contribution_id="contrib:f5tts",
            subject="Method",
            action="extend",
            object="F5-TTS",
            scope="dialectal synthesis",
            sentiment="neutral",
            text="在方言合成中扩展了 F5-TTS。",
            sentence_ids=[extend_sid],
            reference_entry_ids=[],
        )
        res_unique = adjudicate_submitted_proposals(
            [prop_omitted],
            doc=doc_unique,
            binding=binding_unique,
            delivered_sentence_ids={s.sentence_id for s in doc_unique.sentences},
            read_sentence_ids={s.sentence_id for s in doc_unique.sentences},
            target_aliases=["F5-TTS"],
            can_request_followup=False,
        )
        self.assertEqual(len(res_unique.ready_for_l4), 1)
        self.assertEqual(
            res_unique.ready_for_l4[0].resolved_reference_entry_ids,
            binding_unique.matched_entry_ids,
        )
        self.assertTrue(
            any(
                r.check_name == "deterministic_unique_reference_autofill"
                for r in res_unique.ready_for_l4[0].verification_records
            )
        )

        # Now test when 2 bibliography entries match target (`len(matched_entry_ids) == 2`):
        # substantive omitted `reference_entry_ids` MUST refuse auto-fill!
        doc_dup, *_ = self._make_base_case(duplicate_ref=True)
        binding_dup = bind_target_references(doc_dup, target_work=target)
        self.assertEqual(len(binding_dup.matched_entry_ids), 2)
        extend_sid_dup = next(s.sentence_id for s in doc_dup.sentences if "prosody adapter" in s.text)
        prop_omitted_dup = prop_omitted.model_copy(update={"sentence_ids": [extend_sid_dup]})
        res_dup = adjudicate_submitted_proposals(
            [prop_omitted_dup],
            doc=doc_dup,
            binding=binding_dup,
            delivered_sentence_ids={s.sentence_id for s in doc_dup.sentences},
            read_sentence_ids={s.sentence_id for s in doc_dup.sentences},
            target_aliases=["F5-TTS"],
            can_request_followup=False,
        )
        self.assertEqual(res_dup.ready_for_l4, [])
        self.assertEqual(len(res_dup.terminal_failed), 1)
        self.assertEqual(res_dup.terminal_failed[0].verdict, "ABSTAIN")

    async def test_undelivered_evidence_guard_blocks_unseen_sentence_until_read_passages(self) -> None:
        """T4.3 #4: Sentence exists in document index, but was NOT delivered to model context until `read_passages`."""
        doc, target, citing, contribs, target_evs, edge, versions = self._make_base_case()
        compare_sid = next(s.sentence_id for s in doc.sentences if "Table 1 compares" in s.text)
        ref_target = next(r.entry_id for r in doc.references if r.ref_number == "11")

        # Force `structured_long_document` with `max_anchor_previews_override=1` so `compare_sid` (3rd anchor) is UNDELIVERED in Round 1!
        client, create_mock = _mock_client(
            # Round 1: tries to submit `compare_sid` before reading it -> caught by `undelivered_evidence_guard`!
            _chat_json(
                {
                    "call": {
                        "action": "submit",
                        "version_id": "ver:v1",
                        "proposals": [
                            {
                                "contribution_id": "contrib:f5tts",
                                "subject": "Table 1",
                                "action": "compare",
                                "object": "F5-TTS",
                                "scope": "LibriSpeech-PC",
                                "sentiment": "descriptive",
                                "sentiment_target": None,
                                "text": "表 1 在 LibriSpeech-PC 上对比了 F5-TTS 基线。",
                                "sentence_ids": [compare_sid],
                                "reference_entry_ids": [ref_target],
                                "limiting_sentence_ids": [],
                            }
                        ],
                    },
                    "observed_ids": [],
                    "gap": "",
                    "reason": "premature submit on undelivered sentence_id",
                }
            ),
            # Round 2: reads `compare_sid` via `read_passages`
            _chat_json(
                {
                    "call": {
                        "action": "read_passages",
                        "version_id": "ver:v1",
                        "passage_ids": [compare_sid],
                        "pages": [],
                        "include_adjacent": False,
                    },
                    "observed_ids": [],
                    "gap": "inspect compare_sid",
                    "reason": "read undelivered anchor sentence",
                }
            ),
            # Round 3: re-submits `compare_sid` after it was delivered -> PASS -> L4 SUPPORTED!
            _chat_json(
                {
                    "call": {
                        "action": "submit",
                        "version_id": "ver:v1",
                        "proposals": [
                            {
                                "contribution_id": "contrib:f5tts",
                                "subject": "Table 1",
                                "action": "compare",
                                "object": "F5-TTS",
                                "scope": "LibriSpeech-PC",
                                "sentiment": "descriptive",
                                "sentiment_target": None,
                                "text": "表 1 在 LibriSpeech-PC 上对比了 F5-TTS 基线。",
                                "sentence_ids": [compare_sid],
                                "reference_entry_ids": [ref_target],
                                "limiting_sentence_ids": [],
                            }
                        ],
                    },
                    "observed_ids": [compare_sid],
                    "gap": "",
                    "reason": "submit after reading compare_sid",
                }
            ),
            _chat_json(
                {
                    "verdict": "SUPPORTED",
                    "counterexample": None,
                    "strongest_alternative_reading": None,
                    "reason": "Supported by Table 1 baseline comparison sentence.",
                }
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
            registered_docs={"ver:v1": doc},
            registered_versions=versions,
            gateway=gw,
            store=self.store,
            short_doc_char_threshold=10,
            max_anchor_previews_override=1,
        )
        self.assertEqual(create_mock.await_count, 4)
        self.assertEqual(len(outcome.publication.published_claim_ids), 1)
        events = self.store.list_events(self.study_id)
        self.assertTrue(
            any(
                e.action == "submit_needs_evidence" and "NEVER delivered to model context" in e.reason
                for e in events
            )
        )

    async def test_exhausted_retry_and_stagnant_resubmission_never_leak_to_publication(self) -> None:
        """T4.3 #3 & #6: Stagnant duplicate resubmission and exhausted retry budget NEVER leak into publication."""
        doc, target, citing, contribs, target_evs, edge, versions = self._make_base_case()
        extend_sid = next(s.sentence_id for s in doc.sentences if "prosody adapter" in s.text)
        ref_wrong = next(r.entry_id for r in doc.references if r.ref_number == "12")

        bad_submit = {
            "call": {
                "action": "submit",
                "version_id": "ver:v1",
                "proposals": [
                    {
                        "contribution_id": "contrib:f5tts",
                        "subject": "Adaptive Speech System",
                        "action": "extend",
                        "object": "F5-TTS",
                        "scope": "dialectal synthesis",
                        "sentiment": "neutral",
                        "sentiment_target": None,
                        "text": "扩展了 F5-TTS。",
                        "sentence_ids": [extend_sid],
                        "reference_entry_ids": [ref_wrong],
                        "limiting_sentence_ids": [],
                    }
                ],
            },
            "observed_ids": [extend_sid],
            "gap": "",
            "reason": "submit with wrong ref",
        }

        # Round 1 -> NEEDS_EVIDENCE (consumes l3_retry_used=True)
        # Round 2 -> identical submission without reading new material -> stagnant_resubmission_guard -> ABSTAIN (0 L4 calls!)
        client, create_mock = _mock_client(_chat_json(bad_submit), _chat_json(bad_submit))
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
            registered_docs={"ver:v1": doc},
            registered_versions=versions,
            gateway=gw,
            store=self.store,
        )
        self.assertEqual(create_mock.await_count, 2)
        self.assertEqual(outcome.publication.published_claim_ids, [])
        self.assertEqual(len(outcome.claims), 1)
        self.assertEqual(outcome.claims[0].status, "abstained")
        self.assertTrue(
            any(r.check_name == "stagnant_resubmission_guard" for r in outcome.claims[0].review)
        )

        # Even if someone passed a claim carrying an L2/L3 REJECT/ABSTAIN record with non-empty support_sets to L5 `evaluate`,
        # `l2_l3_gate` in `publication.py` deterministically blocks it!
        tampered = outcome.claims[0].model_copy(
            update={"status": "candidate", "support_sets": [["ev:target:f5tts"]]}
        )
        pub_check = evaluate(
            [tampered],
            target_evs,
            PublicationPolicy(require_l4_for_strong_claims=False),
        )
        self.assertEqual(pub_check.published_claim_ids, [])
        self.assertIn(pub_check.claims[0].status, {"abstained", "rejected"})

    def test_semantic_expansion_between_structured_fields_and_chinese_statement_blocked(self) -> None:
        """T4.3 #7 & T4.4: Weak structured proposition smuggling stronger Chinese conclusion is rejected."""
        p_praise_under_neutral = CandidateClaimProposal(
            subject="Benchmark",
            action="compare",
            object="F5-TTS",
            scope="LibriSpeech",
            sentiment="descriptive",
            text="施引论文盛赞 F5-TTS 在语音质量上的卓越优越性。",
            sentence_ids=["S_p2_001"],
        )
        self.assertIsNotNone(check_statement_vs_structured_fields(p_praise_under_neutral))

        p_arch_under_reuse = CandidateClaimProposal(
            subject="AudioScorer",
            action="reuse_resource",
            object="F5-TTS samples",
            scope="evaluation audio",
            sentiment="neutral",
            text="施引论文采用了核心模型架构生成评测语音。",
            sentence_ids=["S_p2_001"],
        )
        self.assertIsNotNone(check_statement_vs_structured_fields(p_arch_under_reuse))

        p_endorsement = CandidateClaimProposal(
            subject="Paper",
            action="evaluate",
            object="F5-TTS",
            scope="Section 2",
            sentiment="positive",
            sentiment_target="F5-TTS",
            text="知名学者本人亲自推荐 F5-TTS 方法。",
            sentence_ids=["S_p2_001"],
        )
        self.assertIsNotNone(check_statement_vs_structured_fields(p_endorsement))

    async def test_version_switch_isolation_and_dynamic_alias_discovery(self) -> None:
        """T4.3 #5: Switching versions via `request_version` strictly isolates delivered IDs & discovers in-doc alias."""
        v1_pages = [
            (
                "Multi-Version Speech Study (v1 Preprint)\n"
                "Alice Researcher\n"
                "1 Introduction\n"
                "Early draft mentions flow TTS [11] only in passing.\n"
            ),
            (
                "References\n"
                "[11] Yushen Chen, Kai Yu, F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching, 2025.\n"
            ),
        ]
        v2_pages = [
            (
                "Multi-Version Speech Study (v2 Camera Ready)\n"
                "Alice Researcher\n"
                "1 Introduction\n"
                "We abbreviate F5-TTS [11] as Fairytaler-FM throughout our experiments.\n"
            ),
            (
                "2 Ablation\n"
                "Fairytaler-FM achieves lower WER than autoregressive baselines on zero-shot cloning.\n"
            ),
            (
                "References\n"
                "[11] Yushen Chen, Kai Yu, F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching, 2025.\n"
            ),
        ]
        doc_v1 = index_raw_pages(
            v1_pages,
            version_id="arxiv:v1",
            work_id="W9200000002",
            content_sha256="1" * 64,
            source_url="https://arxiv.org/pdf/2601.00001v1.pdf",
        )
        doc_v2 = index_raw_pages(
            v2_pages,
            version_id="acl:v2",
            work_id="W9200000002",
            content_sha256="2" * 64,
            source_url="https://aclanthology.org/2026.acl-long.99.pdf",
        )
        # Verify identical bare sentence ID exists in both versions with different text!
        common_sids = {s.sentence_id for s in doc_v1.sentences} & {
            s.sentence_id for s in doc_v2.sentences
        }
        self.assertTrue(common_sids)

        ablation_sid_v2 = next(
            s.sentence_id for s in doc_v2.sentences if "Fairytaler-FM achieves lower WER" in s.text
        )
        ref_v2 = doc_v2.references[0].entry_id

        target = Work(
            work_id="W4412945617",
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Kai Yu"],
            year=2025,
            role="target",
        )
        citing = Work(
            work_id="W9200000002",
            title="Multi-Version Speech Study",
            authors=["Alice Researcher"],
            year=2026,
            role="citing",
        )
        contribs = [
            Contribution(
                contribution_id="contrib:f5tts",
                work_id="W4412945617",
                name="F5-TTS",
                kind="model",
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
                quote="F5-TTS model.",
                verified=True,
            ),
            Evidence(
                evidence_id="ev:target:date",
                kind="date",
                work_id="W4412945617",
                version_id="acl:2025.acl-long.313",
                source_url="https://aclanthology.org/2025.acl-long.313.pdf",
                locator=EvidenceLocator(kind="metadata_record", note="target_date"),
                quote="2025-07",
                verified=True,
            ),
        ]
        edge = CitationEdge(
            edge_id="edge:W4412945617<-W9200000002",
            target_work_id="W4412945617",
            citing_work_id="W9200000002",
            version_ids=["arxiv:v1"],
            access="ok",
            chronology="strict_post_publication",
            overlap="no_overlap_found",
        )
        versions = {
            "arxiv:v1": WorkVersion(
                version_id="arxiv:v1",
                work_id="W9200000002",
                date_range=DateRange(date_from="2026-01-01", date_to="2026-01-01", date_basis="exact_day"),
                publication_stage="preprint",
                source_url="https://arxiv.org/pdf/2601.00001v1.pdf",
                snapshot_ref="snap:v1",
            ),
            "acl:v2": WorkVersion(
                version_id="acl:v2",
                work_id="W9200000002",
                date_range=DateRange(date_from="2026-05-01", date_to="2026-05-01", date_basis="proceedings_month"),
                publication_stage="published",
                source_url="https://aclanthology.org/2026.acl-long.99.pdf",
                snapshot_ref="snap:v2",
            ),
        }

        client, create_mock = _mock_client(
            # Round 1 on `arxiv:v1`: requests camera-ready version `acl:v2`
            _chat_json(
                {
                    "call": {"action": "request_version", "version_id": "acl:v2"},
                    "observed_ids": [],
                    "gap": "check camera-ready version",
                    "reason": "switch to published version acl:v2",
                }
            ),
            # Round 2 on `acl:v2`: searches `Fairytaler-FM` -> dynamically discovers alias from intro sentence citing `[11]`!
            _chat_json(
                {
                    "call": {
                        "action": "search_document",
                        "version_id": "acl:v2",
                        "queries": ["Fairytaler-FM"],
                    },
                    "observed_ids": [],
                    "gap": "locate Fairytaler-FM ablation",
                    "reason": "search in-paper alias Fairytaler-FM",
                }
            ),
            # Round 3 on `acl:v2`: submits `ablation_sid_v2` (which mentions `Fairytaler-FM` without `[11]`) -> grounded via discovered alias!
            _chat_json(
                {
                    "call": {
                        "action": "submit",
                        "version_id": "acl:v2",
                        "proposals": [
                            {
                                "contribution_id": "contrib:f5tts",
                                "subject": "Section 2 Ablation",
                                "action": "compare",
                                "object": "F5-TTS (Fairytaler-FM)",
                                "scope": "zero-shot cloning WER",
                                "sentiment": "descriptive",
                                "sentiment_target": None,
                                "text": "在零样本语音克隆消融实验中对比了 F5-TTS（文中简称 Fairytaler-FM）的词错率。",
                                "sentence_ids": [ablation_sid_v2],
                                "reference_entry_ids": [ref_v2],
                                "limiting_sentence_ids": [],
                            }
                        ],
                    },
                    "observed_ids": [ablation_sid_v2],
                    "gap": "",
                    "reason": "submit grounded comparison from acl:v2",
                }
            ),
            _chat_json(
                {
                    "verdict": "SUPPORTED",
                    "counterexample": None,
                    "strongest_alternative_reading": None,
                    "reason": "Fairytaler-FM alias defined as F5-TTS [11] and compared on zero-shot cloning WER.",
                }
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
            registered_docs={"arxiv:v1": doc_v1, "acl:v2": doc_v2},
            registered_versions=versions,
            gateway=gw,
            store=self.store,
        )
        self.assertEqual(create_mock.await_count, 4)
        self.assertEqual(len(outcome.publication.published_claim_ids), 1)
        pub_claim = next(c for c in outcome.claims if c.status == "published")
        # Verify every citing evidence in `pub_claim.support_sets[0]` belongs strictly to `acl:v2` (zero cross-version mixing!)
        ev_by_id = {e.evidence_id: e for e in outcome.evidence}
        citing_ver_ids = {
            ev_by_id[eid].version_id
            for eid in pub_claim.support_sets[0]
            if ev_by_id[eid].work_id == "W9200000002"
        }
        self.assertEqual(citing_ver_ids, {"acl:v2"})


if __name__ == "__main__":
    unittest.main()
