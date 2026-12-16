"""F4 tests: 12-class ProofObligations, grouped attribution vs inspiration, L4 NEEDS_EVIDENCE/RESTRICT_SCOPE, and F4.6 dedup."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from agent.gateway import OpenAICompatibleGateway
from agent.publication import PublicationPolicy, evaluate
from agent.reading import bind_target_references, index_raw_pages
from agent.review import investigate_edge
from agent.schemas import (
    CandidateClaimProposal,
    CitationEdge,
    CitationEvaluation,
    CitationSemantics,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    Work,
    WorkVersion,
    project_semantics_to_legacy_action,
)
from agent.sources import load_study_input
from agent.store import StudyStore
from agent.tests._offline_guard import install_offline_network_guard
from agent.verification import (
    PROOF_OBLIGATIONS,
    adjudicate_submitted_proposals,
    check_claim_proof_obligations,
    merge_claims_with_alternative_dnf_support_sets,
    narrow_proposal_scope_once,
    verify_and_materialize_approved_proposal,
)

install_offline_network_guard()


class _FakeSequenceClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Completions:
            async def create(self, **kwargs: Any) -> dict[str, Any]:
                outer.calls.append(kwargs)
                if not outer._responses:
                    raise AssertionError("Unexpected extra LLM call in _FakeSequenceClient")
                item = outer._responses.pop(0)
                content = json.dumps(item, ensure_ascii=False)
                return {
                    "id": f"chatcmpl_f4_{len(outer.calls)}",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 60, "total_tokens": 180},
                }

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


class F4SemanticsAttributionAndDedupTests(unittest.IsolatedAsyncioTestCase):
    def test_twelve_proof_obligations_and_joint_evaluation_scope(self) -> None:
        expected = {
            "mention",
            "background",
            "compare",
            "adopt",
            "adapt",
            "extend",
            "reuse_resource",
            "positive_evaluation",
            "critique",
            "joint_evaluation",
            "notable_coauthor",
            "personal_endorsement",
        }
        self.assertEqual(set(PROOF_OBLIGATIONS.keys()), expected)

        # Joint evaluation with generic default scope `cited_context` fails joint scope disclosure
        joint_missing_scope = CandidateClaimProposal(
            subject="Section 2.1",
            action="background",
            object="F5-TTS model",
            scope="cited_context",
            sentiment="neutral",
            text="E2-TTS 与 F5-TTS 均省去了音素对齐，流程更简洁。",
            sentence_ids=["S_p3_008"],
            reference_entry_ids=["REF_27"],
            semantics=CitationSemantics(
                object="F5-TTS model",
                operation="discuss",
                purpose="literature_context",
                modification="not_applicable",
                evaluation=CitationEvaluation(
                    polarity="positive",
                    target="joint_cited_works",
                    basis="simpler pipelines with high-quality output",
                ),
                scope="cited_context",
                evidence_ids=["S_p3_008"],
            ),
        )
        ok_bad, miss_bad = check_claim_proof_obligations(
            joint_missing_scope, evidence_kinds_present=["body", "reference_entry"]
        )
        self.assertFalse(ok_bad)
        self.assertIn("missing_joint_evaluation_scope_disclosure", miss_bad)

        joint_scoped = joint_missing_scope.model_copy(
            update={
                "semantics": joint_missing_scope.semantics.model_copy(
                    update={"scope": "Joint evaluation across E2-TTS [26] and F5-TTS [27] in Section 2.1"}
                )
            }
        )
        ok_good, miss_good = check_claim_proof_obligations(
            joint_scoped, evidence_kinds_present=["body", "reference_entry"]
        )
        self.assertTrue(ok_good)
        self.assertEqual(miss_good, [])
        self.assertEqual(
            project_semantics_to_legacy_action(joint_scoped.semantics),
            ("background", "neutral", None),
        )

    def test_no_keyword_blacklist_on_following_vs_grouped_inspiration_guard(self) -> None:
        pages = [
            "2.1 Related Work\n"
            "Notably, E2-TTS [26] and F5-TTS [27] remove the need for phoneme alignment, resulting in simpler pipelines.\n"
            "3.2 Alignment\n"
            "As an alternative, inspired by recent models [26, 27], we design the sentence-level alignment for dialogue.\n"
            "4.2 Configuration\n"
            "For inference, following F5-TTS [27], we use a Sway Sampling coefficient of -1 in our ablation.\n",
            "References\n"
            "[26] S. Eskimez et al., E2 TTS: Embarrassingly easy fully non-autoregressive zero-shot TTS, 2024.\n"
            "[27] Y. Chen, Z. Niu, Z. Ma, K. Deng, C. Wang, J. Zhao, K. Yu, and X. Chen, F5-TTS: A fairytaler that fakes fluent and faithful speech with flow matching, arXiv:2410.06885, 2024.\n",
        ]
        doc = index_raw_pages(pages, version_id="ver:f4_synth:1", work_id="W_F4_SYNTH")
        target = Work(
            work_id="W4412945617",
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Kai Yu", "Xie Chen"],
            year=2024,
            source_ids={"arxiv": "2410.06885"},
            role="target",
        )
        binding = bind_target_references(doc, target_work=target)
        s_follow = next(s for s in doc.sentences if "following F5-TTS [27]" in s.text)
        s_insp = next(s for s in doc.sentences if "inspired by recent models [26, 27]" in s.text)
        visible = {s.sentence_id for s in doc.sentences} | {r.entry_id for r in doc.references}

        # 1. Target-specific `"following F5-TTS [27]"` operational usage MUST PASS (zero keyword blacklist!)
        valid_use = CandidateClaimProposal(
            subject="Section 4.2",
            text="在推理消融设置中，作者遵循F5-TTS采用了系数为-1的Sway Sampling策略。",
            sentence_ids=[s_follow.sentence_id],
            reference_entry_ids=["REF_27"],
            semantics=CitationSemantics(
                object="F5-TTS Sway Sampling inference strategy",
                operation="use",
                purpose="module_or_inference",
                modification="none",
                evaluation=None,
                scope="Inference ablation setting using Sway Sampling coefficient -1",
                evidence_ids=[s_follow.sentence_id],
            ),
        )
        # 2. Grouped `"inspired by recent models [26, 27]"` submitted honestly as `inspired_by` MUST PASS as `background`
        honest_insp = CandidateClaimProposal(
            subject="Section 3.2",
            text="作者受包括F5-TTS在内的近期模型启发，自行设计了适用于对话场景的句子级对齐机制。",
            sentence_ids=[s_insp.sentence_id],
            reference_entry_ids=["REF_27"],
            semantics=CitationSemantics(
                object="F5-TTS padding-based alignment concept",
                operation="inspired_by",
                purpose="conceptual_or_methodological_inspiration",
                modification="not_applicable",
                evaluation=None,
                scope="Conceptual inspiration from [26, 27] in Section 3.2",
                evidence_ids=[s_insp.sentence_id],
            ),
        )
        # 3. Same grouped `"inspired by [26, 27]"` upgraded to `extend` bounces `NEEDS_EVIDENCE` when follow-up is allowed
        upgraded_ext = CandidateClaimProposal(
            subject="Section 3.2",
            text="作者直接扩展了F5-TTS的句子级对齐架构。",
            sentence_ids=[s_insp.sentence_id],
            reference_entry_ids=["REF_27"],
            semantics=CitationSemantics(
                object="F5-TTS alignment",
                operation="extend",
                purpose="proposed_system_backbone",
                modification="structural_or_architectural",
                evaluation=None,
                scope="Section 3.2 alignment extension",
                evidence_ids=[s_insp.sentence_id],
            ),
        )

        adj_fu = adjudicate_submitted_proposals(
            [valid_use, honest_insp, upgraded_ext],
            doc=doc,
            binding=binding,
            delivered_sentence_ids=visible,
            read_sentence_ids=visible,
            target_aliases=["F5-TTS"],
            can_request_followup=True,
        )
        ready_actions = [a.proposal.action for a in adj_fu.ready_for_l4]
        self.assertEqual(ready_actions, ["adopt", "background"])
        self.assertEqual(len(adj_fu.needs_evidence), 1)
        self.assertEqual(adj_fu.needs_evidence[0].proposal.action, "extend")

    async def test_multi_purpose_preserved_evidence_slice_deduped_and_limiting_merged(self) -> None:
        pages = [
            "4 Experiments\n"
            "In our experiments, we use LGESQL [11] as the base translation model in MetaSQL and also compare standalone LGESQL [11] scores.\n"
            "However, on Extra Hard queries, LGESQL + MetaSQL drops by 3.6% compared to standalone LGESQL [11].\n",
            "References\n"
            "[11] R. Cao, L. Chen, Z. Chen, Y. Zhao, S. Zhu, and K. Yu, LGESQL: Line graph enhanced text-to-SQL model with mixed local and non-local relations, ACL 2021.\n",
        ]
        doc = index_raw_pages(pages, version_id="ver:metasql_synth:1", work_id="W_METASQL_SYNTH")
        doc.content_sha256 = "a" * 64
        target = Work(
            work_id="W3175488485",
            title="LGESQL: Line Graph Enhanced Text-to-SQL Model with Mixed Local and Non-Local Relations",
            authors=["Ruisheng Cao", "Kai Yu"],
            year=2021,
            role="target",
        )
        binding = bind_target_references(doc, target_work=target)
        s_main = doc.sentences[0]
        s_lim = doc.sentences[1]
        visible = {s.sentence_id for s in doc.sentences} | {r.entry_id for r in doc.references}

        # Same sentence `s_main` supporting TWO genuinely distinct roles (`use` vs `compare`),
        # plus a mechanical duplicate of `compare` that carries `limiting_sentence_ids=[s_lim.sentence_id]`!
        prop_use = CandidateClaimProposal(
            subject="MetaSQL Pipeline",
            text="实验中使用LGESQL作为MetaSQL框架的基础翻译模型。",
            sentence_ids=[s_main.sentence_id],
            reference_entry_ids=["REF_11"],
            semantics=CitationSemantics(
                object="LGESQL base translation model",
                operation="use",
                purpose="module_or_inference",
                modification="none",
                scope="MetaSQL base translation model implementation",
                evidence_ids=[s_main.sentence_id],
            ),
        )
        prop_cmp_1 = CandidateClaimProposal(
            subject="Section 4 Comparison",
            text="在实验中与独立运行的LGESQL基线分数进行了对比。",
            sentence_ids=[s_main.sentence_id],
            reference_entry_ids=["REF_11"],
            semantics=CitationSemantics(
                object="LGESQL standalone baseline",
                operation="compare",
                purpose="experimental_baseline",
                modification="none",
                scope="Standalone LGESQL vs LGESQL+MetaSQL comparison",
                evidence_ids=[s_main.sentence_id],
            ),
        )
        prop_cmp_2_dup_with_limit = CandidateClaimProposal(
            subject="Section 4 Comparison",
            text="作者同时将独立LGESQL作为实验对比基线报告了得分，并在Extra Hard子集上报告了下降情况。",
            sentence_ids=[s_main.sentence_id],
            limiting_sentence_ids=[s_lim.sentence_id],
            reference_entry_ids=["REF_11"],
            semantics=CitationSemantics(
                object="LGESQL standalone baseline",
                operation="compare",
                purpose="experimental_baseline",
                modification="none",
                scope="Standalone LGESQL baseline comparison",
                evidence_ids=[s_main.sentence_id],
                limiting_evidence_ids=[s_lim.sentence_id],
            ),
        )

        adj = adjudicate_submitted_proposals(
            [prop_use, prop_cmp_1, prop_cmp_2_dup_with_limit],
            doc=doc,
            binding=binding,
            delivered_sentence_ids=visible,
            read_sentence_ids=visible,
            target_aliases=["LGESQL"],
            can_request_followup=False,
        )
        # `use` and `compare` on the SAME sentence are BOTH preserved, while the duplicate `compare` is merged to 1!
        self.assertEqual([a.proposal.action for a in adj.ready_for_l4], ["adopt", "compare"])
        cmp_adj = adj.ready_for_l4[1]
        # Limiting sentence from `prop_cmp_2_dup_with_limit` MUST be preserved on the merged `compare` proposal!
        self.assertIn(s_lim.sentence_id, cmp_adj.proposal.limiting_sentence_ids)

        # Materializing both distinct-purpose claims MUST share a SINGLE deduplicated body Evidence row for `s_main`!
        with tempfile.TemporaryDirectory() as tmp:
            contract = load_study_input()
            store = StudyStore(Path(tmp) / "store.sqlite3")
            store.init_or_load_study("f4_dedup_study", contract)
            fake_client = _FakeSequenceClient(
                [
                    {"verdict": "SUPPORTED", "counterexample": None, "strongest_alternative_reading": None, "reason": "Supported use"},
                    {"verdict": "SUPPORTED", "counterexample": None, "strongest_alternative_reading": None, "reason": "Supported compare"},
                ]
            )
            gw = OpenAICompatibleGateway(
                contract.model,
                store,
                client=fake_client,  # type: ignore[arg-type]
                retry_backoff_seconds=0.0,
            )
            edge = CitationEdge(
                edge_id="edge:W3175488485<-W_METASQL_SYNTH",
                target_work_id="W3175488485",
                citing_work_id="W_METASQL_SYNTH",
                version_ids=[doc.version_id],
                chronology="strict_post_publication",
            )
            ev_pool: dict[str, Evidence] = {}
            c1 = await verify_and_materialize_approved_proposal(
                study_id="f4_dedup_study",
                edge=edge,
                claim_id="claim:1",
                claim_index=1,
                adj=adj.ready_for_l4[0],
                doc=doc,
                evidence_pool=ev_pool,
                target_contrib_ev_ids=[],
                target_date_ev_ids=[],
                ver_date_ev_id=None,
                target_in_text_markers=["[11]"],
                target_exclusive_aliases=["LGESQL"],
                non_exclusive_generic_mechanisms=["GNN"],
                gateway=gw,
                store=store,
            )
            c2 = await verify_and_materialize_approved_proposal(
                study_id="f4_dedup_study",
                edge=edge,
                claim_id="claim:2",
                claim_index=2,
                adj=adj.ready_for_l4[1],
                doc=doc,
                evidence_pool=ev_pool,
                target_contrib_ev_ids=[],
                target_date_ev_ids=[],
                ver_date_ev_id=None,
                target_in_text_markers=["[11]"],
                target_exclusive_aliases=["LGESQL"],
                non_exclusive_generic_mechanisms=["GNN"],
                gateway=gw,
                store=store,
            )
            # Only 2 body slices exist in `ev_pool` (`s_main` shared + `s_lim` limiting), NEVER 3!
            self.assertEqual(len(ev_pool), 2)
            self.assertEqual(c1.support_sets[0], c2.support_sets[0])
            self.assertEqual(len(c2.limiting_evidence_ids), 1)

    async def test_l4_needs_evidence_triggers_bounded_explorer_followup_without_verifier_auto_attach(self) -> None:
        pages = [
            "1 Introduction\nWe use F5-TTS [1] in our evaluation setup (see Section 3 for details).\n",
            "3 Setup\nSpecifically, we use F5-TTS [1] to synthesize 5,000 zero-shot speech utterances for the test pool.\n",
            "References\n[1] Y. Chen et al., F5-TTS: A fairytaler that fakes fluent and faithful speech with flow matching, 2024.\n",
        ]
        doc = index_raw_pages(pages, version_id="ver:l4_fu:1", work_id="W_L4_FU")
        doc.content_sha256 = "b" * 64
        s_intro = doc.sentences[0]
        s_setup = doc.sentences[1]

        target = Work(work_id="W_TGT", title="F5-TTS", authors=["Yushen Chen", "Kai Yu"], year=2024, role="target")
        citing = Work(work_id="W_L4_FU", title="Test Paper", authors=["Alice Smith"], year=2025, role="citing")
        contrib = Contribution(contribution_id="c:f5", work_id="W_TGT", name="F5-TTS", aliases=["F5-TTS"])
        ver = WorkVersion(
            version_id="ver:l4_fu:1",
            work_id="W_L4_FU",
            date_range=DateRange(date_from="2025-01-01", date_to="2025-01-01", date_basis="exact_day"),
            publication_stage="published",
        )
        target_evs = [
            Evidence(
                evidence_id="ev:tgt:contrib",
                kind="work_contribution",
                work_id="W_TGT",
                locator=EvidenceLocator(kind="metadata_record", note="contrib"),
                quote="F5-TTS",
            ),
            Evidence(
                evidence_id="ev:tgt:date",
                kind="date",
                work_id="W_TGT",
                locator=EvidenceLocator(kind="metadata_record", note="date"),
                quote="2024",
            ),
        ]
        edge = CitationEdge(
            edge_id="edge:W_TGT<-W_L4_FU",
            target_work_id="W_TGT",
            citing_work_id="W_L4_FU",
            version_ids=["ver:l4_fu:1"],
            access="fulltext_pdf",
            chronology="strict_post_publication",
        )

        responses = [
            # 1. Explorer Round 1 submits `reuse_resource` citing only `s_intro`
            {
                "call": {
                    "action": "submit",
                    "version_id": "ver:l4_fu:1",
                    "proposals": [
                        {
                            "subject": "Section 3",
                            "text": "作者使用F5-TTS合成测试集语音。",
                            "sentence_ids": [s_intro.sentence_id],
                            "reference_entry_ids": ["REF_1"],
                            "semantics": {
                                "object": "F5-TTS synthetic speech",
                                "operation": "use",
                                "purpose": "dataset_generation",
                                "modification": "none",
                                "evaluation": None,
                                "scope": "Test pool speech synthesis",
                                "evidence_ids": [s_intro.sentence_id],
                                "limiting_evidence_ids": [],
                            },
                        }
                    ],
                },
                "observed_ids": [s_intro.sentence_id],
                "gap": "",
                "reason": "Submit initial finding",
            },
            # 2. L4 Round 1 returns `NEEDS_EVIDENCE` pointing out Section 3 setup sentence is missing
            {
                "verdict": "NEEDS_EVIDENCE",
                "counterexample": None,
                "strongest_alternative_reading": None,
                "reason": "S_p1_001 only cross-references Section 3 without proving dataset synthesis; Section 3 evidence is required.",
            },
            # 3. Explorer Follow-up Round 2 attaches `s_setup` (already delivered in short doc) and re-submits
            {
                "call": {
                    "action": "submit",
                    "version_id": "ver:l4_fu:1",
                    "proposals": [
                        {
                            "subject": "Section 3",
                            "text": "作者在第3节使用F5-TTS合成了5000条零样本测试语音。",
                            "sentence_ids": [s_intro.sentence_id, s_setup.sentence_id],
                            "reference_entry_ids": ["REF_1"],
                            "semantics": {
                                "object": "F5-TTS synthetic speech",
                                "operation": "use",
                                "purpose": "dataset_generation",
                                "modification": "none",
                                "evaluation": None,
                                "scope": "5,000 zero-shot utterances in Section 3",
                                "evidence_ids": [s_intro.sentence_id, s_setup.sentence_id],
                                "limiting_evidence_ids": [],
                            },
                        }
                    ],
                },
                "observed_ids": [s_intro.sentence_id, s_setup.sentence_id],
                "gap": "",
                "reason": "Attach Section 3 setup sentence requested by L4",
            },
            # 4. L4 Round 2 verifies `SUPPORTED`!
            {
                "verdict": "SUPPORTED",
                "counterexample": None,
                "strongest_alternative_reading": None,
                "reason": "S_p2_001 explicitly proves 5,000 zero-shot utterances synthesized via F5-TTS [1].",
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            contract = load_study_input()
            store = StudyStore(Path(tmp) / "l4_fu.sqlite3")
            store.init_or_load_study("l4_fu_study", contract)
            client = _FakeSequenceClient(responses)
            gw = OpenAICompatibleGateway(
                contract.model,
                store,
                client=client,  # type: ignore[arg-type]
                retry_backoff_seconds=0.0,
            )
            outcome = await investigate_edge(
                study_id="l4_fu_study",
                edge=edge,
                target_work=target,
                citing_work=citing,
                contributions=[contrib],
                target_evidences=target_evs,
                registered_docs={"ver:l4_fu:1": doc},
                registered_versions={"ver:l4_fu:1": ver},
                gateway=gw,
                store=store,
            )
            self.assertEqual(len(client.calls), 4)
            pub_claims = [c for c in outcome.claims if c.status == "published"]
            self.assertEqual(len(pub_claims), 1)
            self.assertEqual(pub_claims[0].action, "reuse_resource")
            self.assertIn("5000", pub_claims[0].text)

    def test_alternative_dnf_support_sets_survive_single_branch_retraction(self) -> None:
        from agent.schemas import Claim

        ev_contrib = Evidence(
            evidence_id="ev:contrib",
            kind="work_contribution",
            work_id="W_T",
            locator=EvidenceLocator(kind="metadata_record", note="contrib"),
            quote="F5-TTS",
        )
        ev_ref = Evidence(
            evidence_id="ev:ref",
            kind="reference_entry",
            work_id="W_C",
            version_id="v1",
            locator=EvidenceLocator(kind="pdf_page_note", page=10),
            quote="[1] F5-TTS",
        )
        ev_b1 = Evidence(
            evidence_id="ev:b1",
            kind="body",
            work_id="W_C",
            version_id="v1",
            locator=EvidenceLocator(kind="pdf_page_note", page=3),
            quote="We use F5-TTS [1] to generate speech.",
        )
        ev_b2 = Evidence(
            evidence_id="ev:b2",
            kind="body",
            work_id="W_C",
            version_id="v1",
            locator=EvidenceLocator(kind="pdf_page_note", page=5),
            quote="Synthetic utterances were produced by F5-TTS [1].",
        )
        sem = CitationSemantics(
            object="F5-TTS synthetic speech",
            operation="use",
            purpose="dataset_generation",
            modification="none",
            scope="Dataset speech generation",
            evidence_ids=["ev:b1"],
        )
        c1 = Claim(
            claim_id="claim:1",
            edge_id="e:1",
            subject="Dataset",
            action="reuse_resource",
            object="F5-TTS synthetic speech",
            scope="Dataset speech generation",
            sentiment="neutral",
            text="使用F5-TTS生成合成语音。",
            support_sets=[["ev:contrib", "ev:ref", "ev:b1"]],
            semantics=sem,
        )
        c2 = Claim(
            claim_id="claim:2",
            edge_id="e:1",
            subject="Dataset",
            action="reuse_resource",
            object="F5-TTS synthetic speech",
            scope="Dataset speech generation",
            sentiment="neutral",
            text="使用F5-TTS生成合成语音。",
            support_sets=[["ev:contrib", "ev:ref", "ev:b2"]],
            semantics=sem.model_copy(update={"evidence_ids": ["ev:b2"]}),
        )
        merged = merge_claims_with_alternative_dnf_support_sets([c1, c2])
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(merged[0].support_sets), 2)

        edge = CitationEdge(
            edge_id="e:1",
            target_work_id="W_T",
            citing_work_id="W_C",
            version_ids=["v1"],
            chronology="strict_post_publication",
        )
        policy = PublicationPolicy(
            enforce_semantics_projection_consistency=True,
            require_authoritative_semantics=True,
        )
        # Retracting `ev:b1` leaves `merged[0]` PUBLISHED via independent DNF branch `ev:b2`!
        res_keep = evaluate(
            merged,
            [ev_contrib, ev_ref, ev_b1, ev_b2],
            policy,
            removed_evidence_ids=["ev:b1"],
            edges=[edge],
        )
        self.assertEqual(res_keep.published_claim_ids, ["claim:1"])
        # Retracting BOTH `ev:b1` and `ev:b2` withdraws `claim:1`!
        res_drop = evaluate(
            merged,
            [ev_contrib, ev_ref, ev_b1, ev_b2],
            policy,
            removed_evidence_ids=["ev:b1", "ev:b2"],
            edges=[edge],
        )
        self.assertEqual(res_drop.published_claim_ids, [])

    async def test_l4_restrict_scope_narrows_statement_and_downgrades_grouped_critique_with_1600_token_budget(
        self,
    ) -> None:
        from agent.schemas import CitationEvaluation, L4FalsificationResult
        from agent.verification import narrow_proposal_scope_once

        prop = CandidateClaimProposal(
            subject="Survey",
            object="LGESQL model",
            scope="在相关工作与性能比较中指出其性能被超越",
            text="论文在相关工作部分将LGESQL归为传统定制模型，并指出其性能被超越。",
            sentence_ids=["S_p12_007"],
            semantics=CitationSemantics(
                object="LGESQL model",
                operation="discuss",
                purpose="literature_context",
                modification="not_applicable",
                evaluation=CitationEvaluation(
                    polarity="negative",
                    target="target_work",
                    basis="implied surpassed",
                ),
                scope="在相关工作与性能比较中指出其性能被超越",
                evidence_ids=["S_p12_007"],
            ),
        )
        self.assertEqual(prop.action, "critique")
        self.assertEqual(prop.sentiment, "negative")

        l4_res = L4FalsificationResult(
            verdict="RESTRICT_SCOPE",
            strongest_alternative_reading="LGESQL is categorized as a custom ML model in the related work, without individual performance comparison.",
            reason="The claim of '性能被超越' is not directly supported by S_p12_007.",
            narrowed_operation="discuss",
            narrowed_purpose="literature_context",
            narrowed_clear_evaluation=True,
            narrowed_scope_zh="相关工作部分对定制机器学习Text-to-SQL模型的分类综述",
            narrowed_statement_zh="论文在相关工作部分将LGESQL列为定制机器学习Text-to-SQL模型之一进行综述，未开展单独性能对比。",
        )
        narrowed = narrow_proposal_scope_once(prop, l4_res)
        self.assertIsNotNone(narrowed)
        assert narrowed is not None and narrowed.semantics is not None
        self.assertEqual(narrowed.action, "background")
        self.assertEqual(narrowed.sentiment, "neutral")
        self.assertIsNone(narrowed.semantics.evaluation)
        self.assertNotIn("性能被超越", narrowed.text)
        self.assertEqual(
            narrowed.text,
            "论文在相关工作部分将LGESQL列为定制机器学习Text-to-SQL模型之一进行综述，未开展单独性能对比。",
        )


if __name__ == "__main__":
    unittest.main()
