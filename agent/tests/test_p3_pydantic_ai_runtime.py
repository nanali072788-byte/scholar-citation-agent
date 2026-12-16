"""P3 deterministic offline tests for the PydanticAI Scholarly Runtime & 3-tier correlated trace."""
from __future__ import annotations

import json
import unittest

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agent.reading import index_raw_pages
from agent.runtime import (
    ScholarInvestigationDeps,
    investigate_citation,
)
from agent.schemas import CitationEdge, Contribution, Work
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


class P3PydanticAIRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_declarative_explorer_with_tools_directed_gap_and_debiased_verifier(self) -> None:
        pages = [
            "1 Introduction\nWe introduce SpeechEval for speech quality evaluation.\n",
            "3.3 Data Collection\nFigure 1: Data collection pipeline using F5-TTS and MaskGCT for synthetic speech.\n"
            "Specifically, we include synthetic speech from open-source TTS systems (Du et al., 2024; Chen et al., 2024; Wang et al., 2024).\n",
            "References\nYushen Chen, Zhikang Niu, Ziyang Ma, Kai Yu, and Xie Chen. 2024. F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching.\n",
        ]
        doc = index_raw_pages(pages, version_id="acl:2026.acl-long.349", work_id="W7166804802")
        grouped_sid = next(s.sentence_id for s in doc.sentences if "Chen et al., 2024" in s.text)
        fig_cid = next(c.caption_id for c in doc.captions if "F5-TTS" in c.text)
        ref_id = doc.references[0].entry_id

        deps = ScholarInvestigationDeps(
            edge=CitationEdge(
                edge_id="edge:W4412945617<-W7166804802",
                target_work_id="W4412945617",
                citing_work_id="W7166804802",
                version_ids=["acl:2026.acl-long.349"],
                access="ok",
                binding="bound",
            ),
            target_work=Work(work_id="W4412945617", title="F5-TTS", role="target"),
            citing_work=Work(work_id="W7166804802", title="SpeechLLM-as-Judges", role="citing"),
            contributions=[
                Contribution(
                    contribution_id="contrib:f5tts",
                    work_id="W4412945617",
                    name="F5-TTS",
                    aliases=["F5-TTS"],
                )
            ],
            doc=doc,
            target_aliases=["F5-TTS"],
        )

        # Deterministic multi-turn FunctionModel:
        # Turn 1: calls `read_passages(page=2)` -> observes BOTH fig_cid and grouped_sid
        # Turn 2: submits ONLY `[grouped_sid]` -> triggers anti-confirmation-bias DirectedEvidenceGap!
        # Turn 3 (follow-up): re-examines and submits `[grouped_sid]` + `fig_cid` in semantics.evidence_ids
        call_counter = {"n": 0}

        def explorer_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            call_counter["n"] += 1
            n = call_counter["n"]
            if n == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="read_passages", args={"page": 2})]
                )
            if n == 2:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="submit_findings",
                            args={
                                "proposals": [
                                    {
                                        "semantics": {
                                            "object": "F5-TTS generated synthetic speech",
                                            "operation": "use",
                                            "purpose": "dataset_generation",
                                            "modification": "none",
                                            "evaluation": None,
                                            "scope": "Used to generate synthetic speech for SpeechEval dataset",
                                            "evidence_ids": [grouped_sid],
                                            "limiting_evidence_ids": [],
                                        },
                                        "summary_zh": "使用 F5-TTS 生成合成语音用于 SpeechEval 数据集。",
                                        "sentence_ids": [grouped_sid],
                                        "reference_entry_ids": [ref_id],
                                        "limiting_sentence_ids": [],
                                        "subject": "Section 3.3",
                                    }
                                ],
                                "abstained": False,
                                "stop_reason": "initial_submit",
                            },
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="submit_findings",
                        args={
                            "proposals": [
                                {
                                    "semantics": {
                                        "object": "F5-TTS generated synthetic speech",
                                        "operation": "use",
                                        "purpose": "dataset_generation",
                                        "modification": "none",
                                        "evaluation": None,
                                        "scope": "Figure 1 + Section 3.3 confirm F5-TTS generates synthetic speech for SpeechEval",
                                        "evidence_ids": [grouped_sid, fig_cid],
                                        "limiting_evidence_ids": [],
                                    },
                                    "summary_zh": "结合第 4 页图 1 与 3.3 节确认使用 F5-TTS 生成合成语音用于 SpeechEval 数据集。",
                                    "sentence_ids": [grouped_sid],
                                    "reference_entry_ids": [ref_id],
                                    "limiting_sentence_ids": [],
                                    "subject": "Section 3.3 & Figure 1",
                                }
                            ],
                            "abstained": False,
                            "stop_reason": "resolved_directed_gap",
                        },
                    )
                ]
            )

        def verifier_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    TextPart(
                        content=json.dumps(
                            {
                                "verdict": "SUPPORTED",
                                "counterexample": None,
                                "strongest_alternative_reading": None,
                                "reason": "Supported as dataset generation resource reuse.",
                            }
                        )
                    )
                ]
            )

        result = await investigate_citation(
            deps,
            initial_prompt="Investigate how SpeechLLM-as-Judges cites F5-TTS.",
            explorer_model=FunctionModel(explorer_fn),
            verifier_model=FunctionModel(verifier_fn),
            request_limit=6,
            enable_directed_gap_followup=True,
        )

        # Verify multi-turn tool execution, directed gap firing, and L4 verification!
        self.assertEqual(len(result.tool_executions), 1)
        self.assertEqual(result.tool_executions[0].tool_name, "read_passages")
        self.assertIn(grouped_sid, result.material_ledger.observed_material_ids)
        self.assertIn(fig_cid, result.material_ledger.observed_material_ids)
        self.assertTrue(any(d.verdict == "NEEDS_EVIDENCE" and d.directed_gap is not None for d in result.decisions))
        self.assertTrue(any(d.verdict == "PASS" for d in result.decisions))
        self.assertEqual(len(result.proposals), 1)
        self.assertEqual(result.proposals[0].action, "reuse_resource")
        self.assertEqual(len(result.verification_records), 1)
        self.assertEqual(result.verification_records[0].verdict, "SUPPORTED")


if __name__ == "__main__":
    unittest.main()
