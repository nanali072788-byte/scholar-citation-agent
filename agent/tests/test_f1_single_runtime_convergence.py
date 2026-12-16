"""F1 Single Runtime Convergence, Structural Anti-Dual-Loop Guard, & Production Budget/Recovery Tests."""
from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock

import httpx
import openai

from backend.storage import ROOT as REPO_ROOT

from agent.gateway import OpenAICompatibleGateway
from agent.reading import index_raw_pages
from agent.review import explore_edge, investigate_edge
from agent.runtime import ScholarInvestigationDeps, investigate_citation
from agent.schemas import (
    CitationEdge,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    Work,
    WorkVersion,
)
from agent.sources import load_study_input
from agent.store import EdgeBudgetController, StudyStore
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


def _completion_dict(payload: dict, *, pt: int = 120, ct: int = 40) -> dict:
    return {
        "id": "chatcmpl-f1-test",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(payload, ensure_ascii=False),
                },
            }
        ],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        },
    }


def _mock_client(*effects: object) -> tuple[object, AsyncMock]:
    create_mock = AsyncMock(side_effect=list(effects))
    completions = type("Completions", (), {"create": create_mock})()
    chat = type("Chat", (), {"completions": completions})()
    return type("FakeAsyncOpenAI", (), {"chat": chat})(), create_mock


class F1SingleRuntimeConvergenceTests(unittest.IsolatedAsyncioTestCase):
    def test_structural_only_one_action_selection_investigation_loop_across_agent_codebase(
        self,
    ) -> None:
        """AST guard: across all `agent/*.py`, ONLY `review.explore_edge` may run an `ActionSelection` loop."""
        agent_dir = REPO_ROOT / "agent"
        functions_invoking_action_selection: list[str] = []
        while_loops_in_runtime_or_experiments_calling_gateway: list[str] = []

        for py_file in sorted(agent_dir.glob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_src = ast.get_source_segment(src, node) or ""
                    if "response_model=ActionSelection" in fn_src:
                        functions_invoking_action_selection.append(
                            f"{py_file.name}:{node.name}"
                        )
                    if py_file.name in {"runtime.py", "experiments.py", "run.py"}:
                        for sub in ast.walk(node):
                            if isinstance(sub, ast.While):
                                w_src = ast.get_source_segment(src, sub) or ""
                                if "invoke_json" in w_src or "completions.create" in w_src:
                                    while_loops_in_runtime_or_experiments_calling_gateway.append(
                                        f"{py_file.name}:{node.name}"
                                    )

        self.assertEqual(
            functions_invoking_action_selection,
            ["review.py:explore_edge"],
            f"Dual ActionSelection dispatch detected outside review.explore_edge: {functions_invoking_action_selection}",
        )
        self.assertEqual(
            while_loops_in_runtime_or_experiments_calling_gateway,
            [],
            f"Duplicate LLM exploration while-loop found: {while_loops_in_runtime_or_experiments_calling_gateway}",
        )

        # Verify all entrypoints (`run.py`, `experiments.py`, `runtime.py`) route through `investigate_edge`
        for mod_name in ("run.py", "experiments.py", "runtime.py"):
            mod_txt = (agent_dir / mod_name).read_text(encoding="utf-8")
            self.assertIn(
                "investigate_edge",
                mod_txt,
                f"{mod_name} does not route through unified `investigate_edge`!",
            )

    def _make_two_version_fixture(self):
        v1 = index_raw_pages(
            [
                "1 Intro\nSpeech synthesis uses flow matching [1].\nReferences\n[1] Y. Chen and K. Yu, F5-TTS, 2024."
            ],
            version_id="v1_preprint",
            work_id="W9100001",
            content_sha256="1" * 64,
        )
        v2 = index_raw_pages(
            [
                "1 Intro\nWe directly adopt F5-TTS [1] as our acoustic synthesis module.\nReferences\n[1] Y. Chen and K. Yu, F5-TTS, 2024."
            ],
            version_id="v2_published",
            work_id="W9100001",
            content_sha256="2" * 64,
        )
        target = Work(
            work_id="W4412945617",
            title="F5-TTS",
            authors=["Yushen Chen", "Kai Yu"],
            year=2024,
            role="target",
        )
        citing = Work(
            work_id="W9100001",
            title="Unified Runtime Verification Paper",
            authors=["Alice Smith"],
            year=2025,
            role="citing",
        )
        edge = CitationEdge(
            edge_id="edge:W4412945617<-W9100001",
            target_work_id="W4412945617",
            citing_work_id="W9100001",
            version_ids=["v1_preprint", "v2_published"],
            access="ok",
            chronology="strict_post_publication",
            overlap="no_overlap_found",
        )
        contribs = [
            Contribution(
                contribution_id="c:f5",
                work_id="W4412945617",
                name="F5-TTS",
                aliases=["F5-TTS"],
            )
        ]
        target_evs = [
            Evidence(
                evidence_id="ev:contrib:f5",
                kind="work_contribution",
                work_id="W4412945617",
                locator=EvidenceLocator(kind="metadata_record", note="F5-TTS"),
                quote="F5-TTS",
            )
        ]
        versions = {
            "v1_preprint": WorkVersion(
                version_id="v1_preprint",
                work_id="W9100001",
                date_range=DateRange(date_from="2025-01-01", date_to="2025-01-01"),
            ),
            "v2_published": WorkVersion(
                version_id="v2_published",
                work_id="W9100001",
                date_range=DateRange(date_from="2025-06-01", date_to="2025-06-01"),
            ),
        }
        return {"v1_preprint": v1, "v2_published": v2}, versions, edge, target, citing, contribs, target_evs

    async def test_production_investigate_edge_budget_accounting_across_version_switch_repair_and_429(
        self,
    ) -> None:
        """F1.3 Gate: `investigate_edge` tracks format repair, 429 retry, and version switch without resetting budget."""
        docs, versions, edge, target, citing, contribs, target_evs = (
            self._make_two_version_fixture()
        )
        v2_sid = docs["v2_published"].sentences[0].sentence_id
        v2_rid = docs["v2_published"].references[0].entry_id

        req = httpx.Request("POST", "https://models.sjtu.edu.cn/api/v1/chat/completions")
        rate_err = openai.RateLimitError(
            "429", response=httpx.Response(429, request=req), body=None
        )
        client, create_mock = _mock_client(
            # Round 1 primary hits 429, retry_1 returns malformed JSON, format_repair switches version to v2!
            rate_err,
            {
                "id": "bad_json",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "{broken json"},
                    }
                ],
                "usage": {"prompt_tokens": 90, "completion_tokens": 10},
            },
            _completion_dict(
                {"call": {"action": "request_version", "version_id": "v2_published"}},
                pt=110,
                ct=20,
            ),
            # Round 2 on v2_published: if max_explorer_requests=2, Round 1 + repair already consumed 2!
            # So Round 2 MUST NOT even dispatch to `create_mock`!
            _completion_dict(
                {
                    "call": {
                        "action": "submit",
                        "version_id": "v2_published",
                        "proposals": [
                            {
                                "subject": "Section 1",
                                "action": "adopt",
                                "object": "F5-TTS",
                                "scope": "Acoustic module",
                                "sentiment": "neutral",
                                "text": "采用 F5-TTS 作为声学模块。",
                                "sentence_ids": [v2_sid],
                                "reference_entry_ids": [v2_rid],
                            }
                        ],
                    }
                }
            ),
        )

        contract = load_study_input()
        with TemporaryDirectory() as tmp:
            store = StudyStore(Path(tmp) / "f1_budget.sqlite3")
            sid = "study_f1_budget"
            store.init_or_load_study(sid, contract)
            gw = OpenAICompatibleGateway(
                contract.model,
                store,
                client=client,
                max_rate_limit_retries=1,
                rate_limit_backoff_seconds=0.0,
            )
            ctrl = EdgeBudgetController(
                study_id=sid,
                edge_id=edge.edge_id,
                version_id="v1_preprint",
                max_rounds=4,
                max_explorer_requests=2,
                max_l4_requests=2,
            )
            outcome = await investigate_edge(
                study_id=sid,
                edge=edge,
                target_work=target,
                citing_work=citing,
                contributions=contribs,
                target_evidences=target_evs,
                registered_docs=docs,
                registered_versions=versions,
                gateway=gw,
                store=store,
                soft_rounds=4,
                hard_max_rounds=4,
                budget_controller=ctrl,
            )

            # Exactly 3 wire calls happened (1x 429 + 1x primary + 1x format_repair = 2 explorer units + 1 retry).
            # Switching version to `v2_published` did NOT reset `explorer_requests_used`, blocking Round 2!
            self.assertEqual(create_mock.await_count, 3)
            self.assertEqual(ctrl.version_id, "v2_published")
            self.assertEqual(ctrl.explorer_requests_used, 2)
            self.assertEqual(ctrl.format_repair_requests_used, 1)
            self.assertEqual(ctrl.transport_retries_used, 1)
            self.assertEqual(ctrl.remaining_explorer_requests, 0)
            self.assertEqual(outcome.stop_reason, "edge_explorer_budget_exhausted")
            self.assertEqual(outcome.budget_summary["format_repair_requests_used"], 1)
            self.assertEqual(outcome.budget_summary["transport_retries_used"], 1)

    async def test_concurrent_edges_competing_for_last_global_budget_slot(self) -> None:
        """F1.3 Concurrency Gate: two concurrent `investigate_edge` tasks competing for 1 global slot never over-spend."""
        docs1, versions1, edge1, target, citing1, contribs, target_evs = (
            self._make_two_version_fixture()
        )
        docs2, versions2, edge2, _, citing2, _, _ = self._make_two_version_fixture()
        edge2 = edge2.model_copy(
            update={"edge_id": "edge:W4412945617<-W9100002", "citing_work_id": "W9100002"}
        )
        citing2 = citing2.model_copy(update={"work_id": "W9100002"})

        async def slow_create(**_kwargs):
            await asyncio.sleep(0.02)
            return _completion_dict(
                {"call": {"action": "abstain", "unresolved_gap": "no substantive use"}}
            )

        completions = type("Completions", (), {"create": AsyncMock(side_effect=slow_create)})()
        client = type("FakeClient", (), {"chat": type("Chat", (), {"completions": completions})()})()

        base_contract = load_study_input()
        tight_contract = base_contract.model_copy(
            deep=True,
            update={
                "budget": base_contract.budget.model_copy(
                    update={
                        "max_llm_requests": 1,
                        "reserved_l4_review_requests": 0,
                        "reserved_report_synthesis_requests": 0,
                    }
                )
            },
        )
        with TemporaryDirectory() as tmp:
            store = StudyStore(Path(tmp) / "f1_conc.sqlite3")
            sid = "study_f1_concurrent"
            store.init_or_load_study(sid, tight_contract)
            gw = OpenAICompatibleGateway(tight_contract.model, store, client=client)

            out1, out2 = await asyncio.gather(
                investigate_edge(
                    study_id=sid,
                    edge=edge1,
                    target_work=target,
                    citing_work=citing1,
                    contributions=contribs,
                    target_evidences=target_evs,
                    registered_docs={"v1_preprint": docs1["v1_preprint"]},
                    registered_versions={"v1_preprint": versions1["v1_preprint"]},
                    gateway=gw,
                    store=store,
                ),
                investigate_edge(
                    study_id=sid,
                    edge=edge2,
                    target_work=target,
                    citing_work=citing2,
                    contributions=contribs,
                    target_evidences=target_evs,
                    registered_docs={"v1_preprint": docs2["v1_preprint"]},
                    registered_versions={"v1_preprint": versions2["v1_preprint"]},
                    gateway=gw,
                    store=store,
                ),
            )

            snap = store.get_budget_snapshot(sid)
            self.assertEqual(snap.used_requests, 1)
            self.assertEqual(snap.reserved_requests, 0)
            self.assertEqual(completions.create.await_count, 1)
            stops = sorted([out1.stop_reason, out2.stop_reason])
            self.assertEqual(
                stops,
                ["gateway_halt:budget_exhausted", "model_abstain:no substantive use"],
            )


if __name__ == "__main__":
    unittest.main()
