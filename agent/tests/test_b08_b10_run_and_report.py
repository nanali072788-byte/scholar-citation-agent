"""B08–B10, C02, & R01 tests: coverage accounting, snapshot validator, synthesis fallback, resume, and offline replay."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock

from agent.publication import PublicationPolicy, evaluate
from agent.report import (
    SnapshotValidationError,
    export_frozen_snapshot,
    validate_snapshot_directory,
    validate_synthesis_observation,
)
from agent.run import execute, replay, resume
from agent.schemas import (
    AgentEvent,
    CitationEdge,
    Claim,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    PersonAttribution,
    ReportItem,
    VerificationRecord,
    Work,
    WorkVersion,
)
from agent.selection import (
    RepresentativeSelectionPlan,
    audit_author_candidates,
    select_representative_works,
)
from agent.sources import ScholarToolsAdapter, load_study_input
from agent.store import BudgetSnapshot


def _mock_gateway_client() -> tuple[object, AsyncMock]:
    async def _responder(**kwargs):
        msgs = kwargs.get("messages") or []
        sys_txt = msgs[0]["content"] if msgs else ""
        if "summarize already-verified citation claims" in sys_txt:
            content = '{"summary_zh":"在本次核验样本中，施引文献对该代表作进行了明确的正面讨论。"}'
        elif "independent academic proposition falsifier" in sys_txt:
            content = '{"verdict":"SUPPORTED","counterexample":null,"strongest_alternative_reading":null,"reason":"Supported by raw sentence."}'
        else:
            # Extract first sentence_id and version_id from user JSON payload
            user_obj = json.loads(msgs[-1]["content"])
            ver_id = user_obj["version_id"]
            sids = [
                s["sentence_id"]
                for s in (
                    user_obj.get("full_sentences")
                    or user_obj.get("explicit_anchor_previews")
                    or []
                )
            ]
            sid = sids[-1] if sids else "S_p1_001"
            rids = user_obj["reference_binding"]["matched_entry_ids"]
            rid = rids[0] if rids else ""
            ref_list = f'["{rid}"]' if rid else "[]"
            content = (
                f'{{"call":{{"action":"submit","version_id":"{ver_id}","proposals":['
                f'{{"contribution_id":null,"subject":"citing_paper","action":"evaluate","object":"target_method",'
                f'"scope":"scoped benchmark setting","sentiment":"positive","sentiment_target":"target_method",'
                f'"text":"施引论文在限定场景下正面评价了目标方法。","sentence_ids":["{sid}"],"reference_entry_ids":{ref_list},'
                f'"limiting_sentence_ids":[]}}]}},"observed_ids":["{sid}"],"gap":"","reason":"submit verified claim"}}'
            )
        return {
            "id": "chatcmpl-batch",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {"prompt_tokens": 80, "completion_tokens": 40, "total_tokens": 120},
        }

    create_mock = AsyncMock(side_effect=_responder)
    completions = type("Completions", (), {"create": create_mock})()
    chat = type("Chat", (), {"completions": completions})()
    return type("FakeBatchClient", (), {"chat": chat})(), create_mock


class B08B10ReportAndReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = load_study_input()
        adapter = ScholarToolsAdapter()
        obs = adapter.get_author_papers("A5043098653", limit=50)
        audited = audit_author_candidates(obs.returned_works, self.contract)
        self.sel_plan: RepresentativeSelectionPlan = select_representative_works(
            audited, self.contract, index_total=obs.index_total or 484
        )

    def test_one_citing_paper_across_two_targets_and_c02_tamper_detection(
        self,
    ) -> None:
        """B10 & C02: 1 citing work citing 2 targets = 2 edges & 1 independent citing work; tamper errors."""
        t1, t2 = self.sel_plan.selected_work_ids[:2]
        works = [
            Work(work_id=t1, title="Target One", authors=["Kai Yu"], year=2021, role="target"),
            Work(work_id=t2, title="Target Two", authors=["Kai Yu"], year=2024, role="target"),
            Work(
                work_id="W5555555555",
                title="Shared Citing Work Referencing Two Representative Papers",
                authors=["Jianfeng Gao"],
                year=2025,
                role="citing",
            ),
        ]
        versions = [
            WorkVersion(
                version_id="arXiv:2501.00001v1",
                work_id="W5555555555",
                date_range=DateRange(
                    date_from="2025-01-15",
                    date_to="2025-01-15",
                    date_basis="exact_day",
                ),
                publication_stage="preprint",
                source_url="https://arxiv.org/pdf/2501.00001v1",
            )
        ]
        edges = [
            CitationEdge(
                edge_id=f"edge:{t1}<-W5555555555",
                target_work_id=t1,
                citing_work_id="W5555555555",
                version_ids=["arXiv:2501.00001v1"],
                access="ok",
                binding="bound",
                chronology="strict_post_publication",
                overlap="no_overlap_found",
                review_status="completed",
            ),
            CitationEdge(
                edge_id=f"edge:{t2}<-W5555555555",
                target_work_id=t2,
                citing_work_id="W5555555555",
                version_ids=["arXiv:2501.00001v1"],
                access="ok",
                binding="bound",
                chronology="strict_post_publication",
                overlap="no_overlap_found",
                review_status="completed",
            ),
        ]
        evidences = [
            Evidence(
                evidence_id="ev:t1",
                kind="work_contribution",
                work_id=t1,
                locator=EvidenceLocator(kind="metadata_record"),
                quote="Target One contribution",
            ),
            Evidence(
                evidence_id="ev:t2",
                kind="work_contribution",
                work_id=t2,
                locator=EvidenceLocator(kind="metadata_record"),
                quote="Target Two contribution",
            ),
            Evidence(
                evidence_id="ev:ref1",
                kind="reference_entry",
                work_id="W5555555555",
                version_id="arXiv:2501.00001v1",
                locator=EvidenceLocator(kind="pdf_page_note", page=10),
                quote="[1] Target One",
            ),
            Evidence(
                evidence_id="ev:ref2",
                kind="reference_entry",
                work_id="W5555555555",
                version_id="arXiv:2501.00001v1",
                locator=EvidenceLocator(kind="pdf_page_note", page=10),
                quote="[2] Target Two",
            ),
            Evidence(
                evidence_id="ev:body1",
                kind="body",
                work_id="W5555555555",
                version_id="arXiv:2501.00001v1",
                locator=EvidenceLocator(
                    kind="pdf_char_range", page=3, char_start=0, char_end=25
                ),
                quote="We adopt Target One [1].",
            ),
            Evidence(
                evidence_id="ev:body2",
                kind="body",
                work_id="W5555555555",
                version_id="arXiv:2501.00001v1",
                locator=EvidenceLocator(
                    kind="pdf_char_range", page=4, char_start=0, char_end=26
                ),
                quote="We extend Target Two [2].",
            ),
        ]
        l4_ok = VerificationRecord(
            target_object_id="c",
            layer="L4_semantic",
            check_name="debiased",
            verdict="SUPPORTED",
            reason="ok",
        )
        claims = [
            Claim(
                claim_id="c1",
                edge_id=edges[0].edge_id,
                subject="Shared Citing Work",
                action="adopt",
                object="Target One",
                scope="method pipeline",
                sentiment="neutral",
                text="采用 Target One。",
                support_sets=[["ev:t1", "ev:ref1", "ev:body1"]],
                review=[l4_ok],
            ),
            Claim(
                claim_id="c2",
                edge_id=edges[1].edge_id,
                subject="Shared Citing Work",
                action="extend",
                object="Target Two",
                scope="architecture module",
                sentiment="neutral",
                text="扩展 Target Two。",
                support_sets=[["ev:t2", "ev:ref2", "ev:body2"]],
                review=[l4_ok],
            ),
        ]
        synth_item = ReportItem(
            item_id="synth:t1",
            target_work_id=t1,
            kind="synthesis_observation",
            text="在本次核验样本中，共有 1 条关于 Target One 的采用记录。",
            claim_ids=["c1"],
        )
        pub = evaluate(
            claims,
            evidences,
            PublicationPolicy(require_l4_for_strong_claims=True),
            report_items=[synth_item],
            edges=edges,
            versions=versions,
        )

        with TemporaryDirectory() as out_dir:
            snap_dir = export_frozen_snapshot(
                output_root=out_dir,
                study_id="study_c02",
                snapshot_id="snap_001",
                git_commit="test",
                upstream_run_ids=["shared"],
                prompt_sha256="0" * 64,
                contract=self.contract,
                selection_plan=self.sel_plan,
                contributions=[
                    Contribution(
                        contribution_id="con1",
                        work_id=t1,
                        name="Target One",
                        evidence_ids=["ev:t1"],
                    )
                ],
                sampling_plans={},
                upstream_index_totals={t1: 10, t2: 10},
                works=works,
                versions=versions,
                edges=edges,
                evidences=evidences,
                publication=pub,
                events=[
                    AgentEvent(
                        event_id="EV_0001",
                        sequence=1,
                        edge_id=edges[0].edge_id,
                        source="model",
                        action="submit",
                        reason="verified",
                    )
                ],
                budget_used=BudgetSnapshot(used_requests=4),
            )

            # Verify 2 edges vs 1 independent citing work!
            cov = json.loads((snap_dir / "coverage.json").read_text(encoding="utf-8"))
            self.assertEqual(cov["global_summary"]["total_citation_edges"], 2)
            self.assertEqual(
                cov["global_summary"]["independent_citing_works_total"], 1
            )
            self.assertEqual(
                cov["global_summary"]["independent_substantive_positive_citing_works"],
                1,
            )

            # Verify offline replay succeeds on authentic snapshot
            rep = replay("study_c02", "snap_001", offline=True, output_root=out_dir)
            self.assertTrue(rep.manifest_valid)
            self.assertTrue(rep.coverage_matches_snapshot)

            # C02 Fault 1: Tamper report.html -> hash mismatch error
            orig_html = (snap_dir / "report.html").read_text(encoding="utf-8")
            (snap_dir / "report.html").write_text(
                orig_html + "<!-- tampered -->", encoding="utf-8"
            )
            with self.assertRaises(SnapshotValidationError):
                validate_snapshot_directory(snap_dir)
            (snap_dir / "report.html").write_text(orig_html, encoding="utf-8")

            # C02 Fault 2: Mixed snapshot_id -> error
            orig_events = (snap_dir / "events.json").read_text(encoding="utf-8")
            bad_events = json.loads(orig_events)
            bad_events["snapshot_id"] = "snap_MIXED_999"
            (snap_dir / "events.json").write_text(
                json.dumps(bad_events), encoding="utf-8"
            )
            # Update hash in manifest so validator reaches the snapshot_id check
            orig_manifest = (snap_dir / "manifest.json").read_text(encoding="utf-8")
            m_obj = json.loads(orig_manifest)
            import hashlib

            m_obj["files"]["events.json"]["sha256"] = hashlib.sha256(
                (snap_dir / "events.json").read_bytes()
            ).hexdigest()
            (snap_dir / "manifest.json").write_text(
                json.dumps(m_obj), encoding="utf-8"
            )
            with self.assertRaises(SnapshotValidationError):
                validate_snapshot_directory(snap_dir)
            (snap_dir / "events.json").write_text(orig_events, encoding="utf-8")
            (snap_dir / "manifest.json").write_text(orig_manifest, encoding="utf-8")

            # C02 Fault 3: Dangling evidence_id -> error
            ev_obj = json.loads(
                (snap_dir / "evidence.json").read_text(encoding="utf-8")
            )
            ev_obj["claims"][0]["support_sets"] = [["ev:DOES_NOT_EXIST"]]
            (snap_dir / "evidence.json").write_text(
                json.dumps(ev_obj), encoding="utf-8"
            )
            m_obj = json.loads(orig_manifest)
            m_obj["files"]["evidence.json"]["sha256"] = hashlib.sha256(
                (snap_dir / "evidence.json").read_bytes()
            ).hexdigest()
            (snap_dir / "manifest.json").write_text(
                json.dumps(m_obj), encoding="utf-8"
            )
            with self.assertRaises(SnapshotValidationError):
                validate_snapshot_directory(snap_dir)

    def test_synthesis_validator_guards(self) -> None:
        c = Claim(
            claim_id="c1",
            edge_id="e1",
            subject="s",
            action="adopt",
            object="F5-TTS",
            scope="baseline",
            sentiment="neutral",
            text="在基线中采用 F5-TTS。",
            support_sets=[["ev1"]],
            status="published",
        )
        ok, _ = validate_synthesis_observation(
            "在核验通过的 1 条记录中，施引工作在基线设置下采用了 F5-TTS。", [c]
        )
        self.assertTrue(ok)

        # Unanchored percentage / number -> rejected (triggers deterministic fallback)
        bad_num, why_num = validate_synthesis_observation(
            "施引工作采用 F5-TTS 后准确率提升了 97%。", [c]
        )
        self.assertFalse(bad_num)
        self.assertIn("unanchored_numeric_facts", why_num)

        # Forbidden unconditional / personal recommendation wording -> rejected
        bad_phrase, _ = validate_synthesis_observation(
            "所有后续研究都普遍采用该方法并获本人亲自推荐。", [c]
        )
        self.assertFalse(bad_phrase)

    def test_b08_execute_resume_no_double_counting_and_offline_replay(self) -> None:
        client, create_mock = _mock_gateway_client()
        with TemporaryDirectory() as out_dir:
            summary1 = execute(
                "agent/config/sjtu.json",
                study_id="study_resume_test",
                output_root=out_dir,
                source_mode="offline",
                allow_pdf_network=False,
                overrides={
                    "citation_sampling": {
                        "per_seed_query_limit": 10,
                        "initial_pairs_per_work": 3,
                        "strata_quotas": {
                            "honor_lead": 1,
                            "contribution_lead": 1,
                            "remainder_random": 1,
                        },
                        "max_supplement_pairs_per_work": 1,
                        "random_seed": 20261215,
                        "replace_failed_rows": False,
                    }
                },
                gateway_client=client,
            )
            calls_after_run1 = create_mock.await_count

            # Resume on completed study: zero new exploration/L4 model calls for already-persisted edges!
            summary2 = resume(
                "study_resume_test",
                output_root=out_dir,
                source_mode="offline",
                allow_pdf_network=False,
                gateway_client=client,
            )
            self.assertEqual(create_mock.await_count, calls_after_run1)
            self.assertEqual(summary1.total_edges, summary2.total_edges)

            # Offline replay verifies zero network, valid manifest, and matching coverage
            rep = replay(
                summary2.study_id,
                summary2.snapshot_id,
                offline=True,
                output_root=out_dir,
            )
            self.assertTrue(rep.offline_enforced)
            self.assertTrue(rep.manifest_valid)
            self.assertTrue(rep.coverage_matches_snapshot)


if __name__ == "__main__":
    unittest.main()
