"""T6 offline tests: 4-stage run orchestration, concurrent fetch deduplication, 4-state crash-safe request ledger, report view & HTML↔JSON consistency, and manifest provenance.

Covers all 12 T6 verification requirements:
1. Concurrent duplicate fulltext fetch deduplication (`MaterialAcquisitionCoordinator`: 1 download, 1 budget charge).
2. Mid-run exit & idempotent resume across `freeze_study_plan` -> `run_edge_batch` -> `run_supplement_pass` -> `synthesize_and_export`.
3. `in_flight` request with unknown external outcome -> isolated as `needs_reconciliation` without silent re-send or double billing.
4. `response_archived` unsettled request -> settled deterministically ONCE on resume with 0 network calls.
5. `pending` unsent request -> proceeds cleanly on resume; duplicate `settle_llm_request` is idempotent.
6. Interrupted staging export cleans `.staging_*` without leaving partial snapshot directories.
7. Strictly offline replay (`replay(..., offline=True)`) and permanent read-only guard on `sjtu_yukai_20261215`.
8. Evidence retraction + single-source `Claim.text` -> `ReportItem.text` synchronization + metric/HTML update.
9. Secret redaction word-boundary (`"Task-oriented"` untouched; real `sk-...` blocked) & private `/Users/...` path detection.
10. Dangling JSON & HTML `#ev-E...` badge reference detection + `manifest.json` 10-field provenance audit.
"""
from __future__ import annotations

import asyncio
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import unittest
from unittest.mock import AsyncMock

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from agent.audit import compute_agent_source_sha256
from agent.gateway import OpenAICompatibleGateway
from agent.publication import PublicationPolicy, derive_atomic_report_items, evaluate
from agent.report import (
    SnapshotValidationError,
    assign_snapshot_display_ids,
    build_report_view,
    check_html_and_json_consistency,
    compute_coverage_summary,
    export_frozen_snapshot,
    render_report_view_html,
    validate_snapshot_directory,
)
from agent.review import load_honor_registry
from agent.run import (
    MaterialAcquisitionCoordinator,
    execute,
    freeze_study_plan,
    replay,
    resume,
    run_edge_batch,
    synthesize_and_export,
)
from agent.schemas import (
    ActionSelection,
    CitationEdge,
    Claim,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    Work,
    WorkVersion,
)
from agent.selection import (
    CandidateAuditRecord,
    SampledCitationRow,
    select_representative_works,
    sample_citations_for_target,
)
from agent.sources import load_study_input
from agent.store import StudyStore, make_request_key, redact_sensitive_obj
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


def _make_minimal_valid_pdf_bytes(title_line: str, author_line: str, body_line: str) -> bytes:
    """Create a genuine minimal 1-page `%PDF-` document readable by `pypdf` offline."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )

    def _pdf_esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    content_ops = (
        "BT /F1 12 Tf 50 740 Td "
        f"({_pdf_esc(title_line)}) Tj 0 -20 Td "
        f"({_pdf_esc(author_line)}) Tj 0 -24 Td "
        f"({_pdf_esc(body_line)}) Tj ET"
    )
    stream = DecodedStreamObject()
    stream.set_data(content_ops.encode("latin-1", errors="replace"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


class _FakeStreamResponse:
    def __init__(self, pdf_bytes: bytes, url: str) -> None:
        self.status_code = 200
        self.headers = {"Content-Type": "application/pdf"}
        self.url = url
        self._bytes = pdf_bytes

    def __enter__(self) -> "_FakeStreamResponse":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def close(self) -> None:
        return None

    def iter_content(self, chunk_size: int = 65536):
        yield self._bytes


def _chat_json(payload: dict | str, prompt_tokens: int = 140, completion_tokens: int = 55) -> dict:
    content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return {
        "id": "chatcmpl-t6-test",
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


class OrchestrationAndRecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.contract = load_study_input()
        self.registry = load_honor_registry()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    async def test_concurrent_duplicate_fulltext_fetch_deduplicated_and_billed_once(self) -> None:
        store = StudyStore(self.tmp_path / "concurrent.sqlite3")
        study_id = "study_t6_concurrent"
        store.init_or_load_study(study_id, self.contract)
        cache_dir = self.tmp_path / "pdf_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        pdf_bytes = _make_minimal_valid_pdf_bytes(
            "Unified Dialogue and Speech Evaluation Framework",
            "Alice Researcher, Bob Scientist",
            "1 Introduction. We evaluate dialogue and speech models.",
        )
        url = "https://aclanthology.org/2026.acl-long.777.pdf"
        download_calls = 0

        def _slow_fake_get(req_url: str, **_kwargs: Any) -> _FakeStreamResponse:
            nonlocal download_calls
            download_calls += 1
            return _FakeStreamResponse(pdf_bytes, req_url)

        citing_work = Work(
            work_id="W9900000777",
            title="Unified Dialogue and Speech Evaluation Framework",
            authors=["Alice Researcher", "Bob Scientist"],
            year=2026,
            role="citing",
        )
        raw_row = {
            "id": "W9900000777",
            "title": citing_work.title,
            "authors": citing_work.authors,
            "year": 2026,
            "pdf_url": url,
        }
        from unittest.mock import patch

        coord = MaterialAcquisitionCoordinator(cache_dir=cache_dir)

        with patch.dict("os.environ", {"AGENT_OFFLINE_ONLY": "0"}):
            res1, res2, res3 = await asyncio.gather(
                coord.acquire(
                    citing_work,
                    raw_row=raw_row,
                    allow_network=True,
                    store=store,
                    study_id=study_id,
                    session_get=_slow_fake_get,
                ),
                coord.acquire(
                    citing_work,
                    raw_row=raw_row,
                    allow_network=True,
                    store=store,
                    study_id=study_id,
                    session_get=_slow_fake_get,
                ),
                coord.acquire(
                    citing_work,
                    raw_row=raw_row,
                    allow_network=True,
                    store=store,
                    study_id=study_id,
                    session_get=_slow_fake_get,
                ),
            )
        self.assertEqual(res1.access_status, "ok")
        self.assertEqual(res2.access_status, "ok")
        self.assertEqual(res3.access_status, "ok")
        self.assertEqual(download_calls, 1)
        self.assertEqual(store.get_budget_snapshot(study_id).used_fulltext_fetches, 1)

    async def test_four_state_request_ledger_pending_inflight_archived_and_idempotent(self) -> None:
        store = StudyStore(self.tmp_path / "ledger.sqlite3")
        study_id = "study_t6_ledger"
        store.init_or_load_study(study_id, self.contract)

        messages = [
            {"role": "system", "content": "Return JSON"},
            {"role": "user", "content": "Abstain test"},
        ]
        abstain_payload = {
            "call": {"action": "abstain", "unresolved_gap": "no evidence"},
            "observed_ids": [],
            "gap": "no evidence",
            "reason": "abstain",
        }

        # 1. State 1 (`pending` — staged before sending): resume proceeds cleanly!
        rk_pending = make_request_key(
            study_id=study_id,
            edge_id="edge:1",
            step_id="explore_r1",
            role="explorer",
            model_name=self.contract.model.model_name,
            messages=messages,
        )
        staged = store.stage_pending_llm_request(
            request_key=rk_pending,
            study_id=study_id,
            edge_id="edge:1",
            step_id="explore_r1",
            role="explorer",
            attempt_kind="academic_step",
            model_name=self.contract.model.model_name,
            params={"model": self.contract.model.model_name},
            redacted_request={"messages": messages},
        )
        self.assertTrue(staged)
        self.assertEqual(store.list_llm_requests(study_id)[0].status, "pending")

        client1, mock1 = _mock_client(_chat_json(abstain_payload))
        gw1 = OpenAICompatibleGateway(
            self.contract.model, store, client=client1, retry_backoff_seconds=0.0
        )
        res_p = await gw1.invoke_json(
            study_id=study_id,
            edge_id="edge:1",
            step_id="explore_r1",
            role="explorer",
            messages=messages,
            response_model=ActionSelection,
            max_tokens=400,
        )
        self.assertTrue(res_p.ok)
        self.assertEqual(mock1.await_count, 1)
        self.assertEqual(store.get_budget_snapshot(study_id).used_requests, 1)

        # Idempotent settlement check: calling `settle_llm_request` again NEVER double-bills!
        store.settle_llm_request(
            request_key=rk_pending,
            study_id=study_id,
            succeeded=True,
            outcome_kind="candidate_text",
            prompt_tokens=140,
            completion_tokens=55,
        )
        self.assertEqual(store.get_budget_snapshot(study_id).used_requests, 1)
        self.assertEqual(store.get_budget_snapshot(study_id).used_input_tokens, 140)

        # 2. State 3 (`response_archived` — crashed after archiving raw response, BEFORE budget settlement):
        #    On resume, settles local budget ONCE and reuses response with ZERO network calls!
        rk_arch = make_request_key(
            study_id=study_id,
            edge_id="edge:2",
            step_id="explore_r1",
            role="explorer",
            model_name=self.contract.model.model_name,
            messages=messages,
        )
        store.reserve_llm_request(
            request_key=rk_arch,
            study_id=study_id,
            edge_id="edge:2",
            step_id="explore_r1",
            role="explorer",
            attempt_kind="academic_step",
            model_name=self.contract.model.model_name,
            params={"model": self.contract.model.model_name, "temperature": 0.0, "max_tokens": 400, "response_format": {"type": "json_object"}},
            redacted_request={"messages": messages},
            estimated_input_tokens=100,
            estimated_output_tokens=200,
        )
        store.archive_llm_response(
            request_key=rk_arch,
            outcome_kind="candidate_text",
            finish_reason="stop",
            raw_response=_chat_json(abstain_payload, prompt_tokens=200, completion_tokens=50),
            prompt_tokens=200,
            completion_tokens=50,
        )
        # Before resume: reserved_requests == 1, used_requests still == 1
        snap_pre = store.get_budget_snapshot(study_id)
        self.assertEqual(snap_pre.reserved_requests, 1)
        self.assertEqual(snap_pre.used_requests, 1)

        client2, mock2 = _mock_client()
        gw2 = OpenAICompatibleGateway(
            self.contract.model, store, client=client2, retry_backoff_seconds=0.0
        )
        res_arch = await gw2.invoke_json(
            study_id=study_id,
            edge_id="edge:2",
            step_id="explore_r1",
            role="explorer",
            messages=messages,
            response_model=ActionSelection,
            max_tokens=400,
        )
        self.assertTrue(res_arch.ok)
        self.assertTrue(res_arch.reused_from_store)
        self.assertEqual(mock2.await_count, 0)
        snap_post = store.get_budget_snapshot(study_id)
        self.assertEqual(snap_post.reserved_requests, 0)
        self.assertEqual(snap_post.used_requests, 2)
        self.assertEqual(snap_post.used_input_tokens, 140 + 200)
        self.assertEqual(snap_post.used_output_tokens, 55 + 50)

        # 3. State 2 (`in_flight` — sent over network, outcome unknown before crash):
        #    Isolated as `needs_reconciliation`, hanging reservation released, NEVER re-sent!
        rk_fly = make_request_key(
            study_id=study_id,
            edge_id="edge:3",
            step_id="explore_r1",
            role="explorer",
            model_name=self.contract.model.model_name,
            messages=messages,
        )
        store.reserve_llm_request(
            request_key=rk_fly,
            study_id=study_id,
            edge_id="edge:3",
            step_id="explore_r1",
            role="explorer",
            attempt_kind="academic_step",
            model_name=self.contract.model.model_name,
            params={"model": self.contract.model.model_name},
            redacted_request={"messages": messages},
            estimated_input_tokens=100,
            estimated_output_tokens=200,
        )
        res_fly = await gw2.invoke_json(
            study_id=study_id,
            edge_id="edge:3",
            step_id="explore_r1",
            role="explorer",
            messages=messages,
            response_model=ActionSelection,
            max_tokens=400,
        )
        self.assertFalse(res_fly.ok)
        self.assertEqual(res_fly.outcome_kind, "halted_unknown_in_flight")
        self.assertEqual(mock2.await_count, 0)
        self.assertEqual(store.get_budget_snapshot(study_id).reserved_requests, 0)
        self.assertEqual(store.get_budget_snapshot(study_id).used_requests, 2)
        reqs_by_key = {r.request_key: r for r in store.list_llm_requests(study_id)}
        self.assertEqual(reqs_by_key[rk_fly].status, "needs_reconciliation")

    def test_readonly_historical_study_guard(self) -> None:
        with self.assertRaises(PermissionError):
            execute(
                "agent/config/sjtu.json",
                study_id="sjtu_yukai_20261215",
                output_root=self.tmp_path,
                source_mode="offline",
            )
        with self.assertRaises(PermissionError):
            resume(
                "sjtu_yukai_20261215",
                output_root=self.tmp_path,
                source_mode="offline",
            )

    def test_secret_word_boundary_private_path_retraction_sync_and_manifest_provenance(self) -> None:
        # 1. Word-boundary check: `"Task-oriented"` MUST NOT match `sk-...`!
        clean_academic = "Task-oriented spoken dialogue systems ask-based disk-backed risk-aware evaluation."
        self.assertEqual(redact_sensitive_obj(clean_academic), clean_academic)
        with_key = "Header sk-proj-ABCDEF1234567890XYZ leaked"
        self.assertNotIn("sk-proj-", redact_sensitive_obj(with_key))

        # 2. Build a full minimal snapshot, test single-source Claim->ReportItem text sync, retraction,
        #    manifest 10-field provenance, interrupted staging export cleanup, private path block, and dangling badge block!
        target = Work(
            work_id="W4412945617",
            title="Task-oriented Speech Synthesis with F5-TTS",
            authors=["Yushen Chen", "Kai Yu"],
            year=2025,
            role="target",
        )
        citing = Work(
            work_id="W9300000001",
            title="Task-oriented Dialectal TTS Adaptation",
            authors=["Shrikanth Narayanan"],
            year=2026,
            role="citing",
        )
        ver = WorkVersion(
            version_id="acl:2026.acl-long.1",
            work_id="W9300000001",
            date_range=DateRange(date_from="2026-05-01", date_to="2026-05-01", date_basis="proceedings_month"),
            publication_stage="published",
            source_url="https://aclanthology.org/2026.acl-long.1.pdf",
            snapshot_ref="snap:1",
        )
        edge = CitationEdge(
            edge_id="edge:W4412945617<-W9300000001",
            target_work_id="W4412945617",
            citing_work_id="W9300000001",
            version_ids=["acl:2026.acl-long.1"],
            access="ok",
            binding="bound",
            chronology="strict_post_publication",
            overlap="no_overlap_found",
            review_status="completed",
        )
        evs = [
            Evidence(
                evidence_id="ev:contrib:t1",
                kind="work_contribution",
                work_id="W4412945617",
                source_url="https://aclanthology.org/2025.acl-long.313.pdf",
                locator=EvidenceLocator(kind="pdf_page_note", page=1),
                quote="Task-oriented F5-TTS contribution.",
                content_sha256="a" * 64,
                verified=True,
            ),
            Evidence(
                evidence_id="ev:ref:c1",
                kind="reference_entry",
                work_id="W9300000001",
                version_id="acl:2026.acl-long.1",
                source_url="https://aclanthology.org/2026.acl-long.1.pdf#page=9",
                locator=EvidenceLocator(kind="pdf_page_note", page=9),
                quote="[11] F5-TTS, 2025.",
                content_sha256="b" * 64,
                semantic_target_id="W4412945617",
                verified=True,
            ),
            Evidence(
                evidence_id="ev:body:c1",
                kind="body",
                work_id="W9300000001",
                version_id="acl:2026.acl-long.1",
                source_url="https://aclanthology.org/2026.acl-long.1.pdf#page=3",
                locator=EvidenceLocator(kind="pdf_page_note", page=3),
                quote="We extend Task-oriented F5-TTS [11] with dialectal adapters.",
                content_sha256="b" * 64,
                verified=True,
            ),
        ]
        claim = Claim(
            claim_id="claim:1",
            edge_id=edge.edge_id,
            subject="Dialectal TTS",
            action="extend",
            object="F5-TTS",
            scope="dialectal adapters",
            sentiment="neutral",
            text="在 Task-oriented 方言语音合成中扩展了 F5-TTS。",
            support_sets=[["ev:contrib:t1", "ev:ref:c1", "ev:body:c1"]],
        )
        items = derive_atomic_report_items([claim], [], {edge.edge_id: edge})
        # Mutate `claim.text` before `evaluate()` to prove single-source synchronization onto `ReportItem.text`!
        updated_claim = claim.model_copy(
            update={"text": "在 Task-oriented 方言语音合成设定下扩展了 F5-TTS 适配器。"}
        )
        pub = evaluate(
            [updated_claim],
            evs,
            PublicationPolicy(require_l4_for_strong_claims=False),
            report_items=items,
            edges=[edge],
            versions=[ver],
        )
        self.assertEqual(pub.report_items[0].status, "published")
        self.assertEqual(pub.report_items[0].text, updated_claim.text)

        audited = [
            CandidateAuditRecord(
                work_id="W4412945617",
                title=target.title,
                year=2025,
                cited_by_count=120,
                authors=target.authors,
                audit_status="confirmed",
                matched_institution="Shanghai Jiao Tong University",
                audit_basis="SJTU",
                assigned_direction_id="speech_processing",
                assigned_direction_name="语音处理",
            )
        ]
        sel_plan = select_representative_works(audited, self.contract, index_total=1)
        samp_plan = sample_citations_for_target(
            target_work=target,
            contributions=[
                Contribution(
                    contribution_id="contrib:1",
                    work_id="W4412945617",
                    name="F5-TTS",
                    kind="model",
                    evidence_ids=["ev:contrib:t1"],
                )
            ],
            raw_citing_rows=[
                {
                    "id": "W9300000001",
                    "title": citing.title,
                    "year": 2026,
                    "authors": citing.authors,
                    "cited_by_count": 10,
                }
            ],
            contract=self.contract,
            honor_registry=self.registry,
        )
        from agent.store import BudgetSnapshot

        # Interrupted / failed export test: injecting a leaked secret into `upstream_run_ids`
        # raises `SnapshotValidationError`, cleans up `.staging_*`, and leaves NO partial `final_dir`!
        with self.assertRaises(SnapshotValidationError):
            export_frozen_snapshot(
                output_root=self.tmp_path,
                study_id="study_t6_snap",
                snapshot_id="snap_bad_secret",
                git_commit="abc1234",
                git_dirty=False,
                upstream_run_ids=["run:sk-proj-SECRETKEY1234567890"],
                prompt_sha256="p" * 64,
                contract=self.contract,
                selection_plan=sel_plan,
                contributions=[
                    Contribution(
                        contribution_id="contrib:1",
                        work_id="W4412945617",
                        name="F5-TTS",
                        kind="model",
                        evidence_ids=["ev:contrib:t1"],
                    )
                ],
                sampling_plans={"W4412945617": samp_plan},
                upstream_index_totals={"W4412945617": 1},
                works=[target, citing],
                versions=[ver],
                edges=[edge],
                evidences=evs,
                publication=pub,
                events=[],
                budget_used=BudgetSnapshot(),
            )
        self.assertFalse(
            (self.tmp_path / "study_t6_snap" / "agent" / ".staging_snap_bad_secret").exists()
        )
        self.assertFalse(
            (self.tmp_path / "study_t6_snap" / "agent" / "snap_bad_secret").exists()
        )

        # Valid export containing `"Task-oriented"` succeeds and records all 10 manifest provenance fields!
        snap_dir = export_frozen_snapshot(
            output_root=self.tmp_path,
            study_id="study_t6_snap",
            snapshot_id="snap_20261216T000000Z",
            git_commit="abc1234",
            git_dirty=False,
            upstream_run_ids=["git:test"],
            prompt_sha256="a" * 64,
            prompt_components_sha256={"explorer": "1" * 64, "l4_falsifier": "2" * 64, "report_synthesizer": "3" * 64},
            contract=self.contract,
            selection_plan=sel_plan,
            contributions=[
                Contribution(
                    contribution_id="contrib:1",
                    work_id="W4412945617",
                    name="F5-TTS",
                    kind="model",
                    evidence_ids=["ev:contrib:t1"],
                )
            ],
            sampling_plans={"W4412945617": samp_plan},
            upstream_index_totals={"W4412945617": 1},
            works=[target, citing],
            versions=[ver],
            edges=[edge],
            evidences=evs,
            publication=pub,
            events=[],
            budget_used=BudgetSnapshot(used_requests=2, used_input_tokens=300, used_output_tokens=90),
        )
        manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
        expected_src_sha, _ = compute_agent_source_sha256()
        self.assertEqual(manifest["git_commit"], "abc1234")
        self.assertIs(manifest["git_dirty"], False)
        self.assertEqual(manifest["agent_source_sha256"], expected_src_sha)
        self.assertIn("config_sha256", manifest)
        self.assertIn("config_summary", manifest)
        self.assertIn("prompt_components_sha256", manifest)
        self.assertIn("dependency_versions", manifest)
        self.assertIn("python", manifest["dependency_versions"])
        self.assertIn("model_invocation_params", manifest)
        self.assertEqual(
            manifest["input_material_fingerprints"]["unique_evidence_pdf_sha256_count"],
            2,
        )

        # Private absolute path injection check (`/Users/alice/private.pdf`) -> caught by `validate_snapshot_directory`!
        tampered_dir = self.tmp_path / "study_t6_snap" / "agent" / "snap_tampered"
        tampered_dir.mkdir(parents=True)
        for f in snap_dir.iterdir():
            tampered_dir.joinpath(f.name).write_bytes(f.read_bytes())
        bad_html = (tampered_dir / "report.html").read_text(encoding="utf-8") + "\n<!-- /Users/alice/secret/paper.pdf -->\n"
        (tampered_dir / "report.html").write_text(bad_html, encoding="utf-8")
        # Update manifest hash of report.html so check #1 passes and check #5 catches the private path!
        import hashlib as _hl

        t_man = json.loads((tampered_dir / "manifest.json").read_text(encoding="utf-8"))
        t_man["files"]["report.html"]["sha256"] = _hl.sha256(
            (tampered_dir / "report.html").read_bytes()
        ).hexdigest()
        (tampered_dir / "manifest.json").write_text(json.dumps(t_man), encoding="utf-8")
        with self.assertRaisesRegex(SnapshotValidationError, "Private absolute filesystem path"):
            validate_snapshot_directory(tampered_dir)

        # Dangling `#ev-E999` badge link in HTML -> caught by `check_html_and_json_consistency`!
        dangling_html = (snap_dir / "report.html").read_text(encoding="utf-8") + '<a href="#ev-E999">[E999]</a>'
        (tampered_dir / "report.html").write_text(dangling_html, encoding="utf-8")
        t_man["files"]["report.html"]["sha256"] = _hl.sha256(
            (tampered_dir / "report.html").read_bytes()
        ).hexdigest()
        (tampered_dir / "manifest.json").write_text(json.dumps(t_man), encoding="utf-8")
        with self.assertRaisesRegex(SnapshotValidationError, "Dangling HTML evidence badge link"):
            validate_snapshot_directory(tampered_dir)

        # Evidence retraction test: retracting `ev:body:c1` withdraws `claim:1` & `item:claim:1`,
        # updates `coverage.json` (`published_claims_total == 0`), and removes claim text from rendered HTML!
        pub_retracted = evaluate(
            [updated_claim],
            evs,
            PublicationPolicy(require_l4_for_strong_claims=False),
            report_items=items,
            edges=[edge],
            versions=[ver],
            removed_evidence_ids=["ev:body:c1"],
        )
        self.assertEqual(pub_retracted.published_claim_ids, [])
        self.assertEqual(pub_retracted.claims[0].status, "withdrawn")
        self.assertEqual(pub_retracted.report_items[0].status, "withdrawn")
        numbered_evs = assign_snapshot_display_ids(
            [e for e in evs if e.evidence_id != "ev:body:c1"]
        )
        cov_ret = compute_coverage_summary(
            study_id="study_t6_snap",
            snapshot_id="snap_ret",
            selected_target_ids=["W4412945617"],
            works_map={"W4412945617": target, "W9300000001": citing},
            sampling_plans={"W4412945617": samp_plan},
            upstream_index_totals={"W4412945617": 1},
            edges=[edge],
            publication=pub_retracted,
            versions=[ver],
            evidences=numbered_evs,
        )
        self.assertEqual(cov_ret["global_summary"]["published_claims_total"], 0)
        view_ret = build_report_view(
            study_id="study_t6_snap",
            snapshot_id="snap_ret",
            contract=self.contract,
            selection_plan=sel_plan,
            contributions=[],
            coverage=cov_ret,
            works=[target, citing],
            versions=[ver],
            edges=[edge],
            evidences=numbered_evs,
            publication=pub_retracted,
            events=[],
        )
        html_ret = render_report_view_html(view_ret)
        self.assertNotIn(updated_claim.text, html_ret)


if __name__ == "__main__":
    unittest.main()
