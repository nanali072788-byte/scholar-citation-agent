"""Single Converged Declarative AsyncOpenAI Scholarly Runtime & 3-tier SQLite trace (`agent/runtime`).

Empirically selected in C4.1 (`outputs/p1_runtime_eval/c4_fair_runtime_convergence_report.json`):
On the real SJTU `deepseek-chat` gateway across 8 live & adversarial benchmarks under identical
`ContextAssembly`, `ResolvedEvidenceBundle`, `StudyStore` 3-tier ledger, and `request_limit=6`:
- Declarative `AsyncOpenAI` + Typed `ActionSelection` JSON Protocol + per-round reconstructed
  `ContextAssembly` achieved **7/7 (100.0%)** full completion in **97,204** prompt tokens (and held
  the 246-page monograph `W4399631598` flat at `[12,404 .. 14,953]` prompt tokens vs historical `95,574`),
- Whereas `PydanticAI` `ToolOutput` + accumulating multi-turn message history completed only
  **3/7 (42.86%)** while consuming **399,590** prompt tokens (**4.11x** higher token cost) due to
  `tool_choice="required"` over-exploration and quadratic message-history growth.

All `pydantic_ai` prototype dependencies and duplicate tool registries have been removed so `agent/`
maintains strictly ONE production runtime shared across `run.py`, `review.py`, `experiments.py`,
and `runtime.investigate_citation`.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
from openai import AsyncOpenAI
from pydantic import Field

from .biblio import ReadingFindingsState, TargetReferenceBinding
from .context import (
    ContextAssembly,
    MaterialLedger,
    ReadingContextBudget,
    ReadingTaskSpec,
    assemble_context,
)
from .gateway import (
    OpenAICompatibleGateway,
    estimate_messages_tokens,
    extract_json_object_text,
)
from .reading import ParsedDocumentIndex, bind_target_references, read
from .retrieval import (
    DEFAULT_TOKEN_ESTIMATOR,
    CalibratedTokenEstimator,
    DocumentSearchIndex,
    LevelBLayoutOverlay,
    render_pdf_visual_region,
)
from .review import EXPLORER_SYSTEM_PROMPT
from .schemas import (
    AbstainAction,
    ActionSelection,
    CandidateClaimProposal,
    CitationEdge,
    Contribution,
    Evidence,
    EvidenceLocator,
    InspectOutlineAction,
    InspectReferenceAction,
    InspectVisualRegionAction,
    L4FalsificationResult,
    ReadPassagesAction,
    RequestVersionAction,
    SearchDocumentAction,
    StrictModel,
    SubmitAction,
    VerifyPersonAction,
    VerificationRecord,
    Work,
)
from .store import (
    AttemptKind,
    EdgeBudgetController,
    EdgeBudgetExhaustedError,
    RequestRole,
    StudyStore,
    make_request_key,
    redact_sensitive_obj,
)
from .verification import (
    DirectedEvidenceGap,
    L4_DEBIASED_SYSTEM_PROMPT,
    ResolvedEvidenceBundle,
    adjudicate_submitted_proposals,
    build_l4_payload_from_bundle,
    detect_claim_risk_signals,
    detect_directed_evidence_gap,
    format_neutral_target_markers,
)


# ---------------------------------------------------------------------------
# 1. Three-Tier Correlated Trace Records & SQLite-Backed HTTP Transport
# ---------------------------------------------------------------------------


class ModelAttemptRecord(StrictModel):
    """Tier 1: Transport-level HTTP request/response & usage audit correlated to `llm_requests`."""

    attempt_id: str
    request_key: str | None = None
    role: RequestRole = "explorer"
    url: str
    method: str = "POST"
    request_bytes: int = 0
    response_bytes: int = 0
    status: Literal[
        "in_flight",
        "completed",
        "reused_completed",
        "http_error",
        "budget_exhausted",
        "needs_reconciliation",
    ] = "in_flight"
    status_code: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None
    tool_calls_count: int = 0


class ToolExecutionRecord(StrictModel):
    """Tier 2: Local scholarly tool execution & returned material IDs correlated to `source_request_key`."""

    tool_call_id: str
    source_request_key: str | None = None
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    returned_material_ids: list[str] = Field(default_factory=list)
    estimated_tokens: int = 0
    status: Literal["ok", "invalid_arg", "disabled", "error"] = "ok"
    error_text: str | None = None


class AcademicDecisionRecord(StrictModel):
    """Tier 3: Domain Harness verification & publication decision correlated to attempts & tools."""

    decision_id: str
    edge_id: str
    version_id: str
    verdict: Literal["PASS", "NEEDS_EVIDENCE", "RESTRICT_SCOPE", "REJECT", "ABSTAIN"]
    reason: str
    risk_flags: list[str] = Field(default_factory=list)
    missing_obligations: list[str] = Field(default_factory=list)
    directed_gap: DirectedEvidenceGap | None = None
    attempt_ids: list[str] = Field(default_factory=list)
    tool_call_ids: list[str] = Field(default_factory=list)


def _scrub_multimodal_wire_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace inline base64 PNG payloads with deterministic SHA-256 placeholders before SQLite archival."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            cleaned.append(msg)
            continue
        new_parts: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                url = str((part.get("image_url") or {}).get("url") or "")
                if url.startswith("data:image/"):
                    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
                    new_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"[REDACTED_DATA_IMAGE_SHA256:{digest}]"},
                        }
                    )
                else:
                    new_parts.append(part)
            else:
                new_parts.append(part)
        cleaned.append({**msg, "content": new_parts})
    return cleaned


def _infer_request_role_and_kind(
    req_json: dict[str, Any],
    default_role: RequestRole = "explorer",
) -> tuple[RequestRole, AttemptKind]:
    messages = req_json.get("messages") or []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list) and any(
            isinstance(p, dict) and p.get("type") == "image_url" for p in content
        ):
            return "visual_verifier", "visual_check"
        if isinstance(content, str) and "independent academic proposition falsifier" in content:
            return "l4_falsifier", "l4_review"
    if default_role == "l4_falsifier":
        return "l4_falsifier", "l4_review"
    if default_role == "visual_verifier":
        return "visual_verifier", "visual_check"
    return default_role, "academic_step"


class _StoreAuditedAsyncTransport(httpx.AsyncBaseTransport):
    """`httpx.AsyncBaseTransport` persisting every HTTP call into `StudyStore` & enforcing `EdgeBudgetController`."""

    def __init__(
        self,
        recorder: "AuditedTransportRecorder",
        inner: httpx.AsyncBaseTransport,
    ) -> None:
        self._recorder = recorder
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        rec = self._recorder
        raw_req_bytes = request.content or b""
        try:
            req_json = json.loads(raw_req_bytes.decode("utf-8")) if raw_req_bytes else {}
        except Exception:
            req_json = {}

        role, base_attempt_kind = _infer_request_role_and_kind(
            req_json, default_role=rec.default_role
        )
        model_name = str(req_json.get("model") or "unknown_model")
        raw_messages = req_json.get("messages") or []
        scrubbed_messages = _scrub_multimodal_wire_messages(
            raw_messages if isinstance(raw_messages, list) else []
        )
        max_tokens = int(req_json.get("max_tokens") or 1200)
        params = {k: v for k, v in req_json.items() if k != "messages"}
        redacted_req = redact_sensitive_obj(
            {"params": params, "messages": scrubbed_messages},
            extra_secrets=rec.secrets,
        )
        est_in = estimate_messages_tokens(scrubbed_messages)
        if role == "visual_verifier":
            est_in += 1200

        rec._step_seq += 1
        step_id = f"rt_r{rec.budget_controller.round_index if rec.budget_controller else 1}_s{rec._step_seq:03d}"

        max_retries = rec.max_rate_limit_retries
        for retry_idx in range(max_retries + 1):
            attempt_tag = "primary" if retry_idx == 0 else f"retry_{retry_idx}"
            attempt_kind: AttemptKind = (
                base_attempt_kind if retry_idx == 0 else "transport_retry"
            )
            request_key = (
                make_request_key(
                    study_id=rec.study_id or "__unscoped__",
                    edge_id=rec.edge_id,
                    step_id=step_id,
                    role=role,
                    model_name=model_name,
                    messages=scrubbed_messages,
                    attempt_tag=attempt_tag,
                    isolation_meta=rec.isolation_meta,
                )
                if rec.study_id
                else f"{rec.prefix}_{len(rec.attempts) + 1:03d}"
            )

            if rec.store is not None and rec.study_id is not None:
                rec.store.stage_pending_llm_request(
                    request_key=request_key,
                    study_id=rec.study_id,
                    edge_id=rec.edge_id,
                    step_id=step_id,
                    role=role,
                    attempt_kind=attempt_kind,
                    model_name=model_name,
                    params=redact_sensitive_obj(params, extra_secrets=rec.secrets),
                    redacted_request=redacted_req,
                )
                reservation = rec.store.reserve_llm_request(
                    request_key=request_key,
                    study_id=rec.study_id,
                    edge_id=rec.edge_id,
                    step_id=step_id,
                    role=role,
                    attempt_kind=attempt_kind,
                    model_name=model_name,
                    params=redact_sensitive_obj(params, extra_secrets=rec.secrets),
                    redacted_request=redacted_req,
                    estimated_input_tokens=est_in,
                    estimated_output_tokens=min(max_tokens, 1024),
                )
                if reservation.action == "reuse_completed" and reservation.existing_record is not None:
                    cached_body = json.dumps(
                        reservation.existing_record.raw_response or {}, ensure_ascii=False
                    ).encode("utf-8")
                    if rec.budget_controller is not None:
                        rec.budget_controller.last_request_key = request_key
                        if request_key not in rec.budget_controller.round_request_keys:
                            rec.budget_controller.round_request_keys.append(request_key)
                    rec.attempts.append(
                        ModelAttemptRecord(
                            attempt_id=request_key,
                            request_key=request_key,
                            role=role,
                            url=str(request.url),
                            method=request.method,
                            request_bytes=len(raw_req_bytes),
                            response_bytes=len(cached_body),
                            status="reused_completed",
                            status_code=200,
                            prompt_tokens=reservation.existing_record.prompt_tokens,
                            completion_tokens=reservation.existing_record.completion_tokens,
                            finish_reason=reservation.existing_record.finish_reason,
                        )
                    )
                    return httpx.Response(
                        200,
                        headers={"content-type": "application/json"},
                        content=cached_body,
                        request=request,
                    )

                if reservation.action == "budget_exhausted":
                    rec.attempts.append(
                        ModelAttemptRecord(
                            attempt_id=request_key,
                            request_key=request_key,
                            role=role,
                            url=str(request.url),
                            method=request.method,
                            request_bytes=len(raw_req_bytes),
                            status="budget_exhausted",
                        )
                    )
                    raise EdgeBudgetExhaustedError(
                        f"Study budget exhausted for {request_key}: {reservation.reason}"
                    )

                if reservation.action == "halt_unknown_in_flight":
                    rec.attempts.append(
                        ModelAttemptRecord(
                            attempt_id=request_key,
                            request_key=request_key,
                            role=role,
                            url=str(request.url),
                            method=request.method,
                            request_bytes=len(raw_req_bytes),
                            status="needs_reconciliation",
                        )
                    )
                    raise EdgeBudgetExhaustedError(
                        f"Halted unknown in-flight request {request_key}: {reservation.reason}"
                    )

            if rec.budget_controller is not None:
                try:
                    rec.budget_controller.check_and_consume(role, request_key=request_key)
                except EdgeBudgetExhaustedError as exc:
                    if rec.store is not None and rec.study_id is not None:
                        rec.store.settle_llm_request(
                            request_key=request_key,
                            study_id=rec.study_id,
                            succeeded=False,
                            outcome_kind="edge_budget_exhausted",
                            error_text=str(exc),
                            count_request_unit=False,
                        )
                    rec.attempts.append(
                        ModelAttemptRecord(
                            attempt_id=request_key,
                            request_key=request_key,
                            role=role,
                            url=str(request.url),
                            method=request.method,
                            request_bytes=len(raw_req_bytes),
                            status="budget_exhausted",
                        )
                    )
                    raise

            att = ModelAttemptRecord(
                attempt_id=request_key,
                request_key=request_key,
                role=role,
                url=str(request.url),
                method=request.method,
                request_bytes=len(raw_req_bytes),
                status="in_flight",
            )
            rec.attempts.append(att)

            response = await self._inner.handle_async_request(request)
            body = await response.aread()
            att.status_code = response.status_code
            att.response_bytes = len(body)
            att.status = "completed" if response.status_code == 200 else "http_error"

            parsed_body: dict[str, Any] | None = None
            try:
                parsed_body = json.loads(body.decode("utf-8"))
                if isinstance(parsed_body, dict):
                    usage = parsed_body.get("usage") or {}
                    att.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    att.completion_tokens = int(usage.get("completion_tokens") or 0)
                    if att.prompt_tokens > 0 and att.request_bytes > 0 and role != "visual_verifier":
                        est = max(1, int(att.request_bytes / 4))
                        rec.token_estimator.calibrate_from_usage(est, att.prompt_tokens)
                    choices = parsed_body.get("choices") or []
                    if choices:
                        att.finish_reason = choices[0].get("finish_reason")
                        msg = choices[0].get("message") or {}
                        att.tool_calls_count = len(msg.get("tool_calls") or [])
            except Exception:
                parsed_body = None

            if rec.store is not None and rec.study_id is not None:
                ok_http = response.status_code == 200
                outcome_kind = (
                    "candidate_text"
                    if ok_http
                    else ("rate_limited" if response.status_code == 429 else f"http_{response.status_code}")
                )
                redacted_raw = (
                    redact_sensitive_obj(parsed_body, extra_secrets=rec.secrets)
                    if isinstance(parsed_body, dict)
                    else {
                        "raw_text": redact_sensitive_obj(
                            body.decode("utf-8", errors="replace")[:500],
                            extra_secrets=rec.secrets,
                        )
                    }
                )
                err_txt = (
                    None
                    if ok_http
                    else redact_sensitive_obj(
                        body.decode("utf-8", errors="replace")[:400],
                        extra_secrets=rec.secrets,
                    )
                )
                rec.store.archive_llm_response(
                    request_key=request_key,
                    outcome_kind=outcome_kind,
                    finish_reason=att.finish_reason,
                    raw_response=redacted_raw,
                    prompt_tokens=att.prompt_tokens,
                    completion_tokens=att.completion_tokens,
                    error_text=err_txt,
                )
                rec.store.settle_llm_request(
                    request_key=request_key,
                    study_id=rec.study_id,
                    succeeded=ok_http,
                    outcome_kind=outcome_kind,
                    finish_reason=att.finish_reason,
                    raw_response=redacted_raw,
                    prompt_tokens=att.prompt_tokens,
                    completion_tokens=att.completion_tokens,
                    error_text=err_txt,
                )

            if response.status_code == 429 and retry_idx < max_retries:
                if rec.budget_controller is not None:
                    if role == "l4_falsifier":
                        rec.budget_controller.l4_requests_used = max(
                            0, rec.budget_controller.l4_requests_used - 1
                        )
                    elif role == "visual_verifier":
                        rec.budget_controller.vision_requests_used = max(
                            0, rec.budget_controller.vision_requests_used - 1
                        )
                    else:
                        rec.budget_controller.explorer_requests_used = max(
                            0, rec.budget_controller.explorer_requests_used - 1
                        )
                if rec.rate_limit_backoff_seconds > 0:
                    await asyncio.sleep(
                        min(30.0, rec.rate_limit_backoff_seconds * (1.5**retry_idx))
                    )
                continue

            return httpx.Response(
                response.status_code,
                headers=response.headers,
                content=body,
                request=request,
            )

        raise EdgeBudgetExhaustedError(f"Exhausted 429 rate-limit retries ({max_retries})")

    async def aclose(self) -> None:
        await self._inner.aclose()


class AuditedTransportRecorder:
    """HTTP transport recorder backed by `StudyStore` 4-state ledger and `EdgeBudgetController`."""

    def __init__(
        self,
        prefix: str = "att",
        *,
        store: StudyStore | None = None,
        study_id: str | None = None,
        edge_id: str | None = None,
        budget_controller: EdgeBudgetController | None = None,
        default_role: RequestRole = "explorer",
        secrets: tuple[str, ...] = (),
        isolation_meta: dict[str, Any] | None = None,
        inner_transport: httpx.AsyncBaseTransport | None = None,
        rate_limit_backoff_seconds: float = 10.0,
        max_rate_limit_retries: int = 4,
    ) -> None:
        self.prefix = prefix
        self.store = store
        self.study_id = study_id
        self.edge_id = edge_id
        self.budget_controller = budget_controller
        self.default_role = default_role
        self.secrets = secrets
        self.isolation_meta = isolation_meta
        self.inner_transport = inner_transport
        self.rate_limit_backoff_seconds = rate_limit_backoff_seconds
        self.max_rate_limit_retries = max_rate_limit_retries
        self.token_estimator = CalibratedTokenEstimator()
        self.attempts: list[ModelAttemptRecord] = []
        self._step_seq = 0

    def build_httpx_client(self, timeout: float = 120.0) -> httpx.AsyncClient:
        inner = self.inner_transport or httpx.AsyncHTTPTransport()
        audited = _StoreAuditedAsyncTransport(self, inner)
        return httpx.AsyncClient(timeout=timeout, transport=audited)


# ---------------------------------------------------------------------------
# 2. Dependency Container & Initial Briefing Builder
# ---------------------------------------------------------------------------


@dataclass
class ScholarInvestigationDeps:
    edge: CitationEdge
    target_work: Work
    citing_work: Work
    contributions: list[Contribution]
    doc: ParsedDocumentIndex
    target_aliases: list[str]
    material_ledger: MaterialLedger = field(init=False)
    search_index: DocumentSearchIndex = field(init=False)
    layout_overlay: LevelBLayoutOverlay | None = None
    pdf_path: Path | None = None
    enable_level_c_visual: bool = False
    vision_api_key: str | None = None
    vision_base_url: str | None = None
    vision_model_name: str = "qwen3.8-27b"
    reference_binding: TargetReferenceBinding | None = None
    store: StudyStore | None = None
    study_id: str | None = None
    gateway: OpenAICompatibleGateway | None = None
    budget_controller: EdgeBudgetController | None = None
    transport_recorder: AuditedTransportRecorder | None = None
    tool_executions: list[ToolExecutionRecord] = field(default_factory=list)
    visual_locators: list[EvidenceLocator] = field(default_factory=list)
    visual_evidence_map: dict[str, Evidence] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.material_ledger = MaterialLedger(version_id=self.doc.version_id)
        self.search_index = DocumentSearchIndex(self.doc)
        if self.reference_binding is None:
            self.reference_binding = bind_target_references(
                self.doc, target_work=self.target_work
            )


def build_initial_academic_briefing(
    deps: ScholarInvestigationDeps,
    *,
    findings: ReadingFindingsState | None = None,
    remaining_rounds: int = 4,
    short_doc_char_threshold: int = 75000,
    max_anchor_previews: int = 25,
    static_equal_budget_tokens: int | None = None,
) -> tuple[str, ContextAssembly]:
    """Assemble the per-round academic briefing via `assemble_context` and sync `MaterialLedger`."""
    binding = deps.reference_binding or bind_target_references(
        deps.doc, target_work=deps.target_work
    )
    active_findings = findings or ReadingFindingsState(
        version_id=deps.doc.version_id,
        binding=binding,
    )
    if active_findings.binding is None:
        active_findings.binding = binding
    task = ReadingTaskSpec(
        edge_id=deps.edge.edge_id,
        target_work=deps.target_work,
        contributions=list(deps.contributions),
        available_versions=list(deps.edge.version_ids or [deps.doc.version_id]),
        chronology_hint=deps.edge.chronology,
    )
    ctx_asm = assemble_context(
        task,
        deps.doc,
        active_findings,
        ReadingContextBudget(
            remaining_rounds=remaining_rounds,
            short_doc_char_threshold=short_doc_char_threshold,
            max_anchor_previews=max_anchor_previews,
            static_equal_budget_tokens=static_equal_budget_tokens,
        ),
        role="explorer",
    )

    extra_visible: list[str] = list(deps.visual_evidence_map.keys())
    payload = dict(ctx_asm.payload)
    if deps.layout_overlay is not None:
        payload["level_c_visual_enabled"] = bool(deps.enable_level_c_visual)
        payload["level_b_layout_summary"] = {
            "tables": [
                {"table_id": t.block_id, "page": t.page, "bbox": t.bbox, "preview": t.text[:240]}
                for t in deps.layout_overlay.tables[:12]
            ],
            "figure_regions": [
                {"figure_id": f.block_id, "page": f.page, "bbox": f.bbox}
                for f in deps.layout_overlay.figure_regions[:15]
            ],
        }
        extra_visible.extend(t.block_id for t in deps.layout_overlay.tables[:12])
    if deps.visual_evidence_map:
        payload["inspected_visual_regions"] = [
            {
                "visual_evidence_id": ve.evidence_id,
                "page": ve.locator.page,
                "bbox": ve.locator.bbox,
                "quote": ve.quote,
            }
            for ve in deps.visual_evidence_map.values()
        ]

    # Preserve any previously tool-delivered items unless caller explicitly compacted `visible_material_ids`
    req_visible = list(
        dict.fromkeys([*ctx_asm.currently_visible_material_ids, *extra_visible])
    )
    deps.material_ledger.record_delivered(req_visible)
    deps.material_ledger.visible_material_ids = req_visible

    prompt = (
        "Review the academic citation context below and output ONLY one valid "
        'ActionSelection JSON object (with required key "call"):\n\n'
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    return prompt, ctx_asm


def _record_tool_execution(
    deps: ScholarInvestigationDeps,
    *,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    returned_material_ids: list[str] | None = None,
    estimated_tokens: int = 0,
    status: Literal["ok", "invalid_arg", "disabled", "error"] = "ok",
    error_text: str | None = None,
) -> ToolExecutionRecord:
    ctrl = deps.budget_controller
    if ctrl is not None:
        tc_id = ctrl.next_tool_call_id()
        src_req = ctrl.last_request_key
    else:
        sid_prefix = f"{deps.study_id}:" if deps.study_id else ""
        tc_id = f"{sid_prefix}{deps.edge.edge_id}:{deps.doc.version_id}:r1:tc{len(deps.tool_executions) + 1:03d}"
        src_req = None

    rec = ToolExecutionRecord(
        tool_call_id=tc_id,
        source_request_key=src_req,
        tool_name=tool_name,
        arguments=dict(arguments or {}),
        returned_material_ids=list(returned_material_ids or []),
        estimated_tokens=max(0, int(estimated_tokens)),
        status=status,
        error_text=error_text,
    )
    deps.tool_executions.append(rec)
    if deps.store is not None and deps.study_id is not None:
        deps.store.record_tool_execution(
            tool_call_id=rec.tool_call_id,
            study_id=deps.study_id,
            edge_id=deps.edge.edge_id,
            version_id=deps.doc.version_id,
            source_request_key=rec.source_request_key,
            tool_name=rec.tool_name,
            arguments=rec.arguments,
            returned_material_ids=rec.returned_material_ids,
            estimated_tokens=rec.estimated_tokens,
            status=rec.status,
            error_text=rec.error_text,
        )
    return rec


def _record_academic_decision(
    deps: ScholarInvestigationDeps,
    decisions_out: list[AcademicDecisionRecord],
    *,
    decision_id: str,
    verdict: Literal["PASS", "NEEDS_EVIDENCE", "RESTRICT_SCOPE", "REJECT", "ABSTAIN"],
    reason: str,
    attempt_ids: list[str],
    tool_call_ids: list[str],
    observed_ids: list[str] | None = None,
    risk_flags: list[str] | None = None,
    missing_obligations: list[str] | None = None,
    directed_gap: DirectedEvidenceGap | None = None,
    stop_reason: str | None = None,
) -> AcademicDecisionRecord:
    dec = AcademicDecisionRecord(
        decision_id=decision_id,
        edge_id=deps.edge.edge_id,
        version_id=deps.doc.version_id,
        verdict=verdict,
        reason=reason,
        risk_flags=list(risk_flags or []),
        missing_obligations=list(missing_obligations or []),
        directed_gap=directed_gap,
        attempt_ids=list(attempt_ids),
        tool_call_ids=list(tool_call_ids),
    )
    decisions_out.append(dec)
    if deps.store is not None and deps.study_id is not None:
        deps.store.append_event_and_edge_state(
            deps.study_id,
            source="rule",
            edge_id=deps.edge.edge_id,
            observed_ids=list(observed_ids or []),
            gap=(directed_gap.gap if directed_gap is not None else ""),
            action=f"academic_decision:{verdict.lower()}",
            reason=reason,
            result_ids=[decision_id],
            judgment_delta=f"verdict={verdict}",
            stop_reason=stop_reason,
            raw_output_ref=(attempt_ids[-1] if attempt_ids else None),
            source_request_ids=list(attempt_ids),
            dependent_tool_call_ids=list(tool_call_ids),
        )
    return dec


# ---------------------------------------------------------------------------
# 3. Single Converged Declarative `AsyncOpenAI` Investigation Entrypoint
# ---------------------------------------------------------------------------


class RuntimeInvestigationResult(StrictModel):
    edge_id: str
    version_id: str
    proposals: list[CandidateClaimProposal] = Field(default_factory=list)
    resolved_bundles: list[ResolvedEvidenceBundle] = Field(default_factory=list)
    decisions: list[AcademicDecisionRecord] = Field(default_factory=list)
    verification_records: list[VerificationRecord] = Field(default_factory=list)
    model_attempts: list[ModelAttemptRecord] = Field(default_factory=list)
    tool_executions: list[ToolExecutionRecord] = Field(default_factory=list)
    material_ledger: MaterialLedger
    abstained: bool = False
    stop_reason: str = ""


def build_openai_client(
    *,
    api_key: str,
    base_url: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    timeout: float = 120.0,
) -> AsyncOpenAI:
    """Build an explicit `AsyncOpenAI(max_retries=0)` client backed by optional `AuditedTransportRecorder`."""
    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_retries=0,
        http_client=http_client,
    )


async def _invoke_typed_json(
    client: Any,
    *,
    model_name: str,
    messages: list[dict[str, Any]],
    response_model: type[Any],
    ctrl: EdgeBudgetController,
    role: RequestRole,
    max_tokens: int = 1800,
    transport_recorder: AuditedTransportRecorder | None = None,
) -> Any:
    """Dispatch one `AsyncOpenAI` JSON completion under `EdgeBudgetController`."""
    prev_used = (
        ctrl.l4_requests_used
        if role == "l4_falsifier"
        else ctrl.explorer_requests_used + ctrl.vision_requests_used
    )
    resp = await client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.0,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    # When `client` is an in-memory mock (not routed through `_StoreAuditedAsyncTransport`),
    # increment `ctrl` directly so `EdgeBudgetController` remains authoritative in all modes!
    after_used = (
        ctrl.l4_requests_used
        if role == "l4_falsifier"
        else ctrl.explorer_requests_used + ctrl.vision_requests_used
    )
    if after_used == prev_used:
        req_id = getattr(resp, "id", None) or f"mock_req_{ctrl.round_index}_{after_used + 1}"
        ctrl.check_and_consume(role, request_key=str(req_id))

    content = ""
    if hasattr(resp, "choices") and resp.choices:
        content = str(resp.choices[0].message.content or "")
    elif isinstance(resp, dict) and resp.get("choices"):
        content = str((resp["choices"][0].get("message") or {}).get("content") or "")
    extracted = extract_json_object_text(content)
    return response_model.model_validate_json(extracted)


async def investigate_citation(
    deps: ScholarInvestigationDeps,
    *,
    initial_prompt: str | None = None,
    explorer_client: Any | None = None,
    verifier_client: Any | None = None,
    model_name: str = "deepseek-chat",
    transport_recorder: AuditedTransportRecorder | None = None,
    request_limit: int = 6,
    l4_request_limit: int = 4,
    enable_directed_gap_followup: bool = True,
    allow_exploration_tools: bool = True,
    short_doc_char_threshold: int = 75000,
    max_anchor_previews: int = 25,
    static_equal_budget_tokens: int | None = None,
    enable_l3_semantic_checks: bool = True,
) -> RuntimeInvestigationResult:
    """Single converged `AsyncOpenAI` + Typed `ActionSelection` JSON + `ResolvedEvidenceBundle` runner."""
    eff_req_limit = 1 if not allow_exploration_tools else request_limit
    if deps.budget_controller is None:
        deps.budget_controller = EdgeBudgetController(
            study_id=deps.study_id or "local_study",
            edge_id=deps.edge.edge_id,
            version_id=deps.doc.version_id,
            max_explorer_requests=eff_req_limit,
            max_l4_requests=l4_request_limit,
        )
    ctrl = deps.budget_controller
    if transport_recorder is not None:
        deps.transport_recorder = transport_recorder
        if transport_recorder.budget_controller is None:
            transport_recorder.budget_controller = ctrl

    if explorer_client is None:
        if deps.gateway is not None:
            explorer_client = deps.gateway.client
            model_name = deps.gateway.config.model_name
        else:
            raise ValueError("investigate_citation requires `explorer_client` or `deps.gateway`")

    binding = deps.reference_binding or bind_target_references(
        deps.doc, target_work=deps.target_work
    )
    findings = ReadingFindingsState(
        version_id=deps.doc.version_id,
        binding=binding,
    )

    decisions: list[AcademicDecisionRecord] = []
    ver_records: list[VerificationRecord] = []
    final_proposals: list[CandidateClaimProposal] = []
    submitted_proposals: list[CandidateClaimProposal] = []
    abstained_flag = False
    stop_reason = ""
    followup_used = False

    while ctrl.remaining_explorer_requests > 0:
        if initial_prompt is not None and ctrl.round_index == 1 and not findings.latest_action_result:
            user_prompt = initial_prompt
        else:
            user_prompt, _ctx_asm = build_initial_academic_briefing(
                deps,
                findings=findings,
                remaining_rounds=ctrl.remaining_explorer_requests,
                short_doc_char_threshold=short_doc_char_threshold,
                max_anchor_previews=max_anchor_previews,
                static_equal_budget_tokens=static_equal_budget_tokens,
            )

        sys_prompt = EXPLORER_SYSTEM_PROMPT
        if not allow_exploration_tools:
            sys_prompt += (
                "\nSTATIC WINDOW MODE: Exploration tools are disabled; output ONLY `submit` or `abstain`."
            )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            selection: ActionSelection = await _invoke_typed_json(
                explorer_client,
                model_name=model_name,
                messages=messages,
                response_model=ActionSelection,
                ctrl=ctrl,
                role="explorer",
                max_tokens=2200,
                transport_recorder=transport_recorder,
            )
        except EdgeBudgetExhaustedError as exc:
            r_reqs, r_tools = ctrl.snapshot_current_round_links()
            _record_academic_decision(
                deps,
                decisions,
                decision_id=f"dec:{deps.edge.edge_id}:budget_halt",
                verdict="ABSTAIN",
                reason=f"Explorer halted on shared budget: {exc}",
                attempt_ids=r_reqs,
                tool_call_ids=r_tools,
                observed_ids=list(deps.material_ledger.observed_material_ids),
                stop_reason="budget_exhausted",
            )
            return RuntimeInvestigationResult(
                edge_id=deps.edge.edge_id,
                version_id=deps.doc.version_id,
                proposals=[],
                decisions=decisions,
                verification_records=[],
                model_attempts=list(transport_recorder.attempts) if transport_recorder else [],
                tool_executions=list(deps.tool_executions),
                material_ledger=deps.material_ledger,
                abstained=True,
                stop_reason="budget_exhausted",
            )

        call = selection.call

        if isinstance(call, AbstainAction):
            abstained_flag = True
            stop_reason = f"model_abstain:{call.unresolved_gap}"
            break

        if isinstance(call, SubmitAction):
            r_reqs, r_tools = ctrl.snapshot_current_round_links()
            # Check anti-confirmation-bias directed gap OR compacted eviction reload (at most 1 follow-up!)
            if (
                enable_directed_gap_followup
                and not followup_used
                and call.proposals
                and ctrl.remaining_explorer_requests >= 1
            ):
                first_prop = call.proposals[0]
                dir_gap = detect_directed_evidence_gap(
                    first_prop,
                    doc=deps.doc,
                    observed_material_ids=deps.material_ledger.observed_material_ids,
                    target_aliases=deps.target_aliases,
                )
                all_cited_first = [
                    *first_prop.sentence_ids,
                    *first_prop.limiting_sentence_ids,
                    *(first_prop.semantics.evidence_ids if first_prop.semantics else []),
                    *(first_prop.semantics.limiting_evidence_ids if first_prop.semantics else []),
                ]
                evicted_cited = deps.material_ledger.evicted_cited_ids(all_cited_first)

                if dir_gap is not None or evicted_cited:
                    followup_used = True
                    gap_notes: list[str] = []
                    reloaded_blocks: list[dict[str, Any]] = []
                    if dir_gap is not None:
                        _record_academic_decision(
                            deps,
                            decisions,
                            decision_id=f"dec:{deps.edge.edge_id}:gap_1",
                            verdict="NEEDS_EVIDENCE",
                            reason=dir_gap.gap,
                            directed_gap=dir_gap,
                            attempt_ids=r_reqs,
                            tool_call_ids=r_tools,
                            observed_ids=list(deps.material_ledger.observed_material_ids),
                        )
                        gap_notes.append(dir_gap.gap)
                    if evicted_cited:
                        smap_rl = deps.doc.sentence_map()
                        cmap_rl = deps.doc.caption_map()
                        for mid in evicted_cited:
                            if mid in smap_rl:
                                reloaded_blocks.append(
                                    {"id": mid, "page": smap_rl[mid].page, "text": smap_rl[mid].text}
                                )
                                if mid not in findings.supporting_sentence_ids:
                                    findings.supporting_sentence_ids.append(mid)
                            elif mid in cmap_rl:
                                reloaded_blocks.append(
                                    {"id": mid, "page": cmap_rl[mid].page, "text": cmap_rl[mid].text}
                                )
                        deps.material_ledger.record_delivered(
                            [b["id"] for b in reloaded_blocks], pin=True
                        )
                        gap_notes.append(
                            "Reloaded verbatim text for cited material(s) previously compacted from context: "
                            + json.dumps(reloaded_blocks, ensure_ascii=False)
                        )
                    findings.open_gaps = gap_notes
                    findings.latest_action_result = {
                        "action": "submit_verification_feedback",
                        "verdict": "NEEDS_EVIDENCE",
                        "directed_gap": dir_gap.model_dump(mode="json") if dir_gap else None,
                        "reloaded_verbatim_materials": reloaded_blocks,
                    }
                    # When caller supplied a custom `initial_prompt` in unit tests, inject feedback directly
                    if initial_prompt is not None:
                        initial_prompt = (
                            f"{initial_prompt}\n\n"
                            + "\n\n".join(gap_notes)
                            + "\nRe-examine verbatim text and output `submit` or `abstain`."
                        )
                    ctrl.advance_round()
                    continue

            submitted_proposals = list(call.proposals)
            stop_reason = "submitted_candidate_findings"
            break

        # Non-submit scholarly tool execution (uses unified `agent.reading.read` + `render_pdf_visual_region`!)
        if isinstance(call, InspectVisualRegionAction):
            if not deps.enable_level_c_visual or deps.pdf_path is None:
                _record_tool_execution(
                    deps,
                    tool_name="inspect_visual_region",
                    arguments={"page": call.page, "bbox": call.bbox},
                    status="disabled",
                )
                findings.latest_action_result = {
                    "action": "inspect_visual_region",
                    "status": "disabled",
                }
            else:
                png_bytes, vis_loc = render_pdf_visual_region(
                    deps.pdf_path, page=call.page, bbox=call.bbox, dpi=150
                )
                deps.visual_locators.append(vis_loc)
                if deps.gateway is not None and deps.study_id is not None:
                    v_call = await deps.gateway.invoke_vision_text(
                        study_id=deps.study_id,
                        edge_id=deps.edge.edge_id,
                        step_id=f"vis_p{call.page}_{(vis_loc.region_sha256 or '')[:8]}",
                        question=call.question,
                        png_bytes=png_bytes,
                        vision_model_name=deps.vision_model_name,
                        max_tokens=300,
                    )
                    if not v_call.reused_from_store:
                        ctrl.check_and_consume("visual_verifier", request_key=v_call.request_key)
                    ans = str(v_call.parsed or "")
                else:
                    b64 = base64.b64encode(png_bytes).decode("ascii")
                    v_resp = await explorer_client.chat.completions.create(
                        model=deps.vision_model_name,
                        temperature=0.0,
                        max_tokens=300,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": call.question},
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                                    },
                                ],
                            }
                        ],
                    )
                    ans = str(v_resp.choices[0].message.content or "")
                reg_id = f"VIS_p{call.page}_{(vis_loc.region_sha256 or '')[:10]}"
                vis_ev = Evidence(
                    evidence_id=reg_id,
                    kind="visual_region",
                    work_id=deps.doc.work_id,
                    version_id=deps.doc.version_id,
                    locator=vis_loc,
                    quote=f"[Visual Region p.{call.page} bbox={vis_loc.bbox}]: {ans.strip() or 'inspected'}",
                    content_sha256=deps.doc.content_sha256,
                    metadata={"visual_question": call.question, "raw_vlm_response": ans},
                )
                deps.visual_evidence_map[reg_id] = vis_ev
                deps.material_ledger.record_delivered([reg_id], pin=True)
                _record_tool_execution(
                    deps,
                    tool_name="inspect_visual_region",
                    arguments={"page": call.page, "bbox": vis_loc.bbox},
                    returned_material_ids=[reg_id],
                    estimated_tokens=DEFAULT_TOKEN_ESTIMATOR.estimate(ans),
                )
                findings.latest_action_result = {
                    "action": "inspect_visual_region",
                    "status": "ok",
                    "visual_evidence_id": reg_id,
                    "visual_observation": ans,
                }
        elif isinstance(call, (RequestVersionAction, VerifyPersonAction)):
            _record_tool_execution(
                deps,
                tool_name=call.action,
                arguments=call.model_dump(mode="json"),
            )
            findings.latest_action_result = call.model_dump(mode="json")
        elif isinstance(
            call,
            (
                InspectOutlineAction,
                SearchDocumentAction,
                ReadPassagesAction,
                InspectReferenceAction,
            ),
        ):
            r_res = read(call, deps.doc)
            findings.latest_action_result = r_res.model_dump()
            smap_d = deps.doc.sentence_map()
            cmap_d = deps.doc.caption_map()
            rmap_d = deps.doc.reference_map()
            s_add = [oid for oid in r_res.observed_ids if oid in smap_d]
            c_add = [oid for oid in r_res.observed_ids if oid in cmap_d]
            r_add = [oid for oid in r_res.observed_ids if oid in rmap_d]
            for sid in s_add:
                if sid not in findings.read_sentence_ids:
                    findings.read_sentence_ids.append(sid)
            findings.record_delivered_ids(
                sentence_ids=s_add,
                caption_ids=c_add,
                reference_ids=r_add,
            )
            deps.material_ledger.record_delivered([*s_add, *c_add, *r_add])
            _record_tool_execution(
                deps,
                tool_name=call.action,
                arguments={k: v for k, v in call.model_dump(mode="json").items() if k != "action"},
                returned_material_ids=list(r_res.observed_ids),
                estimated_tokens=DEFAULT_TOKEN_ESTIMATOR.estimate(r_res.payload),
                status="ok" if r_res.status == "ok" else "invalid_arg",
            )
            if initial_prompt is not None:
                initial_prompt = (
                    f"{initial_prompt}\n\nTool result ({call.action}):\n"
                    + json.dumps(r_res.payload, ensure_ascii=False)
                )

    if not submitted_proposals and not abstained_flag and not stop_reason:
        r_reqs, r_tools = ctrl.snapshot_current_round_links()
        _record_academic_decision(
            deps,
            decisions,
            decision_id=f"dec:{deps.edge.edge_id}:limit_halt",
            verdict="ABSTAIN",
            reason=f"Explorer reached request_limit ({eff_req_limit}) without submitting.",
            attempt_ids=r_reqs,
            tool_call_ids=r_tools,
            observed_ids=list(deps.material_ledger.observed_material_ids),
            stop_reason="exploration_round_limit_reached",
        )
        return RuntimeInvestigationResult(
            edge_id=deps.edge.edge_id,
            version_id=deps.doc.version_id,
            proposals=[],
            decisions=decisions,
            verification_records=[],
            model_attempts=list(transport_recorder.attempts) if transport_recorder else [],
            tool_executions=list(deps.tool_executions),
            material_ledger=deps.material_ledger,
            abstained=True,
            stop_reason="exploration_round_limit_reached",
        )

    cur_reqs, cur_tools = ctrl.snapshot_current_round_links()
    if not cur_reqs and transport_recorder is not None:
        cur_reqs = [a.attempt_id for a in transport_recorder.attempts[-1:]]

    batch_adj = adjudicate_submitted_proposals(
        submitted_proposals,
        doc=deps.doc,
        binding=binding,
        delivered_sentence_ids=set(deps.material_ledger.visible_material_ids),
        read_sentence_ids=set(deps.material_ledger.observed_material_ids),
        target_aliases=deps.target_aliases,
        can_request_followup=False,
        round_index=ctrl.round_index,
        id_prefix=f"prop:{deps.edge.edge_id}",
        enable_l3_semantic_checks=enable_l3_semantic_checks,
        layout_overlay=deps.layout_overlay,
        visual_evidence_map=deps.visual_evidence_map,
    )

    resolved_bundles: list[ResolvedEvidenceBundle] = []
    neutral_markers = format_neutral_target_markers(binding)
    generic_mechs = [gm for c in deps.contributions for gm in c.generic_mechanisms]

    for adj in [*batch_adj.terminal_failed, *batch_adj.needs_evidence]:
        ver_records.extend(adj.verification_records)
        term_v: Literal["REJECT", "ABSTAIN"] = (
            "REJECT" if adj.verdict == "REJECT" else "ABSTAIN"
        )
        _record_academic_decision(
            deps,
            decisions,
            decision_id=f"dec:{adj.proposal_id}",
            verdict=term_v,
            reason=adj.gap_message or f"Deterministic L2/L3 {adj.verdict}",
            risk_flags=list(adj.l3_risk_flags),
            attempt_ids=cur_reqs,
            tool_call_ids=cur_tools,
            observed_ids=list(adj.proposal.sentence_ids),
        )

    for idx, adj in enumerate(batch_adj.ready_for_l4, start=1):
        prop = adj.proposal
        bundle = adj.resolved_bundle
        ver_records.extend(adj.verification_records)
        risks = list(dict.fromkeys([*adj.l3_risk_flags, *detect_claim_risk_signals(prop)]))

        verdict_final: Literal["PASS", "REJECT", "ABSTAIN"] = "PASS"
        ver_reason = "Passed deterministic L2/L3 verification and proof obligations"
        l4_req_ids: list[str] = []

        if verifier_client is not None and (
            prop.action in {"adopt", "extend", "reuse_resource", "evaluate", "critique", "compare"}
            or prop.sentiment == "positive"
            or bool(risks)
        ):
            if ctrl.remaining_l4_requests <= 0:
                verdict_final = "ABSTAIN"
                ver_reason = f"L4 review budget exhausted ({ctrl.max_l4_requests})"
                ver_records.append(
                    VerificationRecord(
                        target_object_id=f"{deps.edge.edge_id}:p{idx}",
                        layer="L4_semantic",
                        check_name="debiased_falsification",
                        verdict="ABSTAIN",
                        reason=ver_reason,
                    )
                )
            else:
                _l4_prop, l4_payload, _l4_ids = build_l4_payload_from_bundle(
                    edge_id=deps.edge.edge_id,
                    claim_index=idx,
                    round_tag="r1",
                    proposal=prop,
                    doc=deps.doc,
                    bundle=bundle,
                    l3_risk_flags=risks,
                    target_in_text_markers=neutral_markers,
                    target_exclusive_aliases=deps.target_aliases,
                    non_exclusive_generic_mechanisms=generic_mechs,
                    chronology_class=deps.edge.chronology,
                )
                l4_messages = [
                    {"role": "system", "content": L4_DEBIASED_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Evaluate the structured proposition and exact published Chinese statement "
                            "strictly against the raw numbered sentences, captions, limiting materials, "
                            "tables, and visual observations below across all 7 semantic dimensions, "
                            "and return ONLY one valid L4FalsificationResult JSON object:\n\n"
                            + json.dumps(l4_payload, ensure_ascii=False, indent=2)
                        ),
                    },
                ]
                before_att_len = len(transport_recorder.attempts) if transport_recorder else 0
                try:
                    l4: L4FalsificationResult = await _invoke_typed_json(
                        verifier_client,
                        model_name=model_name,
                        messages=l4_messages,
                        response_model=L4FalsificationResult,
                        ctrl=ctrl,
                        role="l4_falsifier",
                        max_tokens=700,
                        transport_recorder=transport_recorder,
                    )
                    if transport_recorder is not None:
                        l4_req_ids = [
                            a.attempt_id for a in transport_recorder.attempts[before_att_len:]
                        ]
                    ver_records.append(
                        VerificationRecord(
                            target_object_id=f"{deps.edge.edge_id}:p{idx}",
                            layer="L4_semantic",
                            check_name="debiased_falsification",
                            verdict=l4.verdict,
                            reason=l4.reason,
                            evidence_ids=(
                                bundle.primary_material_ids
                                if bundle is not None
                                else list(prop.sentence_ids)
                            ),
                            counterexample=l4.counterexample,
                        )
                    )
                    if l4.verdict != "SUPPORTED":
                        verdict_final = "REJECT" if l4.verdict == "CONTRADICTED" else "ABSTAIN"
                        ver_reason = f"L4={l4.verdict}: {l4.reason}"
                except Exception as exc:
                    verdict_final = "ABSTAIN"
                    ver_reason = f"L4 verifier halted: {exc}"
                    ver_records.append(
                        VerificationRecord(
                            target_object_id=f"{deps.edge.edge_id}:p{idx}",
                            layer="L4_semantic",
                            check_name="debiased_falsification",
                            verdict="ABSTAIN",
                            reason=ver_reason,
                        )
                    )

        dec_attempt_ids = list(dict.fromkeys([*cur_reqs, *l4_req_ids]))
        _record_academic_decision(
            deps,
            decisions,
            decision_id=f"dec:{deps.edge.edge_id}:p{idx}",
            verdict=verdict_final,
            reason=ver_reason,
            risk_flags=risks,
            attempt_ids=dec_attempt_ids,
            tool_call_ids=cur_tools,
            observed_ids=(
                bundle.primary_material_ids
                if bundle is not None
                else list(prop.sentence_ids)
            ),
        )
        if verdict_final == "PASS":
            if adj.resolved_reference_entry_ids and not prop.reference_entry_ids:
                prop = prop.model_copy(
                    update={"reference_entry_ids": list(adj.resolved_reference_entry_ids)}
                )
            final_proposals.append(prop)
            if bundle is not None:
                resolved_bundles.append(bundle)

    return RuntimeInvestigationResult(
        edge_id=deps.edge.edge_id,
        version_id=deps.doc.version_id,
        proposals=final_proposals,
        resolved_bundles=resolved_bundles,
        decisions=decisions,
        verification_records=ver_records,
        model_attempts=list(transport_recorder.attempts) if transport_recorder else [],
        tool_executions=list(deps.tool_executions),
        material_ledger=deps.material_ledger,
        abstained=abstained_flag or (not final_proposals),
        stop_reason=stop_reason or ("published_proposals" if final_proposals else "abstained_or_rejected"),
    )
