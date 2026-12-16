"""Declarative PydanticAI Scholarly Runtime & persistent 3-tier correlated trace ledger (`agent/runtime`).

Architecture:
- `CitationExplorerAgent`: PydanticAI `ToolOutput` + native `@agent.tool` scholarly tools + `MaterialLedger`.
- `SemanticVerifierAgent`: PydanticAI `NativeOutput(L4FalsificationResult)` (single-shot, strict JSON schema).
- Persistent 3-tier correlated SQLite trace in `StudyStore`:
  `ModelAttemptRecord` (`llm_requests`) <-> `ToolExecutionRecord` (`tool_executions`) <-> `AcademicDecisionRecord` (`events`),
  governed by a single shared `EdgeBudgetController` across initial exploration, directed-gap follow-up,
  Level C `qwen3.8-27b` visual checks, and L4 semantic review.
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

# Disable PydanticAI startup banner & background version-check HTTP calls (critical for offline tests)
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from pydantic_ai import Agent, NativeOutput, RunContext, ToolOutput, UsageLimits
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from .biblio import TargetReferenceBinding
from .context import MaterialLedger
from .gateway import OpenAICompatibleGateway, estimate_messages_tokens
from .reading import ParsedDocumentIndex, bind_target_references
from .retrieval import (
    DEFAULT_TOKEN_ESTIMATOR,
    CalibratedTokenEstimator,
    DocumentSearchIndex,
    LevelBLayoutOverlay,
    paginate_sentences_with_token_budget,
    render_pdf_visual_region,
)
from .schemas import (
    CandidateClaimProposal,
    CitationEdge,
    CitationSemantics,
    Contribution,
    Evidence,
    EvidenceLocator,
    L4FalsificationResult,
    StrictModel,
    VerificationRecord,
    Work,
    project_semantics_to_legacy_action,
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
        params = {
            k: v
            for k, v in req_json.items()
            if k != "messages"
        }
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

            # Check StudyStore reservation FIRST so `reuse_completed` doesn't consume fresh edge budget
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

            # Enforce single shared per-edge hard budget (`EdgeBudgetController`) BEFORE wire send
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
                    else {"raw_text": redact_sensitive_obj(body.decode("utf-8", errors="replace")[:500], extra_secrets=rec.secrets)}
                )
                err_txt = (
                    None
                    if ok_http
                    else redact_sensitive_obj(
                        body.decode("utf-8", errors="replace")[:400], extra_secrets=rec.secrets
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

            # Bounded 429 rate-limit backoff respecting SJTU's 10 RPM window
            if response.status_code == 429 and retry_idx < max_retries:
                # Refund per-edge slot for unserved 429 rate-limit response before sleeping
                if rec.budget_controller is not None:
                    if role == "l4_falsifier":
                        rec.budget_controller.l4_requests_used = max(0, rec.budget_controller.l4_requests_used - 1)
                    elif role == "visual_verifier":
                        rec.budget_controller.vision_requests_used = max(0, rec.budget_controller.vision_requests_used - 1)
                    else:
                        rec.budget_controller.explorer_requests_used = max(0, rec.budget_controller.explorer_requests_used - 1)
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
# 2. Structured Agent Output & Dependency Container
# ---------------------------------------------------------------------------


class ExplorerProposalDraft(BaseModel):
    semantics: CitationSemantics
    summary_zh: str = Field(min_length=1)
    sentence_ids: list[str] = Field(min_length=1)
    reference_entry_ids: list[str] = Field(default_factory=list)
    limiting_sentence_ids: list[str] = Field(default_factory=list)
    subject: str = "cited_context"


class ExplorerSubmissionOutput(BaseModel):
    proposals: list[ExplorerProposalDraft] = Field(default_factory=list)
    abstained: bool = False
    stop_reason: str = ""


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
    """Record a Tier-2 tool execution in memory AND persist to `StudyStore.tool_executions`."""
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
    """Record a Tier-3 academic decision in memory AND persist to `StudyStore.events`."""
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
# 3. Declarative PydanticAI Agents (`CitationExplorerAgent` & `SemanticVerifierAgent`)
# ---------------------------------------------------------------------------


EXPLORER_SYSTEM_PROMPT = (
    "You are an autonomous academic citation investigator. "
    "Use the registered scholarly tools (`inspect_outline`, `search_document`, `read_passages`, "
    "`inspect_reference`, and optionally `inspect_visual_region`) to gather verbatim evidence "
    "from the citing paper before calling `submit_findings`. "
    "Distinguish concrete target objects (`object`), operations (`use`/`adapt`/`extend`/`compare`/`discuss`/`mention`), "
    "purposes (`proposed_system_backbone`/`module_or_inference`/`experimental_baseline`/`dataset_generation`/`literature_context`), "
    "modification level, and evaluation polarity/target. "
    "Never upgrade resource reuse or baseline comparison to unmodified adoption; never credit the citing system's own gains to the target work; "
    "cite ONLY sentence/caption IDs you actually observed, and call `submit_findings` promptly once evidence is sufficient."
)


def build_citation_explorer_agent(
    model: Any,
) -> Agent[ScholarInvestigationDeps, ExplorerSubmissionOutput]:
    """Build the declarative PydanticAI Citation Explorer Agent with scholarly tools."""
    agent: Agent[ScholarInvestigationDeps, ExplorerSubmissionOutput] = Agent(
        model,
        deps_type=ScholarInvestigationDeps,
        output_type=ToolOutput(ExplorerSubmissionOutput, name="submit_findings"),
        retries=1,
        system_prompt=EXPLORER_SYSTEM_PROMPT,
    )

    @agent.tool
    def inspect_outline(ctx: RunContext[ScholarInvestigationDeps]) -> dict[str, Any]:
        """Inspect section structure, page count, captions, and available Level B tables/figures."""
        doc = ctx.deps.doc
        payload: dict[str, Any] = {
            "version_id": doc.version_id,
            "page_count": len(doc.pages),
            "sections": [
                {"title": s.title, "start_page": s.start_page, "end_page": s.end_page}
                for s in doc.sections[:40]
            ],
            "captions_count": len(doc.captions),
            "footnotes_count": len(doc.footnotes),
            "references_count": len(doc.references),
        }
        if ctx.deps.layout_overlay is not None:
            payload["level_b_tables_count"] = len(ctx.deps.layout_overlay.tables)
            payload["level_b_figure_regions_count"] = len(ctx.deps.layout_overlay.figure_regions)
        _record_tool_execution(
            ctx.deps,
            tool_name="inspect_outline",
            estimated_tokens=DEFAULT_TOKEN_ESTIMATOR.estimate(payload),
        )
        return payload

    @agent.tool
    def search_document(
        ctx: RunContext[ScholarInvestigationDeps],
        queries: list[str],
        section_filter: str | None = None,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Run section-aware Okapi BM25 + exact-match search with token-bounded pagination."""
        res = ctx.deps.search_index.search(
            queries,
            section_filter=section_filter,
            offset=offset,
            max_items=15,
            max_return_tokens=2200,
        )
        hit_ids = [h.material_id for h in res.hits]
        ctx.deps.material_ledger.record_delivered(hit_ids)
        _record_tool_execution(
            ctx.deps,
            tool_name="search_document",
            arguments={"queries": queries, "section_filter": section_filter, "offset": offset},
            returned_material_ids=hit_ids,
            estimated_tokens=res.estimated_tokens,
        )
        return res.model_dump()

    @agent.tool
    def read_passages(
        ctx: RunContext[ScholarInvestigationDeps],
        page: int,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Read token-bounded paginated sentences and captions from a 1-based page."""
        page_sents = [s for s in ctx.deps.doc.sentences if s.page == page]
        visible_set = set(ctx.deps.material_ledger.visible_material_ids)
        paged = paginate_sentences_with_token_budget(
            page_sents,
            offset=offset,
            max_items=20,
            max_return_tokens=2500,
            visible_ids=visible_set,
        )
        page_caps = [
            {"caption_id": c.caption_id, "page": c.page, "text": c.text}
            for c in ctx.deps.doc.captions
            if c.page == page
        ][:10]
        returned_ids = [
            *paged["newly_delivered_sentence_ids"],
            *(c["caption_id"] for c in page_caps),
        ]
        ctx.deps.material_ledger.record_delivered(returned_ids)
        paged["captions_on_page"] = page_caps
        _record_tool_execution(
            ctx.deps,
            tool_name="read_passages",
            arguments={"page": page, "offset": offset},
            returned_material_ids=returned_ids,
            estimated_tokens=paged["estimated_tokens"],
        )
        return paged

    @agent.tool
    def inspect_reference(
        ctx: RunContext[ScholarInvestigationDeps],
        query: str,
    ) -> dict[str, Any]:
        """Inspect bibliography entries matching a number, surname, or title keyword."""
        q = query.strip().lower()
        hits = []
        for r in ctx.deps.doc.references:
            if (
                q in r.effective_text.lower()
                or (r.ref_number and q == r.ref_number.lower())
                or q == r.entry_id.lower()
            ):
                hits.append(
                    {
                        "entry_id": r.entry_id,
                        "ref_number": r.ref_number,
                        "year_label": r.year_label,
                        "page": r.page,
                        "text": r.effective_text,
                    }
                )
                if len(hits) >= 10:
                    break
        hit_ids = [h["entry_id"] for h in hits]
        ctx.deps.material_ledger.record_delivered(hit_ids)
        _record_tool_execution(
            ctx.deps,
            tool_name="inspect_reference",
            arguments={"query": query},
            returned_material_ids=hit_ids,
            estimated_tokens=DEFAULT_TOKEN_ESTIMATOR.estimate(hits),
        )
        return {"query": query, "references": hits}

    @agent.tool
    async def inspect_visual_region(
        ctx: RunContext[ScholarInvestigationDeps],
        page: int,
        bbox: list[float],
        question: str,
    ) -> dict[str, Any]:
        """Level C selective visual check on a cropped figure/table region using authorized `qwen3.8-27b`."""
        if not ctx.deps.enable_level_c_visual or ctx.deps.pdf_path is None:
            _record_tool_execution(
                ctx.deps,
                tool_name="inspect_visual_region",
                arguments={"page": page, "bbox": bbox},
                status="disabled",
            )
            return {"status": "disabled", "note": "Level C visual verification is disabled in this run."}

        try:
            png_bytes, vis_loc = render_pdf_visual_region(
                ctx.deps.pdf_path, page=page, bbox=bbox, dpi=150
            )
        except Exception as exc:
            _record_tool_execution(
                ctx.deps,
                tool_name="inspect_visual_region",
                arguments={"page": page, "bbox": bbox},
                status="invalid_arg",
                error_text=f"{type(exc).__name__}: {exc}",
            )
            return {"status": "invalid_arg", "error": str(exc)}

        ctx.deps.visual_locators.append(vis_loc)

        # Route Level C visual call through shared audited gateway or audited transport (ZERO private clients!)
        if ctx.deps.gateway is not None and ctx.deps.study_id is not None:
            if ctx.deps.budget_controller is not None and ctx.deps.budget_controller.remaining_explorer_requests <= 0:
                _record_tool_execution(
                    ctx.deps,
                    tool_name="inspect_visual_region",
                    arguments={"page": page, "bbox": vis_loc.bbox},
                    status="error",
                    error_text="edge_budget_exhausted_before_visual_check",
                )
                return {"status": "budget_exhausted", "note": "Per-edge request budget exhausted."}

            v_call = await ctx.deps.gateway.invoke_vision_text(
                study_id=ctx.deps.study_id,
                edge_id=ctx.deps.edge.edge_id,
                step_id=f"vis_p{page}_{(vis_loc.region_sha256 or '')[:8]}",
                question=question,
                png_bytes=png_bytes,
                vision_model_name=ctx.deps.vision_model_name,
                max_tokens=300,
                isolation_meta={
                    "version_id": ctx.deps.doc.version_id,
                    "region_sha256": vis_loc.region_sha256,
                },
            )
            if ctx.deps.budget_controller is not None and not v_call.reused_from_store:
                ctx.deps.budget_controller.check_and_consume(
                    "visual_verifier", request_key=v_call.request_key
                )
            if not v_call.ok:
                _record_tool_execution(
                    ctx.deps,
                    tool_name="inspect_visual_region",
                    arguments={"page": page, "bbox": vis_loc.bbox},
                    status="error",
                    error_text=v_call.diagnostic or v_call.outcome_kind,
                )
                return {"status": "error", "error": v_call.diagnostic or v_call.outcome_kind}
            answer = str(v_call.parsed or "")
        else:
            b64 = base64.b64encode(png_bytes).decode("ascii")
            rec = ctx.deps.transport_recorder or AuditedTransportRecorder(
                prefix="vis_att",
                store=ctx.deps.store,
                study_id=ctx.deps.study_id,
                edge_id=ctx.deps.edge.edge_id,
                budget_controller=ctx.deps.budget_controller,
                default_role="visual_verifier",
            )
            async with rec.build_httpx_client(timeout=90.0) as http_cli:
                client = AsyncOpenAI(
                    api_key=ctx.deps.vision_api_key or os.environ.get("LLM_API_KEY", ""),
                    base_url=ctx.deps.vision_base_url or os.environ.get("LLM_BASE_URL", ""),
                    max_retries=0,
                    http_client=http_cli,
                )
                try:
                    resp = await client.chat.completions.create(
                        model=ctx.deps.vision_model_name,
                        temperature=0.0,
                        max_tokens=300,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": question},
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                                    },
                                ],
                            }
                        ],
                    )
                    answer = resp.choices[0].message.content or ""
                finally:
                    await client.close()

        reg_id = f"VIS_p{page}_{(vis_loc.region_sha256 or '')[:10]}"
        vis_ev = Evidence(
            evidence_id=reg_id,
            kind="visual_region",
            work_id=ctx.deps.doc.work_id,
            version_id=ctx.deps.doc.version_id,
            source_url=(
                f"{ctx.deps.doc.source_url}#page={page}"
                if ctx.deps.doc.source_url and "#page=" not in ctx.deps.doc.source_url
                else ctx.deps.doc.source_url
            ),
            locator=vis_loc,
            quote=f"[Visual Region p.{page} bbox={vis_loc.bbox}]: {answer.strip() or 'inspected'}",
            content_sha256=ctx.deps.doc.content_sha256,
            excerpt_only=False,
            verified=True,
            metadata={
                "visual_question": question,
                "raw_vlm_response": answer,
                "vlm_model": ctx.deps.vision_model_name,
            },
        )
        ctx.deps.visual_evidence_map[reg_id] = vis_ev
        ctx.deps.material_ledger.record_delivered([reg_id], pin=True)
        _record_tool_execution(
            ctx.deps,
            tool_name="inspect_visual_region",
            arguments={"page": page, "bbox": vis_loc.bbox, "question": question[:120]},
            returned_material_ids=[reg_id],
            estimated_tokens=DEFAULT_TOKEN_ESTIMATOR.estimate(answer),
        )
        return {
            "visual_evidence_id": reg_id,
            "locator": vis_loc.model_dump(),
            "visual_observation": answer,
        }

    return agent


def build_semantic_verifier_agent(model: Any) -> Agent[None, L4FalsificationResult]:
    """Single-shot debiased Semantic Verifier Agent using `NativeOutput(L4FalsificationResult)`."""
    return Agent(
        model,
        output_type=NativeOutput(L4FalsificationResult),
        retries=1,
        system_prompt=L4_DEBIASED_SYSTEM_PROMPT,
    )


def build_openai_chat_model(
    *,
    model_name: str,
    api_key: str,
    base_url: str,
    http_client: httpx.AsyncClient | None = None,
) -> OpenAIChatModel:
    oai = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=0,
        http_client=http_client,
    )
    return OpenAIChatModel(model_name, provider=OpenAIProvider(openai_client=oai))


# ---------------------------------------------------------------------------
# 4. Crisp Top-Level Scholarly Investigation Entrypoint (`investigate_citation`)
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


async def investigate_citation(
    deps: ScholarInvestigationDeps,
    *,
    initial_prompt: str,
    explorer_model: Any,
    verifier_model: Any | None = None,
    transport_recorder: AuditedTransportRecorder | None = None,
    request_limit: int = 6,
    l4_request_limit: int = 4,
    enable_directed_gap_followup: bool = True,
) -> RuntimeInvestigationResult:
    """Declarative single-edge scholarly investigation using PydanticAI + Domain Harness + StudyStore."""
    if deps.budget_controller is None:
        deps.budget_controller = EdgeBudgetController(
            study_id=deps.study_id or "local_study",
            edge_id=deps.edge.edge_id,
            version_id=deps.doc.version_id,
            max_explorer_requests=request_limit,
            max_l4_requests=l4_request_limit,
        )
    ctrl = deps.budget_controller
    if transport_recorder is not None:
        deps.transport_recorder = transport_recorder
        if transport_recorder.budget_controller is None:
            transport_recorder.budget_controller = ctrl

    explorer = build_citation_explorer_agent(explorer_model)
    decisions: list[AcademicDecisionRecord] = []
    ver_records: list[VerificationRecord] = []
    final_proposals: list[CandidateClaimProposal] = []

    try:
        res = await explorer.run(
            initial_prompt,
            deps=deps,
            usage_limits=UsageLimits(request_limit=ctrl.remaining_explorer_requests),
        )
    except (UsageLimitExceeded, EdgeBudgetExhaustedError, UnexpectedModelBehavior) as exc:
        r_reqs, r_tools = ctrl.snapshot_current_round_links()
        if not r_reqs and transport_recorder is not None:
            r_reqs = [a.attempt_id for a in transport_recorder.attempts]
        if not r_tools:
            r_tools = [t.tool_call_id for t in deps.tool_executions]
        stop_tag = (
            "budget_exhausted"
            if isinstance(exc, EdgeBudgetExhaustedError)
            else (
                "usage_limit_exceeded"
                if isinstance(exc, UsageLimitExceeded)
                else "protocol_validation_failed"
            )
        )
        _record_academic_decision(
            deps,
            decisions,
            decision_id=f"dec:{deps.edge.edge_id}:halt",
            verdict="ABSTAIN",
            reason=f"Explorer halted ({stop_tag}): {exc}",
            attempt_ids=r_reqs,
            tool_call_ids=r_tools,
            observed_ids=list(deps.material_ledger.observed_material_ids),
            stop_reason=stop_tag,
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
            stop_reason=stop_tag,
        )

    # Sync request usage into `EdgeBudgetController` even when using in-memory `FunctionModel`
    fn_used = max(1, int(getattr(res.usage, "requests", 1) or 1))
    if ctrl.explorer_requests_used < fn_used:
        ctrl.explorer_requests_used = fn_used

    drafts = res.output.proposals

    def _draft_to_proposal(d: ExplorerProposalDraft) -> CandidateClaimProposal:
        leg_act, leg_sent, leg_tgt = project_semantics_to_legacy_action(d.semantics)
        return CandidateClaimProposal(
            subject=d.subject,
            action=leg_act,
            object=d.semantics.object,
            scope=d.semantics.scope,
            sentiment=leg_sent,
            sentiment_target=leg_tgt,
            text=d.summary_zh,
            sentence_ids=list(d.sentence_ids),
            reference_entry_ids=list(d.reference_entry_ids),
            limiting_sentence_ids=list(d.limiting_sentence_ids),
            semantics=d.semantics,
        )

    binding = deps.reference_binding or bind_target_references(
        deps.doc, target_work=deps.target_work
    )

    r1_reqs, r1_tools = ctrl.snapshot_current_round_links()
    if not r1_reqs and transport_recorder is not None:
        r1_reqs = [a.attempt_id for a in transport_recorder.attempts]
    if not r1_tools:
        r1_tools = [t.tool_call_id for t in deps.tool_executions]

    # Anti-confirmation-bias directed gap OR compacted-eviction reload (shares remaining `ctrl` budget!)
    if enable_directed_gap_followup and drafts and ctrl.remaining_explorer_requests >= 1:
        first_prop = _draft_to_proposal(drafts[0])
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
            followup_parts: list[str] = []
            if dir_gap is not None:
                _record_academic_decision(
                    deps,
                    decisions,
                    decision_id=f"dec:{deps.edge.edge_id}:gap_1",
                    verdict="NEEDS_EVIDENCE",
                    reason=dir_gap.gap,
                    directed_gap=dir_gap,
                    attempt_ids=r1_reqs,
                    tool_call_ids=r1_tools,
                    observed_ids=list(deps.material_ledger.observed_material_ids),
                )
                followup_parts.append(
                    f"Directed Evidence Gap: {dir_gap.gap}\n"
                    f"Candidate already-observed material IDs: {dir_gap.candidate_material_ids}\n"
                    f"Allowed outcomes: {dir_gap.allowed_outcomes}."
                )
            if evicted_cited:
                smap_rl = deps.doc.sentence_map()
                cmap_rl = deps.doc.caption_map()
                reloaded_blocks: list[dict[str, Any]] = []
                for mid in evicted_cited:
                    if mid in smap_rl:
                        reloaded_blocks.append(
                            {"id": mid, "page": smap_rl[mid].page, "text": smap_rl[mid].text}
                        )
                    elif mid in cmap_rl:
                        reloaded_blocks.append(
                            {"id": mid, "page": cmap_rl[mid].page, "text": cmap_rl[mid].text}
                        )
                deps.material_ledger.record_delivered(
                    [b["id"] for b in reloaded_blocks], pin=True
                )
                followup_parts.append(
                    "Reloaded verbatim text for cited material(s) previously compacted from context:\n"
                    + json.dumps(reloaded_blocks, ensure_ascii=False)
                )

            rem_fu = ctrl.remaining_explorer_requests
            if rem_fu == 1:
                followup_parts.append(
                    "FINAL BUDGET TURN (1 request remaining): do NOT call further exploration tools; "
                    "re-examine verbatim text and call `submit_findings` immediately."
                )
            else:
                followup_parts.append("Re-examine verbatim text and call `submit_findings`.")

            ctrl.advance_round()
            try:
                res = await explorer.run(
                    "\n\n".join(followup_parts),
                    deps=deps,
                    message_history=res.all_messages(),
                    usage_limits=UsageLimits(request_limit=rem_fu),
                )
                fu_used = max(1, int(getattr(res.usage, "requests", 1) or 1))
                if ctrl.explorer_requests_used < (fn_used + fu_used):
                    ctrl.explorer_requests_used = fn_used + fu_used
                drafts = res.output.proposals
            except (UsageLimitExceeded, EdgeBudgetExhaustedError, UnexpectedModelBehavior) as exc:
                r2_reqs, r2_tools = ctrl.snapshot_current_round_links()
                _record_academic_decision(
                    deps,
                    decisions,
                    decision_id=f"dec:{deps.edge.edge_id}:followup_limit_halt",
                    verdict="ABSTAIN",
                    reason=f"Follow-up halted on shared edge budget ({rem_fu}): {exc}",
                    attempt_ids=r2_reqs,
                    tool_call_ids=r2_tools,
                    observed_ids=list(deps.material_ledger.observed_material_ids),
                    stop_reason="followup_budget_exhausted",
                )
                drafts = []

    cur_reqs, cur_tools = ctrl.snapshot_current_round_links()
    if not cur_reqs and transport_recorder is not None:
        cur_reqs = [a.attempt_id for a in transport_recorder.attempts[-1:]]

    candidate_props = [_draft_to_proposal(d) for d in drafts]
    batch_adj = adjudicate_submitted_proposals(
        candidate_props,
        doc=deps.doc,
        binding=binding,
        delivered_sentence_ids=set(deps.material_ledger.visible_material_ids),
        read_sentence_ids=set(deps.material_ledger.observed_material_ids),
        target_aliases=deps.target_aliases,
        can_request_followup=False,
        round_index=ctrl.round_index,
        id_prefix=f"prop:{deps.edge.edge_id}",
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

        if verifier_model is not None and (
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
                        check_name="pydantic_ai_debiased_verifier",
                        verdict="ABSTAIN",
                        reason=ver_reason,
                    )
                )
            else:
                verifier = build_semantic_verifier_agent(verifier_model)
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
                v_payload = json.dumps(l4_payload, ensure_ascii=False, indent=2)
                before_att_len = len(transport_recorder.attempts) if transport_recorder else 0
                prev_l4_used = ctrl.l4_requests_used
                try:
                    v_res = await verifier.run(
                        v_payload,
                        usage_limits=UsageLimits(
                            request_limit=min(2, ctrl.remaining_l4_requests)
                        ),
                    )
                    if ctrl.l4_requests_used == prev_l4_used:
                        ctrl.l4_requests_used += max(
                            1, int(getattr(v_res.usage, "requests", 1) or 1)
                        )
                    if transport_recorder is not None:
                        l4_req_ids = [
                            a.attempt_id
                            for a in transport_recorder.attempts[before_att_len:]
                        ]
                    l4 = v_res.output
                    ver_records.append(
                        VerificationRecord(
                            target_object_id=f"{deps.edge.edge_id}:p{idx}",
                            layer="L4_semantic",
                            check_name="pydantic_ai_debiased_verifier",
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
                        verdict_final = (
                            "REJECT" if l4.verdict == "CONTRADICTED" else "ABSTAIN"
                        )
                        ver_reason = f"L4={l4.verdict}: {l4.reason}"
                except (
                    UsageLimitExceeded,
                    EdgeBudgetExhaustedError,
                    UnexpectedModelBehavior,
                ) as exc:
                    verdict_final = "ABSTAIN"
                    ver_reason = f"L4 verifier halted: {exc}"
                    ver_records.append(
                        VerificationRecord(
                            target_object_id=f"{deps.edge.edge_id}:p{idx}",
                            layer="L4_semantic",
                            check_name="pydantic_ai_debiased_verifier",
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
        abstained=res.output.abstained or (not final_proposals),
        stop_reason=res.output.stop_reason
        or ("published_proposals" if final_proposals else "abstained_or_rejected"),
    )
