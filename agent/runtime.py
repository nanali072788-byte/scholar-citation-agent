"""Thin compatibility adapter & HTTP wire observer over the Single Citation Investigation Runner (`agent/review`).

Architectural invariant (F1):
- `agent.review.investigate_edge` (`prepare_edge` -> `explore_edge` -> `verify_proposals` -> `finalize_edge`)
  is the SOLE authoritative investigation execution core across formal runs, resume, locked-blind
  prediction, controlled ablations, live integration tests, and single-case `investigate_citation`.
- `agent.gateway.OpenAICompatibleGateway` is the SOLE authoritative LLM gateway, retry/repair handler,
  and SQLite 4-state `StudyStore` / `EdgeBudgetController` accounting writer.
- Historical C4.1 runtime comparison (`outputs/p1_runtime_eval/c4_fair_runtime_convergence_report.json`):
  Under the tested SJTU `deepseek-chat` gateway, action protocol, and `request_limit=6` configuration,
  the declarative `AsyncOpenAI` + typed `ActionSelection` JSON + per-round `ContextAssembly` runner
  achieved 7/7 representative workflow completions (measuring flow completion & bounded prompt tokens,
  not independent semantic ground-truth accuracy).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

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
from .gateway import OpenAICompatibleGateway
from .reading import ParsedDocumentIndex, bind_target_references
from .retrieval import (
    CalibratedTokenEstimator,
    DocumentSearchIndex,
    LevelBLayoutOverlay,
)
from .review import (
    AcademicDecisionRecord,
    ModelAttemptRecord,
    ToolExecutionRecord,
    investigate_edge,
)
from .schemas import (
    BudgetConfig,
    CandidateClaimProposal,
    CitationEdge,
    Contribution,
    Evidence,
    EvidenceLocator,
    ModelGatewayConfig,
    StrictModel,
    StudyInputContract,
    VerificationRecord,
    Work,
    WorkVersion,
)
from .sources import load_study_input
from .store import (
    EdgeBudgetController,
    RequestRole,
    StudyStore,
)
from .verification import ResolvedEvidenceBundle


def _infer_wire_role(
    req_json: dict[str, Any],
    default_role: RequestRole = "explorer",
) -> RequestRole:
    messages = req_json.get("messages") or []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list) and any(
            isinstance(p, dict) and p.get("type") == "image_url" for p in content
        ):
            return "visual_verifier"
        if isinstance(content, str) and "independent academic proposition falsifier" in content:
            return "l4_falsifier"
    return default_role


class _PassiveHttpAttemptObserver(httpx.AsyncBaseTransport):
    """Passive HTTP wire observer recording `ModelAttemptRecord`s.

    All `StudyStore` 4-state persistence, `EdgeBudgetController` enforcement, and 429/timeout
    retries are owned exclusively by `OpenAICompatibleGateway` to prevent double-accounting
    or multi-layer hidden retries.
    """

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

        role = _infer_wire_role(req_json, default_role=rec.default_role)
        att_id = f"{rec.prefix}_{len(rec.attempts) + 1:03d}"
        att = ModelAttemptRecord(
            attempt_id=att_id,
            request_key=None,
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
            pass

        return httpx.Response(
            response.status_code,
            headers=response.headers,
            content=body,
            request=request,
        )

    async def aclose(self) -> None:
        await self._inner.aclose()


class AuditedTransportRecorder:
    """HTTP wire observer compatible with `OpenAICompatibleGateway`."""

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

    def build_httpx_client(self, timeout: float = 120.0) -> httpx.AsyncClient:
        inner = self.inner_transport or httpx.AsyncHTTPTransport()
        observer = _PassiveHttpAttemptObserver(self, inner)
        return httpx.AsyncClient(timeout=timeout, transport=observer)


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
    """Assemble per-round academic briefing via `agent.context.assemble_context` and sync `MaterialLedger`."""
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

    payload = dict(ctx_asm.payload)
    if deps.layout_overlay is not None:
        payload["level_c_visual_enabled"] = bool(deps.enable_level_c_visual)
        full_tbl_set = set(active_findings.read_table_ids)
        payload["level_b_layout_summary"] = {
            "tables": [
                {
                    "table_id": t.block_id,
                    "page": t.page,
                    "bbox": t.bbox,
                    "preview": t.text[:240],
                    "is_truncated_preview": len(t.text) > 240,
                    "total_char_length": len(t.text),
                }
                for t in deps.layout_overlay.tables[:12]
            ],
            "figure_regions": [
                {"figure_id": f.block_id, "page": f.page, "bbox": f.bbox}
                for f in deps.layout_overlay.figure_regions[:15]
            ],
        }
        if full_tbl_set:
            payload["full_read_tables"] = [
                {
                    "table_id": t.block_id,
                    "page": t.page,
                    "bbox": t.bbox,
                    "text": t.text,
                }
                for t in deps.layout_overlay.tables
                if t.block_id in full_tbl_set
            ]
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

    wire_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    deps.material_ledger.sync_from_wire_payload(
        payload,
        doc=deps.doc,
        layout_overlay=deps.layout_overlay,
        visual_evidence_map=deps.visual_evidence_map,
        pin_ids=[*active_findings.supporting_sentence_ids, *active_findings.limiting_sentence_ids],
    )

    prompt = (
        "Review the academic citation context below and output ONLY one valid "
        'ActionSelection JSON object (with required key "call"):\n\n'
        + wire_json
    )
    return prompt, ctx_asm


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


def _ephemeral_study_contract(model_name: str) -> StudyInputContract:
    base = load_study_input()
    return base.model_copy(
        deep=True,
        update={
            "model": ModelGatewayConfig(model_name=model_name, temperature=0.0, max_format_repair_attempts=1),
            "budget": BudgetConfig(
                max_llm_requests=500,
                max_input_tokens=4_000_000,
                max_output_tokens=500_000,
                reserved_l4_review_requests=20,
                reserved_report_synthesis_requests=0,
            ),
        },
    )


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
    """Compatibility entrypoint delegating 100% to `agent.review.investigate_edge`."""
    eff_req_limit = 1 if not allow_exploration_tools else max(1, int(request_limit))
    study_id = deps.study_id or (
        transport_recorder.study_id if transport_recorder and transport_recorder.study_id else "local_single_case"
    )
    if deps.budget_controller is None:
        deps.budget_controller = EdgeBudgetController(
            study_id=study_id,
            edge_id=deps.edge.edge_id,
            version_id=deps.doc.version_id,
            max_rounds=eff_req_limit,
            max_explorer_requests=eff_req_limit,
            max_l4_requests=l4_request_limit,
        )
    ctrl = deps.budget_controller
    if transport_recorder is not None:
        deps.transport_recorder = transport_recorder
        if transport_recorder.budget_controller is None:
            transport_recorder.budget_controller = ctrl

    active_store = deps.store or (transport_recorder.store if transport_recorder else None)
    ephem_tmp: TemporaryDirectory[str] | None = None
    try:
        if active_store is None:
            ephem_tmp = TemporaryDirectory()
            active_store = StudyStore(Path(ephem_tmp.name) / "ephemeral.sqlite3")
            active_store.init_or_load_study(study_id, _ephemeral_study_contract(model_name))

        gw_cfg = (
            deps.gateway.config
            if deps.gateway is not None
            else ModelGatewayConfig(model_name=model_name, temperature=0.0, max_format_repair_attempts=1)
        )
        rl_retries = transport_recorder.max_rate_limit_retries if transport_recorder else 2
        rl_backoff = transport_recorder.rate_limit_backoff_seconds if transport_recorder else 0.0
        extra_secrets = transport_recorder.secrets if transport_recorder else ()

        if deps.gateway is not None and explorer_client is None:
            exp_gw = deps.gateway
        else:
            if explorer_client is None:
                raise ValueError("investigate_citation requires `explorer_client` or `deps.gateway`")
            exp_gw = OpenAICompatibleGateway(
                gw_cfg,
                active_store,
                client=explorer_client,
                max_transport_retries=0,
                retry_backoff_seconds=0.0,
                max_rate_limit_retries=rl_retries,
                rate_limit_backoff_seconds=rl_backoff,
            )
        if extra_secrets:
            exp_gw._secrets = tuple(dict.fromkeys([*exp_gw._secrets, *extra_secrets]))

        enable_l4 = (verifier_client is not None) or (deps.gateway is not None and explorer_client is None)
        ver_gw: OpenAICompatibleGateway | None = None
        if verifier_client is not None:
            if verifier_client is explorer_client:
                ver_gw = exp_gw
            else:
                ver_gw = OpenAICompatibleGateway(
                    gw_cfg,
                    active_store,
                    client=verifier_client,
                    max_transport_retries=0,
                    retry_backoff_seconds=0.0,
                    max_rate_limit_retries=rl_retries,
                    rate_limit_backoff_seconds=rl_backoff,
                )
                if extra_secrets:
                    ver_gw._secrets = tuple(dict.fromkeys([*ver_gw._secrets, *extra_secrets]))

        # Build explicit contribution list + target contribution evidences for L5 publication
        eff_contribs = list(deps.contributions)
        if not eff_contribs:
            for idx, alias in enumerate(deps.target_aliases[:3], start=1):
                eff_contribs.append(
                    Contribution(
                        contribution_id=f"contrib:auto:{idx}",
                        work_id=deps.target_work.work_id,
                        name=alias,
                        aliases=list(deps.target_aliases),
                    )
                )
        target_evs = [
            Evidence(
                evidence_id=f"ev:contrib:{c.contribution_id}",
                kind="work_contribution",
                work_id=deps.target_work.work_id,
                locator=EvidenceLocator(kind="metadata_record", note=c.name),
                quote=c.name,
            )
            for c in eff_contribs
        ]

        prebound = (
            {deps.doc.version_id: deps.reference_binding}
            if deps.reference_binding is not None
            else None
        )
        pre_overlays = (
            {deps.doc.version_id: deps.layout_overlay}
            if deps.layout_overlay is not None
            else None
        )
        pdf_paths = (
            {deps.doc.version_id: deps.pdf_path}
            if deps.pdf_path is not None
            else None
        )

        outcome = await investigate_edge(
            study_id=study_id,
            edge=deps.edge,
            target_work=deps.target_work,
            citing_work=deps.citing_work,
            contributions=eff_contribs,
            target_evidences=target_evs,
            registered_docs={deps.doc.version_id: deps.doc},
            registered_versions={
                deps.doc.version_id: WorkVersion(
                    version_id=deps.doc.version_id,
                    work_id=deps.citing_work.work_id,
                )
            },
            gateway=exp_gw,
            store=active_store,
            soft_rounds=eff_req_limit,
            hard_max_rounds=eff_req_limit,
            max_explorer_requests=eff_req_limit,
            max_l4_requests=l4_request_limit,
            budget_controller=ctrl,
            short_doc_char_threshold=short_doc_char_threshold,
            max_anchor_previews_override=max_anchor_previews,
            static_equal_budget_tokens=static_equal_budget_tokens,
            allow_exploration_tools=allow_exploration_tools,
            enable_directed_gap_followup=enable_directed_gap_followup,
            enable_l3_semantic_checks=enable_l3_semantic_checks,
            enable_l4_verifier=enable_l4,
            verifier_gateway=ver_gw,
            enable_level_c_visual=deps.enable_level_c_visual,
            vision_model_name=deps.vision_model_name,
            pdf_paths_by_version=pdf_paths,
            initial_user_prompt_override=initial_prompt,
            initial_material_ledger=deps.material_ledger,
            prebound_references_by_version=prebound,
            precomputed_layout_overlays_by_version=pre_overlays,
        )

        deps.tool_executions = list(outcome.tool_executions)
        for ev in outcome.evidence:
            if ev.kind == "visual_region":
                deps.visual_evidence_map[ev.evidence_id] = ev
                if ev.locator not in deps.visual_locators:
                    deps.visual_locators.append(ev.locator)

        ver_records = [
            r
            for c in outcome.claims
            for r in c.review
            if r.layer != "L5_publication" or r.check_name == "restrict_scope_once"
        ]
        norm_stop = outcome.stop_reason
        if norm_stop in {
            "gateway_halt:budget_exhausted",
            "gateway_halt:halted_unknown_in_flight",
            "edge_explorer_budget_exhausted",
        }:
            norm_stop = "budget_exhausted"

        attempts_out = (
            list(transport_recorder.attempts)
            if (transport_recorder is not None and transport_recorder.attempts)
            else list(outcome.model_attempts)
        )
        return RuntimeInvestigationResult(
            edge_id=deps.edge.edge_id,
            version_id=deps.doc.version_id,
            proposals=list(outcome.approved_proposals),
            resolved_bundles=list(outcome.resolved_bundles),
            decisions=list(outcome.decisions),
            verification_records=ver_records,
            model_attempts=attempts_out,
            tool_executions=list(outcome.tool_executions),
            material_ledger=outcome.material_ledger or deps.material_ledger,
            abstained=(not outcome.approved_proposals),
            stop_reason=norm_stop,
        )
    finally:
        if ephem_tmp is not None:
            ephem_tmp.cleanup()
