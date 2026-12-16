"""Declarative PydanticAI Scholarly Runtime & 3-tier correlated trace ledger (`agent/runtime`).

Selected empirically in P1 (`outputs/p1_runtime_eval/p1_live_bakeoff_report.json`):
- `CitationExplorerAgent`: PydanticAI `ToolOutput` + native `@agent.tool` scholarly tools + `MaterialLedger`.
- `SemanticVerifierAgent`: PydanticAI `NativeOutput(L4FalsificationResult)` (single-shot, strict JSON schema).
- 3-tier correlated audit trace (`ModelAttemptRecord` <-> `ToolExecutionRecord` <-> `AcademicDecisionRecord`),
  with HTTP-layer transport hooks capturing every underlying request, status code, usage, and retry.
- Optional Level C selective visual verification via authorized SJTU multimodal model `qwen3.8-27b`.
"""
from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

# Disable PydanticAI startup banner & background version-check HTTP calls (critical for offline tests)
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from pydantic_ai import Agent, NativeOutput, RunContext, ToolOutput, UsageLimits
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from .context import MaterialLedger
from .reading import ParsedDocumentIndex
from .retrieval import (
    DEFAULT_TOKEN_ESTIMATOR,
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
    EvidenceLocator,
    L4FalsificationResult,
    StrictModel,
    VerificationRecord,
    Work,
    project_semantics_to_legacy_action,
)
from .verification import (
    DirectedEvidenceGap,
    L4_DEBIASED_SYSTEM_PROMPT,
    check_claim_proof_obligations,
    detect_claim_risk_signals,
    detect_directed_evidence_gap,
)


# ---------------------------------------------------------------------------
# 1. Three-Tier Correlated Trace Records
# ---------------------------------------------------------------------------


class ModelAttemptRecord(StrictModel):
    """Tier 1: Transport-level HTTP request/response & usage audit."""

    attempt_id: str
    url: str
    method: str = "POST"
    request_bytes: int = 0
    response_bytes: int = 0
    status: Literal["in_flight", "completed", "http_error", "needs_reconciliation"] = "in_flight"
    status_code: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None
    tool_calls_count: int = 0


class ToolExecutionRecord(StrictModel):
    """Tier 2: Local scholarly tool execution & returned material IDs."""

    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    returned_material_ids: list[str] = Field(default_factory=list)
    estimated_tokens: int = 0
    status: Literal["ok", "invalid_arg", "disabled", "error"] = "ok"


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


class AuditedTransportRecorder:
    """HTTP transport hook recording every `ModelAttemptRecord` (including internal framework retries)."""

    def __init__(self, prefix: str = "att") -> None:
        self.prefix = prefix
        self.attempts: list[ModelAttemptRecord] = []

    def build_httpx_client(self, timeout: float = 120.0) -> httpx.AsyncClient:
        recorder = self

        async def _on_request(request: httpx.Request) -> None:
            att = ModelAttemptRecord(
                attempt_id=f"{recorder.prefix}_{len(recorder.attempts) + 1:03d}",
                url=str(request.url),
                method=request.method,
                request_bytes=len(request.content or b""),
                status="in_flight",
            )
            recorder.attempts.append(att)

        async def _on_response(response: httpx.Response) -> None:
            body = await response.aread()
            if not recorder.attempts:
                return
            att = recorder.attempts[-1]
            att.status_code = response.status_code
            att.response_bytes = len(body)
            att.status = "completed" if response.status_code == 200 else "http_error"
            try:
                parsed = json.loads(body.decode("utf-8"))
                usage = parsed.get("usage") or {}
                att.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                att.completion_tokens = int(usage.get("completion_tokens") or 0)
                if att.prompt_tokens > 0 and att.request_bytes > 0:
                    est = max(1, int(att.request_bytes / 4))
                    DEFAULT_TOKEN_ESTIMATOR.calibrate_from_usage(est, att.prompt_tokens)
                choices = parsed.get("choices") or []
                if choices:
                    att.finish_reason = choices[0].get("finish_reason")
                    msg = choices[0].get("message") or {}
                    att.tool_calls_count = len(msg.get("tool_calls") or [])
            except Exception:
                pass

        return httpx.AsyncClient(
            timeout=timeout,
            event_hooks={"request": [_on_request], "response": [_on_response]},
        )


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
    tool_executions: list[ToolExecutionRecord] = field(default_factory=list)
    visual_locators: list[EvidenceLocator] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.material_ledger = MaterialLedger(version_id=self.doc.version_id)
        self.search_index = DocumentSearchIndex(self.doc)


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
        payload = {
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
        ctx.deps.tool_executions.append(
            ToolExecutionRecord(
                tool_call_id=f"tc_{len(ctx.deps.tool_executions) + 1:03d}",
                tool_name="inspect_outline",
                estimated_tokens=DEFAULT_TOKEN_ESTIMATOR.estimate(payload),
            )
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
        ctx.deps.tool_executions.append(
            ToolExecutionRecord(
                tool_call_id=f"tc_{len(ctx.deps.tool_executions) + 1:03d}",
                tool_name="search_document",
                arguments={"queries": queries, "section_filter": section_filter, "offset": offset},
                returned_material_ids=hit_ids,
                estimated_tokens=res.estimated_tokens,
            )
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
        ctx.deps.tool_executions.append(
            ToolExecutionRecord(
                tool_call_id=f"tc_{len(ctx.deps.tool_executions) + 1:03d}",
                tool_name="read_passages",
                arguments={"page": page, "offset": offset},
                returned_material_ids=returned_ids,
                estimated_tokens=paged["estimated_tokens"],
            )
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
        ctx.deps.tool_executions.append(
            ToolExecutionRecord(
                tool_call_id=f"tc_{len(ctx.deps.tool_executions) + 1:03d}",
                tool_name="inspect_reference",
                arguments={"query": query},
                returned_material_ids=hit_ids,
                estimated_tokens=DEFAULT_TOKEN_ESTIMATOR.estimate(hits),
            )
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
            ctx.deps.tool_executions.append(
                ToolExecutionRecord(
                    tool_call_id=f"tc_{len(ctx.deps.tool_executions) + 1:03d}",
                    tool_name="inspect_visual_region",
                    arguments={"page": page, "bbox": bbox},
                    status="disabled",
                )
            )
            return {"status": "disabled", "note": "Level C visual verification is disabled in this run."}

        png_bytes, vis_loc = render_pdf_visual_region(
            ctx.deps.pdf_path, page=page, bbox=bbox, dpi=150
        )
        ctx.deps.visual_locators.append(vis_loc)
        b64 = base64.b64encode(png_bytes).decode("ascii")
        client = AsyncOpenAI(
            api_key=ctx.deps.vision_api_key or os.environ.get("LLM_API_KEY", ""),
            base_url=ctx.deps.vision_base_url or os.environ.get("LLM_BASE_URL", ""),
            max_retries=0,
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
        ctx.deps.material_ledger.record_delivered([reg_id], pin=True)
        ctx.deps.tool_executions.append(
            ToolExecutionRecord(
                tool_call_id=f"tc_{len(ctx.deps.tool_executions) + 1:03d}",
                tool_name="inspect_visual_region",
                arguments={"page": page, "bbox": bbox},
                returned_material_ids=[reg_id],
            )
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
    enable_directed_gap_followup: bool = True,
) -> RuntimeInvestigationResult:
    """Declarative single-edge scholarly investigation using PydanticAI + Domain Harness."""
    explorer = build_citation_explorer_agent(explorer_model)
    try:
        res = await explorer.run(
            initial_prompt,
            deps=deps,
            usage_limits=UsageLimits(request_limit=request_limit),
        )
    except UsageLimitExceeded as exc:
        attempt_ids = [
            a.attempt_id for a in (transport_recorder.attempts if transport_recorder else [])
        ]
        tool_ids = [t.tool_call_id for t in deps.tool_executions]
        return RuntimeInvestigationResult(
            edge_id=deps.edge.edge_id,
            version_id=deps.doc.version_id,
            proposals=[],
            decisions=[
                AcademicDecisionRecord(
                    decision_id=f"dec:{deps.edge.edge_id}:limit_halt",
                    edge_id=deps.edge.edge_id,
                    version_id=deps.doc.version_id,
                    verdict="ABSTAIN",
                    reason=f"Explorer reached request_limit ({request_limit}): {exc}",
                    attempt_ids=attempt_ids,
                    tool_call_ids=tool_ids,
                )
            ],
            verification_records=[],
            model_attempts=list(transport_recorder.attempts) if transport_recorder else [],
            tool_executions=list(deps.tool_executions),
            material_ledger=deps.material_ledger,
            abstained=True,
            stop_reason="usage_limit_exceeded",
        )
    drafts = res.output.proposals
    ver_records: list[VerificationRecord] = []
    decisions: list[AcademicDecisionRecord] = []
    final_proposals: list[CandidateClaimProposal] = []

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

    attempt_ids = [a.attempt_id for a in (transport_recorder.attempts if transport_recorder else [])]
    tool_ids = [t.tool_call_id for t in deps.tool_executions]

    # Check anti-confirmation-bias directed gap (at most 1 follow-up turn)
    if enable_directed_gap_followup and drafts:
        first_prop = _draft_to_proposal(drafts[0])
        dir_gap = detect_directed_evidence_gap(
            first_prop,
            doc=deps.doc,
            observed_material_ids=deps.material_ledger.observed_material_ids,
            target_aliases=deps.target_aliases,
        )
        if dir_gap is not None:
            decisions.append(
                AcademicDecisionRecord(
                    decision_id=f"dec:{deps.edge.edge_id}:gap_1",
                    edge_id=deps.edge.edge_id,
                    version_id=deps.doc.version_id,
                    verdict="NEEDS_EVIDENCE",
                    reason=dir_gap.gap,
                    directed_gap=dir_gap,
                    attempt_ids=list(attempt_ids),
                    tool_call_ids=list(tool_ids),
                )
            )
            followup_prompt = (
                f"Directed Evidence Gap: {dir_gap.gap}\n"
                f"Candidate already-observed material IDs: {dir_gap.candidate_material_ids}\n"
                f"Allowed outcomes: {dir_gap.allowed_outcomes}. Re-examine and call `submit_findings`."
            )
            res = await explorer.run(
                followup_prompt,
                deps=deps,
                message_history=res.all_messages(),
                usage_limits=UsageLimits(request_limit=max(2, request_limit - 1)),
            )
            drafts = res.output.proposals
            attempt_ids = [a.attempt_id for a in (transport_recorder.attempts if transport_recorder else [])]
            tool_ids = [t.tool_call_id for t in deps.tool_executions]

    smap = deps.doc.sentence_map()
    for idx, d in enumerate(drafts, start=1):
        prop = _draft_to_proposal(d)
        # Submit-visibility closure: reload any observed-but-evicted sentence verbatim before verification
        evicted = deps.material_ledger.evicted_cited_ids(prop.sentence_ids)
        if evicted:
            deps.material_ledger.record_delivered(evicted, pin=True)

        ev_kinds = ["body"] if any(sid in smap for sid in prop.sentence_ids) else []
        if prop.reference_entry_ids:
            ev_kinds.append("reference_entry")
        ok_ob, missing_ob = check_claim_proof_obligations(
            prop, evidence_kinds_present=ev_kinds
        )
        risks = detect_claim_risk_signals(prop)

        if not ok_ob:
            decisions.append(
                AcademicDecisionRecord(
                    decision_id=f"dec:{deps.edge.edge_id}:p{idx}",
                    edge_id=deps.edge.edge_id,
                    version_id=deps.doc.version_id,
                    verdict="REJECT",
                    reason=f"Proof obligation failed: {missing_ob}",
                    risk_flags=risks,
                    missing_obligations=missing_ob,
                    attempt_ids=list(attempt_ids),
                    tool_call_ids=list(tool_ids),
                )
            )
            continue

        # Tier-3 Independent Debiased Semantic Verification (when verifier_model is configured)
        verdict_final: Literal["PASS", "REJECT", "ABSTAIN"] = "PASS"
        ver_reason = "Passed deterministic proof obligations"
        if verifier_model is not None and (
            prop.action in {"adopt", "extend", "reuse_resource", "evaluate", "critique", "compare"}
            or bool(risks)
        ):
            verifier = build_semantic_verifier_agent(verifier_model)
            raw_sents = [
                {"sentence_id": sid, "page": smap[sid].page, "text": smap[sid].text}
                for sid in prop.sentence_ids
                if sid in smap
            ]
            v_payload = json.dumps(
                {
                    "proposition": {
                        "action": prop.action,
                        "object": prop.object,
                        "scope": prop.scope,
                        "sentiment": prop.sentiment,
                        "neutral_statement": prop.text,
                        "semantics": prop.semantics.model_dump() if prop.semantics else None,
                    },
                    "numbered_sentences": raw_sents,
                    "risk_flags": risks,
                },
                ensure_ascii=False,
            )
            v_res = await verifier.run(v_payload, usage_limits=UsageLimits(request_limit=2))
            l4 = v_res.output
            ver_records.append(
                VerificationRecord(
                    target_object_id=f"{deps.edge.edge_id}:p{idx}",
                    layer="L4_semantic",
                    check_name="pydantic_ai_debiased_verifier",
                    verdict=l4.verdict,
                    reason=l4.reason,
                    counterexample=l4.counterexample,
                )
            )
            if l4.verdict != "SUPPORTED":
                verdict_final = "REJECT" if l4.verdict == "CONTRADICTED" else "ABSTAIN"
                ver_reason = f"L4={l4.verdict}: {l4.reason}"

        decisions.append(
            AcademicDecisionRecord(
                decision_id=f"dec:{deps.edge.edge_id}:p{idx}",
                edge_id=deps.edge.edge_id,
                version_id=deps.doc.version_id,
                verdict=verdict_final,
                reason=ver_reason,
                risk_flags=risks,
                attempt_ids=list(attempt_ids),
                tool_call_ids=list(tool_ids),
            )
        )
        if verdict_final == "PASS":
            final_proposals.append(prop)

    return RuntimeInvestigationResult(
        edge_id=deps.edge.edge_id,
        version_id=deps.doc.version_id,
        proposals=final_proposals,
        decisions=decisions,
        verification_records=ver_records,
        model_attempts=list(transport_recorder.attempts) if transport_recorder else [],
        tool_executions=list(deps.tool_executions),
        material_ledger=deps.material_ledger,
        abstained=res.output.abstained or (not final_proposals),
        stop_reason=res.output.stop_reason or ("published_proposals" if final_proposals else "abstained_or_rejected"),
    )
