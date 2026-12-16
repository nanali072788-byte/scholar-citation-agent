"""Modular single-edge investigation orchestrator, honor verification, and step execution (`agent/review`).

Decomposed single-edge pipeline (T4.1, T4.2, T4.3, T4.4, T4.5):
- `prepare_edge`: initializes per-version isolated state (`VersionWorkspaceRegistry`), handles
  missing readable fulltext deterministically, prepares `ReadingTaskSpec`, and binds references.
- `build_context` (`agent.context`): token-budget-aware context assembly tracking exact delivered
  sentence, caption, and reference IDs per version.
- `explore_edge`: bounded exploration loop invoking `gateway.invoke_json` and routing actions.
- `execute_action` (`step_reading_action` / `step`): executes `inspect_outline`, `search_document`
  (including dynamic in-document alias discovery), `read_passages`, `inspect_reference`,
  `request_version` (strictly switching isolated workspaces), `verify_person`, and `abstain`.
- `resolve_evidence_gaps`: isolates `NEEDS_EVIDENCE` items for targeted follow-up without
  discarding sibling passing proposals, and converts exhausted gaps to non-published abstentions.
- `verify_proposals`: runs per-proposal L4 debiased semantic falsification and single-shot
  `RESTRICT_SCOPE` (`agent.verification`), materializing both passing and failed claims with full
  L2/L3/L4 `VerificationRecord` audit trails.
- `finalize_edge`: runs isolated `PersonAttribution` byline/honor verification and offline L5
  deterministic publication (`agent.publication.evaluate`).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Literal, Sequence
import unicodedata

from pydantic import Field, PrivateAttr, model_validator

from backend.storage import CACHE, ROOT as REPO_ROOT

from .biblio import (
    ReadingFindingsState,
    ReferenceReverseVerificationReport,
    TargetReferenceBinding,
    VersionWorkspaceRegistry,
    diagnose_and_recover_reference_binding,
    text_mentions_any_alias,
)
from .context import (
    ContextAssembly,
    MaterialLedger,
    ReadingContextBudget,
    ReadingTaskSpec,
    assemble_context,
    build_context,
    find_explicit_anchor_sentences,
)
from .gateway import OpenAICompatibleGateway
from .publication import (
    PublicationPolicy,
    PublicationResult,
    derive_atomic_report_items,
    evaluate,
)
from .reading import (
    ParsedDocumentIndex,
    bind_target_references,
    locate_exact_quote,
    read,
)
from .retrieval import (
    DEFAULT_TOKEN_ESTIMATOR,
    LevelBLayoutOverlay,
    extract_level_b_layout_overlay,
    get_pymupdf_renderer_metadata,
    render_pdf_visual_region,
)
from .schemas import (
    AbstainAction,
    ActionSelection,
    CandidateClaimProposal,
    CitationEdge,
    Claim,
    Contribution,
    Evidence,
    EvidenceLocator,
    InspectOutlineAction,
    InspectReferenceAction,
    InspectVisualRegionAction,
    PersonAttribution,
    ReadPassagesAction,
    ReportItem,
    RequestVersionAction,
    SearchDocumentAction,
    StrictModel,
    SubmitAction,
    VerifyPersonAction,
    Work,
    WorkVersion,
)
from .store import EdgeBudgetController, RequestRole, StudyStore
from .verification import (
    AdjudicatedProposal,
    DirectedEvidenceGap,
    L4_DEBIASED_SYSTEM_PROMPT,
    ProposalAdjudicationVerdict,
    ResolvedEvidenceBundle,
    adjudicate_submitted_proposals,
    deduplicate_adjudicated_proposals,
    format_neutral_target_markers,
    materialize_non_published_claim,
    merge_claims_with_alternative_dnf_support_sets,
    run_l4_semantic_verification,
    verify_and_materialize_approved_proposal,
)

# Backwards-compatible alias
run_l4_falsification = run_l4_semantic_verification


# ---------------------------------------------------------------------------
# 1. Authoritative Honor Source Registry (Auditable, Non-Exhaustive)
# ---------------------------------------------------------------------------


class AuthoritativeHonorRecord(StrictModel):
    person_id: str
    canonical_name: str
    name_aliases: list[str] = Field(default_factory=list)
    affiliation_keywords: list[str] = Field(default_factory=list)
    honor: str
    awarded_at: str | None = None
    source_url: str
    source_locator: str
    checked_at: str = "2026-12-15"


def _strip_latex_accents_and_diacritics(text: str) -> str:
    collapsed = re.sub(
        r"\s*[\u00a8\u00b4\u02c6\u02c7\u00b8\u02dc]\s*(?=[A-Za-z])", "", text
    )
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKD", collapsed)
        if not unicodedata.combining(ch)
    )


def _normalize_person_lookup_name(name: str) -> str:
    folded = _strip_latex_accents_and_diacritics(name)
    cleaned = re.sub(r"[\u2010-\u2015\u2212.\-]+", " ", folded.lower())
    return " ".join(cleaned.split())


class HonorAuditRegistry(StrictModel):
    """Auditable honor roster entries with explicit check dates and affiliation disambiguation."""

    checked_catalogs: list[dict[str, str]] = Field(default_factory=list)
    records: list[AuthoritativeHonorRecord] = Field(default_factory=list)

    def lookup_candidates(
        self, author_name: str
    ) -> list[AuthoritativeHonorRecord]:
        norm = _normalize_person_lookup_name(author_name)
        if not norm:
            return []
        q_tokens = norm.split()
        out: list[AuthoritativeHonorRecord] = []
        for rec in self.records:
            names = [rec.canonical_name, *rec.name_aliases]
            norm_names = [
                _normalize_person_lookup_name(n) for n in names if n.strip()
            ]
            if norm in norm_names:
                out.append(rec)
                continue
            if (
                len(q_tokens) >= 2
                and len(q_tokens[0]) >= 3
                and len(q_tokens[-1]) >= 3
            ):
                if any(
                    len(nn.split()) >= 2
                    and nn.split()[0] == q_tokens[0]
                    and nn.split()[-1] == q_tokens[-1]
                    for nn in norm_names
                ):
                    out.append(rec)
        return out


DEFAULT_HONOR_REGISTRY_PATH = REPO_ROOT / "agent" / "config" / "honor_registry.json"


def load_honor_registry(
    registry_path: Path | str | None = None,
) -> HonorAuditRegistry:
    if registry_path is None:
        resolved = DEFAULT_HONOR_REGISTRY_PATH
    else:
        cand = Path(registry_path)
        resolved = cand if cand.is_absolute() else (REPO_ROOT / cand)
    if resolved.is_file():
        return HonorAuditRegistry.model_validate_json(
            resolved.read_text(encoding="utf-8")
        )
    return HonorAuditRegistry()


DEFAULT_HONOR_REGISTRY = load_honor_registry()


# ---------------------------------------------------------------------------
# 2. Explorer Prompt
# ---------------------------------------------------------------------------

EXPLORER_SYSTEM_PROMPT = """You are an academic citation verification agent examining how ONE citing paper version references a target work.
You MUST output ONLY a single valid JSON object matching the `ActionSelection` schema:
{
  "call": <one of the 8 action objects discriminated by "action">,
  "observed_ids": ["list ONLY the key anchor/relevant sentence_id, caption_id, or entry_id values you relied on (at most 12 IDs; NEVER dump all sentence IDs of a full document!)"],
  "gap": "what specific evidence or ambiguity remains unresolved (empty string if submitting complete findings)",
  "reason": "concise evidence-grounded rationale for choosing this next action"
}

Allowed `call` shapes:
1. {"action": "inspect_outline", "version_id": "<version_id>"}
2. {"action": "search_document", "version_id": "<version_id>", "queries": ["term1", "term2"]}
3. {"action": "read_passages", "version_id": "<version_id>", "passage_ids": ["S_p1_002"], "pages": [], "include_adjacent": true}
4. {"action": "inspect_reference", "version_id": "<version_id>", "markers": ["[8]", "Ren et al., 2018b"]}
5. {"action": "request_version", "version_id": "<other_registered_version_id>"}
6. {"action": "verify_person", "person_name": "<Author Name>", "version_id": "<version_id>"}
7. {"action": "submit", "version_id": "<version_id>", "proposals": [
     {
       "contribution_id": "<contribution_id or null>",
       "subject": "<specific system, section, figure, or survey discussion in citing paper>",
       "text": "<concise Simplified Chinese (简体中文) factual summary strictly within what the selected sentences prove>",
       "sentence_ids": ["S_p43_011"],
       "reference_entry_ids": ["REF_p87_261"],
       "limiting_sentence_ids": [],
       "semantics": {
         "object": "<concrete target method/formula/model/weights/dataset/contribution, e.g. 'F5-TTS duration formula' or 'F5-TTS generated speech'>",
         "operation": "use | adapt | extend | compare | inspired_by | discuss | mention",
         "purpose": "proposed_system_backbone | module_or_inference | experimental_baseline | dataset_generation | resource_or_weights_reuse | evaluation_protocol | conceptual_or_methodological_inspiration | literature_context | other",
         "modification": "none | config_or_hyperparam | partial_component | structural_or_architectural | unknown | not_applicable",
         "evaluation": null,
         "scope": "<exact conditions, baseline setup, modifications, joint-citation scope, or metric scope>",
         "evidence_ids": ["S_p43_011"],
         "limiting_evidence_ids": []
       },
       "explanation": "<brief grounding note>"
     }
   ]}
   (Note on `semantics.evaluation`: leave `null` unless the raw text contains an explicit evaluative judgment; when evaluative, provide `{"polarity": "positive | negative | mixed", "target": "target_work | joint_cited_works | citing_own_system | general_paradigm | other", "basis": "<verbatim basis>"}`. Legacy compatibility fields `action`, `sentiment`, `sentiment_target` are derived deterministically from `semantics` — do NOT fill conflicting values!)
8. {"action": "abstain", "unresolved_gap": "<specific reason why evidence is insufficient>"}
9. {"action": "inspect_visual_region", "version_id": "<version_id>", "page": 4, "bbox": [x0, y0, x1, y1], "question": "<specific visual relationship question>"} (ONLY when `level_c_visual_enabled` is true in context and a figure/table diagram region requires visual inspection!)

STRICT ACADEMIC & DELIVERY-MODE RULES:
- Cite ONLY `version_id`, `sentence_id`, `paragraph_id`, `caption_id`, `VIS_...`, and `entry_id` values actually delivered in your current context. NEVER guess or invent IDs, URLs, or file paths.
- When `budget.remaining_rounds <= 1`, you are on your FINAL turn: do NOT call further exploration tools; output `submit` (with strictly observed evidence) or `abstain`.
- DELIVERY-MODE ROUTING:
  * When `delivery_mode == "full_short_document"`: ALL body sentences (`full_sentences`), `captions`, `references`, and `explicit_anchor_sentence_ids` are ALREADY provided in full. Read `full_sentences` directly around `explicit_anchor_sentence_ids` and target-exclusive `aliases`, then call `submit` (or `abstain`) immediately in round 1.
  * When `delivery_mode == "structured_long_document"`: Only the outline, captions, and anchor previews are initially shown. If you see a grouped intro citation, `unread_explicit_anchor_ids`, or promising method/experiment/appendix sections, call `search_document` or `read_passages` before concluding!
- TARGET ANCHOR GROUNDING & GENERIC MECHANISM DISTINCTION:
  * Every submitted proposal's `sentence_ids` MUST cite the target's bound reference marker (from `reference_binding.matched_ref_numbers` / `matched_author_year_keys`) OR explicitly mention the target's exclusive `name` / `aliases` (or be immediately adjacent within the same paragraph via clear coreference).
  * NEVER treat `generic_mechanisms` (e.g. `DiT`, `Diffusion Transformer`, `Flow Matching`, `ConvNeXt`, `POMDP`, `GNN`, `Transformer`) as proof of adopting/extending the target paper!
- ORTHOGONAL SEMANTICS BOUNDARIES (`semantics.operation`, `semantics.purpose`, `semantics.modification`, `semantics.evaluation`):
  * INSPIRATION vs ADOPTION vs EXTENSION: Phrases such as `"inspired by"`, `"motivated by"`, `"based on"`, or `"following"` — especially in grouped citations like `"inspired by recent models [26, 27], we design..."` — without concrete target-specific execution or direct architectural inheritance MUST use `operation: "inspired_by"` and `purpose: "conceptual_or_methodological_inspiration"` (with `evaluation: null`), NEVER `use`, `adapt`, or `extend`, and NEVER attribute a mechanism newly designed by the citing paper to the target work!
  * DIRECT EXTENSION (`operation: "extend"`): Requires identifying the target work's specific contribution, proving direct structural/algorithmic inheritance from the target work (not a sibling citation), and stating the citing paper's new contribution built directly atop it.
  * OPERATIONAL USE / ADAPTATION WITH EXPERIMENTAL PURPOSE (`operation: "use" | "adapt"`): Operational adoption and experimental purpose CAN hold simultaneously! When a citing paper actually executes the target as a base module inside its pipeline (e.g. `"we use LGESQL as the base translation model"` in `LGESQL + MetaSQL`) or implements/modifies the target into an adapted benchmark baseline (`operation: "adapt"`, `purpose: "experimental_baseline"`, `modification: "structural_or_architectural"`), encode its actual `operation`, `purpose`, and `modification` accurately (include modification sentences in `sentence_ids` or `limiting_sentence_ids`). By contrast, merely reporting/comparing leaderboard or table scores without executing/modifying the target as part of the system uses `operation: "compare"`, `purpose: "experimental_baseline"`.
  * RESOURCE / PROTOCOL REUSE: Reusing a dataset, weights, evaluation protocol, or generated synthetic samples without adopting the algorithm/architecture uses `operation: "use"` with `purpose: "dataset_generation" | "resource_or_weights_reuse" | "evaluation_protocol"`.
  * PARENTHETICAL EXAMPLES ARE NOT ADOPTION: Listing interchangeable tools (e.g. `"(e.g., F5-TTS [20], MeloTTS [154])"`) without actual deployment is `operation: "mention"` or `"discuss"`, NEVER `"use"`.
  * JOINT GROUP EVALUATION vs TARGET-EXCLUSIVE EVALUATION: Grouped citations without differentiating the target NEVER support individual `use`, `adapt`, `extend`, or `evaluation.target: "target_work"`. If raw text explicitly attributes a shared property or praise to every co-cited method (e.g. `"E2-TTS [26] and F5-TTS [27] remove the need for phoneme alignment..."`), set `evaluation.target: "joint_cited_works"` (or `evaluation: null` for factual description) and state the joint group in `scope`. Reporting higher/lower benchmark numbers alone is `evaluation: null` (`critique`/`negative` requires an explicit judgment of an actual methodological limitation of the target work).
- A single citing paper can have MULTIPLE genuinely distinct uses (e.g. both executing target as base model AND comparing against standalone target scores); submit ONE proposal per distinct `(operation, purpose)` role, and NEVER submit duplicate reworded proposals for the same passage and role!
- Never expand Chinese `text` beyond what `semantics` and the selected raw sentences strictly prove.
- Proposal `text` MUST always be written in Simplified Chinese (简体中文).
"""


# ---------------------------------------------------------------------------
# 3. Edge Review State & Investigation Context
# ---------------------------------------------------------------------------


class ModelAttemptRecord(StrictModel):
    """Tier 1: Transport/gateway LLM attempt record correlated to `llm_requests`."""

    attempt_id: str
    request_key: str | None = None
    role: RequestRole = "explorer"
    url: str = ""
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


class EdgeReviewState(StrictModel):
    study_id: str
    edge: CitationEdge
    active_version_id: str | None = None
    phase: Literal["PREPARE", "EXPLORE", "VERIFY", "FINALIZE", "DONE"] = "PREPARE"
    round_index: int = 0
    soft_rounds: int = 3
    hard_max_rounds: int = 6
    findings: ReadingFindingsState = Field(default_factory=ReadingFindingsState)
    version_workspaces: VersionWorkspaceRegistry = Field(
        default_factory=VersionWorkspaceRegistry
    )
    material_epoch_by_version: dict[str, int] = Field(default_factory=dict)
    failed_fingerprints_by_version_epoch: dict[
        str, dict[str, ProposalAdjudicationVerdict]
    ] = Field(default_factory=dict)
    banked_approved_by_version: dict[str, list[AdjudicatedProposal]] = Field(
        default_factory=dict
    )
    terminal_failed_by_version: dict[str, list[AdjudicatedProposal]] = Field(
        default_factory=dict
    )
    pending_needs_evidence_by_version: dict[str, list[AdjudicatedProposal]] = Field(
        default_factory=dict
    )
    version_date_ev_by_version: dict[str, str] = Field(default_factory=dict)
    material_ledgers_by_version: dict[str, MaterialLedger] = Field(default_factory=dict)
    visual_evidence_by_version: dict[str, dict[str, Evidence]] = Field(default_factory=dict)
    layout_overlays_by_version: dict[str, LevelBLayoutOverlay] = Field(default_factory=dict)
    tool_seq: int = 0
    round_tool_call_ids: list[str] = Field(default_factory=list)
    action_history_signatures: list[str] = Field(default_factory=list)
    requested_person_checks: list[str] = Field(default_factory=list)
    pending_proposals: list[CandidateClaimProposal] = Field(default_factory=list)
    submit_request_keys_by_version: dict[str, list[str]] = Field(default_factory=dict)
    decisions: list[AcademicDecisionRecord] = Field(default_factory=list)
    approved_proposals_out: list[CandidateClaimProposal] = Field(default_factory=list)
    resolved_bundles_out: list[ResolvedEvidenceBundle] = Field(default_factory=list)
    evidence_pool: dict[str, Evidence] = Field(default_factory=dict)
    candidate_claims: list[Claim] = Field(default_factory=list)
    candidate_attributions: list[PersonAttribution] = Field(default_factory=list)
    candidate_report_items: list[ReportItem] = Field(default_factory=list)
    l3_retry_used: bool = False
    pending_followup_active: bool = False
    l4_scope_restrict_used: bool = False
    l4_followup_used: bool = False
    verified_claim_fingerprints_by_version: dict[str, list[str]] = Field(default_factory=dict)
    stop_reason: str | None = None
    _budget_controller: EdgeBudgetController | None = PrivateAttr(default=None)

    def bind_budget_controller(self, ctrl: EdgeBudgetController) -> EdgeBudgetController:
        self._budget_controller = ctrl
        return ctrl

    def get_budget_controller(self) -> EdgeBudgetController:
        if self._budget_controller is None:
            self._budget_controller = EdgeBudgetController(
                study_id=self.study_id,
                edge_id=self.edge.edge_id,
                version_id=self.active_version_id or "none",
                max_rounds=self.hard_max_rounds,
                max_explorer_requests=max(1, self.hard_max_rounds + 1),
                max_l4_requests=8,
            )
        return self._budget_controller

    @model_validator(mode="after")
    def _sync_initial_version_workspace(self) -> "EdgeReviewState":
        if self.active_version_id:
            if self.active_version_id not in self.version_workspaces.workspaces:
                self.findings.version_id = self.active_version_id
                self.version_workspaces.workspaces[self.active_version_id] = (
                    self.findings
                )
            else:
                self.findings = self.version_workspaces.workspaces[
                    self.active_version_id
                ]
            self.material_epoch_by_version.setdefault(self.active_version_id, 0)
            self.material_ledgers_by_version.setdefault(
                self.active_version_id, MaterialLedger(version_id=self.active_version_id)
            )
        return self

    def get_active_ledger(self) -> MaterialLedger:
        vid = self.active_version_id or "none"
        if vid not in self.material_ledgers_by_version:
            self.material_ledgers_by_version[vid] = MaterialLedger(version_id=vid)
        return self.material_ledgers_by_version[vid]

    def switch_active_version(self, new_version_id: str) -> ReadingFindingsState:
        """Switch `active_version_id` and swap `self.findings` to an isolated workspace."""
        if self.active_version_id:
            self.findings.version_id = self.active_version_id
            self.version_workspaces.workspaces[self.active_version_id] = (
                self.findings
            )
        self.active_version_id = new_version_id
        self.findings = self.version_workspaces.get_or_create(new_version_id)
        self.material_epoch_by_version.setdefault(new_version_id, 0)
        self.material_ledgers_by_version.setdefault(
            new_version_id, MaterialLedger(version_id=new_version_id)
        )
        if self._budget_controller is not None:
            self._budget_controller.switch_version(new_version_id)
        return self.findings

    def current_epoch_key(self) -> str:
        vid = self.active_version_id or "none"
        ep = self.material_epoch_by_version.get(vid, 0)
        return f"{vid}@e{ep}"

    def bump_material_epoch(self) -> None:
        if self.active_version_id:
            cur = self.material_epoch_by_version.get(self.active_version_id, 0)
            self.material_epoch_by_version[self.active_version_id] = cur + 1


class EdgeIdentityAuditSummary(StrictModel):
    """Candidate-byline-driven authoritative honor & identity audit record for one edge (T5)."""

    total_byline_author_slots: int = 0
    checked_non_target_author_slots: int = 0
    candidate_matched_count: int = 0
    pdf_byline_located_count: int = 0
    verified_identity_count: int = 0
    verified_honor_count: int = 0
    homonym_or_affiliation_ambiguities: list[dict[str, Any]] = Field(
        default_factory=list
    )
    verified_sources_and_dates: list[dict[str, Any]] = Field(
        default_factory=list
    )
    uncovered_scope_notes: list[str] = Field(default_factory=list)


class EdgeInvestigationOutcome(StrictModel):
    edge: CitationEdge
    evidence: list[Evidence]
    claims: list[Claim]
    attributions: list[PersonAttribution]
    report_items: list[ReportItem]
    publication: PublicationResult
    rounds_executed: int
    stop_reason: str
    identity_audit: EdgeIdentityAuditSummary = Field(
        default_factory=EdgeIdentityAuditSummary
    )
    decisions: list[AcademicDecisionRecord] = Field(default_factory=list)
    tool_executions: list[ToolExecutionRecord] = Field(default_factory=list)
    model_attempts: list[ModelAttemptRecord] = Field(default_factory=list)
    approved_proposals: list[CandidateClaimProposal] = Field(default_factory=list)
    resolved_bundles: list[ResolvedEvidenceBundle] = Field(default_factory=list)
    material_ledger: MaterialLedger | None = None
    budget_summary: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 4. Action Validator & `execute_action` (`step_reading_action`)
# ---------------------------------------------------------------------------


def _build_action_id_validator(
    registered_docs: dict[str, ParsedDocumentIndex],
    active_version_id: str,
    *,
    allow_exploration_tools: bool = True,
    enable_level_c_visual: bool = False,
    layout_overlay: LevelBLayoutOverlay | None = None,
    visual_evidence_map: dict[str, Evidence] | None = None,
):
    doc = registered_docs[active_version_id]
    valid_sids = {s.sentence_id for s in doc.sentences}
    valid_pids = {p.paragraph_id for p in doc.paragraphs}
    valid_cids = {c.caption_id for c in doc.captions}
    valid_fids = {f.footnote_id for f in doc.footnotes}
    valid_tids = {t.block_id for t in (layout_overlay.tables if layout_overlay else [])}
    valid_vids = set((visual_evidence_map or {}).keys())
    valid_rids = {r.entry_id for r in doc.references}
    valid_claim_mids = valid_sids | valid_cids | valid_fids | valid_tids | valid_vids
    all_passage_ids = valid_sids | valid_pids | valid_cids | valid_tids | valid_fids
    max_page = len(doc.pages)

    def _validate(selection: ActionSelection) -> str | None:
        call = selection.call
        if not allow_exploration_tools and not isinstance(
            call, (SubmitAction, AbstainAction)
        ):
            return (
                f"Action {call.action!r} is disabled in static fixed-window mode; "
                "you must output either 'submit' or 'abstain' from the provided window."
            )
        if isinstance(call, InspectVisualRegionAction) and not enable_level_c_visual:
            return "Action 'inspect_visual_region' is disabled when Level C visual verification is off."
        if isinstance(
            call,
            (
                InspectOutlineAction,
                SearchDocumentAction,
                ReadPassagesAction,
                InspectReferenceAction,
                InspectVisualRegionAction,
                SubmitAction,
            ),
        ):
            if call.version_id != active_version_id:
                return (
                    f"Action version_id {call.version_id!r} != active version {active_version_id!r}. "
                    "Use request_version first if switching to another registered version."
                )
        if isinstance(call, InspectVisualRegionAction):
            if not (1 <= call.page <= max_page):
                return f"Out-of-range visual page {call.page} (1..{max_page})"
            if len(call.bbox) != 4 or call.bbox[2] <= call.bbox[0] or call.bbox[3] <= call.bbox[1]:
                return f"Invalid visual bbox {call.bbox}: require [x0, y0, x1, y1] with x1>x0 and y1>y0"
        if isinstance(call, RequestVersionAction):
            if call.version_id not in registered_docs:
                return (
                    f"Unregistered version_id {call.version_id!r}. "
                    f"Registered versions: {sorted(registered_docs.keys())}"
                )
        if isinstance(call, SearchDocumentAction):
            for q in call.queries:
                if "://" in q or q.startswith(("/", "..")):
                    return f"URLs and filesystem paths are forbidden in search queries: {q!r}"
        if isinstance(call, ReadPassagesAction):
            bad_p = [pid for pid in call.passage_ids if pid not in all_passage_ids]
            if bad_p:
                return f"Unknown/forged passage_ids: {bad_p}"
            bad_pg = [pg for pg in call.pages if not (1 <= pg <= max_page)]
            if bad_pg:
                return f"Out-of-range page numbers (1..{max_page}): {bad_pg}"
            if not call.passage_ids and not call.pages:
                return "read_passages requires non-empty passage_ids or pages"
        # Note: Individual proposal material/reference IDs inside `SubmitAction` are adjudicated
        # per-proposal at L2 (`resolve_proposal_evidence_bundle`) so a forged/typo ID in one
        # proposal is deterministically REJECTED with an L2 audit trail without discarding valid
        # sibling proposals in the same `SubmitAction` batch.
        return None

    return _validate


def execute_action(
    state: EdgeReviewState,
    selection: ActionSelection,
    registered_docs: dict[str, ParsedDocumentIndex],
    *,
    task: ReadingTaskSpec | None = None,
) -> tuple[str, list[str]]:
    """Execute one local non-submit action on `state`, returning `(judgment_delta, new_ids)`."""
    call = selection.call
    if isinstance(call, RequestVersionAction):
        prev = state.active_version_id
        state.switch_active_version(call.version_id)
        state.bump_material_epoch()
        doc = registered_docs[call.version_id]
        state.findings.latest_action_result = {
            "action": "request_version",
            "switched_from": prev,
            "active_version_id": call.version_id,
            "page_count": len(doc.pages),
        }
        return f"switched_version:{prev}->{call.version_id}", [call.version_id]

    if isinstance(call, VerifyPersonAction):
        if call.person_name not in state.requested_person_checks:
            state.requested_person_checks.append(call.person_name)
        state.findings.latest_action_result = {
            "action": "verify_person",
            "status": "queued_isolated_person_check",
            "person_name": call.person_name,
            "note": (
                "Author honor verification runs in an isolated context at case finalization "
                "so prestige never biases content reading."
            ),
        }
        return f"queued_person_verification:{call.person_name}", []

    if isinstance(call, AbstainAction):
        state.stop_reason = f"model_abstain:{call.unresolved_gap}"
        state.phase = (
            "VERIFY"
            if any(state.banked_approved_by_version.values())
            or any(state.terminal_failed_by_version.values())
            or any(state.pending_needs_evidence_by_version.values())
            else "FINALIZE"
        )
        return f"abstained:{call.unresolved_gap}", []

    assert state.active_version_id is not None
    doc = registered_docs[state.active_version_id]
    assert isinstance(
        call,
        (
            InspectOutlineAction,
            SearchDocumentAction,
            ReadPassagesAction,
            InspectReferenceAction,
        ),
    )
    res = read(call, doc)
    res_dump = res.model_dump()

    # Support full reading of Level B tables (`LVB_TBL_...`) via `read_passages` (F5.2)
    active_overlay = state.layout_overlays_by_version.get(state.active_version_id)
    tmap = (
        {t.block_id: t for t in active_overlay.tables}
        if active_overlay is not None
        else {}
    )
    read_tables_full: list[dict[str, Any]] = []
    if isinstance(call, ReadPassagesAction) and tmap:
        for pid in call.passage_ids:
            if pid in tmap:
                t_obj = tmap[pid]
                read_tables_full.append(
                    {
                        "table_id": t_obj.block_id,
                        "page": t_obj.page,
                        "bbox": t_obj.bbox,
                        "text": t_obj.text,
                    }
                )
                if pid not in state.findings.read_table_ids:
                    state.findings.read_table_ids.append(pid)
        if read_tables_full:
            pl_dict = dict(res_dump.get("payload") or {})
            rem_unknown = [
                u for u in (pl_dict.get("unknown_ids") or []) if u not in tmap
            ]
            pl_dict["unknown_ids"] = rem_unknown
            pl_dict["tables"] = read_tables_full
            res_dump["payload"] = pl_dict
            res_dump["status"] = "ok"
            obs_list = list(res_dump.get("observed_ids") or [])
            for t_d in read_tables_full:
                if t_d["table_id"] not in obs_list:
                    obs_list.append(t_d["table_id"])
            res_dump["observed_ids"] = obs_list

    state.findings.latest_action_result = res_dump

    new_ids: list[str] = []
    valid_sids = {s.sentence_id for s in doc.sentences}
    valid_cids = {c.caption_id for c in doc.captions}
    valid_rids = {r.entry_id for r in doc.references}

    sids_added: list[str] = []
    cids_added: list[str] = []
    rids_added: list[str] = []

    for oid in res_dump.get("observed_ids") or []:
        if oid in valid_sids:
            sids_added.append(oid)
            if oid not in state.findings.read_sentence_ids:
                state.findings.read_sentence_ids.append(oid)
                new_ids.append(oid)
            elif oid not in state.findings.delivered_sentence_ids:
                new_ids.append(oid)
        elif oid in valid_cids:
            cids_added.append(oid)
            if oid not in state.findings.delivered_caption_ids:
                new_ids.append(oid)
        elif oid in valid_rids:
            rids_added.append(oid)
            if oid not in state.findings.delivered_reference_ids:
                new_ids.append(oid)
        else:
            new_ids.append(oid)

    state.findings.record_delivered_ids(
        sentence_ids=sids_added,
        caption_ids=cids_added,
        reference_ids=rids_added,
    )

    # Dynamic alias discovery: if `search_document` queried a specific term that appears inside a
    # sentence directly citing the bound target, register it in `task.discovered_aliases`!
    if isinstance(call, SearchDocumentAction) and task is not None and state.findings.binding:
        b_nums = set(state.findings.binding.matched_ref_numbers)
        b_ays = set(state.findings.binding.matched_author_year_keys)
        smap = doc.sentence_map()
        for raw_q in call.queries:
            q_clean = raw_q.strip()
            if (
                4 <= len(q_clean) <= 36
                and q_clean not in task.discovered_aliases
                and any(ch.isupper() or ch.isdigit() or "-" in q_clean for ch in q_clean)
            ):
                for sid in sids_added:
                    s_obj = smap.get(sid)
                    if s_obj is None or q_clean.lower() not in s_obj.text.lower():
                        continue
                    cites_bound = any(
                        (m.style == "numeric" and (set(m.ref_keys) & b_nums))
                        or (m.style == "author_year" and (set(m.ref_keys) & b_ays))
                        for m in s_obj.mentions
                    )
                    if cites_bound:
                        task.discovered_aliases.append(q_clean)
                        break

    if new_ids:
        state.bump_material_epoch()

    state.findings.history_summary.append(
        f"round={state.round_index} action={call.action} new_observed={len(new_ids)}"
    )
    return f"executed_{call.action}(new={len(new_ids)})", new_ids


# Preserve public compatibility aliases
step_reading_action = execute_action
step = execute_action


# ---------------------------------------------------------------------------
# 5. Isolated Person / Honor Attribution Check
# ---------------------------------------------------------------------------


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "item"


def audit_person_attributions_for_version(
    *,
    edge: CitationEdge,
    citing_work: Work,
    citing_version: WorkVersion,
    doc: ParsedDocumentIndex,
    version_date_evidence_id: str | None,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
    extra_Requested_names: Sequence[str] = (),
    excluded_scholar_names: Sequence[str] = (),
) -> tuple[list[Evidence], list[PersonAttribution], EdgeIdentityAuditSummary]:
    """Independently verify citing author bylines & honors on `doc` with full T5 audit accounting."""
    total_slots = len(citing_work.authors)
    if not doc.pages:
        return (
            [],
            [],
            EdgeIdentityAuditSummary(
                total_byline_author_slots=total_slots,
                uncovered_scope_notes=["Document has 0 normalized pages; PDF page-1 byline unreadable."],
            ),
        )

    p1 = doc.pages[0]
    p1_text = p1.normalized_page_text
    p1_low = _strip_latex_accents_and_diacritics(p1_text).lower()

    excluded_exact = {
        n.strip() for n in excluded_scholar_names if n and n.strip()
    }
    excluded_norm = {
        _normalize_person_lookup_name(n)
        for n in excluded_scholar_names
        if n and _normalize_person_lookup_name(n)
    }

    candidate_names: list[str] = []
    for name in [*citing_work.authors, *extra_Requested_names]:
        cleaned = name.strip()
        if not cleaned or cleaned in candidate_names:
            continue
        if cleaned in excluded_exact or (
            _normalize_person_lookup_name(cleaned) in excluded_norm
        ):
            continue
        candidate_names.append(cleaned)

    version_year: int | None = None
    for d_str in (
        citing_version.date_range.date_to,
        citing_version.date_range.date_from,
    ):
        if d_str:
            ym = re.search(r"\b(19\d{2}|20\d{2})\b", d_str)
            if ym:
                version_year = int(ym.group(1))
                break
    if version_year is None and citing_work.year:
        version_year = citing_work.year

    new_evidences: list[Evidence] = []
    attributions: list[PersonAttribution] = []
    candidate_matched_cnt = 0
    pdf_located_cnt = 0
    verified_identity_cnt = 0
    ambiguities: list[dict[str, Any]] = []
    verified_sources: list[dict[str, Any]] = []

    for idx, author_name in enumerate(candidate_names):
        honor_matches = honor_registry.lookup_candidates(author_name)
        loc = locate_exact_quote(doc, author_name, page=1)
        matched_span: tuple[int, int] | None = None
        if (
            loc.locator
            and loc.locator.char_start is not None
            and loc.locator.char_end is not None
        ):
            matched_span = (loc.locator.char_start, loc.locator.char_end)
        else:
            f_tokens = [
                t
                for t in re.split(
                    r"[\s.\u2010-\u2015\-]+",
                    _normalize_person_lookup_name(author_name),
                )
                if t
            ]
            if len(f_tokens) >= 2:
                def _raw_char_pat(ch: str) -> str:
                    return f"[{re.escape(ch)}À-ÿ]" if ch.isalpha() else re.escape(ch)

                first_raw = r"[\s\u00a8\u00b4\u02c6\u02c7\u00b8\u02dc]*".join(
                    _raw_char_pat(ch) for ch in f_tokens[0]
                )
                last_raw = r"[\s\u00a8\u00b4\u02c6\u02c7\u00b8\u02dc]*".join(
                    _raw_char_pat(ch) for ch in f_tokens[-1]
                )
                pat = re.compile(
                    r"(?<![A-Za-z])"
                    + first_raw
                    + r"(?:[\s.\u2010-\u2015\-]+[A-Za-zÀ-ÿ\u00a8\u00b4\u02c7\u00b8]+\.?){0,3}[\s.\u2010-\u2015\-]+"
                    + last_raw
                    + r"(?![A-Za-z])",
                    re.IGNORECASE,
                )
                m = pat.search(p1_text)
                if m:
                    matched_span = (m.start(), m.end())

        if matched_span is None:
            if honor_matches:
                candidate_matched_cnt += 1
                ambiguities.append(
                    {
                        "author_name": author_name,
                        "reason": "metadata_name_matched_roster_but_absent_from_pdf_page1_byline",
                        "candidate_honors": [r.honor for r in honor_matches],
                        "expected_affiliations": [
                            kw for r in honor_matches for kw in r.affiliation_keywords
                        ],
                    }
                )
            continue

        pdf_located_cnt += 1
        after_author = p1_text[matched_span[1] : matched_span[1] + 45]
        in_paper_ieee_fellow = bool(
            re.match(
                r"^\s*(?:[0-9*†‡§]+\s*)?,\s*(?:(?:Life|Senior)\s+)?Fellow,\s*IEEE\b",
                after_author,
                re.IGNORECASE,
            )
        )
        if honor_matches or in_paper_ieee_fellow:
            candidate_matched_cnt += 1

        verified_record: AuthoritativeHonorRecord | None = None
        for rec in honor_matches:
            if (
                not rec.affiliation_keywords
                or any(
                    _strip_latex_accents_and_diacritics(kw).lower() in p1_low
                    for kw in rec.affiliation_keywords
                )
                or in_paper_ieee_fellow
            ):
                verified_record = rec
                break

        if honor_matches and verified_record is None and not in_paper_ieee_fellow:
            ambiguities.append(
                {
                    "author_name": author_name,
                    "reason": "homonym_or_uncorroborated_affiliation_on_pdf_page1",
                    "candidate_honors": [r.honor for r in honor_matches],
                    "expected_affiliations": [
                        kw for r in honor_matches for kw in r.affiliation_keywords
                    ],
                }
            )

        if verified_record is None and not in_paper_ieee_fellow:
            if author_name not in extra_Requested_names:
                continue

        verified_identity_cnt += 1
        cs, ce = matched_span
        line_start = p1_text.rfind("\n", 0, cs) + 1
        line_end = p1_text.find("\n", ce)
        if line_end == -1:
            line_end = min(len(p1_text), ce + 120)
        slice_start = max(line_start, cs - 20)
        slice_end = min(line_end, ce + 100)
        byline_quote = p1_text[slice_start:slice_end]

        byline_ev_id = f"ev:byline:{edge.edge_id}:{idx}"
        new_evidences.append(
            Evidence(
                evidence_id=byline_ev_id,
                kind="byline",
                work_id=citing_work.work_id,
                version_id=doc.version_id,
                source_url=(
                    f"{doc.source_url}#page=1"
                    if doc.source_url and "#page=" not in doc.source_url
                    else doc.source_url
                ),
                locator=EvidenceLocator(
                    kind="pdf_char_range",
                    page=1,
                    section="Front Matter",
                    char_start=slice_start,
                    char_end=slice_end,
                    normalizer_version=doc.normalizer_version,
                    page_text_sha256=p1.text_sha256,
                ),
                quote=byline_quote,
                content_sha256=doc.content_sha256,
                excerpt_only=False,
                verified=True,
            )
        )

        role: Literal["first_author", "coauthor", "single_author"] = (
            "single_author"
            if len(citing_work.authors) == 1 and idx == 0
            else ("first_author" if idx == 0 else "coauthor")
        )

        if verified_record is None and in_paper_ieee_fellow:
            honor_ev_id = f"ev:honor_byline:{edge.edge_id}:{idx}"
            new_evidences.append(
                Evidence(
                    evidence_id=honor_ev_id,
                    kind="honor",
                    work_id=None,
                    version_id=None,
                    source_url=doc.source_url,
                    locator=EvidenceLocator(
                        kind="pdf_char_range",
                        page=1,
                        char_start=slice_start,
                        char_end=slice_end,
                        normalizer_version=doc.normalizer_version,
                        page_text_sha256=p1.text_sha256,
                        note="Printed Fellow designation in paper byline",
                    ),
                    quote=byline_quote,
                    content_sha256=doc.content_sha256,
                    verified=True,
                    metadata={"awarded_year": version_year},
                )
            )
            support_group = [byline_ev_id, honor_ev_id]
            if version_date_evidence_id:
                support_group.insert(1, version_date_evidence_id)
            role_cn = (
                "第一作者" if role in {"first_author", "single_author"} else "共同作者"
            )
            temp_byline: Literal["prior_or_concurrent", "unknown_award_date"] = (
                "prior_or_concurrent"
                if version_year is not None
                else "unknown_award_date"
            )
            attributions.append(
                PersonAttribution(
                    attribution_id=f"attr:{edge.edge_id}:{idx}",
                    edge_id=edge.edge_id,
                    person_id=f"person:{_slug(author_name)}",
                    person_name=author_name,
                    version_id=doc.version_id,
                    role=role,
                    honor="IEEE Fellow",
                    awarded_at=str(version_year) if version_year else None,
                    temporal_relation=temp_byline,
                    text=f"该版施引论文{role_cn} {author_name} 署名标注为 IEEE Fellow（共同署名不自动代表个人推荐）。",
                    support_sets=[support_group],
                )
            )
            verified_sources.append(
                {
                    "person_name": author_name,
                    "honor": "IEEE Fellow",
                    "awarded_at": str(version_year) if version_year else None,
                    "temporal_relation": temp_byline,
                    "source_url": doc.source_url,
                    "checked_at": "in_paper_byline",
                }
            )
            continue

        if verified_record is not None:
            honor_ev_id = f"ev:honor:{edge.edge_id}:{verified_record.person_id}"
            award_year = (
                int(verified_record.awarded_at[:4])
                if (
                    verified_record.awarded_at
                    and verified_record.awarded_at[:4].isdigit()
                )
                else None
            )
            new_evidences.append(
                Evidence(
                    evidence_id=honor_ev_id,
                    kind="honor",
                    work_id=None,
                    version_id=None,
                    source_url=verified_record.source_url,
                    retrieved_at=verified_record.checked_at,
                    locator=EvidenceLocator(
                        kind="web_snapshot",
                        note=verified_record.source_locator,
                    ),
                    quote=(
                        f"{verified_record.canonical_name} — {verified_record.honor}"
                        + (
                            f" ({verified_record.awarded_at})"
                            if verified_record.awarded_at
                            else ""
                        )
                    ),
                    verified=True,
                    metadata={"awarded_at": verified_record.awarded_at},
                )
            )

            if award_year is None or version_year is None:
                temp_rel: Literal[
                    "prior_or_concurrent",
                    "subsequent_to_version",
                    "unknown_award_date",
                ] = "unknown_award_date"
            elif award_year > version_year:
                temp_rel = "subsequent_to_version"
            else:
                temp_rel = "prior_or_concurrent"

            support_group = [byline_ev_id, honor_ev_id]
            if version_date_evidence_id:
                support_group.insert(1, version_date_evidence_id)

            role_cn = (
                "第一作者" if role in {"first_author", "single_author"} else "共同作者"
            )
            if temp_rel == "subsequent_to_version":
                stmt = (
                    f"该版施引论文（{version_year}）{role_cn} {verified_record.canonical_name} "
                    f"后于 {verified_record.awarded_at} 年入选 {verified_record.honor}（不前推为撰文当年头衔，亦不视为个人推荐）。"
                )
            elif temp_rel == "prior_or_concurrent":
                stmt = (
                    f"该版施引论文{role_cn} {verified_record.canonical_name} 为已核实 {verified_record.honor} "
                    f"（{verified_record.awarded_at} 年入选；仅陈述署名参与，不推断为个人背书）。"
                )
            else:
                stmt = (
                    f"该版施引论文{role_cn} {verified_record.canonical_name} 列入 {verified_record.honor} 名录（授予年份未确认，不推断撰文当年头衔）。"
                )

            attributions.append(
                PersonAttribution(
                    attribution_id=f"attr:{edge.edge_id}:{verified_record.person_id}",
                    edge_id=edge.edge_id,
                    person_id=verified_record.person_id,
                    person_name=verified_record.canonical_name,
                    version_id=doc.version_id,
                    role=role,
                    honor=verified_record.honor,
                    awarded_at=verified_record.awarded_at,
                    temporal_relation=temp_rel,
                    text=stmt,
                    support_sets=[support_group],
                )
            )
            verified_sources.append(
                {
                    "person_name": verified_record.canonical_name,
                    "honor": verified_record.honor,
                    "awarded_at": verified_record.awarded_at,
                    "temporal_relation": temp_rel,
                    "source_url": verified_record.source_url,
                    "checked_at": verified_record.checked_at,
                }
            )

    uncovered_notes: list[str] = [
        "Audited against configured ACL/ISCA/ACM/IEEE Fellow domain subset; unindexed authors are never labeled non-notable."
    ]
    if pdf_located_cnt < len(candidate_names):
        uncovered_notes.append(
            f"{len(candidate_names) - pdf_located_cnt} metadata author(s) were not matched verbatim on PDF page 1."
        )

    audit_summary = EdgeIdentityAuditSummary(
        total_byline_author_slots=total_slots,
        checked_non_target_author_slots=len(candidate_names),
        candidate_matched_count=candidate_matched_cnt,
        pdf_byline_located_count=pdf_located_cnt,
        verified_identity_count=verified_identity_cnt,
        verified_honor_count=len(attributions),
        homonym_or_affiliation_ambiguities=ambiguities,
        verified_sources_and_dates=verified_sources,
        uncovered_scope_notes=uncovered_notes,
    )
    return new_evidences, attributions, audit_summary


def verify_person_attributions_for_version(
    *,
    edge: CitationEdge,
    citing_work: Work,
    citing_version: WorkVersion,
    doc: ParsedDocumentIndex,
    version_date_evidence_id: str | None,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
    extra_Requested_names: Sequence[str] = (),
    excluded_scholar_names: Sequence[str] = (),
) -> tuple[list[Evidence], list[PersonAttribution]]:
    """Backwards-compatible wrapper returning `(evidences, attributions)`."""
    evs, attrs, _audit = audit_person_attributions_for_version(
        edge=edge,
        citing_work=citing_work,
        citing_version=citing_version,
        doc=doc,
        version_date_evidence_id=version_date_evidence_id,
        honor_registry=honor_registry,
        extra_Requested_names=extra_Requested_names,
        excluded_scholar_names=excluded_scholar_names,
    )
    return evs, attrs


# ---------------------------------------------------------------------------
# 6. Modular Single-Edge Pipeline (`prepare_edge` -> `explore_edge` -> `verify_proposals` -> `finalize_edge`)
# ---------------------------------------------------------------------------


def _register_version_artifacts(
    state: EdgeReviewState,
    ver_id: str,
    *,
    target_work: Work,
    citing_work: Work,
    registered_docs: dict[str, ParsedDocumentIndex],
    registered_versions: dict[str, WorkVersion],
    target_aliases: Sequence[str] = (),
    store: StudyStore | None = None,
    prebound_references_by_version: dict[str, TargetReferenceBinding] | None = None,
) -> tuple[ParsedDocumentIndex, TargetReferenceBinding, str | None]:
    """Bind target references, run F2.4 reverse conflict recovery, and register `Evidence` in `ver_id`'s workspace."""
    state.switch_active_version(ver_id)
    doc_obj = registered_docs[ver_id]
    bind = (
        prebound_references_by_version[ver_id]
        if (prebound_references_by_version and ver_id in prebound_references_by_version)
        else bind_target_references(doc_obj, target_work=target_work)
    )
    bind, rev_report = diagnose_and_recover_reference_binding(
        doc_obj,
        bind,
        target_work=target_work,
        target_aliases=target_aliases,
    )
    if rev_report.triggered and store is not None:
        store.append_event_and_edge_state(
            state.study_id,
            source="rule",
            edge_id=state.edge.edge_id,
            observed_ids=rev_report.inspected_raw_material_ids,
            gap="; ".join(rev_report.detected_conflicts),
            action="reverse_reference_verification",
            reason=(
                f"{rev_report.recheck_reason} | observed={rev_report.observed_signals} | "
                f"impact={rev_report.impact_summary}"
            ),
            result_ids=list(bind.matched_entry_ids),
            judgment_delta=rev_report.rebinding_outcome,
            edge_status="in_progress",
            edge_round=state.round_index,
            edge_state_payload={
                "reverse_reference_verification": rev_report.model_dump(mode="json")
            },
        )
    state.findings.binding = bind
    state.edge.binding = (
        "bound"
        if bind.status == "bound"
        else (
            "ambiguous"
            if bind.status == "ambiguous"
            else ("suffix_excluded" if doc_obj.excluded_markers else "unbound")
        )
    )
    if ver_id not in state.edge.version_ids:
        state.edge.version_ids.append(ver_id)

    rmap = doc_obj.reference_map()
    for entry_id in bind.matched_entry_ids:
        ref_entry = rmap[entry_id]
        ev_id = f"ev:ref:{state.edge.edge_id}:{ver_id}:{entry_id}"
        state.evidence_pool[ev_id] = Evidence(
            evidence_id=ev_id,
            kind="reference_entry",
            work_id=citing_work.work_id,
            version_id=ver_id,
            source_url=(
                f"{doc_obj.source_url}#page={ref_entry.page}"
                if doc_obj.source_url and "#page=" not in doc_obj.source_url
                else doc_obj.source_url
            ),
            locator=ref_entry.to_locator(),
            quote=ref_entry.text,
            content_sha256=doc_obj.content_sha256,
            verified=True,
            semantic_target_id=target_work.work_id,
        )
        if ev_id not in state.findings.version_evidence_ids:
            state.findings.version_evidence_ids.append(ev_id)

    ver_meta = registered_versions.get(ver_id)
    ver_date_ev_id: str | None = None
    if ver_meta and (ver_meta.date_range.date_to or ver_meta.date_range.date_from):
        ver_date_ev_id = f"ev:ver_date:{state.edge.edge_id}:{ver_id}"
        d_quote = (
            f"version={ver_id} date_range={ver_meta.date_range.date_from}..{ver_meta.date_range.date_to} "
            f"basis={ver_meta.date_range.date_basis}"
        )
        state.evidence_pool[ver_date_ev_id] = Evidence(
            evidence_id=ver_date_ev_id,
            kind="date",
            work_id=citing_work.work_id,
            version_id=ver_id,
            source_url=ver_meta.source_url or doc_obj.source_url,
            locator=EvidenceLocator(
                kind="metadata_record",
                note=f"version_date:{ver_meta.date_range.date_basis}",
            ),
            quote=d_quote,
            verified=True,
            metadata={
                "version_year": (
                    ver_meta.date_range.date_to
                    or ver_meta.date_range.date_from
                    or ""
                )[:4]
            },
        )
        state.version_date_ev_by_version[ver_id] = ver_date_ev_id

    return doc_obj, bind, ver_date_ev_id


def prepare_edge(
    *,
    study_id: str,
    edge: CitationEdge,
    target_work: Work,
    citing_work: Work,
    contributions: Sequence[Contribution],
    target_evidences: Sequence[Evidence],
    registered_docs: dict[str, ParsedDocumentIndex],
    registered_versions: dict[str, WorkVersion],
    store: StudyStore,
    soft_rounds: int = 3,
    hard_max_rounds: int = 6,
    max_explorer_requests: int | None = None,
    max_l4_requests: int = 8,
    budget_controller: EdgeBudgetController | None = None,
    initial_material_ledger: MaterialLedger | None = None,
    prebound_references_by_version: dict[str, TargetReferenceBinding] | None = None,
    precomputed_layout_overlays_by_version: dict[str, LevelBLayoutOverlay] | None = None,
) -> tuple[EdgeReviewState, ReadingTaskSpec, list[str], list[str], EdgeInvestigationOutcome | None]:
    """Initialize per-edge state; halt deterministically with 0 strong claims when fulltext is missing."""
    init_vid = next(iter(registered_docs.keys())) if registered_docs else None
    state = EdgeReviewState(
        study_id=study_id,
        edge=edge.model_copy(deep=True),
        active_version_id=init_vid,
        soft_rounds=soft_rounds,
        hard_max_rounds=hard_max_rounds,
    )
    if init_vid is not None and initial_material_ledger is not None:
        state.material_ledgers_by_version[init_vid] = initial_material_ledger
    if precomputed_layout_overlays_by_version:
        state.layout_overlays_by_version.update(precomputed_layout_overlays_by_version)

    ctrl = budget_controller or EdgeBudgetController(
        study_id=study_id,
        edge_id=edge.edge_id,
        version_id=init_vid or "none",
        max_rounds=hard_max_rounds,
        max_explorer_requests=(
            max_explorer_requests
            if max_explorer_requests is not None
            else max(1, hard_max_rounds + 1)
        ),
        max_l4_requests=max_l4_requests,
    )
    state.bind_budget_controller(ctrl)
    for tev in target_evidences:
        state.evidence_pool[tev.evidence_id] = tev

    target_aliases: list[str] = [target_work.title]
    target_generic_mechs: list[str] = []
    for c in contributions:
        if c.name not in target_aliases:
            target_aliases.append(c.name)
        for al in c.aliases:
            if al not in target_aliases:
                target_aliases.append(al)
        for gm in c.generic_mechanisms:
            if gm not in target_generic_mechs:
                target_generic_mechs.append(gm)

    task = ReadingTaskSpec(
        edge_id=edge.edge_id,
        target_work=target_work,
        contributions=list(contributions),
        available_versions=list(registered_docs.keys()),
        chronology_hint=edge.chronology,
    )

    if not registered_docs or state.active_version_id is None:
        stop = edge.stop_reason or f"awaiting_verified_fulltext:{edge.access}"
        state.edge.review_status = "abstained"
        state.edge.stop_reason = stop
        store.append_event_and_edge_state(
            study_id,
            source="rule",
            edge_id=edge.edge_id,
            action="halt_missing_readable_fulltext",
            gap="no_verified_readable_fulltext",
            reason=f"Only metadata or shared excerpt available (access={edge.access}); strong claims prohibited.",
            stop_reason=stop,
            edge_status="abstained",
            edge_round=0,
            edge_state_payload={"stop_reason": stop},
        )
        empty_pub = evaluate(
            [], list(state.evidence_pool.values()), edges=[state.edge]
        )
        early_id_audit = EdgeIdentityAuditSummary(
            total_byline_author_slots=len(citing_work.authors),
            uncovered_scope_notes=[
                f"Readable fulltext unavailable (access={edge.access}); PDF page-1 byline & affiliation not verified."
            ],
        )
        state.edge.identity_audit = early_id_audit.model_dump(mode="json")
        early_outcome = EdgeInvestigationOutcome(
            edge=state.edge,
            evidence=list(state.evidence_pool.values()),
            claims=[],
            attributions=[],
            report_items=[],
            publication=empty_pub,
            rounds_executed=0,
            stop_reason=stop,
            identity_audit=early_id_audit,
            budget_summary=ctrl.to_summary_dict(),
        )
        return state, task, target_aliases, target_generic_mechs, early_outcome

    _register_version_artifacts(
        state,
        state.active_version_id,
        target_work=target_work,
        citing_work=citing_work,
        registered_docs=registered_docs,
        registered_versions=registered_versions,
        target_aliases=target_aliases,
        store=store,
        prebound_references_by_version=prebound_references_by_version,
    )
    state.phase = "EXPLORE"
    return state, task, target_aliases, target_generic_mechs, None


def resolve_evidence_gaps(
    *,
    state: EdgeReviewState,
    needs_evidence_items: Sequence[AdjudicatedProposal],
    current_max_rounds: int,
    can_follow_up: bool,
    extra_gap_notes: Sequence[str] = (),
    reloaded_verbatim_blocks: Sequence[dict[str, Any]] = (),
) -> tuple[bool, int, list[str]]:
    """Either schedule a targeted follow-up round for `NEEDS_EVIDENCE` items or isolate them as abstained."""
    assert state.active_version_id is not None
    vid = state.active_version_id
    epoch_key = state.current_epoch_key()
    epoch_map = state.failed_fingerprints_by_version_epoch.setdefault(
        epoch_key, {}
    )
    for item in needs_evidence_items:
        epoch_map[item.fingerprint] = item.verdict

    gaps = [
        *[
            item.gap_message or f"{item.proposal_id}: NEEDS_EVIDENCE"
            for item in needs_evidence_items
        ],
        *extra_gap_notes,
    ]

    if can_follow_up:
        state.l3_retry_used = True
        state.pending_followup_active = True
        state.pending_needs_evidence_by_version[vid] = list(needs_evidence_items)
        new_max_rounds = min(
            state.hard_max_rounds, max(current_max_rounds, state.round_index + 2)
        )
        state.findings.open_gaps = gaps
        feedback_payload: dict[str, Any] = {
            "action": "submit_verification_feedback",
            "verdict": "NEEDS_EVIDENCE",
            "banked_passing_proposals_count": len(
                state.banked_approved_by_version.get(vid, [])
            ),
            "missing_or_ambiguous_facts": gaps,
            "suggested_actions": [
                "read_passages",
                "search_document",
                "inspect_reference",
                "submit",
                "abstain",
            ],
        }
        if reloaded_verbatim_blocks:
            feedback_payload["reloaded_verbatim_materials"] = list(reloaded_verbatim_blocks)
        state.findings.latest_action_result = feedback_payload
        return True, new_max_rounds, gaps

    # Retry / round budget exhausted: convert `NEEDS_EVIDENCE` items into isolated terminal abstentions
    # so they NEVER fall through into `ready_for_l4` or L5 publication!
    term_bucket = state.terminal_failed_by_version.setdefault(vid, [])
    existing_fps = {x.fingerprint for x in term_bucket}
    for item in needs_evidence_items:
        if item.fingerprint not in existing_fps:
            term_bucket.append(item)
            existing_fps.add(item.fingerprint)
    return False, current_max_rounds, gaps


async def explore_edge(
    *,
    state: EdgeReviewState,
    task: ReadingTaskSpec,
    target_work: Work,
    citing_work: Work,
    target_aliases: Sequence[str],
    registered_docs: dict[str, ParsedDocumentIndex],
    registered_versions: dict[str, WorkVersion],
    gateway: OpenAICompatibleGateway,
    store: StudyStore,
    short_doc_char_threshold: int = 75000,
    max_anchor_previews_override: int | None = None,
    static_equal_budget_tokens: int | None = None,
    allow_exploration_tools: bool = True,
    enable_directed_gap_followup: bool = True,
    enable_l3_semantic_checks: bool = True,
    enable_level_c_visual: bool = False,
    vision_model_name: str = "qwen3.8-27b",
    pdf_paths_by_version: dict[str, Path] | None = None,
    initial_user_prompt_override: str | None = None,
    prebound_references_by_version: dict[str, TargetReferenceBinding] | None = None,
) -> None:
    """Run the single converged declarative exploration & per-proposal L2/L3 submission loop."""
    ctrl = state.get_budget_controller()
    current_max_rounds = 1 if not allow_exploration_tools else state.soft_rounds
    resolved_pdf_paths: dict[str, Path] = dict(pdf_paths_by_version or {})
    if enable_level_c_visual:
        missing_shas = [
            d.content_sha256
            for vid, d in registered_docs.items()
            if vid not in resolved_pdf_paths and d.content_sha256
        ]
        if missing_shas:
            from .audit import index_pdf_cache_by_sha256

            sha_idx = index_pdf_cache_by_sha256(CACHE)
            for vid, d in registered_docs.items():
                if vid not in resolved_pdf_paths and d.content_sha256 and d.content_sha256 in sha_idx:
                    resolved_pdf_paths[vid] = sha_idx[d.content_sha256]

    while (
        state.phase == "EXPLORE"
        and state.round_index < current_max_rounds
        and ctrl.remaining_explorer_requests > 0
    ):
        state.round_index += 1
        if state.round_index > 1:
            ctrl.advance_round(is_followup=state.pending_followup_active)
            state.pending_followup_active = False
            state.round_tool_call_ids = []
        assert state.active_version_id is not None
        active_vid = state.active_version_id
        active_doc = registered_docs[active_vid]
        ledger = state.get_active_ledger()
        vis_map = state.visual_evidence_by_version.setdefault(active_vid, {})
        active_overlay = state.layout_overlays_by_version.get(active_vid)
        if (
            enable_level_c_visual
            and active_overlay is None
            and active_vid in resolved_pdf_paths
            and resolved_pdf_paths[active_vid].is_file()
        ):
            try:
                active_overlay = extract_level_b_layout_overlay(resolved_pdf_paths[active_vid])
                state.layout_overlays_by_version[active_vid] = active_overlay
            except Exception:
                active_overlay = None

        snap_budget = store.get_budget_snapshot(state.study_id)
        cfg_budget = store.get_budget_config(state.study_id)
        rem_reqs = min(
            ctrl.remaining_explorer_requests,
            max(
                0,
                cfg_budget.max_llm_requests
                - cfg_budget.reserved_l4_review_requests
                - cfg_budget.reserved_report_synthesis_requests
                - snap_budget.used_requests,
            ),
        )
        rem_in_tokens = max(
            1024, cfg_budget.max_input_tokens - snap_budget.used_input_tokens
        )

        use_custom_first_prompt = (
            initial_user_prompt_override is not None
            and state.round_index == 1
            and not state.findings.latest_action_result
        )
        if use_custom_first_prompt:
            assert initial_user_prompt_override is not None
            user_content = initial_user_prompt_override
        else:
            eff_rem_rounds = min(
                ctrl.remaining_explorer_requests,
                max(0, current_max_rounds - state.round_index + 1),
            )
            ctx_asm: ContextAssembly = assemble_context(
                task,
                active_doc,
                state.findings,
                ReadingContextBudget(
                    remaining_rounds=eff_rem_rounds,
                    remaining_llm_requests=rem_reqs,
                    remaining_input_tokens=rem_in_tokens,
                    short_doc_char_threshold=short_doc_char_threshold,
                    max_anchor_previews=max_anchor_previews_override or 25,
                    static_equal_budget_tokens=static_equal_budget_tokens,
                ),
                role="explorer",
            )
            # Record exact material delivered to the model in THIS version's isolated workspace!
            state.findings.record_delivered_ids(
                sentence_ids=ctx_asm.delivered_sentence_ids,
                caption_ids=ctx_asm.delivered_caption_ids,
                reference_ids=ctx_asm.delivered_reference_ids,
            )
            for d_sid in ctx_asm.delivered_sentence_ids:
                if (
                    ctx_asm.delivery_mode == "full_short_document"
                    and d_sid not in state.findings.read_sentence_ids
                ):
                    state.findings.read_sentence_ids.append(d_sid)

            payload_for_wire = dict(ctx_asm.payload)
            if (enable_level_c_visual or active_overlay is not None) and active_overlay is not None:
                payload_for_wire["level_c_visual_enabled"] = bool(enable_level_c_visual)
                full_tbl_set = set(state.findings.read_table_ids)
                payload_for_wire["level_b_layout_summary"] = {
                    "tables": [
                        {
                            "table_id": t.block_id,
                            "page": t.page,
                            "bbox": t.bbox,
                            "preview": t.text[:240],
                            "is_truncated_preview": len(t.text) > 240,
                            "total_char_length": len(t.text),
                        }
                        for t in active_overlay.tables[:12]
                    ],
                    "figure_regions": [
                        {"figure_id": f.block_id, "page": f.page, "bbox": f.bbox}
                        for f in active_overlay.figure_regions[:15]
                    ],
                }
                if full_tbl_set:
                    payload_for_wire["full_read_tables"] = [
                        {
                            "table_id": t.block_id,
                            "page": t.page,
                            "bbox": t.bbox,
                            "text": t.text,
                        }
                        for t in active_overlay.tables
                        if t.block_id in full_tbl_set
                    ]
            if vis_map:
                payload_for_wire["inspected_visual_regions"] = [
                    {
                        "visual_evidence_id": ve.evidence_id,
                        "page": ve.locator.page,
                        "bbox": ve.locator.bbox,
                        "quote": ve.quote,
                    }
                    for ve in vis_map.values()
                ]

            wire_json = json.dumps(
                payload_for_wire,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            # Strictly synchronize `MaterialLedger` from the final serialized wire payload (F5.2):
            # - `visible_material_ids`: ONLY items whose full verbatim content is in THIS wire request!
            # - `preview_or_partial_visible_ids`: 240-char table previews & metadata-only blocks!
            ledger.sync_from_wire_payload(
                payload_for_wire,
                doc=active_doc,
                layout_overlay=active_overlay,
                visual_evidence_map=vis_map,
                pin_ids=[
                    *state.findings.supporting_sentence_ids,
                    *state.findings.limiting_sentence_ids,
                ],
            )
            user_content = (
                "Review the academic citation context below and output ONLY one valid "
                'ActionSelection JSON object (with required key "call"):\n\n'
                + wire_json
            )

        sys_prompt = EXPLORER_SYSTEM_PROMPT
        if not allow_exploration_tools:
            sys_prompt += (
                "\nSTATIC WINDOW EXPERIMENT MODE: Exploration tools (`search_document`, "
                "`read_passages`, `inspect_outline`, `inspect_reference`, `request_version`, "
                "`inspect_visual_region`) are DISABLED. You MUST output ONLY `submit` or `abstain` "
                "based strictly on the delivered sentences."
            )

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ]

        id_validator = _build_action_id_validator(
            registered_docs,
            active_vid,
            allow_exploration_tools=allow_exploration_tools,
            enable_level_c_visual=(enable_level_c_visual and active_vid in resolved_pdf_paths),
            layout_overlay=active_overlay,
            visual_evidence_map=vis_map,
        )
        gw_res = await gateway.invoke_json(
            study_id=state.study_id,
            edge_id=state.edge.edge_id,
            step_id=f"explore_r{state.round_index}",
            role="explorer",
            messages=messages,
            response_model=ActionSelection,
            max_tokens=2400,
            semantic_id_validator=id_validator,
            isolation_meta={
                "doc_text_sha256": active_doc.text_sha256,
                "version_id": active_doc.version_id,
            },
            budget_controller=ctrl,
        )
        step_req_keys = [gw_res.request_key]
        if gw_res.repair_request_key:
            step_req_keys.append(gw_res.repair_request_key)

        if not gw_res.ok or gw_res.parsed is None:
            state.stop_reason = f"gateway_halt:{gw_res.outcome_kind}"
            halt_verdict: Literal["REJECT", "ABSTAIN"] = (
                "REJECT"
                if gw_res.outcome_kind in {"rejected_after_repair", "invalid_json", "schema_error"}
                else "ABSTAIN"
            )
            state.decisions.append(
                AcademicDecisionRecord(
                    decision_id=f"dec:{state.edge.edge_id}:gateway_halt_r{state.round_index}",
                    edge_id=state.edge.edge_id,
                    version_id=active_vid,
                    verdict=halt_verdict,
                    reason=f"Explorer stopped due to {gw_res.outcome_kind}: {gw_res.diagnostic}",
                    attempt_ids=step_req_keys,
                    tool_call_ids=list(ctrl.all_tool_call_ids),
                )
            )
            store.append_event_and_edge_state(
                state.study_id,
                source="rule",
                edge_id=state.edge.edge_id,
                action="halt_on_gateway_outcome",
                gap="; ".join(state.findings.open_gaps),
                reason=f"Explorer stopped due to {gw_res.outcome_kind}: {gw_res.diagnostic}",
                stop_reason=state.stop_reason,
                cost={
                    "prompt_tokens": gw_res.prompt_tokens,
                    "completion_tokens": gw_res.completion_tokens,
                },
                raw_output_ref=gw_res.request_key,
                source_request_ids=step_req_keys,
                dependent_tool_call_ids=list(ctrl.round_tool_call_ids),
                edge_status="abstained",
                edge_round=state.round_index,
                edge_state_payload={"stop_reason": state.stop_reason},
            )
            state.phase = (
                "VERIFY"
                if any(state.banked_approved_by_version.values())
                else "FINALIZE"
            )
            break

        selection: ActionSelection = gw_res.parsed
        call = selection.call
        action_sig = json.dumps(call.model_dump(mode="json"), sort_keys=True)

        if action_sig in state.action_history_signatures and not isinstance(
            call, SubmitAction
        ):
            state.stop_reason = f"repeated_no_progress_action:{call.action}"
            store.append_event_and_edge_state(
                state.study_id,
                source="rule",
                edge_id=state.edge.edge_id,
                observed_ids=selection.observed_ids,
                gap=selection.gap,
                action="halt_repeated_action",
                reason=f"Model repeated identical action {call.action} without new material.",
                stop_reason=state.stop_reason,
                raw_output_ref=gw_res.request_key,
                source_request_ids=step_req_keys,
                dependent_tool_call_ids=list(ctrl.round_tool_call_ids),
                edge_status="abstained",
                edge_round=state.round_index,
                edge_state_payload={"stop_reason": state.stop_reason},
            )
            state.phase = (
                "VERIFY"
                if any(state.banked_approved_by_version.values())
                else "FINALIZE"
            )
            break

        state.action_history_signatures.append(action_sig)

        if isinstance(call, SubmitAction):
            assert state.findings.binding is not None
            sub_keys = state.submit_request_keys_by_version.setdefault(active_vid, [])
            for rk in step_req_keys:
                if rk and rk not in sub_keys:
                    sub_keys.append(rk)
            state.pending_needs_evidence_by_version[active_vid] = []
            can_follow_up = (
                enable_directed_gap_followup
                and allow_exploration_tools
                and not state.l3_retry_used
                and state.round_index < state.hard_max_rounds
                and ctrl.remaining_explorer_requests > 0
            )
            effective_aliases = [*target_aliases, *task.discovered_aliases]
            batch_adj = adjudicate_submitted_proposals(
                call.proposals,
                doc=active_doc,
                binding=state.findings.binding,
                delivered_sentence_ids=set(ledger.visible_material_ids),
                read_sentence_ids=set(ledger.observed_material_ids),
                target_aliases=effective_aliases,
                can_request_followup=can_follow_up,
                failed_fingerprints_at_epoch=state.failed_fingerprints_by_version_epoch.get(
                    state.current_epoch_key()
                ),
                round_index=state.round_index,
                enable_l3_semantic_checks=enable_l3_semantic_checks,
                layout_overlay=active_overlay,
                visual_evidence_map=vis_map,
            )

            # Pin & reload any observed-but-evicted sentence/caption IDs cited in `NEEDS_EVIDENCE` proposals
            # so the follow-up round's `assemble_context` re-serializes their exact verbatim text!
            smap_pin = active_doc.sentence_map()
            cmap_pin = active_doc.caption_map()
            reloaded_blocks: list[dict[str, Any]] = []
            reloaded_ids_seen: set[str] = set()
            extra_reload_notes: list[str] = []
            for ne_item in batch_adj.needs_evidence:
                if any(
                    r.check_name == "evicted_from_visible_context_guard"
                    for r in ne_item.verification_records
                ):
                    for mid in [
                        *ne_item.proposal.sentence_ids,
                        *ne_item.proposal.limiting_sentence_ids,
                        *(ne_item.proposal.semantics.evidence_ids if ne_item.proposal.semantics else []),
                        *(ne_item.proposal.semantics.limiting_evidence_ids if ne_item.proposal.semantics else []),
                    ]:
                        if mid in reloaded_ids_seen:
                            continue
                        if mid in smap_pin:
                            reloaded_ids_seen.add(mid)
                            reloaded_blocks.append(
                                {"id": mid, "page": smap_pin[mid].page, "text": smap_pin[mid].text}
                            )
                            if mid not in state.findings.supporting_sentence_ids:
                                state.findings.supporting_sentence_ids.append(mid)
                        elif mid in cmap_pin:
                            reloaded_ids_seen.add(mid)
                            reloaded_blocks.append(
                                {"id": mid, "page": cmap_pin[mid].page, "text": cmap_pin[mid].text}
                            )
            if reloaded_blocks:
                ledger.record_delivered([b["id"] for b in reloaded_blocks], pin=True)
                extra_reload_notes.append(
                    "Reloaded verbatim text for cited material(s) previously compacted from context: "
                    + json.dumps(reloaded_blocks, ensure_ascii=False)
                )

            # 1. Bank passing / reviewable proposals immediately (deduplicating mechanical cross-round rewrites!)
            bank = state.banked_approved_by_version.setdefault(active_vid, [])
            combined_bank = deduplicate_adjudicated_proposals(
                [*bank, *batch_adj.ready_for_l4], doc=active_doc
            )
            state.banked_approved_by_version[active_vid] = combined_bank
            for approved_item in batch_adj.ready_for_l4:
                for sid in approved_item.proposal.sentence_ids:
                    if sid not in state.findings.supporting_sentence_ids:
                        state.findings.supporting_sentence_ids.append(sid)
                for lsid in approved_item.proposal.limiting_sentence_ids:
                    if lsid not in state.findings.limiting_sentence_ids:
                        state.findings.limiting_sentence_ids.append(lsid)

            # 2. Record terminal failures (`REJECT` / `ABSTAIN`) independently
            term_bucket = state.terminal_failed_by_version.setdefault(
                active_vid, []
            )
            term_fps = {t.fingerprint for t in term_bucket}
            epoch_map = state.failed_fingerprints_by_version_epoch.setdefault(
                state.current_epoch_key(), {}
            )
            for t_item in batch_adj.terminal_failed:
                epoch_map[t_item.fingerprint] = t_item.verdict
                if t_item.fingerprint not in term_fps:
                    term_bucket.append(t_item)
                    term_fps.add(t_item.fingerprint)

            # 3. Resolve `NEEDS_EVIDENCE` items (either targeted follow-up round or terminal abstention)
            if batch_adj.needs_evidence:
                scheduled, current_max_rounds, gaps = resolve_evidence_gaps(
                    state=state,
                    needs_evidence_items=batch_adj.needs_evidence,
                    current_max_rounds=current_max_rounds,
                    can_follow_up=can_follow_up,
                    extra_gap_notes=extra_reload_notes,
                    reloaded_verbatim_blocks=reloaded_blocks,
                )
                if scheduled:
                    if reloaded_blocks:
                        state.bump_material_epoch()
                    for ne_item in batch_adj.needs_evidence:
                        state.decisions.append(
                            AcademicDecisionRecord(
                                decision_id=f"dec:{ne_item.proposal_id}:followup",
                                edge_id=state.edge.edge_id,
                                version_id=active_vid,
                                verdict="NEEDS_EVIDENCE",
                                reason=ne_item.gap_message or "NEEDS_EVIDENCE",
                                risk_flags=list(ne_item.l3_risk_flags),
                                directed_gap=ne_item.directed_gap,
                                attempt_ids=list(step_req_keys),
                                tool_call_ids=list(ctrl.all_tool_call_ids),
                            )
                        )
                    store.append_event_and_edge_state(
                        state.study_id,
                        source="model",
                        edge_id=state.edge.edge_id,
                        observed_ids=selection.observed_ids,
                        gap=selection.gap or "; ".join(gaps),
                        action="submit_needs_evidence",
                        reason=(
                            f"{selection.reason} -> banked={len(batch_adj.ready_for_l4)}, "
                            f"followup_needed={len(batch_adj.needs_evidence)}: {'; '.join(gaps)}"
                        ),
                        result_ids=[p.proposal_id for p in batch_adj.ready_for_l4],
                        judgment_delta=(
                            f"NEEDS_EVIDENCE(banked={len(batch_adj.ready_for_l4)},"
                            f"gaps={len(batch_adj.needs_evidence)})"
                        ),
                        cost={
                            "prompt_tokens": gw_res.prompt_tokens,
                            "completion_tokens": gw_res.completion_tokens,
                            "reused": gw_res.reused_from_store,
                        },
                        raw_output_ref=gw_res.request_key,
                        source_request_ids=step_req_keys,
                        dependent_tool_call_ids=list(ctrl.all_tool_call_ids),
                        edge_status="in_progress",
                        edge_round=state.round_index,
                        edge_state_payload={"open_gaps": gaps},
                    )
                    continue

            state.stop_reason = (
                "submitted_candidate_findings"
                if any(state.banked_approved_by_version.values())
                else "submitted_proposals_halted_at_verification"
            )
            store.append_event_and_edge_state(
                state.study_id,
                source="model",
                edge_id=state.edge.edge_id,
                observed_ids=selection.observed_ids,
                gap=selection.gap,
                action="submit",
                reason=selection.reason,
                result_ids=[
                    *[p.proposal_id for p in batch_adj.ready_for_l4],
                    *[p.proposal_id for p in batch_adj.terminal_failed],
                    *[p.proposal_id for p in batch_adj.needs_evidence],
                ],
                judgment_delta=(
                    f"submitted(approved_l2_l3={len(batch_adj.ready_for_l4)},"
                    f"failed_l2_l3={len(batch_adj.terminal_failed) + len(batch_adj.needs_evidence)})"
                ),
                cost={
                    "prompt_tokens": gw_res.prompt_tokens,
                    "completion_tokens": gw_res.completion_tokens,
                    "reused": gw_res.reused_from_store,
                },
                stop_reason=state.stop_reason,
                raw_output_ref=gw_res.request_key,
                source_request_ids=step_req_keys,
                dependent_tool_call_ids=list(ctrl.all_tool_call_ids),
                edge_status="in_progress",
                edge_round=state.round_index,
                edge_state_payload={
                    "approved_l2_l3": len(batch_adj.ready_for_l4),
                    "failed_l2_l3": len(batch_adj.terminal_failed)
                    + len(batch_adj.needs_evidence),
                },
            )
            state.phase = "VERIFY"
            break

        # Non-submit action (including Level C `inspect_visual_region` and Tier-2 SQLite `tool_executions`)
        prev_ver = state.active_version_id
        tool_status: Literal["ok", "invalid_arg", "disabled", "error"] = "ok"
        tool_err: str | None = None
        if isinstance(call, InspectVisualRegionAction):
            pdf_p = resolved_pdf_paths.get(active_vid)
            if not enable_level_c_visual or pdf_p is None or not pdf_p.is_file():
                tool_status = "disabled"
                state.findings.latest_action_result = {
                    "action": "inspect_visual_region",
                    "status": "disabled",
                    "note": "Level C visual verification is disabled or local PDF unavailable.",
                }
                delta, new_ids = "visual_check_disabled", []
            else:
                try:
                    same_page_caps = [
                        c for c in active_doc.captions if c.page == call.page
                    ]
                    assoc_cap_text = same_page_caps[0].text if same_page_caps else None
                    assoc_cap_ids = [c.caption_id for c in same_page_caps]
                    png_bytes, vis_loc = render_pdf_visual_region(
                        pdf_p,
                        page=call.page,
                        bbox=call.bbox,
                        dpi=150,
                        associated_caption=assoc_cap_text,
                    )
                    renderer_meta = get_pymupdf_renderer_metadata()
                    v_call = await gateway.invoke_vision_text(
                        study_id=state.study_id,
                        edge_id=state.edge.edge_id,
                        step_id=f"vis_r{state.round_index}_p{call.page}",
                        question=call.question,
                        png_bytes=png_bytes,
                        vision_model_name=vision_model_name,
                        max_tokens=320,
                        isolation_meta={
                            "version_id": active_doc.version_id,
                            "region_sha256": vis_loc.region_sha256,
                        },
                        budget_controller=ctrl,
                    )
                    if not v_call.ok:
                        tool_status = "error"
                        tool_err = v_call.diagnostic or v_call.outcome_kind
                        state.findings.latest_action_result = {
                            "action": "inspect_visual_region",
                            "status": "error",
                            "error": tool_err,
                        }
                        delta, new_ids = f"visual_check_failed:{v_call.outcome_kind}", []
                    else:
                        ans = str(v_call.parsed or "").strip()
                        reg_id = f"VIS_p{call.page}_{(vis_loc.region_sha256 or '')[:10]}"
                        vis_ev = Evidence(
                            evidence_id=reg_id,
                            kind="visual_region",
                            work_id=citing_work.work_id,
                            version_id=active_doc.version_id,
                            source_url=(
                                f"{active_doc.source_url}#page={call.page}"
                                if active_doc.source_url and "#page=" not in active_doc.source_url
                                else active_doc.source_url
                            ),
                            locator=vis_loc,
                            quote=f"[Visual Region p.{call.page} bbox={vis_loc.bbox}]: {ans or 'inspected'}",
                            content_sha256=active_doc.content_sha256,
                            excerpt_only=False,
                            verified=True,
                            metadata={
                                "visual_question": call.question,
                                "raw_vlm_response": ans,
                                "vlm_model": vision_model_name,
                                "request_key": v_call.request_key,
                                "renderer": renderer_meta["renderer"],
                                "renderer_version": renderer_meta["renderer_version"],
                                "render_dpi": vis_loc.render_dpi,
                                "region_sha256": vis_loc.region_sha256,
                                "associated_caption_ids": assoc_cap_ids,
                                "text_evidence_relation": (
                                    f"cropped_visual_region_corroborated_with_captions:{assoc_cap_ids}"
                                    if assoc_cap_ids
                                    else "standalone_cropped_visual_region_observation_requires_body_or_ref_binding"
                                ),
                                "authenticity_note": (
                                    "VLM observation is model-interpreted visual evidence; physical crop integrity "
                                    "is independently audited via content_sha256 + bbox + render_dpi + region_sha256."
                                ),
                            },
                        )
                        vis_map[reg_id] = vis_ev
                        state.evidence_pool[reg_id] = vis_ev
                        ledger.record_delivered([reg_id], pin=True)
                        state.bump_material_epoch()
                        state.findings.latest_action_result = {
                            "action": "inspect_visual_region",
                            "status": "ok",
                            "visual_evidence_id": reg_id,
                            "locator": vis_loc.model_dump(),
                            "visual_observation": ans,
                        }
                        delta, new_ids = f"inspected_visual_region:{reg_id}", [reg_id]
                except Exception as exc:
                    tool_status = "invalid_arg"
                    tool_err = f"{type(exc).__name__}: {exc}"
                    state.findings.latest_action_result = {
                        "action": "inspect_visual_region",
                        "status": "invalid_arg",
                        "error": tool_err,
                    }
                    delta, new_ids = "visual_check_invalid_arg", []
        else:
            delta, new_ids = execute_action(
                state, selection, registered_docs, task=task
            )
            if isinstance(state.findings.latest_action_result, dict):
                st_str = state.findings.latest_action_result.get("status")
                if st_str in {"invalid_id", "version_mismatch"}:
                    tool_status = "invalid_arg"

        if not isinstance(call, AbstainAction):
            tc_id = ctrl.next_tool_call_id()
            state.tool_seq = ctrl.tool_seq
            state.round_tool_call_ids.append(tc_id)
            ledger.record_delivered([oid for oid in new_ids if oid != state.active_version_id])
            call_args = {
                k: v for k, v in call.model_dump(mode="json").items() if k != "action"
            }
            store.record_tool_execution(
                tool_call_id=tc_id,
                study_id=state.study_id,
                edge_id=state.edge.edge_id,
                version_id=active_vid,
                source_request_key=gw_res.request_key,
                tool_name=call.action,
                arguments=call_args,
                returned_material_ids=new_ids[:50],
                estimated_tokens=DEFAULT_TOKEN_ESTIMATOR.estimate(
                    state.findings.latest_action_result or {}
                ),
                status=tool_status,
                error_text=tool_err,
            )

        if (
            state.active_version_id != prev_ver
            and state.active_version_id is not None
        ):
            _register_version_artifacts(
                state,
                state.active_version_id,
                target_work=target_work,
                citing_work=citing_work,
                registered_docs=registered_docs,
                registered_versions=registered_versions,
                target_aliases=target_aliases,
                store=store,
                prebound_references_by_version=prebound_references_by_version,
            )

        if (
            new_ids
            and state.round_index >= current_max_rounds
            and current_max_rounds < state.hard_max_rounds
            and ctrl.remaining_explorer_requests > 0
        ):
            current_max_rounds += 1

        store.append_event_and_edge_state(
            state.study_id,
            source="model",
            edge_id=state.edge.edge_id,
            observed_ids=selection.observed_ids,
            gap=selection.gap,
            action=call.action,
            reason=selection.reason,
            result_ids=new_ids[:20],
            judgment_delta=delta,
            cost={
                "prompt_tokens": gw_res.prompt_tokens,
                "completion_tokens": gw_res.completion_tokens,
                "reused": gw_res.reused_from_store,
            },
            stop_reason=state.stop_reason,
            raw_output_ref=gw_res.request_key,
            source_request_ids=step_req_keys,
            dependent_tool_call_ids=list(state.round_tool_call_ids[-1:]),
            edge_status="in_progress",
            edge_round=state.round_index,
            edge_state_payload={
                "round": state.round_index,
                "action": call.action,
            },
        )

    if state.phase == "EXPLORE" and state.stop_reason is None:
        state.stop_reason = (
            "edge_explorer_budget_exhausted"
            if ctrl.remaining_explorer_requests <= 0 and state.round_index < current_max_rounds
            else "exploration_round_limit_reached"
        )
        if not any(state.banked_approved_by_version.values()) and not any(
            state.terminal_failed_by_version.values()
        ):
            r_reqs, _ = ctrl.snapshot_current_round_links()
            state.decisions.append(
                AcademicDecisionRecord(
                    decision_id=f"dec:{state.edge.edge_id}:limit_halt",
                    edge_id=state.edge.edge_id,
                    version_id=state.active_version_id or "none",
                    verdict="ABSTAIN",
                    reason=f"Explorer halted ({state.stop_reason}) without submitting passing findings.",
                    attempt_ids=r_reqs,
                    tool_call_ids=list(ctrl.all_tool_call_ids),
                )
            )

    # Flush any unresolved `NEEDS_EVIDENCE` proposals into `terminal_failed_by_version`
    # so they are ALWAYS persisted as non-published abstained claims with full audit trails!
    for vid_key, pending_items in list(state.pending_needs_evidence_by_version.items()):
        if not pending_items:
            continue
        approved_fps = {x.fingerprint for x in state.banked_approved_by_version.get(vid_key, [])}
        term_bucket = state.terminal_failed_by_version.setdefault(vid_key, [])
        term_fps = {x.fingerprint for x in term_bucket}
        for p_item in pending_items:
            if p_item.fingerprint not in approved_fps and p_item.fingerprint not in term_fps:
                term_bucket.append(p_item)
                term_fps.add(p_item.fingerprint)
        state.pending_needs_evidence_by_version[vid_key] = []

    if state.phase in {"EXPLORE", "FINALIZE"}:
        state.phase = (
            "VERIFY"
            if any(state.banked_approved_by_version.values())
            or any(state.terminal_failed_by_version.values())
            else "FINALIZE"
        )


async def verify_proposals(
    *,
    state: EdgeReviewState,
    task: ReadingTaskSpec,
    target_evidences: Sequence[Evidence],
    target_aliases: Sequence[str],
    target_generic_mechs: Sequence[str],
    registered_docs: dict[str, ParsedDocumentIndex],
    gateway: OpenAICompatibleGateway,
    store: StudyStore,
    enable_l4_verifier: bool = True,
    verifier_gateway: OpenAICompatibleGateway | None = None,
    enable_directed_gap_followup: bool = True,
    allow_exploration_tools: bool = True,
) -> None:
    """Verify banked L2/L3-passing proposals for the final active version via L4 and materialize failed claims."""
    if state.phase != "VERIFY" or state.active_version_id is None:
        return

    ctrl = state.get_budget_controller()
    eff_l4_gateway = verifier_gateway or gateway
    active_vid = state.active_version_id
    active_doc = registered_docs[active_vid]
    active_ws = state.version_workspaces.get_or_create(active_vid)
    binding = active_ws.binding or bind_target_references(
        active_doc, target_work=task.target_work
    )
    neutral_markers = format_neutral_target_markers(binding)
    effective_aliases = [*target_aliases, *task.discovered_aliases]
    sub_reqs = list(state.submit_request_keys_by_version.get(active_vid, []))
    if not sub_reqs and ctrl.last_request_key:
        sub_reqs = [ctrl.last_request_key]

    target_contrib_ev_ids = [
        ev.evidence_id
        for ev in target_evidences
        if ev.kind == "work_contribution"
    ]
    target_date_ev_ids = [
        ev.evidence_id for ev in target_evidences if ev.kind == "date"
    ]
    ver_date_ev_id = state.version_date_ev_by_version.get(active_vid)

    already_verified_fps = set(
        state.verified_claim_fingerprints_by_version.setdefault(active_vid, [])
    )
    l4_followup_gaps: list[str] = []
    remaining_bank_after_l4_followup: list[AdjudicatedProposal] = []
    can_l4_followup = (
        enable_directed_gap_followup
        and allow_exploration_tools
        and not state.l4_followup_used
        and state.round_index < state.hard_max_rounds
        and ctrl.remaining_explorer_requests > 0
    )

    claim_seq = len(state.candidate_claims)
    for adj in state.banked_approved_by_version.get(active_vid, []):
        if adj.fingerprint in already_verified_fps:
            remaining_bank_after_l4_followup.append(adj)
            continue
        claim_seq += 1
        claim_id = f"claim:{state.edge.edge_id}:{claim_seq}"
        claim_l4_keys: list[str] = []
        claim_obj = await verify_and_materialize_approved_proposal(
            study_id=state.study_id,
            edge=state.edge,
            claim_id=claim_id,
            claim_index=claim_seq,
            adj=adj,
            doc=active_doc,
            evidence_pool=state.evidence_pool,
            target_contrib_ev_ids=target_contrib_ev_ids,
            target_date_ev_ids=target_date_ev_ids,
            ver_date_ev_id=ver_date_ev_id,
            target_in_text_markers=neutral_markers,
            target_exclusive_aliases=effective_aliases,
            non_exclusive_generic_mechanisms=target_generic_mechs,
            gateway=eff_l4_gateway,
            store=store,
            enable_l4_verifier=enable_l4_verifier,
            budget_controller=ctrl,
            l4_request_keys_out=claim_l4_keys,
        )
        l4_recs = [r for r in claim_obj.review if r.layer == "L4_semantic"]
        if (
            can_l4_followup
            and l4_recs
            and enable_l4_verifier
            and l4_recs[-1].verdict == "NEEDS_EVIDENCE"
        ):
            claim_seq -= 1
            last_l4_ne = l4_recs[-1]
            gap_txt = (
                f"L4 independent semantic review requested additional evidence for {adj.proposal_id} "
                f"({adj.proposal.action} on {adj.proposal.object!r}): {last_l4_ne.reason}"
            )
            l4_followup_gaps.append(gap_txt)
            ne_copy = adj.model_copy(
                update={
                    "verdict": "NEEDS_EVIDENCE",
                    "gap_message": gap_txt,
                }
            )
            state.pending_needs_evidence_by_version.setdefault(active_vid, []).append(ne_copy)
            state.decisions.append(
                AcademicDecisionRecord(
                    decision_id=f"dec:{adj.proposal_id}:l4_followup",
                    edge_id=state.edge.edge_id,
                    version_id=active_vid,
                    verdict="NEEDS_EVIDENCE",
                    reason=gap_txt,
                    risk_flags=list(adj.l3_risk_flags),
                    attempt_ids=list(dict.fromkeys([*sub_reqs, *claim_l4_keys])),
                    tool_call_ids=list(ctrl.all_tool_call_ids),
                )
            )
            continue

        already_verified_fps.add(adj.fingerprint)
        state.verified_claim_fingerprints_by_version[active_vid].append(adj.fingerprint)
        remaining_bank_after_l4_followup.append(adj)
        state.candidate_claims.append(claim_obj)

        l4_recs = [r for r in claim_obj.review if r.layer == "L4_semantic"]
        if l4_recs and enable_l4_verifier and l4_recs[-1].check_name != "experiment_l4_disabled":
            last_l4 = l4_recs[-1]
            if last_l4.verdict == "SUPPORTED":
                dec_verdict: Literal["PASS", "REJECT", "ABSTAIN"] = "PASS"
                dec_reason = last_l4.reason
            elif last_l4.verdict == "CONTRADICTED":
                dec_verdict = "REJECT"
                dec_reason = f"L4=CONTRADICTED: {last_l4.reason}"
            else:
                dec_verdict = "ABSTAIN"
                dec_reason = f"L4={last_l4.verdict}: {last_l4.reason}"
        else:
            dec_verdict = "PASS"
            dec_reason = "Passed deterministic L2/L3 verification and proof obligations"

        dec_attempts = list(dict.fromkeys([*sub_reqs, *claim_l4_keys]))
        state.decisions.append(
            AcademicDecisionRecord(
                decision_id=f"dec:{claim_id}",
                edge_id=state.edge.edge_id,
                version_id=active_vid,
                verdict=dec_verdict,
                reason=dec_reason,
                risk_flags=list(adj.l3_risk_flags),
                attempt_ids=dec_attempts,
                tool_call_ids=list(ctrl.all_tool_call_ids),
            )
        )
        if dec_verdict == "PASS":
            out_prop = adj.proposal
            if adj.resolved_reference_entry_ids and not out_prop.reference_entry_ids:
                out_prop = out_prop.model_copy(
                    update={"reference_entry_ids": list(adj.resolved_reference_entry_ids)}
                )
            if claim_obj.scope != out_prop.scope or claim_obj.text != out_prop.text:
                out_prop = out_prop.model_copy(
                    update={
                        "action": claim_obj.action,
                        "sentiment": claim_obj.sentiment,
                        "sentiment_target": claim_obj.sentiment_target,
                        "scope": claim_obj.scope,
                        "text": claim_obj.text,
                        "semantics": claim_obj.semantics,
                    }
                )
            state.approved_proposals_out.append(out_prop)
            if adj.resolved_bundle is not None:
                state.resolved_bundles_out.append(adj.resolved_bundle)

    if l4_followup_gaps:
        state.banked_approved_by_version[active_vid] = remaining_bank_after_l4_followup
        state.l4_followup_used = True
        state.pending_followup_active = True
        state.stop_reason = None
        state.findings.open_gaps = list(l4_followup_gaps)
        state.findings.latest_action_result = {
            "action": "l4_needs_evidence_followup",
            "status": "needs_evidence",
            "open_gaps": list(l4_followup_gaps),
            "note": (
                "Independent L4 semantic verifier identified a resolvable evidence gap. "
                "Read/attach missing supporting material, restrict scope, or withdraw; the verifier never auto-attaches evidence."
            ),
        }
        state.phase = "EXPLORE"
        return

    for failed_adj in state.terminal_failed_by_version.get(active_vid, []):
        claim_seq += 1
        claim_id = f"claim:{state.edge.edge_id}:{claim_seq}"
        state.candidate_claims.append(
            materialize_non_published_claim(
                claim_id=claim_id,
                edge_id=state.edge.edge_id,
                adj=failed_adj,
            )
        )
        term_verdict: Literal["REJECT", "ABSTAIN"] = (
            "REJECT" if failed_adj.verdict == "REJECT" else "ABSTAIN"
        )
        state.decisions.append(
            AcademicDecisionRecord(
                decision_id=f"dec:{claim_id}",
                edge_id=state.edge.edge_id,
                version_id=active_vid,
                verdict=term_verdict,
                reason=failed_adj.gap_message or f"Deterministic L2/L3 {failed_adj.verdict}",
                risk_flags=list(failed_adj.l3_risk_flags),
                directed_gap=failed_adj.directed_gap,
                attempt_ids=list(sub_reqs),
                tool_call_ids=list(ctrl.all_tool_call_ids),
            )
        )

    state.candidate_claims = merge_claims_with_alternative_dnf_support_sets(
        state.candidate_claims
    )
    state.phase = "FINALIZE"


def finalize_edge(
    *,
    state: EdgeReviewState,
    target_work: Work,
    citing_work: Work,
    registered_docs: dict[str, ParsedDocumentIndex],
    registered_versions: dict[str, WorkVersion],
    store: StudyStore,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
    excluded_scholar_names: Sequence[str] = (),
    enable_l4_verifier: bool = True,
) -> EdgeInvestigationOutcome:
    """Run isolated author/honor verification and deterministic L5 offline publication."""
    assert state.active_version_id is not None
    active_vid = state.active_version_id
    active_doc = registered_docs[active_vid]
    ver_date_ev_id = state.version_date_ev_by_version.get(active_vid)

    citing_ver_obj = registered_versions.get(
        active_vid,
        WorkVersion(version_id=active_vid, work_id=citing_work.work_id),
    )
    person_evs, person_attrs, identity_audit = audit_person_attributions_for_version(
        edge=state.edge,
        citing_work=citing_work,
        citing_version=citing_ver_obj,
        doc=active_doc,
        version_date_evidence_id=ver_date_ev_id,
        honor_registry=honor_registry,
        extra_Requested_names=state.requested_person_checks,
        excluded_scholar_names=excluded_scholar_names,
    )
    for pev in person_evs:
        state.evidence_pool[pev.evidence_id] = pev
    state.candidate_attributions.extend(person_attrs)

    state.candidate_report_items.extend(
        derive_atomic_report_items(
            state.candidate_claims,
            state.candidate_attributions,
            {state.edge.edge_id: state.edge},
        )
    )

    pub_policy = PublicationPolicy(
        require_l4_for_strong_claims=enable_l4_verifier,
        enforce_semantics_projection_consistency=True,
        require_authoritative_semantics=True,
    )
    pub_result = evaluate(
        state.candidate_claims,
        list(state.evidence_pool.values()),
        pub_policy,
        attributions=state.candidate_attributions,
        report_items=state.candidate_report_items,
        edges=[state.edge],
        versions=list(registered_versions.values()),
    )

    ctrl = state.get_budget_controller()
    final_stop = state.stop_reason or "completed"
    state.edge.review_status = (
        "completed" if pub_result.published_claim_ids else "abstained"
    )
    state.edge.stop_reason = final_stop
    state.phase = "DONE"

    edge_source_reqs = list(
        dict.fromkeys(
            [
                *ctrl.all_request_keys,
                *(aid for dec in state.decisions for aid in dec.attempt_ids),
            ]
        )
    )
    store.append_event_and_edge_state(
        state.study_id,
        source="rule",
        edge_id=state.edge.edge_id,
        action="finalize_l5_publication",
        reason=(
            f"Offline L5 finalized: published_claims={len(pub_result.published_claim_ids)}, "
            f"published_attributions={len(pub_result.published_attribution_ids)}"
        ),
        result_ids=pub_result.all_published_ids,
        judgment_delta=f"status={state.edge.review_status}",
        stop_reason=final_stop,
        raw_output_ref=(edge_source_reqs[-1] if edge_source_reqs else None),
        source_request_ids=edge_source_reqs,
        dependent_tool_call_ids=list(ctrl.all_tool_call_ids),
        edge_status=state.edge.review_status,
        edge_round=state.round_index,
        edge_state_payload={
            "published_claims": pub_result.published_claim_ids,
            "published_attributions": pub_result.published_attribution_ids,
            "stop_reason": final_stop,
            "budget_summary": ctrl.to_summary_dict(),
        },
    )

    stored_tools = store.list_tool_executions(
        state.study_id, edge_id=state.edge.edge_id
    )
    tool_recs = [
        ToolExecutionRecord(
            tool_call_id=t.tool_call_id,
            source_request_key=t.source_request_key,
            tool_name=t.tool_name,
            arguments=t.arguments,
            returned_material_ids=t.returned_material_ids,
            estimated_tokens=t.estimated_tokens,
            status=t.status,
            error_text=t.error_text,
        )
        for t in stored_tools
    ]
    stored_reqs = store.list_llm_requests(
        state.study_id, edge_id=state.edge.edge_id
    )
    attempt_recs = [
        ModelAttemptRecord(
            attempt_id=r.request_key,
            request_key=r.request_key,
            role=(
                r.role
                if r.role
                in {
                    "explorer",
                    "l4_falsifier",
                    "person_verifier",
                    "visual_verifier",
                    "report_synthesizer",
                    "gateway_probe",
                }
                else "explorer"
            ),  # type: ignore[arg-type]
            status=(
                "completed"
                if r.status == "completed"
                else (
                    "needs_reconciliation"
                    if r.status == "needs_reconciliation"
                    else (
                        "in_flight"
                        if r.status == "in_flight"
                        else "http_error"
                    )
                )
            ),
            status_code=(200 if r.status == "completed" else (429 if r.outcome_kind == "rate_limited" else None)),
            prompt_tokens=r.prompt_tokens,
            completion_tokens=r.completion_tokens,
            finish_reason=r.finish_reason,
        )
        for r in stored_reqs
    ]

    identity_audit.verified_honor_count = len(pub_result.published_attribution_ids)
    state.edge.identity_audit = identity_audit.model_dump(mode="json")
    return EdgeInvestigationOutcome(
        edge=state.edge,
        evidence=list(state.evidence_pool.values()),
        claims=pub_result.claims,
        attributions=pub_result.attributions,
        report_items=pub_result.report_items,
        publication=pub_result,
        rounds_executed=state.round_index,
        stop_reason=final_stop,
        identity_audit=identity_audit,
        decisions=list(state.decisions),
        tool_executions=tool_recs,
        model_attempts=attempt_recs,
        approved_proposals=list(state.approved_proposals_out),
        resolved_bundles=list(state.resolved_bundles_out),
        material_ledger=state.get_active_ledger(),
        budget_summary=ctrl.to_summary_dict(),
    )


async def investigate_edge(
    *,
    study_id: str,
    edge: CitationEdge,
    target_work: Work,
    citing_work: Work,
    contributions: Sequence[Contribution],
    target_evidences: Sequence[Evidence],
    registered_docs: dict[str, ParsedDocumentIndex],
    registered_versions: dict[str, WorkVersion],
    gateway: OpenAICompatibleGateway,
    store: StudyStore,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
    excluded_scholar_names: Sequence[str] = (),
    soft_rounds: int = 3,
    hard_max_rounds: int = 6,
    max_explorer_requests: int | None = None,
    max_l4_requests: int = 8,
    budget_controller: EdgeBudgetController | None = None,
    short_doc_char_threshold: int = 75000,
    max_anchor_previews_override: int | None = None,
    static_equal_budget_tokens: int | None = None,
    allow_exploration_tools: bool = True,
    enable_directed_gap_followup: bool = True,
    enable_l3_semantic_checks: bool = True,
    enable_l4_verifier: bool = True,
    verifier_gateway: OpenAICompatibleGateway | None = None,
    enable_level_c_visual: bool = False,
    vision_model_name: str = "qwen3.8-27b",
    pdf_paths_by_version: dict[str, Path] | None = None,
    initial_user_prompt_override: str | None = None,
    initial_material_ledger: MaterialLedger | None = None,
    prebound_references_by_version: dict[str, TargetReferenceBinding] | None = None,
    precomputed_layout_overlays_by_version: dict[str, LevelBLayoutOverlay] | None = None,
) -> EdgeInvestigationOutcome:
    """Single Authoritative Citation Investigation Runner (`prepare` -> `explore` -> `verify` -> `finalize`)."""
    eff_max_explorer = (
        max_explorer_requests
        if max_explorer_requests is not None
        else (2 if not allow_exploration_tools else max(1, hard_max_rounds + 1))
    )
    state, task, target_aliases, target_generic_mechs, early_outcome = (
        prepare_edge(
            study_id=study_id,
            edge=edge,
            target_work=target_work,
            citing_work=citing_work,
            contributions=contributions,
            target_evidences=target_evidences,
            registered_docs=registered_docs,
            registered_versions=registered_versions,
            store=store,
            soft_rounds=soft_rounds,
            hard_max_rounds=hard_max_rounds,
            max_explorer_requests=eff_max_explorer,
            max_l4_requests=max_l4_requests,
            budget_controller=budget_controller,
            initial_material_ledger=initial_material_ledger,
            prebound_references_by_version=prebound_references_by_version,
            precomputed_layout_overlays_by_version=precomputed_layout_overlays_by_version,
        )
    )
    if early_outcome is not None:
        return early_outcome

    for _pass_idx in range(2):
        if state.phase == "EXPLORE":
            await explore_edge(
                state=state,
                task=task,
                target_work=target_work,
                citing_work=citing_work,
                target_aliases=target_aliases,
                registered_docs=registered_docs,
                registered_versions=registered_versions,
                gateway=gateway,
                store=store,
                short_doc_char_threshold=short_doc_char_threshold,
                max_anchor_previews_override=max_anchor_previews_override,
                static_equal_budget_tokens=static_equal_budget_tokens,
                allow_exploration_tools=allow_exploration_tools,
                enable_directed_gap_followup=enable_directed_gap_followup,
                enable_l3_semantic_checks=enable_l3_semantic_checks,
                enable_level_c_visual=enable_level_c_visual,
                vision_model_name=vision_model_name,
                pdf_paths_by_version=pdf_paths_by_version,
                initial_user_prompt_override=(
                    initial_user_prompt_override if _pass_idx == 0 else None
                ),
                prebound_references_by_version=prebound_references_by_version,
            )
        if state.phase == "VERIFY":
            await verify_proposals(
                state=state,
                task=task,
                target_evidences=target_evidences,
                target_aliases=target_aliases,
                target_generic_mechs=target_generic_mechs,
                registered_docs=registered_docs,
                gateway=gateway,
                store=store,
                enable_l4_verifier=enable_l4_verifier,
                verifier_gateway=verifier_gateway,
                enable_directed_gap_followup=enable_directed_gap_followup,
                allow_exploration_tools=allow_exploration_tools,
            )
        if state.phase != "EXPLORE":
            break
    if not enable_l3_semantic_checks:
        for c_obj in state.candidate_claims:
            c_obj.experiment_unverified = True

    return finalize_edge(
        state=state,
        target_work=target_work,
        citing_work=citing_work,
        registered_docs=registered_docs,
        registered_versions=registered_versions,
        store=store,
        honor_registry=honor_registry,
        excluded_scholar_names=excluded_scholar_names,
        enable_l4_verifier=enable_l4_verifier,
    )
