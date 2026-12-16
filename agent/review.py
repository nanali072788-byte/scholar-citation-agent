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

from pydantic import Field, model_validator

from backend.storage import ROOT as REPO_ROOT

from .biblio import (
    ReadingFindingsState,
    TargetReferenceBinding,
    VersionWorkspaceRegistry,
    text_mentions_any_alias,
)
from .context import (
    ContextAssembly,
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
    evaluate,
)
from .reading import (
    ParsedDocumentIndex,
    bind_target_references,
    locate_exact_quote,
    read,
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
from .store import StudyStore
from .verification import (
    AdjudicatedProposal,
    L4_DEBIASED_SYSTEM_PROMPT,
    ProposalAdjudicationVerdict,
    adjudicate_submitted_proposals,
    format_neutral_target_markers,
    materialize_non_published_claim,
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
       "subject": "<specific system, section, or survey discussion in citing paper>",
       "action": "adopt | extend | evaluate | compare | reuse_resource | background | critique | mention",
       "object": "<specific target method/model/dataset/contribution>",
       "scope": "<exact conditions, baseline setup, modifications, or metric scope>",
       "sentiment": "positive | neutral | negative | mixed | descriptive",
       "sentiment_target": "<explicit target of evaluation; required if sentiment is 'positive', else null>",
       "text": "<concise Chinese (中文) factual summary strictly within what the selected sentences prove>",
       "sentence_ids": ["S_p43_011"],
       "reference_entry_ids": ["REF_p87_261"],
       "limiting_sentence_ids": [],
       "explanation": "<brief grounding note>"
     }
   ]}
8. {"action": "abstain", "unresolved_gap": "<specific reason why evidence is insufficient>"}

STRICT ACADEMIC & DELIVERY-MODE RULES:
- Cite ONLY `version_id`, `sentence_id`, `paragraph_id`, `caption_id`, and `entry_id` values actually delivered in your current context. NEVER guess or invent IDs, URLs, or file paths.
- DELIVERY-MODE ROUTING:
  * When `delivery_mode == "full_short_document"`: ALL body sentences (`full_sentences`), `captions`, `references`, and `explicit_anchor_sentence_ids` are ALREADY provided in full. Read `full_sentences` directly around `explicit_anchor_sentence_ids` and target-exclusive `aliases`, then call `submit` (or `abstain`) immediately in round 1.
  * When `delivery_mode == "structured_long_document"`: Only the outline, captions, and anchor previews are initially shown. If you see a grouped intro citation, `unread_explicit_anchor_ids`, or promising method/experiment/appendix sections, call `search_document` or `read_passages` before concluding!
- TARGET ANCHOR GROUNDING & GENERIC MECHANISM DISTINCTION:
  * Every submitted proposal's `sentence_ids` MUST cite the target's bound reference marker (from `reference_binding.matched_ref_numbers` / `matched_author_year_keys`) OR explicitly mention the target's exclusive `name` / `aliases` (or be immediately adjacent within the same paragraph via clear coreference).
  * NEVER treat `generic_mechanisms` (e.g. `DiT`, `Diffusion Transformer`, `Flow Matching`, `ConvNeXt`, `POMDP`, `GNN`, `Transformer`) as proof of adopting/extending the target paper!
- ACTION TAXONOMY BOUNDARIES (`adopt` vs `extend` vs `reuse_resource` vs `compare` vs `evaluate` vs `critique` vs `mention` vs `background`):
  * PARENTHETICAL EXAMPLES ARE NOT ADOPTION: Listing interchangeable tools (e.g. `"(e.g., F5-TTS [20], MeloTTS [154])"`) without experimental deployment is `mention` or `background`, NEVER `adopt`.
  * RESOURCE REUSE vs ADOPTION: Reusing a dataset, evaluation protocol, or generated audio samples without adopting the algorithm/architecture is `reuse_resource`, NEVER `adopt`.
  * MODIFIED EXPERIMENTAL BASELINES: Adapting the target with structural changes inside `Baselines` to benchmark a task is `compare` (include modification sentences in `sentence_ids` or `limiting_sentence_ids`), NEVER unmodified `adopt`.
  * Grouped/range citations without differentiating the target support `background` (or class-level `compare`), NEVER `adopt` or `extend`.
- A single citing paper can have MULTIPLE distinct uses; submit one proposal per distinct supported role.
- Whenever `sentiment` is `"positive"`, provide a non-empty `sentiment_target`. Never expand Chinese `text` beyond what `(action, scope, sentiment, sentiment_target)` and the raw sentences prove!
- Proposal `text` MUST always be written in Simplified Chinese (简体中文).
"""


# ---------------------------------------------------------------------------
# 3. Edge Review State & Investigation Context
# ---------------------------------------------------------------------------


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
    action_history_signatures: list[str] = Field(default_factory=list)
    requested_person_checks: list[str] = Field(default_factory=list)
    pending_proposals: list[CandidateClaimProposal] = Field(default_factory=list)
    evidence_pool: dict[str, Evidence] = Field(default_factory=dict)
    candidate_claims: list[Claim] = Field(default_factory=list)
    candidate_attributions: list[PersonAttribution] = Field(default_factory=list)
    candidate_report_items: list[ReportItem] = Field(default_factory=list)
    l3_retry_used: bool = False
    l4_scope_restrict_used: bool = False
    stop_reason: str | None = None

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
        return self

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


# ---------------------------------------------------------------------------
# 4. Action Validator & `execute_action` (`step_reading_action`)
# ---------------------------------------------------------------------------


def _build_action_id_validator(
    registered_docs: dict[str, ParsedDocumentIndex],
    active_version_id: str,
    *,
    allow_exploration_tools: bool = True,
):
    doc = registered_docs[active_version_id]
    valid_sids = {s.sentence_id for s in doc.sentences}
    valid_pids = {p.paragraph_id for p in doc.paragraphs}
    valid_cids = {c.caption_id for c in doc.captions}
    valid_rids = {r.entry_id for r in doc.references}
    all_passage_ids = valid_sids | valid_pids | valid_cids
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
        if isinstance(
            call,
            (
                InspectOutlineAction,
                SearchDocumentAction,
                ReadPassagesAction,
                InspectReferenceAction,
                SubmitAction,
            ),
        ):
            if call.version_id != active_version_id:
                return (
                    f"Action version_id {call.version_id!r} != active version {active_version_id!r}. "
                    "Use request_version first if switching to another registered version."
                )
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
        if isinstance(call, SubmitAction):
            for idx, prop in enumerate(call.proposals):
                bad_s = [sid for sid in prop.sentence_ids if sid not in valid_sids]
                if bad_s:
                    return f"Proposal[{idx}] references unknown sentence_ids: {bad_s}"
                bad_ls = [
                    sid
                    for sid in prop.limiting_sentence_ids
                    if sid not in valid_sids
                ]
                if bad_ls:
                    return f"Proposal[{idx}] references unknown limiting_sentence_ids: {bad_ls}"
                bad_r = [
                    rid
                    for rid in prop.reference_entry_ids
                    if rid not in valid_rids
                ]
                if bad_r:
                    return f"Proposal[{idx}] references unknown reference_entry_ids: {bad_r}"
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
    state.findings.latest_action_result = res.model_dump()

    new_ids: list[str] = []
    valid_sids = {s.sentence_id for s in doc.sentences}
    valid_cids = {c.caption_id for c in doc.captions}
    valid_rids = {r.entry_id for r in doc.references}

    sids_added: list[str] = []
    cids_added: list[str] = []
    rids_added: list[str] = []

    for oid in res.observed_ids:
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
) -> tuple[ParsedDocumentIndex, TargetReferenceBinding, str | None]:
    """Bind target references and register reference/date `Evidence` strictly in `ver_id`'s workspace."""
    state.switch_active_version(ver_id)
    doc_obj = registered_docs[ver_id]
    bind = bind_target_references(doc_obj, target_work=target_work)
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
) -> tuple[EdgeReviewState, ReadingTaskSpec, list[str], list[str], EdgeInvestigationOutcome | None]:
    """Initialize per-edge state; halt deterministically with 0 strong claims when fulltext is missing."""
    state = EdgeReviewState(
        study_id=study_id,
        edge=edge.model_copy(deep=True),
        active_version_id=(
            next(iter(registered_docs.keys())) if registered_docs else None
        ),
        soft_rounds=soft_rounds,
        hard_max_rounds=hard_max_rounds,
    )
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
        )
        return state, task, target_aliases, target_generic_mechs, early_outcome

    _register_version_artifacts(
        state,
        state.active_version_id,
        target_work=target_work,
        citing_work=citing_work,
        registered_docs=registered_docs,
        registered_versions=registered_versions,
    )
    state.phase = "EXPLORE"
    return state, task, target_aliases, target_generic_mechs, None


def resolve_evidence_gaps(
    *,
    state: EdgeReviewState,
    needs_evidence_items: Sequence[AdjudicatedProposal],
    current_max_rounds: int,
    can_follow_up: bool,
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
        item.gap_message or f"{item.proposal_id}: NEEDS_EVIDENCE"
        for item in needs_evidence_items
    ]

    if can_follow_up:
        state.l3_retry_used = True
        state.pending_needs_evidence_by_version[vid] = list(needs_evidence_items)
        new_max_rounds = min(
            state.hard_max_rounds, max(current_max_rounds, state.round_index + 2)
        )
        state.findings.open_gaps = gaps
        state.findings.latest_action_result = {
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
    allow_exploration_tools: bool = True,
) -> None:
    """Run the bounded exploration & per-proposal L2/L3 submission loop."""
    current_max_rounds = 1 if not allow_exploration_tools else state.soft_rounds

    while state.phase == "EXPLORE" and state.round_index < current_max_rounds:
        state.round_index += 1
        assert state.active_version_id is not None
        active_vid = state.active_version_id
        active_doc = registered_docs[active_vid]

        snap_budget = store.get_budget_snapshot(state.study_id)
        cfg_budget = store.get_budget_config(state.study_id)
        rem_reqs = max(
            0,
            cfg_budget.max_llm_requests
            - cfg_budget.reserved_l4_review_requests
            - cfg_budget.reserved_report_synthesis_requests
            - snap_budget.used_requests,
        )
        rem_in_tokens = max(
            1024, cfg_budget.max_input_tokens - snap_budget.used_input_tokens
        )

        ctx_asm: ContextAssembly = assemble_context(
            task,
            active_doc,
            state.findings,
            ReadingContextBudget(
                remaining_rounds=max(
                    0, current_max_rounds - state.round_index + 1
                ),
                remaining_llm_requests=rem_reqs,
                remaining_input_tokens=rem_in_tokens,
                short_doc_char_threshold=short_doc_char_threshold,
                max_anchor_previews=max_anchor_previews_override or 25,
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

        sys_prompt = EXPLORER_SYSTEM_PROMPT
        if not allow_exploration_tools:
            sys_prompt += (
                "\nSTATIC WINDOW EXPERIMENT MODE: Exploration tools (`search_document`, "
                "`read_passages`, `inspect_outline`, `inspect_reference`, `request_version`) "
                "are DISABLED. You MUST output ONLY `submit` or `abstain` based strictly on "
                "the delivered sentences."
            )

        messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    "Review the academic citation context below and output ONLY one valid "
                    'ActionSelection JSON object (with required key "call"):\n\n'
                    + json.dumps(
                        ctx_asm.payload,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                ),
            },
        ]

        id_validator = _build_action_id_validator(
            registered_docs,
            active_vid,
            allow_exploration_tools=allow_exploration_tools,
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
        )

        if not gw_res.ok or gw_res.parsed is None:
            state.stop_reason = f"gateway_halt:{gw_res.outcome_kind}"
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
            state.pending_needs_evidence_by_version[active_vid] = []
            can_follow_up = (
                allow_exploration_tools
                and not state.l3_retry_used
                and state.round_index < state.hard_max_rounds
            )
            effective_aliases = [*target_aliases, *task.discovered_aliases]
            batch_adj = adjudicate_submitted_proposals(
                call.proposals,
                doc=active_doc,
                binding=state.findings.binding,
                delivered_sentence_ids=set(state.findings.delivered_sentence_ids),
                read_sentence_ids=set(state.findings.read_sentence_ids),
                target_aliases=effective_aliases,
                can_request_followup=can_follow_up,
                failed_fingerprints_at_epoch=state.failed_fingerprints_by_version_epoch.get(
                    state.current_epoch_key()
                ),
                round_index=state.round_index,
            )

            # 1. Bank passing / reviewable proposals immediately so they are NEVER lost!
            bank = state.banked_approved_by_version.setdefault(active_vid, [])
            bank_fps = {b.fingerprint for b in bank}
            for approved_item in batch_adj.ready_for_l4:
                if approved_item.fingerprint not in bank_fps:
                    bank.append(approved_item)
                    bank_fps.add(approved_item.fingerprint)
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
                )
                if scheduled:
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

        # Non-submit action
        prev_ver = state.active_version_id
        delta, new_ids = execute_action(
            state, selection, registered_docs, task=task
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
            )

        if (
            new_ids
            and state.round_index >= current_max_rounds
            and current_max_rounds < state.hard_max_rounds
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
            edge_status="in_progress",
            edge_round=state.round_index,
            edge_state_payload={
                "round": state.round_index,
                "action": call.action,
            },
        )

    if state.phase == "EXPLORE" and state.stop_reason is None:
        state.stop_reason = "exploration_round_limit_reached"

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
) -> None:
    """Verify banked L2/L3-passing proposals for the final active version via L4 and materialize failed claims."""
    if state.phase != "VERIFY" or state.active_version_id is None:
        return

    active_vid = state.active_version_id
    active_doc = registered_docs[active_vid]
    active_ws = state.version_workspaces.get_or_create(active_vid)
    binding = active_ws.binding or bind_target_references(
        active_doc, target_work=task.target_work
    )
    neutral_markers = format_neutral_target_markers(binding)
    effective_aliases = [*target_aliases, *task.discovered_aliases]

    target_contrib_ev_ids = [
        ev.evidence_id
        for ev in target_evidences
        if ev.kind == "work_contribution"
    ]
    target_date_ev_ids = [
        ev.evidence_id for ev in target_evidences if ev.kind == "date"
    ]
    ver_date_ev_id = state.version_date_ev_by_version.get(active_vid)

    claim_seq = 0
    for adj in state.banked_approved_by_version.get(active_vid, []):
        claim_seq += 1
        claim_id = f"claim:{state.edge.edge_id}:{claim_seq}"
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
            gateway=gateway,
            store=store,
            enable_l4_verifier=enable_l4_verifier,
        )
        state.candidate_claims.append(claim_obj)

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

    for c in state.candidate_claims:
        if c.support_sets:
            state.candidate_report_items.append(
                ReportItem(
                    item_id=f"item:{c.claim_id}",
                    edge_id=state.edge.edge_id,
                    target_work_id=target_work.work_id,
                    citing_work_id=citing_work.work_id,
                    kind="claim_statement",
                    text=c.text,
                    claim_ids=[c.claim_id],
                    evidence_ids=list(c.support_sets[0]),
                    support_sets=c.support_sets,
                )
            )
    for a in state.candidate_attributions:
        if a.text:
            state.candidate_report_items.append(
                ReportItem(
                    item_id=f"item:{a.attribution_id}",
                    edge_id=state.edge.edge_id,
                    target_work_id=target_work.work_id,
                    citing_work_id=citing_work.work_id,
                    kind="attribution_statement",
                    text=a.text,
                    attribution_ids=[a.attribution_id],
                    evidence_ids=list(a.evidence_ids),
                    support_sets=a.support_sets,
                )
            )

    pub_policy = PublicationPolicy(
        require_l4_for_strong_claims=enable_l4_verifier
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

    final_stop = state.stop_reason or "completed"
    state.edge.review_status = (
        "completed" if pub_result.published_claim_ids else "abstained"
    )
    state.edge.stop_reason = final_stop
    state.phase = "DONE"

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
        edge_status=state.edge.review_status,
        edge_round=state.round_index,
        edge_state_payload={
            "published_claims": pub_result.published_claim_ids,
            "published_attributions": pub_result.published_attribution_ids,
            "stop_reason": final_stop,
        },
    )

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
    short_doc_char_threshold: int = 75000,
    max_anchor_previews_override: int | None = None,
    allow_exploration_tools: bool = True,
    enable_l4_verifier: bool = True,
) -> EdgeInvestigationOutcome:
    """Coordinate `prepare_edge` -> `explore_edge` -> `verify_proposals` -> `finalize_edge`."""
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
        )
    )
    if early_outcome is not None:
        return early_outcome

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
        allow_exploration_tools=allow_exploration_tools,
    )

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
    )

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
