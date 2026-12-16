"""Bounded single-edge state machine, L1–L5 verification, person check, and L4 falsification.

Core principles:
1. Loose exploration, open understanding, strict publication:
   - Model chooses among the 8 registered actions (`inspect_outline`, `search_document`,
     `read_passages`, `inspect_reference`, `request_version`, `verify_person`, `submit`, `abstain`).
   - Arbitrary URLs, filesystem paths, unregistered actions, and forged IDs are rejected.
   - Code slices exact `[char_start, char_end)` quotes from `normalized_page_text`; the model only
     references `sentence_ids` and `reference_entry_ids`.
2. L3 Attribution guards:
   - Grouped citations (`[11, 12, 2]`, `[7]–[9]`, `(A, 2017; B, 2018)`) without specific target
     method text cannot independently establish adoption/evaluation -> triggers `NEEDS_EVIDENCE`.
   - Whole-paper `background` judgment is blocked if unread explicit anchors remain in other sections.
3. L4 Independent Debiased Proposition Falsification:
   - Separate model call receiving ONLY neutral structured proposition + raw numbered sentences.
   - Hides initial review explanation, target scholar identity, and citing author honors.
   - Outputs `SUPPORTED | CONTRADICTED | AMBIGUOUS | INSUFFICIENT_CONTEXT` + optional counterexample.
   - On unresolved L4 ambiguity without new material, narrows scope once (`RESTRICT_SCOPE`) or
     abstains (`ABSTAIN`) — never loops rewriting until agreement.
4. Content vs. Person isolation:
   - `PersonAttribution` is verified after/outside content reading against version byline +
     authoritative honor source + award year vs. version year.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Literal, Sequence
import unicodedata

from pydantic import Field, model_validator

from backend.storage import ROOT as REPO_ROOT

from .biblio import VersionWorkspaceRegistry
from .gateway import OpenAICompatibleGateway
from .publication import (
    POSITIVE_SUBSTANTIVE_ACTIONS,
    PublicationPolicy,
    PublicationResult,
    SUBSTANTIVE_CLAIM_ACTIONS,
    evaluate,
)
from .reading import (
    ParsedDocumentIndex,
    ReadingContextBudget,
    ReadingFindingsState,
    ReadingTaskSpec,
    TargetReferenceBinding,
    bind_target_references,
    build_context,
    evidence_from_sentence_ids,
    evidences_from_sentence_ids,
    find_explicit_anchor_sentences,
    locate_exact_quote,
    read,
    text_mentions_any_alias,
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
    L4DebiasedProposition,
    L4FalsificationResult,
    NumberedRawSentence,
    PersonAttribution,
    ReadPassagesAction,
    ReportItem,
    RequestVersionAction,
    SearchDocumentAction,
    StrictModel,
    SubmitAction,
    VerificationRecord,
    VerifyPersonAction,
    Work,
    WorkVersion,
)
from .store import StudyStore


# ---------------------------------------------------------------------------
# Authoritative Honor Source Registry (Auditable, Non-Exhaustive)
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
    """Fold Unicode combining marks AND pypdf LaTeX spacing accents (e.g. `T ¨ur` -> `Tur`, `Montr´eal` -> `Montreal`)."""
    # Collapse ` <spacing_accent><letter>` from LaTeX Type1 fonts (`T ¨ur` -> `Tur`)
    collapsed = re.sub(r"\s*[\u00a8\u00b4\u02c6\u02c7\u00b8\u02dc]\s*(?=[A-Za-z])", "", text)
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKD", collapsed)
        if not unicodedata.combining(ch)
    )


def _normalize_person_lookup_name(name: str) -> str:
    """Fold Unicode hyphens (`\\u2010`–`\\u2015`), periods, and diacritics for robust name lookup."""
    folded = _strip_latex_accents_and_diacritics(name)
    cleaned = re.sub(r"[\u2010-\u2015\u2212.\-]+", " ", folded.lower())
    return " ".join(cleaned.split())


class HonorAuditRegistry(StrictModel):
    """Auditable honor roster entries with explicit check dates and affiliation disambiguation."""

    checked_catalogs: list[dict[str, str]] = Field(default_factory=list)
    records: list[AuthoritativeHonorRecord] = Field(default_factory=list)

    def lookup_candidates(self, author_name: str) -> list[AuthoritativeHonorRecord]:
        norm = _normalize_person_lookup_name(author_name)
        if not norm:
            return []
        q_tokens = norm.split()
        out: list[AuthoritativeHonorRecord] = []
        for rec in self.records:
            names = [rec.canonical_name, *rec.name_aliases]
            norm_names = [_normalize_person_lookup_name(n) for n in names if n.strip()]
            if norm in norm_names:
                out.append(rec)
                continue
            # Middle-name / middle-initial tolerance (e.g. `Shrikanth Shri Narayanan` -> `Shrikanth Narayanan`),
            # still gated downstream by mandatory page-1 affiliation keyword corroboration!
            if len(q_tokens) >= 2 and len(q_tokens[0]) >= 3 and len(q_tokens[-1]) >= 3:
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
    """Load the auditable honor catalog JSON configured in `notable_scholar_policy`."""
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
# Prompts for Explorer & L4 Debiased Falsifier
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
- Use ONLY `version_id`, `sentence_id`, `paragraph_id`, `caption_id`, and `entry_id` values present in the context. NEVER invent IDs, URLs, or file paths.
- DELIVERY-MODE ROUTING:
  * When `delivery_mode == "full_short_document"`: ALL body sentences (`full_sentences`), `captions`, `references`, and `explicit_anchor_sentence_ids` are ALREADY provided in full. Read `full_sentences` directly around `explicit_anchor_sentence_ids` and target-exclusive `aliases`, then call `submit` (or `abstain`) immediately in round 1. Do NOT call `search_document`, `read_passages`, `inspect_outline`, or `inspect_reference` on an already complete short document!
  * When `delivery_mode == "structured_long_document"`: Only the outline, captions, and anchor previews are initially shown. If you only see a grouped intro citation or unread anchors/sections, call `search_document` (with target method name / exclusive `aliases`) or `read_passages` on later sections before concluding!
- TARGET ANCHOR GROUNDING & GENERIC MECHANISM DISTINCTION:
  * Every submitted proposal's `sentence_ids` MUST cite the target's bound reference marker (from `reference_binding.matched_ref_numbers` / `matched_author_year_keys`) OR explicitly mention the target's exclusive `name` / `aliases` (or be immediately adjacent within the same paragraph via clear coreference).
  * NEVER treat `generic_mechanisms` (e.g. `DiT`, `Diffusion Transformer`, `Flow Matching`, `ConvNeXt`, `POMDP`, `GNN`, `Transformer`) as proof of adopting/extending the target paper! If a later section uses a generic backbone or cites a different reference (e.g. `[26]`) without citing or naming the target work, do NOT attribute that section to the target!
- ACTION TAXONOMY BOUNDARIES (`adopt` vs `extend` vs `compare` vs `mention` vs `background`):
  * PARENTHETICAL EXAMPLES ARE NOT ADOPTION: If a sentence merely lists the target inside parenthetical / illustrative examples of interchangeable tools (e.g. `"(e.g., F5-TTS [20], MeloTTS [154])"` or `"such as A or B"`) without confirming actual experimental deployment or empirical results with the target, classify as `mention` (or `background`), NEVER `adopt`!
  * MODIFIED EXPERIMENTAL BASELINES: When a citing paper adapts the target model with structural modifications inside an experimental `Baselines` setup (e.g. removing audio-prompt masking or replacing conditioning layers with cross-attention to benchmark a new task), classify as `compare` (modified experimental baseline; or `extend` ONLY when the modified architecture is proposed as the citing paper's own primary method contribution, NEVER unmodified `adopt`), and ALWAYS include the sentence(s) describing those architectural modifications in `sentence_ids` or `limiting_sentence_ids`!
  * Reserve `adopt` strictly for cases where the citing paper genuinely integrates/uses the target model or component in its own implemented pipeline/experiments (not merely citing it as a baseline table row or `e.g.` example).
- A grouped or range citation (e.g. `[6, 7, 8, 9, 10, 11]`, `[7]–[9]`, `(A, 2017; B, 2018)`) without specific differentiation of the target work supports `background` (or class-level `compare` if explicitly contrasting the cited group), NEVER `adopt` or `extend`.
- A single citing paper can have MULTIPLE distinct uses (e.g., both `extend` in Method and `compare` as a baseline in Experiments). Submit a separate proposal in `proposals` for each distinct supported role!
- Whenever `sentiment` is `"positive"`, you MUST provide an explicit non-empty `sentiment_target` naming the exact praised target contribution. Never attribute performance gains of the citing paper's own training data or new modules to the unmodified target model.
- Proposal `text` MUST always be written in Simplified Chinese (简体中文).
- If no sentence in the document cites or mentions the target work, call `{"action": "abstain", "unresolved_gap": "..."}` (never call `submit` with empty `proposals: []`).
"""

L4_DEBIASED_SYSTEM_PROMPT = """You are an independent academic proposition falsifier (L4 review).
You are given ONLY:
1. A structured neutral proposition (`subject`, `action`, `object`, `scope`, `sentiment`, `sentiment_target`, `neutral_statement`).
2. Raw numbered sentences extracted directly from the citing document.
3. Optional `neutral_target_grounding` listing the target work's neutral in-text citation markers in this document (`target_in_text_markers`), its exclusive method names (`target_exclusive_aliases`), and domain-wide generic mechanisms (`non_exclusive_generic_mechanisms`).

Your job is to attempt to FALSIFY or find ambiguity/over-claiming in the proposition strictly against the raw sentences:
- Check TARGET IDENTITY first: Do the sentences actually cite `target_in_text_markers` or name `target_exclusive_aliases`? If the sentences merely describe the citing paper's own module using a `non_exclusive_generic_mechanisms` term (e.g., generic `DiT`, `Flow Matching`, `ConvNeXt`, `POMDP`, `GNN`) or cite an unrelated reference number without citing/naming the target, return `CONTRADICTED`!
- Check the exact operation (`adopt` vs `extend` vs `evaluate` vs `compare` vs `reuse_resource` vs `background` vs `critique` vs `mention`):
  * A pure grouped citation listing many works together without differentiating the target cannot support individual `adopt`, `extend`, or `evaluate` (`CONTRADICTED` or `AMBIGUOUS`).
  * A parenthetical example listing interchangeable candidate tools (e.g. `"(e.g., F5-TTS [20], MeloTTS [154])"`) does NOT prove actual deployment and CANNOT support `adopt` (return `CONTRADICTED` or `AMBIGUOUS` if claimed as `adopt`!).
  * If an experimental `Baselines` section structurally modifies the target (e.g. removing masking / replacing conditioning layers) to serve as a task-adapted baseline, claiming unmodified `adopt` without scoping it as a modified baseline comparison (`compare` / `extend`) is over-claiming (`AMBIGUOUS`).
- Check who/what is actually praised or evaluated (`sentiment_target`), and whether improvements of the citing paper's new system or training data were wrongly credited to the cited method.
- Check qualifying conditions (`scope`), e.g. modified baselines, specific languages/datasets, or survey descriptions without experimental causal proof.
- Consider the strongest alternative interpretation of the sentences. It is completely valid to find NO counterexample when the sentences unambiguously support the scoped proposition.

Output ONLY a single JSON object matching `L4FalsificationResult`:
{
  "verdict": "SUPPORTED | CONTRADICTED | AMBIGUOUS | INSUFFICIENT_CONTEXT",
  "counterexample": "<specific contradicting/qualifying quote or null if none exists>",
  "strongest_alternative_reading": "<strongest alternative reading or null>",
  "reason": "<concise neutral justification grounded in sentence_ids>"
}
"""


# ---------------------------------------------------------------------------
# Edge State Machine Data Structures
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
        return self.findings


class EdgeInvestigationOutcome(StrictModel):
    edge: CitationEdge
    evidence: list[Evidence]
    claims: list[Claim]
    attributions: list[PersonAttribution]
    report_items: list[ReportItem]
    publication: PublicationResult
    rounds_executed: int
    stop_reason: str


# ---------------------------------------------------------------------------
# Deterministic Step Helpers (L1 ID validation, L2 Source, L3 Attribution, Person Check)
# ---------------------------------------------------------------------------


def _build_action_id_validator(
    registered_docs: dict[str, ParsedDocumentIndex],
    active_version_id: str,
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
                    sid for sid in prop.limiting_sentence_ids if sid not in valid_sids
                ]
                if bad_ls:
                    return f"Proposal[{idx}] references unknown limiting_sentence_ids: {bad_ls}"
                bad_r = [
                    rid for rid in prop.reference_entry_ids if rid not in valid_rids
                ]
                if bad_r:
                    return f"Proposal[{idx}] references unknown reference_entry_ids: {bad_r}"
        return None

    return _validate


def _sentences_have_only_author_year_suffix_conflict(
    sents: Sequence[Any],
    binding: TargetReferenceBinding,
    target_aliases: Sequence[str],
) -> bool:
    """Return True ONLY when sentences contain explicit author-year mentions exclusively hitting a conflicting suffix.

    Avoids vacuous `all([]) == True` false positives on numeric citations (e.g. `[3]`) when a
    numbered bibliography happens to contain another paper with the same first-author surname & year.
    """
    conflict_years = set(binding.conflicting_year_labels)
    conflict_ay_keys = set(binding.conflicting_author_year_keys)
    if not conflict_years and not conflict_ay_keys:
        return False
    matched_years = set(binding.matched_year_labels)
    matched_ay_keys = set(binding.matched_author_year_keys)
    matched_nums = set(binding.matched_ref_numbers)

    ay_mentions = []
    for s in sents:
        if text_mentions_any_alias(s.text, target_aliases):
            return False
        for m in s.mentions:
            if m.style == "numeric":
                if not matched_nums or (set(m.ref_keys) & matched_nums):
                    return False
            elif m.style == "author_year":
                if matched_ay_keys and (set(m.ref_keys) & matched_ay_keys):
                    return False
                if m.year_label or m.ref_keys:
                    ay_mentions.append(m)

    if not ay_mentions:
        return False
    return all(
        (bool(conflict_ay_keys) and bool(set(m.ref_keys) & conflict_ay_keys))
        or (
            not conflict_ay_keys
            and bool(m.year_label)
            and m.year_label in conflict_years
            and m.year_label not in matched_years
        )
        for m in ay_mentions
    )


def _sentence_directly_grounds_target(
    sent: Any,
    binding: TargetReferenceBinding,
    target_aliases: Sequence[str],
) -> bool:
    """Return True if `sent` directly cites a bound target key or mentions a target-exclusive alias."""
    bound_nums = set(binding.matched_ref_numbers)
    bound_ay_keys = set(binding.matched_author_year_keys)
    for m in sent.mentions:
        if m.style == "numeric" and (set(m.ref_keys) & bound_nums):
            return True
        if m.style == "author_year" and (set(m.ref_keys) & bound_ay_keys):
            return True
    if text_mentions_any_alias(sent.text, target_aliases) and not _sentences_have_only_author_year_suffix_conflict(
        [sent], binding, target_aliases
    ):
        return True
    return False


def _assess_proposal_target_grounding(
    selected_sids: Sequence[str],
    doc: ParsedDocumentIndex,
    binding: TargetReferenceBinding,
    target_aliases: Sequence[str],
) -> tuple[Literal["direct", "coreference_window", "ungrounded"], list[str], list[str]]:
    """Verify selected sentences are grounded to the target work (preventing generic-mechanism penetration).

    Returns `(status, supporting_anchor_sids, ungrounded_paragraph_sids)`:
    - `'direct'`: selected sentences directly cite the bound target marker or name a target-exclusive alias,
      and no separate paragraph was smuggled in without target grounding.
    - `'coreference_window'`: selected sentence(s) lack a literal marker/alias, but an adjacent sentence
      (`±2` sentences in the same paragraph) directly cites/names the target and the selected sentences do
      not exclusively cite an unrelated reference. Must be escalated to L4!
    - `'ungrounded'`: selected sentences (or an extra smuggled paragraph) have zero target grounding.
    """
    smap = doc.sentence_map()
    sents = [smap[sid] for sid in selected_sids if sid in smap]
    if not sents:
        return "ungrounded", [], list(selected_sids)

    ordered_sids = [s.sentence_id for s in doc.sentences]
    sid_to_pos = {sid: idx for idx, sid in enumerate(ordered_sids)}

    by_para: dict[str, list[Any]] = {}
    for s in sents:
        by_para.setdefault(s.paragraph_id, []).append(s)

    direct_paras = 0
    coref_anchors: list[str] = []
    ungrounded_sids: list[str] = []

    for _pid, p_sents in by_para.items():
        if any(_sentence_directly_grounds_target(s, binding, target_aliases) for s in p_sents):
            direct_paras += 1
            continue

        # Check if p_sents exclusively cite OTHER references (e.g. BigVGANv2 [26] or Zhu et al., 2021)
        cites_only_other_refs = any(bool(s.mentions) for s in p_sents)
        found_same_para_anchor: list[str] = []
        if not cites_only_other_refs:
            for s in p_sents:
                pos = sid_to_pos.get(s.sentence_id, -1)
                if pos < 0:
                    continue
                for n_pos in range(max(0, pos - 2), min(len(ordered_sids), pos + 3)):
                    cand = doc.sentences[n_pos]
                    if cand.paragraph_id == s.paragraph_id and _sentence_directly_grounds_target(
                        cand, binding, target_aliases
                    ):
                        if cand.sentence_id not in found_same_para_anchor:
                            found_same_para_anchor.append(cand.sentence_id)

        if found_same_para_anchor:
            for aid in found_same_para_anchor:
                if aid not in coref_anchors:
                    coref_anchors.append(aid)
        else:
            ungrounded_sids.extend(s.sentence_id for s in p_sents)

    if ungrounded_sids:
        return "ungrounded", coref_anchors, ungrounded_sids
    if coref_anchors:
        return "coreference_window", coref_anchors, []
    return "direct", [], []


def _is_pure_grouped_without_literal_alias(
    sents: Sequence[Any],
    target_aliases: Sequence[str],
) -> bool:
    all_mentions = [m for s in sents for m in s.mentions]
    all_grouped = bool(all_mentions) and all(m.is_grouped for m in all_mentions)
    names_target = any(
        text_mentions_any_alias(s.text, target_aliases) for s in sents
    )
    return all_grouped and not names_target


def _format_neutral_target_markers(binding: TargetReferenceBinding) -> list[str]:
    markers: list[str] = [f"[{n}]" for n in binding.matched_ref_numbers]
    for ay in binding.matched_author_year_keys:
        if "_" in ay:
            surname, yr = ay.rsplit("_", 1)
            markers.append(f"{surname.capitalize()} et al., {yr}")
            markers.append(ay)
        else:
            markers.append(ay)
    return list(dict.fromkeys(markers))


def _check_l2_and_l3_proposals(
    proposals: Sequence[CandidateClaimProposal],
    doc: ParsedDocumentIndex,
    binding: TargetReferenceBinding,
    read_sentence_ids: set[str],
    target_aliases: Sequence[str],
) -> tuple[bool, list[str], list[VerificationRecord]]:
    """Run deterministic L2 source checks and calibrated L3 attribution risk checks."""
    smap = doc.sentence_map()
    rmap = doc.reference_map()
    gaps: list[str] = []
    records: list[VerificationRecord] = []

    anchors = find_explicit_anchor_sentences(
        doc, binding=binding, aliases=target_aliases
    )
    anchor_sids = {a.sentence_id for a in anchors}
    unread_anchors = sorted(anchor_sids - read_sentence_ids)
    conflict_years = set(binding.conflicting_year_labels)
    matched_years = set(binding.matched_year_labels)
    neutral_markers = _format_neutral_target_markers(binding)

    specific_anchor_sids = [
        a.sentence_id
        for a in anchors
        if not _is_pure_grouped_without_literal_alias([a], target_aliases)
    ]

    for idx, prop in enumerate(proposals):
        pid_tag = f"proposal_{idx}"
        sents = [smap[sid] for sid in prop.sentence_ids if sid in smap]

        # L2: Substantive claims require a bound reference entry in this exact version
        if prop.action in SUBSTANTIVE_CLAIM_ACTIONS:
            valid_refs = [
                rid
                for rid in prop.reference_entry_ids
                if rid in rmap and rid in set(binding.matched_entry_ids)
            ] or list(binding.matched_entry_ids)
            if not valid_refs:
                msg = (
                    f"{pid_tag}: No reference entry bound to target work in {doc.version_id}; "
                    "use inspect_reference or search_document to verify reference mapping."
                )
                gaps.append(msg)
                records.append(
                    VerificationRecord(
                        target_object_id=pid_tag,
                        layer="L2_source",
                        check_name="reference_binding_check",
                        verdict="NEEDS_EVIDENCE",
                        reason=msg,
                    )
                )
                continue

        # L2: Block sentences that ONLY cite a conflicting same-year author-year suffix (e.g. 2018a vs 2018b)
        if _sentences_have_only_author_year_suffix_conflict(
            sents, binding, target_aliases
        ):
            msg = (
                f"{pid_tag}: Selected sentence(s) {prop.sentence_ids} cite conflicting year suffix "
                f"{sorted(conflict_years)} rather than target {sorted(matched_years)}."
            )
            gaps.append(msg)
            records.append(
                VerificationRecord(
                    target_object_id=pid_tag,
                    layer="L2_source",
                    check_name="suffix_conflict_guard",
                    verdict="REJECT",
                    reason=msg,
                )
            )
            continue

        # L2/L3: Target anchor grounding guard (prevents ungrounded generic-mechanism or wrong-author-year slices!)
        grounding_status, coref_sids, ungrounded_sids = _assess_proposal_target_grounding(
            prop.sentence_ids, doc, binding, target_aliases
        )
        if grounding_status == "ungrounded":
            hint_anchors = [a.sentence_id for a in anchors[:8]]
            msg = (
                f"{pid_tag}: Sentence(s) {ungrounded_sids} do not cite target marker(s) {neutral_markers} "
                f"or mention target-exclusive names {list(target_aliases)[:5]} (generic architectures/mechanisms "
                f"alone do not establish attribution). Actual target anchor sentence_ids in this document: {hint_anchors}."
            )
            gaps.append(msg)
            records.append(
                VerificationRecord(
                    target_object_id=pid_tag,
                    layer="L3_attribution",
                    check_name="target_anchor_grounding_check",
                    verdict="NEEDS_EVIDENCE",
                    reason=msg,
                )
            )
            continue

        # L3: Positive sentiment requires explicit sentiment_target (must check BEFORE early-continue risk branches!)
        if prop.sentiment == "positive" and not (
            prop.sentiment_target and prop.sentiment_target.strip()
        ):
            msg = f"{pid_tag}: sentiment='positive' requires an explicit non-empty sentiment_target naming the exact praised object."
            gaps.append(msg)
            records.append(
                VerificationRecord(
                    target_object_id=pid_tag,
                    layer="L3_attribution",
                    check_name="positive_sentiment_target_check",
                    verdict="NEEDS_EVIDENCE",
                    reason=msg,
                )
            )
            continue

        # L3: Whole-paper "only background" claim blocked if unread explicit anchors exist elsewhere
        if (
            prop.action == "background"
            and len(proposals) == 1
            and unread_anchors
        ):
            msg = (
                f"{pid_tag}: Cannot conclude whole-paper 'background' while explicit anchor sentences "
                f"{unread_anchors[:6]} in other parts of the document remain unread."
            )
            gaps.append(msg)
            records.append(
                VerificationRecord(
                    target_object_id=pid_tag,
                    layer="L3_attribution",
                    check_name="unread_anchors_before_background",
                    verdict="NEEDS_EVIDENCE",
                    reason=msg,
                )
            )
            continue

        # L3: Calibrated grouped-citation rule ("程序标风险，模型解释，不能一律判负")
        # Bounce with NEEDS_EVIDENCE only when unread anchors or unselected specific anchors exist;
        # otherwise flag L3 NEEDS_REVIEW risk and escalate to L4 debiased semantic falsification!
        if (
            prop.action in POSITIVE_SUBSTANTIVE_ACTIONS or prop.action == "compare"
        ) and _is_pure_grouped_without_literal_alias(sents, target_aliases):
            unselected_specific = [
                sid
                for sid in specific_anchor_sids
                if sid not in set(prop.sentence_ids)
            ]
            if unread_anchors or unselected_specific:
                hint_sids = (unread_anchors or unselected_specific)[:6]
                msg = (
                    f"{pid_tag}: Sentence(s) {prop.sentence_ids} contain only a grouped/range citation "
                    f"without naming the target method, while other anchor/specific passages {hint_sids} "
                    "exist in the document. Inspect or include specific method/baseline passages first."
                )
                gaps.append(msg)
                records.append(
                    VerificationRecord(
                        target_object_id=pid_tag,
                        layer="L3_attribution",
                        check_name="grouped_citation_guard",
                        verdict="NEEDS_EVIDENCE",
                        reason=msg,
                    )
                )
                continue

            records.append(
                VerificationRecord(
                    target_object_id=pid_tag,
                    layer="L3_attribution",
                    check_name="grouped_citation_risk_flagged",
                    verdict="NEEDS_REVIEW",
                    reason=(
                        "Grouped citation without literal alias after full anchor scan; "
                        "escalated to L4 debiased semantic falsification."
                    ),
                )
            )
            continue

        if grounding_status == "coreference_window":
            records.append(
                VerificationRecord(
                    target_object_id=pid_tag,
                    layer="L3_attribution",
                    check_name="cross_sentence_coreference_risk",
                    verdict="NEEDS_REVIEW",
                    reason=(
                        f"Selected sentences rely on same-paragraph coreference from anchor {coref_sids}; "
                        "escalated to L4 debiased semantic falsification."
                    ),
                )
            )
            continue

        records.append(
            VerificationRecord(
                target_object_id=pid_tag,
                layer="L3_attribution",
                check_name="l2_l3_combined",
                verdict="PASS",
                reason="Passed L2 source binding and L3 attribution checks.",
            )
        )

    return len(gaps) == 0, gaps, records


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
    """Independently verify citing author bylines & honors on `doc` (isolated from content review!).

    Rules:
    - Author name must actually appear on page 1 (or front-matter byline) of `doc` (`version_id`).
      (Prevents misattributing authors from different works/versions, e.g. rejecting Jinyu Li on
      CapSpeech v2 when not in that version's byline!)
    - Affiliation on page 1 must corroborate the honor record's `affiliation_keywords` (or explicit
      in-paper `"Fellow, IEEE"` byline print) so unverified homonyms never receive titles!
    - Compares `awarded_at` year vs `citing_version` year: sets `subsequent_to_version` when
      `awarded_at > version_year` (e.g. Jianfeng Gao 2024 ACL Fellow vs 2019 v3), NEVER projecting
      later honors backward!
    - Role (`first_author` vs `coauthor`) never implies personal recommendation.
    """
    if not doc.pages:
        return [], []

    p1 = doc.pages[0]
    p1_text = p1.normalized_page_text
    p1_low = _strip_latex_accents_and_diacritics(p1_text).lower()

    excluded_exact = {n.strip() for n in excluded_scholar_names if n and n.strip()}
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
            # Target scholar himself on a self-citing paper is tracked under `overlap='self_citation'`,
            # never counted as an external notable-scholar attribution!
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

    for idx, author_name in enumerate(candidate_names):
        # Verify author actually appears on Page 1 of this exact PDF version!
        loc = locate_exact_quote(doc, author_name, page=1)
        matched_span: tuple[int, int] | None = None
        if loc.locator and loc.locator.char_start is not None and loc.locator.char_end is not None:
            matched_span = (loc.locator.char_start, loc.locator.char_end)
        else:
            # Case-insensitive, middle-name/initial, superscript-digit (`Nie1*`),
            # Unicode-hyphen & LaTeX-accent (`Hakkani-T ¨ur`) tolerant match on page 1
            f_tokens = [
                t
                for t in re.split(
                    r"[\s.\u2010-\u2015\-]+",
                    _normalize_person_lookup_name(author_name),
                )
                if t
            ]
            if len(f_tokens) >= 2:
                # Allow optional LaTeX spacing accents (` ¨`, `´`) inside letters of each token
                def _accent_tolerant_token_re(tok: str) -> str:
                    return r"[\s\u00a8\u00b4\u02c6\u02c7\u00b8\u02dc]*".join(
                        re.escape(ch) for ch in tok
                    )

                first_pat = _accent_tolerant_token_re(f_tokens[0])
                last_pat = _accent_tolerant_token_re(f_tokens[-1])
                p1_nfd_base = "".join(
                    ch
                    for ch in unicodedata.normalize("NFD", p1_text)
                    if not unicodedata.combining(ch)
                )
                # Note: NFD base-only string has identical character indices when original had precomposed chars;
                # to guarantee exact `[char_start, char_end)` indices on `p1_text`, build pattern directly against `p1_text`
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
                del first_pat, last_pat, p1_nfd_base

        if matched_span is None:
            # Not verified on this version's page-1 byline -> skip / do not attribute!
            continue

        # Look up honor leads in authoritative registry or explicit page-1 IEEE Fellow bio line
        # IMPORTANT: `Fellow, IEEE` must appear IMMEDIATELY after THIS author's matched span on page 1
        # (never crossing another author's name / extra comma in `A, B, C, Fellow, IEEE`!)
        honor_matches = honor_registry.lookup_candidates(author_name)
        after_author = p1_text[matched_span[1] : matched_span[1] + 45]
        in_paper_ieee_fellow = bool(
            re.match(
                r"^\s*(?:[0-9*†‡§]+\s*)?,\s*(?:(?:Life|Senior)\s+)?Fellow,\s*IEEE\b",
                after_author,
                re.IGNORECASE,
            )
        )

        verified_record: AuthoritativeHonorRecord | None = None
        for rec in honor_matches:
            if not rec.affiliation_keywords or any(
                _strip_latex_accents_and_diacritics(kw).lower() in p1_low
                for kw in rec.affiliation_keywords
            ) or in_paper_ieee_fellow:
                verified_record = rec
                break

        if verified_record is None and not in_paper_ieee_fellow:
            # Only create PersonAttribution rows for notable-honor checks or explicit verify_person requests
            if author_name not in extra_Requested_names:
                continue

        # Extend page-1 byline quote slightly to include adjacent affiliation/Fellow text if on same line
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
            # Printed directly in IEEE paper byline (`Author, Fellow, IEEE`)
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
            role_cn = "第一作者" if role in {"first_author", "single_author"} else "共同作者"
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
                    temporal_relation=(
                        "prior_or_concurrent"
                        if version_year is not None
                        else "unknown_award_date"
                    ),
                    text=f"该版施引论文{role_cn} {author_name} 署名标注为 IEEE Fellow（共同署名不自动代表个人推荐）。",
                    support_sets=[support_group],
                )
            )
            continue

        if verified_record is not None:
            honor_ev_id = f"ev:honor:{edge.edge_id}:{verified_record.person_id}"
            award_year = (
                int(verified_record.awarded_at[:4])
                if (verified_record.awarded_at and verified_record.awarded_at[:4].isdigit())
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

            role_cn = "第一作者" if role in {"first_author", "single_author"} else "共同作者"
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

    return new_evidences, attributions


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "item"


# ---------------------------------------------------------------------------
# L4 Independent Debiased Falsification & Single-Edge Investigation Loop
# ---------------------------------------------------------------------------


async def run_l4_falsification(
    *,
    study_id: str,
    edge_id: str,
    claim_index: int,
    round_tag: str,
    proposal: CandidateClaimProposal,
    doc: ParsedDocumentIndex,
    gateway: OpenAICompatibleGateway,
    store: StudyStore,
    l3_risk_flags: Sequence[str] = (),
    target_in_text_markers: Sequence[str] = (),
    target_exclusive_aliases: Sequence[str] = (),
    non_exclusive_generic_mechanisms: Sequence[str] = (),
) -> tuple[L4FalsificationResult | None, VerificationRecord]:
    """Run independent debiased L4 falsification on a single structured proposition."""
    smap = doc.sentence_map()
    ordered_sids = [s.sentence_id for s in doc.sentences]
    sid_to_pos = {sid: idx for idx, sid in enumerate(ordered_sids)}

    # Gather selected sentences + immediate 2-sentence neighbors in same paragraph (or 1-sentence neighbor) + limiting sentences
    context_sids: list[str] = []
    for sid in [*proposal.sentence_ids, *proposal.limiting_sentence_ids]:
        if sid not in sid_to_pos:
            continue
        pos = sid_to_pos[sid]
        base_para = smap[sid].paragraph_id
        for p in range(max(0, pos - 2), min(len(ordered_sids), pos + 3)):
            cand = ordered_sids[p]
            if abs(p - pos) <= 1 or smap[cand].paragraph_id == base_para:
                if cand not in context_sids:
                    context_sids.append(cand)

    numbered = [
        NumberedRawSentence(
            sentence_id=sid,
            page=smap[sid].page,
            text=smap[sid].text,
        )
        for sid in context_sids
    ]

    prop = L4DebiasedProposition(
        proposition_id=f"{edge_id}:claim_{claim_index}:{round_tag}",
        subject=proposal.subject,
        action=proposal.action,
        object=proposal.object,
        scope=proposal.scope,
        sentiment=proposal.sentiment,
        sentiment_target=proposal.sentiment_target,
        neutral_statement=proposal.text,
        numbered_sentences=numbered,
        target_in_text_markers=list(target_in_text_markers),
        target_exclusive_aliases=list(target_exclusive_aliases),
        non_exclusive_generic_mechanisms=list(non_exclusive_generic_mechanisms),
    )

    # Pure debiased context via `build_context(..., role="l4_falsifier")`
    dummy_task = ReadingTaskSpec(
        edge_id=edge_id,
        target_work=Work(work_id="target_hidden", title="hidden"),
    )
    l4_payload = build_context(
        dummy_task,
        None,
        ReadingFindingsState(l4_proposition=prop),
        ReadingContextBudget(),
        role="l4_falsifier",
    )

    if l3_risk_flags:
        l4_payload["l3_attribution_risks_to_verify"] = list(l3_risk_flags)

    messages = [
        {"role": "system", "content": L4_DEBIASED_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Evaluate the neutral proposition strictly against the raw numbered sentences below "
                "and return ONLY one valid L4FalsificationResult JSON object:\n\n"
                + json.dumps(l4_payload, ensure_ascii=False, indent=2)
            ),
        },
    ]

    call_res = await gateway.invoke_json(
        study_id=study_id,
        edge_id=edge_id,
        step_id=f"l4:{claim_index}:{round_tag}",
        role="l4_falsifier",
        messages=messages,
        response_model=L4FalsificationResult,
        max_tokens=700,
        isolation_meta={"doc_text_sha256": doc.text_sha256, "version_id": doc.version_id},
    )

    store.append_event_and_edge_state(
        study_id,
        source="model",
        edge_id=edge_id,
        observed_ids=context_sids,
        gap="",
        action=f"l4_falsification:{round_tag}",
        reason=(
            call_res.parsed.reason
            if (call_res.ok and call_res.parsed)
            else f"l4_call_failed:{call_res.outcome_kind}:{call_res.diagnostic}"
        ),
        result_ids=[prop.proposition_id],
        judgment_delta=(
            f"L4={call_res.parsed.verdict}"
            if (call_res.ok and call_res.parsed)
            else f"L4_ERROR={call_res.outcome_kind}"
        ),
        cost={
            "prompt_tokens": call_res.prompt_tokens,
            "completion_tokens": call_res.completion_tokens,
            "reused": call_res.reused_from_store,
        },
        raw_output_ref=call_res.request_key,
    )

    if not call_res.ok or call_res.parsed is None:
        return None, VerificationRecord(
            target_object_id=prop.proposition_id,
            layer="L4_semantic",
            check_name="debiased_falsification",
            verdict="ABSTAIN",
            reason=f"l4_gateway_unavailable:{call_res.outcome_kind}:{call_res.diagnostic}",
            evidence_ids=list(proposal.sentence_ids),
        )

    l4_out: L4FalsificationResult = call_res.parsed
    return l4_out, VerificationRecord(
        target_object_id=prop.proposition_id,
        layer="L4_semantic",
        check_name="debiased_falsification",
        verdict=l4_out.verdict,
        reason=l4_out.reason,
        evidence_ids=list(proposal.sentence_ids),
        counterexample=l4_out.counterexample,
    )


def _narrow_proposal_scope_once(
    proposal: CandidateClaimProposal,
    l4_result: L4FalsificationResult,
) -> CandidateClaimProposal | None:
    """Deterministic single-shot `RESTRICT_SCOPE` when L4 finds over-claiming/ambiguity."""
    qualifier = (
        l4_result.counterexample
        or l4_result.strongest_alternative_reading
        or l4_result.reason
    ).strip()
    if not qualifier:
        return None
    # Downgrade causal/strong positive claims to bounded comparison/descriptive scope if needed
    new_action = proposal.action
    new_sentiment = proposal.sentiment
    if proposal.action == "adopt" and "baseline" in qualifier.lower():
        new_action = "compare"
    if proposal.sentiment == "positive" and "causal" in qualifier.lower():
        new_sentiment = "descriptive"

    short_qual = qualifier[:140]
    narrowed_scope = f"{proposal.scope} [限定条件: {short_qual}]"
    narrowed_text = f"在限定范围（{proposal.scope}）内：{proposal.text}"
    return proposal.model_copy(
        update={
            "action": new_action,
            "sentiment": new_sentiment,
            "scope": narrowed_scope,
            "text": narrowed_text,
        }
    )


def step_reading_action(
    state: EdgeReviewState,
    selection: ActionSelection,
    registered_docs: dict[str, ParsedDocumentIndex],
) -> tuple[str, list[str]]:
    """Execute one local non-submit action on `state`, returning `(judgment_delta, new_ids)`."""
    call = selection.call
    if isinstance(call, RequestVersionAction):
        prev = state.active_version_id
        state.switch_active_version(call.version_id)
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
            "note": "Author honor verification runs in an isolated context at case finalization so prestige never biases content reading.",
        }
        return f"queued_person_verification:{call.person_name}", []

    if isinstance(call, AbstainAction):
        state.stop_reason = f"model_abstain:{call.unresolved_gap}"
        state.phase = "FINALIZE"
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
    for oid in res.observed_ids:
        if oid in valid_sids and oid not in state.findings.read_sentence_ids:
            state.findings.read_sentence_ids.append(oid)
            new_ids.append(oid)
        elif oid not in valid_sids:
            new_ids.append(oid)

    state.findings.history_summary.append(
        f"round={state.round_index} action={call.action} new_observed={len(new_ids)}"
    )
    return f"executed_{call.action}(new={len(new_ids)})", new_ids


# Public step alias (`step(state, observation)`)
step = step_reading_action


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
) -> EdgeInvestigationOutcome:
    """Run the full bounded investigation state machine for one `(target_work, citing_work)` edge."""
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

    # Phase 1: PREPARE — if no readable fulltext exists, stop deterministically with 0 strong claims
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
        empty_pub = evaluate([], list(state.evidence_pool.values()), edges=[state.edge])
        return EdgeInvestigationOutcome(
            edge=state.edge,
            evidence=list(state.evidence_pool.values()),
            claims=[],
            attributions=[],
            report_items=[],
            publication=empty_pub,
            rounds_executed=0,
            stop_reason=stop,
        )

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
    )

    # Bind references on initial version & seed anchor sentence IDs if short doc
    def _refresh_version_artifacts(ver_id: str) -> tuple[ParsedDocumentIndex, TargetReferenceBinding, str | None]:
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

        # Register reference entry Evidence records for bound entries (recorded in active version's workspace)
        rmap = doc_obj.reference_map()
        for entry_id in bind.matched_entry_ids:
            ref_entry = rmap[entry_id]
            ev_id = f"ev:ref:{edge.edge_id}:{ver_id}:{entry_id}"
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

        # Register version date evidence if version metadata is available
        ver_meta = registered_versions.get(ver_id)
        ver_date_ev_id: str | None = None
        if ver_meta and (ver_meta.date_range.date_to or ver_meta.date_range.date_from):
            ver_date_ev_id = f"ev:ver_date:{edge.edge_id}:{ver_id}"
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
                        ver_meta.date_range.date_to or ver_meta.date_range.date_from or ""
                    )[:4]
                },
            )
        return doc_obj, bind, ver_date_ev_id

    active_doc, binding, ver_date_ev_id = _refresh_version_artifacts(
        state.active_version_id
    )
    total_chars = sum(len(p.normalized_page_text) for p in active_doc.pages)
    if total_chars <= short_doc_char_threshold:
        # In full_short_document mode, all sentences are already visible in initial context
        state.findings.read_sentence_ids = [s.sentence_id for s in active_doc.sentences]
    else:
        # In structured_long_document mode, explicit anchor previews are visible in initial context
        initial_anchors = find_explicit_anchor_sentences(
            active_doc, binding=binding, aliases=target_aliases
        )
        state.findings.read_sentence_ids = [
            a.sentence_id for a in initial_anchors[:25]
        ]

    state.phase = "EXPLORE"
    current_max_rounds = state.soft_rounds

    while state.phase == "EXPLORE" and state.round_index < current_max_rounds:
        state.round_index += 1
        assert state.active_version_id is not None
        active_doc = registered_docs[state.active_version_id]
        snap_budget = store.get_budget_snapshot(study_id)
        cfg_budget = store.get_budget_config(study_id)
        rem_reqs = max(
            0,
            cfg_budget.max_llm_requests
            - cfg_budget.reserved_l4_review_requests
            - cfg_budget.reserved_report_synthesis_requests
            - snap_budget.used_requests,
        )

        ctx_payload = build_context(
            task,
            active_doc,
            state.findings,
            ReadingContextBudget(
                remaining_rounds=max(0, current_max_rounds - state.round_index + 1),
                remaining_llm_requests=rem_reqs,
                short_doc_char_threshold=short_doc_char_threshold,
            ),
            role="explorer",
        )

        messages = [
            {"role": "system", "content": EXPLORER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Review the academic citation context below and output ONLY one valid "
                    "ActionSelection JSON object (with required key \"call\"):\n\n"
                    + json.dumps(ctx_payload, ensure_ascii=False, separators=(",", ":"))
                ),
            },
        ]

        id_validator = _build_action_id_validator(
            registered_docs, state.active_version_id
        )
        gw_res = await gateway.invoke_json(
            study_id=study_id,
            edge_id=edge.edge_id,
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
                study_id,
                source="rule",
                edge_id=edge.edge_id,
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
            state.phase = "FINALIZE"
            break

        selection: ActionSelection = gw_res.parsed
        call = selection.call
        action_sig = json.dumps(call.model_dump(mode="json"), sort_keys=True)

        # Detect repeated no-progress action
        if action_sig in state.action_history_signatures and not isinstance(
            call, SubmitAction
        ):
            state.stop_reason = f"repeated_no_progress_action:{call.action}"
            store.append_event_and_edge_state(
                study_id,
                source="rule",
                edge_id=edge.edge_id,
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
            state.phase = "FINALIZE"
            break

        state.action_history_signatures.append(action_sig)

        if isinstance(call, SubmitAction):
            # Move into L2 + L3 verification!
            ok_l2_l3, l2_l3_gaps, _ver_recs = _check_l2_and_l3_proposals(
                call.proposals,
                active_doc,
                binding,
                set(state.findings.read_sentence_ids),
                target_aliases,
            )
            if not ok_l2_l3 and not state.l3_retry_used and state.round_index < state.hard_max_rounds:
                # Expand soft limit by 1 round to allow resolving the concrete evidence gap!
                state.l3_retry_used = True
                current_max_rounds = min(
                    state.hard_max_rounds, max(current_max_rounds, state.round_index + 2)
                )
                state.findings.open_gaps = l2_l3_gaps
                state.findings.latest_action_result = {
                    "action": "submit_verification_feedback",
                    "verdict": "NEEDS_EVIDENCE",
                    "missing_or_ambiguous_facts": l2_l3_gaps,
                    "suggested_actions": ["search_document", "read_passages", "inspect_reference"],
                }
                store.append_event_and_edge_state(
                    study_id,
                    source="model",
                    edge_id=edge.edge_id,
                    observed_ids=selection.observed_ids,
                    gap=selection.gap,
                    action="submit_needs_evidence",
                    reason=selection.reason + " -> L2/L3 requested follow-up: " + "; ".join(l2_l3_gaps),
                    result_ids=[],
                    judgment_delta="NEEDS_EVIDENCE",
                    cost={
                        "prompt_tokens": gw_res.prompt_tokens,
                        "completion_tokens": gw_res.completion_tokens,
                        "reused": gw_res.reused_from_store,
                    },
                    raw_output_ref=gw_res.request_key,
                    edge_status="in_progress",
                    edge_round=state.round_index,
                    edge_state_payload={"open_gaps": l2_l3_gaps},
                )
                continue

            state.pending_proposals = list(call.proposals)
            state.stop_reason = "submitted_candidate_findings"
            store.append_event_and_edge_state(
                study_id,
                source="model",
                edge_id=edge.edge_id,
                observed_ids=selection.observed_ids,
                gap=selection.gap,
                action="submit",
                reason=selection.reason,
                result_ids=[f"proposal_{i}" for i in range(len(call.proposals))],
                judgment_delta=f"submitted_{len(call.proposals)}_proposals",
                cost={
                    "prompt_tokens": gw_res.prompt_tokens,
                    "completion_tokens": gw_res.completion_tokens,
                    "reused": gw_res.reused_from_store,
                },
                stop_reason=state.stop_reason,
                raw_output_ref=gw_res.request_key,
                edge_status="in_progress",
                edge_round=state.round_index,
                edge_state_payload={"proposals": len(call.proposals)},
            )
            state.phase = "VERIFY"
            break

        # Non-submit action: execute against document / version / person queue
        prev_ver = state.active_version_id
        delta, new_ids = step_reading_action(state, selection, registered_docs)
        if state.active_version_id != prev_ver and state.active_version_id is not None:
            active_doc, binding, ver_date_ev_id = _refresh_version_artifacts(
                state.active_version_id
            )

        # Allow soft-round extension up to hard_max_rounds when new material was uncovered
        if (
            new_ids
            and state.round_index >= current_max_rounds
            and current_max_rounds < state.hard_max_rounds
        ):
            current_max_rounds += 1

        store.append_event_and_edge_state(
            study_id,
            source="model",
            edge_id=edge.edge_id,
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
            edge_state_payload={"round": state.round_index, "action": call.action},
        )

    if state.phase == "EXPLORE" and state.stop_reason is None:
        state.stop_reason = "exploration_round_limit_reached"
        state.phase = "FINALIZE"

    # Phase 2: VERIFY — build Evidence slices, run L4 debiased falsification on strong proposals
    assert state.active_version_id is not None
    active_doc = registered_docs[state.active_version_id]
    target_contrib_ev_ids = [
        ev.evidence_id
        for ev in target_evidences
        if ev.kind == "work_contribution"
    ]
    target_date_ev_ids = [
        ev.evidence_id for ev in target_evidences if ev.kind == "date"
    ]

    if state.phase == "VERIFY":
        for p_idx, prop in enumerate(state.pending_proposals):
            claim_id = f"claim:{edge.edge_id}:{p_idx + 1}"
            # If background claim submitted while unread anchors still exist, scope strictly to checked passages!
            anchors_all = find_explicit_anchor_sentences(
                active_doc, binding=binding, aliases=target_aliases
            )
            unread_rem = {a.sentence_id for a in anchors_all} - set(
                state.findings.read_sentence_ids
            )
            active_prop = prop
            if active_prop.action == "background" and unread_rem:
                active_prop = active_prop.model_copy(
                    update={
                        "scope": f"所查片段仅见背景（尚有 {len(unread_rem)} 处锚点未读完）",
                        "text": f"所查片段仅见背景引用：{active_prop.text}",
                    }
                )

            # Slice exact single-page `[char_start, char_end)` body evidence(s) from `normalized_page_text`
            body_ev_prefix = f"ev:body:{edge.edge_id}:{p_idx + 1}"
            body_evs = evidences_from_sentence_ids(
                active_doc,
                active_prop.sentence_ids,
                evidence_id_prefix=body_ev_prefix,
                kind="body",
            )
            # Flag excluded conflict ONLY when sentence explicitly cites a conflicting author-year suffix
            sents_sel = [active_doc.sentence_map()[sid] for sid in active_prop.sentence_ids]
            is_suffix_conflict = _sentences_have_only_author_year_suffix_conflict(
                sents_sel, binding, target_aliases
            )
            grounding_status, coref_sids, ungrounded_sids = _assess_proposal_target_grounding(
                active_prop.sentence_ids, active_doc, binding, target_aliases
            )
            neutral_markers = _format_neutral_target_markers(binding)

            body_ev_ids: list[str] = []
            for bev in body_evs:
                if is_suffix_conflict:
                    bev.excluded_reason = "reference_suffix_conflict"
                state.evidence_pool[bev.evidence_id] = bev
                body_ev_ids.append(bev.evidence_id)

            limiting_ev_ids: list[str] = []
            if active_prop.limiting_sentence_ids:
                lim_ev_prefix = f"ev:limit:{edge.edge_id}:{p_idx + 1}"
                lim_evs = evidences_from_sentence_ids(
                    active_doc,
                    active_prop.limiting_sentence_ids,
                    evidence_id_prefix=lim_ev_prefix,
                    kind="body",
                )
                for lev in lim_evs:
                    state.evidence_pool[lev.evidence_id] = lev
                    limiting_ev_ids.append(lev.evidence_id)

            # Determine reference entry evidence IDs in this exact citing version
            chosen_ref_entries = [
                rid
                for rid in active_prop.reference_entry_ids
                if rid in set(binding.matched_entry_ids)
            ] or list(binding.matched_entry_ids)
            ref_ev_ids = [
                f"ev:ref:{edge.edge_id}:{state.active_version_id}:{rid}"
                for rid in chosen_ref_entries
                if f"ev:ref:{edge.edge_id}:{state.active_version_id}:{rid}"
                in state.evidence_pool
            ]

            review_records: list[VerificationRecord] = []
            l3_risks: list[str] = []
            hard_l3_ungrounded = grounding_status == "ungrounded"

            if hard_l3_ungrounded:
                review_records.append(
                    VerificationRecord(
                        target_object_id=claim_id,
                        layer="L3_attribution",
                        check_name="target_anchor_grounding_check",
                        verdict="ABSTAIN",
                        reason=(
                            f"Selected sentence(s) {ungrounded_sids} lack target citation markers {neutral_markers} "
                            "and target-exclusive aliases even within same-paragraph coreference window."
                        ),
                        evidence_ids=list(body_ev_ids),
                    )
                )
            else:
                if grounding_status == "coreference_window":
                    coref_msg = (
                        f"cross_sentence_coreference_risk: selected sentences rely on same-paragraph anchor "
                        f"{coref_sids}; verify pronoun/demonstrative genuinely refers to target {neutral_markers}."
                    )
                    l3_risks.append(coref_msg)
                    review_records.append(
                        VerificationRecord(
                            target_object_id=claim_id,
                            layer="L3_attribution",
                            check_name="cross_sentence_coreference_risk",
                            verdict="NEEDS_REVIEW",
                            reason=coref_msg,
                            evidence_ids=list(body_ev_ids),
                        )
                    )

                if (
                    active_prop.action in (POSITIVE_SUBSTANTIVE_ACTIONS | {"compare"})
                    and _is_pure_grouped_without_literal_alias(sents_sel, target_aliases)
                ):
                    risk_msg = (
                        "grouped_citation_without_literal_alias: verify whether adjacent/cross-sentence "
                        "coreference or class-level comparison genuinely supports attributing this specific "
                        "action to the cited target reference; if ambiguous across co-cited works, return "
                        "AMBIGUOUS or INSUFFICIENT_CONTEXT."
                    )
                    l3_risks.append(risk_msg)
                    review_records.append(
                        VerificationRecord(
                            target_object_id=claim_id,
                            layer="L3_attribution",
                            check_name="grouped_citation_risk_flagged",
                            verdict="NEEDS_REVIEW",
                            reason=risk_msg,
                            evidence_ids=list(body_ev_ids),
                        )
                    )

            # Run independent L4 debiased falsification on substantive / positive / coreference-flagged claims
            if (
                active_prop.action in SUBSTANTIVE_CLAIM_ACTIONS
                or active_prop.sentiment == "positive"
                or bool(l3_risks)
            ) and not is_suffix_conflict and not hard_l3_ungrounded:
                l4_res, l4_rec = await run_l4_falsification(
                    study_id=study_id,
                    edge_id=edge.edge_id,
                    claim_index=p_idx + 1,
                    round_tag="r1",
                    proposal=active_prop,
                    doc=active_doc,
                    gateway=gateway,
                    store=store,
                    l3_risk_flags=l3_risks,
                    target_in_text_markers=neutral_markers,
                    target_exclusive_aliases=target_aliases,
                    non_exclusive_generic_mechanisms=target_generic_mechs,
                )
                review_records.append(l4_rec)

                # Single-shot `RESTRICT_SCOPE` if L4 found ambiguity/over-claiming (never infinite rewrite!)
                if (
                    l4_res is not None
                    and l4_res.verdict in {"AMBIGUOUS", "INSUFFICIENT_CONTEXT"}
                    and not state.l4_scope_restrict_used
                ):
                    narrowed = _narrow_proposal_scope_once(active_prop, l4_res)
                    if narrowed is not None:
                        state.l4_scope_restrict_used = True
                        review_records.append(
                            VerificationRecord(
                                target_object_id=claim_id,
                                layer="L5_publication",
                                check_name="restrict_scope_once",
                                verdict="RESTRICT_SCOPE",
                                reason=f"Narrowed scope once after L4 {l4_res.verdict}",
                                evidence_ids=list(body_ev_ids),
                            )
                        )
                        active_prop = narrowed
                        _, l4_rec2 = await run_l4_falsification(
                            study_id=study_id,
                            edge_id=edge.edge_id,
                            claim_index=p_idx + 1,
                            round_tag="r2_restricted",
                            proposal=active_prop,
                            doc=active_doc,
                            gateway=gateway,
                            store=store,
                            l3_risk_flags=l3_risks,
                            target_in_text_markers=neutral_markers,
                            target_exclusive_aliases=target_aliases,
                            non_exclusive_generic_mechanisms=target_generic_mechs,
                        )
                        l4_rec2.round_index = 2
                        review_records.append(l4_rec2)

            # Assemble internally compatible DNF support set for this exact `active_version_id`
            support_set: list[str] = [
                *target_contrib_ev_ids,
                *target_date_ev_ids,
                *([ver_date_ev_id] if ver_date_ev_id else []),
                *ref_ev_ids[:1],
                *body_ev_ids,
            ]
            # Deduplicate preserving order
            dedup_set = list(dict.fromkeys(support_set))

            state.candidate_claims.append(
                Claim(
                    claim_id=claim_id,
                    edge_id=edge.edge_id,
                    contribution_id=active_prop.contribution_id,
                    subject=active_prop.subject,
                    action=active_prop.action,
                    object=active_prop.object,
                    scope=active_prop.scope,
                    sentiment=active_prop.sentiment,
                    sentiment_target=active_prop.sentiment_target,
                    text=active_prop.text,
                    support_sets=[dedup_set],
                    limiting_evidence_ids=limiting_ev_ids,
                    unresolved_conflict=hard_l3_ungrounded,
                    review=review_records,
                    raw_explanation=active_prop.explanation,
                )
            )
        state.phase = "FINALIZE"

    # Phase 3: FINALIZE — isolated PersonAttribution check + offline L5 publication
    citing_ver_obj = registered_versions.get(
        state.active_version_id,
        WorkVersion(version_id=state.active_version_id, work_id=citing_work.work_id),
    )
    person_evs, person_attrs = verify_person_attributions_for_version(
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

    # Create candidate ReportItems for each candidate Claim, Attribution, and combined edge summary
    for c in state.candidate_claims:
        state.candidate_report_items.append(
            ReportItem(
                item_id=f"item:{c.claim_id}",
                edge_id=edge.edge_id,
                target_work_id=target_work.work_id,
                citing_work_id=citing_work.work_id,
                kind="claim_statement",
                text=c.text,
                claim_ids=[c.claim_id],
                evidence_ids=list(c.support_sets[0]) if c.support_sets else [],
                support_sets=c.support_sets,
            )
        )
    for a in state.candidate_attributions:
        if a.text:
            state.candidate_report_items.append(
                ReportItem(
                    item_id=f"item:{a.attribution_id}",
                    edge_id=edge.edge_id,
                    target_work_id=target_work.work_id,
                    citing_work_id=citing_work.work_id,
                    kind="attribution_statement",
                    text=a.text,
                    attribution_ids=[a.attribution_id],
                    evidence_ids=list(a.evidence_ids),
                    support_sets=a.support_sets,
                )
            )

    pub_policy = PublicationPolicy(require_l4_for_strong_claims=True)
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

    store.append_event_and_edge_state(
        study_id,
        source="rule",
        edge_id=edge.edge_id,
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

    return EdgeInvestigationOutcome(
        edge=state.edge,
        evidence=list(state.evidence_pool.values()),
        claims=pub_result.claims,
        attributions=pub_result.attributions,
        report_items=pub_result.report_items,
        publication=pub_result,
        rounds_executed=state.round_index,
        stop_reason=final_stop,
    )
