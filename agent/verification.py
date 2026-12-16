"""Per-claim L2/L3 adjudication, batch isolation, semantic-alignment checks, and L4 debiased review (`agent/verification`).

Solves the 7 core verification vulnerabilities (T4.3 & T4.4):
1. Explicit wrong `reference_entry_ids` NEVER silently fall back to `binding.matched_entry_ids`;
   empty `reference_entry_ids` auto-fills ONLY when binding is unique, conflict-free, and
   deterministic, logging an explicit `VerificationRecord`.
2. Multi-proposal `SubmitAction` batches are adjudicated per proposal: passing proposals are banked
   independently and never lost due to a failing sibling, while failing proposals are isolated.
3. When follow-up / retry rounds are exhausted, unresolved `NEEDS_EVIDENCE` or `REJECT` proposals
   transition deterministically to non-published `abstained` / `rejected` `Claim` records and NEVER
   leak into publication.
4. `undelivered_evidence_guard` ensures every cited `sentence_id` was actually delivered in the
   model's context for `active_version_id` (not merely present somewhere in `ParsedDocumentIndex`).
5. Per-version proposal & fingerprint isolation prevents bare sentence ID inheritance across versions.
6. Every L2/L3/L4 `VerificationRecord` is persisted on `Claim.review` and enforced at L5.
7. Semantic-alignment checks + 7-dimension debiased L4 verification inspect the actual published
   Chinese statement (`proposal.text`) alongside structured `(subject, action, object, scope,
   chronology, sentiment, sentiment_target)` and limiting sentences so a weak proposition can never
   launder a stronger Chinese conclusion.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal, Sequence

from pydantic import Field

from .biblio import TargetReferenceBinding, text_mentions_any_alias
from .context import (
    ReadingContextBudget,
    ReadingFindingsState,
    ReadingTaskSpec,
    build_context,
    find_explicit_anchor_sentences,
)
from .gateway import OpenAICompatibleGateway
from .publication import POSITIVE_SUBSTANTIVE_ACTIONS, SUBSTANTIVE_CLAIM_ACTIONS
from .reading import ParsedDocumentIndex, evidences_from_sentence_ids
from .schemas import (
    CandidateClaimProposal,
    CitationEdge,
    Claim,
    Evidence,
    L4DebiasedProposition,
    L4FalsificationResult,
    NumberedRawSentence,
    StrictModel,
    VerificationRecord,
    Work,
)
from .store import StudyStore

ProposalAdjudicationVerdict = Literal[
    "PASS",
    "NEEDS_EVIDENCE",
    "NEEDS_REVIEW",
    "RESTRICT_SCOPE",
    "REJECT",
    "ABSTAIN",
]

L4_DEBIASED_SYSTEM_PROMPT = """You are an independent academic proposition falsifier (L4 semantic review).
You are given ONLY:
1. A structured proposition (`subject`, `action`, `object`, `scope`, `sentiment`, `sentiment_target`, and the exact final Chinese statement `neutral_statement` to be published).
2. Raw numbered sentences extracted directly from the citing document (including any limiting/qualifying sentences).
3. Optional `neutral_target_grounding` listing the target work's neutral in-text citation markers in this document (`target_in_text_markers`), its exclusive method names (`target_exclusive_aliases`), domain-wide generic mechanisms (`non_exclusive_generic_mechanisms`), and edge chronology class.

Attempt to FALSIFY or detect semantic over-claiming across ALL SEVEN dimensions strictly against the raw sentences:
1. OBJECT (`对象`): Do the sentences actually cite `target_in_text_markers` or name `target_exclusive_aliases`? If they only mention a `non_exclusive_generic_mechanisms` term (e.g. generic `DiT`, `Flow Matching`, `ConvNeXt`, `POMDP`, `GNN`, `Transformer`) or cite a different paper's reference marker without naming/citing the target, return `CONTRADICTED`!
2. ACTION (`行为` — independently verify adoption, extension, resource reuse, comparison, evaluation, and critique):
   - Grouped/range citations listing multiple works together without differentiating the target cannot support individual `adopt`, `extend`, or `evaluate` (`CONTRADICTED` or `AMBIGUOUS`).
   - Parenthetical examples of interchangeable tools (e.g. `"(e.g., F5-TTS [20], MeloTTS [154])"`) do NOT establish actual deployment and CANNOT support `adopt` (`CONTRADICTED` or `AMBIGUOUS`).
   - Resource reuse (`reuse_resource`: dataset, benchmark protocol, pretrained audio/checkpoint used as input/scorer) MUST NOT be upgraded to algorithmic/architectural `adopt` or `extend`.
   - Modified experimental baselines (`Baselines` section structurally altering the target to benchmark a task) belong to `compare` (or `extend` only if proposed as the citing paper's primary method), NEVER unmodified `adopt`.
3. CONDITIONS (`条件`): Verify experimental setups, structural modifications, dataset/language bounds, or survey-only context are accurately stated in `scope` and `neutral_statement`.
4. CHRONOLOGY (`时间`): Ensure `neutral_statement` does not claim impossible temporal causality.
5. SENTIMENT & TARGET (`评价对象`): Verify explicit praise (`evaluate` / `sentiment="positive"`), objective adoption, and resource reuse independently. Never credit performance gains of the citing paper's own new modules or training data to the cited method. Do NOT favor positive labels; neutral, mixed, negative, or limiting findings are equally valid.
6. USAGE SCOPE (`使用范围`): Check whether the Chinese statement `neutral_statement` expands a submodule/baseline/survey mention into whole-system adoption or unconditional superiority!
7. LIMITATIONS & COUNTEREXAMPLES (`限制与反例`): If the raw sentences include caveats, trade-offs, slowness, or failure modes, `neutral_statement` and `scope` must not hide or contradict them.

Output ONLY a single JSON object matching `L4FalsificationResult`:
{
  "verdict": "SUPPORTED | CONTRADICTED | AMBIGUOUS | INSUFFICIENT_CONTEXT",
  "counterexample": "<specific contradicting/qualifying quote from numbered_sentences, or null>",
  "strongest_alternative_reading": "<strongest alternative reading, or null>",
  "reason": "<concise neutral justification grounded in sentence_ids>"
}
"""

_PERSONAL_ENDORSEMENT_PHRASES: tuple[str, ...] = (
    "本人亲自推荐",
    "亲自背书",
    "个人背书",
)

_UNCONDITIONAL_SUPERIORITY_PHRASES: tuple[str, ...] = (
    "全面优于",
    "全面超越",
    "无条件优于",
    "所有场景下均",
    "证明了全面优越",
)

_UNCONDITIONAL_EXPANSION_PHRASES: tuple[str, ...] = (
    *_UNCONDITIONAL_SUPERIORITY_PHRASES,
    *_PERSONAL_ENDORSEMENT_PHRASES,
)

_STRONG_PRAISE_PHRASES: tuple[str, ...] = (
    "高度评价",
    "高度赞扬",
    "盛赞",
    "极力推崇",
    "卓越优越性",
)

_ADOPTION_EXPANSION_IN_NON_ADOPT_PHRASES: tuple[str, ...] = (
    "直接采用该方法作为自身核心模块",
    "作为自身核心架构采用",
    "集成了该模型架构作为主干",
)

_ARCH_ADOPTION_IN_REUSE_PHRASES: tuple[str, ...] = (
    "采用了核心模型架构",
    "扩展了核心算法架构",
)


class AdjudicatedProposal(StrictModel):
    proposal_id: str
    version_id: str
    proposal: CandidateClaimProposal
    verdict: ProposalAdjudicationVerdict
    resolved_reference_entry_ids: list[str] = Field(default_factory=list)
    l3_risk_flags: list[str] = Field(default_factory=list)
    verification_records: list[VerificationRecord] = Field(default_factory=list)
    gap_message: str | None = None
    fingerprint: str


class BatchAdjudicationResult(StrictModel):
    ready_for_l4: list[AdjudicatedProposal] = Field(default_factory=list)
    needs_evidence: list[AdjudicatedProposal] = Field(default_factory=list)
    terminal_failed: list[AdjudicatedProposal] = Field(default_factory=list)

    @property
    def all_passed_or_reviewable(self) -> bool:
        return (
            bool(self.ready_for_l4)
            and not self.needs_evidence
            and not self.terminal_failed
        )


# ---------------------------------------------------------------------------
# P5: Nine-Class Proof Obligations, Risk Signals & Anti-Confirmation-Bias Gaps
# ---------------------------------------------------------------------------


class ProofObligation(StrictModel):
    """Formal structural proof requirements for an academic claim category."""

    claim_category: str
    required_evidence_kinds: list[str]
    requires_body_usage_beyond_url: bool = False
    requires_explicit_evaluation_target: bool = False
    requires_modification_scope: bool = False
    requires_independent_person_evidence: bool = False
    description: str


PROOF_OBLIGATIONS: dict[str, ProofObligation] = {
    "mention": ProofObligation(
        claim_category="mention",
        required_evidence_kinds=["body", "reference_entry"],
        description="In-text location plus target reference binding.",
    ),
    "compare": ProofObligation(
        claim_category="compare",
        required_evidence_kinds=["body", "reference_entry"],
        requires_body_usage_beyond_url=True,
        description="Compared target object and experimental/analytical comparison context.",
    ),
    "adopt": ProofObligation(
        claim_category="adopt",
        required_evidence_kinds=["body", "reference_entry"],
        requires_body_usage_beyond_url=True,
        description="Explicit operational usage behavior and concrete target object.",
    ),
    "adapt": ProofObligation(
        claim_category="adapt",
        required_evidence_kinds=["body", "reference_entry"],
        requires_body_usage_beyond_url=True,
        requires_modification_scope=True,
        description="Explicit usage behavior plus specific modification description.",
    ),
    "extend": ProofObligation(
        claim_category="extend",
        required_evidence_kinds=["body", "reference_entry"],
        requires_body_usage_beyond_url=True,
        requires_modification_scope=True,
        description="Explicit methodological/algorithmic inheritance between new contribution and target.",
    ),
    "reuse_resource": ProofObligation(
        claim_category="reuse_resource",
        required_evidence_kinds=["body", "reference_entry"],
        requires_body_usage_beyond_url=True,
        description="Resource identity/source plus concrete body/setup usage (footnote URL alone is insufficient).",
    ),
    "positive_or_negative_evaluation": ProofObligation(
        claim_category="positive_or_negative_evaluation",
        required_evidence_kinds=["body", "reference_entry"],
        requires_explicit_evaluation_target=True,
        description="Direct evaluative expression plus explicit evaluation target (not citing system self-praise).",
    ),
    "notable_coauthor": ProofObligation(
        claim_category="notable_coauthor",
        required_evidence_kinds=["byline", "date", "honor"],
        description="Version page-1 byline, identity corroboration, honor registry source, and award chronology.",
    ),
    "personal_endorsement": ProofObligation(
        claim_category="personal_endorsement",
        required_evidence_kinds=["body", "byline", "identity_link"],
        requires_independent_person_evidence=True,
        description="Independent person-attributable statement (co-authorship alone NEVER implies personal endorsement).",
    ),
}

_NEGATION_GUARDS: tuple[str, ...] = (
    "并未",
    "并没有",
    "并非",
    "未证明",
    "不能证明",
    "不足以证明",
    "does not",
    "did not",
    "not superior",
    "fails to",
)


def detect_claim_risk_signals(prop: CandidateClaimProposal) -> list[str]:
    """Tier-2 deterministic risk detector: flags high-risk claims for mandatory L4 review without blind auto-reject."""
    flags: list[str] = []
    txt = prop.text or ""
    has_negation = any(ng in txt.lower() for ng in _NEGATION_GUARDS)

    if any(p in txt for p in _UNCONDITIONAL_SUPERIORITY_PHRASES) and not has_negation:
        flags.append("risk:absolute_comparison_requires_l4_review")
    if any(p in txt for p in _STRONG_PRAISE_PHRASES) and not has_negation:
        flags.append("risk:strong_praise_requires_target_verification")
    if prop.action in {"adopt", "extend"} and prop.sentiment == "positive":
        flags.append("risk:combined_adoption_and_positive_eval_requires_l4_review")
    if prop.semantics is not None:
        if (
            prop.semantics.evaluation is not None
            and prop.semantics.evaluation.target != "target_work"
            and prop.sentiment == "positive"
        ):
            flags.append("risk:evaluation_target_not_target_work")
        if (
            prop.semantics.operation in {"adapt", "extend"}
            and prop.semantics.modification in {"none", "not_applicable"}
        ):
            flags.append("risk:adapt_or_extend_without_modification_detail")
    return flags


def check_claim_proof_obligations(
    prop: CandidateClaimProposal,
    *,
    evidence_kinds_present: Sequence[str],
) -> tuple[bool, list[str]]:
    """Verify Tier-1 structural proof obligations for a proposal without relying on fragile semantic regexes."""
    cat = prop.action
    if prop.semantics is not None and prop.semantics.operation == "adapt":
        cat = "adapt"
    elif prop.sentiment in {"positive", "negative", "mixed"} and prop.action in {
        "evaluate",
        "critique",
    }:
        cat = "positive_or_negative_evaluation"

    obligation = PROOF_OBLIGATIONS.get(cat, PROOF_OBLIGATIONS["mention"])
    present = set(evidence_kinds_present)
    missing: list[str] = []

    for req_kind in obligation.required_evidence_kinds:
        if req_kind == "body":
            if not (present & {"body", "caption", "table", "visual_region"}):
                missing.append("missing_body_or_figure_evidence")
        elif req_kind not in present:
            missing.append(f"missing_{req_kind}_evidence")

    if obligation.requires_body_usage_beyond_url:
        # Footnote URL alone (`footnote` only) cannot prove operational usage or resource reuse
        if present <= {"footnote", "reference_entry", "date", "work_contribution"}:
            missing.append("footnote_url_alone_cannot_prove_operational_usage")

    if obligation.requires_explicit_evaluation_target:
        has_target = bool(prop.sentiment_target and prop.sentiment_target.strip()) or (
            prop.semantics is not None
            and prop.semantics.evaluation is not None
            and bool(prop.semantics.evaluation.target)
        )
        if not has_target:
            missing.append("missing_explicit_evaluation_target")

    if obligation.requires_modification_scope:
        if not prop.scope or prop.scope.strip() == "cited_context":
            missing.append("missing_specific_modification_or_inheritance_scope")

    return (len(missing) == 0), missing


class DirectedEvidenceGap(StrictModel):
    """Anti-confirmation-bias directed gap returned to the model (NEVER auto-attaches evidence)."""

    verdict: Literal["NEEDS_EVIDENCE"] = "NEEDS_EVIDENCE"
    gap: str
    candidate_material_ids: list[str] = Field(default_factory=list)
    allowed_outcomes: list[Literal["add_evidence", "restrict_scope", "withdraw"]] = Field(
        default_factory=lambda: ["add_evidence", "restrict_scope", "withdraw"]
    )


def detect_directed_evidence_gap(
    prop: CandidateClaimProposal,
    *,
    doc: ParsedDocumentIndex,
    observed_material_ids: Sequence[str],
    target_aliases: Sequence[str],
) -> DirectedEvidenceGap | None:
    """Detect when a grouped-citation proposal omitted an ALREADY-OBSERVED co-page/co-section alias anchor.

    Returns a neutral `DirectedEvidenceGap` prompting the model to re-examine and choose among
    `add_evidence`, `restrict_scope`, or `withdraw` — NEVER auto-attaching or auto-publishing.
    """
    smap = doc.sentence_map()
    cited_sents = [smap[sid] for sid in prop.sentence_ids if sid in smap]
    if not cited_sents:
        return None
    if any(text_mentions_any_alias(s.text, target_aliases) for s in cited_sents):
        return None
    has_grouped = any(any(m.is_grouped for m in s.mentions) for s in cited_sents)
    if not has_grouped:
        return None

    cited_pages = {s.page for s in cited_sents}
    cited_set = set(prop.sentence_ids)
    obs_set = set(observed_material_ids)

    candidates: list[str] = []
    for s in doc.sentences:
        if (
            s.sentence_id in obs_set
            and s.sentence_id not in cited_set
            and s.page in cited_pages
            and text_mentions_any_alias(s.text, target_aliases)
        ):
            candidates.append(s.sentence_id)
    for c in doc.captions:
        if (
            c.caption_id in obs_set
            and c.caption_id not in cited_set
            and c.page in cited_pages
            and text_mentions_any_alias(c.text, target_aliases)
        ):
            candidates.append(c.caption_id)

    if not candidates:
        return None
    return DirectedEvidenceGap(
        gap=(
            f"Current cited sentence(s) {prop.sentence_ids} contain only a grouped citation without "
            f"naming the target method, whereas already-observed co-page material(s) {candidates[:5]} "
            "mention a target alias. Re-inspect both supporting and limiting context, then choose to "
            "add_evidence, restrict_scope, or withdraw."
        ),
        candidate_material_ids=candidates[:5],
    )


def compute_proposal_fingerprint(
    version_id: str,
    prop: CandidateClaimProposal,
) -> str:
    canonical = json.dumps(
        {
            "version_id": version_id,
            "action": prop.action,
            "object": prop.object.strip().lower(),
            "scope": prop.scope.strip().lower(),
            "sentiment": prop.sentiment,
            "sentiment_target": (prop.sentiment_target or "").strip().lower(),
            "sentence_ids": sorted(prop.sentence_ids),
            "reference_entry_ids": sorted(prop.reference_entry_ids),
            "limiting_sentence_ids": sorted(prop.limiting_sentence_ids),
            "text": prop.text.strip(),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]


def format_neutral_target_markers(binding: TargetReferenceBinding) -> list[str]:
    markers: list[str] = [f"[{n}]" for n in binding.matched_ref_numbers]
    for ay in binding.matched_author_year_keys:
        if "_" in ay:
            surname, yr = ay.rsplit("_", 1)
            markers.append(f"{surname.capitalize()} et al., {yr}")
            markers.append(ay)
        else:
            markers.append(ay)
    return list(dict.fromkeys(markers))


def sentences_have_only_author_year_suffix_conflict(
    sents: Sequence[Any],
    binding: TargetReferenceBinding,
    target_aliases: Sequence[str],
) -> bool:
    """Return True ONLY when sentences exclusively cite a conflicting same-year suffix (`2018a` vs `2018b`)."""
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


def sentence_directly_grounds_target(
    sent: Any,
    binding: TargetReferenceBinding,
    target_aliases: Sequence[str],
) -> bool:
    bound_nums = set(binding.matched_ref_numbers)
    bound_ay_keys = set(binding.matched_author_year_keys)
    for m in sent.mentions:
        if m.style == "numeric" and (set(m.ref_keys) & bound_nums):
            return True
        if m.style == "author_year" and (set(m.ref_keys) & bound_ay_keys):
            return True
    if text_mentions_any_alias(
        sent.text, target_aliases
    ) and not sentences_have_only_author_year_suffix_conflict(
        [sent], binding, target_aliases
    ):
        return True
    return False


def assess_proposal_target_grounding(
    selected_sids: Sequence[str],
    doc: ParsedDocumentIndex,
    binding: TargetReferenceBinding,
    target_aliases: Sequence[str],
) -> tuple[Literal["direct", "coreference_window", "ungrounded"], list[str], list[str]]:
    """Verify selected sentences ground to the target work (`direct` | `coreference_window` | `ungrounded`)."""
    smap = doc.sentence_map()
    sents = [smap[sid] for sid in selected_sids if sid in smap]
    if not sents:
        return "ungrounded", [], list(selected_sids)

    ordered_sids = [s.sentence_id for s in doc.sentences]
    sid_to_pos = {sid: idx for idx, sid in enumerate(ordered_sids)}

    by_para: dict[str, list[Any]] = {}
    for s in sents:
        by_para.setdefault(s.paragraph_id, []).append(s)

    coref_anchors: list[str] = []
    ungrounded_sids: list[str] = []

    for _pid, p_sents in by_para.items():
        if any(
            sentence_directly_grounds_target(s, binding, target_aliases)
            for s in p_sents
        ):
            continue

        cites_only_other_refs = any(bool(s.mentions) for s in p_sents)
        found_same_para_anchor: list[str] = []
        if not cites_only_other_refs:
            for s in p_sents:
                pos = sid_to_pos.get(s.sentence_id, -1)
                if pos < 0:
                    continue
                for n_pos in range(
                    max(0, pos - 2), min(len(ordered_sids), pos + 3)
                ):
                    cand = doc.sentences[n_pos]
                    if (
                        cand.paragraph_id == s.paragraph_id
                        and sentence_directly_grounds_target(
                            cand, binding, target_aliases
                        )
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


def is_pure_grouped_without_literal_alias(
    sents: Sequence[Any],
    target_aliases: Sequence[str],
) -> bool:
    all_mentions = [m for s in sents for m in s.mentions]
    all_grouped = bool(all_mentions) and all(m.is_grouped for m in all_mentions)
    names_target = any(
        text_mentions_any_alias(s.text, target_aliases) for s in sents
    )
    return all_grouped and not names_target


def check_statement_vs_structured_fields(
    prop: CandidateClaimProposal,
) -> str | None:
    """Detect semantic expansion between structured `(action, sentiment, sentiment_target)` and Chinese `text`."""
    txt = prop.text.strip()
    if any(p in txt for p in _PERSONAL_ENDORSEMENT_PHRASES):
        return (
            "Chinese statement contains forbidden personal-endorsement wording "
            f"unsupported by academic evidence policy: {txt[:80]!r}"
        )
    if prop.sentiment != "positive" and any(
        p in txt for p in (*_STRONG_PRAISE_PHRASES, *_UNCONDITIONAL_SUPERIORITY_PHRASES)
    ):
        return (
            f"Chinese statement expresses explicit praise or unconditional superiority while structured "
            f"sentiment={prop.sentiment!r} (explicit praise requires sentiment='positive' and a verified sentiment_target)."
        )
    if prop.action in {"compare", "background", "mention"} and any(
        p in txt for p in _ADOPTION_EXPANSION_IN_NON_ADOPT_PHRASES
    ):
        return (
            f"Chinese statement claims direct architectural adoption while structured action={prop.action!r}."
        )
    if prop.action == "reuse_resource" and any(
        p in txt for p in _ARCH_ADOPTION_IN_REUSE_PHRASES
    ):
        return (
            "Chinese statement upgrades resource reuse (`reuse_resource`) into core model/algorithm adoption."
        )
    return None


def resolve_proposal_reference_binding(
    *,
    proposal_id: str,
    prop: CandidateClaimProposal,
    doc: ParsedDocumentIndex,
    binding: TargetReferenceBinding,
    can_request_followup: bool,
    round_index: int = 1,
) -> tuple[ProposalAdjudicationVerdict | None, list[str], VerificationRecord | None, str | None]:
    """Enforce strict reference-entry resolution (zero silent fallback on explicit wrong IDs!).

    Returns `(failure_verdict_or_None, resolved_ref_entry_ids, verification_record, gap_message)`.
    """
    rmap = doc.reference_map()
    matched_set = set(binding.matched_entry_ids)
    conflict_set = set(binding.conflicting_entry_ids)

    # Case 1: Model explicitly supplied `reference_entry_ids`
    if prop.reference_entry_ids:
        unknown_rids = [rid for rid in prop.reference_entry_ids if rid not in rmap]
        if unknown_rids:
            msg = f"{proposal_id}: Unknown reference_entry_ids {unknown_rids} in {doc.version_id}."
            return (
                "REJECT",
                [],
                VerificationRecord(
                    target_object_id=proposal_id,
                    layer="L2_source",
                    check_name="explicit_reference_entry_check",
                    verdict="REJECT",
                    reason=msg,
                    round_index=round_index,
                ),
                msg,
            )

        conflict_rids = [rid for rid in prop.reference_entry_ids if rid in conflict_set]
        if conflict_rids:
            msg = (
                f"{proposal_id}: Explicitly cited reference_entry_ids {conflict_rids} belong to a "
                f"conflicting reference entry in {doc.version_id} (never auto-substituted)."
            )
            return (
                "REJECT",
                [],
                VerificationRecord(
                    target_object_id=proposal_id,
                    layer="L2_source",
                    check_name="explicit_reference_entry_check",
                    verdict="REJECT",
                    reason=msg,
                    round_index=round_index,
                ),
                msg,
            )

        wrong_rids = [rid for rid in prop.reference_entry_ids if rid not in matched_set]
        if wrong_rids:
            wrong_previews = [
                f"{rid}={rmap[rid].effective_text[:90]!r}" for rid in wrong_rids[:2]
            ]
            msg = (
                f"{proposal_id}: Explicitly cited reference_entry_ids {wrong_rids} ({', '.join(wrong_previews)}) "
                f"do NOT match target work in {doc.version_id} (matched target entries: {binding.matched_entry_ids}). "
                "Silent fallback is forbidden; inspect_reference or correct reference_entry_ids."
            )
            verdict: ProposalAdjudicationVerdict = (
                "NEEDS_EVIDENCE" if can_request_followup else "REJECT"
            )
            return (
                verdict,
                [],
                VerificationRecord(
                    target_object_id=proposal_id,
                    layer="L2_source",
                    check_name="explicit_reference_entry_check",
                    verdict=verdict,
                    reason=msg,
                    round_index=round_index,
                ),
                msg,
            )

        dedup_valid = list(dict.fromkeys(prop.reference_entry_ids))
        return (
            None,
            dedup_valid,
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L2_source",
                check_name="explicit_reference_entry_check",
                verdict="PASS",
                reason=f"Verified explicit reference_entry_ids={dedup_valid} against target binding.",
                round_index=round_index,
            ),
            None,
        )

    # Case 2: `reference_entry_ids` was omitted (`[]`)
    if (
        binding.status == "bound"
        and len(binding.matched_entry_ids) == 1
        and len(binding.conflicting_entry_ids) == 0
    ):
        only_rid = binding.matched_entry_ids[0]
        return (
            None,
            [only_rid],
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L2_source",
                check_name="deterministic_unique_reference_autofill",
                verdict="PASS",
                reason=(
                    f"Omitted reference_entry_ids deterministically filled with unique, "
                    f"conflict-free bound entry {only_rid} in {doc.version_id}."
                ),
                round_index=round_index,
            ),
            None,
        )

    if prop.action not in SUBSTANTIVE_CLAIM_ACTIONS and binding.matched_entry_ids:
        # Non-substantive `background`/`mention` when multiple bound entries exist can pick first with audit note
        first_rid = binding.matched_entry_ids[0]
        return (
            None,
            [first_rid],
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L2_source",
                check_name="non_substantive_reference_resolution",
                verdict="PASS",
                reason=f"Resolved non-substantive reference entry {first_rid}.",
                round_index=round_index,
            ),
            None,
        )

    if prop.action not in SUBSTANTIVE_CLAIM_ACTIONS and not binding.matched_entry_ids:
        return None, [], None, None

    # Substantive claim with omitted `reference_entry_ids` when binding is unbound, ambiguous, or multi-entry!
    if len(binding.matched_entry_ids) > 1 or binding.conflicting_entry_ids:
        msg = (
            f"{proposal_id}: reference_entry_ids was omitted, but target binding in {doc.version_id} is not "
            f"unique & conflict-free (matched={binding.matched_entry_ids}, conflicts={binding.conflicting_entry_ids}); "
            "specify explicit reference_entry_ids."
        )
    else:
        msg = (
            f"{proposal_id}: No bibliography entry bound to target work in {doc.version_id}; "
            "use inspect_reference or search_document, or abstain if target is not in References."
        )
    verdict = "NEEDS_EVIDENCE" if can_request_followup else "ABSTAIN"
    return (
        verdict,
        [],
        VerificationRecord(
            target_object_id=proposal_id,
            layer="L2_source",
            check_name="reference_binding_check",
            verdict=verdict,
            reason=msg,
            round_index=round_index,
        ),
        msg,
    )


def adjudicate_single_proposal(
    *,
    proposal_id: str,
    proposal: CandidateClaimProposal,
    doc: ParsedDocumentIndex,
    binding: TargetReferenceBinding,
    delivered_sentence_ids: set[str],
    read_sentence_ids: set[str],
    target_aliases: Sequence[str],
    can_request_followup: bool,
    is_sole_proposal_in_batch: bool,
    prior_failed_verdict_at_same_epoch: ProposalAdjudicationVerdict | None = None,
    round_index: int = 1,
    enable_l3_semantic_checks: bool = True,
) -> AdjudicatedProposal:
    """Adjudicate one `CandidateClaimProposal` independently through L2 and L3 checks."""
    fp = compute_proposal_fingerprint(doc.version_id, proposal)
    records: list[VerificationRecord] = []
    smap = doc.sentence_map()

    # 0. Stagnant duplicate resubmission without new delivered material
    if prior_failed_verdict_at_same_epoch is not None:
        term_verdict: ProposalAdjudicationVerdict = (
            "REJECT" if prior_failed_verdict_at_same_epoch == "REJECT" else "ABSTAIN"
        )
        msg = (
            f"{proposal_id}: Identical failing proposal resubmitted without acquiring any new "
            f"document material in {doc.version_id}; halted as {term_verdict}."
        )
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L2_source",
                check_name="stagnant_resubmission_guard",
                verdict=term_verdict,
                reason=msg,
                round_index=round_index,
            )
        )
        return AdjudicatedProposal(
            proposal_id=proposal_id,
            version_id=doc.version_id,
            proposal=proposal,
            verdict=term_verdict,
            verification_records=records,
            gap_message=msg,
            fingerprint=fp,
        )

    # 1. Existence & Delivered-to-Context check (`undelivered_evidence_guard`)
    all_cited_sids = [*proposal.sentence_ids, *proposal.limiting_sentence_ids]
    unknown_sids = [sid for sid in all_cited_sids if sid not in smap]
    if unknown_sids:
        msg = f"{proposal_id}: Unknown sentence_ids {unknown_sids} in {doc.version_id}."
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L2_source",
                check_name="sentence_existence_check",
                verdict="REJECT",
                reason=msg,
                round_index=round_index,
            )
        )
        return AdjudicatedProposal(
            proposal_id=proposal_id,
            version_id=doc.version_id,
            proposal=proposal,
            verdict="REJECT",
            verification_records=records,
            gap_message=msg,
            fingerprint=fp,
        )

    undelivered_sids = [
        sid for sid in all_cited_sids if sid not in delivered_sentence_ids
    ]
    if undelivered_sids:
        verdict_u: ProposalAdjudicationVerdict = (
            "NEEDS_EVIDENCE" if can_request_followup else "ABSTAIN"
        )
        msg = (
            f"{proposal_id}: Sentence(s) {undelivered_sids} exist in document {doc.version_id} "
            "but were NEVER delivered to model context; call read_passages to inspect them before citing."
        )
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L2_source",
                check_name="undelivered_evidence_guard",
                verdict=verdict_u,
                reason=msg,
                round_index=round_index,
            )
        )
        return AdjudicatedProposal(
            proposal_id=proposal_id,
            version_id=doc.version_id,
            proposal=proposal,
            verdict=verdict_u,
            verification_records=records,
            gap_message=msg,
            fingerprint=fp,
        )

    # 2. Reference entry resolution (strictly forbids silent fallback on explicit wrong entry!)
    ref_fail_verdict, resolved_refs, ref_rec, ref_gap = (
        resolve_proposal_reference_binding(
            proposal_id=proposal_id,
            prop=proposal,
            doc=doc,
            binding=binding,
            can_request_followup=can_request_followup,
            round_index=round_index,
        )
    )
    if ref_rec is not None:
        records.append(ref_rec)
    if ref_fail_verdict is not None:
        return AdjudicatedProposal(
            proposal_id=proposal_id,
            version_id=doc.version_id,
            proposal=proposal,
            verdict=ref_fail_verdict,
            verification_records=records,
            gap_message=ref_gap,
            fingerprint=fp,
        )

    sents = [smap[sid] for sid in proposal.sentence_ids]
    anchors = find_explicit_anchor_sentences(
        doc, binding=binding, aliases=target_aliases
    )
    visible_or_read = delivered_sentence_ids | read_sentence_ids
    unread_anchors = sorted({a.sentence_id for a in anchors} - visible_or_read)
    neutral_markers = format_neutral_target_markers(binding)

    if not enable_l3_semantic_checks:
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L3_attribution",
                check_name="experiment_l3_relaxed",
                verdict="NEEDS_REVIEW",
                reason="L3 semantic/attribution checks relaxed in minimal_safety_only harness ablation mode.",
                round_index=round_index,
            )
        )
        return AdjudicatedProposal(
            proposal_id=proposal_id,
            version_id=doc.version_id,
            proposal=proposal,
            resolved_reference_entry_ids=resolved_refs,
            verdict="PASS",
            verification_records=records,
            fingerprint=fp,
        )

    # 3. Same-surname same-year suffix conflict guard (`2018a` vs `2018b`)
    if sentences_have_only_author_year_suffix_conflict(
        sents, binding, target_aliases
    ):
        msg = (
            f"{proposal_id}: Selected sentence(s) {proposal.sentence_ids} cite conflicting year suffix "
            f"{sorted(binding.conflicting_year_labels)} rather than target {sorted(binding.matched_year_labels)}."
        )
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L2_source",
                check_name="suffix_conflict_guard",
                verdict="REJECT",
                reason=msg,
                round_index=round_index,
            )
        )
        return AdjudicatedProposal(
            proposal_id=proposal_id,
            version_id=doc.version_id,
            proposal=proposal,
            resolved_reference_entry_ids=resolved_refs,
            verdict="REJECT",
            verification_records=records,
            gap_message=msg,
            fingerprint=fp,
        )

    # 4. Target anchor grounding check (prevents generic-mechanism penetration)
    grounding_status, coref_sids, ungrounded_sids = assess_proposal_target_grounding(
        proposal.sentence_ids, doc, binding, target_aliases
    )
    if grounding_status == "ungrounded":
        hint_anchors = [a.sentence_id for a in anchors[:8]]
        verdict_g: ProposalAdjudicationVerdict = (
            "NEEDS_EVIDENCE" if can_request_followup else "ABSTAIN"
        )
        msg = (
            f"{proposal_id}: Sentence(s) {ungrounded_sids} do not cite target marker(s) {neutral_markers} "
            f"or mention target-exclusive names {list(target_aliases)[:5]} (generic mechanisms alone do not "
            f"establish attribution). Target anchor sentence_ids in document: {hint_anchors}."
        )
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L3_attribution",
                check_name="target_anchor_grounding_check",
                verdict=verdict_g,
                reason=msg,
                round_index=round_index,
            )
        )
        return AdjudicatedProposal(
            proposal_id=proposal_id,
            version_id=doc.version_id,
            proposal=proposal,
            resolved_reference_entry_ids=resolved_refs,
            verdict=verdict_g,
            verification_records=records,
            gap_message=msg,
            fingerprint=fp,
        )

    # 5. Positive sentiment target check
    if proposal.sentiment == "positive" and not (
        proposal.sentiment_target and proposal.sentiment_target.strip()
    ):
        verdict_p: ProposalAdjudicationVerdict = (
            "NEEDS_EVIDENCE" if can_request_followup else "ABSTAIN"
        )
        msg = f"{proposal_id}: sentiment='positive' requires an explicit non-empty sentiment_target."
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L3_attribution",
                check_name="positive_sentiment_target_check",
                verdict=verdict_p,
                reason=msg,
                round_index=round_index,
            )
        )
        return AdjudicatedProposal(
            proposal_id=proposal_id,
            version_id=doc.version_id,
            proposal=proposal,
            resolved_reference_entry_ids=resolved_refs,
            verdict=verdict_p,
            verification_records=records,
            gap_message=msg,
            fingerprint=fp,
        )

    # 6. Semantic expansion check between structured fields and final Chinese statement
    expansion_err = check_statement_vs_structured_fields(proposal)
    if expansion_err is not None:
        verdict_se: ProposalAdjudicationVerdict = (
            "NEEDS_EVIDENCE" if can_request_followup else "ABSTAIN"
        )
        msg = f"{proposal_id}: Semantic expansion detected — {expansion_err}"
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L3_attribution",
                check_name="statement_semantic_alignment_check",
                verdict=verdict_se,
                reason=msg,
                round_index=round_index,
            )
        )
        return AdjudicatedProposal(
            proposal_id=proposal_id,
            version_id=doc.version_id,
            proposal=proposal,
            resolved_reference_entry_ids=resolved_refs,
            verdict=verdict_se,
            verification_records=records,
            gap_message=msg,
            fingerprint=fp,
        )

    # 7. Whole-paper `background` blocked when unread explicit anchors remain
    active_prop = proposal
    if proposal.action == "background" and is_sole_proposal_in_batch and unread_anchors:
        if can_request_followup:
            msg = (
                f"{proposal_id}: Cannot conclude whole-paper 'background' while explicit anchor sentences "
                f"{unread_anchors[:6]} in other sections remain unread."
            )
            records.append(
                VerificationRecord(
                    target_object_id=proposal_id,
                    layer="L3_attribution",
                    check_name="unread_anchors_before_background",
                    verdict="NEEDS_EVIDENCE",
                    reason=msg,
                    round_index=round_index,
                )
            )
            return AdjudicatedProposal(
                proposal_id=proposal_id,
                version_id=doc.version_id,
                proposal=proposal,
                resolved_reference_entry_ids=resolved_refs,
                verdict="NEEDS_EVIDENCE",
                verification_records=records,
                gap_message=msg,
                fingerprint=fp,
            )
        active_prop = proposal.model_copy(
            update={
                "scope": f"所查片段仅见背景（尚有 {len(unread_anchors)} 处锚点未读完）",
                "text": f"所查片段仅见背景引用：{proposal.text}",
            }
        )
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L3_attribution",
                check_name="unread_anchors_scope_bound",
                verdict="RESTRICT_SCOPE",
                reason=f"Scoped background finding to read passages ({len(unread_anchors)} anchors unread).",
                round_index=round_index,
            )
        )
        return AdjudicatedProposal(
            proposal_id=proposal_id,
            version_id=doc.version_id,
            proposal=active_prop,
            resolved_reference_entry_ids=resolved_refs,
            verdict="RESTRICT_SCOPE",
            verification_records=records,
            fingerprint=fp,
        )

    # 8. Calibrated grouped-citation risk check
    l3_risks: list[str] = []
    specific_anchor_sids = [
        a.sentence_id
        for a in anchors
        if not is_pure_grouped_without_literal_alias([a], target_aliases)
    ]
    if (
        active_prop.action in (POSITIVE_SUBSTANTIVE_ACTIONS | {"compare"})
        and is_pure_grouped_without_literal_alias(sents, target_aliases)
    ):
        unselected_specific = [
            sid
            for sid in specific_anchor_sids
            if sid not in set(active_prop.sentence_ids)
        ]
        if (unread_anchors or unselected_specific) and can_request_followup:
            hint_sids = (unread_anchors or unselected_specific)[:6]
            msg = (
                f"{proposal_id}: Sentence(s) {active_prop.sentence_ids} contain only a grouped/range citation "
                f"without naming the target method, while other anchor/specific passages {hint_sids} exist. "
                "Inspect or include specific method/baseline passages first."
            )
            records.append(
                VerificationRecord(
                    target_object_id=proposal_id,
                    layer="L3_attribution",
                    check_name="grouped_citation_guard",
                    verdict="NEEDS_EVIDENCE",
                    reason=msg,
                    round_index=round_index,
                )
            )
            return AdjudicatedProposal(
                proposal_id=proposal_id,
                version_id=doc.version_id,
                proposal=active_prop,
                resolved_reference_entry_ids=resolved_refs,
                verdict="NEEDS_EVIDENCE",
                verification_records=records,
                gap_message=msg,
                fingerprint=fp,
            )

        risk_msg = (
            "grouped_citation_without_literal_alias: escalated to L4 debiased semantic falsification."
        )
        l3_risks.append(risk_msg)
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L3_attribution",
                check_name="grouped_citation_risk_flagged",
                verdict="NEEDS_REVIEW",
                reason=risk_msg,
                round_index=round_index,
            )
        )

    if any(p in active_prop.text for p in _UNCONDITIONAL_SUPERIORITY_PHRASES):
        sup_msg = (
            "unconditional_superiority_claim_in_text: escalated to L4 debiased semantic falsification "
            "against raw sentences and scope."
        )
        l3_risks.append(sup_msg)
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L3_attribution",
                check_name="unconditional_superiority_scope_risk",
                verdict="NEEDS_REVIEW",
                reason=sup_msg,
                round_index=round_index,
            )
        )

    if grounding_status == "coreference_window":
        coref_msg = (
            f"cross_sentence_coreference_risk: relies on same-paragraph anchor {coref_sids}; "
            "escalated to L4 debiased semantic falsification."
        )
        l3_risks.append(coref_msg)
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L3_attribution",
                check_name="cross_sentence_coreference_risk",
                verdict="NEEDS_REVIEW",
                reason=coref_msg,
                round_index=round_index,
            )
        )

    if l3_risks:
        return AdjudicatedProposal(
            proposal_id=proposal_id,
            version_id=doc.version_id,
            proposal=active_prop,
            resolved_reference_entry_ids=resolved_refs,
            l3_risk_flags=l3_risks,
            verdict="NEEDS_REVIEW",
            verification_records=records,
            fingerprint=fp,
        )

    records.append(
        VerificationRecord(
            target_object_id=proposal_id,
            layer="L3_attribution",
            check_name="l2_l3_combined",
            verdict="PASS",
            reason="Passed L2 source binding, delivered-context check, and L3 attribution checks.",
            round_index=round_index,
        )
    )
    return AdjudicatedProposal(
        proposal_id=proposal_id,
        version_id=doc.version_id,
        proposal=active_prop,
        resolved_reference_entry_ids=resolved_refs,
        verdict="PASS",
        verification_records=records,
        fingerprint=fp,
    )


def adjudicate_submitted_proposals(
    proposals: Sequence[CandidateClaimProposal],
    *,
    doc: ParsedDocumentIndex,
    binding: TargetReferenceBinding,
    delivered_sentence_ids: set[str],
    read_sentence_ids: set[str],
    target_aliases: Sequence[str],
    can_request_followup: bool,
    failed_fingerprints_at_epoch: dict[str, ProposalAdjudicationVerdict] | None = None,
    round_index: int = 1,
    id_prefix: str = "proposal",
    enable_l3_semantic_checks: bool = True,
) -> BatchAdjudicationResult:
    """Adjudicate a batch of proposals independently without coupling passing & failing items."""
    ready: list[AdjudicatedProposal] = []
    needs_ev: list[AdjudicatedProposal] = []
    failed: list[AdjudicatedProposal] = []
    sole = len(proposals) == 1
    prior_map = failed_fingerprints_at_epoch or {}

    for idx, prop in enumerate(proposals):
        pid = f"{id_prefix}_r{round_index}_{idx + 1}"
        fp = compute_proposal_fingerprint(doc.version_id, prop)
        adj = adjudicate_single_proposal(
            proposal_id=pid,
            proposal=prop,
            doc=doc,
            binding=binding,
            delivered_sentence_ids=delivered_sentence_ids,
            read_sentence_ids=read_sentence_ids,
            target_aliases=target_aliases,
            can_request_followup=can_request_followup,
            is_sole_proposal_in_batch=sole,
            prior_failed_verdict_at_same_epoch=prior_map.get(fp),
            round_index=round_index,
            enable_l3_semantic_checks=enable_l3_semantic_checks,
        )
        if adj.verdict in {"PASS", "NEEDS_REVIEW", "RESTRICT_SCOPE"}:
            ready.append(adj)
        elif adj.verdict == "NEEDS_EVIDENCE":
            needs_ev.append(adj)
        else:
            failed.append(adj)

    return BatchAdjudicationResult(
        ready_for_l4=ready,
        needs_evidence=needs_ev,
        terminal_failed=failed,
    )


def narrow_proposal_scope_once(
    proposal: CandidateClaimProposal,
    l4_result: L4FalsificationResult,
) -> CandidateClaimProposal | None:
    """Deterministic single-shot `RESTRICT_SCOPE` sanitizing over-claims when L4 flags ambiguity."""
    qualifier = (
        l4_result.counterexample
        or l4_result.strongest_alternative_reading
        or l4_result.reason
    ).strip()
    if not qualifier:
        return None
    new_action = proposal.action
    new_sentiment = proposal.sentiment
    new_sentiment_target = proposal.sentiment_target
    qual_low = qualifier.lower()
    if proposal.action == "adopt" and "baseline" in qual_low:
        new_action = "compare"
    elif proposal.action == "adopt" and ("dataset" in qual_low or "resource" in qual_low):
        new_action = "reuse_resource"
    if proposal.sentiment == "positive" and (
        "causal" in qual_low or "praise" in qual_low or "descriptive" in qual_low
    ):
        new_sentiment = "descriptive"
        new_sentiment_target = None

    cleaned_txt = proposal.text
    for phrase in (*_UNCONDITIONAL_EXPANSION_PHRASES, *_STRONG_PRAISE_PHRASES):
        cleaned_txt = cleaned_txt.replace(phrase, "在该设定下表现较优")

    short_qual = qualifier[:140]
    narrowed_scope = f"{proposal.scope} [限定条件: {short_qual}]"
    narrowed_text = f"在限定范围（{proposal.scope}）内：{cleaned_txt}"
    return proposal.model_copy(
        update={
            "action": new_action,
            "sentiment": new_sentiment,
            "sentiment_target": new_sentiment_target,
            "scope": narrowed_scope,
            "text": narrowed_text,
        }
    )


async def run_l4_semantic_verification(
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
    chronology_class: str | None = None,
) -> tuple[L4FalsificationResult | None, VerificationRecord]:
    """Run independent debiased L4 semantic review against raw sentences and actual Chinese `text`."""
    smap = doc.sentence_map()
    ordered_sids = [s.sentence_id for s in doc.sentences]
    sid_to_pos = {sid: idx for idx, sid in enumerate(ordered_sids)}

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
    l4_payload["published_chinese_statement_to_verify"] = proposal.text
    if proposal.limiting_sentence_ids:
        l4_payload["explicit_limiting_sentence_ids"] = list(
            proposal.limiting_sentence_ids
        )
    if chronology_class:
        l4_payload["edge_chronology_class"] = chronology_class
    if l3_risk_flags:
        l4_payload["l3_attribution_risk_flags"] = list(l3_risk_flags)

    messages = [
        {"role": "system", "content": L4_DEBIASED_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Evaluate the structured proposition and exact published Chinese statement strictly "
                "against the raw numbered sentences below across all 7 semantic dimensions, and return "
                "ONLY one valid L4FalsificationResult JSON object:\n\n"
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
        isolation_meta={
            "doc_text_sha256": doc.text_sha256,
            "version_id": doc.version_id,
        },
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


def materialize_non_published_claim(
    *,
    claim_id: str,
    edge_id: str,
    adj: AdjudicatedProposal,
) -> Claim:
    """Persist an isolated `REJECT` / exhausted-`NEEDS_EVIDENCE` / `ABSTAIN` proposal with full audit trail."""
    status: Literal["rejected", "abstained"] = (
        "rejected" if adj.verdict == "REJECT" else "abstained"
    )
    retargeted_records = [
        r.model_copy(update={"target_object_id": claim_id})
        for r in adj.verification_records
    ]
    return Claim(
        claim_id=claim_id,
        edge_id=edge_id,
        contribution_id=adj.proposal.contribution_id,
        subject=adj.proposal.subject,
        action=adj.proposal.action,
        object=adj.proposal.object,
        scope=adj.proposal.scope,
        sentiment=adj.proposal.sentiment,
        sentiment_target=adj.proposal.sentiment_target,
        text=adj.proposal.text,
        support_sets=[],
        limiting_evidence_ids=[],
        unresolved_conflict=(adj.verdict in {"NEEDS_EVIDENCE", "ABSTAIN"}),
        review=retargeted_records,
        status=status,
        reason=adj.gap_message or f"halted_at_l2_l3:{adj.verdict}",
        raw_explanation=adj.proposal.explanation,
    )


async def verify_and_materialize_approved_proposal(
    *,
    study_id: str,
    edge: CitationEdge,
    claim_id: str,
    claim_index: int,
    adj: AdjudicatedProposal,
    doc: ParsedDocumentIndex,
    evidence_pool: dict[str, Evidence],
    target_contrib_ev_ids: Sequence[str],
    target_date_ev_ids: Sequence[str],
    ver_date_ev_id: str | None,
    target_in_text_markers: Sequence[str],
    target_exclusive_aliases: Sequence[str],
    non_exclusive_generic_mechanisms: Sequence[str],
    gateway: OpenAICompatibleGateway,
    store: StudyStore,
    enable_l4_verifier: bool = True,
) -> Claim:
    """Slice exact PDF evidence, run L4 debiased review (with at most 1 scope restriction), & materialize `Claim`."""
    active_prop = adj.proposal
    body_ev_prefix = f"ev:body:{edge.edge_id}:{claim_index}"
    body_evs = evidences_from_sentence_ids(
        doc,
        active_prop.sentence_ids,
        evidence_id_prefix=body_ev_prefix,
        kind="body",
    )
    body_ev_ids: list[str] = []
    for bev in body_evs:
        evidence_pool[bev.evidence_id] = bev
        body_ev_ids.append(bev.evidence_id)

    limiting_ev_ids: list[str] = []
    if active_prop.limiting_sentence_ids:
        lim_ev_prefix = f"ev:limit:{edge.edge_id}:{claim_index}"
        lim_evs = evidences_from_sentence_ids(
            doc,
            active_prop.limiting_sentence_ids,
            evidence_id_prefix=lim_ev_prefix,
            kind="body",
        )
        for lev in lim_evs:
            evidence_pool[lev.evidence_id] = lev
            limiting_ev_ids.append(lev.evidence_id)

    ref_ev_ids = [
        f"ev:ref:{edge.edge_id}:{adj.version_id}:{rid}"
        for rid in adj.resolved_reference_entry_ids
        if f"ev:ref:{edge.edge_id}:{adj.version_id}:{rid}" in evidence_pool
    ]

    review_records: list[VerificationRecord] = [
        r.model_copy(
            update={
                "target_object_id": claim_id,
                "evidence_ids": r.evidence_ids or list(body_ev_ids),
            }
        )
        for r in adj.verification_records
    ]

    needs_l4 = (
        active_prop.action in SUBSTANTIVE_CLAIM_ACTIONS
        or active_prop.sentiment == "positive"
        or bool(adj.l3_risk_flags)
    )

    if needs_l4 and enable_l4_verifier:
        l4_res, l4_rec = await run_l4_semantic_verification(
            study_id=study_id,
            edge_id=edge.edge_id,
            claim_index=claim_index,
            round_tag="r1",
            proposal=active_prop,
            doc=doc,
            gateway=gateway,
            store=store,
            l3_risk_flags=adj.l3_risk_flags,
            target_in_text_markers=target_in_text_markers,
            target_exclusive_aliases=target_exclusive_aliases,
            non_exclusive_generic_mechanisms=non_exclusive_generic_mechanisms,
            chronology_class=edge.chronology,
        )
        l4_rec.target_object_id = claim_id
        review_records.append(l4_rec)

        if l4_res is not None and l4_res.verdict in {
            "AMBIGUOUS",
            "INSUFFICIENT_CONTEXT",
        }:
            narrowed = narrow_proposal_scope_once(active_prop, l4_res)
            if narrowed is not None and check_statement_vs_structured_fields(narrowed) is None:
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
                _, l4_rec2 = await run_l4_semantic_verification(
                    study_id=study_id,
                    edge_id=edge.edge_id,
                    claim_index=claim_index,
                    round_tag="r2_restricted",
                    proposal=active_prop,
                    doc=doc,
                    gateway=gateway,
                    store=store,
                    l3_risk_flags=adj.l3_risk_flags,
                    target_in_text_markers=target_in_text_markers,
                    target_exclusive_aliases=target_exclusive_aliases,
                    non_exclusive_generic_mechanisms=non_exclusive_generic_mechanisms,
                    chronology_class=edge.chronology,
                )
                l4_rec2.target_object_id = claim_id
                l4_rec2.round_index = 2
                review_records.append(l4_rec2)
    elif needs_l4 and not enable_l4_verifier:
        review_records.append(
            VerificationRecord(
                target_object_id=claim_id,
                layer="L4_semantic",
                check_name="experiment_l4_disabled",
                verdict="NEEDS_REVIEW",
                reason="L4 semantic verifier disabled in experimental ablation mode (autonomous_no_verifier).",
                evidence_ids=list(body_ev_ids),
            )
        )

    support_set = list(
        dict.fromkeys(
            [
                *target_contrib_ev_ids,
                *target_date_ev_ids,
                *([ver_date_ev_id] if ver_date_ev_id else []),
                *ref_ev_ids,
                *body_ev_ids,
            ]
        )
    )

    claim_obj = Claim(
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
        support_sets=[support_set],
        limiting_evidence_ids=limiting_ev_ids,
        unresolved_conflict=False,
        review=review_records,
        raw_explanation=active_prop.explanation,
        experiment_unverified=(not enable_l4_verifier),
    )
    return claim_obj
