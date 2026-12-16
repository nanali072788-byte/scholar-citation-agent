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

from .biblio import ReferenceEntry, TargetReferenceBinding, text_mentions_any_alias
from .context import (
    ReadingContextBudget,
    ReadingFindingsState,
    ReadingTaskSpec,
    build_context,
    find_explicit_anchor_sentences,
)
from .gateway import OpenAICompatibleGateway
from .publication import POSITIVE_SUBSTANTIVE_ACTIONS, SUBSTANTIVE_CLAIM_ACTIONS
from .reading import (
    FootnoteEntry,
    IndexedCaption,
    IndexedSentence,
    ParsedDocumentIndex,
    evidences_from_caption_ids,
    evidences_from_footnote_ids,
    evidences_from_sentence_ids,
)
from .retrieval import LayoutBlockOverlay, LevelBLayoutOverlay
from .schemas import (
    CandidateClaimProposal,
    CitationEdge,
    CitationEvaluation,
    CitationSemantics,
    Claim,
    Evidence,
    EvidenceLocator,
    L4DebiasedProposition,
    L4FalsificationResult,
    NumberedRawSentence,
    StrictModel,
    VerificationRecord,
    Work,
    check_claim_semantics_projection_consistency,
    infer_semantics_from_legacy_fields,
    project_semantics_to_legacy_action,
)
from .store import EdgeBudgetController, StudyStore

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
1. A structured proposition (`subject`, `action`, `object`, `scope`, `sentiment`, `sentiment_target`, authoritative `orthogonal_semantics`, and the exact final Chinese statement `published_chinese_statement_to_verify` / `neutral_statement` to be published).
2. Raw numbered sentences, captions, tables, visual observations, and any limiting/qualifying sentences extracted directly from the citing document.
3. Optional `neutral_target_grounding` listing the target work's neutral in-text citation markers in this document (`target_in_text_markers`), its exclusive method names (`target_exclusive_aliases`), domain-wide generic mechanisms (`non_exclusive_generic_mechanisms`), and edge chronology class.

Attempt to FALSIFY or detect semantic over-claiming across ALL SEVEN dimensions AND the EIGHT specific over-claim traps strictly against the raw materials:
1. OBJECT (`对象`): Do the sentences actually cite `target_in_text_markers` or name `target_exclusive_aliases`? If they only mention a `non_exclusive_generic_mechanisms` term (e.g. generic `DiT`, `Flow Matching`, `ConvNeXt`, `POMDP`, `GNN`, `Transformer`) or cite a different paper's reference marker without naming/citing the target, return `CONTRADICTED`!
2. ACTION & OPERATION (`行为与操作` — independently distinguish inspiration, operational use, adaptation, direct extension, resource reuse, comparison, evaluation, and critique):
   - INSPIRATION vs ADOPTION/EXTENSION: Phrases such as `"inspired by"`, `"motivated by"`, `"based on"`, or `"following"` (especially in grouped citations like `"inspired by recent models [26, 27], we design..."`) WITHOUT concrete target-specific component execution or direct architectural inheritance support ONLY `operation="inspired_by"` (`action="background"`), NEVER `adopt` or `extend` (`CONTRADICTED` or `RESTRICT_SCOPE`).
   - MISATTRIBUTED INNOVATION: Never attribute a mechanism newly designed by the citing paper (e.g. `"inspired by [26, 27], we design sentence-level alignment"`) as an existing component of the target work!
   - GROUPED CITATIONS: Grouped/range citations listing multiple works together without differentiating the target cannot support individual `adopt`, `extend`, or target-exclusive `evaluate`/`positive` (`CONTRADICTED` or `RESTRICT_SCOPE`). Shared properties explicitly stated across co-cited methods must restrict `evaluation.target` to `"joint_cited_works"` (never individual `sentiment="positive"` on `target_work`).
   - PARENTHETICAL EXAMPLES: Interchangeable tool examples (e.g. `"(e.g., F5-TTS [20], MeloTTS [154])"`) do NOT establish actual deployment (`CONTRADICTED` or `RESTRICT_SCOPE`).
   - RESOURCE REUSE vs ADOPTION/EXTENSION: Reusing a dataset, evaluation protocol, weights, or generated audio samples (`reuse_resource`) MUST NOT be upgraded to algorithmic `adopt` or `extend`.
   - OPERATIONAL USE / MODIFIED BASELINE vs EXTENSION: Running or modifying a target model as a base module or experimental baseline (`use` / `adapt` / `compare`) MUST NOT be upgraded to `extend` unless the citing paper builds its primary new contribution directly atop the target's specific architecture/algorithm.
3. CONDITIONS & CAUSALITY (`条件与因果`): Verify experimental setups, structural modifications, dataset/language bounds, or survey-only context are accurately stated in `scope` and `published_chinese_statement_to_verify`, and verify no fabricated causal links were added beyond raw text.
4. CHRONOLOGY (`时间`): Ensure `published_chinese_statement_to_verify` does not claim impossible temporal causality.
5. SENTIMENT & TARGET (`评价对象`): Verify explicit praise (`sentiment="positive"` / `evaluation.target="target_work"`), joint group praise (`evaluation.target="joint_cited_works"`), objective adoption, and critique (`negative` judgment of an actual target limitation, NOT merely reporting higher metrics for the citing paper) independently. Never transfer positive praise from the citing paper's own system or another baseline to the target work.
6. STATEMENT vs STRUCTURED PROPOSITION (`中文陈述一致性`): Reject or `RESTRICT_SCOPE` if `published_chinese_statement_to_verify` smuggles stronger claims (e.g. inheritance, praise, or broader scope) than what the structured semantics and raw sentences prove!
7. LIMITATIONS & COUNTEREXAMPLES (`限制与反例`): If the raw sentences include caveats, trade-offs, or alternative backbone attributions (e.g. backbone actually following a sibling citation `[26]`), `published_chinese_statement_to_verify` and `scope` must not hide or contradict them.

Verdict policy:
- `SUPPORTED`: Every element of `orthogonal_semantics` AND `published_chinese_statement_to_verify` is strictly proven by the delivered raw materials.
- `CONTRADICTED`: Target attribution is wrong, innovation/praise is misattributed, or direct inheritance/adoption is contradicted by the text.
- `RESTRICT_SCOPE`: A narrower claim (e.g. `inspired_by` / `background` / `joint_cited_works` / `compare` / scoped condition) is supported by the delivered text -> state the exact narrowing in `strongest_alternative_reading`, AND populate `narrowed_scope_zh` and `narrowed_statement_zh` with the exact narrowed Chinese scope and narrowed Chinese statement strictly proven by the raw materials (omitting any unverified dataset/metric names, unsupported praise/critique, or unverified causal/inheritance phrases), plus `narrowed_operation` / `narrowed_purpose` / `narrowed_clear_evaluation` when downgrading operation or evaluative polarity.
- `NEEDS_EVIDENCE`: The cited snippet references another section, table, figure, or method detail in the paper needed to resolve ambiguity.
- `AMBIGUOUS` / `INSUFFICIENT_CONTEXT`: Evidence remains indeterminate and cannot safely support the claim as stated.

Output ONLY a single JSON object matching `L4FalsificationResult`:
{
  "verdict": "SUPPORTED | CONTRADICTED | AMBIGUOUS | INSUFFICIENT_CONTEXT | NEEDS_EVIDENCE | RESTRICT_SCOPE",
  "counterexample": "<specific contradicting/qualifying quote from numbered_sentences, or null>",
  "strongest_alternative_reading": "<strongest narrower reading supported by raw text, or null>",
  "reason": "<concise neutral justification grounded in sentence_ids>",
  "narrowed_operation": "<optional narrowed CitationOperation when verdict is RESTRICT_SCOPE, else null>",
  "narrowed_purpose": "<optional narrowed CitationPurpose when verdict is RESTRICT_SCOPE, else null>",
  "narrowed_clear_evaluation": false,
  "narrowed_scope_zh": "<optional exact narrowed Chinese scope strictly supported by raw text when verdict is RESTRICT_SCOPE, else null>",
  "narrowed_statement_zh": "<optional exact narrowed Chinese statement strictly supported by raw text when verdict is RESTRICT_SCOPE, else null>"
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


class ResolvedEvidenceBundle(StrictModel):
    """Unified, deterministically verified evidence bundle shared across Explorer, L2/L3, L4, and L5."""

    version_id: str
    body_sentences: list[IndexedSentence] = Field(default_factory=list)
    captions: list[IndexedCaption] = Field(default_factory=list)
    footnotes: list[FootnoteEntry] = Field(default_factory=list)
    table_regions: list[LayoutBlockOverlay] = Field(default_factory=list)
    visual_regions: list[Evidence] = Field(default_factory=list)
    reference_entries: list[ReferenceEntry] = Field(default_factory=list)
    limiting_sentences: list[IndexedSentence] = Field(default_factory=list)
    limiting_captions: list[IndexedCaption] = Field(default_factory=list)

    @property
    def evidence_kinds_present(self) -> list[str]:
        kinds: list[str] = []
        if self.body_sentences:
            kinds.append("body")
        if self.captions:
            kinds.append("caption")
        if self.footnotes:
            kinds.append("footnote")
        if self.table_regions:
            kinds.append("table")
        if self.visual_regions:
            kinds.append("visual_region")
        if self.reference_entries:
            kinds.append("reference_entry")
        return kinds

    @property
    def primary_material_ids(self) -> list[str]:
        return list(
            dict.fromkeys(
                [
                    *(s.sentence_id for s in self.body_sentences),
                    *(c.caption_id for c in self.captions),
                    *(f.footnote_id for f in self.footnotes),
                    *(t.block_id for t in self.table_regions),
                    *(v.evidence_id for v in self.visual_regions),
                ]
            )
        )

    @property
    def limiting_material_ids(self) -> list[str]:
        return list(
            dict.fromkeys(
                [
                    *(s.sentence_id for s in self.limiting_sentences),
                    *(c.caption_id for c in self.limiting_captions),
                ]
            )
        )


class DirectedEvidenceGap(StrictModel):
    """Anti-confirmation-bias directed gap returned to the model (NEVER auto-attaches evidence)."""

    verdict: Literal["NEEDS_EVIDENCE"] = "NEEDS_EVIDENCE"
    gap: str
    candidate_material_ids: list[str] = Field(default_factory=list)
    allowed_outcomes: list[Literal["add_evidence", "restrict_scope", "withdraw"]] = Field(
        default_factory=lambda: ["add_evidence", "restrict_scope", "withdraw"]
    )


class AdjudicatedProposal(StrictModel):
    proposal_id: str
    version_id: str
    proposal: CandidateClaimProposal
    verdict: ProposalAdjudicationVerdict
    resolved_reference_entry_ids: list[str] = Field(default_factory=list)
    resolved_bundle: ResolvedEvidenceBundle | None = None
    l3_risk_flags: list[str] = Field(default_factory=list)
    verification_records: list[VerificationRecord] = Field(default_factory=list)
    gap_message: str | None = None
    directed_gap: DirectedEvidenceGap | None = None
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
    """Formal structural proof requirements for an academic claim category (F4.3 12-class taxonomy)."""

    claim_category: str
    required_evidence_kinds: list[str]
    requires_body_usage_beyond_url: bool = False
    requires_explicit_evaluation_target: bool = False
    requires_modification_scope: bool = False
    requires_direct_inheritance_grounding: bool = False
    requires_joint_scope_disclosure: bool = False
    requires_independent_person_evidence: bool = False
    description: str


PROOF_OBLIGATIONS: dict[str, ProofObligation] = {
    "mention": ProofObligation(
        claim_category="mention",
        required_evidence_kinds=["body", "reference_entry"],
        description="Explicit citation relationship with in-text location and target reference binding.",
    ),
    "background": ProofObligation(
        claim_category="background",
        required_evidence_kinds=["body", "reference_entry"],
        description="Target situated in research background, related work survey, or conceptual inspiration.",
    ),
    "compare": ProofObligation(
        claim_category="compare",
        required_evidence_kinds=["body", "reference_entry"],
        requires_body_usage_beyond_url=True,
        description="Explicit experimental, performance, or methodological comparison object and context.",
    ),
    "adopt": ProofObligation(
        claim_category="adopt",
        required_evidence_kinds=["body", "reference_entry"],
        requires_body_usage_beyond_url=True,
        description="Concrete target object plus explicit operational execution or actual usage behavior.",
    ),
    "adapt": ProofObligation(
        claim_category="adapt",
        required_evidence_kinds=["body", "reference_entry"],
        requires_body_usage_beyond_url=True,
        requires_modification_scope=True,
        description="Actual operational usage of target material plus specific modification description.",
    ),
    "extend": ProofObligation(
        claim_category="extend",
        required_evidence_kinds=["body", "reference_entry"],
        requires_body_usage_beyond_url=True,
        requires_modification_scope=True,
        requires_direct_inheritance_grounding=True,
        description="Identified target contribution, direct structural/algorithmic inheritance, and new contribution built atop it.",
    ),
    "reuse_resource": ProofObligation(
        claim_category="reuse_resource",
        required_evidence_kinds=["body", "reference_entry"],
        requires_body_usage_beyond_url=True,
        description="Explicit specification of reused data, weights, code, generated outputs, or evaluation protocol beyond footnote URL.",
    ),
    "positive_evaluation": ProofObligation(
        claim_category="positive_evaluation",
        required_evidence_kinds=["body", "reference_entry"],
        requires_explicit_evaluation_target=True,
        description="Explicit positive evaluative expression clearly directed at the cited target work or its specific contribution.",
    ),
    "critique": ProofObligation(
        claim_category="critique",
        required_evidence_kinds=["body", "reference_entry"],
        requires_explicit_evaluation_target=True,
        description="Explicit judgment of an actual limitation of the target work, distinct from merely reporting higher citing-paper metrics.",
    ),
    "joint_evaluation": ProofObligation(
        claim_category="joint_evaluation",
        required_evidence_kinds=["body", "reference_entry"],
        requires_explicit_evaluation_target=True,
        requires_joint_scope_disclosure=True,
        description="Shared property or evaluation explicitly attributed across multiple co-cited works, strictly bounded to joint scope.",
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
    """Verify Tier-1 structural proof obligations across operational AND evaluative dimensions."""
    categories: list[str] = []
    sem = prop.semantics
    if sem is not None and sem.operation == "adapt":
        categories.append("adapt")
    elif sem is not None and sem.operation == "inspired_by":
        categories.append("background")
    elif prop.action in PROOF_OBLIGATIONS:
        categories.append(prop.action)
    elif prop.action == "evaluate":
        categories.append("positive_evaluation")
    else:
        categories.append("mention")

    if sem is not None and sem.evaluation is not None:
        if sem.evaluation.target == "joint_cited_works":
            categories.append("joint_evaluation")
        elif sem.evaluation.polarity == "positive" and sem.evaluation.target == "target_work":
            categories.append("positive_evaluation")
        elif sem.evaluation.polarity == "negative" and sem.evaluation.target == "target_work":
            categories.append("critique")
    elif prop.sentiment == "positive":
        categories.append("positive_evaluation")
    elif prop.sentiment == "negative" or prop.action == "critique":
        categories.append("critique")

    present = set(evidence_kinds_present)
    missing: list[str] = []

    for cat in dict.fromkeys(categories):
        obligation = PROOF_OBLIGATIONS.get(cat, PROOF_OBLIGATIONS["mention"])
        for req_kind in obligation.required_evidence_kinds:
            if req_kind == "body":
                if not (present & {"body", "caption", "table", "visual_region"}):
                    if "missing_body_or_figure_evidence" not in missing:
                        missing.append("missing_body_or_figure_evidence")
            elif req_kind not in present:
                err_k = f"missing_{req_kind}_evidence"
                if err_k not in missing:
                    missing.append(err_k)

        if obligation.requires_body_usage_beyond_url:
            # Footnote URL alone (`footnote` only) cannot prove operational usage or resource reuse
            if present <= {"footnote", "reference_entry", "date", "work_contribution"}:
                if "footnote_url_alone_cannot_prove_operational_usage" not in missing:
                    missing.append("footnote_url_alone_cannot_prove_operational_usage")

        if obligation.requires_explicit_evaluation_target:
            if cat == "joint_evaluation":
                has_target = (
                    sem is not None
                    and sem.evaluation is not None
                    and sem.evaluation.target == "joint_cited_works"
                )
            else:
                has_target = bool(prop.sentiment_target and prop.sentiment_target.strip()) or (
                    sem is not None
                    and sem.evaluation is not None
                    and bool(sem.evaluation.target)
                    and sem.evaluation.target != "unspecified"
                )
            if not has_target and "missing_explicit_evaluation_target" not in missing:
                missing.append("missing_explicit_evaluation_target")

        if obligation.requires_joint_scope_disclosure:
            if not prop.scope or prop.scope.strip() == "cited_context":
                if "missing_joint_evaluation_scope_disclosure" not in missing:
                    missing.append("missing_joint_evaluation_scope_disclosure")

        if obligation.requires_modification_scope:
            if not prop.scope or prop.scope.strip() == "cited_context":
                if "missing_specific_modification_or_inheritance_scope" not in missing:
                    missing.append("missing_specific_modification_or_inheritance_scope")

    return (len(missing) == 0), missing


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
    cmap = doc.caption_map()
    all_cited_ids = list(
        dict.fromkeys(
            [
                *prop.sentence_ids,
                *(prop.semantics.evidence_ids if prop.semantics else []),
            ]
        )
    )
    cited_sents = [smap[sid] for sid in all_cited_ids if sid in smap]
    cited_caps = [cmap[cid] for cid in all_cited_ids if cid in cmap]
    if not cited_sents:
        return None
    if any(
        text_mentions_any_alias(s.text, target_aliases) for s in cited_sents
    ) or any(
        text_mentions_any_alias(c.text, target_aliases) for c in cited_caps
    ):
        return None
    has_grouped = any(any(m.is_grouped for m in s.mentions) for s in cited_sents)
    if not has_grouped:
        return None

    cited_pages = {s.page for s in cited_sents}
    cited_set = set(all_cited_ids)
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
    sem_eids = sorted(prop.semantics.evidence_ids) if prop.semantics else []
    sem_leids = sorted(prop.semantics.limiting_evidence_ids) if prop.semantics else []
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
            "semantics_evidence_ids": sem_eids,
            "semantics_limiting_evidence_ids": sem_leids,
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


def resolve_proposal_evidence_bundle(
    *,
    proposal_id: str,
    proposal: CandidateClaimProposal,
    doc: ParsedDocumentIndex,
    binding: TargetReferenceBinding,
    visible_material_ids: set[str],
    observed_material_ids: set[str],
    can_request_followup: bool,
    layout_overlay: LevelBLayoutOverlay | None = None,
    visual_evidence_map: dict[str, Evidence] | None = None,
    round_index: int = 1,
) -> tuple[
    ProposalAdjudicationVerdict | None,
    ResolvedEvidenceBundle | None,
    list[str],
    list[VerificationRecord],
    str | None,
]:
    """Resolve & deterministically verify every cited material ID into a single `ResolvedEvidenceBundle`.

    Enforces `all(...)` existence, active-version membership, strict request-serialized visibility
    (`visible_material_ids`), strict reference binding (zero silent fallback on explicit wrong/unknown
    `reference_entry_ids`), and proof obligations.
    """
    records: list[VerificationRecord] = []
    smap = doc.sentence_map()
    cmap = doc.caption_map()
    fmap = doc.footnote_map()
    rmap = doc.reference_map()
    tmap: dict[str, LayoutBlockOverlay] = (
        {t.block_id: t for t in layout_overlay.tables} if layout_overlay is not None else {}
    )
    vmap: dict[str, Evidence] = dict(visual_evidence_map or {})

    sem_primary_raw = list(proposal.semantics.evidence_ids) if proposal.semantics else []
    sem_limit_raw = (
        list(proposal.semantics.limiting_evidence_ids) if proposal.semantics else []
    )

    # Separate any bibliography entry IDs mistakenly placed in `semantics.evidence_ids`
    sem_ref_ids = [mid for mid in sem_primary_raw if mid in rmap]
    primary_ids = list(
        dict.fromkeys(
            [
                *proposal.sentence_ids,
                *(mid for mid in sem_primary_raw if mid not in rmap),
            ]
        )
    )
    limiting_ids = list(
        dict.fromkeys([*proposal.limiting_sentence_ids, *sem_limit_raw])
    )
    all_content_ids = list(dict.fromkeys([*primary_ids, *limiting_ids]))

    # 1. `all(...)` existence & active-version check across sentences, captions, footnotes, tables, visuals
    unknown_ids: list[str] = []
    cross_version_ids: list[str] = []
    for mid in all_content_ids:
        if mid in smap or mid in cmap or mid in fmap or mid in tmap:
            continue
        if mid in vmap:
            vev = vmap[mid]
            if vev.version_id and vev.version_id != doc.version_id:
                cross_version_ids.append(mid)
            continue
        unknown_ids.append(mid)

    if unknown_ids:
        msg = f"{proposal_id}: Unknown sentence/material IDs {unknown_ids} in {doc.version_id}."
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
        return "REJECT", None, [], records, msg

    if cross_version_ids:
        msg = (
            f"{proposal_id}: Cited visual/material IDs {cross_version_ids} belong to a different "
            f"version than active {doc.version_id}."
        )
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L2_source",
                check_name="cross_version_material_guard",
                verdict="REJECT",
                reason=msg,
                round_index=round_index,
            )
        )
        return "REJECT", None, [], records, msg

    # 2. Strict request-serialized visibility check (`visible_material_ids` vs preview/compacted `observed_material_ids`)
    non_visible_ids = [mid for mid in all_content_ids if mid not in visible_material_ids]
    if non_visible_ids:
        preview_tbl_ids = [
            mid for mid in non_visible_ids if mid in tmap and mid in observed_material_ids
        ]
        evicted_ids = [
            mid
            for mid in non_visible_ids
            if mid in observed_material_ids and mid not in preview_tbl_ids
        ]
        never_seen_ids = [mid for mid in non_visible_ids if mid not in observed_material_ids]
        verdict_u: ProposalAdjudicationVerdict = (
            "NEEDS_EVIDENCE" if can_request_followup else "ABSTAIN"
        )
        if preview_tbl_ids:
            check_nm = "preview_only_material_requires_full_read"
            msg = (
                f"{proposal_id}: Table/block material(s) {preview_tbl_ids} were only delivered as a 240-char "
                f"preview in {doc.version_id}; call read_passages with passage_ids={preview_tbl_ids} "
                "(or inspect_visual_region) to inspect full table content before citing."
            )
        elif never_seen_ids:
            check_nm = "undelivered_evidence_guard"
            msg = (
                f"{proposal_id}: Material(s) {never_seen_ids} exist in document {doc.version_id} "
                "but were NEVER delivered to model context; call read_passages to inspect them before citing."
            )
        else:
            check_nm = "evicted_from_visible_context_guard"
            msg = (
                f"{proposal_id}: Material(s) {evicted_ids} were compacted out of current request-visible "
                f"context in {doc.version_id}; reload verbatim text into visible context before confirming."
            )
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L2_source",
                check_name=check_nm,
                verdict=verdict_u,
                reason=msg,
                round_index=round_index,
            )
        )
        return verdict_u, None, [], records, msg

    # 3. Strict reference entry resolution (`REF_NONEXISTENT` / wrong ref / conflict -> deterministic fail!)
    effective_prop = proposal
    if sem_ref_ids:
        merged_refs = list(dict.fromkeys([*proposal.reference_entry_ids, *sem_ref_ids]))
        effective_prop = proposal.model_copy(update={"reference_entry_ids": merged_refs})

    ref_fail_verdict, resolved_refs, ref_rec, ref_gap = (
        resolve_proposal_reference_binding(
            proposal_id=proposal_id,
            prop=effective_prop,
            doc=doc,
            binding=binding,
            can_request_followup=can_request_followup,
            round_index=round_index,
        )
    )
    if ref_rec is not None:
        records.append(ref_rec)
    if ref_fail_verdict is not None:
        return ref_fail_verdict, None, [], records, ref_gap

    # 4. Assemble typed `ResolvedEvidenceBundle`
    bundle = ResolvedEvidenceBundle(
        version_id=doc.version_id,
        body_sentences=[smap[mid] for mid in primary_ids if mid in smap],
        captions=[cmap[mid] for mid in primary_ids if mid in cmap],
        footnotes=[fmap[mid] for mid in primary_ids if mid in fmap],
        table_regions=[tmap[mid] for mid in primary_ids if mid in tmap],
        visual_regions=[vmap[mid] for mid in primary_ids if mid in vmap],
        reference_entries=[rmap[rid] for rid in resolved_refs if rid in rmap],
        limiting_sentences=[smap[mid] for mid in limiting_ids if mid in smap],
        limiting_captions=[cmap[mid] for mid in limiting_ids if mid in cmap],
    )

    # 5. Tier-1 structural proof obligations strictly on verified `bundle.evidence_kinds_present`
    ok_ob, missing_ob = check_claim_proof_obligations(
        proposal,
        evidence_kinds_present=bundle.evidence_kinds_present,
    )
    if not ok_ob:
        verdict_ob: ProposalAdjudicationVerdict = (
            "NEEDS_EVIDENCE" if can_request_followup else "REJECT"
        )
        msg = (
            f"{proposal_id}: Failed structural proof obligation(s) {missing_ob} "
            f"(verified kinds present: {bundle.evidence_kinds_present})."
        )
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L2_source",
                check_name="proof_obligation_check",
                verdict=verdict_ob,
                reason=msg,
                round_index=round_index,
            )
        )
        return verdict_ob, bundle, resolved_refs, records, msg

    return None, bundle, resolved_refs, records, None


def build_l4_payload_from_bundle(
    *,
    edge_id: str,
    claim_index: int,
    round_tag: str,
    proposal: CandidateClaimProposal,
    doc: ParsedDocumentIndex,
    bundle: ResolvedEvidenceBundle | None = None,
    l3_risk_flags: Sequence[str] = (),
    target_in_text_markers: Sequence[str] = (),
    target_exclusive_aliases: Sequence[str] = (),
    non_exclusive_generic_mechanisms: Sequence[str] = (),
    chronology_class: str | None = None,
) -> tuple[L4DebiasedProposition, dict[str, Any], list[str]]:
    """Build complete verbatim L4 payload including body sentences, captions, limiting items, tables & visuals."""
    smap = doc.sentence_map()
    cmap = doc.caption_map()
    ordered_sids = [s.sentence_id for s in doc.sentences]
    sid_to_pos = {sid: idx for idx, sid in enumerate(ordered_sids)}

    body_ids = (
        [s.sentence_id for s in bundle.body_sentences]
        if bundle is not None
        else [sid for sid in proposal.sentence_ids if sid in smap]
    )
    limit_sids = (
        [s.sentence_id for s in bundle.limiting_sentences]
        if bundle is not None
        else [sid for sid in proposal.limiting_sentence_ids if sid in smap]
    )

    context_sids: list[str] = []
    for sid in [*body_ids, *limit_sids]:
        if sid not in sid_to_pos:
            continue
        pos = sid_to_pos[sid]
        base_para = smap[sid].paragraph_id
        for p in range(max(0, pos - 2), min(len(ordered_sids), pos + 3)):
            cand = ordered_sids[p]
            if abs(p - pos) <= 1 or smap[cand].paragraph_id == base_para:
                if cand not in context_sids:
                    context_sids.append(cand)

    numbered: list[NumberedRawSentence] = [
        NumberedRawSentence(
            sentence_id=sid,
            page=smap[sid].page,
            text=smap[sid].text,
        )
        for sid in context_sids
    ]
    delivered_l4_ids: list[str] = list(context_sids)

    # Collect captions from bundle (or fallback lookup from proposal + semantics.evidence_ids)
    captions_list: list[IndexedCaption] = []
    if bundle is not None:
        captions_list = [*bundle.captions, *bundle.limiting_captions]
    else:
        raw_cids = [
            *proposal.sentence_ids,
            *proposal.limiting_sentence_ids,
            *(proposal.semantics.evidence_ids if proposal.semantics else []),
            *(proposal.semantics.limiting_evidence_ids if proposal.semantics else []),
        ]
        for cid in dict.fromkeys(raw_cids):
            if cid in cmap:
                captions_list.append(cmap[cid])

    for cap in captions_list:
        if cap.caption_id not in delivered_l4_ids:
            numbered.append(
                NumberedRawSentence(
                    sentence_id=cap.caption_id,
                    page=cap.page,
                    text=f"[Caption] {cap.text}",
                )
            )
            delivered_l4_ids.append(cap.caption_id)

    if bundle is not None:
        for fn in bundle.footnotes:
            if fn.footnote_id not in delivered_l4_ids:
                numbered.append(
                    NumberedRawSentence(
                        sentence_id=fn.footnote_id,
                        page=fn.page,
                        text=f"[Footnote] {fn.text}",
                    )
                )
                delivered_l4_ids.append(fn.footnote_id)
        for tbl in bundle.table_regions:
            if tbl.block_id not in delivered_l4_ids:
                numbered.append(
                    NumberedRawSentence(
                        sentence_id=tbl.block_id,
                        page=tbl.page,
                        text=f"[Table] {tbl.text}",
                    )
                )
                delivered_l4_ids.append(tbl.block_id)
        for vis in bundle.visual_regions:
            if vis.evidence_id not in delivered_l4_ids:
                numbered.append(
                    NumberedRawSentence(
                        sentence_id=vis.evidence_id,
                        page=vis.locator.page or 1,
                        text=vis.quote,
                    )
                )
                delivered_l4_ids.append(vis.evidence_id)

    if not numbered:
        numbered.append(
            NumberedRawSentence(
                sentence_id="EMPTY_CONTEXT",
                page=1,
                text="[No resolved verbatim text]",
            )
        )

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
    if proposal.semantics is not None:
        l4_payload["orthogonal_semantics"] = proposal.semantics.model_dump(mode="json")
    if captions_list:
        l4_payload["captions_verbatim"] = [
            {"caption_id": c.caption_id, "page": c.page, "text": c.text}
            for c in captions_list
        ]
    limiting_verbatim: list[dict[str, Any]] = [
        {"material_id": sid, "kind": "sentence", "page": smap[sid].page, "text": smap[sid].text}
        for sid in limit_sids
    ]
    if bundle is not None:
        for lc in bundle.limiting_captions:
            limiting_verbatim.append(
                {"material_id": lc.caption_id, "kind": "caption", "page": lc.page, "text": lc.text}
            )
    if limiting_verbatim:
        l4_payload["explicit_limiting_sentence_ids"] = [m["material_id"] for m in limiting_verbatim]
        l4_payload["limiting_materials_verbatim"] = limiting_verbatim
    if bundle is not None and bundle.table_regions:
        l4_payload["tables_verbatim"] = [
            {"table_id": t.block_id, "page": t.page, "bbox": t.bbox, "text": t.text}
            for t in bundle.table_regions
        ]
    if bundle is not None and bundle.visual_regions:
        l4_payload["visual_regions_verbatim"] = [
            {
                "visual_evidence_id": v.evidence_id,
                "page": v.locator.page,
                "bbox": v.locator.bbox,
                "region_sha256": v.locator.region_sha256,
                "associated_caption": v.locator.associated_caption,
                "quote": v.quote,
                "metadata": v.metadata,
            }
            for v in bundle.visual_regions
        ]
    if bundle is not None and bundle.reference_entries:
        l4_payload["reference_entries_verbatim"] = [
            {
                "entry_id": r.entry_id,
                "ref_number": r.ref_number,
                "year_label": r.year_label,
                "text": r.effective_text,
            }
            for r in bundle.reference_entries
        ]
    if chronology_class:
        l4_payload["edge_chronology_class"] = chronology_class
    if l3_risk_flags:
        l4_payload["l3_attribution_risk_flags"] = list(l3_risk_flags)

    return prop, l4_payload, delivered_l4_ids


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
    layout_overlay: LevelBLayoutOverlay | None = None,
    visual_evidence_map: dict[str, Evidence] | None = None,
) -> AdjudicatedProposal:
    """Adjudicate one `CandidateClaimProposal` independently through L2 and L3 checks."""
    fp = compute_proposal_fingerprint(doc.version_id, proposal)
    records: list[VerificationRecord] = []
    if proposal.legacy_projection_reconciled:
        records.append(
            VerificationRecord(
                target_object_id=proposal_id,
                layer="L1_protocol",
                check_name="semantics_legacy_projection_reconciled",
                verdict="PASS",
                reason=(
                    proposal.legacy_projection_conflict_note
                    or "Reconciled redundant legacy fields to authoritative CitationSemantics."
                ),
                round_index=round_index,
            )
        )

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

    # 1 & 2. Unified `ResolvedEvidenceBundle` resolution (existence, version, request-visibility,
    # reference binding, and structural proof obligations)
    bundle_fail, bundle, resolved_refs, bundle_recs, bundle_gap = (
        resolve_proposal_evidence_bundle(
            proposal_id=proposal_id,
            proposal=proposal,
            doc=doc,
            binding=binding,
            visible_material_ids=delivered_sentence_ids,
            observed_material_ids=(read_sentence_ids | delivered_sentence_ids),
            can_request_followup=can_request_followup,
            layout_overlay=layout_overlay,
            visual_evidence_map=visual_evidence_map,
            round_index=round_index,
        )
    )
    records.extend(bundle_recs)
    if bundle_fail is not None or bundle is None:
        return AdjudicatedProposal(
            proposal_id=proposal_id,
            version_id=doc.version_id,
            proposal=proposal,
            resolved_reference_entry_ids=resolved_refs,
            resolved_bundle=bundle,
            verdict=bundle_fail or "REJECT",
            verification_records=records,
            gap_message=bundle_gap,
            fingerprint=fp,
        )

    sents = bundle.body_sentences
    aux_texts = [
        *(c.text for c in bundle.captions),
        *(t.text for t in bundle.table_regions),
        *(v.quote for v in bundle.visual_regions),
    ]
    aux_mentions_alias = any(
        text_mentions_any_alias(txt, target_aliases) for txt in aux_texts
    )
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
            resolved_bundle=bundle,
            verdict="PASS",
            verification_records=records,
            fingerprint=fp,
        )

    # 3. Same-surname same-year suffix conflict guard (`2018a` vs `2018b`)
    if (
        sents
        and not aux_mentions_alias
        and sentences_have_only_author_year_suffix_conflict(
            sents, binding, target_aliases
        )
    ):
        msg = (
            f"{proposal_id}: Selected sentence(s) {[s.sentence_id for s in sents]} cite conflicting year suffix "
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
            resolved_bundle=bundle,
            verdict="REJECT",
            verification_records=records,
            gap_message=msg,
            fingerprint=fp,
        )

    # 4. Target anchor grounding check (prevents generic-mechanism penetration across body & captions/visuals)
    if sents:
        grounding_status, coref_sids, ungrounded_sids = assess_proposal_target_grounding(
            [s.sentence_id for s in sents], doc, binding, target_aliases
        )
        if grounding_status == "ungrounded" and aux_mentions_alias:
            grounding_status = "direct"
            ungrounded_sids = []
    else:
        aux_has_marker = any(
            mk.lower() in txt.lower()
            for txt in aux_texts
            for mk in neutral_markers
            if mk
        )
        grounding_status = "direct" if (aux_mentions_alias or aux_has_marker) else "ungrounded"
        coref_sids = []
        ungrounded_sids = [] if grounding_status == "direct" else bundle.primary_material_ids

    if grounding_status == "ungrounded":
        hint_anchors = [a.sentence_id for a in anchors[:8]]
        verdict_g: ProposalAdjudicationVerdict = (
            "NEEDS_EVIDENCE" if can_request_followup else "ABSTAIN"
        )
        msg = (
            f"{proposal_id}: Material(s) {ungrounded_sids} do not cite target marker(s) {neutral_markers} "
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
            resolved_bundle=bundle,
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
            resolved_bundle=bundle,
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
            resolved_bundle=bundle,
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
                resolved_bundle=bundle,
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
            resolved_bundle=bundle,
            verdict="RESTRICT_SCOPE",
            verification_records=records,
            fingerprint=fp,
        )

    # 8. Calibrated grouped-citation & Tier-2 risk checks (respecting co-cited captions/tables/visuals!)
    l3_risks: list[str] = list(detect_claim_risk_signals(active_prop))
    if active_prop.legacy_projection_reconciled and any(
        tok in (active_prop.legacy_projection_conflict_note or "")
        for tok in ("sentiment:positive->", "action:extend->", "action:adopt->")
    ):
        l3_risks.append("risk:reconciled_semantics_legacy_drift_requires_l4_review")
    specific_anchor_sids = [
        a.sentence_id
        for a in anchors
        if not is_pure_grouped_without_literal_alias([a], target_aliases)
    ]
    if (
        (
            active_prop.action in (POSITIVE_SUBSTANTIVE_ACTIONS | {"compare"})
            or active_prop.sentiment == "positive"
        )
        and sents
        and not aux_mentions_alias
        and is_pure_grouped_without_literal_alias(sents, target_aliases)
    ):
        # Also check already-observed co-page captions/sentences via `detect_directed_evidence_gap`
        dir_gap = detect_directed_evidence_gap(
            active_prop,
            doc=doc,
            observed_material_ids=sorted(visible_or_read),
            target_aliases=target_aliases,
        )
        unselected_specific = [
            sid
            for sid in specific_anchor_sids
            if sid not in set(bundle.primary_material_ids)
        ]
        claims_individual_inheritance_or_praise = (
            active_prop.action in {"extend", "adopt"}
            or active_prop.sentiment == "positive"
        )
        if (
            dir_gap is not None
            or unread_anchors
            or unselected_specific
            or claims_individual_inheritance_or_praise
        ) and can_request_followup:
            if dir_gap is not None:
                msg = f"{proposal_id}: {dir_gap.gap}"
            elif unread_anchors or unselected_specific:
                hint_sids = (unread_anchors or unselected_specific)[:6]
                msg = (
                    f"{proposal_id}: Sentence(s) {active_prop.sentence_ids} contain only a grouped/range citation "
                    f"without naming the target method, while other anchor/specific passages {hint_sids} exist. "
                    "Inspect or include specific method/baseline passages first."
                )
            else:
                msg = (
                    f"{proposal_id}: Sentence(s) {active_prop.sentence_ids} contain only an undifferentiated "
                    "grouped/range citation without naming the target work, which cannot establish individual "
                    "direct adoption/extension or target-exclusive positive praise. Search/attach target-specific "
                    "evidence, or restrict semantics to 'inspired_by' / 'discuss' (or evaluation.target='joint_cited_works')."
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
                resolved_bundle=bundle,
                verdict="NEEDS_EVIDENCE",
                verification_records=records,
                gap_message=msg,
                directed_gap=dir_gap,
                fingerprint=fp,
            )

        # F4.4: Pure undifferentiated grouped citation (no target-specific alias anywhere in bundle
        # and follow-up exhausted/unavailable) CANNOT be upgraded into individual `extend`, individual
        # `adopt`, or target-exclusive `positive` praise (`target_work`). Group-level `background`,
        # `inspired_by`, `joint_cited_works`, `compare`, or `reuse_resource` remain allowed (with L4).
        if claims_individual_inheritance_or_praise:
            rej_msg = (
                f"{proposal_id}: Undifferentiated grouped citation in {active_prop.sentence_ids} without "
                "any target-naming sentence/caption/table/visual cannot be upgraded into individual "
                f"action={active_prop.action!r} or target-exclusive sentiment={active_prop.sentiment!r}."
            )
            records.append(
                VerificationRecord(
                    target_object_id=proposal_id,
                    layer="L3_attribution",
                    check_name="undifferentiated_grouped_upgrade_guard",
                    verdict="REJECT",
                    reason=rej_msg,
                    round_index=round_index,
                )
            )
            return AdjudicatedProposal(
                proposal_id=proposal_id,
                version_id=doc.version_id,
                proposal=active_prop,
                resolved_reference_entry_ids=resolved_refs,
                resolved_bundle=bundle,
                verdict="REJECT",
                verification_records=records,
                gap_message=rej_msg,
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
        if sup_msg not in l3_risks:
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
            resolved_bundle=bundle,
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
            reason="Passed L2 source binding, delivered-context check, proof obligations, and L3 attribution checks.",
            round_index=round_index,
        )
    )
    return AdjudicatedProposal(
        proposal_id=proposal_id,
        version_id=doc.version_id,
        proposal=active_prop,
        resolved_reference_entry_ids=resolved_refs,
        resolved_bundle=bundle,
        verdict="PASS",
        verification_records=records,
        fingerprint=fp,
    )


def compute_primary_slice_signatures(
    doc: ParsedDocumentIndex,
    adj: AdjudicatedProposal,
) -> tuple[str, ...]:
    """Canonical slice identity across `(version_id, kind, page, char_start, char_end, normalizer_version, content_digest)`."""
    bundle = adj.resolved_bundle
    sigs: list[str] = []
    doc_sha = doc.content_sha256 or doc.text_sha256
    if bundle is not None:
        for s in bundle.body_sentences:
            sigs.append(
                f"{doc.version_id}|body|{s.page}|{s.char_start}|{s.char_end}|{doc.normalizer_version}|{doc_sha}"
            )
        for c in bundle.captions:
            sigs.append(
                f"{doc.version_id}|caption|{c.page}|{c.char_start}|{c.char_end}|{doc.normalizer_version}|{doc_sha}"
            )
        for f in bundle.footnotes:
            sigs.append(
                f"{doc.version_id}|footnote|{f.page}|{f.char_start}|{f.char_end}|{doc.normalizer_version}|{doc_sha}"
            )
        for t in bundle.table_regions:
            t_sha = hashlib.sha256(t.text.encode("utf-8")).hexdigest()[:16]
            sigs.append(f"{doc.version_id}|table|{t.page}|{t.block_id}|{t_sha}|{doc_sha}")
        for v in bundle.visual_regions:
            sigs.append(
                f"{doc.version_id}|visual|{v.locator.page}|{v.locator.region_sha256 or v.evidence_id}|{v.content_sha256 or doc_sha}"
            )
    if not sigs:
        smap = doc.sentence_map()
        for sid in adj.proposal.sentence_ids:
            if sid in smap:
                s = smap[sid]
                sigs.append(
                    f"{doc.version_id}|body|{s.page}|{s.char_start}|{s.char_end}|{doc.normalizer_version}|{doc_sha}"
                )
            else:
                sigs.append(f"{doc.version_id}|id|{sid}|{doc_sha}")
    return tuple(sorted(set(sigs)))


def compute_semantic_proposition_dedup_key(
    doc: ParsedDocumentIndex,
    adj: AdjudicatedProposal,
) -> tuple[Any, ...]:
    """Semantic + slice deduplication key (F4.6): deduplicates mechanical rewrites of the same judgment
    on the identical normalized evidence slice set while preserving distinct operations/purposes/evaluations.
    """
    prop = adj.proposal
    sem = prop.semantics
    op = sem.operation if sem is not None else prop.action
    # Normalize `discuss`/`inspired_by` vs `mention` only when projected action AND purpose match;
    # keep `use`, `adapt`, `extend`, `compare`, `inspired_by` distinct whenever operation/purpose differ.
    purpose = sem.purpose if sem is not None else "legacy"
    eval_pol = (
        sem.evaluation.polarity
        if (sem is not None and sem.evaluation is not None)
        else (prop.sentiment if prop.sentiment != "neutral" else "none")
    )
    eval_tgt = (
        sem.evaluation.target
        if (sem is not None and sem.evaluation is not None)
        else (prop.sentiment_target or "none")
    )
    return (
        doc.version_id,
        compute_primary_slice_signatures(doc, adj),
        prop.action,
        op,
        purpose,
        eval_pol,
        eval_tgt,
    )


def merge_duplicate_adjudicated_proposal(
    existing: AdjudicatedProposal,
    incoming: AdjudicatedProposal,
    *,
    doc: ParsedDocumentIndex,
) -> AdjudicatedProposal:
    """Merge a mechanical duplicate rewrite into `existing` without losing limiting materials or risk flags."""
    merged_lim_sids = list(
        dict.fromkeys(
            [
                *existing.proposal.limiting_sentence_ids,
                *incoming.proposal.limiting_sentence_ids,
            ]
        )
    )
    merged_prop = existing.proposal
    if merged_lim_sids != list(existing.proposal.limiting_sentence_ids):
        new_sem = existing.proposal.semantics
        if new_sem is not None:
            new_sem = new_sem.model_copy(
                update={
                    "limiting_evidence_ids": list(
                        dict.fromkeys([*new_sem.limiting_evidence_ids, *merged_lim_sids])
                    )
                }
            )
        merged_prop = existing.proposal.model_copy(
            update={
                "limiting_sentence_ids": merged_lim_sids,
                "semantics": new_sem,
            }
        )

    merged_bundle = existing.resolved_bundle
    if merged_bundle is not None and incoming.resolved_bundle is not None:
        smap = doc.sentence_map()
        seen_ls = {s.sentence_id for s in merged_bundle.limiting_sentences}
        extra_ls = [
            s
            for s in incoming.resolved_bundle.limiting_sentences
            if s.sentence_id not in seen_ls
        ]
        for lsid in merged_lim_sids:
            if lsid not in seen_ls and lsid in smap:
                extra_ls.append(smap[lsid])
                seen_ls.add(lsid)
        seen_lc = {c.caption_id for c in merged_bundle.limiting_captions}
        extra_lc = [
            c
            for c in incoming.resolved_bundle.limiting_captions
            if c.caption_id not in seen_lc
        ]
        if extra_ls or extra_lc:
            merged_bundle = merged_bundle.model_copy(
                update={
                    "limiting_sentences": [*merged_bundle.limiting_sentences, *extra_ls],
                    "limiting_captions": [*merged_bundle.limiting_captions, *extra_lc],
                }
            )

    merged_risks = list(
        dict.fromkeys([*existing.l3_risk_flags, *incoming.l3_risk_flags])
    )
    merged_verdict = (
        "NEEDS_REVIEW"
        if ("NEEDS_REVIEW" in {existing.verdict, incoming.verdict} or merged_risks)
        else existing.verdict
    )
    merged_recs = list(existing.verification_records)
    merged_recs.append(
        VerificationRecord(
            target_object_id=existing.proposal_id,
            layer="L3_attribution",
            check_name="duplicate_proposition_merged",
            verdict="PASS",
            reason=(
                f"Merged mechanical duplicate proposal {incoming.proposal_id} citing identical normalized "
                "evidence slice(s) and semantic operation/purpose while preserving all limiting conditions."
            ),
        )
    )
    return existing.model_copy(
        update={
            "proposal": merged_prop,
            "resolved_bundle": merged_bundle,
            "l3_risk_flags": merged_risks,
            "verdict": merged_verdict,
            "verification_records": merged_recs,
        }
    )


def deduplicate_adjudicated_proposals(
    items: Sequence[AdjudicatedProposal],
    *,
    doc: ParsedDocumentIndex,
) -> list[AdjudicatedProposal]:
    """Deduplicate mechanical rewrites on identical evidence slices while preserving multi-purpose claims."""
    deduped: list[AdjudicatedProposal] = []
    key_to_index: dict[tuple[Any, ...], int] = {}
    for item in items:
        dkey = compute_semantic_proposition_dedup_key(doc, item)
        if dkey in key_to_index:
            idx = key_to_index[dkey]
            deduped[idx] = merge_duplicate_adjudicated_proposal(
                deduped[idx], item, doc=doc
            )
        else:
            key_to_index[dkey] = len(deduped)
            deduped.append(item)
    return deduped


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
    layout_overlay: LevelBLayoutOverlay | None = None,
    visual_evidence_map: dict[str, Evidence] | None = None,
) -> BatchAdjudicationResult:
    """Adjudicate a batch of proposals independently and deduplicate mechanical same-slice rewrites."""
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
            layout_overlay=layout_overlay,
            visual_evidence_map=visual_evidence_map,
        )
        if adj.verdict in {"PASS", "NEEDS_REVIEW", "RESTRICT_SCOPE"}:
            ready.append(adj)
        elif adj.verdict == "NEEDS_EVIDENCE":
            needs_ev.append(adj)
        else:
            failed.append(adj)

    ready = deduplicate_adjudicated_proposals(ready, doc=doc)

    return BatchAdjudicationResult(
        ready_for_l4=ready,
        needs_evidence=needs_ev,
        terminal_failed=failed,
    )


def narrow_proposal_scope_once(
    proposal: CandidateClaimProposal,
    l4_result: L4FalsificationResult,
) -> CandidateClaimProposal | None:
    """Deterministic single-shot `RESTRICT_SCOPE` updating authoritative `CitationSemantics` and statement."""
    qualifier = (
        l4_result.narrowed_statement_zh
        or l4_result.narrowed_scope_zh
        or l4_result.counterexample
        or l4_result.strongest_alternative_reading
        or l4_result.reason
    ).strip()
    if not qualifier:
        return None

    base_sem: CitationSemantics = proposal.semantics or infer_semantics_from_legacy_fields(
        action=proposal.action,
        object_text=proposal.object,
        scope=proposal.scope,
        sentiment=proposal.sentiment,
        sentiment_target=proposal.sentiment_target,
        evidence_ids=list(proposal.sentence_ids),
        limiting_evidence_ids=list(proposal.limiting_sentence_ids),
    )
    qual_low = " ".join(
        s
        for s in (
            l4_result.counterexample,
            l4_result.strongest_alternative_reading,
            l4_result.reason,
        )
        if s
    ).lower()
    new_op = base_sem.operation
    new_purpose = base_sem.purpose
    new_mod = base_sem.modification
    new_eval = base_sem.evaluation

    if l4_result.narrowed_operation is not None:
        new_op = l4_result.narrowed_operation
        if l4_result.narrowed_purpose is not None:
            new_purpose = l4_result.narrowed_purpose
        elif new_op in {"discuss", "mention"}:
            new_purpose = "literature_context"
        elif new_op == "inspired_by":
            new_purpose = "conceptual_or_methodological_inspiration"
        elif new_op == "compare":
            new_purpose = "experimental_baseline"
    else:
        if proposal.action == "adopt" and "baseline" in qual_low:
            new_op = "compare"
            new_purpose = "experimental_baseline"
        elif proposal.action == "adopt" and ("dataset" in qual_low or "resource" in qual_low):
            new_op = "use"
            new_purpose = "dataset_generation"
        elif proposal.action in {"extend", "adopt"} and (
            "inspired" in qual_low
            or "inspiration" in qual_low
            or "conceptual" in qual_low
            or "own" in qual_low
        ):
            new_op = "inspired_by"
            new_purpose = "conceptual_or_methodological_inspiration"
        elif (proposal.action == "critique" or proposal.sentiment == "negative") and any(
            kw in qual_low
            for kw in (
                "literature review",
                "related work",
                "grouped",
                "categorized",
                "without individual",
                "not directly supported",
            )
        ):
            new_op = "discuss"
            new_purpose = "literature_context"
            new_eval = None

    if l4_result.narrowed_purpose is not None and l4_result.narrowed_operation is None:
        new_purpose = l4_result.narrowed_purpose

    if l4_result.narrowed_clear_evaluation:
        new_eval = None
    elif proposal.sentiment == "positive":
        if ("joint" in qual_low or "group" in qual_low) and new_op in {"discuss", "inspired_by"}:
            new_eval = CitationEvaluation(
                polarity="positive",
                target="joint_cited_works",
                basis=(base_sem.evaluation.basis if base_sem.evaluation else short_qual_basis(qualifier)),
            )
        elif (
            new_op != base_sem.operation
            or new_purpose != base_sem.purpose
            or "causal" in qual_low
            or "praise" in qual_low
            or "descriptive" in qual_low
            or "joint" in qual_low
            or "group" in qual_low
        ):
            new_eval = None
    elif proposal.sentiment == "negative" and (
        new_op in {"mention", "compare", "inspired_by"}
        or "without individual" in qual_low
        or "not directly supported" in qual_low
        or "grouped" in qual_low
    ):
        new_eval = None

    if new_op in {"discuss", "mention"} and new_mod not in {"unknown", "not_applicable"}:
        new_mod = "not_applicable"

    cleaned_txt = proposal.text
    for phrase in (*_UNCONDITIONAL_EXPANSION_PHRASES, *_STRONG_PRAISE_PHRASES):
        cleaned_txt = cleaned_txt.replace(phrase, "在该设定下表现较优")

    short_qual = (
        l4_result.counterexample
        or l4_result.strongest_alternative_reading
        or l4_result.reason
    ).strip()[:140]
    narrowed_scope = (
        l4_result.narrowed_scope_zh.strip()
        if (l4_result.narrowed_scope_zh and l4_result.narrowed_scope_zh.strip())
        else f"{proposal.scope} [限定条件: {short_qual}]"
    )
    narrowed_text = (
        l4_result.narrowed_statement_zh.strip()
        if (l4_result.narrowed_statement_zh and l4_result.narrowed_statement_zh.strip())
        else f"在限定范围（{narrowed_scope}）内：{cleaned_txt}"
    )
    new_sem = base_sem.model_copy(
        update={
            "operation": new_op,
            "purpose": new_purpose,
            "modification": new_mod,
            "evaluation": new_eval,
            "scope": narrowed_scope,
        }
    )
    proj_act, proj_sent, proj_tgt = project_semantics_to_legacy_action(new_sem)
    return proposal.model_copy(
        update={
            "semantics": new_sem,
            "action": proj_act,
            "sentiment": proj_sent,
            "sentiment_target": proj_tgt,
            "object": new_sem.object,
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
    bundle: ResolvedEvidenceBundle | None = None,
    l3_risk_flags: Sequence[str] = (),
    target_in_text_markers: Sequence[str] = (),
    target_exclusive_aliases: Sequence[str] = (),
    non_exclusive_generic_mechanisms: Sequence[str] = (),
    chronology_class: str | None = None,
    budget_controller: EdgeBudgetController | None = None,
    l4_request_keys_out: list[str] | None = None,
) -> tuple[L4FalsificationResult | None, VerificationRecord]:
    """Run independent debiased L4 semantic review against complete verbatim `ResolvedEvidenceBundle`."""
    prop, l4_payload, delivered_l4_ids = build_l4_payload_from_bundle(
        edge_id=edge_id,
        claim_index=claim_index,
        round_tag=round_tag,
        proposal=proposal,
        doc=doc,
        bundle=bundle,
        l3_risk_flags=l3_risk_flags,
        target_in_text_markers=target_in_text_markers,
        target_exclusive_aliases=target_exclusive_aliases,
        non_exclusive_generic_mechanisms=non_exclusive_generic_mechanisms,
        chronology_class=chronology_class,
    )

    messages = [
        {"role": "system", "content": L4_DEBIASED_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Evaluate the structured proposition and exact published Chinese statement strictly "
                "against the raw numbered sentences, captions, limiting sentences, tables, and visual "
                "observations below across all 7 semantic dimensions, and return ONLY one valid "
                "L4FalsificationResult JSON object:\n\n"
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
        max_tokens=1600,
        isolation_meta={
            "doc_text_sha256": doc.text_sha256,
            "version_id": doc.version_id,
        },
        budget_controller=budget_controller,
    )

    req_keys = [call_res.request_key]
    if call_res.repair_request_key:
        req_keys.append(call_res.repair_request_key)
    if l4_request_keys_out is not None:
        for rk in req_keys:
            if rk and rk not in l4_request_keys_out:
                l4_request_keys_out.append(rk)

    store.append_event_and_edge_state(
        study_id,
        source="model",
        edge_id=edge_id,
        observed_ids=delivered_l4_ids,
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
        source_request_ids=req_keys,
    )

    ev_id_list = (
        bundle.primary_material_ids if bundle is not None else list(proposal.sentence_ids)
    )
    if not call_res.ok or call_res.parsed is None:
        return None, VerificationRecord(
            target_object_id=prop.proposition_id,
            layer="L4_semantic",
            check_name="debiased_falsification",
            verdict="ABSTAIN",
            reason=f"l4_gateway_unavailable:{call_res.outcome_kind}:{call_res.diagnostic}",
            evidence_ids=ev_id_list,
        )

    l4_out: L4FalsificationResult = call_res.parsed
    return l4_out, VerificationRecord(
        target_object_id=prop.proposition_id,
        layer="L4_semantic",
        check_name="debiased_falsification",
        verdict=l4_out.verdict,
        reason=l4_out.reason,
        evidence_ids=ev_id_list,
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
    auth_sem = adj.proposal.semantics or infer_semantics_from_legacy_fields(
        action=adj.proposal.action,
        object_text=adj.proposal.object,
        scope=adj.proposal.scope,
        sentiment=adj.proposal.sentiment,
        sentiment_target=adj.proposal.sentiment_target,
        evidence_ids=list(adj.proposal.sentence_ids),
        limiting_evidence_ids=list(adj.proposal.limiting_sentence_ids),
    )
    proj_act, proj_sent, proj_tgt = project_semantics_to_legacy_action(auth_sem)
    claim_out = Claim(
        claim_id=claim_id,
        edge_id=edge_id,
        contribution_id=adj.proposal.contribution_id,
        subject=adj.proposal.subject,
        action=proj_act,
        object=auth_sem.object,
        scope=auth_sem.scope,
        sentiment=proj_sent,
        sentiment_target=proj_tgt,
        text=adj.proposal.text,
        support_sets=[],
        limiting_evidence_ids=[],
        unresolved_conflict=(adj.verdict in {"NEEDS_EVIDENCE", "ABSTAIN"}),
        review=retargeted_records,
        status=status,
        reason=adj.gap_message or f"halted_at_l2_l3:{adj.verdict}",
        raw_explanation=adj.proposal.explanation,
        semantics=auth_sem,
    )
    assert check_claim_semantics_projection_consistency(claim_out) is None
    return claim_out


def short_qual_basis(qualifier: str) -> str:
    return qualifier.strip()[:120]


def _evidence_slice_dedup_key(ev: Evidence) -> tuple[Any, ...] | None:
    """Canonical identity for physical document evidence slices to avoid duplicate Evidence rows (F4.6)."""
    loc = ev.locator
    if loc.kind == "pdf_char_range" and loc.page is not None and loc.char_start is not None and loc.char_end is not None:
        return (
            ev.version_id or "",
            ev.kind,
            loc.page,
            loc.char_start,
            loc.char_end,
            loc.normalizer_version or "",
            ev.content_sha256 or "",
        )
    if loc.kind == "pdf_visual_region" and loc.page is not None:
        return (
            ev.version_id or "",
            ev.kind,
            loc.page,
            tuple(round(float(x), 4) for x in (loc.bbox or ())),
            loc.region_sha256 or "",
            ev.content_sha256 or "",
        )
    if ev.kind == "table" and loc.page is not None:
        return (
            ev.version_id or "",
            "table",
            loc.page,
            loc.note or "",
            hashlib.sha256(ev.quote.encode("utf-8")).hexdigest(),
            ev.content_sha256 or "",
        )
    return None


def _upsert_dedup_evidence(
    evidence_pool: dict[str, Evidence],
    candidate_ev: Evidence,
) -> str:
    """Insert `candidate_ev` or reuse an existing identical physical slice in `evidence_pool`."""
    cand_key = _evidence_slice_dedup_key(candidate_ev)
    if cand_key is not None:
        for existing in evidence_pool.values():
            if _evidence_slice_dedup_key(existing) == cand_key:
                return existing.evidence_id
    evidence_pool[candidate_ev.evidence_id] = candidate_ev
    return candidate_ev.evidence_id


def merge_claims_with_alternative_dnf_support_sets(claims: Sequence[Claim]) -> list[Claim]:
    """Merge independent identical-proposition claims on the same edge/version into multi-branch DNF `support_sets`."""
    merged: list[Claim] = []
    prop_index: dict[tuple[Any, ...], int] = {}
    for cl in claims:
        if cl.status in {"rejected", "abstained"} or not cl.support_sets or cl.semantics is None:
            merged.append(cl)
            continue
        eval_pol = cl.semantics.evaluation.polarity if cl.semantics.evaluation else "none"
        eval_tgt = cl.semantics.evaluation.target if cl.semantics.evaluation else "none"
        pkey = (
            cl.edge_id,
            cl.action,
            cl.semantics.operation,
            cl.semantics.purpose,
            cl.semantics.modification,
            eval_pol,
            eval_tgt,
            cl.object.strip(),
            cl.scope.strip(),
            cl.text.strip(),
        )
        if pkey not in prop_index:
            prop_index[pkey] = len(merged)
            merged.append(cl)
            continue
        idx = prop_index[pkey]
        prev = merged[idx]
        seen_sets = {tuple(sorted(s)) for s in prev.support_sets}
        new_sets = [list(s) for s in prev.support_sets]
        for s in cl.support_sets:
            ts = tuple(sorted(s))
            if ts not in seen_sets:
                new_sets.append(list(s))
                seen_sets.add(ts)
        new_lim = list(dict.fromkeys([*prev.limiting_evidence_ids, *cl.limiting_evidence_ids]))
        new_sem = prev.semantics
        if new_sem is not None:
            all_body_eids = list(
                dict.fromkeys(
                    [
                        *new_sem.evidence_ids,
                        *(cl.semantics.evidence_ids if cl.semantics else []),
                    ]
                )
            )
            new_sem = new_sem.model_copy(
                update={
                    "evidence_ids": all_body_eids,
                    "limiting_evidence_ids": new_lim,
                }
            )
        merged[idx] = prev.model_copy(
            update={
                "support_sets": new_sets,
                "limiting_evidence_ids": new_lim,
                "semantics": new_sem,
            }
        )
    return merged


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
    budget_controller: EdgeBudgetController | None = None,
    l4_request_keys_out: list[str] | None = None,
) -> Claim:
    """Slice exact PDF/caption/visual evidence from `ResolvedEvidenceBundle`, run L4, & materialize `Claim`."""
    active_prop = adj.proposal
    bundle = adj.resolved_bundle
    smap = doc.sentence_map()
    cmap = doc.caption_map()

    body_ev_ids: list[str] = []
    body_sids = (
        [s.sentence_id for s in bundle.body_sentences]
        if bundle is not None
        else [sid for sid in active_prop.sentence_ids if sid in smap]
    )
    if body_sids:
        body_ev_prefix = f"ev:body:{edge.edge_id}:{claim_index}"
        for bev in evidences_from_sentence_ids(
            doc, body_sids, evidence_id_prefix=body_ev_prefix, kind="body"
        ):
            eid = _upsert_dedup_evidence(evidence_pool, bev)
            if eid not in body_ev_ids:
                body_ev_ids.append(eid)

    cap_ids = (
        [c.caption_id for c in bundle.captions]
        if bundle is not None
        else [cid for cid in active_prop.sentence_ids if cid in cmap]
    )
    if cap_ids:
        cap_ev_prefix = f"ev:cap:{edge.edge_id}:{claim_index}"
        for cev in evidences_from_caption_ids(
            doc, cap_ids, evidence_id_prefix=cap_ev_prefix
        ):
            eid = _upsert_dedup_evidence(evidence_pool, cev)
            if eid not in body_ev_ids:
                body_ev_ids.append(eid)

    if bundle is not None and bundle.footnotes:
        fn_ev_prefix = f"ev:fn:{edge.edge_id}:{claim_index}"
        for fev in evidences_from_footnote_ids(
            doc,
            [f.footnote_id for f in bundle.footnotes],
            evidence_id_prefix=fn_ev_prefix,
        ):
            eid = _upsert_dedup_evidence(evidence_pool, fev)
            if eid not in body_ev_ids:
                body_ev_ids.append(eid)

    if bundle is not None and bundle.table_regions:
        for t_idx, t_blk in enumerate(bundle.table_regions, 1):
            tev = Evidence(
                evidence_id=f"ev:tbl:{edge.edge_id}:{claim_index}:{t_idx}",
                kind="table",
                work_id=edge.citing_work_id,
                version_id=doc.version_id,
                source_url=(
                    f"{doc.source_url}#page={t_blk.page}"
                    if doc.source_url and "#page=" not in doc.source_url
                    else doc.source_url
                ),
                locator=EvidenceLocator(
                    kind="pdf_page_note",
                    page=t_blk.page,
                    bbox=list(t_blk.bbox),
                    note=f"level_b_table:{t_blk.block_id}",
                ),
                quote=t_blk.text,
                content_sha256=doc.content_sha256,
                verified=True,
                metadata={"table_block_id": t_blk.block_id},
            )
            eid = _upsert_dedup_evidence(evidence_pool, tev)
            if eid not in body_ev_ids:
                body_ev_ids.append(eid)

    if bundle is not None and bundle.visual_regions:
        for vev in bundle.visual_regions:
            eid = _upsert_dedup_evidence(evidence_pool, vev)
            if eid not in body_ev_ids:
                body_ev_ids.append(eid)

    limiting_ev_ids: list[str] = []
    lim_sids = (
        [s.sentence_id for s in bundle.limiting_sentences]
        if bundle is not None
        else [sid for sid in active_prop.limiting_sentence_ids if sid in smap]
    )
    if lim_sids:
        lim_ev_prefix = f"ev:limit:{edge.edge_id}:{claim_index}"
        for lev in evidences_from_sentence_ids(
            doc, lim_sids, evidence_id_prefix=lim_ev_prefix, kind="body"
        ):
            eid = _upsert_dedup_evidence(evidence_pool, lev)
            if eid not in limiting_ev_ids:
                limiting_ev_ids.append(eid)
    if bundle is not None and bundle.limiting_captions:
        lim_cap_prefix = f"ev:limit_cap:{edge.edge_id}:{claim_index}"
        for lcev in evidences_from_caption_ids(
            doc,
            [c.caption_id for c in bundle.limiting_captions],
            evidence_id_prefix=lim_cap_prefix,
        ):
            eid = _upsert_dedup_evidence(evidence_pool, lcev)
            if eid not in limiting_ev_ids:
                limiting_ev_ids.append(eid)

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
            bundle=bundle,
            l3_risk_flags=adj.l3_risk_flags,
            target_in_text_markers=target_in_text_markers,
            target_exclusive_aliases=target_exclusive_aliases,
            non_exclusive_generic_mechanisms=non_exclusive_generic_mechanisms,
            chronology_class=edge.chronology,
            budget_controller=budget_controller,
            l4_request_keys_out=l4_request_keys_out,
        )
        l4_rec.target_object_id = claim_id
        review_records.append(l4_rec)

        if l4_res is not None and l4_res.verdict in {
            "AMBIGUOUS",
            "INSUFFICIENT_CONTEXT",
            "RESTRICT_SCOPE",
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
                    bundle=bundle,
                    l3_risk_flags=adj.l3_risk_flags,
                    target_in_text_markers=target_in_text_markers,
                    target_exclusive_aliases=target_exclusive_aliases,
                    non_exclusive_generic_mechanisms=non_exclusive_generic_mechanisms,
                    chronology_class=edge.chronology,
                    budget_controller=budget_controller,
                    l4_request_keys_out=l4_request_keys_out,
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

    auth_sem = active_prop.semantics or infer_semantics_from_legacy_fields(
        action=active_prop.action,
        object_text=active_prop.object,
        scope=active_prop.scope,
        sentiment=active_prop.sentiment,
        sentiment_target=active_prop.sentiment_target,
        evidence_ids=list(body_ev_ids or active_prop.sentence_ids),
        limiting_evidence_ids=list(limiting_ev_ids or active_prop.limiting_sentence_ids),
    )
    auth_sem = auth_sem.model_copy(
        update={
            "object": active_prop.object,
            "scope": active_prop.scope,
            "evidence_ids": list(body_ev_ids or auth_sem.evidence_ids),
            "limiting_evidence_ids": list(limiting_ev_ids),
        }
    )
    proj_act, proj_sent, proj_tgt = project_semantics_to_legacy_action(auth_sem)

    claim_obj = Claim(
        claim_id=claim_id,
        edge_id=edge.edge_id,
        contribution_id=active_prop.contribution_id,
        subject=active_prop.subject,
        action=proj_act,
        object=auth_sem.object,
        scope=auth_sem.scope,
        sentiment=proj_sent,
        sentiment_target=proj_tgt,
        text=active_prop.text,
        support_sets=[support_set],
        limiting_evidence_ids=limiting_ev_ids,
        unresolved_conflict=False,
        review=review_records,
        raw_explanation=active_prop.explanation,
        experiment_unverified=(not enable_l4_verifier),
        semantics=auth_sem,
    )
    assert check_claim_semantics_projection_consistency(claim_obj) is None
    return claim_obj
