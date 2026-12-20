"""Clean semantic projection & blind debiased SAFE/ALCE-style independent verifier (`agent/verifier.py`).

1. One-way deterministic projection from `CitationSemantics` -> B→C legacy `(action, sentiment, sentiment_target)`:
   - Fixes `use + experimental_baseline -> compare` (eliminates baseline false `adopt`).
   - Cleanly separates `extend` (architectural/algorithmic modification) from `adopt`.
   - Faithfully preserves explicit `positive / negative / mixed` evaluations targeting `target_work`.
2. Blind independent L4 verifier + required structured Task B + deterministic evaluation gate:
   - Fresh zero-bias context containing ONLY Target X metadata, Citing Paper Y citation bindings,
     the pure objective action skeleton `{object, operation, purpose, modification, scope}`
     (strictly withholding Explorer's `evaluation`, `evaluation.basis`, and `statement_zh`),
     grounded quotes, and full surrounding page Markdown / visual observations.
   - Single structured JSON call requires BOTH objective citation-role verification (Task A) AND
     independent subjective evaluation extraction (Task B: ALL 7 fields required in JSON schema).
   - If Task B fields are incomplete (e.g., non-none polarity missing verbatim phrase/subject/page),
     triggers 1 strict completeness repair call; if still incomplete, explicitly tags
     `l4_evaluation_incomplete` rather than silently conflating with confirmed `none`.
   - Deterministic Python code gate owns final approval of subjective evaluation:
     (a) grounds `phrase_verbatim` strictly on exact grounded page(s) (`allow_adjacent_pages=False`);
     (b) enforces `alignment == "target_only"`, `not is_objective_ranking`, `attribution_type == "explicit"`,
         non-empty `subject_verbatim`, and zero explicit subject conflict against Target X;
     (c) normalizes survey third-party `compare / literature_context` to `discuss / literature_context`;
     (d) triggers blind table-verified summary rewrite on quantitative multi-metric `compare` claims
         and synchronizes neutral `statement_zh` whenever an Explorer evaluation is revoked/downgraded.
3. Overlap-based proposition deduplication that preserves genuine multi-role claims.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field

from .contracts import (
    CitationEvaluation,
    CitationSemantics,
    ClaimActionKind,
    Contribution,
    SentimentKind,
    Work,
    project_semantics_to_legacy,
)
from .grounding import GroundedSlice, _align_on_page, ground_quote
from .investigator import GroundedFinding, InvestigationResult, TransientEvaluationInput
from .llm import LLMGateway
from .parser import ParsedPaperDocument
from .prompts import VERIFIER_SYSTEM_PROMPT

L4VerdictKind = Literal["SUPPORTED", "RESTRICT_SCOPE", "CONTRADICTED", "INSUFFICIENT_CONTEXT"]

L4AlignmentKind = Literal[
    "target_only",
    "other_work_or_baseline",
    "joint_multiple_works",
    "citing_own_system",
    "objective_fact_no_subjective_praise",
    "ambiguous",
    "none",
]

SUBSTANTIVE_ACTIONS: frozenset[str] = frozenset({"adopt", "extend", "reuse_resource"})
_INVALID_SUBJECT_LITERALS: frozenset[str] = frozenset(
    {"", "none", "null", "n/a", "na", "unknown", "unspecified", "无", "空"}
)
_GENERIC_TARGET_ANAPHORA: frozenset[str] = frozenset(
    {
        "it",
        "its",
        "they",
        "their",
        "this",
        "that",
        "this work",
        "this paper",
        "this method",
        "this model",
        "this system",
        "this framework",
        "this approach",
        "this architecture",
        "this baseline",
        "the work",
        "the paper",
        "the method",
        "the model",
        "the system",
        "the framework",
        "the approach",
        "the architecture",
        "the baseline",
        "the target",
        "the prior method",
        "their method",
        "their model",
        "their system",
        "target x",
        "target paper",
        "target work",
    }
)
_TITLE_ANCHOR_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "using", "based",
        "via", "into", "over", "towards", "toward", "model", "models", "method",
        "methods", "system", "systems", "approach", "framework", "neural",
        "network", "networks", "learning", "deep", "large", "speech", "language",
        "natural", "text", "dialogue", "dialog", "spoken", "paper", "study",
    }
)
_QUANT_COMPARE_RISK_RE = re.compile(
    r"均优于|均低于|均高于|全部优于|全部低于|全部高于|所有指标|全面优于|全面低于|各项指标|"
    r"显著优于|显著高于|显著低于|"
    r"(?:高于|低于|优于|差于|超过|落后于).{0,24}(?:WER|CER|RTF|EER|BLEU|F1|S-?SIM|SIM|SMOS|CMOS|UTMOS|MOS|PESQ|DNSV|准确率|指标|\d+(?:\.\d+)?%?)|"
    r"(?:WER|CER|RTF|EER|BLEU|F1|S-?SIM|SIM|SMOS|CMOS|UTMOS|MOS|PESQ|DNSV).{0,24}(?:高于|低于|优于|差于|超过|落后于)",
    re.IGNORECASE,
)
_METRIC_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9.])\d+\.\d+%?|(?<![A-Za-z0-9.])\d+%")
_BOUND_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?")
_CITING_PLACEHOLDER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:Citing\s+)?Paper\s+Y(?![A-Za-z0-9])|施引论文\s*Y(?![A-Za-z0-9])|论文\s*Y(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_TARGET_PLACEHOLDER_RE = re.compile(
    r"(?<![A-Za-z0-9])Target\s+(?:Paper\s+|Work\s+)?X(?![A-Za-z0-9])|目标(?:论文|工作)\s*X(?![A-Za-z0-9])|目标\s*X(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _has_unbound_metric_numbers(statement: str, bound_text: str) -> bool:
    """True iff `statement` contains decimal or percentage metric values absent from bound evidence excerpts."""
    if not statement:
        return False
    nums = _METRIC_NUMBER_RE.findall(statement)
    if not nums:
        return False
    bound_raw = bound_text or ""
    bound_floats: list[float] = []
    for tok in _BOUND_NUMBER_RE.findall(bound_raw):
        try:
            bound_floats.append(float(tok))
        except ValueError:
            continue
    for tok in nums:
        core = tok.rstrip("%")
        if re.search(rf"(?<![0-9.]){re.escape(core)}(?![0-9.])", bound_raw):
            continue
        try:
            val = float(core)
        except ValueError:
            return True
        if not any(abs(val - bf) <= 1e-9 for bf in bound_floats):
            return True
    return False


def _sanitize_internal_placeholders(statement: str, *, target_label: str) -> str:
    """Deterministically eliminate leaked internal prompt placeholders (`Paper Y`, `论文Y`, `Target X`)."""
    if not statement:
        return statement
    cleaned = _CITING_PLACEHOLDER_RE.sub("该论文", statement)
    tgt = (target_label or "").strip() or "目标工作"
    cleaned = _TARGET_PLACEHOLDER_RE.sub(tgt, cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


class L4ExtractedEvaluation(BaseModel):
    """Required independent subjective-evaluation extraction returned by blind L4 verifier (all 7 fields required)."""

    model_config = ConfigDict(extra="ignore")

    polarity: Literal["positive", "negative", "mixed", "none"] = Field(
        description="Subjective qualitative evaluation polarity ('positive'|'negative'|'mixed'|'none')."
    )
    phrase_verbatim: str | None = Field(
        description="Short exact verbatim evaluative phrase (1-12 words) copied from Paper Y, or null when polarity='none'."
    )
    subject_verbatim: str | None = Field(
        description="Short literal grammatical subject (1-8 words) directly modified by phrase_verbatim, or null when polarity='none'."
    )
    alignment: L4AlignmentKind = Field(
        description="Attribution target alignment ('target_only'|'other_work_or_baseline'|'joint_multiple_works'|'citing_own_system'|'objective_fact_no_subjective_praise'|'ambiguous'|'none')."
    )
    is_objective_ranking: bool = Field(
        description="True iff wording only states leaderboard rank, score, or factual prior-SOTA status."
    )
    attribution_type: Literal["explicit", "implicit", "none"] = Field(
        description="'explicit' if verbatim qualitative wording exists in Paper Y, 'implicit' if inferred, else 'none'."
    )
    evidence_page: int | None = Field(
        description="1-based page integer where phrase_verbatim appears, or null when polarity='none'."
    )


class RevisedSemanticsOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    object: str = Field(min_length=1)
    operation: Literal["use", "adapt", "extend", "compare", "inspired_by", "discuss", "mention"]
    purpose: Literal[
        "proposed_system_backbone",
        "module_or_inference",
        "experimental_baseline",
        "dataset_generation",
        "evaluation_protocol",
        "resource_or_weights_reuse",
        "conceptual_or_methodological_inspiration",
        "literature_context",
        "other",
    ]
    modification: Literal[
        "none",
        "config_or_hyperparam",
        "partial_component",
        "structural_or_architectural",
        "not_applicable",
        "unknown",
    ] = "not_applicable"
    evaluation: TransientEvaluationInput | None = None
    scope: str = Field(default="cited_context", min_length=1)


class L4VerifierOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    verdict: L4VerdictKind
    reason: str = Field(min_length=4, description="Concise 1-3 sentence justification grounded in Paper Y.")
    extracted_evaluation: L4ExtractedEvaluation = Field(
        description="ALWAYS REQUIRED independent Task B subjective evaluation extraction with all 7 fields populated."
    )
    revised_semantics: RevisedSemanticsOutput | None = None
    revised_statement_zh: str | None = None


class _L4RestrictFillOutput(BaseModel):
    """Strict non-optional follow-up schema forcing both revised fields on RESTRICT_SCOPE."""

    model_config = ConfigDict(extra="ignore")

    revised_semantics: RevisedSemanticsOutput
    revised_statement_zh: str = Field(min_length=8)


class _L4EvaluationFillOutput(BaseModel):
    """Strict follow-up schema forcing complete Task B `extracted_evaluation` when initially incomplete."""

    model_config = ConfigDict(extra="ignore")

    extracted_evaluation: L4ExtractedEvaluation


class _L4NeutralRewriteOutput(BaseModel):
    """Lightweight objective Chinese rewrite when Explorer's evaluation is revoked or downgraded."""

    model_config = ConfigDict(extra="ignore")

    revised_statement_zh: str = Field(min_length=8)


class VerifiedClaimResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    grounded: GroundedFinding
    semantics: CitationSemantics
    action: ClaimActionKind
    sentiment: SentimentKind
    sentiment_target: str | None = None
    statement_zh: str
    l4_checked: bool = False
    l4_verdict: L4VerdictKind | None = None
    l4_reason: str = ""
    l4_revision_applied: bool = False
    l4_request_key: str | None = None
    l4_prompt_tokens: int = 0
    l4_completion_tokens: int = 0
    l4_elapsed_ms: int = 0
    l4_model_name: str | None = None
    evaluated_subject: str | None = None
    evaluation_phrase_verbatim: str | None = None
    evaluation_subject_alignment: str | None = None
    evaluation_gate_action: str | None = None
    evaluation_gate_reason: str | None = None
    approved: bool = True


def _extract_surrounding_context_markdown(
    doc: ParsedPaperDocument,
    gf: GroundedFinding,
) -> str:
    """Gather full natural surrounding paragraphs & tables for each grounded page (never just sliced sentences!)."""
    pages = sorted({s.page for s in [*gf.grounded_body, *gf.grounded_limiting]})
    sections: list[str] = []
    for p in pages[:4]:
        pg_md = doc.page_markdown(p)
        if not pg_md:
            continue
        if len(pg_md) <= 5500:
            sections.append(f"--- Page {p} (Full Page Context) ---\n{pg_md}")
        else:
            excerpts: list[str] = []
            for sl in [*gf.grounded_body, *gf.grounded_limiting]:
                if sl.page != p:
                    continue
                needle = sl.exact_quote[:32].lower()
                pos = pg_md.lower().find(needle)
                if pos >= 0:
                    excerpts.append(pg_md[max(0, pos - 1400) : pos + 1600])
            sections.append(f"--- Page {p} (Relevant Excerpts) ---\n" + "\n...\n".join(excerpts or [pg_md[:4000]]))

    if gf.visual_observations:
        vis_txt = "\n".join(
            f"- Visual Region {v.region_id} (page {v.locator.page}, bbox={v.locator.bbox}): {v.observation}"
            for v in gf.visual_observations
        )
        sections.append(f"--- Visual Inspections ---\n{vis_txt}")

    return "\n\n".join(sections)


def _has_quantitative_comparison_risk(statement_zh: str) -> bool:
    """Detect directional / multi-metric superiority claims in `compare` statements prone to metric-direction reversal."""
    return bool(statement_zh and _QUANT_COMPARE_RISK_RE.search(statement_zh))


def _needs_l4_verification(
    action: ClaimActionKind,
    semantics: CitationSemantics,
    statement_zh: str = "",
    *,
    attribution_needs_l4_check: bool = False,
) -> bool:
    """Trigger independent debiased L4 verification on substantive, evaluative, quantitative-risk, or weak-attribution claims."""
    if attribution_needs_l4_check:
        return True
    if action in SUBSTANTIVE_ACTIONS:
        return True
    if semantics.evaluation is not None and semantics.evaluation.target == "target_work":
        return True
    if action == "compare" and _has_quantitative_comparison_risk(statement_zh):
        return True
    return False


def _is_extracted_evaluation_complete(ev: L4ExtractedEvaluation | None) -> tuple[bool, str]:
    """Check whether Task B returned a complete structured evaluation judgment (distinguishing failure from confirmed none)."""
    if ev is None:
        return False, "extracted_evaluation_missing"
    if ev.polarity == "none":
        return True, "confirmed_none"
    missing: list[str] = []
    if not (ev.phrase_verbatim and ev.phrase_verbatim.strip()):
        missing.append("phrase_verbatim")
    if not (ev.subject_verbatim and ev.subject_verbatim.strip().lower() not in _INVALID_SUBJECT_LITERALS):
        missing.append("subject_verbatim")
    if ev.alignment == "none":
        missing.append("alignment")
    if ev.attribution_type == "none":
        missing.append("attribution_type")
    if not (isinstance(ev.evidence_page, int) and not isinstance(ev.evidence_page, bool) and ev.evidence_page >= 1):
        missing.append("evidence_page")
    if missing:
        return False, f"incomplete_eval_fields:{','.join(missing)}"
    return True, "complete_non_none"


def _subject_conflicts_with_target(
    subject_verbatim: str,
    *,
    target: Work,
    aliases: Sequence[str] = (),
    target_markers: Sequence[str] = (),
) -> bool:
    """True iff `subject_verbatim` explicitly names a different work/baseline with zero anchor to Target X.

    Allows generic anaphoric pronouns/noun phrases ('it', 'this method', 'the model') to avoid brittle false rejections,
    while catching explicit proper-name conflicts (e.g. subject_verbatim='RAT' when Target X is another method).
    """
    s_clean = re.sub(r"\s+", " ", subject_verbatim or "").strip()
    if not s_clean:
        return True
    s_low = s_clean.lower()
    if s_low in _GENERIC_TARGET_ANAPHORA:
        return False
    # Strip trailing citation brackets or possessive suffixes for matching
    s_core = re.sub(r"\[[^\]]*\]|\([^)]*\)|'s$", "", s_low).strip()
    if s_core in _GENERIC_TARGET_ANAPHORA:
        return False

    # Build target identity anchors (aliases, title head, distinctive title words, first-author surname, bound markers)
    anchors: set[str] = set()
    for a in aliases:
        aa = a.strip().lower()
        if len(aa) >= 2:
            anchors.add(aa)
    t_title = (target.title or "").strip()
    if t_title:
        head = t_title.split(":")[0].strip().lower()
        if len(head) >= 2:
            anchors.add(head)
        for tok in re.findall(r"[a-z0-9][a-z0-9\-]{2,}", t_title.lower()):
            if tok not in _TITLE_ANCHOR_STOPWORDS:
                anchors.add(tok)
    if target.authors:
        parts = [p for p in re.split(r"[\s,]+", target.authors[0].strip()) if p]
        if parts:
            sur = re.sub(r"[^a-z]", "", parts[-1].lower())
            if len(sur) >= 2:
                anchors.add(sur)
    for m in target_markers:
        mm = m.strip().lower()
        if len(mm) >= 2:
            anchors.add(mm)

    if not anchors:
        return False

    s_tokens = set(re.findall(r"[a-z0-9][a-z0-9\-]{1,}", s_low))
    for anc in anchors:
        if anc in s_tokens:
            return False
        if len(anc) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(anc)}(?![a-z0-9])", s_low):
            return False
        if len(s_core) >= 3 and s_core in anc:
            return False
    return True


def _ground_evaluation_phrase(
    phrase: str,
    gf: GroundedFinding,
    doc: ParsedPaperDocument,
    *,
    evidence_page: int | None = None,
) -> tuple[bool, GroundedSlice | None, str]:
    """Deterministically pin `phrase_verbatim` strictly on `gf.grounded_body` or exact grounded page(s) (NO adjacent-page drift)."""
    cleaned = phrase.strip()
    if len(cleaned) < 2:
        return False, None, "phrase_too_short"

    grounded_pages = sorted({s.page for s in [*gf.grounded_body, *gf.grounded_limiting]})
    if isinstance(evidence_page, int) and not isinstance(evidence_page, bool) and grounded_pages:
        if evidence_page not in grounded_pages:
            return False, None, f"evidence_page_outside_grounded_pages:{evidence_page}_not_in_{grounded_pages}"

    # Priority 1: Check inside already-grounded body slices (respecting evidence_page when supplied)
    for sl in gf.grounded_body:
        if isinstance(evidence_page, int) and not isinstance(evidence_page, bool) and sl.page != evidence_page:
            continue
        matched = _align_on_page(
            cleaned,
            page_num=sl.page,
            norm_text=sl.exact_quote,
            page_sha256=sl.page_text_sha256,
            normalizer_version=sl.normalizer_version,
            allow_fuzzy=True,
        )
        if matched is not None:
            return True, None, "grounded_in_body_slice"

    # Priority 2: Check strictly on the exact grounded page(s) in frozen `norm-v2` (NO adjacent-page fallback!)
    pages_to_try = (
        [evidence_page]
        if (isinstance(evidence_page, int) and not isinstance(evidence_page, bool) and evidence_page in grounded_pages)
        else grounded_pages
    )
    for pg in pages_to_try:
        extra = ground_quote(
            cleaned,
            doc.audit_pages,
            page_hint=pg,
            allow_adjacent_pages=False,
            allow_full_scan_fallback=False,
            allow_fuzzy=True,
        )
        if extra is not None and extra.page == pg:
            return True, extra, f"grounded_on_exact_page:{pg}"

    return False, None, f"evaluation_phrase_not_grounded_on_exact_page:{pages_to_try}"


def _deterministic_neutral_statement_zh(
    obj_name: str,
    action: ClaimActionKind,
    purpose: str,
    scope: str,
) -> str:
    """Safe deterministic neutral Chinese statement fallback when subjective praise is revoked."""
    act_zh = {
        "adopt": f"该论文在 {scope} 中采用了 {obj_name}",
        "extend": f"该论文在 {scope} 中基于 {obj_name} 进行了扩展或改造",
        "reuse_resource": f"该论文在 {scope} 中复用了 {obj_name} 的相关资源或产出",
        "compare": f"该论文在 {scope} 中将 {obj_name} 作为对比方法或实验基线",
        "evaluate": f"该论文在 {scope} 中提及并讨论了 {obj_name}",
        "critique": f"该论文在 {scope} 中指出了 {obj_name} 的局限性",
        "background": f"该论文在 {scope} 中将 {obj_name} 作为相关背景文献进行讨论",
        "mention": f"该论文在 {scope} 中提及了 {obj_name}",
    }.get(action, f"该论文在 {scope} 中引用了 {obj_name}")
    if purpose == "experimental_baseline" and action == "compare":
        return f"该论文在 {scope} 中将 {obj_name} 作为实验对比基线进行比较。"
    return f"{act_zh}。"


def _apply_deterministic_evaluation_gate(
    *,
    extracted: L4ExtractedEvaluation | None,
    explorer_had_eval: bool,
    gf: GroundedFinding,
    doc: ParsedPaperDocument,
    target: Work,
    aliases: Sequence[str] = (),
    target_markers: Sequence[str] = (),
) -> tuple[
    CitationEvaluation | None,
    GroundedFinding,
    str | None,
    str | None,
    str | None,
    str | None,
    str | None,
    bool,
]:
    """Deterministically adjudicate L4's extracted evaluation with explicit 4-state auditability.

    States:
    - `l4_evaluation_incomplete`: Task B fields missing/incomplete (NEVER silently treated as confirmed none!)
    - `l4_evaluation_confirmed_none`: Complete Task B explicitly confirmed no subjective evaluation (when Explorer had none)
    - `l4_evaluation_approved`: Complete Task B, grounded on exact page, no subject conflict, target_only + explicit + non-ranking
    - `l4_evaluation_gate_downgrade`: Complete Task B, revoked/downgraded by deterministic code or Explorer eval revoked on confirmed none
    """
    is_complete, comp_reason = _is_extracted_evaluation_complete(extracted)
    if not is_complete or extracted is None:
        ev_subj = (extracted.subject_verbatim or "").strip() or None if extracted else None
        ev_phrase = (extracted.phrase_verbatim or "").strip() or None if extracted else None
        ev_align = extracted.alignment if extracted else None
        return (
            None,
            gf,
            "l4_evaluation_incomplete",
            comp_reason,
            ev_subj,
            ev_phrase,
            ev_align,
            False,
        )

    ev_pol = extracted.polarity
    ev_phrase = (extracted.phrase_verbatim or "").strip() or None
    ev_subj = (extracted.subject_verbatim or "").strip() or None
    ev_align = extracted.alignment
    ev_ranking = bool(extracted.is_objective_ranking)
    ev_attr = extracted.attribution_type

    if ev_pol == "none":
        if explorer_had_eval:
            return (
                None,
                gf,
                "l4_evaluation_gate_downgrade",
                "blind_l4_confirmed_no_subjective_evaluation",
                ev_subj,
                ev_phrase,
                ev_align,
                False,
            )
        return (
            None,
            gf,
            "l4_evaluation_confirmed_none",
            "blind_l4_confirmed_no_subjective_evaluation",
            ev_subj,
            ev_phrase,
            ev_align,
            False,
        )

    l4_claimed_target_only = ev_align == "target_only" and not ev_ranking and ev_attr == "explicit"

    # Deterministic Check 1: Strict exact-page grounding (NO adjacent-page drift!)
    assert ev_phrase is not None
    grounded_ok, extra_slice, ground_reason = _ground_evaluation_phrase(
        ev_phrase,
        gf,
        doc,
        evidence_page=extracted.evidence_page,
    )
    if not grounded_ok:
        return (
            None,
            gf,
            "l4_evaluation_gate_downgrade",
            ground_reason,
            ev_subj,
            ev_phrase,
            ev_align,
            l4_claimed_target_only,
        )

    updated_gf = gf
    if extra_slice is not None:
        existing_keys = {(s.page, s.char_start, s.char_end) for s in gf.grounded_body}
        extra_key = (extra_slice.page, extra_slice.char_start, extra_slice.char_end)
        if extra_key not in existing_keys:
            updated_gf = gf.model_copy(
                update={"grounded_body": [*gf.grounded_body, extra_slice]}
            )

    # Deterministic Check 2: Subject alignment, objective ranking, explicitness, and target-subject conflict check
    if ev_align == "target_only" and not ev_ranking and ev_attr == "explicit" and ev_subj:
        if _subject_conflicts_with_target(
            ev_subj,
            target=target,
            aliases=aliases,
            target_markers=target_markers,
        ):
            return (
                None,
                updated_gf,
                "l4_evaluation_gate_downgrade",
                f"subject_target_conflict:{ev_subj}",
                ev_subj,
                ev_phrase,
                ev_align,
                True,
            )
        return (
            CitationEvaluation(polarity=ev_pol, target="target_work", basis=ev_phrase),
            updated_gf,
            "l4_evaluation_approved",
            f"target_only_explicit_grounded:{ground_reason}",
            ev_subj,
            ev_phrase,
            ev_align,
            False,
        )

    if ev_align == "joint_multiple_works" and not ev_ranking and ev_attr == "explicit":
        return (
            CitationEvaluation(polarity=ev_pol, target="joint_cited_works", basis=ev_phrase),
            updated_gf,
            "l4_evaluation_gate_downgrade",
            "joint_multiple_works_downgraded_to_neutral",
            ev_subj,
            ev_phrase,
            ev_align,
            False,
        )

    return (
        None,
        updated_gf,
        "l4_evaluation_gate_downgrade",
        f"revoked_by_gate:alignment={ev_align},ranking={ev_ranking},attr={ev_attr}",
        ev_subj,
        ev_phrase,
        ev_align,
        l4_claimed_target_only,
    )


async def verify_investigation_findings(
    *,
    investigation: InvestigationResult,
    target: Work,
    citing: Work,
    doc: ParsedPaperDocument,
    gateway: LLMGateway,
    verify_all_claims: bool = False,
    aliases: Sequence[str] = (),
    contributions: Sequence[Contribution] = (),
) -> list[VerifiedClaimResult]:
    """Run L2 projection + blind debiased L4 verification + required Task B + deterministic evaluation gate."""
    if not investigation.grounded_findings:
        return []

    l4_model_name = gateway.config.effective_l4_verifier.model_name
    verified: list[VerifiedClaimResult] = []
    for idx, gf in enumerate(investigation.grounded_findings, 1):
        ev_ids = [f"q:{s.page}:{s.char_start}-{s.char_end}" for s in gf.grounded_body]
        lim_ids = [f"q:{s.page}:{s.char_start}-{s.char_end}" for s in gf.grounded_limiting]
        sem = gf.finding.to_semantics(evidence_ids=ev_ids, limiting_ids=lim_ids)
        action, sentiment, sentiment_target = project_semantics_to_legacy(
            sem, raw_operation=gf.finding.operation
        )
        stmt_zh = _sanitize_internal_placeholders(
            gf.finding.statement_zh.strip(),
            target_label=sem.object or target.title[:60],
        )
        quant_compare_risk = action == "compare" and _has_quantitative_comparison_risk(stmt_zh)

        should_verify = verify_all_claims or _needs_l4_verification(
            action,
            sem,
            stmt_zh,
            attribution_needs_l4_check=gf.attribution_needs_l4_check,
        )
        if not should_verify:
            verified.append(
                VerifiedClaimResult(
                    grounded=gf,
                    semantics=sem,
                    action=action,
                    sentiment=sentiment,
                    sentiment_target=sentiment_target,
                    statement_zh=stmt_zh,
                    l4_checked=False,
                    approved=True,
                )
            )
            continue

        context_md = _extract_surrounding_context_markdown(doc, gf)
        quotes_block = "\n".join(
            f"- [Page {s.page}] \"{s.exact_quote}\"" for s in gf.grounded_body
        )
        lim_block = "\n".join(
            f"- [Page {s.page}] \"{s.exact_quote}\"" for s in gf.grounded_limiting
        ) or "(none)"

        objective_skeleton = {
            "object": sem.object,
            "operation": gf.finding.operation,
            "purpose": sem.purpose,
            "modification": sem.modification,
            "scope": sem.scope,
        }
        quant_note = (
            "\n\nIMPORTANT (Quantitative Comparison Boundary): Because this claim involves quantitative baseline metrics, "
            "ALSO write a concise, restrained objective Chinese `revised_statement_zh` strictly bounded to the `Cited Verbatim Evidence Quotes` above: "
            "state ONLY the citation role, evaluation benchmark, and Target X's own metrics explicitly present in those bound quotes; "
            "do NOT introduce new table numbers from outside the bound quotes, do NOT list cross-baseline pairwise rankings across multiple third-party baselines, "
            "verify metric directions (lower-is-better for WER/CER/RTF/EER vs higher-is-better for Accuracy/F1/SIM/MOS/SMOS/CMOS), "
            "and never use literal placeholders like 'Paper Y', 'Target X', or '论文Y'."
            if quant_compare_risk
            else ""
        )

        attr_note = (
            "\n\nIMPORTANT (Attribution Check): The submitted quote(s) did not match a local target citation marker, "
            "exclusive alias, or first-author surname in their immediate character window. Carefully verify against the "
            "full surrounding page context whether this passage genuinely attributes the claimed role to Target X "
            "(if it refers to another work or does not substantiate the citation link to Target X, return `CONTRADICTED` "
            "or `INSUFFICIENT_CONTEXT`)."
            if gf.attribution_needs_l4_check
            else ""
        )

        contrib_lines = [
            f"  - {c.name} (kind={c.kind}; aliases={', '.join(c.aliases) or '(none)'}; "
            f"generic_mechanisms={', '.join(c.generic_mechanisms) or '(none)'})"
            for c in contributions
        ]
        contrib_block = (
            "- Declared Primary Technical Contributions:\n" + "\n".join(contrib_lines) + "\n"
            if contrib_lines
            else ""
        )

        user_prompt = (
            f"## Target Paper (X)\n"
            f"- Title: {target.title}\n"
            f"- Authors: {', '.join((target.authors or [])[:6])}\n"
            f"- Year: {target.year or 'unknown'}\n"
            f"{contrib_block}\n"
            f"## Citing Paper (Y)\n"
            f"- Title: {citing.title}\n"
            f"- Bound Target Markers: {', '.join(investigation.binding.target_markers) or '(none)'}\n"
            f"- Conflicting Markers: {', '.join(investigation.binding.conflict_markers) or '(none)'}\n\n"
            f"## Candidate Objective Citation Role (Blind Review — Prior Sentiment & Summary Withheld)\n"
            f"```json\n{json.dumps(objective_skeleton, ensure_ascii=False, indent=2)}\n```\n\n"
            f"## Cited Verbatim Evidence Quotes\n{quotes_block}\n\n"
            f"## Limiting Quotes\n{lim_block}\n\n"
            f"## Full Grounded Page & Visual Context from Paper Y\n{context_md}\n\n"
            "Complete BOTH Task A (objective role `verdict` + `reason`, plus `revised_semantics` and `revised_statement_zh` if `RESTRICT_SCOPE`) "
            "AND Task B (REQUIRED `extracted_evaluation` object with ALL 7 fields: `polarity`, `phrase_verbatim`, `subject_verbatim`, `alignment`, "
            "`is_objective_ranking`, `attribution_type`, `evidence_page`) strictly from the paper text above."
            f"{quant_note}{attr_note}"
        )

        l4_res = await gateway.chat_structured(
            messages=[
                {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_model=L4VerifierOutput,
            role="l4_verifier",
            edge_id=investigation.edge_id,
            step_id=f"l4_verify_{idx}",
            max_tokens=1600,
        )

        if not l4_res.ok or l4_res.parsed is None:
            verified.append(
                VerifiedClaimResult(
                    grounded=gf,
                    semantics=sem,
                    action=action,
                    sentiment=sentiment,
                    sentiment_target=sentiment_target,
                    statement_zh=stmt_zh,
                    l4_checked=True,
                    l4_verdict="INSUFFICIENT_CONTEXT",
                    l4_reason=f"l4_gateway_error:{l4_res.error}",
                    l4_request_key=l4_res.request_key,
                    l4_prompt_tokens=l4_res.prompt_tokens,
                    l4_completion_tokens=l4_res.completion_tokens,
                    l4_elapsed_ms=l4_res.elapsed_ms,
                    l4_model_name=l4_model_name,
                    evaluation_gate_action="l4_evaluation_incomplete",
                    evaluation_gate_reason=f"l4_gateway_error:{l4_res.error}",
                    approved=False,
                )
            )
            continue

        out: L4VerifierOutput = l4_res.parsed
        l4_pt = l4_res.prompt_tokens
        l4_ct = l4_res.completion_tokens
        l4_ms = l4_res.elapsed_ms

        # If Task B `extracted_evaluation` has non-none polarity with incomplete fields, run 1 strict fill retry
        eval_complete, eval_comp_reason = _is_extracted_evaluation_complete(out.extracted_evaluation)
        if not eval_complete and out.verdict in {"SUPPORTED", "RESTRICT_SCOPE"}:
            ev_fill_res = await gateway.chat_structured(
                messages=[
                    {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": l4_res.raw_content or out.model_dump_json()},
                    {
                        "role": "user",
                        "content": (
                            f"Your `extracted_evaluation` was incomplete ({eval_comp_reason}). "
                            "Return strict JSON with a complete `extracted_evaluation` object containing ALL 7 fields: "
                            "if Paper Y contains an explicit subjective qualitative phrase, provide non-null verbatim `phrase_verbatim` "
                            "(copied character-for-character from the page text), non-null `subject_verbatim`, non-'none' `alignment`, "
                            "boolean `is_objective_ranking`, non-'none' `attribution_type`, and 1-based integer `evidence_page`; "
                            "otherwise set `polarity='none'` and `phrase_verbatim=null`, `subject_verbatim=null`, `alignment='none'`, "
                            "`is_objective_ranking=false`, `attribution_type='none'`, `evidence_page=null`."
                        ),
                    },
                ],
                response_model=_L4EvaluationFillOutput,
                role="l4_verifier_eval_fill",
                edge_id=investigation.edge_id,
                step_id=f"l4_verify_{idx}_eval_fill",
                max_tokens=600,
            )
            l4_pt += ev_fill_res.prompt_tokens
            l4_ct += ev_fill_res.completion_tokens
            l4_ms += ev_fill_res.elapsed_ms
            if ev_fill_res.ok and ev_fill_res.parsed is not None:
                out = out.model_copy(
                    update={"extracted_evaluation": ev_fill_res.parsed.extracted_evaluation}
                )

        # If verifier chose RESTRICT_SCOPE but omitted revised fields, run one fast strict non-optional fill step
        if out.verdict == "RESTRICT_SCOPE" and (
            out.revised_semantics is None or not (out.revised_statement_zh and out.revised_statement_zh.strip())
        ):
            fill_res = await gateway.chat_structured(
                messages=[
                    {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": l4_res.raw_content or out.model_dump_json()},
                    {
                        "role": "user",
                        "content": (
                            "You chose `RESTRICT_SCOPE` but omitted `revised_semantics` or `revised_statement_zh`. "
                            "Return strict JSON containing BOTH required non-null fields: "
                            "`revised_semantics` (fixing objective operation/purpose/modification/scope per your critique; "
                            "if Paper Y is a survey merely reporting third-party use of Target X, set `operation='discuss'` and `purpose='literature_context'`) "
                            "AND `revised_statement_zh` (a concise, restrained, accurate Chinese statement that ONLY prunes, narrows, or reorganizes facts "
                            "supported by the `Cited Verbatim Evidence Quotes`, without introducing unbound table numbers, third-party cross-baseline rankings, "
                            "or literal placeholders like 'Paper Y', 'Target X', or '论文Y')."
                        ),
                    },
                ],
                response_model=_L4RestrictFillOutput,
                role="l4_verifier_fill",
                edge_id=investigation.edge_id,
                step_id=f"l4_verify_{idx}_fill",
                max_tokens=1200,
            )
            l4_pt += fill_res.prompt_tokens
            l4_ct += fill_res.completion_tokens
            l4_ms += fill_res.elapsed_ms
            if fill_res.ok and fill_res.parsed is not None:
                filled: _L4RestrictFillOutput = fill_res.parsed
                out = out.model_copy(
                    update={
                        "revised_semantics": filled.revised_semantics,
                        "revised_statement_zh": filled.revised_statement_zh.strip(),
                    }
                )

        # Reject on objective CONTRADICTED / INSUFFICIENT_CONTEXT (or incomplete RESTRICT_SCOPE missing either revised field)
        if out.verdict not in {"SUPPORTED", "RESTRICT_SCOPE"} or (
            out.verdict == "RESTRICT_SCOPE"
            and (
                out.revised_semantics is None
                or not (out.revised_statement_zh and out.revised_statement_zh.strip())
            )
        ):
            ev_ext = out.extracted_evaluation
            verified.append(
                VerifiedClaimResult(
                    grounded=gf,
                    semantics=sem,
                    action=action,
                    sentiment=sentiment,
                    sentiment_target=sentiment_target,
                    statement_zh=stmt_zh,
                    l4_checked=True,
                    l4_verdict=out.verdict,
                    l4_reason=out.reason,
                    l4_request_key=l4_res.request_key,
                    l4_prompt_tokens=l4_pt,
                    l4_completion_tokens=l4_ct,
                    l4_elapsed_ms=l4_ms,
                    l4_model_name=l4_model_name,
                    evaluated_subject=ev_ext.subject_verbatim,
                    evaluation_phrase_verbatim=ev_ext.phrase_verbatim,
                    evaluation_subject_alignment=ev_ext.alignment,
                    approved=False,
                )
            )
            continue

        # 1. Resolve objective semantics skeleton (decoupled from subjective evaluation)
        if out.verdict == "RESTRICT_SCOPE" and out.revised_semantics is not None:
            rev = out.revised_semantics
            final_raw_op: str = rev.operation
            final_op: Literal["use", "adapt", "compare", "inspired_by", "discuss", "mention"] = (
                "adapt" if rev.operation == "extend" else rev.operation
            )
            final_mod = rev.modification
            if rev.operation == "extend" and final_mod in {"none", "not_applicable", "unknown"}:
                final_mod = "structural_or_architectural"
            final_obj = rev.object
            final_purpose = rev.purpose
            final_scope = rev.scope
            revision_applied = True
        else:
            final_raw_op = gf.finding.operation
            final_op = sem.operation
            final_mod = sem.modification
            final_obj = sem.object
            final_purpose = sem.purpose
            final_scope = sem.scope
            revision_applied = out.verdict == "RESTRICT_SCOPE"

        # Deterministic third-party survey consistency rule:
        # `compare`/`use`/`adapt` + `literature_context` (without experimental baseline) -> `discuss` + `literature_context` (`background`)
        if final_op in {"compare", "use", "adapt"} and final_purpose == "literature_context":
            final_op = "discuss"
            final_raw_op = "discuss"
            revision_applied = True

        # 2. Deterministic Evaluation Gate (4 explicit states: confirmed_none / approved / gate_downgrade / incomplete)
        explorer_had_eval = sem.evaluation is not None
        (
            final_eval,
            updated_gf,
            gate_action,
            gate_reason,
            ev_subj,
            ev_phrase,
            ev_align,
            gate_overrode_l4_target_eval,
        ) = _apply_deterministic_evaluation_gate(
            extracted=out.extracted_evaluation,
            explorer_had_eval=explorer_had_eval,
            gf=gf,
            doc=doc,
            target=target,
            aliases=aliases,
            target_markers=investigation.binding.target_markers,
        )

        updated_ev_ids = [f"q:{s.page}:{s.char_start}-{s.char_end}" for s in updated_gf.grounded_body]
        final_sem = CitationSemantics(
            object=final_obj,
            operation=final_op,
            purpose=final_purpose,
            modification=final_mod,
            evaluation=final_eval,
            scope=final_scope,
            evidence_ids=updated_ev_ids or ["pending"],
            limiting_evidence_ids=lim_ids,
        )
        final_act, final_sent, final_st = project_semantics_to_legacy(
            final_sem, raw_operation=final_raw_op
        )

        # If original candidate was pure `evaluate` (no substantive objective role) and standalone evaluation was not approved -> reject!
        if action == "evaluate" and (final_eval is None or final_eval.target != "target_work"):
            verified.append(
                VerifiedClaimResult(
                    grounded=updated_gf,
                    semantics=final_sem,
                    action=final_act,
                    sentiment=final_sent,
                    sentiment_target=final_st,
                    statement_zh=stmt_zh,
                    l4_checked=True,
                    l4_verdict=out.verdict,
                    l4_reason=f"{out.reason} | pure_evaluate_revoked:{gate_reason or 'no_target_eval'}",
                    l4_revision_applied=True,
                    l4_request_key=l4_res.request_key,
                    l4_prompt_tokens=l4_pt,
                    l4_completion_tokens=l4_ct,
                    l4_elapsed_ms=l4_ms,
                    l4_model_name=l4_model_name,
                    evaluated_subject=ev_subj,
                    evaluation_phrase_verbatim=ev_phrase,
                    evaluation_subject_alignment=ev_align,
                    evaluation_gate_action="l4_pure_evaluate_rejected",
                    evaluation_gate_reason=gate_reason or "pure_evaluate_without_grounded_target_eval",
                    approved=False,
                )
            )
            continue

        # 3. Synchronize Chinese `statement_zh` whenever Explorer's evaluation was revoked/downgraded OR quant-compare verified
        eval_changed = (
            (sem.evaluation is None) != (final_eval is None)
            or (
                sem.evaluation is not None
                and final_eval is not None
                and (
                    sem.evaluation.polarity != final_eval.polarity
                    or sem.evaluation.target != final_eval.target
                )
            )
        )
        eval_downgraded_or_revoked = explorer_had_eval and (
            final_eval is None
            or final_eval.target != (sem.evaluation.target if sem.evaluation else None)
            or (sem.evaluation is not None and final_eval.polarity != sem.evaluation.polarity)
        )
        if eval_changed:
            revision_applied = True

        bound_evidence_text = "\n".join(
            [
                *(s.exact_quote for s in updated_gf.grounded_body),
                *(s.exact_quote for s in updated_gf.grounded_limiting),
                *(v.observation for v in updated_gf.visual_observations),
            ]
        )
        l4_stmt = _sanitize_internal_placeholders(
            (out.revised_statement_zh or "").strip(),
            target_label=final_sem.object or target.title[:60],
        )
        l4_stmt_unbound = bool(l4_stmt) and _has_unbound_metric_numbers(l4_stmt, bound_evidence_text)
        need_neutral_rewrite = (
            eval_downgraded_or_revoked
            and (not l4_stmt or gate_overrode_l4_target_eval or l4_stmt_unbound)
        ) or (
            l4_stmt_unbound and (out.verdict == "RESTRICT_SCOPE" or quant_compare_risk)
        ) or (
            quant_compare_risk
            and not l4_stmt
            and _has_unbound_metric_numbers(stmt_zh, bound_evidence_text)
        )

        if need_neutral_rewrite:
            eval_clause = (
                "do NOT include any subjective praise or criticism of the target paper, "
                if final_eval is None
                else f"preserve only the verified evaluation basis ({final_eval.basis or final_eval.polarity}) without adding extra praise, "
            )
            rewrite_prompt = (
                f"Target Paper: {target.title}\n"
                f"Citing Paper: {citing.title}\n"
                f"Verified Objective Role: {json.dumps({'object': final_sem.object, 'operation': final_raw_op, 'purpose': final_sem.purpose, 'modification': final_sem.modification, 'scope': final_sem.scope, 'action': final_act}, ensure_ascii=False)}\n"
                f"Bound Evidence Quotes:\n{quotes_block}\n\n"
                "Write ONE concise, restrained, strictly objective Chinese sentence (`revised_statement_zh`) that ONLY prunes, narrows, "
                "or reorganizes facts explicitly supported by `Bound Evidence Quotes` above. "
                "For `experimental_baseline` claims, state ONLY the citation role, evaluation benchmark, and (if explicitly present in `Bound Evidence Quotes`) "
                "the target work's own metrics; NEVER introduce any numbers, table metrics, or cross-baseline rankings across third-party baselines "
                "that are not explicitly present in `Bound Evidence Quotes`. "
                "Verify numerical metric directions (lower-is-better for WER/CER/RTF/EER vs higher-is-better for Accuracy/F1/SIM/MOS) if mentioning metrics, "
                f"{eval_clause}and never use literal internal placeholders like 'Paper Y', 'Target X', '论文Y', or '目标论文X'."
            )
            rw_res = await gateway.chat_structured(
                messages=[
                    {
                        "role": "system",
                        "content": "You write concise, objective Chinese academic citation summaries strictly bounded to provided verbatim quotes, without introducing unbound numbers or internal placeholders.",
                    },
                    {"role": "user", "content": rewrite_prompt},
                ],
                response_model=_L4NeutralRewriteOutput,
                role="l4_verifier_rewrite",
                edge_id=investigation.edge_id,
                step_id=f"l4_verify_{idx}_neutral_rewrite",
                max_tokens=400,
            )
            l4_pt += rw_res.prompt_tokens
            l4_ct += rw_res.completion_tokens
            l4_ms += rw_res.elapsed_ms
            if rw_res.ok and rw_res.parsed is not None and rw_res.parsed.revised_statement_zh.strip():
                cand_stmt = _sanitize_internal_placeholders(
                    rw_res.parsed.revised_statement_zh.strip(),
                    target_label=final_sem.object or target.title[:60],
                )
                if not _has_unbound_metric_numbers(cand_stmt, bound_evidence_text):
                    final_stmt = cand_stmt
                else:
                    final_stmt = _deterministic_neutral_statement_zh(
                        final_sem.object, final_act, final_sem.purpose, final_sem.scope
                    )
            else:
                final_stmt = _deterministic_neutral_statement_zh(
                    final_sem.object, final_act, final_sem.purpose, final_sem.scope
                )
            if final_stmt != stmt_zh:
                revision_applied = True
        elif l4_stmt and not l4_stmt_unbound and (out.verdict == "RESTRICT_SCOPE" or eval_downgraded_or_revoked or quant_compare_risk):
            final_stmt = l4_stmt
            if quant_compare_risk and l4_stmt != stmt_zh:
                revision_applied = True
        else:
            final_stmt = stmt_zh

        if final_eval and final_eval.target in {"joint_cited_works", "general_paradigm", "citing_own_system"}:
            scope_note = {"joint_cited_works": "多项共同引述的工作",
                          "general_paradigm": "该类方法整体",
                          "citing_own_system": "施引方自己的系统"}[final_eval.target]
            final_stmt = f"原文评价针对{scope_note}，不能归为对目标工作的单独评价。" + final_stmt
            revision_applied = True
        final_stmt = _sanitize_internal_placeholders(
            final_stmt,
            target_label=final_sem.object or target.title[:60],
        )

        verified.append(
            VerifiedClaimResult(
                grounded=updated_gf,
                semantics=final_sem,
                action=final_act,
                sentiment=final_sent,
                sentiment_target=final_st,
                statement_zh=final_stmt,
                l4_checked=True,
                l4_verdict=out.verdict,
                l4_reason=out.reason,
                l4_revision_applied=revision_applied,
                l4_request_key=l4_res.request_key,
                l4_prompt_tokens=l4_pt,
                l4_completion_tokens=l4_ct,
                l4_elapsed_ms=l4_ms,
                l4_model_name=l4_model_name,
                evaluated_subject=ev_subj,
                evaluation_phrase_verbatim=ev_phrase,
                evaluation_subject_alignment=ev_align,
                evaluation_gate_action=gate_action,
                evaluation_gate_reason=gate_reason,
                approved=True,
            )
        )

    return _deduplicate_verified_claims(verified)


def _deduplicate_verified_claims(items: list[VerifiedClaimResult]) -> list[VerifiedClaimResult]:
    """Deduplicate identical `(action, purpose, overlapping slices)` and suppress redundant neutral `mention` noise."""
    kept: list[VerifiedClaimResult] = []
    seen_keys: set[tuple[str, str, tuple[tuple[int, int, int], ...]]] = set()
    for item in items:
        slices_sig = tuple(
            sorted((s.page, s.char_start, s.char_end) for s in item.grounded.grounded_body)
        )
        key = (item.action, item.semantics.purpose, slices_sig)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        kept.append(item)

    has_stronger_approved = any(
        it.approved and it.action != "mention" for it in kept
    )
    if has_stronger_approved:
        kept = [
            it
            for it in kept
            if not (it.approved and it.action == "mention" and it.sentiment == "neutral")
        ]
    return kept
