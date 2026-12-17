"""Clean semantic projection & debiased SAFE/ALCE-style independent verifier (`agent/verifier.py`).

Replaces the legacy 2,818-line `verification.py` (12-class ProofObligation theater,
synthetic Chinese phrase blacklists, and buggy substring-driven `narrow_proposal_scope_once`):
1. One-way deterministic projection from `CitationSemantics` -> B→C legacy `(action, sentiment, sentiment_target)`:
   - Fixes `use + experimental_baseline -> compare` (eliminates baseline false `adopt`).
   - Cleanly separates `extend` (architectural/algorithmic modification) from `adopt`.
   - Faithfully preserves explicit `positive / negative / mixed` evaluations targeting `target_work`.
2. Independent debiased L4 verifier:
   - Fresh zero-bias context containing ONLY Target X metadata, grounded full natural
     paragraphs + tables/visual observations from Paper Y, and ONE atomic candidate claim.
   - Uses strict `json_schema` (NO tools); on `RESTRICT_SCOPE`, the verifier directly outputs
     clean `revised_semantics` and `revised_statement_zh`.
3. Overlap-based proposition deduplication that preserves genuine multi-role claims.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .investigator import GroundedFinding, InvestigationResult, TransientEvaluationInput
from .llm import LLMGateway
from .parser import ParsedPaperDocument
from .prompts import VERIFIER_SYSTEM_PROMPT
from .contracts import (
    CitationEvaluation,
    CitationSemantics,
    ClaimActionKind,
    SentimentKind,
    Work,
    project_semantics_to_legacy,
)

L4VerdictKind = Literal["SUPPORTED", "RESTRICT_SCOPE", "CONTRADICTED", "INSUFFICIENT_CONTEXT"]

SUBSTANTIVE_ACTIONS: frozenset[str] = frozenset({"adopt", "extend", "reuse_resource"})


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
    reason: str = Field(min_length=4)
    revised_semantics: RevisedSemanticsOutput | None = None
    revised_statement_zh: str | None = None


class _L4RestrictFillOutput(BaseModel):
    """Strict non-optional follow-up schema forcing both revised fields on RESTRICT_SCOPE."""

    model_config = ConfigDict(extra="ignore")

    revised_semantics: RevisedSemanticsOutput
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
        # If page markdown is modest (<=5500 chars, true for >95% of academic pages), give the entire page
        # so the verifier sees co-located tables, captions, and surrounding paragraphs cleanly!
        if len(pg_md) <= 5500:
            sections.append(f"--- Page {p} (Full Page Context) ---\n{pg_md}")
        else:
            # Extract ±1500 char windows around each grounded quote on huge pages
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


def _needs_l4_verification(action: ClaimActionKind, semantics: CitationSemantics) -> bool:
    """Trigger independent debiased L4 verification on all substantive & evaluative claims."""
    if action in SUBSTANTIVE_ACTIONS:
        return True
    if semantics.evaluation is not None and semantics.evaluation.target == "target_work":
        return True
    return False


async def verify_investigation_findings(
    *,
    investigation: InvestigationResult,
    target: Work,
    citing: Work,
    doc: ParsedPaperDocument,
    gateway: LLMGateway,
    verify_all_claims: bool = False,
) -> list[VerifiedClaimResult]:
    """Run L2 projection + independent debiased L4 verification + multi-role-safe deduplication."""
    if not investigation.grounded_findings:
        return []

    verified: list[VerifiedClaimResult] = []
    for idx, gf in enumerate(investigation.grounded_findings, 1):
        ev_ids = [f"q:{s.page}:{s.char_start}-{s.char_end}" for s in gf.grounded_body]
        lim_ids = [f"q:{s.page}:{s.char_start}-{s.char_end}" for s in gf.grounded_limiting]
        sem = gf.finding.to_semantics(evidence_ids=ev_ids, limiting_ids=lim_ids)
        action, sentiment, sentiment_target = project_semantics_to_legacy(
            sem, raw_operation=gf.finding.operation
        )
        stmt_zh = gf.finding.statement_zh.strip()

        should_verify = verify_all_claims or _needs_l4_verification(action, sem)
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

        # Fresh debiased context for L4 verifier (NO explorer reasoning, NO author honors!)
        context_md = _extract_surrounding_context_markdown(doc, gf)
        quotes_block = "\n".join(
            f"- [Page {s.page}] \"{s.exact_quote}\"" for s in gf.grounded_body
        )
        lim_block = "\n".join(
            f"- [Page {s.page}] \"{s.exact_quote}\"" for s in gf.grounded_limiting
        ) or "(none)"

        user_prompt = (
            f"## Target Paper (X)\n"
            f"- Title: {target.title}\n"
            f"- Authors: {', '.join((target.authors or [])[:6])}\n"
            f"- Year: {target.year or 'unknown'}\n\n"
            f"## Citing Paper (Y)\n"
            f"- Title: {citing.title}\n"
            f"- Bound Target Markers: {', '.join(investigation.binding.target_markers) or '(none)'}\n"
            f"- Conflicting Markers: {', '.join(investigation.binding.conflict_markers) or '(none)'}\n\n"
            f"## Candidate Claim to Verify\n"
            f"```json\n{json.dumps({'operation': gf.finding.operation, 'purpose': sem.purpose, 'modification': sem.modification, 'object': sem.object, 'scope': sem.scope, 'evaluation': sem.evaluation.model_dump() if sem.evaluation else None, 'projected_action': action, 'statement_zh': stmt_zh}, ensure_ascii=False, indent=2)}\n```\n\n"
            f"## Cited Verbatim Evidence Quotes\n{quotes_block}\n\n"
            f"## Limiting Quotes\n{lim_block}\n\n"
            f"## Full Grounded Page & Visual Context from Paper Y\n{context_md}\n\n"
            "Verify this candidate claim strictly against the evidence above and return the structured JSON verdict."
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
            # Fail-closed on substantive claims when verifier fails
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
                    approved=False,
                )
            )
            continue

        out: L4VerifierOutput = l4_res.parsed
        l4_pt = l4_res.prompt_tokens
        l4_ct = l4_res.completion_tokens
        l4_ms = l4_res.elapsed_ms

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
                            "`revised_semantics` (fixing operation/purpose/modification/evaluation/scope per your critique; "
                            "when removing unsupported or absent subjective evaluation, MUST set `\"evaluation\": null` — "
                            "NEVER assign `polarity=\"positive\"` to explain the absence of praise!) "
                            "AND `revised_statement_zh` (a corrected, accurate Chinese statement fixing any factual, numerical, "
                            "or scope error identified in your critique)."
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

        if out.verdict == "SUPPORTED":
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
                    l4_revision_applied=False,
                    l4_request_key=l4_res.request_key,
                    l4_prompt_tokens=l4_pt,
                    l4_completion_tokens=l4_ct,
                    l4_elapsed_ms=l4_ms,
                    approved=True,
                )
            )
        elif out.verdict == "RESTRICT_SCOPE" and out.revised_semantics is not None:
            rev = out.revised_semantics
            rev_op: Literal["use", "adapt", "compare", "inspired_by", "discuss", "mention"] = (
                "adapt" if rev.operation == "extend" else rev.operation
            )
            rev_mod = rev.modification
            if rev.operation == "extend" and rev_mod in {"none", "not_applicable", "unknown"}:
                rev_mod = "structural_or_architectural"
            new_sem = CitationSemantics(
                object=rev.object,
                operation=rev_op,
                purpose=rev.purpose,
                modification=rev_mod,
                evaluation=rev.evaluation.to_domain() if rev.evaluation is not None else None,
                scope=rev.scope,
                evidence_ids=ev_ids or ["pending"],
                limiting_evidence_ids=lim_ids,
            )
            new_act, new_sent, new_st = project_semantics_to_legacy(
                new_sem, raw_operation=rev.operation
            )
            new_stmt = (out.revised_statement_zh or stmt_zh).strip()
            verified.append(
                VerifiedClaimResult(
                    grounded=gf,
                    semantics=new_sem,
                    action=new_act,
                    sentiment=new_sent,
                    sentiment_target=new_st,
                    statement_zh=new_stmt,
                    l4_checked=True,
                    l4_verdict=out.verdict,
                    l4_reason=out.reason,
                    l4_revision_applied=True,
                    l4_request_key=l4_res.request_key,
                    l4_prompt_tokens=l4_pt,
                    l4_completion_tokens=l4_ct,
                    l4_elapsed_ms=l4_ms,
                    approved=True,
                )
            )
        elif out.verdict == "RESTRICT_SCOPE" and out.revised_statement_zh and out.revised_statement_zh.strip():
            verified.append(
                VerifiedClaimResult(
                    grounded=gf,
                    semantics=sem,
                    action=action,
                    sentiment=sentiment,
                    sentiment_target=sentiment_target,
                    statement_zh=out.revised_statement_zh.strip(),
                    l4_checked=True,
                    l4_verdict=out.verdict,
                    l4_reason=out.reason,
                    l4_revision_applied=True,
                    l4_request_key=l4_res.request_key,
                    l4_prompt_tokens=l4_pt,
                    l4_completion_tokens=l4_ct,
                    l4_elapsed_ms=l4_ms,
                    approved=True,
                )
            )
        else:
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
                    approved=False,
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
