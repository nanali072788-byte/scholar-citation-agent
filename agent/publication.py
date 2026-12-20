"""Pure deterministic offline publication, adjudication, and evidence-retraction engine.

Hard architectural invariants:
1. ZERO LLM calls and ZERO network access. Only stdlib + `agent.schemas`.
2. Non-destructive evaluation: never mutates caller inputs; returns fresh evaluated copies.
3. Separate adjudication of `Claim`, `PersonAttribution`, and `ReportItem`.
4. DNF `support_sets` (`list[list[str]]`): at least one support set must be complete, verified,
   non-`excerpt_only`, non-excluded, and **internally version-compatible** (never mixing e.g.
   Version A's reference entry with Version B's body text).
5. `PersonAttribution` never counts as a substantive positive citation on its own, never infers
   personal endorsement from co-authorship, and never retroactively projects future honors onto
   earlier paper versions.
6. One deterministic semantic gate (joint attribution consistency) restricts a claim before the
   ordinary checks run. The restriction is a `L5_publication` `RESTRICT_SCOPE` event naming the rule
   and the shared evaluation wording, and it survives re-evaluation.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Mapping, Sequence

from pydantic import Field

from .contracts import (
    CitationEdge,
    Claim,
    Evidence,
    PersonAttribution,
    ReportItem,
    StrictModel,
    VerificationRecord,
    WorkVersion,
    check_claim_semantics_projection_consistency,
    project_semantics_to_legacy,
)

CITING_PAPER_EVIDENCE_KINDS: frozenset[str] = frozenset(
    {"reference_entry", "body", "caption", "table", "footnote", "visual_region", "byline"}
)

SUBSTANTIVE_CLAIM_ACTIONS: frozenset[str] = frozenset(
    {"adopt", "extend", "evaluate", "compare", "reuse_resource", "critique"}
)

POSITIVE_SUBSTANTIVE_ACTIONS: frozenset[str] = frozenset(
    {"adopt", "extend", "evaluate", "reuse_resource"}
)

# L5 semantic-gate records keep this prefix so they survive re-evaluation, like `restrict_scope_once`.
SEMANTIC_GATE_CHECK_PREFIX = "semantic_gate"


class PublicationPolicy(StrictModel):
    """Deterministic policy switches for L5 publication & offline replay.

    `enforce_joint_attribution_consistency` defaults on for new runs. Validation of a frozen snapshot
    under its archival policy turns it off explicitly (see `archival_publication_policy`).
    """

    forbid_excerpt_only_evidence: bool = True
    require_citing_version_compatibility: bool = True
    require_citing_version_id_on_paper_evidence: bool = True
    enforce_substantive_support_kinds: bool = True
    require_sentiment_target_for_positive: bool = True
    require_l4_for_strong_claims: bool = False
    forbid_retroactive_honor_projection: bool = True
    forbid_personal_endorsement_from_byline: bool = True
    forbid_invalid_chronology: bool = True
    exclude_self_citations_from_notable_positive: bool = True
    enforce_semantics_projection_consistency: bool = False
    enforce_joint_attribution_consistency: bool = True
    require_authoritative_semantics: bool = False
    require_independent_honor_source: bool = False


def archival_publication_policy(**overrides: Any) -> PublicationPolicy:
    """Policy for validating a frozen snapshot as it was adjudicated: the L5 semantic gate is off.

    A new run adjudicates with the default policy, where the gate is on.
    """
    return PublicationPolicy(enforce_joint_attribution_consistency=False, **overrides)


class SupportSetDiagnostic(StrictModel):
    set_index: int
    evidence_ids: list[str]
    valid: bool
    citing_version_id: str | None = None
    failure_reasons: list[str] = Field(default_factory=list)


class PublicationResult(StrictModel):
    claims: list[Claim]
    attributions: list[PersonAttribution]
    report_items: list[ReportItem]
    active_evidence_ids: list[str]
    removed_evidence_ids: list[str]

    published_claim_ids: list[str]
    published_attribution_ids: list[str]
    published_report_item_ids: list[str]
    all_published_ids: list[str]

    substantive_positive_claim_ids: list[str]
    substantive_positive_citing_work_ids: list[str]
    notable_scholar_positive_citing_work_ids: list[str]


# ---------------------------------------------------------------------------
# L5 semantic gate (pure, offline): joint attribution consistency
# ---------------------------------------------------------------------------


def _norm(text: str | None) -> str:
    """Case-folded alphanumeric key; tolerant of hyphen, spacing and case glitches."""
    return "".join(c for c in unicodedata.normalize("NFKC", text or "").casefold() if c.isalnum())


def _evaluation_phrase(claim: Claim) -> str:
    """The wording an evaluation rests on: L4's grounded verbatim phrase, else the recorded basis."""
    for record in reversed(claim.review):
        if record.layer == "L4_semantic" and (record.evaluation_phrase_verbatim or "").strip():
            return record.evaluation_phrase_verbatim.strip()
    evaluation = claim.semantics.evaluation if claim.semantics is not None else None
    return (evaluation.basis or "").strip() if evaluation is not None else ""


def _shares_phrase(first: str, second: str) -> bool:
    """Two wordings are one evaluation when they are equal, or long enough for one to contain the other."""
    if not first or not second:
        return False
    return first == second or (min(len(first), len(second)) >= 12 and (first in second or second in first))


_EVALUATION_BODY_KINDS: frozenset[str] = frozenset({"body", "caption", "table", "footnote", "visual_region"})


def _evidence_overlaps(first: Evidence, second: Evidence) -> bool:
    """True when two citing-paper body/text evidences are identical or overlap in page/span location."""
    if first.evidence_id == second.evidence_id:
        return True
    if first.work_id and second.work_id and first.work_id != second.work_id:
        return False
    if first.version_id and second.version_id and first.version_id != second.version_id:
        return False
    loc_a, loc_b = first.locator, second.locator
    if loc_a.page is None or loc_b.page is None or loc_a.page != loc_b.page:
        return False
    if (
        loc_a.char_start is not None
        and loc_a.char_end is not None
        and loc_b.char_start is not None
        and loc_b.char_end is not None
    ):
        return loc_a.char_start < loc_b.char_end and loc_b.char_start < loc_a.char_end
    return True


def _evaluation_body_evidences(
    claim: Claim,
    shared_key: str,
    active_evidence: Mapping[str, Evidence],
) -> list[Evidence]:
    """Citing-paper body evidences supporting a claim's evaluation (never date/reference/contribution)."""
    seen: set[str] = set()
    body_evs: list[Evidence] = []
    for group in claim.support_sets:
        for eid in group:
            if eid in seen:
                continue
            seen.add(eid)
            ev = active_evidence.get(eid)
            if ev is not None and ev.kind in _EVALUATION_BODY_KINDS:
                body_evs.append(ev)
    if shared_key:
        matched = [ev for ev in body_evs if shared_key in _norm(ev.quote)]
        if matched:
            return matched
    return body_evs


def _shares_evaluation_evidence(
    first: Claim,
    second: Claim,
    first_phrase: str,
    second_phrase: str,
    active_evidence: Mapping[str, Evidence] | None,
) -> bool:
    if active_evidence is None:
        return True
    shared_key = first_phrase if len(first_phrase) <= len(second_phrase) else second_phrase
    evs_a = _evaluation_body_evidences(first, shared_key, active_evidence)
    evs_b = _evaluation_body_evidences(second, shared_key, active_evidence)
    return any(_evidence_overlaps(a, b) for a in evs_a for b in evs_b)


def gate_joint_attribution(
    claims: Sequence[Claim],
    active_evidence: Mapping[str, Evidence] | None = None,
) -> dict[str, tuple[Claim, VerificationRecord]]:
    """Same edge, same evaluation wording, overlapping evaluation body evidence: one target for the group.

    Two claims on one edge that rest on the same evaluation wording and overlapping body evidence
    cannot disagree about whether it evaluates the target alone or several cited works jointly.
    Independent evaluations on different pages or disjoint spans do not interfere. Only a
    `target_work` claim is rewritten; it takes the target its sibling already has.
    """
    evaluated = [c for c in claims if c.semantics is not None and c.semantics.evaluation is not None]
    phrases = {c.claim_id: _norm(_evaluation_phrase(c) or c.semantics.evaluation.basis) for c in evaluated}
    decisions: dict[str, tuple[Claim, VerificationRecord]] = {}
    for claim in evaluated:
        evaluation = claim.semantics.evaluation
        siblings = [
            s
            for s in evaluated
            if s.claim_id != claim.claim_id
            and s.semantics.evaluation.target != evaluation.target
            and _shares_phrase(phrases[claim.claim_id], phrases[s.claim_id])
            and _shares_evaluation_evidence(claim, s, phrases[claim.claim_id], phrases[s.claim_id], active_evidence)
        ]
        if evaluation.target != "target_work" or not siblings:
            continue
        sibling_targets = {s.semantics.evaluation.target for s in siblings}
        unified = (
            "joint_cited_works"
            if "joint_cited_works" in sibling_targets
            else next(iter(sibling_targets)) if len(sibling_targets) == 1
            else "unspecified"
        )
        phrase = _evaluation_phrase(claim) or evaluation.basis
        restricted = claim.model_copy(deep=True)
        restricted.semantics.evaluation.target = unified
        restricted.action, restricted.sentiment, restricted.sentiment_target = project_semantics_to_legacy(restricted.semantics)
        decisions[claim.claim_id] = (
            restricted,
            VerificationRecord(
                target_object_id=claim.claim_id,
                layer="L5_publication",
                check_name=f"{SEMANTIC_GATE_CHECK_PREFIX}_joint_attribution",
                verdict="RESTRICT_SCOPE",
                reason=f"joint_attribution_unified:same_evaluation_phrase;shared_with={sorted(s.claim_id for s in siblings)};target={unified}",
                counterexample=phrase,
                gate_action="joint_attribution_unified",
                evaluation_phrase_verbatim=phrase,
                evaluation_subject_alignment="joint_multiple_works" if unified == "joint_cited_works" else unified,
            ),
        )
    return decisions


def _apply_semantic_gate(
    claims: Sequence[Claim],
    edges_map: Mapping[str, CitationEdge],
    active_evidence: Mapping[str, Evidence],
    policy: PublicationPolicy,
) -> tuple[dict[str, Claim], dict[str, list[VerificationRecord]]]:
    """Run the enabled gate per edge. Returns gated copies and the records earned in this pass.

    Only claims still eligible to publish are gated; an already abstained or withdrawn claim is left
    for the ordinary checks so a weaker reading never rescues it.
    """
    by_edge: dict[str, list[Claim]] = {}
    if policy.enforce_joint_attribution_consistency:
        for claim in claims:
            if claim.semantics is not None and claim.status in {"candidate", "published"} and claim.edge_id in edges_map:
                by_edge.setdefault(claim.edge_id, []).append(claim)
    gated: dict[str, Claim] = {}
    records: dict[str, list[VerificationRecord]] = {}
    for group in by_edge.values():
        for claim_id, (restricted, record) in gate_joint_attribution(group, active_evidence).items():
            gated[claim_id] = restricted
            records[claim_id] = [record]
    return gated, records


def _extract_four_digit_year(value: str | int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value if 1800 <= value <= 2200 else None
    match = re.search(r"\b(19\d{2}|20\d{2})\b", str(value))
    return int(match.group(1)) if match else None


def _resolve_version_year(
    version_id: str | None,
    versions_map: dict[str, WorkVersion],
    support_evidences: Sequence[Evidence],
) -> int | None:
    if version_id and version_id in versions_map:
        ver = versions_map[version_id]
        for candidate in (ver.date_range.date_from, ver.date_range.date_to):
            year = _extract_four_digit_year(candidate)
            if year is not None:
                return year
    for ev in support_evidences:
        if ev.kind == "date" and (ev.version_id in {None, version_id}):
            meta_year = _extract_four_digit_year(ev.metadata.get("version_year"))
            if meta_year is not None:
                return meta_year
            if version_id:
                m_ver = re.search(re.escape(version_id), ev.quote)
                if m_ver:
                    near = _extract_four_digit_year(
                        ev.quote[max(0, m_ver.start() - 25) : m_ver.end() + 35]
                    )
                    if near is not None:
                        return near
            years = [int(m) for m in re.findall(r"\b(19\d{2}|20\d{2})\b", ev.quote)]
            if years:
                return min(years)
    return None


def _check_single_evidence(
    eid: str,
    active_evidence: dict[str, Evidence],
    policy: PublicationPolicy,
) -> tuple[Evidence | None, list[str]]:
    ev = active_evidence.get(eid)
    if ev is None:
        return None, [f"missing_evidence:{eid}"]
    reasons: list[str] = []
    if not ev.verified:
        reasons.append(f"unverified_evidence:{eid}")
    if ev.excluded_reason:
        reasons.append(f"excluded_evidence:{eid}:{ev.excluded_reason}")
    if policy.forbid_excerpt_only_evidence and (
        ev.excerpt_only or ev.kind == "shared_excerpt"
    ):
        reasons.append(f"excerpt_only_evidence:{eid}")
    return ev, reasons


def _validate_support_set_compatibility(
    set_index: int,
    eids: list[str],
    active_evidence: dict[str, Evidence],
    policy: PublicationPolicy,
    *,
    expected_citing_work_id: str | None = None,
    target_work_id: str | None = None,
    allowed_citing_versions: Sequence[str] | None = None,
    required_citing_version: str | None = None,
    require_substantive_claim_kinds: bool = False,
    require_byline: bool = False,
    require_honor: bool = False,
) -> SupportSetDiagnostic:
    if not eids:
        return SupportSetDiagnostic(
            set_index=set_index,
            evidence_ids=[],
            valid=False,
            failure_reasons=["empty_support_set"],
        )

    failures: list[str] = []
    evidences: list[Evidence] = []
    for eid in eids:
        ev, errs = _check_single_evidence(eid, active_evidence, policy)
        failures.extend(errs)
        if ev is not None:
            evidences.append(ev)

    if failures:
        return SupportSetDiagnostic(
            set_index=set_index,
            evidence_ids=list(eids),
            valid=False,
            failure_reasons=failures,
        )

    # 1. Per-work version compatibility whenever work_id is populated
    if policy.require_citing_version_compatibility:
        versions_by_work: dict[str, set[str]] = {}
        for ev in evidences:
            if ev.work_id and ev.version_id:
                versions_by_work.setdefault(ev.work_id, set()).add(ev.version_id)
        for wid, ver_set in versions_by_work.items():
            if len(ver_set) > 1:
                failures.append(
                    f"cross_version_mixing_for_work:{wid}:{sorted(ver_set)}"
                )

    # 2. Citing-paper evidence version compatibility (even when work_id is omitted in fixtures)
    citing_paper_evs = [
        ev
        for ev in evidences
        if ev.kind in CITING_PAPER_EVIDENCE_KINDS
        and (target_work_id is None or ev.work_id != target_work_id)
    ]
    citing_versions: set[str] = set()
    missing_version_eids: list[str] = []
    for ev in citing_paper_evs:
        if ev.version_id:
            citing_versions.add(ev.version_id)
        else:
            missing_version_eids.append(ev.evidence_id)

    # Also check citing-side date evidence that explicitly carries a citing version_id
    for ev in evidences:
        if ev.kind == "date" and ev.version_id:
            if target_work_id is not None and ev.work_id == target_work_id:
                continue
            if expected_citing_work_id is None or ev.work_id in {None, expected_citing_work_id}:
                # Only treat as citing version date if it doesn't belong to target work
                if citing_paper_evs:
                    citing_versions.add(ev.version_id)

    if policy.require_citing_version_compatibility:
        if len(citing_versions) > 1:
            failures.append(
                f"cross_version_support_set_forbidden:{sorted(citing_versions)}"
            )
        if (
            citing_paper_evs
            and missing_version_eids
            and (
                policy.require_citing_version_id_on_paper_evidence
                or len(citing_versions) >= 1
            )
        ):
            failures.append(
                f"missing_citing_version_id:{sorted(missing_version_eids)}"
            )

    resolved_citing_version = (
        next(iter(citing_versions)) if len(citing_versions) == 1 else None
    )

    if required_citing_version is not None:
        if resolved_citing_version != required_citing_version:
            failures.append(
                f"version_mismatch:expected={required_citing_version},got={resolved_citing_version}"
            )

    if (
        allowed_citing_versions
        and resolved_citing_version is not None
        and resolved_citing_version not in allowed_citing_versions
    ):
        failures.append(
            f"unregistered_edge_version:{resolved_citing_version}"
        )

    # 3. Structural kind completeness
    kinds_present = {ev.kind for ev in evidences}
    if require_substantive_claim_kinds and policy.enforce_substantive_support_kinds:
        if not (kinds_present & {"body", "caption", "table", "visual_region"}):
            failures.append("missing_citing_body_or_caption_evidence")
        if "reference_entry" not in kinds_present:
            failures.append("missing_reference_entry_evidence")
        if "work_contribution" not in kinds_present:
            failures.append("missing_target_work_contribution_evidence")

    if require_byline and "byline" not in kinds_present:
        failures.append("missing_byline_evidence")
    if require_honor and policy.require_independent_honor_source:
        paper_urls = {(e.source_url or "").split("#")[0] for e in evidences if e.kind == "byline"}
        if not any(e.kind == "honor" and e.locator.kind == "web_snapshot" and e.source_url
                   and e.source_url.split("#")[0] not in paper_urls for e in evidences):
            failures.append("missing_independent_honor_source")
    if require_honor and "honor" not in kinds_present:
        failures.append("missing_honor_evidence")

    return SupportSetDiagnostic(
        set_index=set_index,
        evidence_ids=list(eids),
        valid=len(failures) == 0,
        citing_version_id=resolved_citing_version,
        failure_reasons=failures,
    )


def _evaluate_claim(
    claim: Claim,
    active_evidence: dict[str, Evidence],
    edges_map: dict[str, CitationEdge],
    policy: PublicationPolicy,
    was_removal_run: bool,
    *,
    gate_records: Sequence[VerificationRecord] = (),
) -> tuple[Claim, str | None]:
    """Return evaluated copy of `claim` and its winning `citing_version_id` (if published).

    `gate_records` are the semantic-gate events earned in this pass; earlier ones are kept below.
    """
    item = claim.model_copy(deep=True)
    # Strip previous L5 adjudication outputs so `evaluate()` is strictly idempotent across multi-pass runs & replay.
    # A semantic-gate restriction is a fact about how the claim was narrowed, so it is kept like `restrict_scope_once`.
    item.review = [
        r
        for r in item.review
        if not (
            r.layer == "L5_publication"
            and r.check_name != "restrict_scope_once"
            and not r.check_name.startswith(SEMANTIC_GATE_CHECK_PREFIX)
        )
    ]
    item.review.extend(gate_records)
    prior_status = item.status
    edge = edges_map.get(item.edge_id)
    target_work_id = edge.target_work_id if edge else None
    citing_work_id = edge.citing_work_id if edge else None
    allowed_versions = edge.version_ids if (edge and edge.version_ids) else None

    if prior_status == "rejected":
        return item, None

    if policy.enforce_semantics_projection_consistency and (
        item.semantics is not None or policy.require_authoritative_semantics
    ):
        sem_err = check_claim_semantics_projection_consistency(item)
        if sem_err is not None:
            item.status = "rejected"
            item.reason = f"semantics_projection_drift:{sem_err}"
            item.review.append(
                VerificationRecord(
                    target_object_id=item.claim_id,
                    layer="L5_publication",
                    check_name="semantics_projection_invariant_gate",
                    verdict="REJECT",
                    reason=item.reason,
                )
            )
            return item, None

    # 0. Chronology gate: substantive claims on a genuine `invalid_order` edge cannot be published
    if (
        policy.forbid_invalid_chronology
        and edge is not None
        and edge.chronology == "invalid_order"
        and item.action in SUBSTANTIVE_CLAIM_ACTIONS
    ):
        item.status = "abstained"
        item.reason = "chronology_invalid_order"
        item.review.append(
            VerificationRecord(
                target_object_id=item.claim_id,
                layer="L5_publication",
                check_name="chronology_order_gate",
                verdict="ABSTAIN",
                reason="Citing version date upper bound precedes target publication and preprint bounds.",
            )
        )
        return item, None

    # 0b. Enforce persisted L2/L3 review records (failed L2/L3 candidates must never publish!)
    l2_l3_records = [
        r for r in item.review if r.layer in {"L2_source", "L3_attribution"}
    ]
    if l2_l3_records:
        if any(r.verdict == "REJECT" for r in l2_l3_records):
            rej_rec = next(r for r in reversed(l2_l3_records) if r.verdict == "REJECT")
            item.status = "rejected"
            item.reason = f"l2_l3_rejected:{rej_rec.reason}"
            item.review.append(
                VerificationRecord(
                    target_object_id=item.claim_id,
                    layer="L5_publication",
                    check_name="l2_l3_gate",
                    verdict="REJECT",
                    reason=item.reason,
                    evidence_ids=list(rej_rec.evidence_ids),
                )
            )
            return item, None
        latest_l2_l3 = l2_l3_records[-1]
        if latest_l2_l3.verdict in {"NEEDS_EVIDENCE", "ABSTAIN"}:
            item.status = "abstained"
            item.reason = f"l2_l3_unresolved:{latest_l2_l3.verdict}:{latest_l2_l3.reason}"
            item.review.append(
                VerificationRecord(
                    target_object_id=item.claim_id,
                    layer="L5_publication",
                    check_name="l2_l3_gate",
                    verdict="ABSTAIN",
                    reason=item.reason,
                    evidence_ids=list(latest_l2_l3.evidence_ids),
                )
            )
            return item, None

    # 1. Check L4 review records if present
    l4_records = [r for r in item.review if r.layer == "L4_semantic"]
    if l4_records:
        latest_l4 = l4_records[-1]
        if latest_l4.verdict in {"CONTRADICTED", "REJECT"}:
            item.status = "rejected"
            item.reason = f"l4_contradicted:{latest_l4.reason}"
            item.review.append(
                VerificationRecord(
                    target_object_id=item.claim_id,
                    layer="L5_publication",
                    check_name="l4_gate",
                    verdict="REJECT",
                    reason=item.reason,
                    evidence_ids=list(latest_l4.evidence_ids),
                )
            )
            return item, None
        if latest_l4.verdict in {
            "AMBIGUOUS",
            "INSUFFICIENT_CONTEXT",
            "NEEDS_EVIDENCE",
            "RESTRICT_SCOPE",
            "ABSTAIN",
        }:
            item.status = "abstained"
            item.reason = f"l4_unresolved:{latest_l4.verdict}:{latest_l4.reason}"
            item.review.append(
                VerificationRecord(
                    target_object_id=item.claim_id,
                    layer="L5_publication",
                    check_name="l4_gate",
                    verdict="ABSTAIN",
                    reason=item.reason,
                    evidence_ids=list(latest_l4.evidence_ids),
                )
            )
            return item, None

    if (
        policy.require_l4_for_strong_claims
        and item.action in POSITIVE_SUBSTANTIVE_ACTIONS
        and not any(r.verdict in {"SUPPORTED", "PASS"} for r in l4_records)
    ):
        item.status = "abstained"
        item.reason = "missing_l4_independent_review"
        item.review.append(
            VerificationRecord(
                target_object_id=item.claim_id,
                layer="L5_publication",
                check_name="l4_required",
                verdict="NEEDS_REVIEW",
                reason=item.reason,
            )
        )
        return item, None

    # 2. Check unresolved conflict & positive sentiment target
    if item.unresolved_conflict:
        item.status = "abstained"
        item.reason = "unresolved_evidence_conflict"
        item.review.append(
            VerificationRecord(
                target_object_id=item.claim_id,
                layer="L5_publication",
                check_name="conflict_gate",
                verdict="ABSTAIN",
                reason=item.reason,
            )
        )
        return item, None

    if (
        policy.require_sentiment_target_for_positive
        and item.sentiment == "positive"
        and not (item.sentiment_target and item.sentiment_target.strip())
    ):
        item.status = "abstained"
        item.reason = "positive_claim_missing_sentiment_target"
        item.review.append(
            VerificationRecord(
                target_object_id=item.claim_id,
                layer="L5_publication",
                check_name="sentiment_target_gate",
                verdict="ABSTAIN",
                reason=item.reason,
            )
        )
        return item, None

    # 3. Validate DNF support_sets
    is_substantive = item.action in SUBSTANTIVE_CLAIM_ACTIONS
    diagnostics = [
        _validate_support_set_compatibility(
            idx,
            group,
            active_evidence,
            policy,
            expected_citing_work_id=citing_work_id,
            target_work_id=target_work_id,
            allowed_citing_versions=allowed_versions,
            require_substantive_claim_kinds=is_substantive,
        )
        for idx, group in enumerate(item.support_sets)
    ]

    valid_sets = [d for d in diagnostics if d.valid]
    if not valid_sets:
        all_reasons = [
            reason for d in diagnostics for reason in d.failure_reasons
        ] or ["no_support_sets"]
        has_cross_version = any(
            r.startswith("cross_version_") for r in all_reasons
        )
        if has_cross_version and not any(
            r.startswith("missing_evidence:") for r in all_reasons
        ):
            item.status = "rejected"
            verdict = "REJECT"
        elif prior_status == "published" or was_removal_run:
            item.status = "withdrawn"
            verdict = "ABSTAIN"
        else:
            item.status = "abstained"
            verdict = "ABSTAIN"
        item.reason = "; ".join(all_reasons)
        item.review.append(
            VerificationRecord(
                target_object_id=item.claim_id,
                layer="L5_publication",
                check_name="support_sets_check",
                verdict=verdict,
                reason=item.reason,
            )
        )
        return item, None

    # 4. Check limiting / qualifying evidence retention (removing qualifiers cannot auto-upgrade!)
    winning = valid_sets[0]
    if item.limiting_evidence_ids:
        limit_failures: list[str] = []
        for lid in item.limiting_evidence_ids:
            lev, errs = _check_single_evidence(lid, active_evidence, policy)
            limit_failures.extend(errs)
            if (
                lev is not None
                and policy.require_citing_version_compatibility
                and winning.citing_version_id is not None
                and lev.version_id not in {None, winning.citing_version_id}
            ):
                limit_failures.append(
                    f"limiting_evidence_version_mismatch:{lid}:{lev.version_id}"
                )
        if limit_failures:
            item.status = (
                "withdrawn"
                if (prior_status == "published" or was_removal_run)
                else "abstained"
            )
            item.reason = "missing_or_invalid_limiting_evidence:" + "; ".join(
                limit_failures
            )
            item.review.append(
                VerificationRecord(
                    target_object_id=item.claim_id,
                    layer="L5_publication",
                    check_name="limiting_evidence_gate",
                    verdict="ABSTAIN",
                    reason=item.reason,
                )
            )
            return item, None

    item.status = "published"
    item.reason = f"supported_by_set_{winning.set_index}"
    item.review.append(
        VerificationRecord(
            target_object_id=item.claim_id,
            layer="L5_publication",
            check_name="support_sets_check",
            verdict="PASS",
            reason=item.reason,
            evidence_ids=list(winning.evidence_ids),
        )
    )
    return item, winning.citing_version_id


def _evaluate_attribution(
    attribution: PersonAttribution,
    active_evidence: dict[str, Evidence],
    versions_map: dict[str, WorkVersion],
    policy: PublicationPolicy,
    was_removal_run: bool,
) -> PersonAttribution:
    item = attribution.model_copy(deep=True)
    item.review = [
        r for r in item.review if r.layer != "L5_publication"
    ]
    prior_status = item.status
    if prior_status == "rejected":
        return item

    if policy.forbid_personal_endorsement_from_byline and item.implies_personal_endorsement:
        item.status = "rejected"
        item.reason = "personal_endorsement_inference_forbidden"
        item.review.append(
            VerificationRecord(
                target_object_id=item.attribution_id,
                layer="L5_publication",
                check_name="endorsement_guard",
                verdict="REJECT",
                reason=item.reason,
            )
        )
        return item

    needs_honor = bool(item.honor and item.honor.strip())
    diagnostics = [
        _validate_support_set_compatibility(
            idx,
            group,
            active_evidence,
            policy,
            required_citing_version=item.version_id,
            require_byline=True,
            require_honor=needs_honor,
        )
        for idx, group in enumerate(item.support_sets)
    ]

    valid_sets = [d for d in diagnostics if d.valid]
    if not valid_sets:
        all_reasons = [
            reason for d in diagnostics for reason in d.failure_reasons
        ] or ["no_support_sets"]
        has_version_err = any(
            r.startswith(("cross_version_", "version_mismatch:"))
            for r in all_reasons
        )
        if has_version_err and not any(
            r.startswith("missing_evidence:") for r in all_reasons
        ):
            item.status = "rejected"
            verdict = "REJECT"
        elif prior_status == "published" or was_removal_run:
            item.status = "withdrawn"
            verdict = "ABSTAIN"
        else:
            item.status = "abstained"
            verdict = "ABSTAIN"
        item.reason = "; ".join(all_reasons)
        item.review.append(
            VerificationRecord(
                target_object_id=item.attribution_id,
                layer="L5_publication",
                check_name="attribution_support_check",
                verdict=verdict,
                reason=item.reason,
            )
        )
        return item

    winning = valid_sets[0]
    win_evidences = [active_evidence[eid] for eid in winning.evidence_ids]

    # Temporal honor check: never project a later honor onto an earlier paper version
    if needs_honor and policy.forbid_retroactive_honor_projection:
        award_year = _extract_four_digit_year(item.awarded_at)
        if award_year is None:
            for ev in win_evidences:
                if ev.kind == "honor":
                    award_year = _extract_four_digit_year(
                        ev.metadata.get("awarded_at") or ev.metadata.get("awarded_year")
                    )
                    if award_year is not None:
                        break
        version_year = _resolve_version_year(
            item.version_id, versions_map, win_evidences
        )

        if policy.require_independent_honor_source and version_year is None and item.temporal_relation == "prior_or_concurrent":
            item.status = "abstained"
            item.reason = "missing_version_date_for_honor"
            return item
        if award_year is None and item.temporal_relation == "prior_or_concurrent":
            item.status = "rejected"
            item.reason = "missing_award_date_cannot_infer_contemporaneous_honor"
            item.review.append(
                VerificationRecord(
                    target_object_id=item.attribution_id,
                    layer="L5_publication",
                    check_name="honor_temporal_guard",
                    verdict="REJECT",
                    reason=item.reason,
                )
            )
            return item

        if (
            award_year is not None
            and version_year is not None
            and award_year > version_year
            and item.temporal_relation == "prior_or_concurrent"
        ):
            item.status = "rejected"
            item.reason = (
                f"retroactive_honor_projection_forbidden:award={award_year}>version={version_year}"
            )
            item.review.append(
                VerificationRecord(
                    target_object_id=item.attribution_id,
                    layer="L5_publication",
                    check_name="honor_temporal_guard",
                    verdict="REJECT",
                    reason=item.reason,
                )
            )
            return item

    item.status = "published"
    item.reason = f"supported_by_set_{winning.set_index}"
    item.review.append(
        VerificationRecord(
            target_object_id=item.attribution_id,
            layer="L5_publication",
            check_name="attribution_support_check",
            verdict="PASS",
            reason=item.reason,
            evidence_ids=list(winning.evidence_ids),
        )
    )
    return item


def derive_atomic_report_items(
    claims: Sequence[Claim],
    attributions: Sequence[PersonAttribution],
    edges_map: dict[str, CitationEdge],
) -> list[ReportItem]:
    """Derive 1-to-1 atomic `ReportItem`s directly from `Claim` and `PersonAttribution` (zero dual-text maintenance)."""
    items: list[ReportItem] = []
    for c in claims:
        if not c.support_sets:
            continue
        e_obj = edges_map.get(c.edge_id)
        items.append(
            ReportItem(
                item_id=f"item:{c.claim_id}",
                edge_id=c.edge_id,
                target_work_id=e_obj.target_work_id if e_obj else None,
                citing_work_id=e_obj.citing_work_id if e_obj else None,
                kind="claim_statement",
                text=c.text,
                claim_ids=[c.claim_id],
                evidence_ids=list(c.support_sets[0]),
                support_sets=c.support_sets,
            )
        )
    for a in attributions:
        if not a.text:
            continue
        e_obj = edges_map.get(a.edge_id or "") if a.edge_id else None
        items.append(
            ReportItem(
                item_id=f"item:{a.attribution_id}",
                edge_id=a.edge_id,
                target_work_id=e_obj.target_work_id if e_obj else None,
                citing_work_id=e_obj.citing_work_id if e_obj else None,
                kind="attribution_statement",
                text=a.text,
                attribution_ids=[a.attribution_id],
                evidence_ids=list(a.evidence_ids),
                support_sets=a.support_sets,
            )
        )
    return items


def _evaluate_report_item(
    report_item: ReportItem,
    published_claims: dict[str, Claim],
    published_attributions: dict[str, PersonAttribution],
    active_evidence: dict[str, Evidence],
    policy: PublicationPolicy,
) -> ReportItem:
    item = report_item.model_copy(deep=True)
    # Single-source text & winning-support-set synchronization:
    # Pick the first VALID DNF branch instead of blindly pinning support_sets[0],
    # so retracting branch 0 does not wrongly withdraw a ReportItem still supported by branch 1.
    def _pick_winning_branch(groups: Sequence[Sequence[str]]) -> list[str]:
        for idx_g, grp in enumerate(groups):
            diag = _validate_support_set_compatibility(idx_g, list(grp), active_evidence, policy)
            if diag.valid:
                return list(grp)
        return list(groups[0]) if groups else []

    if (
        item.kind == "claim_statement"
        and len(item.claim_ids) == 1
        and not item.attribution_ids
        and item.claim_ids[0] in published_claims
    ):
        src_c = published_claims[item.claim_ids[0]]
        item.text = src_c.text
        item.support_sets = [list(g) for g in src_c.support_sets]
        if src_c.support_sets:
            item.evidence_ids = _pick_winning_branch(src_c.support_sets)
    elif (
        item.kind == "attribution_statement"
        and len(item.attribution_ids) == 1
        and not item.claim_ids
        and item.attribution_ids[0] in published_attributions
    ):
        src_a = published_attributions[item.attribution_ids[0]]
        if src_a.text:
            item.text = src_a.text
        item.support_sets = [list(g) for g in src_a.support_sets]
        item.evidence_ids = (
            _pick_winning_branch(src_a.support_sets)
            if src_a.support_sets
            else list(src_a.evidence_ids)
        )

    missing_deps: list[str] = []

    for cid in item.claim_ids:
        if cid not in published_claims:
            missing_deps.append(f"unpublished_claim:{cid}")
    for aid in item.attribution_ids:
        if aid not in published_attributions:
            missing_deps.append(f"unpublished_attribution:{aid}")
    for eid in item.evidence_ids:
        _, errs = _check_single_evidence(eid, active_evidence, policy)
        missing_deps.extend(errs)

    if item.support_sets:
        set_diags = [
            _validate_support_set_compatibility(
                idx,
                group,
                active_evidence,
                policy,
            )
            for idx, group in enumerate(item.support_sets)
        ]
        if not any(d.valid for d in set_diags):
            missing_deps.extend(
                r for d in set_diags for r in d.failure_reasons
            )

    if (
        not item.claim_ids
        and not item.attribution_ids
        and not item.evidence_ids
        and not item.metric_ids
        and not item.support_sets
    ):
        missing_deps.append("unanchored_report_item")

    if missing_deps:
        item.status = "withdrawn"
        item.reason = "; ".join(missing_deps)
    else:
        item.status = "published"
        item.reason = "all_dependencies_published"
    return item


def evaluate(
    claims: Sequence[Claim],
    evidence: Sequence[Evidence],
    policy: PublicationPolicy | None = None,
    *,
    attributions: Sequence[PersonAttribution] = (),
    report_items: Sequence[ReportItem] = (),
    edges: Sequence[CitationEdge] = (),
    versions: Sequence[WorkVersion] = (),
    removed_evidence_ids: Iterable[str] = (),
) -> PublicationResult:
    """Deterministically adjudicate claims, person attributions, and report items offline."""
    active_policy = policy or PublicationPolicy()
    removed_set = set(removed_evidence_ids)
    was_removal_run = len(removed_set) > 0

    active_evidence: dict[str, Evidence] = {
        ev.evidence_id: ev
        for ev in evidence
        if ev.evidence_id not in removed_set
    }
    edges_map: dict[str, CitationEdge] = {e.edge_id: e for e in edges}
    versions_map: dict[str, WorkVersion] = {v.version_id: v for v in versions}
    gated_claims, gate_records = _apply_semantic_gate(claims, edges_map, active_evidence, active_policy)

    evaluated_claims: list[Claim] = []
    claim_winning_versions: dict[str, str | None] = {}
    for c in claims:
        ev_claim, win_ver = _evaluate_claim(
            gated_claims.get(c.claim_id, c),
            active_evidence,
            edges_map,
            active_policy,
            was_removal_run,
            gate_records=gate_records.get(c.claim_id, ()),
        )
        evaluated_claims.append(ev_claim)
        claim_winning_versions[ev_claim.claim_id] = win_ver

    evaluated_attributions: list[PersonAttribution] = [
        _evaluate_attribution(
            a, active_evidence, versions_map, active_policy, was_removal_run
        )
        for a in attributions
    ]

    published_claims_map = {
        c.claim_id: c for c in evaluated_claims if c.status == "published"
    }
    published_attrs_map = {
        a.attribution_id: a
        for a in evaluated_attributions
        if a.status == "published"
    }

    evaluated_report_items: list[ReportItem] = [
        _evaluate_report_item(
            ri,
            published_claims_map,
            published_attrs_map,
            active_evidence,
            active_policy,
        )
        for ri in report_items
    ]

    published_claim_ids = [c.claim_id for c in evaluated_claims if c.status == "published"]
    published_attr_ids = [
        a.attribution_id for a in evaluated_attributions if a.status == "published"
    ]
    published_item_ids = [
        r.item_id for r in evaluated_report_items if r.status == "published"
    ]
    all_published_ids = (
        published_claim_ids + published_attr_ids + published_item_ids
    )

    # Substantive positive citations ONLY derive from published Claims, NEVER PersonAttribution!
    substantive_positive_claim_ids: list[str] = []
    substantive_positive_citing_works: list[str] = []
    positive_citing_versions_by_work: dict[str, set[str]] = {}

    for c in evaluated_claims:
        if c.status != "published":
            continue
        has_explicit_target_praise = (
            c.sentiment == "positive"
            and (
                (
                    c.semantics is not None
                    and c.semantics.evaluation is not None
                    and c.semantics.evaluation.polarity == "positive"
                    and c.semantics.evaluation.target == "target_work"
                )
                or (c.semantics is None and bool(c.sentiment_target and c.sentiment_target.strip()))
            )
        )
        is_positive_substantive = (
            (
                c.action in POSITIVE_SUBSTANTIVE_ACTIONS
                and c.sentiment in {"positive", "descriptive", "neutral"}
                and not (c.action == "evaluate" and c.sentiment != "positive")
            )
            or has_explicit_target_praise
        )
        if is_positive_substantive:
            substantive_positive_claim_ids.append(c.claim_id)
            edge = edges_map.get(c.edge_id)
            citing_wid = edge.citing_work_id if edge else c.edge_id
            if citing_wid not in substantive_positive_citing_works:
                substantive_positive_citing_works.append(citing_wid)
            win_ver = claim_winning_versions.get(c.claim_id)
            if win_ver:
                positive_citing_versions_by_work.setdefault(
                    citing_wid, set()
                ).add(win_ver)

    # Notable scholar positive citing works require BOTH a published positive Claim AND
    # a published contemporaneously honored PersonAttribution on the SAME read version_id!
    honored_versions_by_edge: dict[str, set[str]] = {}
    honored_versions_global: set[str] = set()
    for a in evaluated_attributions:
        if (
            a.status == "published"
            and a.honor
            and a.honor.strip()
            and (
                not active_policy.forbid_retroactive_honor_projection
                or a.temporal_relation == "prior_or_concurrent"
            )
        ):
            honored_versions_global.add(a.version_id)
            if a.edge_id:
                honored_versions_by_edge.setdefault(a.edge_id, set()).add(
                    a.version_id
                )

    notable_positive_works: list[str] = []
    for c_id in substantive_positive_claim_ids:
        c = published_claims_map[c_id]
        edge = edges_map.get(c.edge_id)
        if (
            active_policy.exclude_self_citations_from_notable_positive
            and edge is not None
            and edge.overlap == "self_citation"
        ):
            continue
        citing_wid = edge.citing_work_id if edge else c.edge_id
        win_ver = claim_winning_versions.get(c_id)
        if win_ver is None:
            continue
        matched_honor = (
            win_ver in honored_versions_by_edge.get(c.edge_id, set())
            if c.edge_id in honored_versions_by_edge
            else win_ver in honored_versions_global
        )
        if matched_honor and citing_wid not in notable_positive_works:
            notable_positive_works.append(citing_wid)

    return PublicationResult(
        claims=evaluated_claims,
        attributions=evaluated_attributions,
        report_items=evaluated_report_items,
        active_evidence_ids=list(active_evidence.keys()),
        removed_evidence_ids=sorted(removed_set),
        published_claim_ids=published_claim_ids,
        published_attribution_ids=published_attr_ids,
        published_report_item_ids=published_item_ids,
        all_published_ids=all_published_ids,
        substantive_positive_claim_ids=substantive_positive_claim_ids,
        substantive_positive_citing_work_ids=substantive_positive_citing_works,
        notable_scholar_positive_citing_work_ids=notable_positive_works,
    )
