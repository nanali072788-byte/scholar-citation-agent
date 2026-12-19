"""Unified per-edge fact model, stratified statistics, event accounting, and view projections (`agent/metrics`).

Single Source of Truth (T1):
1. `EdgeFactRow`: Canonical per-edge (`target_work_id <- citing_work_id`) fact projection combining
   work identity, version identity, access, binding, chronology, author overlap, multi-action /
   multi-location / multi-claim citation usage, sentiment, sentiment target, verified notable-scholar
   honors, publication eligibility, active/withdrawn evidence status, and unresolved gaps.
2. Strict semantic distinctions:
   - Deduplicated citing works (`independent_citing_works`) vs citation edges (`CitationEdge`).
   - Author overlap: `no_overlap_found` vs `self_citation` vs `coauthor_overlap` vs `unknown`.
   - Chronology: `strict_post_publication` vs `post_preprint_only` vs `undetermined` vs `invalid_order`.
   - Usage & sentiment:
     * Substantive usage (`adopt`, `extend`)
     * Resource reuse (`reuse_resource`)
     * Substantive usage or reuse (`adopt | extend | reuse_resource`)
     * Baseline comparison (`compare`)
     * Explicit positive evaluation (`action == "evaluate"` with `sentiment == "positive"`, tracked
       distinctly from objective adoption/reuse and from any claim carrying `sentiment == "positive"`)
     * Critique or limitation (`action == "critique"` or `sentiment in {"negative", "mixed"}` or
       explicit `limiting_evidence_ids`)
     * Background / mention only (`background`, `mention`)
   - Verified notable coauthor participation (`overlap != "self_citation"` + published `PersonAttribution`
     carrying a verified non-retroactive `honor`).
3. Zero circular dependency with `publication.py`: `publication.py` depends only on `schemas.py`;
   `metrics.py` consumes `PublicationResult` and feeds `report.py`, `selection.py`, and `run.py`.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Literal, Sequence

from pydantic import Field

from .publication import POSITIVE_SUBSTANTIVE_ACTIONS, PublicationResult
from .contracts import (
    AgentEvent,
    CitationEdge,
    CitationSemantics,
    Claim,
    ClaimActionKind,
    Evidence,
    PersonAttribution,
    SampleGroup,
    SentimentKind,
    StrictModel,
    Work,
    WorkVersion,
    infer_semantics_from_legacy_fields,
)

SUBSTANTIVE_USAGE_ACTIONS: frozenset[str] = frozenset({"adopt", "extend"})
RESOURCE_REUSE_ACTIONS: frozenset[str] = frozenset({"reuse_resource"})
SUBSTANTIVE_USAGE_OR_REUSE_ACTIONS: frozenset[str] = frozenset(
    {"adopt", "extend", "reuse_resource"}
)
BASELINE_COMPARISON_ACTIONS: frozenset[str] = frozenset({"compare"})
BACKGROUND_OR_MENTION_ACTIONS: frozenset[str] = frozenset({"background", "mention"})

METRICS_SCHEMA_V1 = "metrics_v1_legacy_action_only"
CURRENT_METRICS_SCHEMA_VERSION = "metrics_v2_unified_tier12"
MetricsSchemaVersion = Literal[
    "metrics_v1_legacy_action_only",
    "metrics_v2_unified_tier12",
]

MODEL_EXPLORATION_ACTION_NAMES: frozenset[str] = frozenset(
    {
        "search_paper",
        "read_pages",
        "inspect_visual_region",
        "inspect_outline",
        "search_document",
        "read_passages",
        "inspect_reference",
        "request_version",
        "verify_person",
    }
)

EventCategory = Literal[
    "model_exploration_actions",
    "model_submissions",
    "model_semantic_reviews",
    "rule_actions",
    "external_material_fetches",
    "failures_and_stops",
]


# ---------------------------------------------------------------------------
# 1. Structured Sub-Models of `EdgeFactRow`
# ---------------------------------------------------------------------------


class WorkIdentityFact(StrictModel):
    edge_id: str
    target_work_id: str
    target_title: str
    citing_work_id: str
    citing_title: str
    citing_year: int | None = None
    citing_authors: list[str] = Field(default_factory=list)
    sample_group: SampleGroup = "remainder_random"
    dev_contact_disclosed: bool = False
    blind_test_eligible: bool = True
    dev_contact_note: str | None = None


class VersionIdentityFact(StrictModel):
    registered_version_ids: list[str] = Field(default_factory=list)
    active_version_id: str | None = None
    version_label: str | None = None
    publication_stage: Literal["published", "preprint", "unknown"] = "unknown"
    date_from: str | None = None
    date_to: str | None = None
    date_basis: str = "unknown"
    source_url: str | None = None
    snapshot_ref: str | None = None


class AccessFact(StrictModel):
    status: str = "missing"
    readable_fulltext: bool = False


class ClaimLocationFact(StrictModel):
    claim_id: str
    action: ClaimActionKind
    sentiment: SentimentKind
    sentiment_target: str | None = None
    scope: str = "cited_context"
    contribution_id: str | None = None
    version_id: str | None = None
    pages: list[int] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)
    sentence_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    limiting_evidence_ids: list[str] = Field(default_factory=list)
    semantics: CitationSemantics | None = None
    semantics_source: Literal["authoritative_model", "legacy_compat_inferred"] = (
        "authoritative_model"
    )


class VerifiedHonorFact(StrictModel):
    attribution_id: str
    person_id: str
    person_name: str
    honor: str
    role: str = "author"
    version_id: str
    awarded_at: str | None = None
    temporal_relation: str = "unknown_award_date"
    affiliation_in_version: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class PublicationEligibilityFact(StrictModel):
    eligible_for_substantive_claim: bool = False
    has_published_claims: bool = False
    is_substantive_positive: bool = False
    is_notable_scholar_positive: bool = False
    candidate_claims_total: int = 0
    published_claims_count: int = 0
    withdrawn_or_rejected_claims_count: int = 0
    published_attributions_count: int = 0
    withdrawn_or_rejected_attributions_count: int = 0


class EvidenceStatusFact(StrictModel):
    active_body_evidence_ids: list[str] = Field(default_factory=list)
    active_reference_evidence_ids: list[str] = Field(default_factory=list)
    active_byline_evidence_ids: list[str] = Field(default_factory=list)
    active_honor_evidence_ids: list[str] = Field(default_factory=list)
    active_limiting_evidence_ids: list[str] = Field(default_factory=list)
    inactive_or_missing_evidence_ids: list[str] = Field(default_factory=list)
    has_complete_substantive_support: bool = False


class UnresolvedGapFact(StrictModel):
    review_status: str = "pending"
    stop_reason: str | None = None
    has_unresolved_conflict: bool = False
    gap_reasons: list[str] = Field(default_factory=list)


class EdgeFactRow(StrictModel):
    """Unified per-edge fact projection (`target_work_id <- citing_work_id`).

    Supports multiple claims, multiple citation actions, and multiple document locations on a
    single citing work without collapsing them into a single coarse label.
    """

    edge_id: str
    work_identity: WorkIdentityFact
    version_identity: VersionIdentityFact
    access: AccessFact
    binding: Literal[
        "bound",
        "ambiguous",
        "suffix_excluded",
        "unbound",
        "unverified",
    ] = "unverified"
    chronology: Literal[
        "strict_post_publication",
        "post_preprint_only",
        "undetermined",
        "invalid_order",
    ] = "undetermined"
    author_overlap: Literal[
        "self_citation",
        "coauthor_overlap",
        "no_overlap_found",
        "unknown",
    ] = "unknown"

    # Multi-claim / multi-purpose / multi-location representation
    published_claim_ids: list[str] = Field(default_factory=list)
    claim_locations: list[ClaimLocationFact] = Field(default_factory=list)
    citation_actions: list[ClaimActionKind] = Field(default_factory=list)
    sentiments: list[SentimentKind] = Field(default_factory=list)
    sentiment_targets: list[str] = Field(default_factory=list)

    # Orthogonal semantic capability indicators (derived strictly from published claims)
    has_substantive_usage: bool = False
    substantive_usage_claim_ids: list[str] = Field(default_factory=list)
    has_resource_reuse: bool = False
    resource_reuse_claim_ids: list[str] = Field(default_factory=list)
    has_substantive_usage_or_reuse: bool = False
    has_baseline_comparison: bool = False
    baseline_comparison_claim_ids: list[str] = Field(default_factory=list)
    has_explicit_positive_evaluation: bool = False
    explicit_positive_evaluation_claim_ids: list[str] = Field(default_factory=list)
    has_critique_or_limitation: bool = False
    critique_or_limitation_claim_ids: list[str] = Field(default_factory=list)
    is_background_or_mention_only: bool = False

    # Verified authorship & notable honors (independent of content claims)
    published_attribution_ids: list[str] = Field(default_factory=list)
    verified_honors: list[VerifiedHonorFact] = Field(default_factory=list)
    subsequent_honors: list[VerifiedHonorFact] = Field(default_factory=list)
    has_verified_honor: bool = False
    has_subsequent_honor_disclosure: bool = False
    has_verified_notable_coauthor: bool = False

    publication_eligibility: PublicationEligibilityFact
    evidence_status: EvidenceStatusFact
    unresolved_gaps: UnresolvedGapFact


# ---------------------------------------------------------------------------
# 2. Event Accounting & Study-Level Fact Table
# ---------------------------------------------------------------------------


class EventBreakdownSummary(StrictModel):
    total_events: int = 0
    model_exploration_actions: int = 0
    model_submissions: int = 0
    model_semantic_reviews: int = 0
    rule_actions: int = 0
    external_material_fetches: int = 0
    failures_and_stops: int = 0
    terminal_stop_events: int = 0
    by_action: dict[str, int] = Field(default_factory=dict)


class StratifiedFactCounts(StrictModel):
    """Orthogonal stratified counts distinguishing edges vs deduplicated citing works."""

    total_citation_edges: int = 0
    deduplicated_citing_works: int = 0
    readable_fulltext_edges: int = 0
    readable_fulltext_works: int = 0
    reference_bound_edges: int = 0
    reference_bound_works: int = 0

    # Chronology x Overlap cross-stratification
    strict_post_publication_edges: int = 0
    post_preprint_only_edges: int = 0
    undetermined_chronology_edges: int = 0
    invalid_order_edges: int = 0

    no_overlap_found_edges: int = 0
    self_citation_edges: int = 0
    coauthor_overlap_edges: int = 0
    unknown_overlap_edges: int = 0

    strict_post_pub_and_no_overlap_edges: int = 0
    strict_post_pub_and_no_overlap_works: int = 0
    post_preprint_only_and_no_overlap_edges: int = 0

    # Distinct citation usages (deduplicated citing works & edges)
    substantive_usage_edges: int = 0
    substantive_usage_works: int = 0
    resource_reuse_edges: int = 0
    resource_reuse_works: int = 0
    substantive_usage_or_reuse_edges: int = 0
    substantive_usage_or_reuse_works: int = 0
    strict_post_pub_substantive_usage_or_reuse_works: int = 0
    strict_post_pub_substantive_usage_or_reuse_with_verified_honor_works: int = 0

    baseline_comparison_edges: int = 0
    baseline_comparison_works: int = 0
    explicit_positive_evaluation_edges: int = 0
    explicit_positive_evaluation_works: int = 0
    critique_or_limitation_edges: int = 0
    critique_or_limitation_works: int = 0
    background_or_mention_only_edges: int = 0
    background_or_mention_only_works: int = 0

    # Notable coauthor participation (`overlap != "self_citation"` and contemporaneous `prior_or_concurrent`)
    verified_notable_coauthor_edges: int = 0
    verified_notable_coauthor_works: int = 0
    notable_coauthor_with_substantive_positive_works: int = 0
    subsequent_honor_disclosure_edges: int = 0
    subsequent_honor_disclosure_works: int = 0


class SupplementDiagnosticInput(StrictModel):
    """Fact-derived diagnostic summary for 1-round supplement eligibility on a target work."""

    target_work_id: str
    initial_edges_total: int = 0
    readable_fulltext_count: int = 0
    attributable_published_edges_count: int = 0
    substantive_finding_edges_count: int = 0
    substantive_usage_or_reuse_edges_count: int | None = None
    critique_or_negative_edges_count: int = 0
    background_or_mention_only_edges_count: int = 0
    unresolved_conflict_edges_count: int = 0


class StudyFactTable(StrictModel):
    study_id: str
    snapshot_id: str
    rows: list[EdgeFactRow] = Field(default_factory=list)
    per_target_stratified: dict[str, StratifiedFactCounts] = Field(
        default_factory=dict
    )
    global_stratified: StratifiedFactCounts = Field(
        default_factory=StratifiedFactCounts
    )
    event_breakdown: EventBreakdownSummary = Field(
        default_factory=EventBreakdownSummary
    )

    def row_by_edge_id(self) -> dict[str, EdgeFactRow]:
        return {r.edge_id: r for r in self.rows}

    def rows_for_target(self, target_work_id: str) -> list[EdgeFactRow]:
        return [
            r
            for r in self.rows
            if r.work_identity.target_work_id == target_work_id
        ]


# ---------------------------------------------------------------------------
# 3. Pure Fact-Building & Classification Functions
# ---------------------------------------------------------------------------


def _ordered_unique(items: Sequence[Any]) -> list[Any]:
    return list(dict.fromkeys(items))


def is_legacy_substantive_positive_claim(
    claim: Claim,
    *,
    metrics_schema_version: MetricsSchemaVersion = CURRENT_METRICS_SCHEMA_VERSION,
) -> bool:
    """Substantive-positive predicate supporting both `v1` (legacy action-only) and `v2` (unified Tier 1/2)."""
    if claim.status != "published":
        return False
    if (
        claim.action in POSITIVE_SUBSTANTIVE_ACTIONS
        and claim.sentiment in {"positive", "descriptive", "neutral"}
        and not (claim.action == "evaluate" and claim.sentiment != "positive")
    ):
        return True
    if metrics_schema_version == METRICS_SCHEMA_V1:
        return False
    return is_explicit_target_positive_evaluation(claim)


def is_explicit_target_positive_evaluation(claim: Claim) -> bool:
    """True iff a published claim carries explicit positive evaluation directed at `target_work`."""
    if claim.status != "published" or claim.sentiment != "positive":
        return False
    if claim.semantics is not None:
        ev = claim.semantics.evaluation
        return ev is not None and ev.polarity == "positive" and ev.target == "target_work"
    return bool(claim.sentiment_target and claim.sentiment_target.strip()) or claim.action == "evaluate"


def classify_agent_event(ev: AgentEvent) -> EventCategory:
    """Classify an `AgentEvent` into one of the 6 mutually exclusive audit categories."""
    act = (ev.action or "").strip().lower()
    if ev.source == "model":
        if act in MODEL_EXPLORATION_ACTION_NAMES:
            return "model_exploration_actions"
        if (
            act.startswith("l4_falsification")
            or act.startswith("semantic_review")
            or act.startswith("report_synthesis")
            or act.startswith("verify_synthesis")
        ):
            return "model_semantic_reviews"
        if (
            act in {"submit", "abstain", "submit_findings"}
            or act.startswith("submit")
            or act.startswith("abstain")
        ):
            return "model_submissions"
        return "model_exploration_actions"

    # Rule / human / acquisition / halt events
    if (
        act.startswith("acquire_")
        or act.startswith("fetch_")
        or act.startswith("download_")
        or act.startswith("enrich_")
        or act.startswith("external_query")
    ):
        return "external_material_fetches"

    if (
        act.startswith("halt_")
        or act.startswith("fail_")
        or act.startswith("error_")
        or act.startswith("abort_")
        or act in {"budget_exhausted", "gateway_failure"}
    ):
        return "failures_and_stops"

    return "rule_actions"


def summarize_agent_events(events: Sequence[AgentEvent]) -> EventBreakdownSummary:
    """Summarize `events.json` into the 6 distinct operational categories."""
    counts: Counter[str] = Counter()
    by_action: Counter[str] = Counter()
    terminal_stops = 0
    for ev in events:
        cat = classify_agent_event(ev)
        counts[cat] += 1
        by_action[f"{ev.source}:{ev.action}"] += 1
        if ev.stop_reason:
            terminal_stops += 1

    return EventBreakdownSummary(
        total_events=len(events),
        model_exploration_actions=counts["model_exploration_actions"],
        model_submissions=counts["model_submissions"],
        model_semantic_reviews=counts["model_semantic_reviews"],
        rule_actions=counts["rule_actions"],
        external_material_fetches=counts["external_material_fetches"],
        failures_and_stops=counts["failures_and_stops"],
        terminal_stop_events=terminal_stops,
        by_action=dict(by_action),
    )


def _resolve_active_citing_version(
    edge: CitationEdge,
    versions_map: dict[str, WorkVersion],
    edge_claims: Sequence[Claim],
    edge_attrs: Sequence[PersonAttribution],
    ev_map: dict[str, Evidence],
) -> WorkVersion | None:
    # Prefer version referenced by published claims' citing evidence
    for cl in edge_claims:
        if cl.status != "published":
            continue
        for group in cl.support_sets:
            for eid in group:
                ev = ev_map.get(eid)
                if (
                    ev
                    and ev.work_id == edge.citing_work_id
                    and ev.version_id
                    and ev.version_id in versions_map
                ):
                    return versions_map[ev.version_id]
    for att in edge_attrs:
        if att.status == "published" and att.version_id in versions_map:
            return versions_map[att.version_id]
    for vid in reversed(edge.version_ids):
        if vid in versions_map:
            return versions_map[vid]
    return None


def build_edge_fact_row(
    edge: CitationEdge,
    *,
    works_map: dict[str, Work],
    versions_map: dict[str, WorkVersion],
    ev_map: dict[str, Evidence],
    active_evidence_ids: set[str],
    edge_claims: Sequence[Claim],
    edge_attributions: Sequence[PersonAttribution],
    metrics_schema_version: MetricsSchemaVersion = CURRENT_METRICS_SCHEMA_VERSION,
) -> EdgeFactRow:
    """Build a single canonical `EdgeFactRow` from `CitationEdge` and evaluated `PublicationResult`."""
    t_work = works_map.get(edge.target_work_id)
    c_work = works_map.get(edge.citing_work_id)

    work_ident = WorkIdentityFact(
        edge_id=edge.edge_id,
        target_work_id=edge.target_work_id,
        target_title=t_work.title if t_work else edge.target_work_id,
        citing_work_id=edge.citing_work_id,
        citing_title=c_work.title if c_work else edge.citing_work_id,
        citing_year=c_work.year if c_work else None,
        citing_authors=list(c_work.authors) if c_work else [],
        sample_group=edge.sample_group,
        dev_contact_disclosed=edge.dev_contact_disclosed,
        blind_test_eligible=edge.blind_test_eligible,
        dev_contact_note=edge.dev_contact_note,
    )

    active_ver = _resolve_active_citing_version(
        edge, versions_map, edge_claims, edge_attributions, ev_map
    )
    ver_ident = VersionIdentityFact(
        registered_version_ids=list(edge.version_ids),
        active_version_id=active_ver.version_id if active_ver else (
            edge.version_ids[-1] if edge.version_ids else None
        ),
        version_label=active_ver.version_label if active_ver else None,
        publication_stage=active_ver.publication_stage if active_ver else "unknown",
        date_from=active_ver.date_range.date_from if active_ver else None,
        date_to=active_ver.date_range.date_to if active_ver else None,
        date_basis=active_ver.date_range.date_basis if active_ver else "unknown",
        source_url=active_ver.source_url if active_ver else None,
        snapshot_ref=active_ver.snapshot_ref if active_ver else None,
    )

    access_fact = AccessFact(
        status=edge.access,
        readable_fulltext=(edge.access == "ok"),
    )

    pub_claims = [c for c in edge_claims if c.status == "published"]
    non_pub_claims = [c for c in edge_claims if c.status != "published"]
    pub_attrs = [a for a in edge_attributions if a.status == "published"]
    non_pub_attrs = [a for a in edge_attributions if a.status != "published"]

    # Collect active & inactive evidence IDs referenced on this edge
    active_body: list[str] = []
    active_ref: list[str] = []
    active_byline: list[str] = []
    active_honor: list[str] = []
    active_lim: list[str] = []
    inactive_eids: list[str] = []

    referenced_eids: list[str] = []
    for cl in edge_claims:
        for group in cl.support_sets:
            referenced_eids.extend(group)
        referenced_eids.extend(cl.limiting_evidence_ids)
    for att in edge_attributions:
        for group in att.support_sets:
            referenced_eids.extend(group)
        referenced_eids.extend(att.evidence_ids)

    for eid in _ordered_unique(referenced_eids):
        ev = ev_map.get(eid)
        is_active = (
            ev is not None
            and eid in active_evidence_ids
            and ev.verified
            and not ev.excluded_reason
            and not ev.excerpt_only
        )
        if not is_active:
            inactive_eids.append(eid)
            continue
        assert ev is not None
        if ev.kind in {"body", "caption"}:
            active_body.append(eid)
        elif ev.kind == "reference_entry":
            active_ref.append(eid)
        elif ev.kind == "byline":
            active_byline.append(eid)
        elif ev.kind == "honor":
            active_honor.append(eid)

    claim_locations: list[ClaimLocationFact] = []
    usage_cids: list[str] = []
    reuse_cids: list[str] = []
    compare_cids: list[str] = []
    pos_eval_cids: list[str] = []
    critique_cids: list[str] = []

    for cl in pub_claims:
        chosen_support: list[str] = []
        for group in cl.support_sets:
            if group and all(eid in active_evidence_ids for eid in group):
                chosen_support = list(group)
                break
        if not chosen_support and cl.support_sets:
            chosen_support = list(cl.support_sets[0])

        pages: list[int] = []
        sections: list[str] = []
        sids: list[str] = []
        c_ver_id: str | None = None
        for eid in chosen_support:
            ev = ev_map.get(eid)
            if ev is None:
                continue
            if ev.work_id == edge.citing_work_id and ev.version_id and c_ver_id is None:
                c_ver_id = ev.version_id
            if ev.kind in {"body", "caption"}:
                if ev.locator.page is not None:
                    pages.append(ev.locator.page)
                if ev.locator.section:
                    sections.append(ev.locator.section)
                sids.extend(ev.locator.sentence_ids)

        act_lim = [eid for eid in cl.limiting_evidence_ids if eid in active_evidence_ids]
        active_lim.extend(act_lim)

        sem_src: Literal["authoritative_model", "legacy_compat_inferred"] = (
            "authoritative_model" if cl.semantics is not None else "legacy_compat_inferred"
        )
        resolved_semantics = cl.semantics or infer_semantics_from_legacy_fields(
            action=cl.action,
            object_text=cl.object,
            scope=cl.scope,
            sentiment=cl.sentiment,
            sentiment_target=cl.sentiment_target,
            evidence_ids=chosen_support,
            limiting_evidence_ids=act_lim,
        )
        claim_locations.append(
            ClaimLocationFact(
                claim_id=cl.claim_id,
                action=cl.action,
                sentiment=cl.sentiment,
                sentiment_target=cl.sentiment_target,
                scope=cl.scope,
                contribution_id=cl.contribution_id,
                version_id=c_ver_id,
                pages=_ordered_unique(pages),
                sections=_ordered_unique(sections),
                sentence_ids=_ordered_unique(sids),
                evidence_ids=chosen_support,
                limiting_evidence_ids=act_lim,
                semantics=resolved_semantics,
                semantics_source=sem_src,
            )
        )

        if cl.action in SUBSTANTIVE_USAGE_ACTIONS:
            usage_cids.append(cl.claim_id)
        if cl.action in RESOURCE_REUSE_ACTIONS:
            reuse_cids.append(cl.claim_id)
        if cl.action in BASELINE_COMPARISON_ACTIONS:
            compare_cids.append(cl.claim_id)
        if is_explicit_target_positive_evaluation(cl):
            pos_eval_cids.append(cl.claim_id)
        if (
            cl.action == "critique"
            or cl.sentiment in {"negative", "mixed"}
            or bool(act_lim)
        ):
            critique_cids.append(cl.claim_id)

    actions_present: list[ClaimActionKind] = _ordered_unique(
        [c.action for c in pub_claims]
    )
    sentiments_present: list[SentimentKind] = _ordered_unique(
        [c.sentiment for c in pub_claims]
    )
    targets_present: list[str] = _ordered_unique(
        [c.sentiment_target for c in pub_claims if c.sentiment_target]
    )

    is_bg_only = bool(pub_claims) and all(
        c.action in BACKGROUND_OR_MENTION_ACTIONS for c in pub_claims
    )

    verified_honors: list[VerifiedHonorFact] = []
    subsequent_honors: list[VerifiedHonorFact] = []
    for att in pub_attrs:
        if att.honor:
            h_fact = VerifiedHonorFact(
                attribution_id=att.attribution_id,
                person_id=att.person_id,
                person_name=att.person_name or att.person_id,
                honor=att.honor,
                role=att.role,
                version_id=att.version_id,
                awarded_at=att.awarded_at,
                temporal_relation=att.temporal_relation,
                affiliation_in_version=att.affiliation_in_version,
                evidence_ids=[
                    eid for eid in att.evidence_ids if eid in active_evidence_ids
                ]
                or list(att.evidence_ids),
            )
            if att.temporal_relation == "prior_or_concurrent":
                verified_honors.append(h_fact)
            else:
                subsequent_honors.append(h_fact)

    has_ver_honor = len(verified_honors) > 0
    has_sub_honor = len(subsequent_honors) > 0
    has_notable_coauthor = has_ver_honor and edge.overlap != "self_citation"

    is_sub_pos = any(
        is_legacy_substantive_positive_claim(c, metrics_schema_version=metrics_schema_version)
        for c in pub_claims
    )
    is_notable_sub_pos = is_sub_pos and has_notable_coauthor

    elig = PublicationEligibilityFact(
        eligible_for_substantive_claim=(
            edge.access == "ok"
            and edge.binding == "bound"
            and edge.chronology != "invalid_order"
        ),
        has_published_claims=bool(pub_claims),
        is_substantive_positive=is_sub_pos,
        is_notable_scholar_positive=is_notable_sub_pos,
        candidate_claims_total=len(edge_claims),
        published_claims_count=len(pub_claims),
        withdrawn_or_rejected_claims_count=len(non_pub_claims),
        published_attributions_count=len(pub_attrs),
        withdrawn_or_rejected_attributions_count=len(non_pub_attrs),
    )

    ev_status = EvidenceStatusFact(
        active_body_evidence_ids=_ordered_unique(active_body),
        active_reference_evidence_ids=_ordered_unique(active_ref),
        active_byline_evidence_ids=_ordered_unique(active_byline),
        active_honor_evidence_ids=_ordered_unique(active_honor),
        active_limiting_evidence_ids=_ordered_unique(active_lim),
        inactive_or_missing_evidence_ids=_ordered_unique(inactive_eids),
        has_complete_substantive_support=bool(active_body and active_ref),
    )

    gap_reasons: list[str] = []
    if edge.stop_reason and not pub_claims:
        gap_reasons.append(edge.stop_reason)
    for cl in non_pub_claims:
        if cl.reason:
            gap_reasons.append(f"{cl.claim_id}:{cl.status}:{cl.reason}")
    has_conflict = any(c.unresolved_conflict for c in edge_claims)

    gaps = UnresolvedGapFact(
        review_status=edge.review_status,
        stop_reason=edge.stop_reason,
        has_unresolved_conflict=has_conflict,
        gap_reasons=_ordered_unique(gap_reasons),
    )

    return EdgeFactRow(
        edge_id=edge.edge_id,
        work_identity=work_ident,
        version_identity=ver_ident,
        access=access_fact,
        binding=edge.binding,
        chronology=edge.chronology,
        author_overlap=edge.overlap,
        published_claim_ids=[c.claim_id for c in pub_claims],
        claim_locations=claim_locations,
        citation_actions=actions_present,
        sentiments=sentiments_present,
        sentiment_targets=targets_present,
        has_substantive_usage=bool(usage_cids),
        substantive_usage_claim_ids=usage_cids,
        has_resource_reuse=bool(reuse_cids),
        resource_reuse_claim_ids=reuse_cids,
        has_substantive_usage_or_reuse=bool(usage_cids or reuse_cids),
        has_baseline_comparison=bool(compare_cids),
        baseline_comparison_claim_ids=compare_cids,
        has_explicit_positive_evaluation=bool(pos_eval_cids),
        explicit_positive_evaluation_claim_ids=pos_eval_cids,
        has_critique_or_limitation=bool(critique_cids),
        critique_or_limitation_claim_ids=critique_cids,
        is_background_or_mention_only=is_bg_only,
        published_attribution_ids=[a.attribution_id for a in pub_attrs],
        verified_honors=verified_honors,
        subsequent_honors=subsequent_honors,
        has_verified_honor=has_ver_honor,
        has_subsequent_honor_disclosure=has_sub_honor,
        has_verified_notable_coauthor=has_notable_coauthor,
        publication_eligibility=elig,
        evidence_status=ev_status,
        unresolved_gaps=gaps,
    )


def summarize_fact_rows(rows: Sequence[EdgeFactRow]) -> StratifiedFactCounts:
    """Single-pass aggregation of `EdgeFactRow`s into edge-level and deduplicated citing-work counts."""
    ec: Counter[str] = Counter()
    ws: dict[str, set[str]] = {}

    def _add(key: str, wid: str) -> None:
        ec[key] += 1
        ws.setdefault(key, set()).add(wid)

    all_works: set[str] = set()
    for r in rows:
        wid = r.work_identity.citing_work_id
        all_works.add(wid)
        if r.access.readable_fulltext:
            _add("readable", wid)
        if r.binding == "bound":
            _add("bound", wid)
        ec[f"chrono:{r.chronology}"] += 1
        ec[f"overlap:{r.author_overlap}"] += 1
        if r.author_overlap == "no_overlap_found":
            if r.chronology == "strict_post_publication":
                _add("strict_no_overlap", wid)
            elif r.chronology == "post_preprint_only":
                ec["preprint_no_overlap"] += 1
        if r.has_substantive_usage:
            _add("sub_usage", wid)
        if r.has_resource_reuse:
            _add("res_reuse", wid)
        if r.has_substantive_usage_or_reuse:
            _add("sub_or_reuse", wid)
            if r.chronology == "strict_post_publication":
                _add("strict_sub_reuse", wid)
                if r.has_verified_notable_coauthor:
                    _add("strict_sub_reuse_honor", wid)
        if r.has_baseline_comparison:
            _add("baseline", wid)
        if r.has_explicit_positive_evaluation:
            _add("pos_eval", wid)
        if r.has_critique_or_limitation:
            _add("critique", wid)
        if r.is_background_or_mention_only:
            _add("bg_only", wid)
        if r.has_verified_notable_coauthor:
            _add("notable", wid)
        if r.has_subsequent_honor_disclosure and r.author_overlap != "self_citation":
            _add("subsequent_honor", wid)
        if r.publication_eligibility.is_notable_scholar_positive:
            _add("notable_pos", wid)

    return StratifiedFactCounts(
        total_citation_edges=len(rows),
        deduplicated_citing_works=len(all_works),
        readable_fulltext_edges=ec["readable"],
        readable_fulltext_works=len(ws.get("readable", ())),
        reference_bound_edges=ec["bound"],
        reference_bound_works=len(ws.get("bound", ())),
        strict_post_publication_edges=ec["chrono:strict_post_publication"],
        post_preprint_only_edges=ec["chrono:post_preprint_only"],
        undetermined_chronology_edges=ec["chrono:undetermined"],
        invalid_order_edges=ec["chrono:invalid_order"],
        no_overlap_found_edges=ec["overlap:no_overlap_found"],
        self_citation_edges=ec["overlap:self_citation"],
        coauthor_overlap_edges=ec["overlap:coauthor_overlap"],
        unknown_overlap_edges=ec["overlap:unknown"],
        strict_post_pub_and_no_overlap_edges=ec["strict_no_overlap"],
        strict_post_pub_and_no_overlap_works=len(ws.get("strict_no_overlap", ())),
        post_preprint_only_and_no_overlap_edges=ec["preprint_no_overlap"],
        substantive_usage_edges=ec["sub_usage"],
        substantive_usage_works=len(ws.get("sub_usage", ())),
        resource_reuse_edges=ec["res_reuse"],
        resource_reuse_works=len(ws.get("res_reuse", ())),
        substantive_usage_or_reuse_edges=ec["sub_or_reuse"],
        substantive_usage_or_reuse_works=len(ws.get("sub_or_reuse", ())),
        strict_post_pub_substantive_usage_or_reuse_works=len(ws.get("strict_sub_reuse", ())),
        strict_post_pub_substantive_usage_or_reuse_with_verified_honor_works=len(ws.get("strict_sub_reuse_honor", ())),
        baseline_comparison_edges=ec["baseline"],
        baseline_comparison_works=len(ws.get("baseline", ())),
        explicit_positive_evaluation_edges=ec["pos_eval"],
        explicit_positive_evaluation_works=len(ws.get("pos_eval", ())),
        critique_or_limitation_edges=ec["critique"],
        critique_or_limitation_works=len(ws.get("critique", ())),
        background_or_mention_only_edges=ec["bg_only"],
        background_or_mention_only_works=len(ws.get("bg_only", ())),
        verified_notable_coauthor_edges=ec["notable"],
        verified_notable_coauthor_works=len(ws.get("notable", ())),
        notable_coauthor_with_substantive_positive_works=len(ws.get("notable_pos", ())),
        subsequent_honor_disclosure_edges=ec["subsequent_honor"],
        subsequent_honor_disclosure_works=len(ws.get("subsequent_honor", ())),
    )


def compute_supplement_diagnostic(
    target_work_id: str,
    initial_rows: Sequence[EdgeFactRow],
) -> SupplementDiagnosticInput:
    """Derive 1-round supplement diagnostic counts strictly from `EdgeFactRow`s.

    Note: Substantive critiques / negative or limiting findings count as valid substantive
    findings (`substantive_finding_edges_count`) so the system never oversamples merely to chase
    positive praise.
    """
    t_rows = [
        r for r in initial_rows if r.work_identity.target_work_id == target_work_id
    ]
    substantive_cnt = sum(
        1
        for r in t_rows
        if (
            r.has_substantive_usage_or_reuse
            or r.has_baseline_comparison
            or r.has_explicit_positive_evaluation
            or r.has_critique_or_limitation
        )
    )
    return SupplementDiagnosticInput(
        target_work_id=target_work_id,
        initial_edges_total=len(t_rows),
        readable_fulltext_count=sum(
            1 for r in t_rows if r.access.readable_fulltext
        ),
        attributable_published_edges_count=sum(
            1
            for r in t_rows
            if r.publication_eligibility.has_published_claims
        ),
        substantive_finding_edges_count=substantive_cnt,
        substantive_usage_or_reuse_edges_count=sum(
            1 for r in t_rows if r.has_substantive_usage_or_reuse
        ),
        critique_or_negative_edges_count=sum(
            1 for r in t_rows if r.has_critique_or_limitation
        ),
        background_or_mention_only_edges_count=sum(
            1 for r in t_rows if r.is_background_or_mention_only
        ),
        unresolved_conflict_edges_count=sum(
            1 for r in t_rows if r.unresolved_gaps.has_unresolved_conflict
        ),
    )


def build_study_fact_table(
    *,
    study_id: str,
    snapshot_id: str,
    selected_target_ids: Sequence[str],
    works: Sequence[Work] | dict[str, Work],
    versions: Sequence[WorkVersion] | dict[str, WorkVersion] = (),
    edges: Sequence[CitationEdge],
    evidences: Sequence[Evidence] | dict[str, Evidence] = (),
    publication: PublicationResult,
    events: Sequence[AgentEvent] = (),
    metrics_schema_version: MetricsSchemaVersion = CURRENT_METRICS_SCHEMA_VERSION,
) -> StudyFactTable:
    """Construct the canonical `StudyFactTable` driving coverage, supplement, and HTML views."""
    works_map = (
        dict(works)
        if isinstance(works, dict)
        else {w.work_id: w for w in works}
    )
    versions_map = (
        dict(versions)
        if isinstance(versions, dict)
        else {v.version_id: v for v in versions}
    )
    ev_map = (
        dict(evidences)
        if isinstance(evidences, dict)
        else {ev.evidence_id: ev for ev in evidences}
    )
    active_eids = (
        set(publication.active_evidence_ids)
        if publication.active_evidence_ids
        else {
            eid
            for eid, ev in ev_map.items()
            if ev.verified and not ev.excluded_reason and not ev.excerpt_only
        }
    )

    claims_by_edge: dict[str, list[Claim]] = {}
    for cl in publication.claims:
        claims_by_edge.setdefault(cl.edge_id, []).append(cl)

    attrs_by_edge: dict[str, list[PersonAttribution]] = {}
    for att in publication.attributions:
        if att.edge_id:
            attrs_by_edge.setdefault(att.edge_id, []).append(att)

    rows: list[EdgeFactRow] = [
        build_edge_fact_row(
            edge,
            works_map=works_map,
            versions_map=versions_map,
            ev_map=ev_map,
            active_evidence_ids=active_eids,
            edge_claims=claims_by_edge.get(edge.edge_id, []),
            edge_attributions=attrs_by_edge.get(edge.edge_id, []),
            metrics_schema_version=metrics_schema_version,
        )
        for edge in edges
    ]

    per_target_strat: dict[str, StratifiedFactCounts] = {}
    for tid in selected_target_ids:
        t_rows = [r for r in rows if r.work_identity.target_work_id == tid]
        per_target_strat[tid] = summarize_fact_rows(t_rows)

    return StudyFactTable(
        study_id=study_id,
        snapshot_id=snapshot_id,
        rows=rows,
        per_target_stratified=per_target_strat,
        global_stratified=summarize_fact_rows(rows),
        event_breakdown=summarize_agent_events(events),
    )
