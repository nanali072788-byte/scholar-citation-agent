"""Deterministic coverage calculator, Jinja2 Chinese HTML report renderer, and atomic snapshot exporter.

Guarantees:
1. All per-paper factual statements in `report.html` are deterministically rendered via Jinja2
   (`autoescape=True`, zero hardcoded scholar/institution strings) from approved `ReportItem`,
   `Claim`, `PersonAttribution`, `Contribution`, and `coverage.json` metrics.
2. Optional LLM synthesis observations are validated by `validate_synthesis_observation`; any
   unanchored numbers/overclaims or gateway error falls back to deterministic summaries.
3. One citing paper citing two representative works is counted as 2 `CitationEdge`s and 1
   independent citing work (`independent_citing_works_total`).
4. Snapshot export writes to a staging directory first, assigns unified `[E01]` display IDs,
   validates foreign keys / snapshot_id / SHA-256 digests / HTML<->JSON consistency / secret
   hygiene, and atomically publishes `outputs/<study_id>/agent/<snapshot_id>/`.
"""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import html
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from typing import Any, Literal, Sequence

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import escape as markup_escape

from .contracts import (
    AgentEvent,
    CitationEdge,
    Claim,
    Contribution,
    Evidence,
    EvidenceBundleExport,
    PersonAttribution,
    ReportItem,
    StrictModel,
    StudyInputContract,
    Work,
    WorkVersion,
)
from .honors import DEFAULT_HONOR_REGISTRY, EdgeIdentityAuditSummary, HonorAuditRegistry
from .ledger import BudgetSnapshot
from .metrics import (
    CURRENT_METRICS_SCHEMA_VERSION,
    METRICS_SCHEMA_V1,
    MetricsSchemaVersion,
    StudyFactTable,
    build_study_fact_table,
    is_explicit_target_positive_evaluation,
)
from .publication import PublicationResult

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

_JINJA_ENV = Environment(
    loader=FileSystemLoader(str(TEMPLATES_DIR)),
    autoescape=select_autoescape(enabled_extensions=("html", "j2", "xml"), default=True),
    trim_blocks=True,
    lstrip_blocks=True,
)


class SnapshotValidationError(ValueError):
    """Raised when a snapshot directory fails snapshot contract validation."""


# ---------------------------------------------------------------------------
# 1. Deterministic Coverage Funnel & Independent Citing Work Accounting
# ---------------------------------------------------------------------------


def compute_coverage_summary(
    *,
    study_id: str,
    snapshot_id: str,
    selected_target_ids: Sequence[str],
    works_map: dict[str, Work],
    sampling_plans: dict[str, Any],
    upstream_index_totals: dict[str, int],
    edges: Sequence[CitationEdge],
    publication: PublicationResult,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
    versions: Sequence[WorkVersion] = (),
    evidences: Sequence[Evidence] = (),
    events: Sequence[AgentEvent] = (),
    fact_table: StudyFactTable | None = None,
    include_extended_metrics: bool = True,
    checked_catalogs_override: list[dict[str, Any]] | None = None,
    identity_audits_by_edge: dict[str, EdgeIdentityAuditSummary] | None = None,
    metrics_schema_version: MetricsSchemaVersion = CURRENT_METRICS_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Compute per-target and global coverage strictly from canonical `StudyFactTable`."""
    ft = fact_table or build_study_fact_table(
        study_id=study_id,
        snapshot_id=snapshot_id,
        selected_target_ids=selected_target_ids,
        works=works_map,
        versions=versions,
        edges=edges,
        evidences=evidences,
        publication=publication,
        events=events,
        metrics_schema_version=metrics_schema_version,
    )

    per_target: list[dict[str, Any]] = []
    global_initial_citing_ids: set[str] = set()
    global_supplement_citing_ids: set[str] = set()
    global_positive_citing_ids: set[str] = set()
    global_notable_positive_citing_ids: set[str] = set()

    for tid in selected_target_ids:
        t_work = works_map.get(tid)
        t_rows = ft.rows_for_target(tid)
        t_strat = ft.per_target_stratified[tid]
        s_plan = sampling_plans.get(tid)

        init_rows = [r for r in t_rows if r.work_identity.sample_group != "supplement"]
        supp_rows = [r for r in t_rows if r.work_identity.sample_group == "supplement"]
        global_initial_citing_ids.update(r.work_identity.citing_work_id for r in init_rows)
        global_supplement_citing_ids.update(r.work_identity.citing_work_id for r in supp_rows)

        ft_ok_works = {r.work_identity.citing_work_id for r in t_rows if r.access.readable_fulltext}
        adjudicable_works = {
            r.work_identity.citing_work_id for r in t_rows if r.publication_eligibility.has_published_claims
        }
        pos_works = {
            r.work_identity.citing_work_id for r in t_rows if r.publication_eligibility.is_substantive_positive
        }
        notable_pos_works = {
            r.work_identity.citing_work_id for r in t_rows if r.publication_eligibility.is_notable_scholar_positive
        }
        global_positive_citing_ids.update(pos_works)
        global_notable_positive_citing_ids.update(notable_pos_works)

        byline_authors_scanned = sum(
            len(works_map[cid].authors) for cid in ft_ok_works if cid in works_map
        )
        dev_disclosed_works = [
            r.work_identity.citing_work_id for r in t_rows if r.work_identity.dev_contact_disclosed
        ]

        target_entry: dict[str, Any] = {
            "target_work_id": tid,
            "target_title": t_work.title if t_work else tid,
            "funnel": {
                "upstream_index_total": upstream_index_totals.get(tid, 0),
                "recalled_candidates": (
                    s_plan.raw_recalled_count if s_plan else t_strat.deduplicated_citing_works
                ),
                "deduplicated_pool": (
                    s_plan.deduplicated_pool_count if s_plan else t_strat.deduplicated_citing_works
                ),
                "selected_initial": len(init_rows),
                "selected_supplement": len(supp_rows),
                "selected_total_denominator": t_strat.deduplicated_citing_works,
                "fulltext_accessible": t_strat.readable_fulltext_works,
                "parsed_readable": t_strat.readable_fulltext_works,
                "reference_bound": t_strat.reference_bound_works,
                "adjudicable_with_claims": len(adjudicable_works),
                "substantive_positive_citing_works": len(pos_works),
                "notable_scholar_positive_citing_works": len(notable_pos_works),
            },
            "supplement_decision": s_plan.supplement_reason if s_plan else "not_applicable",
            "strata_fallback_disclosure": s_plan.strata_fallback_disclosure if s_plan else None,
            "dev_contact_disclosed_citing_works": dev_disclosed_works,
            "access_and_failure_breakdown": dict(Counter(r.access.status for r in t_rows)),
            "review_status_breakdown": dict(Counter(r.unresolved_gaps.review_status for r in t_rows)),
            "chronology_breakdown": dict(Counter(r.chronology for r in t_rows)),
            "author_overlap_breakdown": dict(Counter(r.author_overlap for r in t_rows)),
            "identity_verification": {
                "readable_citing_works_checked_denominator": t_strat.readable_fulltext_works,
                "byline_author_slots_scanned_denominator": byline_authors_scanned,
                "edges_with_verified_notable_author": t_strat.verified_notable_coauthor_edges,
            },
        }
        if include_extended_metrics:
            target_entry["stratified_summary"] = t_strat.model_dump(mode="json")
            if s_plan is not None:
                if getattr(s_plan, "feature_hit_counts", None):
                    target_entry["candidate_feature_hit_counts"] = dict(s_plan.feature_hit_counts)
                if getattr(s_plan, "abstract_enrichment_audit", None):
                    target_entry["abstract_enrichment_audit"] = dict(s_plan.abstract_enrichment_audit)

            eff_audits: dict[str, EdgeIdentityAuditSummary] = dict(identity_audits_by_edge or {})
            for e_obj in edges:
                if (
                    e_obj.target_work_id == tid
                    and e_obj.edge_id not in eff_audits
                    and isinstance(e_obj.identity_audit, dict)
                ):
                    eff_audits[e_obj.edge_id] = EdgeIdentityAuditSummary.model_validate(e_obj.identity_audit)
            if eff_audits:
                t_audits = [eff_audits[r.edge_id] for r in t_rows if r.edge_id in eff_audits]
                if t_audits:
                    target_entry["identity_verification"].update(
                        {
                            "total_byline_author_slots": sum(a.total_byline_author_slots for a in t_audits),
                            "checked_non_target_author_slots": sum(a.checked_non_target_author_slots for a in t_audits),
                            "candidate_matched_count": sum(a.candidate_matched_count for a in t_audits),
                            "pdf_byline_located_count": sum(a.pdf_byline_located_count for a in t_audits),
                            "verified_identity_count": sum(a.verified_identity_count for a in t_audits),
                            "verified_honor_count": sum(a.verified_honor_count for a in t_audits),
                            "homonym_or_affiliation_ambiguities": [
                                amb for a in t_audits for amb in a.homonym_or_affiliation_ambiguities
                            ],
                            "verified_sources_and_dates": [
                                src for a in t_audits for src in a.verified_sources_and_dates
                            ],
                            "uncovered_scope_notes": list(
                                dict.fromkeys(note for a in t_audits for note in a.uncovered_scope_notes)
                            ),
                        }
                    )
        per_target.append(target_entry)

    all_rows = ft.rows
    g_strat = ft.global_stratified
    result: dict[str, Any] = {
        "study_id": study_id,
        "snapshot_id": snapshot_id,
        "metrics_schema_version": metrics_schema_version,
        "per_representative_work": per_target,
        "global_summary": {
            "representative_works_count": len(selected_target_ids),
            "total_citation_edges": g_strat.total_citation_edges,
            "independent_citing_works_total": g_strat.deduplicated_citing_works,
            "independent_initial_citing_works": len(global_initial_citing_ids),
            "independent_supplement_citing_works": len(global_supplement_citing_ids),
            "independent_fulltext_accessible_works": g_strat.readable_fulltext_works,
            "independent_substantive_positive_citing_works": len(global_positive_citing_ids),
            "independent_notable_scholar_positive_citing_works": len(global_notable_positive_citing_ids),
            "published_claims_total": len(publication.published_claim_ids),
            "published_attributions_total": len(publication.published_attribution_ids),
            "published_report_items_total": len(publication.published_report_item_ids),
            "edge_access_breakdown": dict(Counter(r.access.status for r in all_rows)),
            "edge_chronology_breakdown": dict(Counter(r.chronology for r in all_rows)),
            "edge_overlap_breakdown": dict(Counter(r.author_overlap for r in all_rows)),
        },
        "identity_catalog_audit": {
            "checked_catalogs": (
                checked_catalogs_override
                if checked_catalogs_override is not None
                else honor_registry.checked_catalogs
            ),
            "policy_note": "同名未核实机构不挂头衔；未命中名录绝不标注为‘不知名’；共同署名不自动代表个人背书。",
        },
    }
    if include_extended_metrics:
        contemp_attrs = [
            a
            for a in publication.attributions
            if a.status == "published" and a.honor and a.temporal_relation == "prior_or_concurrent"
        ]
        subseq_attrs = [
            a
            for a in publication.attributions
            if a.status == "published" and a.honor and a.temporal_relation != "prior_or_concurrent"
        ]
        result["stratified_fact_summary"] = g_strat.model_dump(mode="json")
        result["honor_temporal_summary"] = {
            "contemporaneous_attributions_total": len(contemp_attrs),
            "contemporaneous_unique_scholars": len({a.person_id for a in contemp_attrs}),
            "subsequent_or_undated_disclosures_total": len(subseq_attrs),
            "subsequent_or_undated_unique_scholars": len({a.person_id for a in subseq_attrs}),
        }
        result["event_breakdown"] = ft.event_breakdown.model_dump(mode="json")
    return result


# ---------------------------------------------------------------------------
# 2. Synthesis Observation Validator & Deterministic Fallback
# ---------------------------------------------------------------------------

_FORBIDDEN_OVERCLAIM_PHRASES = (
    "证明了全面优越",
    "所有后续研究都",
    "所有被引文献均与",
    "所有引用文献均与",
    "普遍公认无条件",
    "本人亲自推荐",
    "全部实验均采用",
)

_COUNT_EXPRESSION_RE = re.compile(
    r"(?:\d+|[一二两三四五六七八九十]+)\s*(?:篇|项|条|个)(?:文献|论文|样本|主张|记录|研究)"
)


def validate_synthesis_observation(
    synthesis_text: str,
    anchored_claims: Sequence[Claim],
) -> tuple[bool, str]:
    """Ensure an LLM-written synthesis sentence introduces no unanchored counts, Chinese numerals, or over-claims."""
    text = synthesis_text.strip()
    if not text or len(text) > 420:
        return False, "empty_or_excessive_length"
    if not anchored_claims:
        return False, "no_anchored_published_claims"
    if any(p in text for p in _FORBIDDEN_OVERCLAIM_PHRASES):
        return False, "contains_forbidden_unconditional_or_personal_endorsement_phrase"

    # Reject LLM-stated paper/claim counts (Arabic or Chinese numerals like "12篇" / "仅两篇") because exact counts
    # are rendered deterministically by the structured summary table and must never be paraphrased by an LLM.
    if _COUNT_EXPRESSION_RE.search(text):
        return False, "contains_llm_enumerated_count_phrase"

    allowed_numbers = {str(len(anchored_claims))}
    for c in anchored_claims:
        allowed_numbers.update(re.findall(r"\d+", c.text))
        allowed_numbers.update(re.findall(r"\d+", c.scope))
    found_numbers = set(re.findall(r"\d{2,}", text))
    novel_numbers = found_numbers - allowed_numbers
    if novel_numbers:
        return False, f"unanchored_numeric_facts:{sorted(novel_numbers)}"
    return True, "ok"


def build_deterministic_fallback_synthesis(
    target_work: Work,
    published_claims: Sequence[Claim],
) -> str:
    if not published_claims:
        return (
            f"在本次已核验可读全文的抽样范围内，《{target_work.title}》暂无通过 L4/L5 核验的实质采用或评价主张；"
            "其余记录因缺少可读全文、仅见背景或待补版本保持未决。"
        )
    action_cn = {
        "adopt": "采用",
        "extend": "扩展",
        "evaluate": "评价",
        "compare": "基线比较",
        "reuse_resource": "数据/权重/协议复用",
        "background": "背景提及",
        "critique": "局限讨论",
        "mention": "一般提及",
    }
    counts = Counter(action_cn.get(c.action, c.action) for c in published_claims)
    summary_parts = [f"{k} {v} 条" for k, v in counts.items()]
    return (
        f"仅就本次核验通过的样本而言，《{target_work.title}》共形成 {len(published_claims)} 条获准主张"
        f"（{'、'.join(summary_parts)}），各项结论均受对应实读版本与具体实验/综述语境限定。"
    )


# ---------------------------------------------------------------------------
# 3. Unified `[E01]` Display ID Assignment & Jinja2 HTML Renderer
# ---------------------------------------------------------------------------


def assign_snapshot_display_ids(evidences: Sequence[Evidence]) -> list[Evidence]:
    """Assign deterministic `[E01]`..`[En]` display IDs scoped to a single snapshot."""
    ordered = sorted(evidences, key=lambda e: e.evidence_id)
    out: list[Evidence] = []
    width = max(2, len(str(max(1, len(ordered)))))
    for idx, ev in enumerate(ordered, start=1):
        copy_ev = ev.model_copy(deep=True)
        copy_ev.display_id = f"[E{idx:0{width}d}]"
        out.append(copy_ev)
    return out


_BINARY_CTRL_CLEAN_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")


def _clean_ctrl(val: Any) -> str:
    return _BINARY_CTRL_CLEAN_RE.sub(" ", str(val or ""))


def _esc(val: Any) -> str:
    return html.escape(_clean_ctrl(val), quote=True)


class StudyReportView(StrictModel):
    """Immutable report view object decoupling data aggregation from pure HTML rendering."""

    study_id: str
    snapshot_id: str
    contract: StudyInputContract
    selection_plan: Any
    contributions: list[Contribution]
    coverage: dict[str, Any]
    works: list[Work]
    versions: list[WorkVersion]
    edges: list[CitationEdge]
    evidences: list[Evidence]
    publication: PublicationResult
    events: list[AgentEvent]
    fact_table: StudyFactTable
    ecosystem: dict[str, Any] | None = None
    effective_model_name: str | None = None
    effective_vision_model_name: str | None = None
    actual_model_usage: dict[str, Any] | None = None
    blind_set_isolation: dict[str, Any] | None = None


def classify_claim_tier(claim: Claim) -> Literal[1, 2, 3]:
    """Classify a published `Claim` into `.docx` Tiers 1, 2, or 3:
    - Tier 1 (`[E01, E02]`): direct method adoption (`adopt`), extension (`extend`),
      or standalone explicit positive evaluation of `target_work`.
    - Tier 2 (`[E03]`): dataset / weights / protocol / synthetic-data resource reuse (`reuse_resource`).
    - Tier 3 (`[E04, E05]`): filtered baseline comparisons, critiques/limitations, and background/mentions.
    """
    if claim.action == "reuse_resource":
        return 2
    if claim.action in {"adopt", "extend"}:
        return 1
    if is_explicit_target_positive_evaluation(claim):
        return 1
    return 3


def _claim_primary_evidence_ids(claim: Claim, ev_map: dict[str, Evidence]) -> list[str]:
    """Return claim-specific citing-side evidence IDs (avoiding shared target `work_contribution` IDs)."""
    all_eids = [eid for grp in claim.support_sets for eid in grp] + list(claim.limiting_evidence_ids)
    body_like = [
        eid
        for eid in all_eids
        if eid in ev_map and ev_map[eid].kind in {"body", "visual_region", "table", "caption", "footnote"}
    ]
    if body_like:
        return list(dict.fromkeys(body_like))
    citing_other = [
        eid
        for eid in all_eids
        if eid in ev_map and ev_map[eid].kind in {"reference_entry", "date", "byline"}
    ]
    if citing_other:
        return list(dict.fromkeys(citing_other[:1]))
    return [eid for eid in all_eids[:1] if eid in ev_map]


def _format_display_id_list(eids: Sequence[str], ev_map: dict[str, Evidence], *, limit: int = 8) -> str:
    disps: list[str] = []
    for eid in eids:
        ev = ev_map.get(eid)
        if ev and ev.display_id and ev.display_id not in disps:
            disps.append(ev.display_id.strip("[]"))
    if not disps:
        return ""
    shown = disps[:limit]
    suffix = " 等" if len(disps) > limit else ""
    return f" [{'、'.join(shown)}{suffix}]"


def validate_tiered_summary_citations(
    *,
    target_work_id: str,
    positive_clause: str,
    filtered_clause: str,
    tier12_display_ids: set[str],
    tier34_display_ids: set[str],
) -> None:
    """Assert 100% of `[E##]` in positive clauses belong to Tier 1/2 and filtered clauses to Tier 3/4."""
    badge_re = re.compile(r"E\d{2,4}")
    pos_cited = set(badge_re.findall(positive_clause))
    flt_cited = set(badge_re.findall(filtered_clause))

    bad_pos = sorted(b for b in pos_cited if f"[{b}]" not in tier12_display_ids)
    if bad_pos:
        raise SnapshotValidationError(
            f"Target {target_work_id} positive summary clause cited non-Tier-1/2 evidence IDs: {bad_pos}"
        )
    bad_flt = sorted(b for b in flt_cited if f"[{b}]" not in tier34_display_ids)
    if bad_flt:
        raise SnapshotValidationError(
            f"Target {target_work_id} filtered/unknown summary clause cited non-Tier-3/4 evidence IDs: {bad_flt}"
        )


def compute_target_tier_display_sets(
    target_work_id: str,
    ev_bundle: EvidenceBundleExport,
) -> tuple[set[str], set[str]]:
    """Compute `(tier12_display_ids, tier34_display_ids)` for a representative work from `EvidenceBundleExport`."""
    edges_for_t = {e.edge_id: e for e in ev_bundle.edges if e.target_work_id == target_work_id}
    ev_map = {e.evidence_id: e for e in ev_bundle.evidence}
    pub_claims = [
        c for c in ev_bundle.claims if c.status == "published" and c.edge_id in edges_for_t
    ]
    pub_attrs = [
        a
        for a in ev_bundle.attributions
        if a.status == "published" and a.edge_id in edges_for_t
    ]

    t12_eids: list[str] = []
    t34_eids: list[str] = []
    t12_edges: set[str] = set()
    claimed_edges: set[str] = set()

    for cl in pub_claims:
        claimed_edges.add(cl.edge_id)
        tier = classify_claim_tier(cl)
        prim = _claim_primary_evidence_ids(cl, ev_map)
        if tier in {1, 2}:
            t12_eids.extend(prim)
            t12_edges.add(cl.edge_id)
        else:
            t34_eids.extend(prim)

    for att in pub_attrs:
        if att.temporal_relation == "prior_or_concurrent" and att.edge_id in t12_edges:
            t12_eids.extend(att.evidence_ids)

    # Tier-4 edges (no published claims): any date/byline/metadata evidence on those edges belongs to Tier 4
    unclaimed_citing_wids = {
        e.citing_work_id for eid, e in edges_for_t.items() if eid not in claimed_edges
    }
    for ev in ev_bundle.evidence:
        if ev.work_id in unclaimed_citing_wids or any(
            eid in ev.evidence_id for eid in edges_for_t if eid not in claimed_edges
        ):
            t34_eids.append(ev.evidence_id)

    t12_disp = {ev_map[eid].display_id for eid in t12_eids if eid in ev_map and ev_map[eid].display_id}
    t34_disp = {ev_map[eid].display_id for eid in t34_eids if eid in ev_map and ev_map[eid].display_id}
    return t12_disp, t34_disp


def build_tiered_executive_summary(
    *,
    target_work_id: str,
    target_title: str,
    primary_contrib_kind: str,
    tier1_claims: Sequence[Claim],
    tier2_claims: Sequence[Claim],
    tier3_claims: Sequence[Claim],
    tier4_gap_count: int,
    tier4_eids: Sequence[str],
    contemp_attrs_on_tier1: Sequence[PersonAttribution],
    ev_map: dict[str, Evidence],
    tier12_disp: set[str],
    tier34_disp: set[str],
    tier4_inaccessible_count: int | None = None,
    tier4_unbound_count: int | None = None,
    tier4_readable_bound_abstained_count: int | None = None,
) -> tuple[str, str]:
    """Construct restrained `.docx`-style two-clause `[E##]` summary and verify strict tier attribution."""
    pos_parts: list[str] = []
    t12_edge_ids = {c.edge_id for c in [*tier1_claims, *tier2_claims]}
    if tier1_claims:
        adopt_c = [c for c in tier1_claims if c.action == "adopt"]
        extend_c = [c for c in tier1_claims if c.action == "extend"]
        praise_c = [c for c in tier1_claims if is_explicit_target_positive_evaluation(c)]
        t1_eids = [eid for c in tier1_claims for eid in _claim_primary_evidence_ids(c, ev_map)]
        t1_eids.extend(eid for a in contemp_attrs_on_tier1 for eid in a.evidence_ids)
        sub_bits: list[str] = []
        if adopt_c:
            sub_bits.append(f"方法/模块直接采用 {len(adopt_c)} 项")
        if extend_c:
            sub_bits.append(f"架构或组件扩展改进 {len(extend_c)} 项")
        if praise_c:
            sub_bits.append(f"针对目标工作的显式正面评价 {len(praise_c)} 项")
        if contemp_attrs_on_tier1:
            honors_str = "、".join(
                dict.fromkeys(f"{a.person_name}（{a.honor}）" for a in contemp_attrs_on_tier1 if a.honor)
            )
            sub_bits.append(f"含当期在任知名学者参著团队核实记录（{honors_str}，仅记署名参与）")
        pos_parts.append(
            f"在本次核查样本中，《{target_title}》检出实质正向学术影响证据（{'；'.join(sub_bits)}）"
            f"{_format_display_id_list(t1_eids, ev_map)}"
        )

    if tier2_claims:
        t2_eids = [eid for c in tier2_claims for eid in _claim_primary_evidence_ids(c, ev_map)]
        is_resource_paper = primary_contrib_kind in {"dataset", "benchmark", "weights", "protocol", "metric"}
        qual = (
            "直接复用了该代表作发布的核心数据/基准资源"
            if is_resource_paper
            else "复用了配套数据、生成样本、权重或评测协议（未见直接改动原核心方法架构）"
        )
        lead = "此外，" if pos_parts else f"在本次核查样本中，《{target_title}》"
        pos_parts.append(
            f"{lead}共有 {len(tier2_claims)} 项记录{qual}{_format_display_id_list(t2_eids, ev_map)}"
        )

    if not pos_parts:
        positive_clause = f"在本次实际核查的可读全文样本范围内，《{target_title}》暂未检出方法采用、架构扩展、显式正面评价或资源复用记录。"
    else:
        positive_clause = "；".join(pos_parts) + "。"

    flt_parts: list[str] = []
    if tier3_claims:
        t3_edge_ids = {c.edge_id for c in tier3_claims}
        t3_works = len(t3_edge_ids)
        t3_overlap = len(t3_edge_ids & t12_edge_ids)
        t3_only = t3_works - t3_overlap
        t3_eids = [eid for c in tier3_claims for eid in _claim_primary_evidence_ids(c, ev_map)]
        if t3_overlap > 0:
            flt_parts.append(
                f"过滤项方面，共有 {t3_works} 篇可读文献（{len(tier3_claims)} 条主张，其中 {t3_only} 篇仅含过滤项、{t3_overlap} 篇与上述正向影响论文重叠属于多角色引用）"
                f"涉及实验基线对比、局限性讨论或泛泛背景提及，已按规则未计入正向影响力主证据{_format_display_id_list(t3_eids, ev_map)}"
            )
        else:
            flt_parts.append(
                f"另有 {t3_works} 篇可读文献（{len(tier3_claims)} 条主张）仅属于实验基线对比、局限性讨论或泛泛背景提及，"
                f"已按规则过滤未计入正向影响力主证据{_format_display_id_list(t3_eids, ev_map)}"
            )
    if tier4_gap_count > 0:
        inacc = tier4_inaccessible_count or 0
        unbnd = tier4_unbound_count or 0
        abstn = tier4_readable_bound_abstained_count or 0
        breakdown_bits: list[str] = []
        if inacc > 0:
            breakdown_bits.append(f"{inacc} 篇缺少公开可读全文")
        if unbnd > 0:
            breakdown_bits.append(f"{unbnd} 篇全文可读但书目未绑定或冲突")
        if abstn > 0:
            breakdown_bits.append(f"{abstn} 篇全文可读且书目已绑定但正文未检出可核验目标引用或按规则弃权")
        if breakdown_bits:
            reason_phrase = "（" + "；".join(breakdown_bits) + "）"
        else:
            reason_phrase = "因缺少公开可读全文、书目未绑定或未检出可核验正文引用"
        flt_parts.append(
            f"{'另有' if flt_parts else '本次抽样中有'} {tier4_gap_count} 篇文献未能形成已发布用途判断{reason_phrase}，"
            f"均保留于抽样总分母但未纳入上述统计{_format_display_id_list(tier4_eids, ev_map)}"
        )
    filtered_clause = (
        ("；".join(flt_parts) + "。本次结论严格限定于实际核查材料与实读版本。")
        if flt_parts
        else "本次抽样文献均已完成核查，结论严格限定于实际核查材料与实读版本。"
    )

    validate_tiered_summary_citations(
        target_work_id=target_work_id,
        positive_clause=positive_clause,
        filtered_clause=filtered_clause,
        tier12_display_ids=tier12_disp,
        tier34_display_ids=tier34_disp,
    )
    return positive_clause, filtered_clause


def build_report_view(
    *,
    study_id: str,
    snapshot_id: str,
    contract: StudyInputContract,
    selection_plan: Any,
    contributions: Sequence[Contribution],
    coverage: dict[str, Any],
    works: Sequence[Work],
    versions: Sequence[WorkVersion],
    edges: Sequence[CitationEdge],
    evidences: Sequence[Evidence],
    publication: PublicationResult,
    events: Sequence[AgentEvent],
    fact_table: StudyFactTable | None = None,
    ecosystem: dict[str, Any] | None = None,
    effective_model_name: str | None = None,
    effective_vision_model_name: str | None = None,
    actual_model_usage: dict[str, Any] | None = None,
    blind_set_isolation: dict[str, Any] | None = None,
) -> StudyReportView:
    works_map = {w.work_id: w for w in works}
    ev_map = {e.evidence_id: e for e in evidences}
    ft = fact_table or build_study_fact_table(
        study_id=study_id,
        snapshot_id=snapshot_id,
        selected_target_ids=selection_plan.selected_work_ids,
        works=works_map,
        versions=versions,
        edges=edges,
        evidences=ev_map,
        publication=publication,
        events=events,
    )
    return StudyReportView(
        study_id=study_id,
        snapshot_id=snapshot_id,
        contract=contract,
        selection_plan=selection_plan,
        contributions=list(contributions),
        coverage=coverage,
        works=list(works),
        versions=list(versions),
        edges=list(edges),
        evidences=list(evidences),
        publication=publication,
        events=list(events),
        fact_table=ft,
        ecosystem=ecosystem,
        effective_model_name=effective_model_name,
        effective_vision_model_name=effective_vision_model_name,
        actual_model_usage=actual_model_usage,
        blind_set_isolation=blind_set_isolation,
    )


def _badge_dicts(eids: Sequence[str], ev_map: dict[str, Evidence]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for eid in eids:
        if eid in seen or eid not in ev_map:
            continue
        seen.add(eid)
        disp = ev_map[eid].display_id or eid
        out.append({"display_id": disp, "anchor": disp.strip("[]")})
    return out


def render_report_view_html(view: StudyReportView) -> str:
    """Pure Jinja2 HTML renderer taking an already-built `StudyReportView` (zero side effects)."""
    contract = view.contract
    works_map = {w.work_id: w for w in view.works}
    edges_map = {e.edge_id: e for e in view.edges}
    ev_map = {e.evidence_id: e for e in view.evidences}
    contribs_by_work: dict[str, list[Contribution]] = {}
    for c in view.contributions:
        contribs_by_work.setdefault(c.work_id, []).append(c)

    pub_claims = [c for c in view.publication.claims if c.status == "published"]
    pub_attrs = [a for a in view.publication.attributions if a.status == "published"]
    contemp_attrs_global = [
        a for a in pub_attrs if a.honor and a.temporal_relation == "prior_or_concurrent"
    ]
    subseq_attrs_global = [
        a for a in pub_attrs if a.honor and a.temporal_relation != "prior_or_concurrent"
    ]
    pub_items = [
        ri for ri in view.publication.report_items if ri.status in {"published", "fallback"}
    ]
    bundle_for_tiers = EvidenceBundleExport(
        study_id=view.study_id,
        snapshot_id=view.snapshot_id,
        works=view.works,
        versions=view.versions,
        edges=view.edges,
        evidence=view.evidences,
        claims=view.publication.claims,
        attributions=view.publication.attributions,
        report_items=view.publication.report_items,
    )
    cov_by_target = {
        entry["target_work_id"]: entry
        for entry in (view.coverage.get("per_representative_work") or [])
    }
    dirs_by_id = {d.direction_id: d for d in contract.representative_selection.directions}
    sel_by_wid = {
        ds.selected_work_id: ds
        for ds in getattr(view.selection_plan, "direction_selections", [])
        if ds.selected_work_id
    }

    rep_sections: list[dict[str, Any]] = []
    for tid in view.selection_plan.selected_work_ids:
        t_work = works_map.get(tid)
        sel_item = sel_by_wid.get(tid)
        dir_def = dirs_by_id.get(sel_item.direction_id) if sel_item else None
        t_cov = cov_by_target.get(tid) or {}
        t_funnel = t_cov.get("funnel") or {}

        t_claims_raw = [
            c
            for c in pub_claims
            if edges_map.get(c.edge_id) and edges_map[c.edge_id].target_work_id == tid
        ]
        synth_item = next(
            (
                ri
                for ri in pub_items
                if ri.kind == "synthesis_observation" and ri.target_work_id == tid
            ),
            None,
        )
        synth_text = (
            _clean_ctrl(synth_item.text)
            if synth_item is not None
            else build_deterministic_fallback_synthesis(
                t_work or Work(work_id=tid, title=tid, role="target"), t_claims_raw
            )
        )

        attrs_contemp_vm: list[dict[str, Any]] = []
        attrs_subseq_vm: list[dict[str, Any]] = []
        contemp_attrs_by_edge: dict[str, list[dict[str, Any]]] = {}
        contemp_attr_objs_by_edge: dict[str, list[PersonAttribution]] = {}
        for att in pub_attrs:
            edge = edges_map.get(att.edge_id or "") if att.edge_id else None
            if edge is None or edge.target_work_id != tid:
                continue
            cw = works_map.get(edge.citing_work_id)
            att_vm = {
                "citing_title": _clean_ctrl(cw.title if cw else edge.citing_work_id),
                "version_id": att.version_id,
                "person_name": _clean_ctrl(att.person_name or att.person_id),
                "role": att.role,
                "honor": _clean_ctrl(att.honor or "—"),
                "awarded_at": att.awarded_at,
                "temporal_relation": att.temporal_relation,
                "text": _clean_ctrl(att.text or ""),
                "badges": _badge_dicts(att.evidence_ids, ev_map),
            }
            if att.temporal_relation == "prior_or_concurrent":
                attrs_contemp_vm.append(att_vm)
                if att.edge_id and edge.overlap != "self_citation":
                    contemp_attrs_by_edge.setdefault(att.edge_id, []).append(att_vm)
                    contemp_attr_objs_by_edge.setdefault(att.edge_id, []).append(att)
            else:
                attrs_subseq_vm.append(att_vm)

        claims_vm: list[dict[str, Any]] = []
        tier1_vm: list[dict[str, Any]] = []
        tier2_vm: list[dict[str, Any]] = []
        tier3_vm: list[dict[str, Any]] = []
        t1_objs: list[Claim] = []
        t2_objs: list[Claim] = []
        t3_objs: list[Claim] = []

        for cl in t_claims_raw:
            edge = edges_map[cl.edge_id]
            cw = works_map.get(edge.citing_work_id)
            eids = [eid for grp in cl.support_sets for eid in grp] + list(cl.limiting_evidence_ids)
            prim_eids = _claim_primary_evidence_ids(cl, ev_map)
            sem_txt = ""
            if cl.semantics is not None:
                sem_txt = f"{cl.semantics.operation} / {cl.semantics.purpose} / mod={cl.semantics.modification}"
            tier_num = classify_claim_tier(cl)
            inline_honors = contemp_attrs_by_edge.get(cl.edge_id, []) if tier_num in {1, 2} else []
            vm_row = {
                "tier": tier_num,
                "citing_title": _clean_ctrl(cw.title if cw else edge.citing_work_id),
                "citing_year": cw.year if cw else None,
                "citing_work_id": edge.citing_work_id,
                "sample_group": edge.sample_group,
                "chronology": edge.chronology,
                "overlap": edge.overlap,
                "action": cl.action,
                "sentiment": cl.sentiment,
                "is_explicit_positive": is_explicit_target_positive_evaluation(cl),
                "semantics_summary": sem_txt,
                "text": _clean_ctrl(cl.text),
                "scope": _clean_ctrl(cl.scope),
                "primary_badges": _badge_dicts(prim_eids, ev_map),
                "badges": _badge_dicts(eids, ev_map),
                "inline_honors": inline_honors,
            }
            claims_vm.append(vm_row)
            if tier_num == 1:
                tier1_vm.append(vm_row)
                t1_objs.append(cl)
            elif tier_num == 2:
                tier2_vm.append(vm_row)
                t2_objs.append(cl)
            else:
                tier3_vm.append(vm_row)
                t3_objs.append(cl)

        gaps_vm: list[dict[str, Any]] = []
        tier4_eids: list[str] = []
        t4_inaccessible = 0
        t4_unbound = 0
        t4_readable_bound_abstained = 0
        for row in view.fact_table.rows_for_target(tid):
            if row.publication_eligibility.has_published_claims:
                continue
            if row.access.status != "ok":
                t4_inaccessible += 1
                gap_cat_zh = "缺少公开可读全文"
            elif row.binding != "bound":
                t4_unbound += 1
                gap_cat_zh = "全文可读但书目未绑定或冲突"
            else:
                t4_readable_bound_abstained += 1
                gap_cat_zh = "全文可读且书目已绑定（正文未见引用或按规则弃权）"
            row_eids = [
                ev.evidence_id
                for ev in view.evidences
                if ev.work_id == row.work_identity.citing_work_id or row.edge_id in ev.evidence_id
            ]
            tier4_eids.extend(row_eids)
            gaps_vm.append(
                {
                    "citing_title": _clean_ctrl(row.work_identity.citing_title),
                    "citing_year": row.work_identity.citing_year,
                    "citing_work_id": row.work_identity.citing_work_id,
                    "sample_group": row.work_identity.sample_group,
                    "access": row.access.status,
                    "binding": row.binding,
                    "review_status": row.unresolved_gaps.review_status,
                    "gap_category_zh": gap_cat_zh,
                    "badges": _badge_dicts(row_eids, ev_map),
                    "reason": _clean_ctrl(
                        "; ".join(row.unresolved_gaps.gap_reasons)
                        or row.unresolved_gaps.stop_reason
                        or row.access.status
                    ),
                }
            )

        t1_edges_set = {c.edge_id for c in t1_objs}
        t2_edges_set = {c.edge_id for c in t2_objs} - t1_edges_set
        t3_only_edges_set = {c.edge_id for c in t3_objs} - t1_edges_set - t2_edges_set
        t_exclusive_disp = {
            "tier1_primary_works": len(t1_edges_set),
            "tier2_only_works": len(t2_edges_set),
            "tier3_only_works": len(t3_only_edges_set),
            "tier4_inaccessible_works": t4_inaccessible,
            "tier4_unbound_works": t4_unbound,
            "tier4_readable_abstained_works": t4_readable_bound_abstained,
            "total_edges": len(view.fact_table.rows_for_target(tid)),
        }

        t_contribs = contribs_by_work.get(tid, [])
        prim_kind = t_contribs[0].kind if t_contribs else "method"
        t12_disp, t34_disp = compute_target_tier_display_sets(tid, bundle_for_tiers)
        t1_contemp_attrs = [
            a
            for eid in dict.fromkeys(c.edge_id for c in t1_objs)
            for a in contemp_attr_objs_by_edge.get(eid, [])
        ]
        pos_clause, flt_clause = build_tiered_executive_summary(
            target_work_id=tid,
            target_title=_clean_ctrl(t_work.title if t_work else tid),
            primary_contrib_kind=prim_kind,
            tier1_claims=t1_objs,
            tier2_claims=t2_objs,
            tier3_claims=t3_objs,
            tier4_gap_count=len(gaps_vm),
            tier4_eids=tier4_eids,
            contemp_attrs_on_tier1=t1_contemp_attrs,
            ev_map=ev_map,
            tier12_disp=t12_disp,
            tier34_disp=t34_disp,
            tier4_inaccessible_count=t4_inaccessible,
            tier4_unbound_count=t4_unbound,
            tier4_readable_bound_abstained_count=t4_readable_bound_abstained,
        )

        rep_sections.append(
            {
                "work_id": tid,
                "title": _clean_ctrl(t_work.title if t_work else tid),
                "year": t_work.year if t_work else None,
                "cited_by_count": (sel_item.selected_cited_by_count or 0) if sel_item else 0,
                "direction_name": _clean_ctrl(dir_def.name if dir_def else (sel_item.direction_id if sel_item else "")),
                "direction_basis": _clean_ctrl(dir_def.basis if dir_def else ""),
                "contributions": t_contribs,
                "funnel": {
                    "upstream_index_total": t_funnel.get("upstream_index_total", 0),
                    "selected_total_denominator": t_funnel.get("selected_total_denominator", 0),
                    "selected_initial": t_funnel.get("selected_initial", 0),
                    "selected_supplement": t_funnel.get("selected_supplement", 0),
                    "fulltext_accessible": t_funnel.get("fulltext_accessible", 0),
                    "reference_bound": t_funnel.get("reference_bound", 0),
                    "adjudicable_with_claims": t_funnel.get("adjudicable_with_claims", 0),
                },
                "tiered_positive_clause": pos_clause,
                "tiered_filtered_clause": flt_clause,
                "synthesis_text": synth_text,
                "claims": claims_vm,
                "tier1_claims": tier1_vm,
                "tier2_claims": tier2_vm,
                "tier3_claims": tier3_vm,
                "attributions": [*attrs_contemp_vm, *attrs_subseq_vm],
                "contemp_attributions": attrs_contemp_vm,
                "subseq_attributions": attrs_subseq_vm,
                "gaps": gaps_vm,
                "exclusive_disposition": t_exclusive_disp,
            }
        )

    evidence_rows: list[dict[str, Any]] = []
    for ev in view.evidences:
        disp = ev.display_id or ev.evidence_id
        loc = ev.locator
        if loc.kind == "pdf_char_range":
            loc_sum = f"p.{loc.page} [{loc.char_start}, {loc.char_end}) ({loc.normalizer_version or 'norm-v2'})"
        elif loc.kind == "pdf_visual_region":
            loc_sum = f"p.{loc.page} bbox={loc.bbox} dpi={loc.render_dpi or 150} region={(loc.region_sha256 or '')[:12]}"
        else:
            loc_sum = f"{loc.kind}: {_clean_ctrl(loc.note or loc.section or '')}"
        evidence_rows.append(
            {
                "display_id": disp,
                "anchor": disp.strip("[]"),
                "kind": ev.kind,
                "version_id": ev.version_id,
                "locator_summary": loc_sum,
                "content_sha_short": ev.content_sha256[:12] if ev.content_sha256 else "",
                "page_sha_short": loc.page_text_sha256[:12] if loc.page_text_sha256 else "",
                "quote": _clean_ctrl(ev.quote),
                "source_url": _clean_ctrl(ev.source_url or ""),
            }
        )

    usage_meta = view.actual_model_usage or {}
    reported_model = (
        str(usage_meta.get("primary_actual_model") or "").strip()
        or str(view.effective_model_name or "").strip()
        or contract.model.model_name
    )
    declared_model = contract.model.model_name
    l4_checked_cnt = sum(
        1 for c in pub_claims if any(r.layer == "L4_semantic" for r in c.review)
    )
    l4_coverage = {
        "checked": l4_checked_cnt,
        "total": len(pub_claims),
        "pct": round(100.0 * l4_checked_cnt / len(pub_claims), 1) if pub_claims else 0.0,
    }
    global_exclusive = {
        "tier1_primary_edges": sum(r["exclusive_disposition"]["tier1_primary_works"] for r in rep_sections),
        "tier2_only_edges": sum(r["exclusive_disposition"]["tier2_only_works"] for r in rep_sections),
        "tier3_only_edges": sum(r["exclusive_disposition"]["tier3_only_works"] for r in rep_sections),
        "tier4_inaccessible_edges": sum(r["exclusive_disposition"]["tier4_inaccessible_works"] for r in rep_sections),
        "tier4_unbound_edges": sum(r["exclusive_disposition"]["tier4_unbound_works"] for r in rep_sections),
        "tier4_readable_abstained_edges": sum(r["exclusive_disposition"]["tier4_readable_abstained_works"] for r in rep_sections),
        "total_edges": sum(r["exclusive_disposition"]["total_edges"] for r in rep_sections),
    }

    tpl = _JINJA_ENV.get_template("report.html.j2")
    return tpl.render(
        study_id=view.study_id,
        snapshot_id=view.snapshot_id,
        scholar_name=contract.disambiguation.primary_name,
        scholar_en=contract.scholar_seed.english_name,
        scholar_affiliation=contract.scholar_seed.affiliation,
        english_names=contract.disambiguation.english_names,
        candidate_author_ids=contract.disambiguation.candidate_author_ids,
        official_homepage=contract.disambiguation.official_homepage,
        known_institutions=contract.disambiguation.known_institutions,
        year_from=contract.scope.year_from,
        year_to=contract.scope.year_to,
        cutoff_date=contract.scope.citation_cutoff_date,
        model_name=reported_model,
        declared_model_name=declared_model,
        model_overridden=(reported_model != declared_model),
        actual_model_usage=usage_meta,
        l4_coverage=l4_coverage,
        global_exclusive=global_exclusive,
        global_summary=view.coverage.get("global_summary") or {},
        honor_temporal_summary=view.coverage.get("honor_temporal_summary") or {
            "contemporaneous_attributions_total": len(contemp_attrs_global),
            "contemporaneous_unique_scholars": len({a.person_id for a in contemp_attrs_global}),
            "subsequent_or_undated_disclosures_total": len(subseq_attrs_global),
            "subsequent_or_undated_unique_scholars": len({a.person_id for a in subseq_attrs_global}),
        },
        stratified=view.coverage.get("stratified_fact_summary"),
        event_breakdown=view.coverage.get("event_breakdown"),
        identity_policy_note=(view.coverage.get("identity_catalog_audit") or {}).get("policy_note", ""),
        rep_sections=rep_sections,
        evidence_rows=evidence_rows,
        ecosystem=view.ecosystem,
        blind_set_isolation=view.blind_set_isolation,
    )


def render_chinese_html_report(
    *,
    study_id: str,
    snapshot_id: str,
    contract: StudyInputContract,
    selection_plan: Any,
    contributions: Sequence[Contribution],
    coverage: dict[str, Any],
    works: Sequence[Work],
    versions: Sequence[WorkVersion],
    edges: Sequence[CitationEdge],
    evidences: Sequence[Evidence],
    publication: PublicationResult,
    events: Sequence[AgentEvent],
    fact_table: StudyFactTable | None = None,
    ecosystem: dict[str, Any] | None = None,
    effective_model_name: str | None = None,
    effective_vision_model_name: str | None = None,
    actual_model_usage: dict[str, Any] | None = None,
    blind_set_isolation: dict[str, Any] | None = None,
) -> str:
    view = build_report_view(
        study_id=study_id,
        snapshot_id=snapshot_id,
        contract=contract,
        selection_plan=selection_plan,
        contributions=contributions,
        coverage=coverage,
        works=works,
        versions=versions,
        edges=edges,
        evidences=evidences,
        publication=publication,
        events=events,
        fact_table=fact_table,
        ecosystem=ecosystem,
        effective_model_name=effective_model_name,
        effective_vision_model_name=effective_vision_model_name,
        actual_model_usage=actual_model_usage,
        blind_set_isolation=blind_set_isolation,
    )
    return render_report_view_html(view)


# ---------------------------------------------------------------------------
# 4. Atomic Snapshot Exporter & Snapshot Integrity Validator
# ---------------------------------------------------------------------------

REQUIRED_SNAPSHOT_FILES: tuple[str, ...] = (
    "input.json",
    "selection.json",
    "evidence.json",
    "events.json",
    "coverage.json",
    "report.html",
    "manifest.json",
)

_PRIVATE_PATH_RE = re.compile(
    r"(?:^|[\s\"'(=])(?:/Users/|/home/|/var/folders/|[A-Za-z]:\\\\Users\\\\)[^\s\"'<>]+"
)
_SECRET_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{12,}")


def collect_dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in (
        "pydantic",
        "openai",
        "httpx",
        "pypdf",
        "pymupdf",
        "pymupdf4llm",
        "rapidfuzz",
        "jinja2",
        "rank-bm25",
        "aiolimiter",
        "tenacity",
        "python-dotenv",
    ):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def check_html_and_json_consistency(
    *,
    ev_bundle: EvidenceBundleExport,
    coverage_obj: dict[str, Any],
    html_text: str,
) -> None:
    """Verify final HTML<->JSON reference, display-ID anchor, claim text, and summary consistency."""
    known_anchors: set[str] = set()
    for ev in ev_bundle.evidence:
        if not ev.display_id:
            raise SnapshotValidationError(f"Evidence {ev.evidence_id} missing display_id")
        anchor = ev.display_id.strip("[]")
        known_anchors.add(anchor)
        if f'id="ev-{anchor}"' not in html_text:
            raise SnapshotValidationError(
                f"Display ID {ev.display_id} missing from report.html evidence table"
            )

    for href_anchor in re.findall(r'href="#ev-([A-Za-z0-9_\-]+)"', html_text):
        if href_anchor not in known_anchors:
            raise SnapshotValidationError(
                f"Dangling HTML evidence badge link #ev-{href_anchor} not present in evidence.json"
            )

    pub_claims = [c for c in ev_bundle.claims if c.status == "published"]
    pub_attrs = [a for a in ev_bundle.attributions if a.status == "published"]
    for c in pub_claims:
        esc_stdlib = _esc(c.text)
        esc_jinja = str(markup_escape(_clean_ctrl(c.text)))
        if esc_stdlib not in html_text and esc_jinja not in html_text:
            raise SnapshotValidationError(
                f"Published claim {c.claim_id} text missing from report.html"
            )

    g_sum = coverage_obj.get("global_summary") or {}
    if g_sum.get("total_citation_edges") != len(ev_bundle.edges):
        raise SnapshotValidationError(
            f"coverage.json total_citation_edges ({g_sum.get('total_citation_edges')}) != len(evidence.edges) ({len(ev_bundle.edges)})"
        )
    if g_sum.get("published_claims_total") != len(pub_claims):
        raise SnapshotValidationError(
            f"coverage.json published_claims_total ({g_sum.get('published_claims_total')}) != published claims ({len(pub_claims)})"
        )
    if g_sum.get("published_attributions_total") != len(pub_attrs):
        raise SnapshotValidationError(
            f"coverage.json published_attributions_total ({g_sum.get('published_attributions_total')}) != published attributions ({len(pub_attrs)})"
        )

    # Reverse-validate `[E##]` tier attribution on 4-tier executive summaries whenever present
    summary_pattern = re.compile(
        r'<div[^>]*class="[^"]*tiered-summary[^"]*"[^>]*data-target-id="([^"]+)"[^>]*>.*?'
        r'<span class="summary-positive-clause">(.*?)</span>\s*'
        r'<span class="summary-filtered-clause">(.*?)</span>',
        re.DOTALL,
    )
    for m_sum in summary_pattern.finditer(html_text):
        tid_raw, pos_html, flt_html = m_sum.group(1), html.unescape(m_sum.group(2)), html.unescape(m_sum.group(3))
        t12_disp, t34_disp = compute_target_tier_display_sets(tid_raw, ev_bundle)
        validate_tiered_summary_citations(
            target_work_id=tid_raw,
            positive_clause=pos_html,
            filtered_clause=flt_html,
            tier12_display_ids=t12_disp,
            tier34_display_ids=t34_disp,
        )


def export_evidence_table_csv(
    dest_csv: Path,
    *,
    ev_bundle: EvidenceBundleExport,
) -> None:
    """Export UTF-8 BOM (`utf-8-sig`) evidence table CSV aligned with `.docx` 4-tier audit schema."""
    works_map = {w.work_id: w for w in ev_bundle.works}
    edges_by_citing: dict[str, list[CitationEdge]] = {}
    for e in ev_bundle.edges:
        edges_by_citing.setdefault(e.citing_work_id, []).append(e)

    ev_to_claims: dict[str, list[Claim]] = {}
    for cl in ev_bundle.claims:
        if cl.status != "published":
            continue
        for grp in cl.support_sets:
            for eid in grp:
                ev_to_claims.setdefault(eid, []).append(cl)
        for lid in cl.limiting_evidence_ids:
            ev_to_claims.setdefault(lid, []).append(cl)

    ev_to_attrs: dict[str, list[PersonAttribution]] = {}
    for att in ev_bundle.attributions:
        if att.status != "published":
            continue
        for eid in att.evidence_ids:
            ev_to_attrs.setdefault(eid, []).append(att)

    edges_map = {e.edge_id: e for e in ev_bundle.edges}
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "display_id",
            "evidence_id",
            "tier",
            "kind",
            "target_work_id",
            "target_title",
            "citing_work_id",
            "citing_title",
            "citing_year",
            "version_id",
            "claim_actions",
            "claim_sentiments",
            "notable_honors",
            "page",
            "char_start",
            "char_end",
            "normalizer_version",
            "content_sha256",
            "page_text_sha256",
            "source_url",
            "quote",
        ]
    )

    for ev in ev_bundle.evidence:
        linked_claims = ev_to_claims.get(ev.evidence_id, [])
        linked_attrs = ev_to_attrs.get(ev.evidence_id, [])
        edge: CitationEdge | None = None
        if linked_claims:
            edge = edges_map.get(linked_claims[0].edge_id)
        elif linked_attrs and linked_attrs[0].edge_id:
            edge = edges_map.get(linked_attrs[0].edge_id)
        elif ev.work_id and ev.work_id in edges_by_citing:
            edge = edges_by_citing[ev.work_id][0]

        if linked_claims:
            best_tier = min(classify_claim_tier(c) for c in linked_claims)
            tier_label = f"Tier_{best_tier}"
        elif ev.kind == "work_contribution":
            tier_label = "Target_Anchor"
        elif linked_attrs:
            tier_label = (
                "Notable_Contemporary"
                if any(a.temporal_relation == "prior_or_concurrent" for a in linked_attrs)
                else "Notable_Subsequent_Note"
            )
        else:
            tier_label = "Tier_4_or_Aux"

        t_wid = edge.target_work_id if edge else (ev.work_id if ev.kind == "work_contribution" else "")
        c_wid = edge.citing_work_id if edge else (ev.work_id if ev.kind != "work_contribution" else "")
        t_work = works_map.get(t_wid or "")
        c_work = works_map.get(c_wid or "")
        loc = ev.locator
        writer.writerow(
            [
                ev.display_id or "",
                ev.evidence_id,
                tier_label,
                ev.kind,
                t_wid or "",
                _clean_ctrl(t_work.title if t_work else ""),
                c_wid or "",
                _clean_ctrl(c_work.title if c_work else ""),
                c_work.year if (c_work and c_work.year) else "",
                ev.version_id or "",
                "|".join(dict.fromkeys(c.action for c in linked_claims)),
                "|".join(dict.fromkeys(c.sentiment for c in linked_claims)),
                "|".join(
                    dict.fromkeys(
                        f"{a.person_name}:{a.honor}({a.temporal_relation})"
                        for a in linked_attrs
                        if a.honor
                    )
                ),
                loc.page if loc.page is not None else "",
                loc.char_start if loc.char_start is not None else "",
                loc.char_end if loc.char_end is not None else "",
                loc.normalizer_version or "",
                ev.content_sha256 or "",
                loc.page_text_sha256 or "",
                _clean_ctrl(ev.source_url or ""),
                _clean_ctrl(ev.quote),
            ]
        )

    dest_csv.write_text(buf.getvalue(), encoding="utf-8-sig")


def _discover_headless_browser() -> str | None:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("microsoft-edge"),
        shutil.which("msedge"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return str(cand)
    return None


def try_export_headless_pdf(
    html_path: Path,
    pdf_path: Path,
    *,
    timeout_seconds: float = 25.0,
) -> bool:
    """Optionally render `report.html` -> `report.pdf` via local headless Chrome/Edge if available."""
    browser = _discover_headless_browser()
    if not browser or not html_path.is_file():
        return False
    try:
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-background-networking",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                html_path.resolve().as_uri(),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_seconds,
            check=False,
        )
        return pdf_path.is_file() and pdf_path.stat().st_size > 512 and pdf_path.read_bytes()[:5] == b"%PDF-"
    except Exception:
        return False


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_snapshot_directory(
    snapshot_dir: Path | str,
    *,
    forbidden_secrets: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate snapshot integrity: manifest hashes, snapshot_id consistency, and zero dangling IDs."""
    sdir = Path(snapshot_dir)
    for fname in REQUIRED_SNAPSHOT_FILES:
        if not (sdir / fname).is_file():
            raise SnapshotValidationError(f"Missing required snapshot file: {fname}")

    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    expected_study = manifest.get("study_id")
    expected_snap = manifest.get("snapshot_id")
    if not expected_study or not expected_snap:
        raise SnapshotValidationError("manifest.json missing study_id or snapshot_id")

    files_meta = manifest.get("files") or {}
    for fname in REQUIRED_SNAPSHOT_FILES:
        if fname == "manifest.json":
            continue
        if fname not in files_meta:
            raise SnapshotValidationError(f"manifest.json missing digest entry for {fname}")
        actual_sha = _file_sha256(sdir / fname)
        if actual_sha != files_meta[fname].get("sha256"):
            raise SnapshotValidationError(
                f"SHA-256 digest mismatch for {fname}: expected {files_meta[fname].get('sha256')}, got {actual_sha}"
            )

    loaded_json: dict[str, dict[str, Any]] = {}
    for fname in ("input.json", "selection.json", "evidence.json", "events.json", "coverage.json"):
        obj = json.loads((sdir / fname).read_text(encoding="utf-8"))
        if obj.get("study_id") != expected_study or obj.get("snapshot_id") != expected_snap:
            raise SnapshotValidationError(
                f"Mixed study_id/snapshot_id in {fname}: got ({obj.get('study_id')}, {obj.get('snapshot_id')}), "
                f"expected ({expected_study}, {expected_snap})"
            )
        loaded_json[fname] = obj

    ev_bundle = EvidenceBundleExport.model_validate(loaded_json["evidence.json"])
    work_ids = {w.work_id for w in ev_bundle.works}
    edge_ids = {e.edge_id for e in ev_bundle.edges}
    ev_ids = {ev.evidence_id for ev in ev_bundle.evidence}
    claim_ids = {c.claim_id for c in ev_bundle.claims}
    attr_ids = {a.attribution_id for a in ev_bundle.attributions}

    for e in ev_bundle.edges:
        if e.target_work_id not in work_ids or e.citing_work_id not in work_ids:
            raise SnapshotValidationError(
                f"Edge {e.edge_id} references unknown work_id ({e.target_work_id}, {e.citing_work_id})"
            )
    for c in ev_bundle.claims:
        if c.edge_id not in edge_ids:
            raise SnapshotValidationError(f"Claim {c.claim_id} references unknown edge_id {c.edge_id}")
        for group in c.support_sets:
            dangling = [eid for eid in group if eid not in ev_ids]
            if dangling:
                raise SnapshotValidationError(f"Claim {c.claim_id} has dangling evidence_ids: {dangling}")
        dangling_lim = [eid for eid in c.limiting_evidence_ids if eid not in ev_ids]
        if dangling_lim:
            raise SnapshotValidationError(f"Claim {c.claim_id} has dangling limiting_evidence_ids: {dangling_lim}")
    for a in ev_bundle.attributions:
        if a.edge_id and a.edge_id not in edge_ids:
            raise SnapshotValidationError(f"PersonAttribution {a.attribution_id} references unknown edge_id {a.edge_id}")
        dangling_a = [eid for eid in a.evidence_ids if eid not in ev_ids]
        if dangling_a:
            raise SnapshotValidationError(f"PersonAttribution {a.attribution_id} has dangling evidence_ids: {dangling_a}")
    for ri in ev_bundle.report_items:
        dangling_c = [cid for cid in ri.claim_ids if cid not in claim_ids]
        dangling_at = [aid for aid in ri.attribution_ids if aid not in attr_ids]
        dangling_ev = [eid for eid in ri.evidence_ids if eid not in ev_ids]
        if dangling_c or dangling_at or dangling_ev:
            raise SnapshotValidationError(
                f"ReportItem {ri.item_id} has dangling references: claims={dangling_c}, attrs={dangling_at}, evs={dangling_ev}"
            )
    for raw_c in loaded_json["selection.json"].get("contributions") or []:
        dangling_ce = [eid for eid in (raw_c.get("evidence_ids") or []) if eid not in ev_ids]
        if dangling_ce:
            raise SnapshotValidationError(
                f"Contribution {raw_c.get('contribution_id')} has dangling evidence_ids: {dangling_ce}"
            )

    actual_usage_meta = manifest.get("actual_model_usage")
    if isinstance(actual_usage_meta, dict) and actual_usage_meta.get("primary_actual_model"):
        if manifest.get("model_name") != actual_usage_meta.get("primary_actual_model"):
            raise SnapshotValidationError(
                f"manifest.model_name ({manifest.get('model_name')!r}) != actual executed model ({actual_usage_meta.get('primary_actual_model')!r})"
            )

    html_text = (sdir / "report.html").read_text(encoding="utf-8")
    check_html_and_json_consistency(
        ev_bundle=ev_bundle,
        coverage_obj=loaded_json["coverage.json"],
        html_text=html_text,
    )

    sidecar_meta = manifest.get("sidecar_files") or {}
    for sf_name, sf_info in sidecar_meta.items():
        sf_path = sdir / sf_name
        if not sf_path.is_file():
            raise SnapshotValidationError(f"Missing declared sidecar file: {sf_name}")
        actual_sha = _file_sha256(sf_path)
        if actual_sha != sf_info.get("sha256"):
            raise SnapshotValidationError(
                f"SHA-256 digest mismatch for sidecar {sf_name}: expected {sf_info.get('sha256')}, got {actual_sha}"
            )

    text_files_to_scan = list(REQUIRED_SNAPSHOT_FILES)
    for opt_text in ("evidence_table.csv", "ecosystem.json"):
        if (sdir / opt_text).is_file():
            text_files_to_scan.append(opt_text)

    for fname in text_files_to_scan:
        raw_bytes = (sdir / fname).read_bytes()
        bad_ctrl = sorted({b for b in raw_bytes if (b < 32 and b not in (9, 10, 13)) or b == 127})
        if bad_ctrl:
            raise SnapshotValidationError(
                f"Binary/control bytes {[hex(b) for b in bad_ctrl]} detected in {fname}"
            )
        raw_txt = raw_bytes.decode("utf-8-sig")
        if _SECRET_TOKEN_RE.search(raw_txt):
            raise SnapshotValidationError(f"Potential secret token pattern detected in {fname}")
        priv_match = _PRIVATE_PATH_RE.search(raw_txt)
        if priv_match:
            raise SnapshotValidationError(
                f"Private absolute filesystem path leaked into {fname}: {priv_match.group(0).strip()!r}"
            )
        for sec in forbidden_secrets:
            if sec and len(sec) >= 6 and sec in raw_txt:
                raise SnapshotValidationError(f"Configured secret leaked into {fname}")

    return manifest


def export_frozen_snapshot(
    *,
    output_root: Path | str,
    study_id: str,
    snapshot_id: str,
    git_commit: str,
    upstream_run_ids: Sequence[str],
    prompt_sha256: str,
    contract: StudyInputContract,
    selection_plan: Any,
    contributions: Sequence[Contribution],
    sampling_plans: dict[str, Any],
    upstream_index_totals: dict[str, int],
    works: Sequence[Work],
    versions: Sequence[WorkVersion],
    edges: Sequence[CitationEdge],
    evidences: Sequence[Evidence],
    publication: PublicationResult,
    events: Sequence[AgentEvent],
    budget_used: BudgetSnapshot,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
    forbidden_secrets: Sequence[str] = (),
    identity_audits_by_edge: dict[str, EdgeIdentityAuditSummary] | None = None,
    git_dirty: bool | None = None,
    agent_source_sha256: str | None = None,
    prompt_components_sha256: dict[str, str] | None = None,
    extra_manifest_meta: dict[str, Any] | None = None,
    ecosystem_data: dict[str, Any] | None = None,
    export_pdf: bool | None = None,
    effective_model_name: str | None = None,
    effective_vision_model_name: str | None = None,
    actual_model_usage: dict[str, Any] | None = None,
    blind_set_isolation: dict[str, Any] | None = None,
) -> Path:
    """Atomically stage, validate, and publish `outputs/<study_id>/agent/<snapshot_id>/`."""
    agent_dir = Path(output_root) / study_id / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    final_dir = agent_dir / snapshot_id
    staging_dir = agent_dir / f".staging_{snapshot_id}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)

    try:
        numbered_evidences = assign_snapshot_display_ids(evidences)
        works_map = {w.work_id: w for w in works}

        fact_table = build_study_fact_table(
            study_id=study_id,
            snapshot_id=snapshot_id,
            selected_target_ids=selection_plan.selected_work_ids,
            works=works_map,
            versions=versions,
            edges=edges,
            evidences=numbered_evidences,
            publication=publication,
            events=events,
        )
        coverage_obj = compute_coverage_summary(
            study_id=study_id,
            snapshot_id=snapshot_id,
            selected_target_ids=selection_plan.selected_work_ids,
            works_map=works_map,
            sampling_plans=sampling_plans,
            upstream_index_totals=upstream_index_totals,
            edges=edges,
            publication=publication,
            honor_registry=honor_registry,
            versions=versions,
            evidences=numbered_evidences,
            events=events,
            fact_table=fact_table,
            identity_audits_by_edge=identity_audits_by_edge,
        )

        input_obj = {
            "study_id": study_id,
            "snapshot_id": snapshot_id,
            "input_sha256": contract.contract_sha256(),
            "contract": contract.model_dump(mode="json"),
        }
        selection_obj = {
            "study_id": study_id,
            "snapshot_id": snapshot_id,
            "random_seed": contract.citation_sampling.random_seed,
            "selection_plan": selection_plan.model_dump(mode="json"),
            "contributions": [c.model_dump(mode="json") for c in contributions],
            "sampling_plans": {tid: sp.model_dump(mode="json") for tid, sp in sampling_plans.items()},
        }
        evidence_bundle = EvidenceBundleExport(
            study_id=study_id,
            snapshot_id=snapshot_id,
            works=list(works),
            versions=list(versions),
            edges=list(edges),
            evidence=numbered_evidences,
            claims=publication.claims,
            attributions=publication.attributions,
            report_items=publication.report_items,
        )
        events_obj = {
            "study_id": study_id,
            "snapshot_id": snapshot_id,
            "events": [e.model_dump(mode="json") for e in events],
        }
        html_str = render_chinese_html_report(
            study_id=study_id,
            snapshot_id=snapshot_id,
            contract=contract,
            selection_plan=selection_plan,
            contributions=contributions,
            coverage=coverage_obj,
            works=works,
            versions=versions,
            edges=edges,
            evidences=numbered_evidences,
            publication=publication,
            events=events,
            fact_table=fact_table,
            ecosystem=ecosystem_data,
            effective_model_name=effective_model_name,
            effective_vision_model_name=effective_vision_model_name,
            actual_model_usage=actual_model_usage,
            blind_set_isolation=blind_set_isolation,
        )

        def _write_json(fname: str, payload: Any) -> None:
            (staging_dir / fname).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        _write_json("input.json", input_obj)
        _write_json("selection.json", selection_obj)
        _write_json("evidence.json", evidence_bundle.model_dump(mode="json"))
        _write_json("events.json", events_obj)
        _write_json("coverage.json", coverage_obj)
        (staging_dir / "report.html").write_text(html_str, encoding="utf-8")

        # Sidecar exports (100% additive; B->C 7-file contract untouched)
        sidecar_digest: dict[str, dict[str, Any]] = {}
        csv_path = staging_dir / "evidence_table.csv"
        export_evidence_table_csv(csv_path, ev_bundle=evidence_bundle)
        sidecar_digest["evidence_table.csv"] = {
            "sha256": _file_sha256(csv_path),
            "size_bytes": csv_path.stat().st_size,
        }

        if ecosystem_data is not None:
            _write_json("ecosystem.json", ecosystem_data)
            eco_path = staging_dir / "ecosystem.json"
            sidecar_digest["ecosystem.json"] = {
                "sha256": _file_sha256(eco_path),
                "size_bytes": eco_path.stat().st_size,
            }

        should_try_pdf = (
            export_pdf
            if export_pdf is not None
            else (os.environ.get("AGENT_OFFLINE_ONLY") != "1")
        )
        if should_try_pdf:
            pdf_out = staging_dir / "report.pdf"
            if try_export_headless_pdf(staging_dir / "report.html", pdf_out):
                sidecar_digest["report.pdf"] = {
                    "sha256": _file_sha256(pdf_out),
                    "size_bytes": pdf_out.stat().st_size,
                }

        files_digest: dict[str, dict[str, Any]] = {}
        for fname in ("input.json", "selection.json", "evidence.json", "events.json", "coverage.json", "report.html"):
            fpath = staging_dir / fname
            files_digest[fname] = {
                "sha256": _file_sha256(fpath),
                "size_bytes": fpath.stat().st_size,
            }

        if agent_source_sha256 is not None:
            resolved_src_sha = agent_source_sha256
            src_file_count: int | None = None
        else:
            from .audit import compute_agent_source_sha256

            resolved_src_sha, src_files_map = compute_agent_source_sha256()
            src_file_count = len(src_files_map)

        unique_pdf_shas = sorted(
            {
                ev.content_sha256
                for ev in numbered_evidences
                if ev.content_sha256 and ev.locator.kind in {"pdf_char_range", "pdf_visual_region"}
            }
        )
        config_canonical = json.dumps(
            contract.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        config_sha = hashlib.sha256(config_canonical.encode("utf-8")).hexdigest()

        usage_dict = dict(actual_model_usage or {})
        reported_model_name = (
            str(usage_dict.get("primary_actual_model") or "").strip()
            or str(effective_model_name or "").strip()
            or contract.model.model_name
        )
        resolved_vision_model = (
            str(effective_vision_model_name or "").strip()
            or contract.model.vision_model_name
            or reported_model_name
        )
        manifest_obj: dict[str, Any] = {
            "study_id": study_id,
            "snapshot_id": snapshot_id,
            "architecture": "clean_tool_calling",
            "metrics_schema_version": CURRENT_METRICS_SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
            "git_commit": git_commit,
            "git_dirty": bool(git_dirty) if git_dirty is not None else True,
            "agent_source_sha256": resolved_src_sha,
            "agent_source_scope": {
                "rule": "sorted_posix(agent/*.py + agent/config/**/*.json + agent/templates/*.j2)",
                "excludes": ["agent/tests/**", "**/__pycache__/**", ".DS_Store", ".env*", "outputs/**", "data/**"],
                **({"included_file_count": src_file_count} if src_file_count is not None else {}),
            },
            "upstream_run_ids": list(upstream_run_ids),
            "input_sha256": contract.contract_sha256(),
            "config_sha256": config_sha,
            "config_summary": {
                "study_label": contract.study_label,
                "scholar_author_id": contract.scholar_seed.candidate_author_id,
                "year_range": [contract.scope.year_from, contract.scope.year_to],
                "citation_cutoff_date": contract.scope.citation_cutoff_date,
                "random_seed": contract.citation_sampling.random_seed,
                "initial_pairs_per_work": contract.citation_sampling.initial_pairs_per_work,
                "max_supplement_pairs_per_work": contract.citation_sampling.max_supplement_pairs_per_work,
                "budget": contract.budget.model_dump(mode="json"),
            },
            "prompt_sha256": prompt_sha256,
            **({"prompt_components_sha256": dict(prompt_components_sha256)} if prompt_components_sha256 else {}),
            "dependency_versions": collect_dependency_versions(),
            "model_name": reported_model_name,
            "declared_model_name": contract.model.model_name,
            "effective_model_name": effective_model_name or reported_model_name,
            "effective_vision_model_name": resolved_vision_model,
            "model_config_overridden": bool(reported_model_name != contract.model.model_name),
            **({"actual_model_usage": usage_dict} if usage_dict else {}),
            "model_invocation_params": {
                "provider": contract.model.provider,
                "model_name": reported_model_name,
                "declared_model_name": contract.model.model_name,
                "vision_model_name": resolved_vision_model,
                "temperature": contract.model.temperature,
                "timeout_seconds": contract.model.timeout_seconds,
                "thinking_by_role": dict(contract.model.thinking_by_role),
                "sdk_max_retries": 0,
            },
            "input_material_fingerprints": {
                "selected_target_work_ids": list(selection_plan.selected_work_ids),
                "total_edges": len(edges),
                "unique_evidence_pdf_sha256_count": len(unique_pdf_shas),
                "unique_evidence_pdf_sha256s": unique_pdf_shas,
            },
            "budget_used": budget_used.model_dump(mode="json"),
            **({"blind_set_isolation": dict(blind_set_isolation)} if blind_set_isolation is not None else {}),
            "files": files_digest,
            "sidecar_files": sidecar_digest,
        }
        if extra_manifest_meta:
            manifest_obj.update(extra_manifest_meta)
        _write_json("manifest.json", manifest_obj)

        validate_snapshot_directory(staging_dir, forbidden_secrets=forbidden_secrets)

        if final_dir.exists():
            shutil.rmtree(final_dir)
        staging_dir.replace(final_dir)
        return final_dir
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise
