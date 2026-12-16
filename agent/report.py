"""Deterministic coverage calculator, Chinese HTML report renderer, and atomic snapshot exporter.

Guarantees:
1. All per-paper factual statements in `report.html` are deterministically rendered from approved
   `ReportItem`, `Claim`, `PersonAttribution`, `Contribution`, and `coverage.json` metrics.
2. LLM synthesis observations (when optional synthesis is used) are strictly anchored to published
   `claim_ids` and validated by `validate_synthesis_observation`; any unanchored numbers/claims or
   gateway failure automatically falls back to deterministic summary items.
3. One citing paper citing two representative works is counted as **2 `CitationEdge`s** and **1
   independent citing work** (`independent_citing_works_total`).
4. Snapshot export writes to a staging directory first, assigns unified `[E01]` display IDs across
   `evidence.json` and `report.html`, validates foreign keys / snapshot_id consistency / SHA-256
   digests / zero leaked secrets, and atomically publishes `outputs/<study_id>/agent/<snapshot_id>/`.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shutil
from typing import Any, Sequence

from pydantic import Field

from .metrics import (
    EdgeFactRow,
    StudyFactTable,
    build_study_fact_table,
)
from .publication import POSITIVE_SUBSTANTIVE_ACTIONS, PublicationResult
from .review import DEFAULT_HONOR_REGISTRY, EdgeIdentityAuditSummary, HonorAuditRegistry
from .schemas import (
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
from .selection import RepresentativeSelectionPlan, TargetCitationSamplingPlan
from .store import BudgetSnapshot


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
    sampling_plans: dict[str, TargetCitationSamplingPlan],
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
) -> dict[str, Any]:
    """Compute per-target and global coverage strictly from canonical `StudyFactTable` (`agent/metrics`)."""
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

        init_rows = [
            r for r in t_rows if r.work_identity.sample_group != "supplement"
        ]
        supp_rows = [
            r for r in t_rows if r.work_identity.sample_group == "supplement"
        ]
        for r in init_rows:
            global_initial_citing_ids.add(r.work_identity.citing_work_id)
        for r in supp_rows:
            global_supplement_citing_ids.add(r.work_identity.citing_work_id)

        ft_ok_works = {
            r.work_identity.citing_work_id
            for r in t_rows
            if r.access.readable_fulltext
        }
        adjudicable_works = {
            r.work_identity.citing_work_id
            for r in t_rows
            if r.publication_eligibility.has_published_claims
        }
        pos_works = {
            r.work_identity.citing_work_id
            for r in t_rows
            if r.publication_eligibility.is_substantive_positive
        }
        notable_pos_works = {
            r.work_identity.citing_work_id
            for r in t_rows
            if r.publication_eligibility.is_notable_scholar_positive
        }
        global_positive_citing_ids.update(pos_works)
        global_notable_positive_citing_ids.update(notable_pos_works)

        access_counts = Counter(r.access.status for r in t_rows)
        chronology_counts = Counter(r.chronology for r in t_rows)
        overlap_counts = Counter(r.author_overlap for r in t_rows)
        status_counts = Counter(r.unresolved_gaps.review_status for r in t_rows)

        byline_authors_scanned = sum(
            len(works_map[cid].authors)
            for cid in ft_ok_works
            if cid in works_map
        )
        dev_disclosed_works = [
            r.work_identity.citing_work_id
            for r in t_rows
            if r.work_identity.dev_contact_disclosed
        ]

        target_entry: dict[str, Any] = {
            "target_work_id": tid,
            "target_title": t_work.title if t_work else tid,
            "funnel": {
                "upstream_index_total": upstream_index_totals.get(tid, 0),
                "recalled_candidates": (
                    s_plan.raw_recalled_count
                    if s_plan
                    else t_strat.deduplicated_citing_works
                ),
                "deduplicated_pool": (
                    s_plan.deduplicated_pool_count
                    if s_plan
                    else t_strat.deduplicated_citing_works
                ),
                "selected_initial": len(init_rows),
                "selected_supplement": len(supp_rows),
                "selected_total_denominator": t_strat.deduplicated_citing_works,
                "fulltext_accessible": t_strat.readable_fulltext_works,
                "parsed_readable": t_strat.readable_fulltext_works,
                "reference_bound": t_strat.reference_bound_works,
                "adjudicable_with_claims": len(adjudicable_works),
                "substantive_positive_citing_works": len(pos_works),
                "notable_scholar_positive_citing_works": len(
                    notable_pos_works
                ),
            },
            "supplement_decision": (
                s_plan.supplement_reason if s_plan else "not_applicable"
            ),
            "strata_fallback_disclosure": (
                s_plan.strata_fallback_disclosure if s_plan else None
            ),
            "dev_contact_disclosed_citing_works": dev_disclosed_works,
            "access_and_failure_breakdown": dict(access_counts),
            "review_status_breakdown": dict(status_counts),
            "chronology_breakdown": dict(chronology_counts),
            "author_overlap_breakdown": dict(overlap_counts),
            "identity_verification": {
                "readable_citing_works_checked_denominator": t_strat.readable_fulltext_works,
                "byline_author_slots_scanned_denominator": byline_authors_scanned,
                "edges_with_verified_notable_author": t_strat.verified_notable_coauthor_edges,
            },
        }
        if include_extended_metrics:
            target_entry["stratified_summary"] = t_strat.model_dump(mode="json")
            if s_plan is not None:
                if s_plan.feature_hit_counts:
                    target_entry["candidate_feature_hit_counts"] = dict(
                        s_plan.feature_hit_counts
                    )
                if s_plan.abstract_enrichment_audit:
                    target_entry["abstract_enrichment_audit"] = dict(
                        s_plan.abstract_enrichment_audit
                    )
            eff_audits: dict[str, EdgeIdentityAuditSummary] = dict(
                identity_audits_by_edge or {}
            )
            for e_obj in edges:
                if (
                    e_obj.target_work_id == tid
                    and e_obj.edge_id not in eff_audits
                    and isinstance(e_obj.identity_audit, dict)
                ):
                    eff_audits[e_obj.edge_id] = EdgeIdentityAuditSummary.model_validate(
                        e_obj.identity_audit
                    )
            if eff_audits:
                t_audits = [
                    eff_audits[r.edge_id]
                    for r in t_rows
                    if r.edge_id in eff_audits
                ]
                if t_audits:
                    target_entry["identity_verification"].update(
                        {
                            "total_byline_author_slots": sum(
                                a.total_byline_author_slots for a in t_audits
                            ),
                            "checked_non_target_author_slots": sum(
                                a.checked_non_target_author_slots for a in t_audits
                            ),
                            "candidate_matched_count": sum(
                                a.candidate_matched_count for a in t_audits
                            ),
                            "pdf_byline_located_count": sum(
                                a.pdf_byline_located_count for a in t_audits
                            ),
                            "verified_identity_count": sum(
                                a.verified_identity_count for a in t_audits
                            ),
                            "verified_honor_count": sum(
                                a.verified_honor_count for a in t_audits
                            ),
                            "homonym_or_affiliation_ambiguities": [
                                amb
                                for a in t_audits
                                for amb in a.homonym_or_affiliation_ambiguities
                            ],
                            "verified_sources_and_dates": [
                                src
                                for a in t_audits
                                for src in a.verified_sources_and_dates
                            ],
                            "uncovered_scope_notes": list(
                                dict.fromkeys(
                                    note
                                    for a in t_audits
                                    for note in a.uncovered_scope_notes
                                )
                            ),
                        }
                    )
        per_target.append(target_entry)

    all_rows = ft.rows
    g_strat = ft.global_stratified
    global_overlap = Counter(r.author_overlap for r in all_rows)
    global_chronology = Counter(r.chronology for r in all_rows)
    global_access = Counter(r.access.status for r in all_rows)

    result: dict[str, Any] = {
        "study_id": study_id,
        "snapshot_id": snapshot_id,
        "per_representative_work": per_target,
        "global_summary": {
            "representative_works_count": len(selected_target_ids),
            "total_citation_edges": g_strat.total_citation_edges,
            "independent_citing_works_total": g_strat.deduplicated_citing_works,
            "independent_initial_citing_works": len(global_initial_citing_ids),
            "independent_supplement_citing_works": len(
                global_supplement_citing_ids
            ),
            "independent_fulltext_accessible_works": g_strat.readable_fulltext_works,
            "independent_substantive_positive_citing_works": len(
                global_positive_citing_ids
            ),
            "independent_notable_scholar_positive_citing_works": len(
                global_notable_positive_citing_ids
            ),
            "published_claims_total": len(publication.published_claim_ids),
            "published_attributions_total": len(
                publication.published_attribution_ids
            ),
            "published_report_items_total": len(
                publication.published_report_item_ids
            ),
            "edge_access_breakdown": dict(global_access),
            "edge_chronology_breakdown": dict(global_chronology),
            "edge_overlap_breakdown": dict(global_overlap),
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
        result["stratified_fact_summary"] = g_strat.model_dump(mode="json")
        result["event_breakdown"] = ft.event_breakdown.model_dump(mode="json")
    return result


# ---------------------------------------------------------------------------
# 2. Synthesis Observation Validator & Deterministic Fallback
# ---------------------------------------------------------------------------

_FORBIDDEN_OVERCLAIM_PHRASES = (
    "证明了全面优越",
    "所有后续研究都",
    "普遍公认无条件",
    "本人亲自推荐",
    "全部实验均采用",
)


def validate_synthesis_observation(
    synthesis_text: str,
    anchored_claims: Sequence[Claim],
) -> tuple[bool, str]:
    """Ensure an LLM-written synthesis sentence introduces no unanchored numbers or over-claims."""
    text = synthesis_text.strip()
    if not text or len(text) > 420:
        return False, "empty_or_excessive_length"
    if not anchored_claims:
        return False, "no_anchored_published_claims"
    if any(p in text for p in _FORBIDDEN_OVERCLAIM_PHRASES):
        return False, "contains_forbidden_unconditional_or_personal_endorsement_phrase"

    # Any 2+ digit number (other than years/counts present in anchored claim texts or len(anchored_claims))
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
        f"（{ '、'.join(summary_parts) }），各项结论均受对应实读版本与具体实验/综述语境限定。"
    )


# ---------------------------------------------------------------------------
# 3. Unified `[E01]` Display ID Assignment & Chinese HTML Report Renderer
# ---------------------------------------------------------------------------


def assign_snapshot_display_ids(
    evidences: Sequence[Evidence],
) -> list[Evidence]:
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


def _esc(val: Any) -> str:
    cleaned = _BINARY_CTRL_CLEAN_RE.sub(" ", str(val or ""))
    return html.escape(cleaned, quote=True)


def _render_evidence_badges(
    eids: Sequence[str],
    ev_map: dict[str, Evidence],
) -> str:
    badges: list[str] = []
    seen: set[str] = set()
    for eid in eids:
        if eid in seen or eid not in ev_map:
            continue
        seen.add(eid)
        disp = ev_map[eid].display_id or eid
        anchor = disp.strip("[]")
        badges.append(f'<a class="ev-badge" href="#ev-{_esc(anchor)}">{_esc(disp)}</a>')
    return " ".join(badges)


class StudyReportView(StrictModel):
    """Immutable report view object decoupling data aggregation from pure HTML rendering (T6)."""

    study_id: str
    snapshot_id: str
    contract: StudyInputContract
    selection_plan: RepresentativeSelectionPlan
    contributions: list[Contribution]
    coverage: dict[str, Any]
    works: list[Work]
    versions: list[WorkVersion]
    edges: list[CitationEdge]
    evidences: list[Evidence]
    publication: PublicationResult
    events: list[AgentEvent]
    fact_table: StudyFactTable


def build_report_view(
    *,
    study_id: str,
    snapshot_id: str,
    contract: StudyInputContract,
    selection_plan: RepresentativeSelectionPlan,
    contributions: Sequence[Contribution],
    coverage: dict[str, Any],
    works: Sequence[Work],
    versions: Sequence[WorkVersion],
    edges: Sequence[CitationEdge],
    evidences: Sequence[Evidence],
    publication: PublicationResult,
    events: Sequence[AgentEvent],
    fact_table: StudyFactTable | None = None,
) -> StudyReportView:
    """Build the canonical `StudyReportView` from `StudyFactTable` & `PublicationResult`."""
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
    )


def render_report_view_html(view: StudyReportView) -> str:
    """Pure HTML renderer taking an already-built `StudyReportView` (zero side effects)."""
    study_id = view.study_id
    snapshot_id = view.snapshot_id
    contract = view.contract
    selection_plan = view.selection_plan
    contributions = view.contributions
    coverage = view.coverage
    works = view.works
    evidences = view.evidences
    publication = view.publication
    events = view.events
    ft = view.fact_table

    works_map = {w.work_id: w for w in works}
    ev_map = {e.evidence_id: e for e in evidences}
    contribs_by_work: dict[str, list[Contribution]] = {}
    for c in contributions:
        contribs_by_work.setdefault(c.work_id, []).append(c)

    pub_claims = [c for c in publication.claims if c.status == "published"]
    pub_claims_map = {c.claim_id: c for c in pub_claims}
    pub_attrs_map = {
        a.attribution_id: a
        for a in publication.attributions
        if a.status == "published"
    }
    pub_items = [
        r for r in publication.report_items if r.status in {"published", "fallback"}
    ]

    synth_by_target: dict[str, list[ReportItem]] = {}
    for ri in pub_items:
        if ri.kind == "synthesis_observation" and ri.target_work_id:
            synth_by_target.setdefault(ri.target_work_id, []).append(ri)

    g_cov = coverage["global_summary"]
    g_strat = ft.global_stratified

    # Build HTML sections
    parts: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="zh-CN">',
        "<head>",
        '<meta charset="UTF-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">',
        f"<title>{_esc(contract.scholar_seed.name)}教授引用调研报告 · {_esc(snapshot_id)}</title>",
        "<style>",
        "body{font-family:-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif;line-height:1.68;color:#1f2937;max-width:1120px;margin:0 auto;padding:28px 24px;background:#f9fafb;}",
        "h1,h2,h3,h4{color:#111827;margin-top:1.4em;}",
        ".card{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:18px 22px;margin-bottom:18px;box-shadow:0 1px 2px rgba(0,0,0,0.03);}",
        ".meta{font-size:0.9em;color:#4b5563;}",
        "table{width:100%;border-collapse:collapse;margin:12px 0;font-size:0.92em;background:#fff;}",
        "th,td{border:1px solid #e5e7eb;padding:8px 10px;text-align:left;vertical-align:top;}",
        "th{background:#f3f4f6;font-weight:600;}",
        ".ev-badge{display:inline-block;background:#eff6ff;color:#1d4ed8;border:1px solid #bfdbfe;border-radius:4px;padding:0 6px;font-size:0.84em;text-decoration:none;margin-left:3px;}",
        ".ev-badge:hover{background:#dbeafe;}",
        ".tag{display:inline-block;padding:1px 7px;border-radius:4px;font-size:0.82em;background:#f3f4f6;color:#374151;margin-right:5px;}",
        ".tag-pos{background:#ecfdf5;color:#065f46;border:1px solid #a7f3d0;}",
        ".tag-honor{background:#fef3c7;color:#92400e;border:1px solid #fde68a;}",
        ".tag-warn{background:#fef2f2;color:#991b1b;border:1px solid #fecaca;}",
        "code{background:#f3f4f6;padding:1px 5px;border-radius:4px;font-size:0.88em;}",
        "blockquote{margin:8px 0;padding:8px 14px;border-left:3px solid #93c5fd;background:#f8fafc;color:#334155;font-size:0.92em;}",
        "</style>",
        "</head>",
        "<body>",
        f"<h1>{_esc(contract.scholar_seed.name)}（{_esc(contract.scholar_seed.english_name)}）学术引用调研报告</h1>",
        '<div class="card meta">',
        f"<p><strong>研究运行编号（study_id）：</strong><code>{_esc(study_id)}</code> ｜ "
        f"<strong>快照编号（snapshot_id）：</strong><code>{_esc(snapshot_id)}</code> ｜ "
        f"<strong>目标机构主页：</strong><a href=\"{_esc(contract.scholar_seed.profile)}\">{_esc(contract.scholar_seed.affiliation)}</a></p>",
        f"<p><strong>调查时间窗：</strong>{_esc(contract.scope.year_from)}–{_esc(contract.scope.year_to)}（引用截止日 {_esc(contract.scope.citation_cutoff_date)}） ｜ "
        f"<strong>候选作者 ID：</strong><code>{_esc(', '.join(contract.disambiguation.candidate_author_ids))}</code> ｜ "
        f"<strong>抽样随机种子：</strong><code>{_esc(contract.citation_sampling.random_seed)}</code></p>",
        f"<p><strong>边界与披露：</strong>{_esc(selection_plan.exploratory_disclosure)} 报告仅对本次核查过且具备有效支持集的材料下结论。</p>",
        "</div>",
    ]

    # Section 1: Representative Selection
    parts.append("<h2>一、归属审核与代表作筛选</h2>")
    parts.append('<div class="card">')
    parts.append(
        f"<p>从 OpenAlex 候选池（索引总量 {selection_plan.index_total}，评估高被引前缀 {selection_plan.evaluated_prefix_count} 篇）出发，"
        f"结合机构履历时间窗（上海交大 / X-LANCE / SpeechLab 及剑桥大学 CUED 早期履历）与合作者网络完成归属审核："
        f"<strong>确认归属 {selection_plan.confirmed_count} 篇</strong>，<strong>存疑留档暂不计入 {selection_plan.held_ambiguous_count} 篇</strong>，"
        f"<strong>排除 {selection_plan.excluded_count} 篇</strong>。</p>"
    )
    parts.append(
        "<table><thead><tr><th>先验研究方向（交大官方主页）</th><th>候选数</th><th>入选代表作</th><th>筛选依据与近邻落选项</th></tr></thead><tbody>"
    )
    for d in selection_plan.direction_selections:
        runners_txt = "；".join(
            f"{r['work_id']}《{r['title']}》（{r.get('year') or '-'}，被引 {r['cited_by_count']}）"
            for r in d.nearest_runners_up
        ) or "无"
        sel_label = (
            f"<code>{_esc(d.selected_work_id)}</code>《{_esc(d.selected_title)}》（被引 {_esc(d.selected_cited_by_count)}）"
            if d.selected_work_id
            else f"<span class='tag tag-warn'>缺口：{_esc(d.gap_notice)}</span>"
        )
        parts.append(
            f"<tr><td><strong>{_esc(d.direction_name)}</strong><br><span class='meta'>{_esc(d.basis)}</span></td>"
            f"<td>{d.candidate_count}</td>"
            f"<td>{sel_label}</td>"
            f"<td>{_esc(d.selection_reason)}<br><span class='meta'>近邻落选：{_esc(runners_txt)}</span></td></tr>"
        )
    parts.append("</tbody></table>")
    top3_txt = "；".join(
        f"{r['work_id']}《{r['title']}》（{r['direction_name']}，被引 {r['cited_by_count']}）"
        for r in selection_plan.pure_citation_top3_baseline
    )
    parts.append(
        f"<p class='meta'><strong>纯被引前三基线对照：</strong>{_esc(top3_txt)}。按官方主页三方向分层各取 1 篇避免了单一高被引方向垄断代表作名额。</p>"
    )
    parts.append("</div>")

    # Section 2: Global & Per-Work Coverage
    parts.append("<h2>二、覆盖漏斗与统计口径</h2>")
    parts.append('<div class="card">')
    parts.append(
        f"<p><strong>全局去重统计：</strong>代表作 <strong>{g_cov['representative_works_count']}</strong> 篇 ｜ "
        f"抽样引用关系（CitationEdge）<strong>{g_cov['total_citation_edges']}</strong> 条 ｜ "
        f"独立施引文献 <strong>{g_cov['independent_citing_works_total']}</strong> 篇"
        f"（一篇施引文献引用多篇代表作计多条关系、1 篇独立施引作；同篇多处或多用途不重复增加独立施引计数） ｜ "
        f"可读实文 <strong>{g_cov['independent_fulltext_accessible_works']}</strong> 篇 ｜ "
        f"获准主张 <strong>{g_cov['published_claims_total']}</strong> 条 ｜ "
        f"实质正向独立施引作 <strong>{g_cov['independent_substantive_positive_citing_works']}</strong> 篇 ｜ "
        f"知名学者参与的实质正向独立施引作 <strong>{g_cov['independent_notable_scholar_positive_citing_works']}</strong> 篇。</p>"
    )
    parts.append(
        f"<p class='meta'><strong>时间 × 署名重叠 × 用途分层统计（单一事实源）：</strong>"
        f"严格晚于正式发表 <strong>{g_strat.strict_post_publication_edges}</strong> 条（其中未发现作者重叠 <strong>{g_strat.strict_post_pub_and_no_overlap_edges}</strong> 条） ｜ "
        f"仅晚于预印本 <strong>{g_strat.post_preprint_only_edges}</strong> 条 ｜ "
        f"时间未确定 <strong>{g_strat.undetermined_chronology_edges}</strong> 条 ｜ "
        f"自引 <strong>{g_strat.self_citation_edges}</strong> 条 ｜ "
        f"其他合作者重叠 <strong>{g_strat.coauthor_overlap_edges}</strong> 条 ｜ "
        f"实质使用（采用/扩展）<strong>{g_strat.substantive_usage_works}</strong> 篇 ｜ "
        f"资源复用 <strong>{g_strat.resource_reuse_works}</strong> 篇 ｜ "
        f"实质使用或复用合计 <strong>{g_strat.substantive_usage_or_reuse_works}</strong> 篇"
        f"（其中严格晚于正式发表 <strong>{g_strat.strict_post_pub_substantive_usage_or_reuse_works}</strong> 篇，"
        f"该子集中已核实荣誉共同作者参与 <strong>{g_strat.strict_post_pub_substantive_usage_or_reuse_with_verified_honor_works}</strong> 篇） ｜ "
        f"基线比较 <strong>{g_strat.baseline_comparison_works}</strong> 篇 ｜ "
        f"明确正面评价 <strong>{g_strat.explicit_positive_evaluation_works}</strong> 篇 ｜ "
        f"已核实知名共同作者参与关系 <strong>{g_strat.verified_notable_coauthor_edges}</strong> 条（去重作品 <strong>{g_strat.verified_notable_coauthor_works}</strong> 篇）。</p>"
    )
    parts.append(
        "<table><thead><tr><th>代表作</th><th>索引/召回/去重</th><th>初始+补样(分母)</th><th>可读实文</th><th>参考绑定</th><th>可判/实质正向</th><th>身份核验(实文/署名槽/命中)</th><th>补样记录</th></tr></thead><tbody>"
    )
    for row in coverage["per_representative_work"]:
        f = row["funnel"]
        idv = row["identity_verification"]
        parts.append(
            f"<tr><td><code>{_esc(row['target_work_id'])}</code><br>{_esc(row['target_title'])}</td>"
            f"<td>{f['upstream_index_total']} / {f['recalled_candidates']} / {f['deduplicated_pool']}</td>"
            f"<td>{f['selected_initial']} + {f['selected_supplement']} ({f['selected_total_denominator']})</td>"
            f"<td>{f['fulltext_accessible']}</td>"
            f"<td>{f['reference_bound']}</td>"
            f"<td>{f['adjudicable_with_claims']} / <strong>{f['substantive_positive_citing_works']}</strong></td>"
            f"<td>{idv['readable_citing_works_checked_denominator']} / {idv['byline_author_slots_scanned_denominator']} / {idv['edges_with_verified_notable_author']}</td>"
            f"<td class='meta'>{_esc(row['supplement_decision'])}</td></tr>"
        )
    parts.append("</tbody></table>")
    fallback_notes = [
        f"<code>{_esc(r['target_work_id'])}</code>：{_esc(r['strata_fallback_disclosure'])}"
        for r in coverage["per_representative_work"]
        if r.get("strata_fallback_disclosure")
    ]
    if fallback_notes:
        parts.append(
            "<p class='meta'><strong>分层抽样线索与回落说明：</strong>"
            + " ｜ ".join(fallback_notes)
            + "</p>"
        )
    dev_notes = [
        f"<code>{_esc(r['target_work_id'])}<-{_esc(cid)}</code>"
        for r in coverage["per_representative_work"]
        for cid in (r.get("dev_contact_disclosed_citing_works") or [])
    ]
    if dev_notes:
        parts.append(
            "<p class='meta'><strong>开发期接触样本单条披露（禁入独立盲测集）：</strong>"
            + "、".join(dev_notes)
            + "（由分层规则自然抽中，仅纳入实证覆盖展示，不进入独立盲测评估）。</p>"
        )
    parts.append("</div>")

    # Section 3: Per-Representative-Work Detailed Findings
    parts.append("<h2>三、代表作逐篇核查结果</h2>")
    cov_by_tid = {
        r["target_work_id"]: r for r in coverage["per_representative_work"]
    }
    for tid in selection_plan.selected_work_ids:
        t_work = works_map.get(tid)
        t_title = t_work.title if t_work else tid
        parts.append('<div class="card">')
        parts.append(f"<h3>代表作 <code>{_esc(tid)}</code>：{_esc(t_title)}</h3>")

        # Contributions
        t_contribs = contribs_by_work.get(tid, [])
        if t_contribs:
            parts.append("<p><strong>核心贡献清单：</strong></p><ul>")
            for c in t_contribs:
                badges = _render_evidence_badges(c.evidence_ids, ev_map)
                al_str = f"（别名/相关机制：{', '.join([*c.aliases, *c.generic_mechanisms])}）" if (c.aliases or c.generic_mechanisms) else ""
                parts.append(
                    f"<li><code>{_esc(c.name)}</code> [{_esc(c.kind)}]{_esc(al_str)} {badges}</li>"
                )
            parts.append("</ul>")

        # Synthesis observation (validated or deterministic fallback)
        synths = synth_by_target.get(tid, [])
        if synths:
            for s_item in synths:
                s_eids: list[str] = list(s_item.evidence_ids)
                for cid in s_item.claim_ids:
                    for cl in pub_claims:
                        if cl.claim_id == cid and cl.support_sets:
                            s_eids.extend(cl.support_sets[0])
                badges = _render_evidence_badges(s_eids, ev_map)
                fb_tag = '<span class="tag">确定性汇总</span>' if s_item.status == "fallback" else '<span class="tag">受校验综合观察</span>'
                parts.append(f"<blockquote>{fb_tag} {_esc(s_item.text)} {badges}</blockquote>")

        t_fact_rows = ft.rows_for_target(tid)
        notable_pos_html: list[str] = []
        other_substantive_html: list[str] = []
        unresolved_html: list[str] = []

        for frow in t_fact_rows:
            wi = frow.work_identity
            c_label = (
                f"<code>{_esc(wi.citing_work_id)}</code>《{_esc(wi.citing_title)}》"
                f"（{_esc(wi.citing_year if wi.citing_year is not None else '-')}）"
            )
            e_claims = [
                pub_claims_map[cid]
                for cid in frow.published_claim_ids
                if cid in pub_claims_map
            ]
            e_attrs = [
                pub_attrs_map[aid]
                for aid in frow.published_attribution_ids
                if aid in pub_attrs_map
            ]

            overlap_tag = (
                "<span class='tag tag-warn'>自引:self_citation</span> "
                if frow.author_overlap == "self_citation"
                else (
                    "<span class='tag'>合作者重叠:coauthor_overlap</span> "
                    if frow.author_overlap == "coauthor_overlap"
                    else ""
                )
            )
            dev_tag = (
                f"<span class='tag tag-warn' title='{_esc(wi.dev_contact_note or '')}'>开发期已接触 · 禁入独立盲测</span> "
                if wi.dev_contact_disclosed
                else ""
            )

            if frow.publication_eligibility.has_published_claims:
                lines: list[str] = [
                    f"<li>{c_label} <span class='tag'>组别:{_esc(wi.sample_group)}</span> "
                    f"<span class='tag'>时序:{_esc(frow.chronology)}</span> {overlap_tag}{dev_tag}<ul>"
                ]
                for a in e_attrs:
                    a_badges = _render_evidence_badges(a.evidence_ids, ev_map)
                    lines.append(
                        f"<li><span class='tag tag-honor'>{_esc(a.honor)}</span> {_esc(a.text)} {a_badges}</li>"
                    )
                for loc_fact, c in zip(frow.claim_locations, e_claims):
                    c_badges = _render_evidence_badges(loc_fact.evidence_ids, ev_map)
                    lim_badges = (
                        f" <span class='meta'>(限制证据: {_render_evidence_badges(loc_fact.limiting_evidence_ids, ev_map)})</span>"
                        if loc_fact.limiting_evidence_ids
                        else ""
                    )
                    lines.append(
                        f"<li><span class='tag tag-pos'>{_esc(c.action)} / {_esc(c.sentiment)}</span> "
                        f"{_esc(c.text)} <span class='meta'>[限定范围：{_esc(c.scope)}]</span> {c_badges}{lim_badges}</li>"
                    )
                lines.append("</ul></li>")
                block = "".join(lines)
                if frow.publication_eligibility.is_notable_scholar_positive:
                    notable_pos_html.append(block)
                else:
                    other_substantive_html.append(block)
            else:
                attr_note = ""
                if e_attrs:
                    a0 = e_attrs[0]
                    attr_note = f"（已核实署名：{_esc(a0.person_name)} {_esc(a0.honor)} {_render_evidence_badges(a0.evidence_ids, ev_map)}，缺正文支持不计入正向引用）"
                unresolved_html.append(
                    f"<li>{c_label} {overlap_tag}{dev_tag}：状态 <code>{_esc(frow.unresolved_gaps.review_status)}</code>，材料状态 <code>{_esc(frow.access.status)}</code>，"
                    f"停止/未决原因：<code>{_esc(frow.unresolved_gaps.stop_reason or 'unresolved')}</code>{attr_note}</li>"
                )

        parts.append("<h4>1. 知名学者参与的实质正向引用</h4>")
        if notable_pos_html:
            parts.append("<ul>" + "".join(notable_pos_html) + "</ul>")
        else:
            parts.append("<p class='meta'>当前已核验实文样本中暂未检出同时满足知名学者权威名录核实与正文实质正向支持的记录（详见下方覆盖与缺口）。</p>")

        parts.append("<h4>2. 其他已核验评价、采用、扩展、比较与背景记录</h4>")
        if other_substantive_html:
            parts.append("<ul>" + "".join(other_substantive_html) + "</ul>")
        else:
            parts.append("<p class='meta'>当前样本无其余已发布正文主张。</p>")

        parts.append("<h4>3. 缺文、过滤与未决记录（原样保留不替换）</h4>")
        if unresolved_html:
            parts.append("<ul>" + "".join(unresolved_html) + "</ul>")
        else:
            parts.append("<p class='meta'>无未决记录。</p>")

        t_cov = cov_by_tid.get(tid)
        if t_cov:
            parts.append(
                f"<p class='meta'>材料状态分布：<code>{_esc(json.dumps(t_cov['access_and_failure_breakdown'], ensure_ascii=False))}</code> ｜ "
                f"作者重叠：<code>{_esc(json.dumps(t_cov['author_overlap_breakdown'], ensure_ascii=False))}</code></p>"
            )
        parts.append("</div>")

    # Section 4: Stratified Event Breakdown & Autonomous Model Decision Trace Highlights
    ev_bk = ft.event_breakdown
    model_events = [e for e in events if e.source == "model"]
    parts.append("<h2>四、智能体调查动作、语义复核与规则事件统计（节选）</h2>")
    parts.append('<div class="card">')
    parts.append(
        f"<p>本次运行共记录事件 <strong>{ev_bk.total_events}</strong> 条，按动作性质严格分为："
        f"模型调查动作 <strong>{ev_bk.model_exploration_actions}</strong> 条 ｜ "
        f"模型提交 <strong>{ev_bk.model_submissions}</strong> 条 ｜ "
        f"模型语义复核 <strong>{ev_bk.model_semantic_reviews}</strong> 条 ｜ "
        f"规则动作 <strong>{ev_bk.rule_actions}</strong> 条 ｜ "
        f"外部材料获取 <strong>{ev_bk.external_material_fetches}</strong> 条 ｜ "
        f"失败与停止 <strong>{ev_bk.failures_and_stops}</strong> 条。完整序列见 <code>events.json</code>。</p>"
    )
    if model_events:
        parts.append(
            "<table><thead><tr><th>序号</th><th>关系 (edge_id)</th><th>动作</th><th>当前缺口 (gap) 与选择理由</th><th>判断/状态变化</th></tr></thead><tbody>"
        )
        for ev in model_events[:25]:
            parts.append(
                f"<tr><td><code>{_esc(ev.event_id)}</code></td>"
                f"<td><code>{_esc(ev.edge_id or '-')}</code></td>"
                f"<td><code>{_esc(ev.action)}</code></td>"
                f"<td>{('<strong>缺口：</strong>' + _esc(ev.gap) + '<br>') if ev.gap else ''}{_esc(ev.reason)}</td>"
                f"<td><code>{_esc(ev.judgment_delta or '-')}</code></td></tr>"
            )
        parts.append("</tbody></table>")
    parts.append("</div>")

    # Section 5: Structured Evidence Appendix (`[E01]`..`[En]`)
    parts.append("<h2>五、结构化证据附录（可回查原文与字符切片）</h2>")
    parts.append('<div class="card">')
    parts.append(
        "<table><thead><tr><th>编号</th><th>类型</th><th>作品 / 实读版本</th><th>定位（页码 · 章节 · [start, end)）</th><th>原文短引 / 核验记录</th></tr></thead><tbody>"
    )
    for ev in evidences:
        disp = ev.display_id or ev.evidence_id
        anchor = disp.strip("[]")
        loc = ev.locator
        loc_parts: list[str] = []
        if loc.page is not None:
            loc_parts.append(f"p.{loc.page}")
        if loc.section:
            loc_parts.append(loc.section)
        if loc.char_start is not None and loc.char_end is not None:
            loc_parts.append(f"[{loc.char_start}, {loc.char_end})")
        if loc.note:
            loc_parts.append(loc.note)
        loc_str = " · ".join(loc_parts) or loc.kind
        link_html = (
            f'<a href="{_esc(ev.source_url)}" target="_blank" rel="noopener">{_esc(loc_str)}</a>'
            if ev.source_url
            else _esc(loc_str)
        )
        sha_hint = f"<br><span class='meta'>sha256: {ev.content_sha256[:12]}…</span>" if ev.content_sha256 else ""
        parts.append(
            f'<tr id="ev-{_esc(anchor)}">'
            f"<td><strong>{_esc(disp)}</strong><br><span class='meta'><code>{_esc(ev.evidence_id)}</code></span></td>"
            f"<td><code>{_esc(ev.kind)}</code></td>"
            f"<td><code>{_esc(ev.work_id or '-')}</code><br><span class='meta'>{_esc(ev.version_id or '-')}</span>{sha_hint}</td>"
            f"<td>{link_html}</td>"
            f"<td>{_esc(ev.quote)}</td></tr>"
        )
    parts.append("</tbody></table></div>")
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"


def render_chinese_html_report(
    *,
    study_id: str,
    snapshot_id: str,
    contract: StudyInputContract,
    selection_plan: RepresentativeSelectionPlan,
    contributions: Sequence[Contribution],
    coverage: dict[str, Any],
    works: Sequence[Work],
    versions: Sequence[WorkVersion],
    edges: Sequence[CitationEdge],
    evidences: Sequence[Evidence],
    publication: PublicationResult,
    events: Sequence[AgentEvent],
    fact_table: StudyFactTable | None = None,
) -> str:
    """Deterministically build `StudyReportView` and pure-render `report.html`."""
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
    """Collect exact runtime Python & core package versions for `manifest.json` reproducibility."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in ("pydantic", "openai", "httpx", "pypdf", "pymupdf", "requests", "python-dotenv"):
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
    """Verify final HTML↔JSON reference, display-ID anchor, claim text, and summary count consistency."""
    known_anchors: set[str] = set()
    for ev in ev_bundle.evidence:
        if not ev.display_id:
            raise SnapshotValidationError(
                f"Evidence {ev.evidence_id} missing display_id"
            )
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
        if _esc(c.text) not in html_text:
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
            f"coverage.json published_claims_total ({g_sum.get('published_claims_total')}) != published claims in evidence.json ({len(pub_claims)})"
        )
    if g_sum.get("published_attributions_total") != len(pub_attrs):
        raise SnapshotValidationError(
            f"coverage.json published_attributions_total ({g_sum.get('published_attributions_total')}) != published attributions in evidence.json ({len(pub_attrs)})"
        )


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

    # 1. Verify SHA-256 digests of all non-manifest files against `manifest.json`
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

    # 2. Verify uniform `(study_id, snapshot_id)` across all JSON files
    loaded_json: dict[str, dict[str, Any]] = {}
    for fname in ("input.json", "selection.json", "evidence.json", "events.json", "coverage.json"):
        obj = json.loads((sdir / fname).read_text(encoding="utf-8"))
        if obj.get("study_id") != expected_study or obj.get("snapshot_id") != expected_snap:
            raise SnapshotValidationError(
                f"Mixed study_id/snapshot_id in {fname}: got ({obj.get('study_id')}, {obj.get('snapshot_id')}), "
                f"expected ({expected_study}, {expected_snap})"
            )
        loaded_json[fname] = obj

    # 3. Verify zero dangling evidence_ids, claim_ids, attribution_ids, edge_ids, work_ids!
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
                raise SnapshotValidationError(
                    f"Claim {c.claim_id} has dangling evidence_ids in support_sets: {dangling}"
                )
        dangling_lim = [eid for eid in c.limiting_evidence_ids if eid not in ev_ids]
        if dangling_lim:
            raise SnapshotValidationError(
                f"Claim {c.claim_id} has dangling limiting_evidence_ids: {dangling_lim}"
            )

    for a in ev_bundle.attributions:
        if a.edge_id and a.edge_id not in edge_ids:
            raise SnapshotValidationError(
                f"PersonAttribution {a.attribution_id} references unknown edge_id {a.edge_id}"
            )
        dangling_a = [eid for eid in a.evidence_ids if eid not in ev_ids]
        if dangling_a:
            raise SnapshotValidationError(
                f"PersonAttribution {a.attribution_id} has dangling evidence_ids: {dangling_a}"
            )

    for ri in ev_bundle.report_items:
        dangling_c = [cid for cid in ri.claim_ids if cid not in claim_ids]
        dangling_at = [aid for aid in ri.attribution_ids if aid not in attr_ids]
        dangling_ev = [eid for eid in ri.evidence_ids if eid not in ev_ids]
        if dangling_c or dangling_at or dangling_ev:
            raise SnapshotValidationError(
                f"ReportItem {ri.item_id} has dangling references: claims={dangling_c}, attrs={dangling_at}, evs={dangling_ev}"
            )

    sel_contribs = loaded_json["selection.json"].get("contributions") or []
    for raw_c in sel_contribs:
        dangling_ce = [eid for eid in (raw_c.get("evidence_ids") or []) if eid not in ev_ids]
        if dangling_ce:
            raise SnapshotValidationError(
                f"Contribution {raw_c.get('contribution_id')} has dangling evidence_ids: {dangling_ce}"
            )

    # 4. Verify HTML <-> JSON consistency (display IDs, anchors, badge links, claim text, summary counts)
    html_text = (sdir / "report.html").read_text(encoding="utf-8")
    check_html_and_json_consistency(
        ev_bundle=ev_bundle,
        coverage_obj=loaded_json["coverage.json"],
        html_text=html_text,
    )

    # 5. Pure UTF-8 text (zero C0/DEL control bytes), secret hygiene, & private absolute path check
    for fname in REQUIRED_SNAPSHOT_FILES:
        raw_bytes = (sdir / fname).read_bytes()
        bad_ctrl = sorted(
            {b for b in raw_bytes if (b < 32 and b not in (9, 10, 13)) or b == 127}
        )
        if bad_ctrl:
            raise SnapshotValidationError(
                f"Binary/control bytes {[hex(b) for b in bad_ctrl]} detected in {fname}; all artifacts must be pure UTF-8 text."
            )
        raw_txt = raw_bytes.decode("utf-8")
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
    selection_plan: RepresentativeSelectionPlan,
    contributions: Sequence[Contribution],
    sampling_plans: dict[str, TargetCitationSamplingPlan],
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
            "sampling_plans": {
                tid: sp.model_dump(mode="json")
                for tid, sp in sampling_plans.items()
            },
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

        files_digest: dict[str, dict[str, Any]] = {}
        for fname in (
            "input.json",
            "selection.json",
            "evidence.json",
            "events.json",
            "coverage.json",
            "report.html",
        ):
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
                if ev.content_sha256
            }
        )
        config_canonical = json.dumps(
            contract.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        config_sha = hashlib.sha256(config_canonical.encode("utf-8")).hexdigest()

        manifest_obj: dict[str, Any] = {
            "study_id": study_id,
            "snapshot_id": snapshot_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
            "git_commit": git_commit,
            "git_dirty": bool(git_dirty) if git_dirty is not None else True,
            "agent_source_sha256": resolved_src_sha,
            "agent_source_scope": {
                "rule": "sorted_posix(agent/*.py + agent/config/*.json)",
                "excludes": [
                    "agent/tests/**",
                    "**/__pycache__/**",
                    ".DS_Store",
                    ".env*",
                    "outputs/**",
                    "data/**",
                ],
                **(
                    {"included_file_count": src_file_count}
                    if src_file_count is not None
                    else {}
                ),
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
            **(
                {"prompt_components_sha256": dict(prompt_components_sha256)}
                if prompt_components_sha256
                else {}
            ),
            "dependency_versions": collect_dependency_versions(),
            "model_name": contract.model.model_name,
            "model_invocation_params": {
                "provider": contract.model.provider,
                "model_name": contract.model.model_name,
                "temperature": contract.model.temperature,
                "timeout_seconds": contract.model.timeout_seconds,
                "max_format_repair_attempts": contract.model.max_format_repair_attempts,
                "sdk_max_retries": 0,
            },
            "input_material_fingerprints": {
                "selected_target_work_ids": list(selection_plan.selected_work_ids),
                "total_edges": len(edges),
                "unique_evidence_pdf_sha256_count": len(unique_pdf_shas),
                "unique_evidence_pdf_sha256s": unique_pdf_shas,
            },
            "budget_used": budget_used.model_dump(mode="json"),
            "files": files_digest,
        }
        if extra_manifest_meta:
            manifest_obj.update(extra_manifest_meta)
        _write_json("manifest.json", manifest_obj)

        # Run full snapshot validation BEFORE publishing!
        validate_snapshot_directory(
            staging_dir, forbidden_secrets=forbidden_secrets
        )

        if final_dir.exists():
            shutil.rmtree(final_dir)
        staging_dir.replace(final_dir)
        return final_dir
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise
