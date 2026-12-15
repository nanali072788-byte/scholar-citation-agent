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
import json
from pathlib import Path
import re
import shutil
from typing import Any, Sequence

from pydantic import Field

from .publication import POSITIVE_SUBSTANTIVE_ACTIONS, PublicationResult
from .review import DEFAULT_HONOR_REGISTRY, HonorAuditRegistry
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
) -> dict[str, Any]:
    """Compute per-target and global coverage strictly from frozen snapshot tables."""
    pub_claims_by_edge: dict[str, list[Claim]] = {}
    pos_claims_by_edge: dict[str, list[Claim]] = {}
    for c in publication.claims:
        if c.status == "published":
            pub_claims_by_edge.setdefault(c.edge_id, []).append(c)
            is_pos = (
                c.action in POSITIVE_SUBSTANTIVE_ACTIONS
                and c.sentiment in {"positive", "descriptive", "neutral"}
                and not (c.action == "evaluate" and c.sentiment != "positive")
            )
            if is_pos:
                pos_claims_by_edge.setdefault(c.edge_id, []).append(c)

    honored_attrs_by_edge: dict[str, list[PersonAttribution]] = {}
    for a in publication.attributions:
        if a.status == "published" and a.honor and a.edge_id:
            honored_attrs_by_edge.setdefault(a.edge_id, []).append(a)

    per_target: list[dict[str, Any]] = []
    global_citing_ids: set[str] = set()
    global_initial_citing_ids: set[str] = set()
    global_supplement_citing_ids: set[str] = set()
    global_fulltext_ok_citing_ids: set[str] = set()
    global_positive_citing_ids: set[str] = set()
    global_notable_positive_citing_ids: set[str] = set()

    for tid in selected_target_ids:
        t_work = works_map.get(tid)
        t_edges = [e for e in edges if e.target_work_id == tid]
        s_plan = sampling_plans.get(tid)

        # Deduplicate per-target citing works (`单篇代表作按施引工作去重`)
        t_citing_ids = list(dict.fromkeys(e.citing_work_id for e in t_edges))
        global_citing_ids.update(t_citing_ids)

        init_edges = [e for e in t_edges if e.sample_group != "supplement"]
        supp_edges = [e for e in t_edges if e.sample_group == "supplement"]
        for e in init_edges:
            global_initial_citing_ids.add(e.citing_work_id)
        for e in supp_edges:
            global_supplement_citing_ids.add(e.citing_work_id)

        ft_ok_works = {e.citing_work_id for e in t_edges if e.access == "ok"}
        global_fulltext_ok_citing_ids.update(ft_ok_works)

        bound_works = {e.citing_work_id for e in t_edges if e.binding == "bound"}
        adjudicable_works = {
            e.citing_work_id
            for e in t_edges
            if e.edge_id in pub_claims_by_edge
        }
        pos_works = {
            e.citing_work_id
            for e in t_edges
            if e.edge_id in pos_claims_by_edge
        }
        notable_pos_works = {
            e.citing_work_id
            for e in t_edges
            if e.overlap != "self_citation"
            and e.edge_id in pos_claims_by_edge
            and e.edge_id in honored_attrs_by_edge
        }
        global_positive_citing_ids.update(pos_works)
        global_notable_positive_citing_ids.update(notable_pos_works)

        access_counts = Counter(e.access for e in t_edges)
        chronology_counts = Counter(e.chronology for e in t_edges)
        overlap_counts = Counter(e.overlap for e in t_edges)
        status_counts = Counter(e.review_status for e in t_edges)

        # Identity verification denominator on readable fulltexts for this representative work
        byline_authors_scanned = sum(
            len(works_map[cid].authors)
            for cid in ft_ok_works
            if cid in works_map
        )
        honored_edges_cnt = sum(
            1
            for e in t_edges
            if e.overlap != "self_citation" and e.edge_id in honored_attrs_by_edge
        )
        dev_disclosed_works = [
            e.citing_work_id for e in t_edges if e.dev_contact_disclosed
        ]

        per_target.append(
            {
                "target_work_id": tid,
                "target_title": t_work.title if t_work else tid,
                "funnel": {
                    "upstream_index_total": upstream_index_totals.get(tid, 0),
                    "recalled_candidates": (
                        s_plan.raw_recalled_count if s_plan else len(t_citing_ids)
                    ),
                    "deduplicated_pool": (
                        s_plan.deduplicated_pool_count
                        if s_plan
                        else len(t_citing_ids)
                    ),
                    "selected_initial": len(init_edges),
                    "selected_supplement": len(supp_edges),
                    "selected_total_denominator": len(t_citing_ids),
                    "fulltext_accessible": len(ft_ok_works),
                    "parsed_readable": len(ft_ok_works),
                    "reference_bound": len(bound_works),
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
                    "readable_citing_works_checked_denominator": len(ft_ok_works),
                    "byline_author_slots_scanned_denominator": byline_authors_scanned,
                    "edges_with_verified_notable_author": honored_edges_cnt,
                },
            }
        )

    global_overlap = Counter(e.overlap for e in edges)
    global_chronology = Counter(e.chronology for e in edges)
    global_access = Counter(e.access for e in edges)

    return {
        "study_id": study_id,
        "snapshot_id": snapshot_id,
        "per_representative_work": per_target,
        "global_summary": {
            "representative_works_count": len(selected_target_ids),
            "total_citation_edges": len(edges),
            "independent_citing_works_total": len(global_citing_ids),
            "independent_initial_citing_works": len(global_initial_citing_ids),
            "independent_supplement_citing_works": len(
                global_supplement_citing_ids
            ),
            "independent_fulltext_accessible_works": len(
                global_fulltext_ok_citing_ids
            ),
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
            "checked_catalogs": honor_registry.checked_catalogs,
            "policy_note": "同名未核实机构不挂头衔；未命中名录绝不标注为‘不知名’；共同署名不自动代表个人背书。",
        },
    }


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
) -> str:
    """Deterministically render `report.html` from approved snapshot records & `[E01]` links."""
    works_map = {w.work_id: w for w in works}
    ev_map = {e.evidence_id: e for e in evidences}
    edges_map = {e.edge_id: e for e in edges}
    contribs_by_work: dict[str, list[Contribution]] = {}
    for c in contributions:
        contribs_by_work.setdefault(c.work_id, []).append(c)

    pub_claims = [c for c in publication.claims if c.status == "published"]
    pub_attrs = [a for a in publication.attributions if a.status == "published"]
    pub_items = [r for r in publication.report_items if r.status in {"published", "fallback"}]

    claims_by_edge: dict[str, list[Claim]] = {}
    for c in pub_claims:
        claims_by_edge.setdefault(c.edge_id, []).append(c)

    attrs_by_edge: dict[str, list[PersonAttribution]] = {}
    for a in pub_attrs:
        if a.edge_id:
            attrs_by_edge.setdefault(a.edge_id, []).append(a)

    synth_by_target: dict[str, list[ReportItem]] = {}
    for ri in pub_items:
        if ri.kind == "synthesis_observation" and ri.target_work_id:
            synth_by_target.setdefault(ri.target_work_id, []).append(ri)

    g_cov = coverage["global_summary"]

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

        t_edges = [e for e in edges if e.target_work_id == tid]
        notable_pos_html: list[str] = []
        other_substantive_html: list[str] = []
        unresolved_html: list[str] = []

        for e in t_edges:
            c_work = works_map.get(e.citing_work_id)
            c_label = f"<code>{_esc(e.citing_work_id)}</code>《{_esc(c_work.title if c_work else e.citing_work_id)}》（{_esc(c_work.year if c_work else '-')}）"
            e_claims = claims_by_edge.get(e.edge_id, [])
            e_attrs = attrs_by_edge.get(e.edge_id, [])

            overlap_tag = (
                "<span class='tag tag-warn'>自引:self_citation</span> "
                if e.overlap == "self_citation"
                else (
                    "<span class='tag'>合作者重叠:coauthor_overlap</span> "
                    if e.overlap == "coauthor_overlap"
                    else ""
                )
            )
            dev_tag = (
                f"<span class='tag tag-warn' title='{_esc(e.dev_contact_note or '')}'>开发期已接触 · 禁入独立盲测</span> "
                if e.dev_contact_disclosed
                else ""
            )

            if e_claims:
                is_notable_pos = (
                    e.overlap != "self_citation"
                    and bool(e_attrs)
                    and any(
                        c.action in POSITIVE_SUBSTANTIVE_ACTIONS
                        and not (c.action == "evaluate" and c.sentiment != "positive")
                        for c in e_claims
                    )
                )
                lines: list[str] = [
                    f"<li>{c_label} <span class='tag'>组别:{_esc(e.sample_group)}</span> "
                    f"<span class='tag'>时序:{_esc(e.chronology)}</span> {overlap_tag}{dev_tag}<ul>"
                ]
                for a in e_attrs:
                    a_badges = _render_evidence_badges(a.evidence_ids, ev_map)
                    lines.append(
                        f"<li><span class='tag tag-honor'>{_esc(a.honor)}</span> {_esc(a.text)} {a_badges}</li>"
                    )
                for c in e_claims:
                    c_eids = c.support_sets[0] if c.support_sets else []
                    c_badges = _render_evidence_badges(c_eids, ev_map)
                    lines.append(
                        f"<li><span class='tag tag-pos'>{_esc(c.action)} / {_esc(c.sentiment)}</span> "
                        f"{_esc(c.text)} <span class='meta'>[限定范围：{_esc(c.scope)}]</span> {c_badges}</li>"
                    )
                lines.append("</ul></li>")
                block = "".join(lines)
                if is_notable_pos:
                    notable_pos_html.append(block)
                else:
                    other_substantive_html.append(block)
            else:
                attr_note = ""
                if e_attrs:
                    a0 = e_attrs[0]
                    attr_note = f"（已核实署名：{_esc(a0.person_name)} {_esc(a0.honor)} {_render_evidence_badges(a0.evidence_ids, ev_map)}，缺正文支持不计入正向引用）"
                unresolved_html.append(
                    f"<li>{c_label} {overlap_tag}{dev_tag}：状态 <code>{_esc(e.review_status)}</code>，材料状态 <code>{_esc(e.access)}</code>，"
                    f"停止/未决原因：<code>{_esc(e.stop_reason or 'unresolved')}</code>{attr_note}</li>"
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

    # Section 4: Autonomous Model Decision Trace Highlights
    model_events = [e for e in events if e.source == "model"]
    parts.append("<h2>四、智能体自主选读与复核过程记录（节选）</h2>")
    parts.append('<div class="card">')
    parts.append(
        f"<p>本次运行共记录事件 <strong>{len(events)}</strong> 条（其中 <code>source=model</code> 自主选读与 L4 独立复读事件 <strong>{len(model_events)}</strong> 条）。完整序列见 <code>events.json</code>。</p>"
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

    # 4. Verify display IDs (`[E01]`) match between `evidence.json` and `report.html`
    html_text = (sdir / "report.html").read_text(encoding="utf-8")
    for ev in ev_bundle.evidence:
        if not ev.display_id:
            raise SnapshotValidationError(f"Evidence {ev.evidence_id} missing display_id")
        anchor = ev.display_id.strip("[]")
        if f'id="ev-{anchor}"' not in html_text:
            raise SnapshotValidationError(
                f"Display ID {ev.display_id} missing from report.html evidence table"
            )

    # 5. Pure UTF-8 text (zero C0/DEL control bytes) & secret / credential hygiene check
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
        if re.search(r"sk-[A-Za-z0-9_\-]{12,}", raw_txt):
            raise SnapshotValidationError(f"Potential secret token pattern detected in {fname}")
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

        manifest_obj = {
            "study_id": study_id,
            "snapshot_id": snapshot_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
            "git_commit": git_commit,
            "upstream_run_ids": list(upstream_run_ids),
            "input_sha256": contract.contract_sha256(),
            "prompt_sha256": prompt_sha256,
            "model_name": contract.model.model_name,
            "budget_used": budget_used.model_dump(mode="json"),
            "files": files_digest,
        }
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
