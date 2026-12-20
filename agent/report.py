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
import tempfile
from typing import Any, Literal, Mapping, Sequence

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup, escape as markup_escape

from .impact import DIRECTIONS, project, tier
from .ecosystem import repository_direction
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


def classify_access_failure(status: str, stop_reason: str | None) -> str:
    """Bucket a failed acquisition by its cause, read only from the edge's own status and stop reason."""
    text = (stop_reason or "").strip()
    low = text.lower()
    if status in {"ok", "", None}:
        return "none"
    fixed = {
        "no_link": "no_authorized_open_pdf_link",
        "unsupported_source": "non_open_or_paywalled_source_url",
        "not_cached": "offline_pdf_not_cached",
        "outside_budget": "budget_exhausted",
    }
    if status in fixed:
        return fixed[status]
    if low.startswith("identity_"):
        return "identity_not_confirmed"
    if "exceeded" in low and "bytes" in low:
        return "payload_too_large"
    if "challenge page" in low:
        return "challenge_page"
    if "429" in text or "rate limit" in low:
        return "rate_limited"
    if "timed out" in low or "timeout" in low:
        return "timeout"
    if "magic=" in low:
        return "invalid_pdf_response"
    if "redirect" in low:
        return "redirect_out_of_scope"
    if re.search(r"http \d{3}", low):
        return "http_error"
    return "other"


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
    # Local import: `selection` imports `audit`, which imports this module.
    from .selection import row_literature_type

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
            # Survey and monograph citations report a third party's use of the target; disclosed, not removed.
            "literature_type_breakdown": dict(
                Counter(
                    row_literature_type(row)
                    for key in ("initial_sample", "supplement_sample")
                    if s_plan is not None
                    for row in getattr(s_plan, key, [])
                )
            ),            # Cause of each failed acquisition. A disclosure, not a metric: `global_summary` is what replay compares.
            "access_failure_reasons": dict(
                Counter(
                    classify_access_failure(r.access.status, r.unresolved_gaps.stop_reason)
                    for r in t_rows
                    if r.access.status != "ok"
                )
            ),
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
# 2.5 Chinese Localization, Short-Title, Executive Summary & Decision Builders
# ---------------------------------------------------------------------------

_ACTION_ZH: dict[str, str] = {
    "adopt": "方法采用",
    "extend": "架构扩展",
    "evaluate": "显式评价",
    "compare": "基线对比",
    "reuse_resource": "资源复用",
    "background": "背景综述",
    "critique": "局限讨论",
    "mention": "一般提及",
}

_SENTIMENT_ZH: dict[str, str] = {
    "positive": "显式正面评价",
    "negative": "负向/局限讨论",
    "mixed": "混合评价",
    "neutral": "中性陈述",
}

_OPERATION_ZH: dict[str, str] = {
    "use": "直接调用",
    "adapt": "结构适配改造",
    "extend": "扩展改进",
    "compare": "实验对比",
    "inspired_by": "概念/方法启发",
    "discuss": "文献讨论",
    "mention": "简要提及",
}

_PURPOSE_ZH: dict[str, str] = {
    "proposed_system_backbone": "主干框架",
    "module_or_inference": "功能/推理组件",
    "experimental_baseline": "实验对比基线",
    "dataset_generation": "数据合成来源",
    "evaluation_protocol": "评测协议/基准",
    "resource_or_weights_reuse": "资源/权重复用",
    "conceptual_or_methodological_inspiration": "设计启发",
    "literature_context": "文献背景",
    "other": "其他用途",
}

_MODIFICATION_ZH: dict[str, str] = {
    "none": "原样沿用",
    "config_or_hyperparam": "配置/参数调整",
    "partial_component": "局部组件修改",
    "structural_or_architectural": "核心架构改造",
    "not_applicable": "不适用",
    "unknown": "未明确",
}

_SAMPLE_GROUP_ZH: dict[str, str] = {
    "honor_lead": "知名学者线索层",
    "contribution_lead": "核心贡献线索层",
    "remainder_random": "随机分层抽样",
    "supplement": "中间线索增补",
}

_CHRONOLOGY_ZH: dict[str, str] = {
    "strict_post_publication": "正式发表后",
    "post_preprint_only": "预印本后",
    "undetermined": "时序未定",
    "invalid_order": "逆序拦截",
}

_OVERLAP_ZH: dict[str, str] = {
    "no_overlap_found": "未见作者重合",
    "coauthor_overlap": "合作者重叠",
    "self_citation": "团队自引",
    "unknown": "作者重叠未知",
}

_CONTRIB_KIND_ZH: dict[str, str] = {
    "method": "方法/模型",
    "dataset": "数据集",
    "benchmark": "评测基准",
    "system": "系统框架",
    "metric": "评测指标",
    "theory": "理论框架",
    "survey": "综述",
    "weights": "预训练权重",
    "protocol": "评测协议",
}

_AUTHOR_ROLE_ZH: dict[str, str] = {
    "coauthor": "共同作者",
    "first_author": "第一作者",
    "last_author": "末位作者",
    "corresponding": "通讯作者",
    "author": "署名作者",
}

_TEMPORAL_RELATION_ZH: dict[str, str] = {
    "prior_or_concurrent": "按实读版本年份核实（授予年份 ≤ 论文版本年份）",
    "subsequent_to_version": "撰文后当选（授予年份 > 论文版本年份，不计入当期统计）",
    "undated": "授予年份未明（不计入当期统计）",
}

_ACCESS_STATUS_ZH: dict[str, str] = {
    "ok": "全文可读",
    "no_link": "本轮未定位全文",
    "unsupported_source": "付费/非开放出版源",
    "download_failed": "下载受阻",
    "parse_failed": "解析失败",
}

_BINDING_STATUS_ZH: dict[str, str] = {
    "bound": "书目已绑定",
    "unverified": "未绑定",
    "conflict": "书目冲突",
    "missing": "无匹配书目",
}

_REVIEW_STATUS_ZH: dict[str, str] = {
    "completed": "已完成核查",
    "abstained": "按规则止损/弃权",
    "pending": "未核查",
}

_MODEL_ROLE_ZH: dict[str, str] = {
    "explorer": "正文多轮探索（Explorer）",
    "l4_verifier": "独立 L4 语义复核",
    "l4_verifier_rewrite": "L4 证据边界重写",
    "contribution_extractor": "代表作核心贡献抽取",
    "lead_selector": "高价值线索预筛",
    "report_synthesizer": "代表作技术观察合成",
    "ecosystem_analyst": "开源生态归属判读",
    "biblio_resolver": "参考文献消歧绑定",
    "honor_verifier": "知名学者身份核验",
    "scholar_compiler": "学者档案编译",
}

_EVIDENCE_KIND_ZH: dict[str, str] = {
    "body": "正文摘录",
    "visual_region": "图表区域",
    "table": "表格摘录",
    "caption": "图表说明",
    "footnote": "脚注摘录",
    "byline": "首页署名",
    "honor": "头衔核源",
    "reference_entry": "参考文献条目",
    "date": "版本日期",
    "work_contribution": "代表作贡献锚点",
}

_EVENT_ACTION_ZH: dict[str, str] = {
    "bind_target_reference": "书目绑定",
    "search_paper": "正文检索",
    "read_pages": "翻页深读",
    "inspect_visual_region": "图表核查",
    "submit_findings": "主张提交",
    "l4_falsification": "L4 复核",
    "online_honor_verification": "在线身份核验",
    "acquire_unavailable": "获取受阻止损",
}


def display_title(title: Any) -> str:
    """A title that repeats an earlier colon segment keeps only the later, longer one of the pair.

    Some upstream records read `<truncated name>: <full title>`; the full title wins.
    """
    kept: list[str] = []
    for part in (p.strip() for p in " ".join(_clean_ctrl(title).split()).split(":")):
        if kept and part and kept[-1] and (part.casefold().startswith(kept[-1].casefold()) or kept[-1].casefold() in part.casefold()):
            kept[-1] = part
        else:
            kept.append(part)
    return ": ".join(p for p in kept if p)


_EXPLORATION_PAGE_KINDS = frozenset({"body", "caption", "table", "footnote", "visual_region", "reference_entry", "byline"})


def build_exploration_view(
    discovery: dict[str, Any] | None,
    evidences: Sequence[Evidence],
    *,
    action_labels: Mapping[str, str],
    overlap_labels: Mapping[str, str],
) -> dict[str, Any] | None:
    """Views of the exploratory cohort for the homepage and section six, built only from `exploration.json`.

    Its evidence is numbered `X001…` at render time and listed in appendix three; no snapshot file changes.
    The counts are disclosures and never enter the formal statistics.
    """
    if not discovery:
        return None
    parent_anchors = {ev.evidence_id: ev.display_id.strip("[]") for ev in evidences if ev.display_id}
    results: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    key_findings: list[dict[str, Any]] = []
    numbered: dict[str, str] = {}
    works_ids: set[str] = set()
    readable_ids: set[str] = set()
    bound_ids: set[str] = set()
    with_claims_ids: set[str] = set()
    tier12 = claims_total = 0
    for item in discovery.get("results") or []:
        title = display_title((item.get("work") or {}).get("title") or item.get("citing_work_id"))
        cid = str(item.get("citing_work_id") or title)
        parent = parent_anchors.get(item.get("parent_evidence_id") or "")
        claims = [c for c in (item.get("claims") or []) if c.get("status") == "published"]
        # Only evidence a published finding stands on or is qualified by is numbered and listed.
        cited = {eid for c in claims for eid in [*(e for g in c.get("support_sets") or [] for e in g), *(c.get("limiting_evidence_ids") or [])]}
        for ev in item.get("evidence") or []:
            if ev["evidence_id"] in numbered or ev.get("kind") not in _EXPLORATION_PAGE_KINDS or ev["evidence_id"] not in cited:
                continue
            numbered[ev["evidence_id"]] = anchor = f"X{len(numbered) + 1:03d}"
            evidence_rows.append(
                {
                    "anchor": anchor,
                    "display_id": f"[{anchor}]",
                    "kind_zh": _EVIDENCE_KIND_ZH.get(ev.get("kind"), ev.get("kind")),
                    "citing_title": title,
                    "page": ((ev.get("locator") or {}).get("page")),
                    "quote": " ".join(str(ev.get("quote") or "").split())[:160],
                    "parent_anchor": parent,
                }
            )
        findings: list[dict[str, Any]] = []
        for raw in claims:
            claim = Claim.model_validate(raw)
            finding = {
                "action_label": action_labels.get(raw.get("action"), "提及"),
                "text": _clean_ctrl(raw.get("text") or ""),
                "anchors": list(dict.fromkeys(numbered[eid] for group in raw.get("support_sets") or [] for eid in group if eid in numbered)),
                "limiting_anchors": [numbered[eid] for eid in raw.get("limiting_evidence_ids") or [] if eid in numbered],
            }
            findings.append(finding)
            if tier(claim) <= 2:
                key_findings.append({**finding, "title": title, "parent_anchor": parent})
        edge = item.get("edge") or {}
        if edge:
            works_ids.add(cid)
            if edge.get("access") == "ok":
                readable_ids.add(cid)
            if edge.get("binding") == "bound":
                bound_ids.add(cid)
        if claims:
            with_claims_ids.add(cid)
            tier12 += any(tier(Claim.model_validate(c)) <= 2 for c in claims)
            claims_total += len(claims)
        results.append(
            {
                "source": item.get("source"),
                "source_label": "引文回查" if item.get("source") == "reference" else "候补探索",
                "title": title,
                "parent_anchor": parent,
                "overlap_label": overlap_labels.get(edge.get("overlap"), "关系待核"),
                "stop": item.get("stop"),
                "findings": findings,
            }
        )
    return {
        "cap_per_target": discovery.get("cap_per_target"),
        "results": results,
        "evidence": evidence_rows,
        "summary": {
            "works": len(works_ids),
            "readable": len(readable_ids),
            "bound": len(bound_ids),
            "with_claims": len(with_claims_ids),
            "tier12": tier12,
            "claims": claims_total,
            "key_findings": key_findings,
        },
    }


def _short_work_title(title: str, *, max_len: int = 44) -> str:
    """Derive a concise readable paper title/acronym without hardcoding any work names."""
    clean = " ".join(_clean_ctrl(title).split())
    if not clean:
        return ""
    if ":" in clean:
        prefix = clean.split(":", 1)[0].strip()
        if 2 <= len(prefix) <= 34:
            return prefix
    if len(clean) <= max_len:
        return clean
    cut = clean[:max_len].rsplit(" ", 1)[0].strip()
    return (cut or clean[:max_len]).rstrip(",;:-") + "…"


def _localize_stop_or_gap_reason(raw_reason: str) -> str:
    txt = _clean_ctrl(raw_reason).strip()
    if not txt:
        return "未能获取公开可读全文，按规则保留于抽样分母"
    mapping = {
        "no_authorized_open_pdf_link": "本轮未找到可用的开放全文链接",
        "non_open_or_paywalled_source_url": "出版源受付费墙或访问权限限制",
        "no_link": "本轮未定位全文",
        "unsupported_source": "非开放获取或受限出版源",
        "download_failed": "全文下载受阻",
        "HTTP 429": "上游出版源触发请求限流 [HTTP 429]，按预算规则止损",
    }
    parts = [p.strip() for p in re.split(r"[;；]+", txt) if p.strip()]
    out: list[str] = []
    for part in parts:
        if part in mapping:
            translated = mapping[part]
        elif "429" in part:
            translated = "上游出版源触发请求限流 [HTTP 429]，按预算规则止损"
        elif "paywall" in part.lower():
            translated = "出版源受付费墙限制，未能取得公开全文"
        elif "no_authorized_open" in part.lower() or "no_open" in part.lower():
            translated = "本轮未找到可用的开放全文链接"
        elif "timeout" in part.lower():
            translated = "全文获取超时，按规则止损"
        else:
            translated = part
        if translated not in out:
            out.append(translated)
    return "；".join(out)


def _localize_supplement_decision(raw_decision: str | None) -> str:
    txt = _clean_ctrl(raw_decision or "").strip()
    if not txt or txt == "not_applicable":
        return "未触发增补"
    m = re.match(r"supplemented_(\d+)_pairs(?::(.*))?", txt)
    if not m:
        return txt
    cnt = m.group(1)
    detail = m.group(2) or ""
    reasons: list[str] = []
    if "contribution" in detail:
        reasons.append("核心贡献")
    if "honor" in detail:
        reasons.append("知名学者")
    if "zero_adoption" in detail:
        reasons.append("初抽零采用扩大排查")
    reason_str = f"未核查的高价值{'与'.join(reasons)}线索" if reasons else "待核查高价值线索"
    return f"因存在{reason_str}，自动触发增补 {cnt} 篇"


def _localize_audit_basis(raw_basis: str) -> str:
    txt = _clean_ctrl(raw_basis).strip()
    if not txt:
        return "归属信息不足，暂存待核"
    m_unrec = re.search(r"Unrecognized affiliation (\[.*?\]) with insufficient lab co-author overlap \((\d+)\)", txt)
    if m_unrec:
        raw_list = m_unrec.group(1).strip("[]")
        cleaned_aff = "、".join(s.strip().strip("'\"") for s in raw_list.split("',") if s.strip()) or raw_list.strip("'\"")
        return f"署名机构“{cleaned_aff}”不在已知任职机构名单内，且高频合作者重叠数为 {m_unrec.group(2)}，暂存待核"
    m_miss = re.search(r"Missing affiliation string with only (\d+) recurring lab co-author", txt)
    if m_miss:
        return f"上游元数据缺失机构字段，且仅匹配到 {m_miss.group(1)} 位高频合作者，不足以单独确权，暂存待核"
    return txt


def _localize_checked_catalog(cat: dict[str, Any]) -> dict[str, str]:
    name = _clean_ctrl(cat.get("catalog") or "")
    gap = _clean_ctrl(cat.get("known_gap") or "")
    name_low = name.lower()
    gap_low = gap.lower()
    if "acl fellows" in name_low:
        name_zh = "ACL Fellows 官方名录（2011–2025）"
    elif "isca fellows" in name_low:
        name_zh = "ISCA Fellows 官方会士名录"
    elif "institutional faculty pages" in name_low:
        name_zh = "高校院系官方教师主页与权威机构公告（含 IEEE Fellow 公开核源）"
    else:
        name_zh = name or "—"

    if "requires page-1 affiliation corroboration" in gap_low:
        gap_zh = "须同时核实实读 PDF 首页署名机构与官方名录原句；未命中名录绝不标注为非知名学者。"
    elif "requires matching speech-domain institution" in gap_low:
        gap_zh = "须匹配领域所属机构与官方名录原句；引文截点之后的增选公告不作外推。"
    elif "http 403/waf" in gap_low or "candidate_lead_only" in gap_low:
        gap_zh = "部分学会页面存在访问限制（HTTP 403/WAF），凡缺乏公开可复验官方原句者均仅保留为线索而不挂头衔。"
    else:
        gap_zh = gap or "—"
    return {
        "catalog_zh": name_zh,
        "checked_at": _clean_ctrl(cat.get("checked_at") or "—"),
        "known_gap_zh": gap_zh,
    }


def _localize_semantics_phrase(cl: Claim) -> str:
    if cl.semantics is None:
        return _ACTION_ZH.get(cl.action, cl.action)
    if cl.semantics.purpose == "conceptual_or_methodological_inspiration":
        return "概念或设计借鉴"
    op = _OPERATION_ZH.get(cl.semantics.operation, cl.semantics.operation)
    purp = _PURPOSE_ZH.get(cl.semantics.purpose, cl.semantics.purpose)
    mod = cl.semantics.modification
    bits = [op, purp]
    if mod and mod not in {"not_applicable", "unknown"}:
        bits.append(_MODIFICATION_ZH.get(mod, mod))
    return " · ".join(dict.fromkeys(bits))


def _trim_quote_for_inline(quote: str, *, max_chars: int = 340) -> str:
    clean = " ".join(_clean_ctrl(quote).split())
    footnote = re.search(r"\s+\d+https?://", clean)
    if footnote and 80 <= footnote.start() <= max_chars:
        return clean[:footnote.start()] + "…"
    if len(clean) <= max_chars:
        return clean
    ends = list(re.finditer(r"[.!?。](?=\s)", clean[:max_chars]))
    if ends and ends[-1].end() >= max_chars // 2:
        return clean[:ends[-1].end()] + "…"
    cut = clean[:max_chars].rsplit(" ", 1)[0].strip()
    return (cut or clean[:max_chars]) + "…"


def _select_inline_quotes(
    claim: Claim,
    ev_map: dict[str, Evidence],
    *,
    eval_basis: str | None = None,
    max_quotes: int = 2,
) -> list[dict[str, Any]]:
    """Select 1–2 highest-signal verbatim body quotes for inline verification inside Tier 1/2 records."""
    prim_eids = _claim_primary_evidence_ids(claim, ev_map)
    body_evs = [
        ev_map[eid]
        for eid in prim_eids
        if eid in ev_map
        and ev_map[eid].kind in {"body", "visual_region", "table", "caption", "footnote"}
        and ev_map[eid].quote.strip()
    ]
    if not body_evs:
        return []

    basis_low = (eval_basis or "").strip().lower()

    def _score(ev: Evidence) -> tuple[int, int, int]:
        q = ev.quote.strip()
        q_low = q.lower()
        has_basis = 1 if (basis_low and basis_low in q_low) else 0
        # Prefer full prose sentences over terse numeric table rows when both exist
        alpha_words = len(re.findall(r"[A-Za-z]{3,}", q))
        is_prose = 1 if alpha_words >= 8 else 0
        ideal_len = 1 if 60 <= len(q) <= 460 else 0
        return (has_basis, is_prose, ideal_len)

    ranked = sorted(body_evs, key=_score, reverse=True)
    chosen: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    for ev in ranked:
        norm_q = " ".join(ev.quote.split())
        if norm_q in seen_q:
            continue
        seen_q.add(norm_q)
        disp = ev.display_id or ev.evidence_id
        chosen.append(
            {
                "display_id": disp,
                "anchor": disp.strip("[]"),
                "page": ev.locator.page,
                "quote": _trim_quote_for_inline(ev.quote),
            }
        )
        if len(chosen) >= max_quotes:
            break
    return chosen


def _format_locator_compact(ev: Evidence) -> str:
    loc = ev.locator
    if loc.kind == "pdf_char_range":
        return f"第 {loc.page} 页 [{loc.char_start}, {loc.char_end})"
    if loc.kind == "pdf_visual_region":
        return f"第 {loc.page} 页 图表区域"
    if loc.kind == "web_snapshot":
        return "网页快照核源"
    if loc.kind == "metadata_record":
        return "元数据记录"
    return _clean_ctrl(loc.note or loc.section or loc.kind)


def _select_representative_claim_eids(
    claims: Sequence[Claim],
    ev_map: dict[str, Evidence],
    *,
    per_claim: int = 2,
    max_total: int = 6,
) -> list[str]:
    """Pick concise primary body evidence IDs (avoiding boilerplate date/ref/contribution badges)."""
    picked: list[str] = []
    for cl in claims:
        eids = _claim_primary_evidence_ids(cl, ev_map)
        for eid in eids[:per_claim]:
            if eid not in picked:
                picked.append(eid)
            if len(picked) >= max_total:
                return picked
    return picked


def _build_global_executive_summary(
    *,
    scholar_name: str,
    global_summary: dict[str, Any],
    honor_temporal_summary: dict[str, Any],
    rep_sections: Sequence[dict[str, Any]],
    ecosystem: dict[str, Any] | None,
) -> list[str]:
    """Build restrained, inverted-pyramid executive summary paragraphs strictly from verified data."""
    rep_cnt = global_summary.get("representative_works_count", len(rep_sections))
    edges_total = global_summary.get("total_citation_edges", 0)
    indep_works = global_summary.get("independent_citing_works_total", 0)
    readable = global_summary.get("independent_fulltext_accessible_works", 0)
    claims_total = global_summary.get("published_claims_total", 0)
    pos_works = global_summary.get("independent_substantive_positive_citing_works", 0)
    notable_pos = global_summary.get("independent_notable_scholar_positive_citing_works", 0)
    read_pct = round(100.0 * readable / indep_works, 1) if indep_works else 0.0

    p1 = (
        f"本次调查覆盖{scholar_name}的 {rep_cnt} 篇代表作。在抽样的 {edges_total} 条引用关系中，"
        f"去重后共有 {indep_works} 篇施引文献，其中 {readable} 篇取得可读全文（{read_pct}%）。"
        f"按第一、二档合并去重，{pos_works} 篇存在方法采用、扩展、明确正面评价或资源复用证据。"
        f"全文核查共形成 {claims_total} 条可回查主张，同一篇论文可支持多项判断。"
    )

    observations = []
    for rep in rep_sections:
        name = rep["short_title"]
        f = rep["funnel"]
        strong = {c["citing_work_id"] for c in [*rep["tier1_claims"], *rep["tier2_claims"]]}
        if strong:
            detail = f"有 {len(strong)} 篇进入第一、二档"
        else:
            roles = list(dict.fromkeys(row["annotation"]["label"] for row in rep["highlights"]))
            detail = "未检出第一、二档记录" + ("，可见" + "、".join(roles[:3]) if roles else "")
        observations.append(f"《{name}》可读 {f['fulltext_accessible']}/{f['selected_total_denominator']} 篇，{detail}。")
    p2 = "".join(observations)
    p3 = (f"其中 {notable_pos} 篇非自引的第一、二档论文有当期知名学者署名。署名只说明参与写作。"
          f"本次有 {max(0, indep_works - readable)} 篇未取得全文，结论限于已核验样本。")
    return [p1, p2, p3]


def _build_agent_decision_highlights(
    *,
    selection_summary: dict[str, Any],
    rep_sections: Sequence[dict[str, Any]],
    works_map: dict[str, Work],
    edges_map: dict[str, CitationEdge],
    events: Sequence[AgentEvent],
    evidence_map: dict[str, Evidence],
    pub_claims: Sequence[Claim],
    pub_attrs: Sequence[PersonAttribution],
    coverage: dict[str, Any],
) -> dict[str, Any]:
    """Dynamically extract evidence-triggered autonomous agent decisions from frozen run artifacts."""
    # 1. Selection & disambiguation decisions
    ambiguous_cases = selection_summary.get("ambiguous_works", [])[:5]

    # 2. Supplement sampling & multi-round deep reading
    supplement_notes: list[dict[str, str]] = []
    for rep in rep_sections:
        raw_supp = rep.get("supplement_decision") or ""
        if raw_supp and raw_supp != "not_applicable":
            supplement_notes.append(
                {
                    "target_short_title": rep["short_title"],
                    "decision_zh": _localize_supplement_decision(raw_supp),
                }
            )

    events_by_edge: dict[str, list[AgentEvent]] = {}
    search_cnt = 0
    read_pages_cnt = 0
    l4_cnt = 0
    online_honor_edges: set[str] = set()
    online_honor_queries = 0
    unavailable_events: list[AgentEvent] = []
    for ev in events:
        if ev.edge_id:
            events_by_edge.setdefault(ev.edge_id, []).append(ev)
        if ev.action == "search_paper":
            search_cnt += 1
        elif ev.action == "read_pages":
            read_pages_cnt += 1
        elif ev.action == "l4_falsification":
            l4_cnt += 1
        elif ev.action == "online_honor_verification":
            if ev.edge_id:
                online_honor_edges.add(ev.edge_id)
            m_q = re.search(r"queries=(\d+)", ev.reason or "")
            if m_q:
                online_honor_queries += int(m_q.group(1))
        elif ev.action == "acquire_unavailable":
            unavailable_events.append(ev)

    claims_by_edge: dict[str, list[Claim]] = {}
    for cl in pub_claims:
        claims_by_edge.setdefault(cl.edge_id, []).append(cl)

    deep_reading_cases: list[dict[str, Any]] = []
    for eid, ev_list in events_by_edge.items():
        actions = [e.action for e in ev_list]
        if "read_pages" not in actions:
            continue
        edge = edges_map.get(eid)
        if edge is None:
            continue
        tw = works_map.get(edge.target_work_id)
        cw = works_map.get(edge.citing_work_id)
        edge_claims = claims_by_edge.get(eid, [])
        # Prioritize edges with re-reads, multiple submissions, or substantive findings
        priority = (
            1 if actions.count("submit_findings") > 1 else 0,
            1 if any(classify_claim_tier(c) in {1, 2} for c in edge_claims) else 0,
            len(actions),
            len(edge_claims),
        )
        traj_zh = " → ".join(_EVENT_ACTION_ZH.get(a, a) for a in actions)
        roles_zh = "、".join(dict.fromkeys(_ACTION_ZH.get(c.action, c.action) for c in edge_claims)) or "完成核查"
        deep_reading_cases.append(
            {
                "_priority": priority,
                "target_short_title": _short_work_title(tw.title if tw else edge.target_work_id),
                "citing_title": _short_work_title(cw.title if cw else edge.citing_work_id, max_len=52),
                "citing_year": cw.year if cw else None,
                "steps_count": len(actions),
                "trajectory_zh": traj_zh,
                "outcome_zh": f"形成 {len(edge_claims)} 条主张（{roles_zh}）",
            }
        )
    deep_reading_cases.sort(key=lambda x: x["_priority"], reverse=True)
    for item in deep_reading_cases:
        item.pop("_priority", None)

    # 3. L4 independent semantic verification interceptions / downgrades / scope revisions
    l4_interceptions: list[dict[str, Any]] = []
    seen_claim_ids: set[str] = set()
    for cl in pub_claims:
        l4_recs = [r for r in cl.review if r.layer == "L4_semantic"]
        if not l4_recs:
            continue
        reasons_joined = " | ".join(r.reason for r in l4_recs)
        verdicts = [r.verdict for r in l4_recs]
        is_intercepted = (
            "revoked_by_gate" in reasons_joined
            or "downgraded" in reasons_joined
            or any(v in {"RESTRICT_SCOPE", "CONTRADICTED", "INSUFFICIENT_CONTEXT"} for v in verdicts)
        )
        if not is_intercepted or cl.claim_id in seen_claim_ids:
            continue
        seen_claim_ids.add(cl.claim_id)
        edge = edges_map.get(cl.edge_id)
        tw = works_map.get(edge.target_work_id) if edge else None
        cw = works_map.get(edge.citing_work_id) if edge else None
        review = next((r for r in l4_recs if r.evaluation_phrase_verbatim), l4_recs[-1])
        phrase = review.evaluation_phrase_verbatim or ""
        subject = review.evaluated_subject or "未确定"
        alignment = review.evaluation_subject_alignment
        if alignment == "other_work_or_baseline":
            trigger_zh = "该比较语境不足以证明对目标工作的单独肯定。"
            action_zh = "不采纳独立正面评价"
        elif alignment == "joint_multiple_works":
            trigger_zh = "该评价针对多种方法，无法单独归于目标工作。"
            action_zh = "不计入第一档"
        elif alignment == "citing_own_system":
            trigger_zh = "评价对象为施引论文自身系统。"
            action_zh = "不采纳独立正面评价"
        elif "RESTRICT_SCOPE" in verdicts:
            trigger_zh = "初判主张范围偏宽或角色归类需收窄"
            action_zh = "L4 复核收窄限定语境并按绑定原文边界重写"
        else:
            trigger_zh = "独立语义复核触发门控修正"
            action_zh = "按 L4 门控规则降级或限制发布"
        if phrase:
            trigger_zh = f"“{phrase}”的评价对象为 {subject}。{trigger_zh}"
        cited = [eid for eid in review.evidence_ids if phrase and eid in evidence_map
                 and phrase.casefold() in (evidence_map[eid].quote or "").casefold()]
        event_id = next((e.event_id for e in events_by_edge.get(cl.edge_id, [])
                         if e.action == "l4_falsification" and f"claim={cl.claim_id}" in e.reason.split()), "")
        l4_interceptions.append(
            {
                "target_short_title": _short_work_title(tw.title if tw else ""),
                "citing_title": _short_work_title(cw.title if cw else cl.subject, max_len=52),
                "citing_year": cw.year if cw else None,
                "claim_id": cl.claim_id,
                "phrase": phrase if cited else "",
                "evaluated_subject": subject,
                "trigger_zh": trigger_zh,
                "event_id": event_id,
                "refs": _badge_dicts([*cited, *cl.limiting_evidence_ids], evidence_map),
                "action_zh": action_zh,
                "final_role_zh": f"{_ACTION_ZH.get(cl.action, cl.action)} / {_SENTIMENT_ZH.get(cl.sentiment, cl.sentiment)}",
            }
        )

    # 4. Notable scholar temporal gate & homonym/byline ambiguity interceptions
    subseq_cases: list[dict[str, Any]] = []
    for att in pub_attrs:
        if att.honor and att.temporal_relation == "subsequent_to_version":
            edge = edges_map.get(att.edge_id or "") if att.edge_id else None
            tw = works_map.get(edge.target_work_id) if edge else None
            cw = works_map.get(edge.citing_work_id) if edge else None
            subseq_cases.append(
                {
                    "person_name": _clean_ctrl(att.person_name or att.person_id),
                    "honor": _clean_ctrl(att.honor),
                    "awarded_at": att.awarded_at or "年份未明",
                    "citing_title": _short_work_title(cw.title if cw else (att.edge_id or ""), max_len=46),
                    "citing_year": cw.year if cw else None,
                    "target_short_title": _short_work_title(tw.title if tw else ""),
                }
            )

    ambiguity_cases: list[dict[str, str]] = []
    seen_amb: set[tuple[str, str]] = set()
    for p_cov in (coverage.get("per_representative_work") or []):
        idv = p_cov.get("identity_verification") or {}
        t_short = _short_work_title(p_cov.get("target_title") or p_cov.get("target_work_id") or "")
        for amb in (idv.get("homonym_or_affiliation_ambiguities") or []):
            aname = _clean_ctrl(amb.get("author_name") or "")
            raw_r = _clean_ctrl(amb.get("reason") or "")
            key = (aname, raw_r)
            if key in seen_amb:
                continue
            seen_amb.add(key)
            if "absent_from_pdf_page1_byline" in raw_r:
                r_zh = "元数据作者名命中候选名录，但在实读 PDF 首页署名区未逐字匹配，按核验纪律拦截不挂头衔"
            elif raw_r == "printed_honor_needs_independent_source":
                r_zh = "论文署名标注头衔，只作为检索线索，以独立核源结果为准"
            else:
                r_zh = "存在同名、机构归属歧义或缺少可核实的外部原句"
            honors_c = "、".join(amb.get("candidate_honors") or [])
            ambiguity_cases.append(
                {
                    "target_short_title": t_short,
                    "author_name": aname,
                    "candidate_honors": honors_c or "—",
                    "reason_zh": r_zh,
                }
            )

    # 5. Acquisition stop-loss summary
    stop_counts = Counter(_localize_stop_or_gap_reason(e.stop_reason or e.reason) for e in unavailable_events)
    stop_summary_parts = [f"{k} {v} 篇" for k, v in stop_counts.items()]

    return {
        "ambiguous_works": ambiguous_cases,
        "supplement_notes": supplement_notes,
        "search_paper_count": search_cnt,
        "read_pages_count": read_pages_cnt,
        "deep_reading_cases": deep_reading_cases[:4],
        "l4_total_checks": l4_cnt,
        "l4_interceptions": l4_interceptions,
        "online_honor_edges_count": len(online_honor_edges),
        "online_honor_queries": online_honor_queries,
        "subsequent_honor_cases": subseq_cases,
        "byline_ambiguity_cases": ambiguity_cases,
        "unavailable_total": len(unavailable_events),
        "stop_summary_text": "、".join(stop_summary_parts) if stop_summary_parts else "本次运行全部抽样文献均顺利取得全文",
    }


def _evidence_link(ev: Evidence) -> str:
    url = _clean_ctrl(ev.source_url or "").strip()
    if not re.match(r"^https?://[^\s/]+/", url, re.I):
        return ""
    version = re.fullmatch(r"arXiv:(\d{4}\.\d{4,5}v\d+)", ev.version_id or "", re.I)
    if version and url.startswith("https://arxiv.org/pdf/"):
        url = "https://arxiv.org/pdf/" + version[1]
    return f"{url.split('#')[0]}#page={ev.locator.page}" if ev.locator.page else url


def _summary_links(text: str) -> Markup:
    return Markup(re.sub(r"(?<=[\[、])(E\d{2,4})(?=[、\]])",
                         r'<a href="#ev-\1">\1</a>', str(markup_escape(text))))


_JINJA_ENV.filters["summary_links"] = _summary_links
_JINJA_ENV.filters["display_title"] = display_title


def _build_grouped_evidence_appendix(
    *,
    selected_target_ids: Sequence[str],
    works_map: dict[str, Work],
    edges_map: dict[str, CitationEdge],
    evidences: Sequence[Evidence],
    pub_claims: Sequence[Claim],
    pub_attrs: Sequence[PersonAttribution],
) -> list[dict[str, Any]]:
    """Group all atomic evidences by representative work and evidence category, preserving every single `id="ev-E###"`."""
    ev_to_claims: dict[str, list[Claim]] = {}
    for cl in pub_claims:
        for grp in cl.support_sets:
            for eid in grp:
                ev_to_claims.setdefault(eid, []).append(cl)
        for lid in cl.limiting_evidence_ids:
            ev_to_claims.setdefault(lid, []).append(cl)

    ev_to_attrs: dict[str, list[PersonAttribution]] = {}
    for att in pub_attrs:
        for eid in att.evidence_ids:
            ev_to_attrs.setdefault(eid, []).append(att)

    edges_by_citing: dict[str, list[CitationEdge]] = {}
    for e in edges_map.values():
        edges_by_citing.setdefault(e.citing_work_id, []).append(e)

    target_order = list(selected_target_ids)
    groups_map: dict[str, dict[str, list[dict[str, Any]]]] = {
        tid: {"body_items": [], "honor_items": [], "meta_items": []}
        for tid in target_order
    }
    other_bucket: dict[str, list[dict[str, Any]]] = {
        "body_items": [],
        "honor_items": [],
        "meta_items": [],
    }

    seen_ev_ids: set[str] = set()
    for ev in evidences:
        if ev.evidence_id in seen_ev_ids:
            continue
        seen_ev_ids.add(ev.evidence_id)

        linked_claims = ev_to_claims.get(ev.evidence_id, [])
        linked_attrs = ev_to_attrs.get(ev.evidence_id, [])
        edge: CitationEdge | None = None
        if linked_claims:
            edge = edges_map.get(linked_claims[0].edge_id)
        elif linked_attrs and linked_attrs[0].edge_id:
            edge = edges_map.get(linked_attrs[0].edge_id)
        elif ev.work_id and ev.work_id in edges_by_citing:
            edge = edges_by_citing[ev.work_id][0]

        if ev.kind == "work_contribution" and ev.work_id in groups_map:
            tid = ev.work_id
        elif edge is not None and edge.target_work_id in groups_map:
            tid = edge.target_work_id
        else:
            tid = None
            for cand_tid in target_order:
                if cand_tid in ev.evidence_id:
                    tid = cand_tid
                    break

        citing_wid = edge.citing_work_id if edge else (ev.work_id if ev.kind != "work_contribution" else None)
        citing_w = works_map.get(citing_wid or "")
        best_tier = min((classify_claim_tier(c) for c in linked_claims), default=4)

        if ev.kind == "honor" and linked_attrs:
            a0 = linked_attrs[0]
            ctx_label = f"{_clean_ctrl(a0.person_name or a0.person_id)}（{_clean_ctrl(a0.honor or '')}）"
        elif ev.kind == "work_contribution":
            tw_obj = works_map.get(tid or ev.work_id or "")
            ctx_label = f"代表作《{_short_work_title(tw_obj.title if tw_obj else (tid or ''))}》"
        elif citing_w is not None:
            yr = f"（{citing_w.year}）" if citing_w.year else ""
            ctx_label = f"{_short_work_title(citing_w.title, max_len=44)}{yr}"
        else:
            ctx_label = _clean_ctrl(ev.version_id or ev.work_id or "—")

        disp = ev.display_id or ev.evidence_id
        row_vm = {
            "display_id": disp,
            "anchor": disp.strip("[]"),
            "kind": ev.kind,
            "kind_zh": _EVIDENCE_KIND_ZH.get(ev.kind, ev.kind),
            "context_label": ctx_label,
            "locator_compact": _format_locator_compact(ev),
            "content_sha_short": ev.content_sha256[:10] if ev.content_sha256 else "",
            "page_sha_short": ev.locator.page_text_sha256[:10] if ev.locator.page_text_sha256 else "",
            "quote": _clean_ctrl(ev.quote),
            "source_url": _evidence_link(ev),
            "version": ev.version_id or "",
            "return_index": target_order.index(tid) + 1 if tid in target_order else None,
            "_sort_key": (best_tier, ctx_label, ev.locator.page or 9999, ev.locator.char_start or 0, disp),
        }

        bucket = groups_map[tid] if tid in groups_map else other_bucket
        if ev.kind in {"body", "visual_region", "table", "caption", "footnote"}:
            bucket["body_items"].append(row_vm)
        elif ev.kind in {"byline", "honor"}:
            bucket["honor_items"].append(row_vm)
        else:
            bucket["meta_items"].append(row_vm)

    grouped_out: list[dict[str, Any]] = []
    for idx, tid in enumerate(target_order, start=1):
        b = groups_map[tid]
        for key in ("body_items", "honor_items", "meta_items"):
            b[key].sort(key=lambda r: r["_sort_key"])
            for r in b[key]:
                r.pop("_sort_key", None)
        tw = works_map.get(tid)
        total_cnt = len(b["body_items"]) + len(b["honor_items"]) + len(b["meta_items"])
        if total_cnt == 0:
            continue
        grouped_out.append(
            {
                "group_index": idx,
                "target_work_id": tid,
                "title": _clean_ctrl(tw.title if tw else tid),
                "short_title": _short_work_title(tw.title if tw else tid),
                "total_count": total_cnt,
                "body_items": b["body_items"],
                "honor_items": b["honor_items"],
                "meta_items": b["meta_items"],
            }
        )

    other_cnt = len(other_bucket["body_items"]) + len(other_bucket["honor_items"]) + len(other_bucket["meta_items"])
    if other_cnt > 0:
        for key in ("body_items", "honor_items", "meta_items"):
            other_bucket[key].sort(key=lambda r: r["_sort_key"])
            for r in other_bucket[key]:
                r.pop("_sort_key", None)
        grouped_out.append(
            {
                "group_index": len(grouped_out) + 1,
                "target_work_id": "other",
                "title": "其他全局与辅助核验记录",
                "short_title": "其他全局记录",
                "total_count": other_cnt,
                "body_items": other_bucket["body_items"],
                "honor_items": other_bucket["honor_items"],
                "meta_items": other_bucket["meta_items"],
            }
        )
    return grouped_out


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
    discovery_data: dict[str, Any] | None = None


def classify_claim_tier(claim: Claim) -> Literal[1, 2, 3]:
    """Classify a published `Claim` into `.docx` Tiers 1, 2, or 3:
    - Tier 1 (`[E01, E02]`): direct method adoption (`adopt`), extension (`extend`),
      or standalone explicit positive evaluation of `target_work`.
    - Tier 2 (`[E03]`): dataset / weights / protocol / synthetic-data resource reuse (`reuse_resource`).
    - Tier 3 (`[E04, E05]`): filtered baseline comparisons, critiques/limitations, and background/mentions.
    """
    return tier(claim)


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
    works_map: dict[str, Work] | None = None,
    edges_map: dict[str, CitationEdge] | None = None,
    contemp_attrs_on_tier2: Sequence[PersonAttribution] = (),
) -> tuple[str, str]:
    """Construct restrained, readable `.docx` Section-3-style narrative summary with strict `[E##]` tier validation."""
    wmap = works_map or {}
    emap = edges_map or {}

    def _citing_label(cl: Claim) -> str:
        edge = emap.get(cl.edge_id)
        cw = wmap.get(edge.citing_work_id) if edge else None
        return _short_work_title(cw.title if cw else cl.subject, max_len=36)

    def _is_self(cl: Claim) -> bool:
        edge = emap.get(cl.edge_id)
        return bool(edge and edge.overlap == "self_citation")

    pos_parts: list[str] = []
    t12_edge_ids = {c.edge_id for c in [*tier1_claims, *tier2_claims]}
    short_target = _short_work_title(target_title, max_len=48)

    if tier1_claims:
        ext_t1 = [c for c in tier1_claims if not _is_self(c)]
        self_t1 = [c for c in tier1_claims if _is_self(c)]

        t1_sentences: list[str] = []
        if ext_t1:
            ext_extend = [c for c in ext_t1 if c.action == "extend"]
            ext_adopt = [c for c in ext_t1 if c.action == "adopt"]
            ext_praise_only = [
                c
                for c in ext_t1
                if c.action not in {"adopt", "extend"} and is_explicit_target_positive_evaluation(c)
            ]
            ext_eids = _select_representative_claim_eids(ext_t1, ev_map, per_claim=2, max_total=5)
            ext_eids.extend(
                eid for a in contemp_attrs_on_tier1 for eid in a.evidence_ids[:1]
            )
            sub_clauses: list[str] = []
            if ext_extend:
                names = list(dict.fromkeys(_citing_label(c) for c in ext_extend))[:4]
                praise_phrases = list(
                    dict.fromkeys(
                        f"“{c.semantics.evaluation.basis}”"
                        for c in ext_extend
                        if is_explicit_target_positive_evaluation(c)
                        and c.semantics
                        and c.semantics.evaluation
                        and c.semantics.evaluation.basis
                    )
                )[:2]
                praise_str = f"并给出{'、'.join(praise_phrases)}等显式正面评价" if praise_phrases else ""
                sub_clauses.append(
                    f"非自引研究 {'、'.join(names)} 将其作为主干框架进行结构或组件扩展改进{('，' + praise_str) if praise_str else ''}"
                )
            if ext_adopt:
                names = list(dict.fromkeys(_citing_label(c) for c in ext_adopt))[:4]
                sub_clauses.append(f"{'、'.join(names)} 直接采用其核心方法或推理组件")
            if ext_praise_only:
                names = list(dict.fromkeys(_citing_label(c) for c in ext_praise_only))[:3]
                sub_clauses.append(f"{'、'.join(names)} 给出针对该工作的显式正面评价")
            if contemp_attrs_on_tier1:
                honors_str = "、".join(
                    dict.fromkeys(
                        f"{a.person_name}（{a.honor}）" for a in contemp_attrs_on_tier1 if a.honor
                    )
                )
                sub_clauses.append(f"涉及当期在任知名学者 {honors_str} 共同署名（仅记署名参与）")
            t1_sentences.append(
                f"在本次核查样本中，《{short_target}》获得了明确的实质性方法采用、架构扩展或同行正面评价："
                + "；".join(sub_clauses)
                + _format_display_id_list(ext_eids, ev_map, limit=6)
            )
        if self_t1:
            self_names = list(dict.fromkeys(_citing_label(c) for c in self_t1))[:2]
            self_eids = _select_representative_claim_eids(self_t1, ev_map, per_claim=1, max_total=3)
            self_roles = list(dict.fromkeys(_ACTION_ZH.get(c.action, c.action) for c in self_t1))
            prefix = "另检出" if t1_sentences else f"在本次核查样本中，《{short_target}》检出"
            t1_sentences.append(
                f"{prefix}团队自引文献 {'、'.join(self_names)} 存在{'与'.join(self_roles)}记录"
                f"（已与非自引研究区分标示）{_format_display_id_list(self_eids, ev_map, limit=4)}"
            )
        pos_parts.append("；".join(t1_sentences))

    if tier2_claims:
        t2_names = list(dict.fromkeys(_citing_label(c) for c in tier2_claims))[:4]
        t2_eids = _select_representative_claim_eids(tier2_claims, ev_map, per_claim=1, max_total=4)
        t2_eids.extend(eid for a in contemp_attrs_on_tier2 for eid in a.evidence_ids[:1])
        is_resource_paper = primary_contrib_kind in {"dataset", "benchmark", "weights", "protocol", "metric"}
        qual = (
            "直接复用了该代表作发布的核心数据/基准资源"
            if is_resource_paper
            else "复用了其生成样本、配套数据或评测协议（未改动原核心方法架构）"
        )
        t2_honor_note = ""
        if contemp_attrs_on_tier2:
            h_str = "、".join(
                dict.fromkeys(f"{a.person_name}（{a.honor}）" for a in contemp_attrs_on_tier2 if a.honor)
            )
            t2_honor_note = f"（含当期知名学者 {h_str} 共同署名，仅记署名参与）"
        lead = "此外，" if pos_parts else f"在本次核查样本中，《{short_target}》"
        pos_parts.append(
            f"{lead}{'、'.join(t2_names)} 等 {len(tier2_claims)} 项记录{qual}{t2_honor_note}"
            f"{_format_display_id_list(t2_eids, ev_map, limit=5)}"
        )

    if not pos_parts:
        positive_clause = (
            f"在本次实际核查的可读全文样本范围内，《{short_target}》暂未检出直接的方法采用、"
            "架构扩展、针对目标工作的显式正面评价或配套资源复用记录。"
        )
    else:
        positive_clause = "。".join(pos_parts) + "。"

    flt_parts: list[str] = []
    if tier3_claims:
        t3_edge_ids = {c.edge_id for c in tier3_claims}
        t3_works = len(t3_edge_ids)
        t3_overlap = len(t3_edge_ids & t12_edge_ids)
        t3_only = t3_works - t3_overlap
        t3_cmp_w = len({c.edge_id for c in tier3_claims if c.action == "compare"})
        t3_insp_w = len(
            {c.edge_id for c in tier3_claims if c.semantics and (c.semantics.operation == "inspired_by" or c.semantics.purpose == "conceptual_or_methodological_inspiration")}
        )
        t3_bg_w = len(
            {
                c.edge_id
                for c in tier3_claims
                if c.action in {"background", "mention", "critique"}
                and not (c.semantics and (c.semantics.operation == "inspired_by" or c.semantics.purpose == "conceptual_or_methodological_inspiration"))
            }
        )
        role_bits: list[str] = []
        if t3_cmp_w:
            role_bits.append(f"实验基线对比 {t3_cmp_w} 篇")
        if t3_insp_w:
            role_bits.append(f"设计概念启发 {t3_insp_w} 篇")
        if t3_bg_w:
            role_bits.append(f"背景综述/局限提及 {t3_bg_w} 篇")
        role_desc = "、".join(role_bits) if role_bits else "基线对比与背景提及"
        t3_eids = _select_representative_claim_eids(tier3_claims, ev_map, per_claim=1, max_total=6)
        if t3_overlap > 0:
            flt_parts.append(
                f"过滤项方面，共有 {t3_works} 篇可读文献（{len(tier3_claims)} 条主张，含仅过滤项 {t3_only} 篇及与上述正向文献多角色重叠 {t3_overlap} 篇）"
                f"涉及{role_desc}，已按规则过滤未计入正向影响力主证据{_format_display_id_list(t3_eids, ev_map, limit=6)}"
            )
        else:
            flt_parts.append(
                f"另有 {t3_works} 篇可读文献（{len(tier3_claims)} 条主张）属于{role_desc}，"
                f"已按规则过滤未计入正向影响力主证据{_format_display_id_list(t3_eids, ev_map, limit=6)}"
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
        reason_phrase = (
            "（" + "；".join(breakdown_bits) + "）"
            if breakdown_bits
            else "（因缺少公开可读全文、书目未绑定或未检出可核验正文引用）"
        )
        flt_parts.append(
            f"{'另有' if flt_parts else '本次抽样中有'} {tier4_gap_count} 篇文献未能形成已发布用途判断{reason_phrase}，"
            f"均保留于抽样总分母而未纳入上述统计{_format_display_id_list(tier4_eids, ev_map, limit=4)}"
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
    discovery_data: dict[str, Any] | None = None,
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
        blind_set_isolation=blind_set_isolation, discovery_data=discovery_data,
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


def _repository_direction(repo: dict[str, Any]) -> str:
    return DIRECTIONS[repository_direction(repo)]


def _withdrawal_example(
    claims: Sequence[Claim], attrs: Sequence[PersonAttribution], evidence: dict[str, Evidence],
    edges: dict[str, CitationEdge], works: dict[str, Work],
) -> dict[str, Any] | None:
    """Find a first-tier case and simulate loss of one required item per evidence type."""
    def depends(record: Claim | PersonAttribution, eid: str) -> bool:
        return bool(record.support_sets) and all(eid in group for group in record.support_sets)

    for claim in claims:
        edge = edges.get(claim.edge_id)
        if not edge or edge.overlap != "no_overlap_found" or classify_claim_tier(claim) != 1:
            continue
        for attr in attrs:
            if attr.edge_id != claim.edge_id or attr.temporal_relation != "prior_or_concurrent":
                continue
            rows = []
            for kind, record in (("body", claim), ("byline", attr), ("honor", attr)):
                ev = next((e for e in evidence.values() if e.kind == kind and depends(record, e.evidence_id)), None)
                if ev:
                    rows.append(dict(ref=_badge_dicts([ev.evidence_id], evidence)[0],
                                     kind=_EVIDENCE_KIND_ZH[kind],
                                     claim=depends(claim, ev.evidence_id),
                                     attribution=depends(attr, ev.evidence_id)))
            if len(rows) == 3 and edge.citing_work_id in works:
                return dict(title=_short_work_title(works[edge.citing_work_id].title),
                            person=attr.person_name, honor=attr.honor, rows=rows)
    return None


def render_report_view_html(view: StudyReportView, *, academic: dict | None = None) -> str:
    context = _report_context(view, include_reader_links=academic is not None)
    if academic is not None:
        from .academic import compose
        context["paper"] = compose(context, view, academic)
    else:
        context["paper"] = None
    return _JINJA_ENV.get_template("report.html.j2").render(**context)


def _report_context(view: StudyReportView, *, include_reader_links: bool = False) -> dict:
    """Build a shared context for the full report and the academic edition."""
    contract = view.contract
    works_map = {w.work_id: w for w in view.works}
    versions = {v.version_id: v for v in view.versions}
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
    impact = project(bundle_for_tiers, view.ecosystem)
    pending_honors = [a for a in impact["attributions"].values()
                      if a["source_status"] != "external_record"]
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
    for rep_idx, tid in enumerate(view.selection_plan.selected_work_ids, start=1):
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
        synth_is_published = bool(synth_item is not None and synth_item.status == "published")
        synth_text = _clean_ctrl(synth_item.text) if synth_is_published else ""

        attrs_contemp_vm: list[dict[str, Any]] = []
        attrs_subseq_vm: list[dict[str, Any]] = []
        contemp_attrs_by_edge: dict[str, list[dict[str, Any]]] = {}
        subseq_attrs_by_edge: dict[str, list[dict[str, Any]]] = {}
        non_self_contemp_attr_objs_by_edge: dict[str, list[PersonAttribution]] = {}
        for att in pub_attrs:
            edge = edges_map.get(att.edge_id or "") if att.edge_id else None
            if edge is None or edge.target_work_id != tid:
                continue
            cw = works_map.get(edge.citing_work_id)
            c_title = _clean_ctrl(cw.title if cw else edge.citing_work_id)
            att_vm = {
                "edge_id": att.edge_id or "",
                "citing_title": c_title,
                "citing_short_title": _short_work_title(c_title, max_len=46),
                "citing_year": cw.year if cw else None,
                "is_self_citation": edge.overlap == "self_citation",
                "version_id": att.version_id,
                "person_name": _clean_ctrl(att.person_name or att.person_id),
                "role": att.role,
                "role_zh": _AUTHOR_ROLE_ZH.get(att.role, att.role),
                "honor": _clean_ctrl(att.honor or "—"),
                "awarded_at": impact["attributions"].get(att.attribution_id, {}).get("award_year"),
                "needs_source": impact["attributions"].get(att.attribution_id, {}).get("source_status") == "independent_source_required",
                "temporal_relation": att.temporal_relation,
                "temporal_relation_zh": _TEMPORAL_RELATION_ZH.get(att.temporal_relation, att.temporal_relation),
                "text": _clean_ctrl(att.text or ""),
                "badges": _badge_dicts(att.evidence_ids, ev_map),
            }
            if att.temporal_relation == "prior_or_concurrent":
                attrs_contemp_vm.append(att_vm)
                if att.edge_id:
                    contemp_attrs_by_edge.setdefault(att.edge_id, []).append(att_vm)
                    if edge.overlap != "self_citation":
                        non_self_contemp_attr_objs_by_edge.setdefault(att.edge_id, []).append(att)
            else:
                attrs_subseq_vm.append(att_vm)
                if att.edge_id:
                    subseq_attrs_by_edge.setdefault(att.edge_id, []).append(att_vm)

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
            c_title = _clean_ctrl(cw.title if cw else edge.citing_work_id)
            eids = [eid for grp in cl.support_sets for eid in grp] + list(cl.limiting_evidence_ids)
            prim_eids = _claim_primary_evidence_ids(cl, ev_map)
            tier_num = classify_claim_tier(cl)
            is_expl_pos = is_explicit_target_positive_evaluation(cl)
            eval_basis = (
                _clean_ctrl(cl.semantics.evaluation.basis)
                if (is_expl_pos and cl.semantics and cl.semantics.evaluation and cl.semantics.evaluation.basis)
                else ""
            )
            inline_quotes = (
                _select_inline_quotes(cl, ev_map, eval_basis=eval_basis, max_quotes=2)
                if tier_num in {1, 2}
                else []
            )
            version = next((versions[ev_map[e].version_id] for e in prim_eids
                            if e in ev_map and ev_map[e].version_id in versions), None)
            annotation = impact["claims"][cl.claim_id]
            vm_row = {
                "claim_id": cl.claim_id,
                "annotation": annotation,
                "modification": cl.semantics.modification if cl.semantics else "",
                "purpose": cl.semantics.purpose if cl.semantics else "",
                "limit_badges": _badge_dicts(annotation["limiting_evidence_ids"], ev_map),
                "read_version": f"{version.version_label}（{version.date_range.date_from}）"
                                if version and version.date_range and version.date_range.date_from == version.date_range.date_to
                                else (version.version_label if version else ""),
                "tier": tier_num,
                "edge_id": cl.edge_id,
                "citing_title": c_title,
                "citing_short_title": _short_work_title(c_title, max_len=46),
                "citing_year": cw.year if cw else None,
                "citing_work_id": edge.citing_work_id,
                "sample_group": edge.sample_group,
                "sample_group_zh": _SAMPLE_GROUP_ZH.get(edge.sample_group, edge.sample_group),
                "chronology": edge.chronology,
                "chronology_zh": _CHRONOLOGY_ZH.get(edge.chronology, edge.chronology),
                "overlap": edge.overlap,
                "overlap_zh": _OVERLAP_ZH.get(edge.overlap, edge.overlap),
                "is_self_citation": edge.overlap == "self_citation",
                "is_coauthor_overlap": edge.overlap == "coauthor_overlap",
                "action": cl.action,
                "action_zh": _ACTION_ZH.get(cl.action, cl.action),
                "sentiment": cl.sentiment,
                "sentiment_zh": _SENTIMENT_ZH.get(cl.sentiment, cl.sentiment),
                "operation": cl.semantics.operation if cl.semantics else "",
                "is_explicit_positive": is_expl_pos,
                "evaluation_basis": eval_basis,
                "semantics_zh": _localize_semantics_phrase(cl),
                "text": _clean_ctrl(cl.text),
                "scope": _clean_ctrl(cl.scope),
                "primary_badges": _badge_dicts(prim_eids, ev_map),
                "badges": _badge_dicts(eids, ev_map),
                "inline_quotes": inline_quotes,
                "inline_honors": contemp_attrs_by_edge.get(cl.edge_id, []),
                "inline_subseq_honors": subseq_attrs_by_edge.get(cl.edge_id, []),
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

        # Sort Tier 1 so external independent works always lead, followed by coauthor overlap, then self-citations
        _overlap_rank = {"no_overlap_found": 0, "unknown": 1, "coauthor_overlap": 2, "self_citation": 3}
        _action_rank = {"extend": 0, "adopt": 1, "evaluate": 2, "compare": 3}
        tier1_vm.sort(
            key=lambda r: (
                _overlap_rank.get(r["overlap"], 2),
                _action_rank.get(r["action"], 9),
                -(r["citing_year"] or 0),
                r["citing_title"],
            )
        )
        tier3_vm.sort(
            key=lambda r: (
                0 if r["action"] == "compare" else (1 if r["operation"] == "inspired_by" else 2),
                0 if r["inline_honors"] else 1,
                -(r["citing_year"] or 0),
                r["citing_title"],
            )
        )

        # Deduplicate inline honors across multiple claims from the SAME citing edge inside Tier 1/2/3
        for bucket_vm in (tier1_vm, tier2_vm, tier3_vm):
            shown_honor_edges: set[str] = set()
            for r in bucket_vm:
                if r["edge_id"] in shown_honor_edges:
                    r["inline_honors_dedup"] = []
                    r["inline_subseq_honors_dedup"] = []
                else:
                    shown_honor_edges.add(r["edge_id"])
                    r["inline_honors_dedup"] = r["inline_honors"]
                    r["inline_subseq_honors_dedup"] = r["inline_subseq_honors"]

        tier1_external_vm = [r for r in tier1_vm if not r["is_self_citation"]]
        tier1_self_vm = [r for r in tier1_vm if r["is_self_citation"]]

        # Compact per-work deduplicated contemporary honor digest (avoids repeating the same scholar boilerplate)
        contemp_scholar_counts: dict[tuple[str, str, str], int] = {}
        for att_vm in attrs_contemp_vm:
            k = (att_vm["person_name"], att_vm["honor"], str(att_vm["awarded_at"] or ""))
            contemp_scholar_counts[k] = contemp_scholar_counts.get(k, 0) + 1
        contemp_digest_parts: list[str] = []
        for (pname, htitle, award_yr), cnt in contemp_scholar_counts.items():
            yr_bit = f"，{award_yr}" if award_yr else "，授予年待核"
            cnt_bit = f"，{cnt} 篇次" if cnt > 1 else ""
            contemp_digest_parts.append(f"{pname}（{htitle}{yr_bit}{cnt_bit}）")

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
            raw_gap_reason = (
                "; ".join(row.unresolved_gaps.gap_reasons)
                or row.unresolved_gaps.stop_reason
                or row.access.status
            )
            gaps_vm.append(
                {
                    "citing_title": _clean_ctrl(row.work_identity.citing_title),
                    "citing_year": row.work_identity.citing_year,
                    "citing_work_id": row.work_identity.citing_work_id,
                    "sample_group": row.work_identity.sample_group,
                    "sample_group_zh": _SAMPLE_GROUP_ZH.get(
                        row.work_identity.sample_group, row.work_identity.sample_group
                    ),
                    "access": row.access.status,
                    "access_zh": _ACCESS_STATUS_ZH.get(row.access.status, row.access.status),
                    "binding": row.binding,
                    "binding_zh": _BINDING_STATUS_ZH.get(row.binding, row.binding),
                    "review_status": row.unresolved_gaps.review_status,
                    "review_status_zh": _REVIEW_STATUS_ZH.get(
                        row.unresolved_gaps.review_status, row.unresolved_gaps.review_status
                    ),
                    "gap_category_zh": gap_cat_zh,
                    "badges": _badge_dicts(row_eids, ev_map),
                    "reason_zh": _localize_stop_or_gap_reason(raw_gap_reason),
                }
            )

        # One example per pathway. Preserve every original claim in the appendix.
        examples = {}
        for row in tier3_vm:
            key = row["annotation"]["path"]
            if key not in {"mention", "background", "class_discussion"}:
                if key not in examples or len(row["text"]) < len(examples[key]["text"]):
                    examples[key] = row
        highlights = [examples[key] for key in (
            "inspiration", "prior_rank", "pointer", "reported_use", "joint_limit",
            "target_limit", "critique", "compare") if key in examples][:5]
        if len(highlights) < 2:
            highlights.extend([r for r in tier3_vm if r not in highlights
                               and r["annotation"]["path"] == "inspiration"][:2-len(highlights)])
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
        t_contribs_vm = [
            {
                "name": _clean_ctrl(c.name),
                "kind": c.kind,
                "kind_zh": _CONTRIB_KIND_ZH.get(c.kind, c.kind),
                "aliases": [_clean_ctrl(a) for a in (c.aliases or [])],
                "generic_mechanisms": [_clean_ctrl(g) for g in (c.generic_mechanisms or [])],
            }
            for c in t_contribs
        ]
        prim_kind = t_contribs[0].kind if t_contribs else "method"
        t12_disp, t34_disp = compute_target_tier_display_sets(tid, bundle_for_tiers)
        t1_contemp_attrs = [
            a
            for eid in dict.fromkeys(c.edge_id for c in t1_objs)
            for a in non_self_contemp_attr_objs_by_edge.get(eid, [])
        ]
        t2_contemp_attrs = [
            a
            for eid in dict.fromkeys(c.edge_id for c in t2_objs)
            for a in non_self_contemp_attr_objs_by_edge.get(eid, [])
        ]
        t_title_clean = _clean_ctrl(t_work.title if t_work else tid)
        pos_clause, flt_clause = build_tiered_executive_summary(
            target_work_id=tid,
            target_title=t_title_clean,
            primary_contrib_kind=prim_kind,
            tier1_claims=t1_objs,
            tier2_claims=t2_objs,
            tier3_claims=t3_objs,
            tier4_gap_count=len(gaps_vm),
            tier4_eids=tier4_eids,
            contemp_attrs_on_tier1=t1_contemp_attrs,
            contemp_attrs_on_tier2=t2_contemp_attrs,
            ev_map=ev_map,
            tier12_disp=t12_disp,
            tier34_disp=t34_disp,
            tier4_inaccessible_count=t4_inaccessible,
            tier4_unbound_count=t4_unbound,
            tier4_readable_bound_abstained_count=t4_readable_bound_abstained,
            works_map=works_map,
            edges_map=edges_map,
        )

        # Runners-up from selection_plan for transparent selection comparison
        runners_up_vm: list[dict[str, Any]] = []
        if sel_item is not None:
            for ru in getattr(sel_item, "nearest_runners_up", None) or []:
                if isinstance(ru, dict):
                    ru_title = _clean_ctrl(ru.get("title") or ru.get("work_id") or "")
                    ru_year = ru.get("year")
                    ru_cited = ru.get("cited_by_count")
                else:
                    ru_title = _clean_ctrl(getattr(ru, "title", "") or getattr(ru, "work_id", ""))
                    ru_year = getattr(ru, "year", None)
                    ru_cited = getattr(ru, "cited_by_count", None)
                runners_up_vm.append(
                    {
                        "title": ru_title,
                        "short_title": _short_work_title(ru_title, max_len=48),
                        "year": ru_year,
                        "cited_by_count": ru_cited,
                    }
                )

        # Objective open-access gap note for older or paywalled works (purely threshold-driven, zero hardcoding)
        gap_ratio = (len(gaps_vm) / len(view.fact_table.rows_for_target(tid))) if view.fact_table.rows_for_target(tid) else 0.0
        gap_coverage_note = ""
        if gap_ratio >= 0.30 and t4_inaccessible >= 3:
            gap_coverage_note = (
                f"注：该代表作抽样样本中有 {t4_inaccessible}/{len(view.fact_table.rows_for_target(tid))} 篇"
                f"（{round(100.0 * t4_inaccessible / len(view.fact_table.rows_for_target(tid)), 1)}%）"
                "在本次检索范围和预算下未取得可核验全文，可能存在可得性偏差；"
                "未获取全文的文献不外推其引用性质，全部保留于抽样总分母中。"
            )

        rep_sections.append(
            {
                "index": rep_idx,
                "highlights": highlights,
                "multi_role": len({c.edge_id for c in t3_objs} & (t1_edges_set | t2_edges_set)),
                "work_id": tid,
                "title": t_title_clean,
                "short_title": _short_work_title(t_title_clean, max_len=44),
                "year": t_work.year if t_work else None,
                "cited_by_count": (sel_item.selected_cited_by_count or 0) if sel_item else 0,
                "direction_candidate_count": (sel_item.candidate_count or 0) if sel_item else 0,
                "direction_name": _clean_ctrl(dir_def.name if dir_def else (sel_item.direction_id if sel_item else "")),
                "direction_basis": _clean_ctrl(dir_def.basis if dir_def else ""),
                "nearest_runners_up": runners_up_vm,
                "contributions": t_contribs_vm,
                "samples": Counter(e.sample_group for e in view.edges if e.target_work_id == tid),
                "recalled": t_funnel.get("recalled_candidates", "—"),
                "supplement_decision": t_cov.get("supplement_decision"),
                "supplement_decision_zh": _localize_supplement_decision(t_cov.get("supplement_decision")),
                "funnel": {
                    "upstream_index_total": t_funnel.get("upstream_index_total", 0),
                    "deduplicated_pool": t_funnel.get("deduplicated_pool", 0),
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
                "tier1_external_claims": tier1_external_vm,
                "tier1_self_claims": tier1_self_vm,
                "tier1_external_works": len({r["citing_work_id"] for r in tier1_external_vm}),
                "tier1_self_works": len({r["citing_work_id"] for r in tier1_self_vm}),
                "tier2_claims": tier2_vm,
                "tier3_claims": tier3_vm,
                "tier3_unique_works": len({r["citing_work_id"] for r in tier3_vm}),
                "attributions": [*attrs_contemp_vm, *attrs_subseq_vm],
                "contemp_attributions": attrs_contemp_vm,
                "contemp_unique_scholars": len(contemp_scholar_counts),
                "contemp_digest_text": "、".join(contemp_digest_parts),
                "subseq_attributions": attrs_subseq_vm,
                "gaps": gaps_vm,
                "gap_coverage_note": gap_coverage_note,
                "exclusive_disposition": t_exclusive_disp,
            }
        )

    # Selection overview & ambiguous disambiguation records
    ambiguous_works_vm: list[dict[str, Any]] = []
    for cand in getattr(view.selection_plan, "audited_candidates", None) or []:
        st = getattr(cand, "audit_status", None) if not isinstance(cand, dict) else cand.get("audit_status")
        if st == "held_ambiguous":
            c_title = _clean_ctrl(getattr(cand, "title", "") if not isinstance(cand, dict) else cand.get("title", ""))
            c_basis = getattr(cand, "audit_basis", "") if not isinstance(cand, dict) else cand.get("audit_basis", "")
            ambiguous_works_vm.append(
                {
                    "work_id": getattr(cand, "work_id", "") if not isinstance(cand, dict) else cand.get("work_id", ""),
                    "title": c_title,
                    "short_title": _short_work_title(c_title, max_len=52),
                    "year": getattr(cand, "year", None) if not isinstance(cand, dict) else cand.get("year"),
                    "cited_by_count": getattr(cand, "cited_by_count", 0) if not isinstance(cand, dict) else cand.get("cited_by_count", 0),
                    "basis_zh": _localize_audit_basis(c_basis),
                }
            )
    selection_summary = {
        "index_total": int(getattr(view.selection_plan, "index_total", 0) or 0),
        "evaluated_prefix_count": int(getattr(view.selection_plan, "evaluated_prefix_count", 0) or 0),
        "confirmed_count": int(getattr(view.selection_plan, "confirmed_count", 0) or 0),
        "held_ambiguous_count": int(getattr(view.selection_plan, "held_ambiguous_count", 0) or 0),
        "excluded_count": int(getattr(view.selection_plan, "excluded_count", 0) or 0),
        "exploratory_disclosure": _clean_ctrl(
            view.selection_plan.disclosure() if hasattr(view.selection_plan, "disclosure") else (getattr(view.selection_plan, "exploratory_disclosure", None) or "")
        ),
        "ambiguous_works": ambiguous_works_vm,
        "has_citation_count_diff": any(
            r["cited_by_count"] and r["funnel"]["upstream_index_total"] and r["cited_by_count"] != r["funnel"]["upstream_index_total"]
            for r in rep_sections
        ),
    }

    # Ecosystem view model with resolved target paper titles (no bare W-IDs)
    ecosystem_vm: dict[str, Any] | None = None
    if view.ecosystem and view.ecosystem.get("repositories"):
        enriched_repos: list[dict[str, Any]] = []
        for repo in view.ecosystem.get("repositories") or []:
            r_tid = repo.get("target_work_id") or ""
            r_tw = works_map.get(r_tid)
            r_t_title = _clean_ctrl(r_tw.title if r_tw else r_tid)
            enriched_repos.append(
                {
                    "repo_id": _clean_ctrl(repo.get("repo_id") or ""),
                    "platform": _clean_ctrl(repo.get("platform") or ""),
                    "url": _clean_ctrl(repo.get("url") or ""),
                    "category": repo.get("category") or "",
                    "category_zh": _clean_ctrl(repo.get("category_zh") or ""),
                    "direction": _repository_direction(repo),
                    "target_work_id": r_tid,
                    "target_title": r_t_title,
                    "target_short_title": _short_work_title(r_t_title, max_len=36),
                    "target_year": r_tw.year if r_tw else None,
                    "metrics_summary": _clean_ctrl(repo.get("metrics_summary") or "—"),
                    "rationale_zh": _clean_ctrl(repo.get("rationale_zh") or ""),
                }
            )
        ecosystem_vm = {
            "total_links_extracted": view.ecosystem.get("total_links_extracted", len(enriched_repos)),
            "official_artifacts_count": view.ecosystem.get("official_artifacts_count", 0),
            "community_derivatives_count": view.ecosystem.get("community_derivatives_count", 0),
            "excluded_upstream_count": view.ecosystem.get("excluded_upstream_count", 0),
            "summary_note": _clean_ctrl(view.ecosystem.get("summary_note") or ""),
            "repositories": enriched_repos,
        }

    # Grouped & compact atomic evidence appendix (100% of evidences preserved with unique `id="ev-E###"`)
    evidence_groups = _build_grouped_evidence_appendix(
        selected_target_ids=view.selection_plan.selected_work_ids,
        works_map=works_map,
        edges_map=edges_map,
        evidences=view.evidences,
        pub_claims=pub_claims,
        pub_attrs=pub_attrs,
    )

    usage_meta = view.actual_model_usage or {}
    reported_model = (
        str(usage_meta.get("primary_actual_model") or "").strip()
        or str(view.effective_model_name or "").strip()
        or contract.model.model_name
    )
    declared_model = contract.model.model_name
    usage_rows_vm: list[dict[str, Any]] = []
    usage_totals = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
    if isinstance(usage_meta.get("by_role"), dict):
        for role_name, info in usage_meta["by_role"].items():
            reqs = int(info.get("requests") or sum((info.get("models") or {}).values()))
            pt = int(info.get("prompt_tokens") or 0)
            ct = int(info.get("cached_tokens") or 0)
            ot = int(info.get("completion_tokens") or 0)
            usage_totals["requests"] += reqs
            usage_totals["prompt_tokens"] += pt
            usage_totals["cached_tokens"] += ct
            usage_totals["completion_tokens"] += ot
            models_str = "，".join(f"{mn}（{cnt} 次）" for mn, cnt in (info.get("models") or {}).items())
            usage_rows_vm.append(
                {
                    "role_name": role_name,
                    "role_zh": _MODEL_ROLE_ZH.get(role_name, role_name),
                    "models_str": models_str,
                    "requests": reqs,
                    "prompt_tokens": f"{pt:,}",
                    "cached_tokens": f"{ct:,}",
                    "completion_tokens": f"{ot:,}",
                }
            )
    usage_totals_fmt = {
        "requests": usage_totals["requests"],
        "prompt_tokens": f"{usage_totals['prompt_tokens']:,}",
        "cached_tokens": f"{usage_totals['cached_tokens']:,}",
        "completion_tokens": f"{usage_totals['completion_tokens']:,}",
    }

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

    global_summary_obj = view.coverage.get("global_summary") or {}
    honor_temporal_obj = view.coverage.get("honor_temporal_summary") or {
        "contemporaneous_attributions_total": len(contemp_attrs_global),
        "contemporaneous_unique_scholars": len({a.person_id for a in contemp_attrs_global}),
        "subsequent_or_undated_disclosures_total": len(subseq_attrs_global),
        "subsequent_or_undated_unique_scholars": len({a.person_id for a in subseq_attrs_global}),
    }

    executive_paragraphs = _build_global_executive_summary(
        scholar_name=contract.disambiguation.primary_name,
        global_summary=global_summary_obj,
        honor_temporal_summary=honor_temporal_obj,
        rep_sections=rep_sections,
        ecosystem=ecosystem_vm,
    )

    decision_highlights = _build_agent_decision_highlights(
        selection_summary=selection_summary,
        rep_sections=rep_sections,
        works_map=works_map,
        edges_map=edges_map,
        events=view.events,
        evidence_map=ev_map,
        pub_claims=pub_claims,
        pub_attrs=pub_attrs,
        coverage=view.coverage,
    )

    id_catalog_audit = view.coverage.get("identity_catalog_audit") or {}

    return dict(
        reader_links={e.display_id: _evidence_link(e) for e in view.evidences} if include_reader_links else {},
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
        usage_rows=usage_rows_vm,
        usage_totals=usage_totals_fmt,
        l4_coverage=l4_coverage,
        global_exclusive=global_exclusive,
        sample_seed=contract.citation_sampling.random_seed,
        impact=impact, pending_honors=pending_honors,
        retraction_case=_withdrawal_example(pub_claims, pub_attrs, ev_map, edges_map, works_map),
        global_summary=global_summary_obj,
        honor_temporal_summary=honor_temporal_obj,
        stratified=view.coverage.get("stratified_fact_summary"),
        event_breakdown=view.coverage.get("event_breakdown"),
        identity_policy_note=id_catalog_audit.get("policy_note", ""),
        checked_catalogs=[
            _localize_checked_catalog(cat)
            for cat in (id_catalog_audit.get("checked_catalogs") or [])
            if isinstance(cat, dict)
        ],
        executive_paragraphs=executive_paragraphs,
        selection_summary=selection_summary,
        decision_highlights=decision_highlights,
        rep_sections=rep_sections,
        evidence_groups=evidence_groups,
        evidence_total_count=len(view.evidences),
        ecosystem=ecosystem_vm,
        blind_set_isolation=view.blind_set_isolation,
        exploration=build_exploration_view(
            view.discovery_data, view.evidences, action_labels=_ACTION_ZH, overlap_labels=_OVERLAP_ZH
        ),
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
    discovery_data: dict[str, Any] | None = None,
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
        blind_set_isolation=blind_set_isolation, discovery_data=discovery_data,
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


def exploration_anchors(discovery: dict[str, Any] | None) -> set[str]:
    """Display anchors of the exploratory cohort's own evidence (`X001…`), independent of `evidence.json`."""
    view = build_exploration_view(discovery, [], action_labels=_ACTION_ZH, overlap_labels=_OVERLAP_ZH)
    return {row["anchor"] for row in view["evidence"]} if view else set()


def check_html_and_json_consistency(
    *,
    ev_bundle: EvidenceBundleExport,
    coverage_obj: dict[str, Any],
    html_text: str,
    extra_anchors: set[str] | None = None,
) -> None:
    """Verify final HTML<->JSON reference, display-ID anchor, claim text, and summary consistency.

    `extra_anchors` are the exploratory cohort's `X…` anchors. A report frozen before they existed links
    none of them; wherever one is linked it must also have its row.
    """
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
        if href_anchor in (extra_anchors or ()):
            if f'id="ev-{href_anchor}"' not in html_text:
                raise SnapshotValidationError(f"Exploration evidence {href_anchor} is linked but has no appendix row")
        elif href_anchor not in known_anchors:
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


def _bookmark_report(html_path: Path, pdf_path: Path) -> None:
    """Use the printed headings to locate sections after the browser paginates."""
    import pymupdf

    headings = re.findall(r"<h([23])\b[^>]*>(.*?)</h\1>", html_path.read_text(encoding="utf-8"), re.S)
    if not headings:
        return
    with pymupdf.open(pdf_path, filetype="pdf") as doc:
        pages = [re.sub(r"\s+", "", page.get_text()) for page in doc]
        toc = []
        start = 0
        for level, label in headings:
            title = html.unescape(re.sub(r"<[^>]*>", "", label)).strip()
            prefix = re.sub(r"\s+", "", title)[:14]
            page = next((i for i in range(start, len(pages)) if prefix in pages[i]), None)
            if page is None or (level == "3" and not toc):
                continue
            toc.append([int(level) - 1, title, page + 1])
            start = page
        if toc:
            doc.set_toc(toc)
            doc.saveIncr()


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
        if not pdf_path.is_file() or pdf_path.stat().st_size <= 512:
            return False
        _bookmark_report(html_path, pdf_path)
        return True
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
    exploration_path = sdir / "exploration.json"
    check_html_and_json_consistency(
        ev_bundle=ev_bundle,
        coverage_obj=loaded_json["coverage.json"],
        html_text=html_text,
        extra_anchors=exploration_anchors(json.loads(exploration_path.read_text(encoding="utf-8"))) if exploration_path.is_file() else None,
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

    for name in ("exploration.json", "impact.json", "acquisition.json"):
        if name not in sidecar_meta:
            continue
        data = json.loads((sdir / name).read_text(encoding="utf-8"))
        if (data.get("study_id"), data.get("snapshot_id")) != (expected_study, expected_snap):
            raise SnapshotValidationError(f"Sidecar belongs to another study or snapshot: {name}")
        if name == "exploration.json":
            from .discovery import validate_exploration
            try:
                validate_exploration(data, ev_bundle)
            except (ValueError, KeyError, TypeError) as exc:
                raise SnapshotValidationError(f"Invalid exploration: {exc}") from exc
        if name == "impact.json" and data.get("schema_version") == 1:
            eco = json.loads((sdir / "ecosystem.json").read_text(encoding="utf-8")) if "ecosystem.json" in sidecar_meta else None
            if data != project(ev_bundle, eco):
                raise SnapshotValidationError("Impact projection differs from published evidence")

    text_files_to_scan = list(REQUIRED_SNAPSHOT_FILES)
    for opt_text in ("evidence_table.csv", "ecosystem.json", "impact.json", "exploration.json", "acquisition.json"):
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
    discovery_data: dict[str, Any] | None = None,
    acquisition_trace: dict[str, Any] | None = None,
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
            blind_set_isolation=blind_set_isolation, discovery_data=discovery_data,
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

        for name, payload in (
            ("impact.json", project(evidence_bundle, ecosystem_data)),
            ("exploration.json", discovery_data),
            ("acquisition.json", {"attempts_by_edge": acquisition_trace} if acquisition_trace else None),
        ):
            if payload is not None:
                _write_json(name, {**payload, "study_id": study_id, "snapshot_id": snapshot_id})
                path = staging_dir / name
                sidecar_digest[name] = {"sha256": _file_sha256(path), "size_bytes": path.stat().st_size}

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
            raise FileExistsError(f"Refusing to replace existing snapshot {final_dir}")
        staging_dir.replace(final_dir)
        return final_dir
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise


# ---------------------------------------------------------------------------
# 5. Offline Frozen-Snapshot Report Re-Renderer (Zero Core JSON Mutation)
# ---------------------------------------------------------------------------

_FROZEN_CORE_JSON_FILES: tuple[str, ...] = (
    "input.json",
    "selection.json",
    "evidence.json",
    "coverage.json",
    "events.json",
    "ecosystem.json",
    "evidence_table.csv",
)


def load_report_view_from_snapshot(snapshot_dir: Path | str) -> tuple[StudyReportView, dict[str, Any]]:
    """Reconstruct an immutable `StudyReportView` strictly read-only from a frozen snapshot directory."""
    from .selection import RepresentativeSelectionPlan

    sdir = Path(snapshot_dir)
    if not sdir.is_dir():
        raise FileNotFoundError(f"Snapshot directory not found: {sdir}")

    input_obj = json.loads((sdir / "input.json").read_text(encoding="utf-8"))
    sel_obj = json.loads((sdir / "selection.json").read_text(encoding="utf-8"))
    ev_obj = json.loads((sdir / "evidence.json").read_text(encoding="utf-8"))
    cov_obj = json.loads((sdir / "coverage.json").read_text(encoding="utf-8"))
    events_obj = json.loads((sdir / "events.json").read_text(encoding="utf-8"))
    manifest_obj = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    eco_path = sdir / "ecosystem.json"
    eco_obj = json.loads(eco_path.read_text(encoding="utf-8")) if eco_path.is_file() else None

    study_id = str(manifest_obj["study_id"])
    snapshot_id = str(manifest_obj["snapshot_id"])
    contract = StudyInputContract.model_validate(input_obj["contract"])
    selection_plan = RepresentativeSelectionPlan.model_validate(sel_obj["selection_plan"])
    contributions = [Contribution.model_validate(c) for c in (sel_obj.get("contributions") or [])]
    ev_bundle = EvidenceBundleExport.model_validate(ev_obj)
    events = [AgentEvent.model_validate(e) for e in (events_obj.get("events") or [])]

    pub_claim_ids = [c.claim_id for c in ev_bundle.claims if c.status == "published"]
    pub_attr_ids = [a.attribution_id for a in ev_bundle.attributions if a.status == "published"]
    pub_item_ids = [r.item_id for r in ev_bundle.report_items if r.status in {"published", "fallback"}]
    edges_map = {e.edge_id: e for e in ev_bundle.edges}
    sub_pos_claim_ids = [
        c.claim_id
        for c in ev_bundle.claims
        if c.status == "published" and classify_claim_tier(c) in {1, 2}
    ]
    sub_pos_work_ids = list(
        dict.fromkeys(
            edges_map[c.edge_id].citing_work_id
            for c in ev_bundle.claims
            if c.status == "published" and classify_claim_tier(c) in {1, 2} and c.edge_id in edges_map
        )
    )
    contemp_non_self_edge_ids = {
        a.edge_id
        for a in ev_bundle.attributions
        if a.status == "published"
        and a.honor
        and a.temporal_relation == "prior_or_concurrent"
        and a.edge_id in edges_map
        and edges_map[a.edge_id].overlap != "self_citation"
    }
    notable_pos_work_ids = list(
        dict.fromkeys(
            edges_map[c.edge_id].citing_work_id
            for c in ev_bundle.claims
            if c.status == "published"
            and classify_claim_tier(c) in {1, 2}
            and c.edge_id in contemp_non_self_edge_ids
        )
    )
    publication = PublicationResult(
        claims=ev_bundle.claims,
        attributions=ev_bundle.attributions,
        report_items=ev_bundle.report_items,
        active_evidence_ids=[ev.evidence_id for ev in ev_bundle.evidence],
        removed_evidence_ids=[],
        published_claim_ids=pub_claim_ids,
        published_attribution_ids=pub_attr_ids,
        published_report_item_ids=pub_item_ids,
        all_published_ids=[*pub_claim_ids, *pub_attr_ids, *pub_item_ids],
        substantive_positive_claim_ids=sub_pos_claim_ids,
        substantive_positive_citing_work_ids=sub_pos_work_ids,
        notable_scholar_positive_citing_work_ids=notable_pos_work_ids,
    )

    view = build_report_view(
        study_id=study_id,
        snapshot_id=snapshot_id,
        contract=contract,
        selection_plan=selection_plan,
        contributions=contributions,
        coverage=cov_obj,
        works=ev_bundle.works,
        versions=ev_bundle.versions,
        edges=ev_bundle.edges,
        evidences=ev_bundle.evidence,
        publication=publication,
        events=events,
        ecosystem=eco_obj,
        effective_model_name=manifest_obj.get("effective_model_name") or manifest_obj.get("model_name"),
        effective_vision_model_name=manifest_obj.get("effective_vision_model_name"),
        actual_model_usage=manifest_obj.get("actual_model_usage"),
        blind_set_isolation=manifest_obj.get("blind_set_isolation"),
        discovery_data=json.loads((sdir / "exploration.json").read_text(encoding="utf-8"))
                       if "exploration.json" in manifest_obj.get("sidecar_files", {}) else None,
    )
    return view, manifest_obj


def rerender_snapshot_report(
    snapshot_dir: Path | str,
    *,
    export_pdf: bool = True,
    academic: dict | None = None,
    update_manifest: bool = True,
    output_html_path: Path | str | None = None,
    output_pdf_path: Path | str | None = None,
    forbidden_secrets: Sequence[str] = (),
) -> dict[str, Any]:
    """Offline re-render `report.html` and `report.pdf` from a frozen snapshot without mutating any core JSON data."""
    sdir = Path(snapshot_dir)
    pre_digests: dict[str, str] = {
        fname: _file_sha256(sdir / fname)
        for fname in _FROZEN_CORE_JSON_FILES
        if (sdir / fname).is_file()
    }

    view, manifest_obj = load_report_view_from_snapshot(sdir)
    recorded = {**manifest_obj.get("files", {}), **manifest_obj.get("sidecar_files", {})}
    for name in _FROZEN_CORE_JSON_FILES:
        if name in recorded and recorded[name]["sha256"] != pre_digests.get(name):
            raise SnapshotValidationError(f"Frozen file missing or changed: {name}")
    is_academic = academic is not None
    if is_academic and not (output_html_path or output_pdf_path):
        raise SnapshotValidationError("Academic edition requires a separate output path")
    html_str = render_report_view_html(view, academic=academic)

    ev_bundle = EvidenceBundleExport(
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
    check_html_and_json_consistency(
        ev_bundle=ev_bundle,
        coverage_obj=view.coverage,
        html_text=html_str,
        extra_anchors=exploration_anchors(view.discovery_data),
    )

    in_place = output_html_path is None and output_pdf_path is None
    target_html = Path(output_html_path) if output_html_path else (
        Path(output_pdf_path).with_suffix(".html") if output_pdf_path else sdir / "report.html"
    )
    target_pdf = Path(output_pdf_path) if output_pdf_path else target_html.with_suffix(".pdf")
    protected = {(sdir / name).resolve() for name in (*_FROZEN_CORE_JSON_FILES, "manifest.json")}
    protected.update((sdir / key).resolve() for key in recorded if key not in {"report.html", "report.pdf"})
    if not in_place:
        protected.update((sdir / name).resolve() for name in ("report.html", "report.pdf"))
    if is_academic:
        for path in (target_html, target_pdf):
            if path.resolve().is_relative_to(sdir.resolve()) or any(
                (parent / "manifest.json").is_file() and (parent / "evidence.json").is_file()
                for parent in path.resolve().parents
            ):
                raise SnapshotValidationError("Academic edition must be outside frozen snapshots")
    if target_html.resolve() == target_pdf.resolve() or protected.intersection(
        (target_html.resolve(), target_pdf.resolve())
    ):
        raise SnapshotValidationError("Output paths must be distinct and outside protected snapshot files")

    target_html.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target_html.parent) as tmp:
        stage = Path(tmp).resolve()
        staged_html = stage / "report.html"
        staged_pdf = stage / "report.pdf"
        staged_html.write_text(html_str, encoding="utf-8")
        pdf_exported = export_pdf and try_export_headless_pdf(staged_html, staged_pdf)
        if export_pdf and not pdf_exported:
            raise SnapshotValidationError("PDF export failed. Check Chrome/Edge and PyMuPDF.")
        if in_place and update_manifest and not export_pdf and (sdir / "report.pdf").exists():
            if not target_html.exists() or target_html.read_bytes() != staged_html.read_bytes():
                raise SnapshotValidationError("Use --out-html for a preview or regenerate both report files.")
        if in_place and update_manifest:
            for name in set(pre_digests) | (set(recorded) - {"report.html", "report.pdf"}):
                shutil.copyfile(sdir / name, stage / name)
            for group, file in (("files", staged_html), ("sidecar_files", staged_pdf)):
                if file.exists():
                    manifest_obj.setdefault(group, {})[file.name] = {
                        "sha256": _file_sha256(file), "size_bytes": file.stat().st_size,
                    }
            (stage / "manifest.json").write_text(
                json.dumps(manifest_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            validate_snapshot_directory(stage, forbidden_secrets=forbidden_secrets)
        if pdf_exported:
            target_pdf.parent.mkdir(parents=True, exist_ok=True)
            staged_pdf.replace(target_pdf)
        staged_html.replace(target_html)
        if in_place and update_manifest:
            (stage / "manifest.json").replace(sdir / "manifest.json")

    # Hard assertion: zero bytes changed in any frozen core JSON / CSV file
    for fname, before_sha in pre_digests.items():
        after_sha = _file_sha256(sdir / fname)
        if after_sha != before_sha:
            raise SnapshotValidationError(
                f"Frozen snapshot data file {fname} was unexpectedly modified during report re-render!"
            )

    return {
        "study_id": view.study_id,
        "snapshot_id": view.snapshot_id,
        "html_path": str(target_html),
        "html_size_bytes": target_html.stat().st_size,
        "pdf_exported": pdf_exported,
        "pdf_path": str(target_pdf) if pdf_exported else None,
        "pdf_size_bytes": target_pdf.stat().st_size if pdf_exported else 0,
        "core_files_untouched": True,
    }
