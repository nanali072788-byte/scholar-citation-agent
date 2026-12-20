"""Read-only projections for HTML and API consumers. Keys come from the sealed evidence bundle."""

from __future__ import annotations

from collections import Counter
import re

from .ecosystem import repository_direction
from .metrics import is_explicit_target_positive_evaluation

PATHS = {
    "extend": "方法扩展",
    "adopt": "方法采用",
    "reuse_resource": "资源或协议复用",
    "compare": "基线对照",
    "inspiration": "设计启发",
    "background": "背景综述",
    "mention": "一般提及",
    "evaluate": "显式评价",
    "critique": "局限讨论",
    "reported_use": "第三方采用线索",
    "prior_rank": "既往技术地位",
    "joint_limit": "共同方法的局限",
    "target_limit": "目标方法的局限",
    "pointer": "技术细节引述",
    "class_discussion": "同类方法讨论",
}
DIRECTIONS = {
    "official": "代表作团队发布",
    "downstream": "下游研究扩展代表作",
    "upstream": "代表作使用外部基准",
    "uncertain": "关联方向待核",
}


def tier(claim):
    if claim.action == "reuse_resource":
        return 2
    return 1 if claim.action in {"adopt", "extend"} or is_explicit_target_positive_evaluation(claim) else 3


def annotate(c, evidence):
    sem = c.semantics
    evaluation = sem.evaluation if sem else None
    body = list(
        dict.fromkeys(
            k
            for g in c.support_sets
            for k in g
            if k in evidence and evidence[k].kind == "body" and evidence[k].verified
        )
    )
    quote = " ".join(evidence[k].quote or "" for k in body)
    path, note = c.action, ""
    target = evaluation.target if evaluation else None
    if target and target != "target_work":
        note = {
            "joint_cited_works": "评价涉及多项工作，不能单独归于代表作。",
            "general_paradigm": "评价对象为一类方法。",
            "citing_own_system": "评价对象为施引方自己的系统。",
        }.get(target, "评价对象未明确指向代表作。")
    if tier(c) == 3:
        if (
            evaluation
            and evaluation.polarity in {"mixed", "negative"}
            and target in {"joint_cited_works", "target_work"}
        ):
            path = "joint_limit" if target == "joint_cited_works" else "target_limit"
        elif sem and (
            sem.operation == "inspired_by" or sem.purpose == "conceptual_or_methodological_inspiration"
        ):
            path, note = "inspiration", note + "借鉴概念或设计，未据此认定运行了目标系统。"
        elif re.search(r"第三方|转述.{0,20}(?:采用|使用)", c.text) and re.search(
            r"\b(?:uses?|adopts?|extends?|leverages?)\b", quote, re.I
        ):
            path, note = "reported_use", note + "施引方在转述其他研究，需回查原始论文。"
        elif re.search(
            r"(?:sota|state.of.the.art).{0,100}(?:before|previous)|previous.{0,40}sota", quote, re.I
        ):
            path = "prior_rank"
        elif re.search(r"refer (?:the reader )?to|see .{0,60}for details", quote, re.I):
            path = "pointer"
        elif target in {"joint_cited_works", "general_paradigm"}:
            path = "class_discussion"
    limitations = [k for k in c.limiting_evidence_ids if k in evidence and evidence[k].verified]
    if limitations:
        note += "另有限定证据，需结合对照对象或适用条件阅读。"
    return dict(
        edge_id=c.edge_id,
        claim_id=c.claim_id,
        tier=tier(c),
        action=c.action,
        path=path,
        label=PATHS.get(path, "其他语境"),
        scope=c.scope,
        semantics=sem.model_dump(mode="json") if sem else None,
        explicit_target_positive=is_explicit_target_positive_evaluation(c),
        attribution_note=note,
        body_evidence_ids=body,
        limiting_evidence_ids=limitations,
        limitation_flag=bool(limitations or c.action == "critique" or c.sentiment in {"negative", "mixed"}),
        semantic_negative=bool(evaluation and evaluation.polarity == "negative"),
        reading_text=note if target and target != "target_work" else c.text,
    )


def project(bundle, ecosystem=None):
    evidence = {e.evidence_id: e for e in bundle.evidence}
    versions = {v.version_id: v for v in bundle.versions}
    claims = {c.claim_id: annotate(c, evidence) for c in bundle.claims if c.status == "published"}
    people = {}
    for a in bundle.attributions:
        if a.status != "published" or not a.honor:
            continue
        support = [evidence[k] for k in a.evidence_ids if k in evidence]
        version = versions.get(a.version_id)
        primary = [
            ev
            for ev in support
            if ev.kind == "honor"
            and ev.verified
            and ev.source_url
            and ev.locator.kind == "web_snapshot"
            and (not version or ev.source_url.split("#")[0] != (version.source_url or "").split("#")[0])
        ]
        people[a.attribution_id] = dict(
            edge_id=a.edge_id,
            name=a.person_name,
            honor=a.honor,
            version_id=a.version_id,
            source_status="external_record" if primary else "independent_source_required",
            award_year=a.awarded_at if primary else None,
            temporal_relation=a.temporal_relation if primary else "unknown_award_date",
            source_urls=[ev.source_url for ev in primary],
            evidence_ids=a.evidence_ids,
            implies_personal_endorsement=False,
        )
    rows = {}
    for e in bundle.edges:
        cs = [c for c in claims.values() if c["edge_id"] == e.edge_id]
        rows[e.edge_id] = dict(
            target_work_id=e.target_work_id,
            citing_work_id=e.citing_work_id,
            version_ids=e.version_ids,
            overlap=e.overlap,
            chronology=e.chronology,
            access=e.access,
            binding=e.binding,
            sample_group=e.sample_group,
            claim_ids=[c["claim_id"] for c in cs],
            paths=sorted({c["path"] for c in cs}),
            exclusive_tier=min((c["tier"] for c in cs), default=4),
            attribution_ids=[i for i, a in people.items() if a["edge_id"] == e.edge_id],
            method=any(c["action"] in {"adopt", "extend"} for c in cs),
            reuse=any(c["action"] == "reuse_resource" for c in cs),
            tier12=any(c["tier"] <= 2 for c in cs),
            **{
                k: any(c[k] for c in cs)
                for k in ("explicit_target_positive", "limitation_flag", "semantic_negative")
            },
        )

    def counts(predicate):
        return {
            k: len({r["citing_work_id"] for r in rows.values() if r[k] and predicate(r)})
            for k in (
                "method",
                "reuse",
                "tier12",
                "explicit_target_positive",
                "limitation_flag",
                "semantic_negative",
            )
        }

    repos = {r["repo_key"]: repository_direction(r) for r in (ecosystem or {}).get("repositories", [])}
    return dict(
        schema_version=1,
        study_id=bundle.study_id,
        snapshot_id=bundle.snapshot_id,
        cohort="formal",
        edges=rows,
        claims=claims,
        attributions=people,
        versions={key: v.model_dump(mode="json") for key, v in versions.items()},
        repositories=repos,
        direction_counts=dict(Counter(repos.values())),
        labels=PATHS,
        counts={
            "all": counts(lambda r: True),
            "non_self": counts(lambda r: r["overlap"] != "self_citation"),
            "no_overlap": counts(lambda r: r["overlap"] == "no_overlap_found"),
            "strict": counts(
                lambda r: r["overlap"] == "no_overlap_found" and r["chronology"] == "strict_post_publication"
            ),
        },
    )
