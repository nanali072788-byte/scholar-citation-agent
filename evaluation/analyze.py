"""Offline audit for the V3.2 frozen showcase study. No gold or model predictions required."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SNAP = OUT / "sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z"
TARGETS = {"W4412945617": "F5-TTS", "W2115101920": "HIS", "W3175488485": "LGESQL"}
ACTIONS = {"adopt", "extend", "reuse_resource"}
EXPLORATION_PAGE_KINDS = frozenset(
    {"body", "caption", "table", "footnote", "visual_region", "reference_entry", "byline"}
)
ARMS = ["A_restricted", "B_open_tools", "C_open_tools_with_obs"]
CONDITIONS = ["no_l4", "legacy_prompt_l4", "blind_gated_l4"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(value, message):
    if not value:
        raise ValueError(message)


def integrity(folder):
    m = read(folder / "manifest.json")
    missing = []
    for name, meta in {**m["files"], **m["sidecar_files"]}.items():
        path = folder / name
        if not path.exists() and name in ("report.html", "report.pdf"):
            missing.append(name)
            continue
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == meta["sha256"], f"Digest mismatch: {name}")
    return missing


def pick(row, *keys):
    return {key: row[key] for key in keys}


def selection_disclosure(plan):
    text = plan.get("exploratory_disclosure")
    if text:
        return text
    prefix = plan.get("evaluated_prefix_count")
    if prefix:
        return f"候选池取自 OpenAlex 作者索引按被引量降序前 {prefix} 条前缀快照，按探索性代表作选文披露，不外推被截断的年度分位。"
    return "按探索性代表作选文披露。"


def _is_tier12_claim(claim):
    if claim.get("action") in ACTIONS:
        return True
    if claim.get("sentiment") == "positive":
        ev = (claim.get("semantics") or {}).get("evaluation") or {}
        if not ev or (ev.get("polarity") == "positive" and ev.get("target") == "target_work"):
            return True
    return False


def summarize_impact(folder):
    path = folder / "impact.json"
    if not path.is_file():
        return None
    doc = read(path)
    edges = {
        eid: pick(
            e,
            "target_work_id",
            "citing_work_id",
            "exclusive_tier",
            "paths",
            "method",
            "reuse",
            "tier12",
            "explicit_target_positive",
            "limitation_flag",
            "semantic_negative",
            "chronology",
            "overlap",
        )
        for eid, e in (doc.get("edges") or {}).items()
    }
    return dict(
        schema_version=doc.get("schema_version"),
        cohort=doc.get("cohort", "formal"),
        counts=doc.get("counts") or {},
        direction_counts=doc.get("direction_counts") or {},
        labels=doc.get("labels") or {},
        edges=edges,
    )


def summarize_exploration(folder, formal_evidence):
    path = folder / "exploration.json"
    if not path.is_file():
        return None
    doc = read(path)
    require(doc.get("included_in_metrics") is False, "Exploration cohort must not enter formal metrics")
    parent_anchors = {
        ev["evidence_id"]: ev["display_id"].strip("[]")
        for ev in formal_evidence
        if ev.get("display_id")
    }
    numbered = {}
    evidence_rows = []
    results = []
    key_findings = []
    works_ids, readable_ids, bound_ids, with_claims_ids = set(), set(), set(), set()
    tier12_works = claims_total = 0
    for item in doc.get("results") or []:
        work = item.get("work") or {}
        edge = item.get("edge") or {}
        cid = str(item.get("citing_work_id") or work.get("work_id") or "")
        title = work.get("title") or cid
        target_id = item.get("target_id") or edge.get("target_work_id") or ""
        parent = parent_anchors.get(item.get("parent_evidence_id") or "")
        claims = [c for c in (item.get("claims") or []) if c.get("status") == "published"]
        cited = {
            eid
            for c in claims
            for eid in [
                *(e for group in (c.get("support_sets") or []) for e in group),
                *(c.get("limiting_evidence_ids") or []),
            ]
        }
        for ev in item.get("evidence") or []:
            eid = ev["evidence_id"]
            if eid in numbered or ev.get("kind") not in EXPLORATION_PAGE_KINDS or eid not in cited:
                continue
            anchor = f"X{len(numbered) + 1:03d}"
            numbered[eid] = anchor
            loc = ev.get("locator") or {}
            evidence_rows.append(
                dict(
                    evidence_id=eid,
                    anchor=anchor,
                    display_id=f"[{anchor}]",
                    kind=ev.get("kind"),
                    work_id=ev.get("work_id") or cid,
                    citing_title=title,
                    target_id=target_id,
                    target=TARGETS.get(target_id, target_id),
                    page=loc.get("page"),
                    quote=" ".join(str(ev.get("quote") or "").split()),
                    source_url=ev.get("source_url") or "",
                    version_id=ev.get("version_id") or "",
                    parent_anchor=parent,
                )
            )
        findings = []
        row_tier12 = False
        for c in claims:
            is_t12 = _is_tier12_claim(c)
            row_tier12 = row_tier12 or is_t12
            anchors = list(
                dict.fromkeys(
                    numbered[eid]
                    for group in (c.get("support_sets") or [])
                    for eid in group
                    if eid in numbered
                )
            )
            limiting = [numbered[eid] for eid in (c.get("limiting_evidence_ids") or []) if eid in numbered]
            finding = dict(
                claim_id=c.get("claim_id"),
                action=c.get("action"),
                sentiment=c.get("sentiment"),
                text=c.get("text") or "",
                tier12=is_t12,
                anchors=anchors,
                limiting_anchors=limiting,
            )
            findings.append(finding)
            if is_t12:
                key_findings.append(
                    dict(
                        **finding,
                        citing_work_id=cid,
                        title=title,
                        target_id=target_id,
                        target=TARGETS.get(target_id, target_id),
                        parent_anchor=parent,
                    )
                )
        if edge:
            works_ids.add(cid)
            if edge.get("access") == "ok":
                readable_ids.add(cid)
            if edge.get("binding") == "bound":
                bound_ids.add(cid)
        if claims:
            with_claims_ids.add(cid)
            tier12_works += int(row_tier12)
            claims_total += len(claims)
        results.append(
            dict(
                target_id=target_id,
                target=TARGETS.get(target_id, target_id),
                citing_work_id=cid,
                title=title,
                year=work.get("year"),
                authors=work.get("authors") or [],
                source=item.get("source") or "reserve",
                parent_anchor=parent,
                access=edge.get("access"),
                binding=edge.get("binding"),
                overlap=edge.get("overlap"),
                chronology=edge.get("chronology"),
                stop=item.get("stop"),
                tier12=row_tier12,
                findings=findings,
            )
        )
    retraction = None
    ret_path = OUT / "experiments" / f"exploration_retraction_{folder.parents[1].name}_{folder.name}.json"
    if ret_path.is_file():
        ret = read(ret_path)
        retraction = dict(
            results_tested=ret.get("results_tested", 0),
            triggers_fired=ret.get("triggers_fired", 0),
        )
    return dict(
        schema_version=doc.get("schema_version"),
        cohort=doc.get("cohort", "exploratory"),
        included_in_metrics=False,
        cap_per_target=doc.get("cap_per_target"),
        leads_count=len(doc.get("leads") or []),
        decisions=doc.get("decisions") or [],
        summary=dict(
            works=len(works_ids),
            readable=len(readable_ids),
            bound=len(bound_ids),
            with_claims=len(with_claims_ids),
            tier12=tier12_works,
            claims=claims_total,
            evidence_count=len(evidence_rows),
            key_findings=key_findings,
        ),
        results=results,
        evidence=evidence_rows,
        retraction=retraction,
    )


def summarize_acquisition(folder, coverage, formal_edge_ids=None):
    failure_reasons = Counter()
    literature_types = Counter()
    per_target = []
    for entry in coverage.get("per_representative_work") or []:
        fails = dict(entry.get("access_failure_reasons") or {})
        lits = dict(entry.get("literature_type_breakdown") or {})
        failure_reasons.update(fails)
        literature_types.update(lits)
        tid = entry["target_work_id"]
        per_target.append(
            dict(
                target_work_id=tid,
                name=TARGETS.get(tid, entry.get("target_title") or tid),
                access_failure_reasons=fails,
                literature_type_breakdown=lits,
            )
        )
    out = dict(
        failure_reasons=dict(failure_reasons),
        literature_types=dict(literature_types),
        per_target=per_target,
    )
    path = folder / "acquisition.json"
    if path.is_file():
        doc = read(path)
        attempts_by_edge = doc.get("attempts_by_edge") or {}
        formal_set = set(formal_edge_ids) if formal_edge_ids is not None else set(attempts_by_edge)
        formal_map = {eid: v for eid, v in attempts_by_edge.items() if eid in formal_set}
        stages = Counter(a.get("stage") for v in formal_map.values() for a in (v.get("attempts") or []))
        outcomes = Counter(a.get("outcome") for v in formal_map.values() for a in (v.get("attempts") or []))
        out.update(
            total_edges=len(attempts_by_edge),
            formal_edges=len(formal_map),
            exploratory_edges=len(attempts_by_edge) - len(formal_map),
            formal_attempts=sum(len(v.get("attempts") or []) for v in formal_map.values()),
            formal_stages=dict(stages),
            formal_outcomes=dict(outcomes),
        )
    return out


def experiments():
    folder = OUT / "experiments"
    harness = read(folder / "model_harness_autonomy_ablation_20261219.json")
    arms = []
    for name in ARMS:
        group = [case["arms"][name] for case in harness["cases"]]
        normal = [case["arms"][name] for case in harness["cases"] if not case["controlled_perturbation"]]
        require(len(group) == 4 and len(normal) == 3, "Unexpected harness cases")
        measured = dict(
            effective_evidence_recovered_count=sum(a["recovered_expected_evidence"] for a in group),
            attribution_errors_total=sum(a["attribution_error_count"] for a in group),
            redundant_tool_calls_on_normal_samples=sum(a["exploration_tool_call_count"] for a in normal),
            mean_rounds_all_4_cases=sum(a["rounds"] for a in group) / len(group))
        summary = harness["aggregate_by_arm"][name]
        require(all(summary[k] == v for k, v in measured.items()), name)
        # Explorer-only counts omit verifier calls, so use the recorded full ledger totals.
        arms.append(dict(measured, **pick(summary["sqlite_full_usage"], "prompt_tokens", "completion_tokens")))
    frozen = read(folder / "frozen_l4_ablation_20261218_v2.json")
    l4 = {}
    for group, summary in frozen["aggregate_by_group"].items():
        cases = [case for case in frozen["cases"] if case["group"] == group]
        require(len(cases) == summary["cases_count"], group)
        l4[group] = []
        for name in CONDITIONS:
            approved = [claim for case in cases for claim in case["arms"][name]["claims"] if claim["approved"]]
            n = sum(claim["evaluation"] is not None and claim["evaluation"]["polarity"] == "positive" and
                    claim["evaluation"]["target"] == "target_work" for claim in approved)
            require(len(approved) == summary[name]["approved_claims_total"] and
                    n == summary[name]["approved_positive_target_eval_total"], name)
            l4[group].append(n)
    targeted = read(folder / "targeted_regression_20261219.json")
    cases = [dict(wid=case["citing_work_id"], tools=case["tool_sequence"],
                  claims=[pick(a, "pages", "action", "statement_zh") for a in case["verified_claims"]
                          if a["approved"]]) for case in targeted["cases"]]
    recovery = [
        dict(wid=item["citing_work_id"], title=item["citing_title"], pages=item["expected_evidence_pages"],
             restricted_context=item["controlled_perturbation"],
             recovered=[item["arms"][name]["recovered_expected_evidence"] for name in ARMS])
        for item in harness["cases"]
    ]
    return arms, l4, cases, recovery


def audit():
    missing = integrity(SNAP)
    bundle = read(SNAP / "evidence.json")
    coverage = read(SNAP / "coverage.json")
    plans = read(SNAP / "selection.json")["sampling_plans"]
    events = read(SNAP / "events.json")["events"]
    ecosystem = read(SNAP / "ecosystem.json")
    works = {w["work_id"]: w for w in bundle["works"]}
    versions = {v["version_id"]: v for v in bundle["versions"]}
    records = {a["evidence_id"]: a for a in bundle["evidence"]}
    transitions = read(OUT / "experiments" / f"retraction_{SNAP.parents[1].name}_{SNAP.name}.json")["transitions"]
    removed = {t["removed_evidence_id"]: t for t in transitions}
    require(len(records) == len(transitions) == len(removed) == len(bundle["evidence"])
            and records.keys() == removed.keys(), "Retraction scope differs")
    # Independently evaluate OR-of-AND support sets for single-record deletions.
    for ev_id, t in removed.items():
        for rows, key, result in [("claims", "claim_id", "withdrawn_claim_ids"),
                                  ("attributions", "attribution_id", "withdrawn_attribution_ids"),
                                  ("report_items", "item_id", "withdrawn_report_item_ids")]:
            expected = {r[key] for r in bundle[rows] if r["support_sets"] and
                        all(ev_id in group for group in r["support_sets"])}
            if rows == "claims":
                expected.update(r[key] for r in bundle[rows] if ev_id in r["limiting_evidence_ids"])
            if rows == "report_items":
                expected.update(r[key] for r in bundle[rows]
                                if set(r["claim_ids"]) & set(t["withdrawn_claim_ids"])
                                or set(r["attribution_ids"]) & set(t["withdrawn_attribution_ids"]))
            require(expected == set(t[result]), f"Unexpected {result} for {ev_id}")
    evidence = {}
    for key, rec in records.items():
        require(rec["verified"] and not rec["excerpt_only"] and not rec["excluded_reason"], key)
        evidence[key] = dict(pick(rec, "display_id", "kind", "source_url", "quote", "version_id"),
                             page=rec["locator"]["page"],
                             loss=pick(removed[key], "withdrawn_claim_ids", "withdrawn_attribution_ids",
                                       "withdrawn_report_item_ids"))
    rows, counts = [], []
    for i, (target, name) in enumerate(TARGETS.items()):
        plan = plans[target]
        extra = {w["citing_work_id"] for w in plan["supplement_sample"]}
        group = []
        for edge in bundle["edges"]:
            if edge["target_work_id"] != target:
                continue
            eid, wid = edge["edge_id"], edge["citing_work_id"]
            claims = []
            for claim in bundle["claims"]:
                if claim["edge_id"] != eid:
                    continue
                require(claim["status"] == "published" and edge["binding"] == "bound", eid)
                for support in claim["support_sets"]:
                    matched = {records[k]["kind"] for k in support if records[k]["work_id"] == wid
                               and records[k]["version_id"] in edge["version_ids"]
                               and records[k]["locator"]["page"] and records[k]["source_url"]
                               and records[k]["quote"]}
                    require({"body", "reference_entry"} <= matched, claim["claim_id"])
                require(claim["support_sets"], eid)
                item = pick(claim, "claim_id", "text", "action", "sentiment",
                            "support_sets", "limiting_evidence_ids")
                item["review"] = [pick(check, "gate_action", "evaluated_subject",
                                       "evaluation_phrase_verbatim", "evaluation_subject_alignment", "reason")
                                  for check in claim["review"] if check["layer"] == "L4_semantic"
                                  and check["check_name"] == "debiased_l4_verifier"]
                claims.append(item)
            people = [pick(a, "attribution_id", "person_name", "honor", "awarded_at",
                           "temporal_relation", "evidence_ids") for a in bundle["attributions"]
                      if a["edge_id"] == eid]
            trace = [pick(ev, "sequence", "action", "source", "reason") for ev in events if ev["edge_id"] == eid]
            used = any(a["action"] in ACTIONS for a in claims)
            positive = any(a["sentiment"] == "positive" for a in claims)
            group.append(dict(pick(edge, "edge_id", "access", "binding", "chronology", "overlap", "sample_group"),
                              k=i, target=name, wid=wid, extra=wid in extra,
                              versions=[versions[v]["version_label"] for v in edge["version_ids"]],
                              claims=claims, people=people, trace=trace,
                              notable=edge["overlap"] != "self_citation" and any(
                                  a["temporal_relation"] == "prior_or_concurrent" for a in people),
                              used=used, positive=positive, tier12=used or positive,
                              **pick(works[wid], "title", "year", "authors")))
        rep = next(r for r in coverage["per_representative_work"] if r["target_work_id"] == target)
        f = rep["funnel"]
        measured = dict(selected_total_denominator=len(group), selected_supplement=sum(r["extra"] for r in group),
                        fulltext_accessible=sum(r["access"] == "ok" for r in group),
                        reference_bound=sum(r["binding"] == "bound" for r in group),
                        substantive_positive_citing_works=sum(r["tier12"] for r in group),
                        notable_scholar_positive_citing_works=sum(r["tier12"] and r["notable"] for r in group))
        require(all(f[key] == n for key, n in measured.items()), name)
        counts.append(dict(name=name, reason=plan["supplement_reason"],
                           access_failure_reasons=dict(rep.get("access_failure_reasons") or {}),
                           literature_type_breakdown=dict(rep.get("literature_type_breakdown") or {}), **f))
        rows.extend(group)
    ids = {r["wid"] for r in rows}
    require(len(ids) == len(rows) == len(bundle["edges"]), "Expected unique papers")
    blind = read(OUT / "p2_semantics/blind_material_lock_27.json")["items"]
    require(ids.isdisjoint(b["citing_work_id"] for b in blind), "Hold-out overlap")
    arms, l4, targeted, recovery = experiments()
    impact = summarize_impact(SNAP)
    one_hop = summarize_exploration(SNAP, bundle["evidence"])
    acquisition = summarize_acquisition(SNAP, coverage, {r["edge_id"] for r in rows})
    used_works = sum(r["used"] for r in rows)
    tier12_works = sum(r["tier12"] for r in rows)
    strict_tier12 = sum(
        r["tier12"] and r["chronology"] == "strict_post_publication" and r["overlap"] == "no_overlap_found"
        for r in rows
    )
    eco_summary = pick(
        ecosystem,
        "total_links_extracted",
        "official_artifacts_count",
        "community_derivatives_count",
        "excluded_upstream_count",
        "summary_note",
    )
    stats = dict(study=bundle["study_id"], snapshot=bundle["snapshot_id"], absent=missing,
                 works=counts, access=Counter(r["access"] for r in rows),
                 actions=Counter(a["action"] for a in bundle["claims"]),
                 evidence=Counter(a["kind"] for a in records.values()), retractions=len(removed),
                 claims=sum(len(r["claims"]) for r in rows), trace_events=len(events),
                 people=Counter(a["temporal_relation"] for a in bundle["attributions"]),
                 used_works=used_works, tier12_works=tier12_works,
                 strict_use=sum(r["used"] and r["chronology"] == "strict_post_publication" for r in rows),
                 strict_independent_use=sum(r["used"] and r["chronology"] == "strict_post_publication"
                                            and r["overlap"] == "no_overlap_found" for r in rows),
                 strict_tier12=strict_tier12,
                 chronology=Counter(r["chronology"] for r in rows), overlap=Counter(r["overlap"] for r in rows),
                 reviews=Counter(v["gate_action"] for r in rows for a in r["claims"] for v in a["review"]),
                 blind_total=len(blind), blind_readable=sum(bool(b["locked_material"]["readable_for_annotation"]) for b in blind),
                 ecosystem_summary=eco_summary,
                 access_failure_reasons=acquisition["failure_reasons"],
                 literature_types=acquisition["literature_types"],
                 arms=arms, l4=l4, targeted=targeted, recovery=recovery)
    require(stats["claims"] == len(bundle["claims"]), "Unlinked claims")
    global_sum = coverage.get("global_summary") or {}
    if "independent_substantive_positive_citing_works" in global_sum:
        require(tier12_works == global_sum["independent_substantive_positive_citing_works"], "Global tier12")
    if impact:
        require(impact["counts"]["all"]["tier12"] == tier12_works, "Impact all.tier12 mismatch")
        require(impact["counts"]["strict"]["tier12"] == strict_tier12, "Impact strict.tier12 mismatch")
    facts = coverage["stratified_fact_summary"]
    require(stats["strict_use"] == facts["strict_post_pub_substantive_usage_or_reuse_works"], "Chronology")
    for field, flag in [("verified_notable_coauthor_works", lambda r: r["notable"]),
                        ("substantive_usage_or_reuse_works", lambda r: r["used"]),
                        ("explicit_positive_evaluation_works", lambda r: r["positive"]),
                        ("notable_coauthor_with_substantive_positive_works",
                         lambda r: r["tier12"] and r["notable"])]:
        n = sum(flag(r) for r in rows)
        require(facts[field] == n, field)
        stats[field] = n
    repos = [pick(z, "repo_id", "url", "category_zh", "metrics_summary", "rationale_zh")
             for z in ecosystem["repositories"]]
    return dict(stats=stats, rows=rows, evidence=evidence, repos=repos,
                items={r["item_id"]: r["text"] for r in bundle["report_items"]},
                impact=impact, one_hop=one_hop, acquisition=acquisition)


def export(data, folder):
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "metrics.json").write_text(json.dumps(data["stats"], ensure_ascii=False, indent=2), encoding="utf8")
    with (folder / "claim_index.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["代表作", "施引ID", "主张ID", "用途", "情感", "主张", "支持组", "正文页码", "原文链接"])
        for r in data["rows"]:
            for a in r["claims"]:
                groups = [[data["evidence"][key] for key in s] for s in a["support_sets"]]
                body = [z for g in groups for z in g if z["kind"] == "body"]
                writer.writerow([r["target"], r["wid"], a["claim_id"], a["action"], a["sentiment"],
                                 a["text"], " OR ".join(" ".join(z["display_id"] for z in g) for g in groups),
                                 ",".join(str(z["page"]) for z in body), body[0]["source_url"]])


if __name__ == "__main__":
    data = audit()
    export(data, OUT / "evaluation")
    print(json.dumps(data["stats"], ensure_ascii=False))
