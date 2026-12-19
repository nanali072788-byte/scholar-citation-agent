"""Summarize the sealed selection before and after sampling. No external lookups."""
from collections import Counter
from evaluation.analyze import OUT, ROOT, SNAP, TARGETS, pick, read, require


def selection_summary(rows):
    doc = read(SNAP / "selection.json")
    selection = doc["selection_plan"]
    contract = read(SNAP / "input.json")["contract"]
    sampling = contract["citation_sampling"]
    expanded = read(ROOT / "evaluation/sjtu_expanded.json")["citation_sampling"]
    confirmed = []
    held = []
    for r in selection["audited_candidates"]:
        rec = pick(r, "work_id", "title", "year", "cited_by_count", "assigned_direction_name",
                   "audit_status", "audit_basis", "direction_rationale", "authors")
        positions = [i+1 for i, a in enumerate(r["authors"]) if a in contract["disambiguation"]["english_names"]]
        rec["position"] = positions[0] if len(positions) == 1 else None
        (confirmed if r["audit_status"] == "confirmed" else held).append(rec)
    require(len(confirmed) == selection["confirmed_count"], "Author audit mismatch")
    confirmed.sort(key=lambda w: (-w["cited_by_count"], w["work_id"]))
    by_id = {r["work_id"]: r for r in confirmed}
    actual = selection["selected_work_ids"]
    baseline = [r["work_id"] for r in selection["pure_citation_top3_baseline"]]
    require(actual == list(TARGETS), "Unexpected formal targets")
    directions = [d["direction_name"] for d in selection["direction_selections"]]
    for direction in directions:
        group = [r for r in confirmed if r["assigned_direction_name"] == direction]
        for rank, row in enumerate(group, start=1):
            row["rank"] = rank

    def compare(ids):
        return dict(ids=ids, citations=sum(by_id[i]["cited_by_count"] for i in ids),
                    directions=len({by_id[i]["assigned_direction_name"] for i in ids} - {None}),
                    formal=len(set(actual).intersection(ids)))

    exclude = {r["citing_work_id"] for r in read(OUT / "p2_semantics/blind_material_lock_27.json")["items"]}
    pool = []
    profile = []
    for k, wid in enumerate(TARGETS):
        plan = doc["sampling_plans"][wid]
        sample = [r for r in rows if r["k"] == k]
        ids = set()
        for key, stage in (("initial_sample", "initial"), ("supplement_sample", "extra"),
                           ("reserve_honor_leads", "reserve"), ("reserve_contribution_leads", "reserve"),
                           ("reserve_remainder", "reserve")):
            for paper in plan[key]:
                rid = paper["citing_work_id"]
                require(rid not in ids and rid not in exclude, "Duplicate or held-out candidate")
                ids.add(rid)
                pool.append(dict(pick(paper, "title", "year", "cited_by_count", "sample_group"),
                                 k=k, wid=rid, stage=stage, availability=paper["features"]["source_availability"]))
        require(len(ids) == plan["deduplicated_pool_count"], "Inconsistent sampling pool")
        for key, extra in [("initial_sample", False), ("supplement_sample", True)]:
            require({r["citing_work_id"] for r in plan[key]} ==
                    {r["wid"] for r in sample if r["extra"] == extra}, "Mismatched investigated papers")
        profile.append(dict(initial=Counter(r["sample_group"] for r in plan["initial_sample"]),
                            reason=plan["supplement_reason"], raw=plan["raw_recalled_count"], pool=len(ids),
                            added=sum(r["extra"] for r in sample), total=len(sample),
                            bound=sum(r["binding"] == "bound" for r in sample),
                            extra_bound=sum(r["extra"] and r["binding"] == "bound" for r in sample)))
    require(len({r["wid"] for r in pool}) == len(pool), "Cross-work duplicate in pool")
    keys = ("initial_pairs_per_work", "strata_quotas", "max_supplement_pairs_per_work")
    return dict(confirmed=confirmed, held=held, actual=compare(actual), baseline=compare(baseline),
                directions=directions, pool=pool, profile=profile, sampling=pick(sampling, *keys),
                expanded=pick(expanded, *keys))
