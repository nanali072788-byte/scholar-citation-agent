"""Local run catalog. Consume published Agent files, never infer findings from raw model output."""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import date
from urllib.parse import urlsplit

from evaluation.analyze import (
    OUT,
    ROOT,
    read,
    integrity,
    selection_disclosure,
    summarize_acquisition,
    summarize_exploration,
    summarize_impact,
)

CONFIG = ROOT / "agent/config/sjtu.json"
FILES = {"input.json", "selection.json", "coverage.json", "events.json", "evidence.json",
         "manifest.json", "report.html", "report.pdf", "evidence_table.csv",
         "impact.json", "exploration.json", "acquisition.json", "ecosystem.json"}
REQUIRED = {"input.json", "selection.json", "coverage.json", "events.json", "evidence.json"}
INVALID = (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError)


def defaults():
    cfg = read(CONFIG)
    sample = cfg["citation_sampling"]
    return dict(mode="preset", start=cfg["scope"]["year_from"], end=cfg["scope"]["year_to"],
                initial=sample["initial_pairs_per_work"], extra=sample["max_supplement_pairs_per_work"],
                requests=cfg["budget"]["max_llm_requests"], cutoff=cfg["scope"]["citation_cutoff_date"])


def configuration(data):
    if not isinstance(data, dict):
        raise ValueError
    if data.get("mode") == "custom":
        if data.keys() - {"mode", "homepage", "name", "english", "affiliation", "focus", "orcid", "author_id"}:
            raise ValueError

        def field(k, required=False):
            v = data.get(k, "").strip()
            if (required and not v) or len(v) > 250 or (v and not v.isprintable()):
                raise ValueError
            return v or None

        url = field("homepage", False)
        if url is not None:
            parts = urlsplit(url)
            host = (parts.hostname or "").lower().rstrip(".")
            if (
                parts.scheme not in ("https", "http")
                or not host
                or host in ("localhost", "127.0.0.1", "::1")
                or host.endswith((".local", ".internal"))
                or parts.username
                or parts.password
            ):
                raise ValueError

        raw_orcid = field("orcid", False)
        clean_orcid = None
        if raw_orcid is not None:
            cand_orc = raw_orcid.removeprefix("https://orcid.org/").removeprefix("http://orcid.org/").strip().upper()
            if not re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[0-9X]", cand_orc):
                raise ValueError
            clean_orcid = cand_orc

        raw_aid = field("author_id", False)
        if raw_aid is not None and not re.fullmatch(r"A[0-9]+", raw_aid):
            raise ValueError

        out = dict(
            preset_kind="zero_config_scholar_seed",
            name=field("name", True),
            affiliation=field("affiliation", True),
            official_homepage=url or "https://openalex.org",
            english_name=field("english"),
            research_field_hint=field("focus"),
        )
        if clean_orcid:
            out["orcid"] = clean_orcid
        if raw_aid:
            out["candidate_author_id"] = raw_aid
        return out
    if set(data) != set(defaults()) or data["mode"] != "preset":
        raise ValueError
    cfg = read(CONFIG)
    for key, lo, hi in (("start", 1900, 2100), ("end", 1900, 2100), ("initial", 1, 100),
                        ("extra", 0, 20), ("requests", 47, cfg["budget"]["max_llm_requests"])):
        if type(data[key]) is not int or not lo <= data[key] <= hi:
            raise ValueError
    cutoff = date.fromisoformat(data["cutoff"])
    if not data["start"] <= data["end"] <= cutoff.year or cutoff > date.today():
        raise ValueError
    cfg["scope"].update(year_from=data["start"], year_to=data["end"], citation_cutoff_date=cutoff.isoformat())
    q, rem = divmod(data["initial"], 3)
    cfg["citation_sampling"].update(
        initial_pairs_per_work=data["initial"], max_supplement_pairs_per_work=data["extra"],
        strata_quotas=dict(honor_lead=q + (rem >= 1), contribution_lead=q + (rem == 2), remainder_random=q))
    cfg["budget"]["max_llm_requests"] = data["requests"]
    return cfg


def catalog(root=OUT):
    for path in root.glob("*/agent/snap_*/manifest.json"):
        folder = path.parent
        study, snap = folder.parent.parent.name, folder.name
        if path.resolve() != path or not all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in (study, snap)):
            continue
        try:
            m = read(path)
            if (m["status"] != "completed" or m["study_id"] != study or m["snapshot_id"] != snap
                    or m.get("experiment_mode", "full_agent") != "full_agent"):
                continue
            names = set(m["files"]) | set(m["sidecar_files"])
            if not REQUIRED <= names or any(not re.fullmatch(r"[\w.-]+", n) or n in (".", "..")
                                            or (folder / n).is_symlink() for n in names):
                continue
            key = hashlib.sha256(f"{study}/{snap}".encode()).hexdigest()[:20]
            yield key, folder
        except INVALID:
            continue


def summary(key, folder):
    missing = integrity(folder)
    m = read(folder / "manifest.json")
    contract = read(folder / "input.json")["contract"]
    coverage = read(folder / "coverage.json")
    files = (set(m["files"]) | set(m["sidecar_files"]) | {"manifest.json"}) & FILES
    stats = coverage["stratified_fact_summary"]
    if not all(type(value) is int for value in stats.values()):
        raise ValueError("Unexpected metrics schema")
    global_sum = coverage.get("global_summary") or {}
    tier12 = global_sum.get("independent_substantive_positive_citing_works")
    if type(tier12) is not int:
        tier12 = stats["substantive_usage_or_reuse_works"]
    return dict(id=key, study=m["study_id"], snap=m["snapshot_id"], time=m["created_at"],
                name=contract["scholar_seed"]["name"], scope=contract["scope"],
                model=m.get("effective_model_name") or m.get("model_name"), schema=m["metrics_schema_version"],
                works=len(coverage["per_representative_work"]), stats=stats, tier12=tier12,
                files=sorted(files - set(missing)))


def history():
    rows, skipped = [], 0
    for key, folder in catalog():
        try:
            rows.append(summary(key, folder))
        except INVALID:
            skipped += 1
    return dict(runs=sorted(rows, key=lambda x: x["time"], reverse=True), skipped=skipped, defaults=defaults())


def pick(row, fields):
    return {k: row.get(k) for k in fields.split()}


def detail(key, folder):
    result = summary(key, folder)
    bundle = read(folder / "evidence.json")
    selection = read(folder / "selection.json")
    coverage = read(folder / "coverage.json")
    contract = read(folder / "input.json")["contract"]
    plan = selection["selection_plan"]
    result.update(sampling=contract["citation_sampling"], budget=contract["budget"]["max_llm_requests"],
                  rule=selection_disclosure(plan), directions=plan["direction_selections"],
                  contributions=selection["contributions"],
                  works=coverage["per_representative_work"],
                  titles={w["work_id"]: w["title"] for w in bundle["works"]},
                  edges=[pick(r, "edge_id target_work_id citing_work_id access review_status binding "
                                 "chronology overlap stop_reason") for r in bundle["edges"]],
                  events=[pick(r, "sequence edge_id action source gap reason judgment_delta stop_reason")
                          for r in read(folder / "events.json")["events"]],
                  evidence={r["evidence_id"]: pick(r, "display_id kind work_id version_id source_url quote")
                            | {"page": r["locator"].get("page")} for r in bundle["evidence"]},
                  impact=summarize_impact(folder),
                  one_hop=summarize_exploration(folder, bundle["evidence"]),
                  acquisition=summarize_acquisition(folder, coverage, {r["edge_id"] for r in bundle["edges"]}))
    claims = {r["claim_id"]: r for r in bundle["claims"] if r["status"] == "published"}
    people = {r["attribution_id"]: r for r in bundle["attributions"] if r["status"] == "published"}
    items = []
    for item in bundle["report_items"]:
        if item["status"] != "published" or not item["edge_id"]:
            continue
        for cid in item["claim_ids"] + item["attribution_ids"]:
            source = claims.get(cid) or people.get(cid)
            if not source or source["edge_id"] != item["edge_id"]:
                continue
            refs = list(dict.fromkeys(item["evidence_ids"] + (source.get("limiting_evidence_ids") or [])))
            if refs and all(ref in result["evidence"] for ref in refs):
                evaluation = (source.get("semantics") or {}).get("evaluation") or {}
                basis = evaluation.get("basis")
                if not basis or not any(basis in (result["evidence"][ref]["quote"] or "") for ref in refs):
                    basis = None
                items.append(pick(source, "action sentiment person_name honor awarded_at temporal_relation")
                             | dict(edge=item["edge_id"], text=item["text"], refs=refs, basis=basis))
    result["items"] = items
    return result


def progress(study, root=OUT):
    """Read only committed records. Sampling may grow once the supplement is decided."""
    db = root / study / "study.sqlite3"
    if not db.is_file() or db.resolve() != db:
        return {}
    try:
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=.2)) as conn:
            conn.row_factory = sqlite3.Row
            budget = conn.execute("SELECT used_requests, used_fulltext_fetches FROM budget_ledger "
                                  "WHERE study_id=?", (study,)).fetchone()
            if not budget:
                return {}
            last = conn.execute("SELECT role, status FROM llm_requests WHERE study_id=? "
                                "ORDER BY updated_at DESC LIMIT 1", (study,)).fetchone()
            records = conn.execute("SELECT kind, payload_json FROM records WHERE study_id=? AND "
                                   "kind IN ('edge_outcome','frozen_sampling_state') ORDER BY updated_at", (study,))
            state, done = {}, []
            for kind, payload in records:
                row = json.loads(payload)
                if kind == "frozen_sampling_state":
                    state = row
                else:
                    events = row.get("events") or []
                    done.append(pick(row["edge"], "citing_work_id access review_status")
                                | {"actions": [e["action"] for e in events[-4:]]})
            total = sum(len(p["initial_sample"]) + len(p.get("supplement_sample") or [])
                        for p in state.get("sampling_plans", {}).values())
            return dict(budget, last=dict(last) if last else None, total=total, done=len(done), recent=done[-3:][::-1],
                        targets=[w["title"] for w in state.get("target_works", {}).values()],
                        decided=state.get("supplement_decided", False))
    except (sqlite3.Error, *INVALID):
        return {}
