"""Bounded one-hop exploration. Search results never substitute for primary evidence."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
import re
from typing import Any
import unicodedata

import httpx

from .bibliography import parse_references
from .http_clients import normalize_doi, USER_AGENT, _openalex_work_to_paper_dict, is_offline_enforced
from .parser import parse_pdf_document
from .selection import SampledCitationRow, _row_exceeds_citation_cutoff

# Deliberately include comparisons, failed replications and criticisms.
_RELATION = re.compile(
    r"\b(?:uses?|used|adopts?|adapt[s]?|extends?|employs?|integrates?|leverages?|"
    r"compares?|criticizes?|challenges?|replicates?|reproduces?|builds? on|"
    r"fails? to|disputes?|replaces?|evaluates?|based on|inspired by)\b",
    re.I,
)
_NUMERIC = re.compile(r"\[(\d{1,4})\]\s*(?:also |directly |explicitly )?", re.I)
_AUTHOR = re.compile(r"\b([A-Z][\w'-]+) et al\.?\s*\((\d{4}[a-z]?)\)\s*")


def title_key(title: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", title).casefold() if c.isalnum())


def identity_keys(row):
    """Hash canonical bibliographic identifiers, never labels or adjudications."""
    doi = normalize_doi(row.get("doi"))
    keys = set()
    if doi:
        keys.add("doi:" + doi)
    key = title_key(str(row.get("title") or ""))
    if len(key) >= 12:
        keys.add("title:" + key)
    for field in ("doi", "arxiv_id", "pdf_url", "checked_url", "source"):
        match = re.search(r"(?:arxiv[.:/a-z]*|^)(\d{4}\.\d{4,5})(?:v\d+)?", str(row.get(field) or ""), re.I)
        if match:
            keys.add("preprint:" + match[1])
    return {sha256(key.encode()).hexdigest() for key in keys}


def reference_signals(quote: str):
    for pattern in (_NUMERIC, _AUTHOR):
        for match in pattern.finditer(quote):
            if _RELATION.match(quote[match.end() :]):
                yield match.groups()


def reference_title(raw: str) -> str | None:
    # Abstain on unstructured or ambiguous citations rather than send a whole
    # context window to a search provider.
    m = re.search(r'[“"]([^”"]{15,300})[”"]', raw)
    if not m:
        m = re.search(r"\b(?:19|20)\d\d[a-z]?\.\s+(.{15,300}?)\.\s+(?:In |[A-Z])", raw)
    return m[1].strip(" .,") if m else None


def trace_leads(claims, edges, evidences, paths_by_sha: dict[str, Path]) -> list[dict]:
    """Follow a cited subject in the exact supported sentence, never the target reference."""
    by_id = {e.evidence_id: e for e in evidences}
    parsed, leads = {}, []
    seen = set()
    for claim in claims:
        if claim.status != "published" or edges[claim.edge_id].binding != "bound":
            continue
        edge = edges[claim.edge_id]
        for eid in dict.fromkeys(k for g in claim.support_sets for k in g):
            ev = by_id.get(eid)
            if not ev or not ev.verified or ev.kind != "body" or ev.work_id != edge.citing_work_id:
                continue
            for marker in reference_signals(ev.quote or ""):
                key = (edge.edge_id, marker)
                if key in seen:
                    continue
                seen.add(key)
                lead = dict(
                    edge_id=edge.edge_id,
                    target_id=edge.target_work_id,
                    evidence_id=eid,
                    marker=list(marker),
                    source_sha256=ev.content_sha256,
                    status="missing_pdf",
                )
                leads.append(lead)
                digest = ev.content_sha256
                if not digest or digest not in paths_by_sha:
                    continue
                if digest not in parsed:
                    try:
                        path = paths_by_sha[digest]
                        if sha256(path.read_bytes()).hexdigest() != digest:
                            lead["status"] = "hash_mismatch"
                            continue
                        doc = parse_pdf_document(path, work_id=ev.work_id, version_id=ev.version_id)
                        parsed[digest] = parse_references(doc)
                    except Exception as exc:
                        lead.update(status="parse_failed", error=type(exc).__name__)
                        continue
                matches = [
                    ref
                    for ref in parsed[digest]
                    if (ref.ref_number,) == marker
                    or (ref.first_author_surname.casefold(), ref.year_label)
                    == (marker[0].casefold(), marker[1] if len(marker) > 1 else "")
                ]
                if len(matches) != 1:
                    lead["status"] = "ambiguous_or_missing_reference"
                    continue
                ref = matches[0]
                title = reference_title(ref.raw_text)
                lead.update(
                    title=title,
                    page=ref.page,
                    year=ref.base_year,
                    reference=ref.raw_text,
                    status="pending_lookup" if title else "unresolved_title",
                )
    return leads


def _title_tokens(title: str) -> set[str]:
    cleaned = re.sub(r"[-_/]+", " ", unicodedata.normalize("NFKC", title).casefold())
    return {t for t in re.findall(r"[a-z0-9]+", cleaned) if len(t) >= 2}


def _titles_match_fuzzy(lead_title: str, row_title: str) -> bool:
    lk, rk = title_key(lead_title), title_key(row_title)
    if not lk or not rk:
        return False
    if lk == rk:
        return True
    if len(lk) < 20:
        return False
    # Handle upstream metadata glitches such as duplicated colon-delimited subtitles.
    lt, rt = _title_tokens(lead_title), _title_tokens(row_title)
    if len(lt) >= 5 and rt:
        # Normalize concatenated hyphen-dropped OCR tokens like "text-tosql" vs "text-to-sql".
        l_compact = "".join(sorted(lt))
        r_compact = "".join(sorted(rt))
        if l_compact == r_compact:
            return True
        union = lt | rt
        if union and (len(lt & rt) / len(union)) >= 0.85:
            return True
        # Check if lead_key appears cleanly inside a duplicated OpenAlex title
        # while covering nearly all unique tokens of row_title.
        if len(lt & rt) >= max(5, int(0.8 * len(rt))) and len(lt & rt) >= int(0.8 * len(lt)):
            return True
    return False


def lookup_reference(lead, *, allow_network=False, http_get=None):
    if not allow_network or is_offline_enforced():
        return None, "offline"
    params = {"search": lead["title"], "per-page": 8}
    if os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    try:
        resp = (http_get or httpx.get)(
            "https://api.openalex.org/works", params=params, headers={"User-Agent": USER_AGENT}, timeout=12
        )
        if resp.status_code != 200:
            return None, f"http_{resp.status_code}"
        exact_matches, fuzzy_matches = {}, {}
        for raw in resp.json()["results"]:
            row = _openalex_work_to_paper_dict(raw)
            if not re.fullmatch(r"W\d+", row["id"]):
                continue
            if (
                not row["authors"]
                or not row["year"]
                or (lead.get("year") and abs(lead["year"] - row["year"]) > 1)
            ):
                continue
            row["publication_date"] = raw.get("publication_date")
            if title_key(row["title"]) == title_key(lead["title"]):
                exact_matches[row["id"]] = row
            elif _titles_match_fuzzy(lead["title"], row["title"]):
                fuzzy_matches[row["id"]] = row
        matches = exact_matches or fuzzy_matches
        if len(matches) == 1:
            return next(iter(matches.values())), "matched"
        return None, "ambiguous_or_missing_metadata"
    except Exception as exc:
        return None, type(exc).__name__


def reserve_queue(plan):
    """Prefer accessible primary research works with method signals, then cover underrepresented years."""
    rows = [*plan.reserve_contribution_leads, *plan.reserve_honor_leads, *plan.reserve_remainder]
    years = [r.year for r in [*plan.initial_sample, *plan.supplement_sample] if r.year]

    def rank(r):
        f = r.features
        signal = (
            int(bool(f.alias_matches))
            + int(bool(f.contribution_leads))
            + int(any(x.lower() in {"method", "result"} for x in f.s2_intents))
        )
        available = f.source_availability in {"trusted_pdf_url", "doi_mappable_open_url"}
        is_survey = bool(re.search(r"\b(?:survey|overview|review)\b", r.title or "", re.I))
        gap = min((abs(y - r.year) for y in years), default=0) if r.year else 0
        return -int(available), int(is_survey), -signal, -min(5, gap), r.citing_work_id

    return sorted(rows, key=rank)


async def plan_exploration(
    *,
    plans,
    leads,
    raw,
    works,
    excluded,
    cutoff,
    cap,
    allow_network,
    reserve_query,
    lookup=lookup_reference,
    blocked_keys=(),
):
    """Round-robin across targets, at most cap searches and cap extra reads per target."""
    selected, log = defaultdict(list), []
    seen_ids = set(works) | set(excluded)
    seen_titles = {title_key(w.title) for w in works.values()}
    seen_keys = set(blocked_keys)
    for group in raw.values():
        for wid, paper in group.items():
            if wid in seen_ids:
                seen_keys.update(identity_keys(paper))
    queues = {t: reserve_queue(p) for t, p in plans.items()}
    pending = defaultdict(list)
    for lead in leads:
        if lead["status"] == "pending_lookup" and lead["target_id"] in plans:
            pending[lead["target_id"]].append(lead)

    def enqueue(tid, row, source, lead=None):
        wid, key = row.get("id"), title_key(row.get("title") or "")
        if wid in seen_ids or not wid or not key or key in seen_titles or seen_keys & identity_keys(row):
            return "excluded_or_duplicate"
        if not row.get("year") or _row_exceeds_citation_cutoff(row, cutoff):
            return "outside_time_window"
        seen_keys.update(identity_keys(row))
        seen_ids.add(wid)
        seen_titles.add(key)
        selected[tid].append(
            dict(
                target_id=tid,
                source=source,
                row=row,
                parent_evidence_id=lead["evidence_id"] if lead else None,
            )
        )
        return "queued"

    for i in range(cap):
        for tid in plans:
            if i >= len(pending[tid]):
                continue
            lead = pending[tid][i]
            candidates = [r for r in queues[tid] if title_key(r.title) == title_key(lead["title"])]
            if identity_keys(lead) & seen_keys:
                lead["status"] = "excluded_or_duplicate"
                continue
            if len(candidates) == 1 and candidates[0].citing_work_id in raw[tid]:
                row = raw[tid][candidates[0].citing_work_id]
            elif not allow_network or is_offline_enforced():
                lead["status"] = "offline"
                continue
            elif not reserve_query():
                lead["status"] = "query_budget"
                continue
            else:
                row, lead["status"] = await asyncio.to_thread(lookup, lead, allow_network=True)
            if row:
                lead["status"] = enqueue(tid, row, "reference", lead)
    for tid, queue in queues.items():
        for lead in pending[tid][cap:]:
            lead["status"] = "depth_cap"
        for r in queue:
            if len(selected[tid]) >= cap:
                break
            if r.citing_work_id in raw[tid]:
                enqueue(tid, raw[tid][r.citing_work_id], "reserve")
        log.append(
            dict(
                target_id=tid,
                reserve_size=len(queue),
                reference_signals=len(pending[tid]),
                queued=len(selected[tid]),
                stop="depth_cap" if len(selected[tid]) == cap else "pool_exhausted",
            )
        )
    batch = [selected[t][i] for i in range(cap) for t in plans if i < len(selected[t])]
    return dict(queue=batch, leads=leads, decisions=log)


def as_exploration_sample(item):
    row = item["row"]
    return SampledCitationRow(
        citing_work_id=row["id"],
        title=row["title"],
        year=row.get("year"),
        authors=row.get("authors") or [],
        sample_group="supplement",
        selection_rationale=item["source"],
        blind_test_eligible=False,
        dev_contact_disclosed=True,
        dev_contact_note="separate exploratory cohort",
    )


def validate_exploration(data, bundle):
    """Re-run publication checks against primary evidence, never secondary descriptions."""
    from .contracts import CitationEdge, Claim, Evidence, PersonAttribution, WorkVersion
    from .publication import PublicationPolicy, evaluate

    if data.get("included_in_metrics") is not False or data.get("cohort") != "exploratory":
        raise ValueError("Exploratory records cannot enter formal metrics")
    edges = {e.edge_id: e for e in bundle.edges}
    parents = {e.evidence_id: e for e in bundle.evidence if e.kind == "body" and e.verified}
    target_ids = {w.work_id for w in bundle.works if w.role == "target"}
    seen = {w.work_id for w in bundle.works}
    counts = defaultdict(int)
    cap = data["cap_per_target"]
    if not 1 <= cap <= 5:
        raise ValueError("Invalid exploration cap")
    sources = set()
    for lead in data["leads"]:
        edge = edges.get(lead["edge_id"])
        ev = parents.get(lead["evidence_id"])
        if (
            not edge
            or not ev
            or ev.work_id != edge.citing_work_id
            or lead["target_id"] != edge.target_work_id
            or ev.content_sha256 != lead["source_sha256"]
        ):
            raise ValueError("Invalid parent for cross-paper trace")
        sources.add((edge.target_work_id, ev.evidence_id))
    for item in data["results"]:
        tid, cid = item["target_id"], item["citing_work_id"]
        counts[tid] += 1
        if cid in seen or tid not in target_ids or counts[tid] > cap:
            raise ValueError("Exploration overlap, invalid target or exceeded cap")
        seen.add(cid)
        if item["source"] == "reference" and (tid, item["parent_evidence_id"]) not in sources:
            raise ValueError("Unlinked discovery lead")
        if item["stop"] == "budget_exhausted" and "edge" not in item:
            if item.get("claims") or item.get("attributions"):
                raise ValueError("Budget stop cannot support findings")
            continue
        edge = CitationEdge.model_validate(item["edge"])
        if (edge.target_work_id, edge.citing_work_id) != (tid, cid) or edge.blind_test_eligible:
            raise ValueError("Exploratory edge not isolated")
        claims = [Claim.model_validate(c) for c in item["claims"]]
        attrs = [PersonAttribution.model_validate(a) for a in item["attributions"]]
        if any(c.edge_id != edge.edge_id for c in [*claims, *attrs]):
            raise ValueError("Claim or attribution belongs to another edge")
        if claims and (edge.binding != "bound" or edge.access != "ok"):
            raise ValueError("Exploration requires a primary binding")
        evidence = [Evidence.model_validate(e) for e in item["evidence"]]
        version = WorkVersion.model_validate(item["version"]) if item.get("version") else None
        if version and version.work_id != cid:
            raise ValueError("Mismatched citing version")
        result = evaluate(
            claims,
            [e for e in bundle.evidence if e.work_id == tid] + evidence,
            PublicationPolicy(
                require_l4_for_strong_claims=True,
                require_independent_honor_source=True,
                enforce_semantics_projection_consistency=True,
            ),
            attributions=attrs,
            edges=[edge],
            versions=[version] if version else [],
        )
        if result.published_claim_ids != [c.claim_id for c in claims] or result.published_attribution_ids != [
            a.attribution_id for a in attrs
        ]:
            raise ValueError("Exploration publication parity failure")
