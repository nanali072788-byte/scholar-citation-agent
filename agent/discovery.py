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
from .grounding import fold_ascii
from .http_clients import normalize_doi, USER_AGENT, _openalex_work_to_paper_dict, is_offline_enforced
from .parser import parse_pdf_document
from .selection import SampledCitationRow, _row_exceeds_citation_cutoff, row_literature_type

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


def _parsed_references(ev, paths_by_sha: dict[str, Path], cache: dict) -> tuple[list | None, str, str | None]:
    """Reference entries of the PDF behind `ev`. The bytes are re-checked on every call; the parse runs once per hash."""
    digest = ev.content_sha256
    if not digest or digest not in paths_by_sha:
        return None, "missing_pdf", None
    path = paths_by_sha[digest]
    if sha256(path.read_bytes()).hexdigest() != digest:
        return None, "hash_mismatch", None
    if digest not in cache:
        try:
            cache[digest] = parse_references(parse_pdf_document(path, work_id=ev.work_id, version_id=ev.version_id))
        except Exception as exc:
            return None, "parse_failed", type(exc).__name__
    return cache[digest], "ok", None


def resolve_reference(ev, marker, paths_by_sha: dict[str, Path], cache: dict) -> tuple[Any | None, str, str | None]:
    """The one reference entry that `marker` (a number, or a surname with a year) denotes in the PDF behind `ev`.

    Returns `(entry, status, error)`. `status` is `ok`, or why nothing could be resolved: `missing_pdf`,
    `hash_mismatch`, `parse_failed`, `ambiguous_or_missing_reference`.
    """
    refs, status, error = _parsed_references(ev, paths_by_sha, cache)
    if refs is None:
        return None, status, error
    matches = [
        ref
        for ref in refs
        if (ref.ref_number,) == marker
        or (ref.first_author_surname.casefold(), ref.year_label) == (marker[0].casefold(), marker[1] if len(marker) > 1 else "")
    ]
    if len(matches) != 1:
        return None, "ambiguous_or_missing_reference", None
    return matches[0], "ok", None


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
                ref, status, error = resolve_reference(ev, marker, paths_by_sha, parsed)
                if ref is None:
                    if status != "missing_pdf":
                        lead.update(status=status, **({"error": error} if error else {}))
                    continue
                title = reference_title(ref.raw_text)
                lead.update(
                    title=title,
                    page=ref.page,
                    year=ref.base_year,
                    reference=ref.raw_text,
                    first_author=ref.first_author_surname,
                    status="pending_lookup" if title else "unresolved_title",
                )
    return leads


def _first_author_surname(name) -> str:
    """Surname of a display name such as `Yunxin Xiang` or `Y. Xiang`, folded like a parsed reference entry."""
    parts = [p for p in re.split(r"\s+", str(name or "").strip()) if p]
    if not parts:
        return ""
    return fold_ascii(re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿ'’\-]", "", parts[-1])).casefold()


def _quote_contains_marker(quote: str | None, marker) -> bool:
    """True when `quote` contains the literal citation marker recorded for a traced lead."""
    text = str(quote or "")
    if not text or not marker:
        return False
    if len(marker) == 1:
        token = str(marker[0]).strip()
        return bool(token and re.search(rf"\[\s*{re.escape(token)}\s*\]", text))
    surname, year = str(marker[0]).strip(), str(marker[1]).strip()
    if not surname or not year:
        return False
    return bool(re.search(rf"\b{re.escape(surname)}\s+et\s+al\.?\s*\(\s*{re.escape(year)}\s*\)", text, re.I))


def _title_segments(title) -> list[str]:
    """Normalized `: `-delimited segments with consecutive duplicate or truncated-prefix copies collapsed."""
    kept: list[str] = []
    for part in str(title or "").split(": "):
        key = title_key(part)
        if not key:
            continue
        if kept and (
            key == kept[-1]
            or (len(kept[-1]) >= 12 and key.startswith(kept[-1]))
            or (len(key) >= 12 and kept[-1].startswith(key))
        ):
            if len(key) > len(kept[-1]):
                kept[-1] = key
        else:
            kept.append(key)
    return kept


def _titles_match_segments(lead_title, row_title) -> bool:
    """True when deduplicated titles agree as a whole (main title through full final segment).

    Upstream titles sometimes repeat a colon-delimited subtitle (with the earlier copy truncated);
    collapsing consecutive duplicate/prefix segments absorbs that without letting distinct works
    that merely share a main title (e.g. `Part I` vs `Part II`) match on one segment.
    """
    lead_segs = _title_segments(lead_title)
    row_segs = _title_segments(row_title)
    if not lead_segs or not row_segs:
        return False
    lead_full, row_full = "".join(lead_segs), "".join(row_segs)
    if len(lead_full) < 12 or len(row_full) < 12 or lead_full != row_full:
        return False
    if len(lead_segs) > 1 and len(row_segs) > 1:
        return lead_segs[0] == row_segs[0] and lead_segs[-1] == row_segs[-1]
    return True


def reference_match(lead, row) -> tuple[bool, dict]:
    """Three-field validation of a candidate against a traced reference entry. All three must hold:

    first-author surnames are equal, the years differ by at most one, and the canonical title matches.
    """
    lead_author = str(lead.get("first_author") or "").strip().casefold()
    row_author = _first_author_surname((row.get("authors") or [""])[0])
    try:
        year_ok = lead.get("year") is not None and row.get("year") is not None and abs(int(lead["year"]) - int(row["year"])) <= 1
    except (TypeError, ValueError):
        year_ok = False
    title_ok = _titles_match_segments(lead.get("title"), row.get("title"))
    shared = _title_segments(lead.get("title")) if title_ok else []
    author_ok = bool(lead_author) and lead_author == row_author
    return author_ok and year_ok and title_ok, dict(
        first_author=row_author, author_ok=author_ok, year=row.get("year"), year_ok=year_ok, shared_title_segments=shared
    )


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
        validated, candidates = {}, []
        for raw in resp.json()["results"]:
            row = _openalex_work_to_paper_dict(raw)
            if not re.fullmatch(r"W\d+", row["id"]):
                continue
            ok, detail = reference_match(lead, row)
            candidates.append(dict(id=row["id"], three_fields_ok=ok, **detail))
            if ok:
                row["publication_date"] = raw.get("publication_date")
                validated[row["id"]] = row
        # The lookup is auditable from the persisted lead: how each candidate was judged.
        lead["lookup"] = dict(method="first_author+year_within_1+title_segment", candidates=candidates)
        if len(validated) != 1:
            return None, "ambiguous_or_missing_metadata"
        row = next(iter(validated.values()))
        lead.update(
            candidate_id=row["id"], matched_first_author=_first_author_surname(row["authors"][0]), matched_year=row["year"]
        )
        return row, "matched"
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
        # A survey or monograph reports other systems' use of the target; it is read after primary research.
        is_secondary = row_literature_type(r) != "research"
        gap = min((abs(y - r.year) for y in years), default=0) if r.year else 0
        return -int(available), int(is_secondary), -signal, -min(5, gap), r.citing_work_id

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
                parent_marker=list(lead["marker"]) if lead and lead.get("marker") else None,
            )
        )
        return "queued"

    for i in range(cap):
        for tid in plans:
            if i >= len(pending[tid]):
                continue
            lead = pending[tid][i]
            # A reserve row standing in for the traced entry must pass the same three fields.
            candidates = [
                r
                for r in queues[tid]
                if title_key(r.title) == title_key(lead["title"])
                and reference_match(lead, dict(title=r.title, year=r.year, authors=list(r.authors)))[0]
            ]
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


def validate_exploration(data, bundle, *, paths_by_sha=None):
    """Re-run publication checks against primary evidence, never secondary descriptions.

    A frozen snapshot is validated as it was adjudicated, so the L5 semantic gate stays off. A result
    discovered through a reference entry is additionally re-resolved in its parent PDF when
    `paths_by_sha` (content hash -> cached PDF) is supplied; without it the link is reported as not
    re-verified. Returns `{citing_work_id: {status, error_kind, detail}}` for the reference-sourced results.
    """
    from .contracts import CitationEdge, Claim, Evidence, PersonAttribution, WorkVersion
    from .publication import archival_publication_policy, evaluate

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
            or not _quote_contains_marker(ev.quote, lead.get("marker"))
        ):
            raise ValueError("Invalid parent for cross-paper trace")
        sources.add((edge.target_work_id, ev.evidence_id))
    policy = archival_publication_policy(
        require_l4_for_strong_claims=True, require_independent_honor_source=True, enforce_semantics_projection_consistency=True
    )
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
        shared = [e for e in bundle.evidence if e.work_id == tid] + evidence
        versions = [version] if version else []
        result = evaluate(claims, shared, policy, attributions=attrs, edges=[edge], versions=versions)
        if result.published_claim_ids != [c.claim_id for c in claims] or result.published_attribution_ids != [
            a.attribution_id for a in attrs
        ]:
            raise ValueError("Exploration publication parity failure")
    return verify_reference_links(data, parents, paths_by_sha)


def verify_reference_links(data, parents, paths_by_sha) -> dict[str, dict]:
    """Re-parse each reference-sourced exploration result's entry in its parent PDF and check the work record.

    Returns `{citing_work_id: {status, error_kind, detail}}`. `status` is `verified`, or `not_reverified`
    when the parent PDF is unavailable, so a missing cache is reported and never silently passed. A marker
    absent from the parent PDF, or an entry that contradicts the work record, raises `ValueError`.
    """
    leads = defaultdict(list)
    for lead in data["leads"]:
        leads[(lead["target_id"], lead["evidence_id"])].append(lead)
    parsed: dict = {}
    links: dict[str, dict] = {}
    for item in data["results"]:
        if item["source"] != "reference":
            continue
        cid = item["citing_work_id"]
        parent = parents[item["parent_evidence_id"]]
        candidates = leads[(item["target_id"], item["parent_evidence_id"])]
        if item.get("parent_marker") is not None:
            tied = [lead for lead in candidates if list(lead["marker"]) == list(item["parent_marker"])]
            if not tied:
                raise ValueError(f"Exploration result {cid} cites parent marker {item['parent_marker']} that no lead holds")
            candidates = tied
        marker_held = [lead for lead in candidates if _quote_contains_marker(parent.quote, lead.get("marker"))]
        if not marker_held:
            raise ValueError(
                f"Exploration parent evidence {item['parent_evidence_id']} does not contain marker for {cid}"
            )
        candidates = marker_held
        record = links[cid] = dict(status="verified", error_kind=None, detail="")
        if paths_by_sha is None:
            record.update(status="not_reverified", error_kind="cache_missing", detail="no PDF cache index; link not re-verified")
            continue
        resolved, unresolved = [], []
        for lead in candidates:
            entry, status, _error = resolve_reference(parent, tuple(lead["marker"]), paths_by_sha, parsed)
            if entry is None:
                if status == "ambiguous_or_missing_reference":
                    raise ValueError(f"Exploration reference marker {lead['marker']} not found in the parent PDF of {cid}")
                unresolved.append(status)
                continue
            resolved.append(
                reference_match(
                    dict(first_author=entry.first_author_surname, year=entry.base_year, title=reference_title(entry.raw_text) or ""),
                    dict(authors=item["work"]["authors"], year=item["work"]["year"], title=item["work"]["title"]),
                )
            )
        if any(ok for ok, _detail in resolved):
            continue
        if resolved:
            raise ValueError(f"Exploration reference link mismatch for {cid}: {[detail for _ok, detail in resolved]}")
        record.update(status="not_reverified", error_kind=unresolved[0], detail="; ".join(sorted(set(unresolved))))
    return links
