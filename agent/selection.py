"""Config-driven representative selection, LLM/fallback contribution extraction, and stratified sampling (`agent/selection.py`).

Core principles:
1. ZERO hardcoded scholar names, paper titles, or domain-specific regex hacks in Python code.
   Research-direction keyword weights & tie-break priorities live purely in `StudyInputContract`.
2. Career-tenure-aware institution disambiguation + recurring lab co-author multi-signal audit.
3. Clean 1-shot structured LLM `contribution_extractor` (with domain-general deterministic
   fallback when offline) grounded to page-1 `norm-v2` `work_contribution` Evidence.
4. Deterministic `4 + 4 + 4 = 12` stratified citation sampling (`honor_lead` + `contribution_lead`
   + `remainder_random`) with multi-label `CandidateFeatures` and 1-round recorded supplement.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field

from backend.storage import CACHE

from .audit import check_blind_test_isolation
from .contracts import (
    CitationEdge,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    SampleGroup,
    StrictModel,
    StudyInputContract,
    Work,
)
from .grounding import fold_ascii, ground_quote
from .honors import DEFAULT_HONOR_REGISTRY, HonorAuditRegistry
from .http_clients import (
    fetch_openalex_abstracts_batch,
    fetch_openalex_works_enrichment_batch,
    map_doi_to_authorized_open_urls,
    normalize_doi,
    reconstruct_openalex_abstract,
    resolve_authorized_open_pdf_url,
)
from .ledger import StudyLedger
from .llm import LLMGateway
from .metrics import SupplementDiagnosticInput
from .parser import ParsedPaperDocument
from .prompts import CONTRIBUTION_EXTRACTOR_SYSTEM_PROMPT, LEAD_SELECTOR_SYSTEM_PROMPT


def _compact_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", fold_ascii(text).lower())


def _norm_author_name(name: str) -> str:
    return " ".join(fold_ascii(name).replace(".", " ").lower().split())


def text_mentions_any_alias(text: str, aliases: Sequence[str]) -> bool:
    """Word-boundary alias check (case-sensitive for short all-caps acronyms <=4 chars to avoid English word collisions)."""
    if not text or not aliases:
        return False
    folded = fold_ascii(text)
    low = folded.lower()
    for al in aliases:
        raw_al = fold_ascii(al).strip()
        if len(raw_al) < 2:
            continue
        if raw_al.isupper() and len(raw_al) <= 4:
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(raw_al)}(?![A-Za-z0-9])", folded):
                return True
        else:
            cleaned = raw_al.lower()
            if re.search(rf"(?<![a-z0-9]){re.escape(cleaned)}(?![a-z0-9])", low):
                return True
    return False


# ---------------------------------------------------------------------------
# 1. Config-Driven Author Disambiguation & Direction Classification
# ---------------------------------------------------------------------------


class CandidateAuditRecord(StrictModel):
    work_id: str
    title: str
    year: int | None = None
    cited_by_count: int = 0
    authors: list[str] = Field(default_factory=list)
    raw_affiliations: list[str] = Field(default_factory=list)
    upstream_author_id_match: bool = False
    upstream_affiliation_match: bool = False
    audit_status: Literal[
        "confirmed",
        "held_ambiguous",
        "excluded_wrong_author",
        "excluded_out_of_window",
    ]
    matched_institution: str | None = None
    corroborating_coauthors: list[str] = Field(default_factory=list)
    audit_basis: str
    assigned_direction_id: str | None = None
    assigned_direction_name: str | None = None
    direction_rationale: str | None = None


def _match_configured_institution(
    affiliations: Sequence[str],
    year: int | None,
    contract: StudyInputContract,
) -> tuple[str | None, str | None]:
    if not affiliations:
        return None, None
    compact_affs = [_compact_alnum(a) for a in affiliations if a.strip()]
    for tenure in contract.disambiguation.known_institutions:
        if year is not None:
            if tenure.year_from is not None and year < tenure.year_from - 1:
                continue
            if tenure.year_to is not None and year > tenure.year_to + 2:
                continue
        for needle in (tenure.institution, *tenure.aliases):
            c_needle = _compact_alnum(needle)
            if len(c_needle) >= 3 and any(c_needle in ca for ca in compact_affs):
                return (
                    tenure.institution,
                    f"Matched configured institution/alias {needle!r} within tenure window "
                    f"[{tenure.year_from or '*'}..{tenure.year_to or '*'}]",
                )
    return None, None


def _match_historical_institution_before_seed(
    affiliations: Sequence[str],
    year: int | None,
    seed_min_year: int | None,
    contract: StudyInputContract,
) -> tuple[str | None, str | None]:
    """Check if a pre-seed work (`year <= seed_min_year`) belongs to a verified prior institution in `known_institutions`."""
    if not affiliations or year is None or seed_min_year is None or int(year) > seed_min_year:
        return None, None
    compact_affs = [_compact_alnum(a) for a in affiliations if a.strip()]
    for tenure in contract.disambiguation.known_institutions:
        if tenure.year_from is not None and int(year) < tenure.year_from - 1:
            continue
        for needle in (tenure.institution, *tenure.aliases):
            c_needle = _compact_alnum(needle)
            if len(c_needle) >= 3 and any(c_needle in ca for ca in compact_affs):
                return (
                    tenure.institution,
                    f"Prior verified institution {tenure.institution!r} along continuous pre-seed timeline (year {year} <= seed entry {seed_min_year}).",
                )
    return None, None


def _work_extra_direction_text(row: dict[str, Any]) -> str:
    parts: list[str] = []
    topics = row.get("topics")
    if isinstance(topics, list):
        parts.extend(str(t) for t in topics if t)
    abs_snip = row.get("abstract_snippet") or row.get("abstract")
    if isinstance(abs_snip, str) and abs_snip.strip():
        parts.append(abs_snip.strip()[:320])
    return " ".join(parts)


def classify_primary_direction(
    title: str,
    contract: StudyInputContract,
    *,
    extra_text: str = "",
) -> tuple[str | None, str | None, str]:
    """Assign a work to its primary configured research direction purely from `contract` keywords."""
    t_low = title.lower()
    dirs = contract.representative_selection.directions
    scores: dict[str, int] = {d.direction_id: 0 for d in dirs}
    priorities: dict[str, int] = {d.direction_id: d.priority for d in dirs}
    names: dict[str, str] = {d.direction_id: d.name for d in dirs}
    matched_terms: dict[str, list[str]] = {d.direction_id: [] for d in dirs}

    for d in dirs:
        term_weights: dict[str, int] = dict(d.keyword_weights)
        for kw in d.keywords:
            term_weights.setdefault(kw, 5)
        for phrase, weight in term_weights.items():
            if phrase.lower() in t_low:
                scores[d.direction_id] += int(weight)
                matched_terms[d.direction_id].append(phrase)

    if not scores:
        return None, None, "No directions configured"

    best_id = max(scores.keys(), key=lambda k: (scores[k], priorities[k], k))
    if scores[best_id] <= 0 and extra_text.strip():
        ext_low = extra_text.lower()
        for d in dirs:
            term_weights = dict(d.keyword_weights)
            for kw in d.keywords:
                term_weights.setdefault(kw, 5)
            for phrase, weight in term_weights.items():
                if phrase.lower() in ext_low:
                    scores[d.direction_id] += max(1, int(weight) // 2)
                    matched_terms[d.direction_id].append(f"topic/abstract:{phrase}")
        best_id = max(scores.keys(), key=lambda k: (scores[k], priorities[k], k))

    if scores[best_id] <= 0:
        return None, None, "No clear primary research direction signal in title"
    return (
        best_id,
        names[best_id],
        f"Primary direction terms matched ({scores[best_id]} pts): {matched_terms[best_id]}",
    )


def verify_compiled_works_graph_consistency(
    raw_works: Sequence[dict[str, Any]],
    compiled_dirs: dict[str, str],
    contract: StudyInputContract,
) -> dict[str, tuple[bool, str | None, list[str], str]]:
    """Deterministic co-author & career-timeline graph gate for zero-config LLM-compiled contracts.

    Eliminates OpenAlex common-name merged-bucket homonyms (e.g., concurrent works at a different
    university/company or missing-affiliation works that share 0 co-authors with the scholar's
    seed-institution publication graph) while preserving genuine prior academic tenures (e.g.,
    PhD/postdoc prior to `seed_min_year` or bridge-connected via shared co-authors).
    """
    target_names_norm = {
        _norm_author_name(contract.disambiguation.primary_name),
        *(_norm_author_name(n) for n in contract.disambiguation.english_names),
    }
    dir_name_by_id = {d.direction_id: d.name for d in contract.representative_selection.directions}
    seed_aff_raw = contract.scholar_seed.affiliation.strip()
    seed_compact = _compact_alnum(seed_aff_raw)
    seed_needles = [seed_compact] if seed_compact else []
    for t in contract.disambiguation.known_institutions:
        t_norms = [_compact_alnum(x) for x in (t.institution, *t.aliases) if _compact_alnum(x)]
        if seed_compact and any(seed_compact in tn or tn in seed_compact for tn in t_norms):
            for cal in t_norms:
                if len(cal) >= 3 and cal not in seed_needles:
                    seed_needles.append(cal)

    def _matches_seed_inst(affs: Sequence[str]) -> bool:
        c_affs = [_compact_alnum(a) for a in affs if a and a.strip()]
        return any(len(sn) >= 3 and any(sn in ca for ca in c_affs) for sn in seed_needles)

    seed_work_ids: set[str] = set()
    seed_coauthors: set[str] = set()
    seed_years: list[int] = []
    pass1_inst: dict[str, tuple[str | None, str | None]] = {}

    for row in raw_works:
        wid = str(row.get("id") or "")
        year = row.get("year")
        ident = row.get("identity") or {}
        affs = list(ident.get("affiliations") or [])
        author_ok = bool(ident.get("author_id_match", True))
        in_window = year is not None and contract.scope.year_from <= int(year) <= contract.scope.year_to
        inst, basis = _match_configured_institution(affs, year, contract)
        pass1_inst[wid] = (inst, basis)
        assigned_did = compiled_dirs.get(wid)
        if author_ok and in_window and isinstance(assigned_did, str) and assigned_did in dir_name_by_id:
            if _matches_seed_inst(affs):
                seed_work_ids.add(wid)
                seed_years.append(int(year))
                for a_name in row.get("authors") or []:
                    na = _norm_author_name(a_name)
                    if na and na not in target_names_norm:
                        seed_coauthors.add(na)

    # Identify external `known_institutions` that are bridge-connected to `seed_coauthors`
    bridge_connected_insts: set[str] = set()
    if seed_work_ids:
        for row in raw_works:
            wid = str(row.get("id") or "")
            assigned_did = compiled_dirs.get(wid)
            if wid in seed_work_ids or not (isinstance(assigned_did, str) and assigned_did in dir_name_by_id):
                continue
            inst, _ = pass1_inst.get(wid, (None, None))
            if inst is not None:
                if any(_norm_author_name(a) in seed_coauthors for a in (row.get("authors") or [])):
                    bridge_connected_insts.add(inst)

    seed_min_year = min(seed_years) if seed_years else None
    verdicts: dict[str, tuple[bool, str | None, list[str], str]] = {}

    for row in raw_works:
        wid = str(row.get("id") or "")
        year = row.get("year")
        authors = list(row.get("authors") or [])
        ident = row.get("identity") or {}
        affs = list(ident.get("affiliations") or [])
        inst, inst_basis = pass1_inst.get(wid, (None, None))
        shared_seed_co = [a for a in authors if _norm_author_name(a) in seed_coauthors]

        if not seed_work_ids:
            # Fallback if scholar just moved to seed institution and has 0 seed-affiliated papers yet
            if inst is not None:
                verdicts[wid] = (True, inst, shared_seed_co, inst_basis or "Matched configured institution.")
            else:
                verdicts[wid] = (False, None, shared_seed_co, f"Unverified affiliation {affs!r} with no seed-institution anchor.")
            continue

        if wid in seed_work_ids:
            verdicts[wid] = (
                True,
                inst or seed_aff_raw,
                shared_seed_co,
                "Verified seed-institution affiliation + LLM semantic direction confirmation.",
            )
        elif shared_seed_co:
            verdicts[wid] = (
                True,
                inst or seed_aff_raw,
                shared_seed_co,
                f"Co-author graph connected to seed-institution works via {shared_seed_co[:4]} + LLM confirmation.",
            )
        elif inst is not None and inst in bridge_connected_insts:
            verdicts[wid] = (
                True,
                inst,
                shared_seed_co,
                f"External tenure {inst!r} bridge-connected to seed co-author network + LLM confirmation.",
            )
        elif inst is not None and not _matches_seed_inst(affs) and seed_min_year is not None and year is not None and int(year) <= seed_min_year:
            verdicts[wid] = (
                True,
                inst,
                shared_seed_co,
                f"Prior academic tenure {inst!r} (year {year} <= seed start {seed_min_year}) + LLM confirmation.",
            )
        else:
            hist_inst, hist_basis = (
                _match_historical_institution_before_seed(affs, year, seed_min_year, contract)
                if not _matches_seed_inst(affs)
                else (None, None)
            )
            if hist_inst is not None and hist_basis is not None:
                verdicts[wid] = (True, hist_inst, shared_seed_co, hist_basis)
            else:
                verdicts[wid] = (
                    False,
                    None,
                    shared_seed_co,
                    (
                        f"Held disconnected non-seed work in common-name bucket "
                        f"(affiliations={affs!r}, year={year}, seed_start={seed_min_year}, 0 shared seed co-authors)."
                    ),
                )
    return verdicts


def _matches_seed_inst_for_audit(affs: Sequence[str], contract: StudyInputContract) -> bool:
    seed_compact = _compact_alnum(contract.scholar_seed.affiliation.strip())
    if not seed_compact:
        return False
    seed_needles = [seed_compact]
    for t in contract.disambiguation.known_institutions:
        t_norms = [_compact_alnum(x) for x in (t.institution, *t.aliases) if _compact_alnum(x)]
        if any(seed_compact in tn or tn in seed_compact for tn in t_norms):
            for cal in t_norms:
                if len(cal) >= 3 and cal not in seed_needles:
                    seed_needles.append(cal)
    c_affs = [_compact_alnum(a) for a in affs if a and a.strip()]
    return any(len(sn) >= 3 and any(sn in ca for ca in c_affs) for sn in seed_needles)


def audit_author_candidates(
    raw_works: Sequence[dict[str, Any]],
    contract: StudyInputContract,
) -> list[CandidateAuditRecord]:
    """Two-pass institution + recurring lab co-author attribution audit (or LLM-compiled + graph-verified audit)."""
    extra_seed = contract.scholar_seed.model_extra or {}
    compiled_dirs = extra_seed.get("compiled_work_directions")
    inspected_set = {str(x) for x in (extra_seed.get("compiled_inspected_work_ids") or []) if x}
    if isinstance(compiled_dirs, dict) and compiled_dirs:
        dir_name_by_id = {d.direction_id: d.name for d in contract.representative_selection.directions}
        graph_verdicts = verify_compiled_works_graph_consistency(raw_works, compiled_dirs, contract)
        audited_llm: list[CandidateAuditRecord] = []
        for row in raw_works:
            wid = str(row["id"])
            title = str(row.get("title") or "")
            year = row.get("year")
            cited = int(row.get("cited_by_count") or 0)
            authors = list(row.get("authors") or [])
            ident = row.get("identity") or {}
            affs = list(ident.get("affiliations") or [])
            author_ok = bool(ident.get("author_id_match", True))
            up_aff_ok = bool(ident.get("affiliation_match", False))
            if not author_ok:
                audited_llm.append(
                    CandidateAuditRecord(
                        work_id=wid, title=title, year=year, cited_by_count=cited, authors=authors,
                        raw_affiliations=affs, upstream_author_id_match=False, upstream_affiliation_match=up_aff_ok,
                        audit_status="excluded_wrong_author",
                        audit_basis="OpenAlex candidate_author_id did not match target author.",
                    )
                )
                continue
            if year is None or not (contract.scope.year_from <= int(year) <= contract.scope.year_to):
                audited_llm.append(
                    CandidateAuditRecord(
                        work_id=wid, title=title, year=year, cited_by_count=cited, authors=authors,
                        raw_affiliations=affs, upstream_author_id_match=True, upstream_affiliation_match=up_aff_ok,
                        audit_status="excluded_out_of_window",
                        audit_basis=f"Publication year {year} outside scope [{contract.scope.year_from}..{contract.scope.year_to}].",
                    )
                )
                continue
            assigned_did = compiled_dirs.get(wid)
            if isinstance(assigned_did, str) and assigned_did in dir_name_by_id:
                graph_ok, matched_inst, shared_co, graph_basis = graph_verdicts.get(
                    wid, (False, None, [], "Missing graph verdict.")
                )
                if graph_ok:
                    audited_llm.append(
                        CandidateAuditRecord(
                            work_id=wid, title=title, year=year, cited_by_count=cited, authors=authors,
                            raw_affiliations=affs, upstream_author_id_match=True, upstream_affiliation_match=up_aff_ok,
                            audit_status="confirmed", matched_institution=matched_inst,
                            corroborating_coauthors=shared_co,
                            audit_basis=graph_basis,
                            assigned_direction_id=assigned_did,
                            assigned_direction_name=dir_name_by_id[assigned_did],
                            direction_rationale="LLM scholar compiler semantic synthesis + deterministic graph verification.",
                        )
                    )
                else:
                    audited_llm.append(
                        CandidateAuditRecord(
                            work_id=wid, title=title, year=year, cited_by_count=cited, authors=authors,
                            raw_affiliations=affs, upstream_author_id_match=True, upstream_affiliation_match=up_aff_ok,
                            audit_status="held_ambiguous",
                            corroborating_coauthors=shared_co,
                            audit_basis=graph_basis,
                            assigned_direction_id=assigned_did,
                            assigned_direction_name=dir_name_by_id[assigned_did],
                        )
                    )
            else:
                graph_ok, matched_inst, shared_co, graph_basis = graph_verdicts.get(
                    wid, (False, None, [], "Missing graph verdict.")
                )
                dir_id, dir_name, dir_why = classify_primary_direction(
                    title, contract, extra_text=_work_extra_direction_text(row)
                )
                uninspected_inst_match = bool(inspected_set and wid not in inspected_set and matched_inst is not None)
                is_prior_verified_inst = bool(matched_inst is not None and not _matches_seed_inst_for_audit(affs, contract))
                if graph_ok and (
                    (dir_id is not None and (len(shared_co) >= 1 or uninspected_inst_match or is_prior_verified_inst))
                    or (len(shared_co) >= 1 and (matched_inst is not None or uninspected_inst_match))
                ):
                    audited_llm.append(
                        CandidateAuditRecord(
                            work_id=wid, title=title, year=year, cited_by_count=cited, authors=authors,
                            raw_affiliations=affs, upstream_author_id_match=True, upstream_affiliation_match=up_aff_ok,
                            audit_status="confirmed", matched_institution=matched_inst,
                            corroborating_coauthors=shared_co,
                            audit_basis=f"Deterministic institution/co-author graph corroboration: {graph_basis}",
                            assigned_direction_id=dir_id,
                            assigned_direction_name=dir_name,
                            direction_rationale=dir_why,
                        )
                    )
                else:
                    audited_llm.append(
                        CandidateAuditRecord(
                            work_id=wid, title=title, year=year, cited_by_count=cited, authors=authors,
                            raw_affiliations=affs, upstream_author_id_match=True, upstream_affiliation_match=up_aff_ok,
                            audit_status="held_ambiguous",
                            corroborating_coauthors=shared_co,
                            audit_basis=(
                                graph_basis
                                if not graph_ok
                                else "Not assigned by scholar compiler and lacked recurring lab co-author + direction match."
                            ),
                            assigned_direction_id=dir_id,
                            assigned_direction_name=dir_name,
                            direction_rationale=dir_why,
                        )
                    )
        return audited_llm

    target_names_norm = {
        _norm_author_name(contract.disambiguation.primary_name),
        *(_norm_author_name(n) for n in contract.disambiguation.english_names),
    }

    pass1_inst: dict[str, tuple[str | None, str | None]] = {}
    verified_coauthor_freq: dict[str, int] = {}
    for row in raw_works:
        wid = str(row["id"])
        year = row.get("year")
        ident = row.get("identity") or {}
        affs = list(ident.get("affiliations") or [])
        author_ok = bool(ident.get("author_id_match", False))
        inst, basis = _match_configured_institution(affs, year, contract)
        pass1_inst[wid] = (inst, basis)

        in_window = year is not None and contract.scope.year_from <= int(year) <= contract.scope.year_to
        if author_ok and in_window and inst is not None:
            for a_name in row.get("authors") or []:
                na = _norm_author_name(a_name)
                if na and na not in target_names_norm:
                    verified_coauthor_freq[na] = verified_coauthor_freq.get(na, 0) + 1

    recurring_lab_coauthors = {na for na, cnt in verified_coauthor_freq.items() if cnt >= 2}

    audited: list[CandidateAuditRecord] = []
    for row in raw_works:
        wid = str(row["id"])
        title = str(row.get("title") or "")
        year = row.get("year")
        cited = int(row.get("cited_by_count") or 0)
        authors = list(row.get("authors") or [])
        ident = row.get("identity") or {}
        affs = list(ident.get("affiliations") or [])
        author_ok = bool(ident.get("author_id_match", False))
        up_aff_ok = bool(ident.get("affiliation_match", False))

        corroborating = [a for a in authors if _norm_author_name(a) in recurring_lab_coauthors]
        dir_id, dir_name, dir_why = classify_primary_direction(
            title, contract, extra_text=_work_extra_direction_text(row)
        )

        if not author_ok:
            audited.append(
                CandidateAuditRecord(
                    work_id=wid, title=title, year=year, cited_by_count=cited, authors=authors,
                    raw_affiliations=affs, upstream_author_id_match=False, upstream_affiliation_match=up_aff_ok,
                    audit_status="excluded_wrong_author", corroborating_coauthors=corroborating,
                    audit_basis="OpenAlex candidate_author_id did not match target author.",
                )
            )
            continue

        if year is None or not (contract.scope.year_from <= int(year) <= contract.scope.year_to):
            audited.append(
                CandidateAuditRecord(
                    work_id=wid, title=title, year=year, cited_by_count=cited, authors=authors,
                    raw_affiliations=affs, upstream_author_id_match=True, upstream_affiliation_match=up_aff_ok,
                    audit_status="excluded_out_of_window", corroborating_coauthors=corroborating,
                    audit_basis=f"Publication year {year} outside scope [{contract.scope.year_from}..{contract.scope.year_to}].",
                )
            )
            continue

        inst, inst_basis = pass1_inst[wid]
        if inst is not None and inst_basis is not None:
            audited.append(
                CandidateAuditRecord(
                    work_id=wid, title=title, year=year, cited_by_count=cited, authors=authors,
                    raw_affiliations=affs, upstream_author_id_match=True, upstream_affiliation_match=up_aff_ok,
                    audit_status="confirmed", matched_institution=inst, corroborating_coauthors=corroborating,
                    audit_basis=inst_basis, assigned_direction_id=dir_id, assigned_direction_name=dir_name,
                    direction_rationale=dir_why,
                )
            )
            continue

        if len(corroborating) >= 2 and dir_id is not None:
            audited.append(
                CandidateAuditRecord(
                    work_id=wid, title=title, year=year, cited_by_count=cited, authors=authors,
                    raw_affiliations=affs, upstream_author_id_match=True, upstream_affiliation_match=up_aff_ok,
                    audit_status="confirmed", matched_institution=None, corroborating_coauthors=corroborating,
                    audit_basis=f"Multi-signal corroboration: {len(corroborating)} recurring lab co-authors ({corroborating[:4]}) + direction ({dir_name}).",
                    assigned_direction_id=dir_id, assigned_direction_name=dir_name, direction_rationale=dir_why,
                )
            )
        else:
            reason_tag = (
                f"Unrecognized affiliation {affs!r} with insufficient lab co-author overlap ({len(corroborating)})"
                if affs
                else f"Missing affiliation string with only {len(corroborating)} recurring lab co-author(s)"
            )
            audited.append(
                CandidateAuditRecord(
                    work_id=wid, title=title, year=year, cited_by_count=cited, authors=authors,
                    raw_affiliations=affs, upstream_author_id_match=True, upstream_affiliation_match=up_aff_ok,
                    audit_status="held_ambiguous", corroborating_coauthors=corroborating,
                    audit_basis=reason_tag, assigned_direction_id=dir_id, assigned_direction_name=dir_name,
                    direction_rationale=dir_why,
                )
            )
    return audited


# ---------------------------------------------------------------------------
# 2. Representative Work Selection & Contribution Extraction
# ---------------------------------------------------------------------------


class DirectionSelectionSummary(StrictModel):
    direction_id: str
    direction_name: str
    basis: str
    candidate_count: int
    selected_work_id: str | None = None
    selected_title: str | None = None
    selected_cited_by_count: int | None = None
    selection_reason: str
    nearest_runners_up: list[dict[str, Any]] = Field(default_factory=list)
    gap_notice: str | None = None


_EXPLORATORY_DISCLOSURE = (
    "候选池取自 OpenAlex 作者索引按被引量降序前 {prefix} 条前缀快照，按探索性代表作选文披露，不外推被截断的年度分位。"
)


class RepresentativeSelectionPlan(StrictModel):
    # Unset on plans written after V3.1; the text is rebuilt from `evaluated_prefix_count` so it cannot drift.
    exploratory_disclosure: str | None = None
    index_total: int
    evaluated_prefix_count: int
    confirmed_count: int
    held_ambiguous_count: int
    excluded_count: int
    pure_citation_top3_baseline: list[dict[str, Any]] = Field(default_factory=list)
    direction_selections: list[DirectionSelectionSummary] = Field(default_factory=list)
    selected_work_ids: list[str] = Field(default_factory=list)
    audited_candidates: list[CandidateAuditRecord] = Field(default_factory=list)

    def disclosure(self) -> str:
        """The disclosure naming the audited prefix length.

        V3.1 froze the text with a hard-coded "前 50 条" next to `evaluated_prefix_count=64`; such a plan
        is rebuilt from its own count, a plan with a custom text keeps it.
        """
        if self.exploratory_disclosure and "前 50 条" not in self.exploratory_disclosure:
            return self.exploratory_disclosure
        return _EXPLORATORY_DISCLOSURE.format(prefix=self.evaluated_prefix_count)


def select_representative_works(
    audited: Sequence[CandidateAuditRecord],
    contract: StudyInputContract,
    *,
    index_total: int,
) -> RepresentativeSelectionPlan:
    """Select top-quota confirmed representative works per configured direction."""
    confirmed_raw = [c for c in audited if c.audit_status == "confirmed"]
    by_norm_title: dict[str, CandidateAuditRecord] = {}
    for rec in sorted(confirmed_raw, key=lambda r: (-r.cited_by_count, r.work_id)):
        t_key = _compact_alnum(rec.title.split(":", 1)[0]) if len(rec.title) > 25 else _compact_alnum(rec.title)
        if len(t_key) < 12:
            t_key = _compact_alnum(rec.title)
        by_norm_title.setdefault(t_key, rec)

    confirmed = sorted(by_norm_title.values(), key=lambda r: (-r.cited_by_count, r.work_id))
    pure_top3 = [
        {
            "work_id": c.work_id,
            "title": c.title,
            "year": c.year,
            "cited_by_count": c.cited_by_count,
            "direction_id": c.assigned_direction_id,
            "direction_name": c.assigned_direction_name,
        }
        for c in confirmed[:3]
    ]

    quota = contract.representative_selection.per_direction_quota
    direction_summaries: list[DirectionSelectionSummary] = []
    selected_ids: list[str] = []

    for d_cfg in contract.representative_selection.directions:
        pool = sorted(
            [c for c in confirmed if c.assigned_direction_id == d_cfg.direction_id],
            key=lambda r: (-r.cited_by_count, r.work_id),
        )
        if not pool:
            direction_summaries.append(
                DirectionSelectionSummary(
                    direction_id=d_cfg.direction_id,
                    direction_name=d_cfg.name,
                    basis=d_cfg.basis,
                    candidate_count=0,
                    selection_reason="该方向在当前已核实前缀候选池中无匹配作品。",
                    gap_notice=f"Empty direction pool for {d_cfg.name}",
                )
            )
            continue

        chosen = pool[:quota]
        runners_up = pool[quota : quota + 3]
        top_pick = chosen[0]
        selected_ids.extend(ch.work_id for ch in chosen)
        runner_desc = (
            f"近邻落选项为 {runners_up[0].work_id}《{runners_up[0].title}》（被引 {runners_up[0].cited_by_count}）"
            if runners_up
            else "该方向候选池无其余近邻落选项"
        )
        direction_summaries.append(
            DirectionSelectionSummary(
                direction_id=d_cfg.direction_id,
                direction_name=d_cfg.name,
                basis=d_cfg.basis,
                candidate_count=len(pool),
                selected_work_id=top_pick.work_id,
                selected_title=top_pick.title,
                selected_cited_by_count=top_pick.cited_by_count,
                selection_reason=(
                    f"在已确认归属的 {len(pool)} 篇「{d_cfg.name}」候选中按同源 OpenAlex 被引数降序排列居首"
                    f"（被引 {top_pick.cited_by_count}，版本不求和；{top_pick.audit_basis}）。{runner_desc}。"
                ),
                nearest_runners_up=[
                    {
                        "work_id": r.work_id,
                        "title": r.title,
                        "year": r.year,
                        "cited_by_count": r.cited_by_count,
                        "exclusion_reason": f"同方向排序第 {quota + i + 1}（{r.cited_by_count} < {top_pick.cited_by_count}），超出单方向配额 {quota}。",
                    }
                    for i, r in enumerate(runners_up)
                ],
            )
        )

    return RepresentativeSelectionPlan(
        index_total=index_total,
        evaluated_prefix_count=len(audited),
        confirmed_count=len(confirmed_raw),
        held_ambiguous_count=sum(1 for a in audited if a.audit_status == "held_ambiguous"),
        excluded_count=sum(1 for a in audited if a.audit_status in {"excluded_wrong_author", "excluded_out_of_window"}),
        pure_citation_top3_baseline=pure_top3,
        direction_selections=direction_summaries,
        selected_work_ids=selected_ids,
        audited_candidates=list(audited),
    )


class _LLMContributionSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=120)
    kind: Literal["method", "model", "dataset", "weights", "protocol", "framework", "metric", "benchmark", "system", "theory", "survey", "other"]
    aliases: list[str] = Field(max_length=8)
    generic_mechanisms: list[str] = Field(max_length=8)


def _build_contribution_evidence(
    work: Work,
    doc: ParsedPaperDocument | None,
    *,
    source_url: str | None = None,
    quote_hint: str = "",
) -> list[Evidence]:
    """Ground opening contribution quote onto frozen `norm-v2` coordinates (or metadata fallback)."""
    if doc is not None and doc.audit_pages.pages:
        sl = ground_quote(quote_hint, doc.audit_pages, page_hint=None) if len(quote_hint.strip()) >= 16 else None
        if sl is None:
            # Ground opening abstract/intro sentence across pages 1..4 (handles repository cover pages like HAL)
            for p_idx in range(min(4, len(doc.audit_pages.pages))):
                ptxt = doc.audit_pages.pages[p_idx].normalized_page_text
                m_abs = re.search(r"(?:abstract|this paper|we propose|we introduce|we present)[^\n]{25,280}", ptxt, re.IGNORECASE)
                cand_q = m_abs.group(0) if m_abs else ""
                if len(cand_q) >= 16:
                    sl = ground_quote(cand_q, doc.audit_pages, page_hint=p_idx + 1)
                    if sl is not None:
                        break
            if sl is None:
                for p_idx in range(min(4, len(doc.audit_pages.pages))):
                    cand_q = doc.audit_pages.pages[p_idx].normalized_page_text[:260].strip()
                    if len(cand_q) >= 16:
                        sl = ground_quote(cand_q, doc.audit_pages, page_hint=p_idx + 1)
                        if sl is not None:
                            break
        if sl is not None:
            return [
                Evidence(
                    evidence_id=f"ev:contrib:{work.work_id}:1",
                    kind="work_contribution",
                    work_id=work.work_id,
                    version_id=doc.version_id,
                    source_url=source_url,
                    locator=EvidenceLocator(
                        kind="pdf_char_range",
                        page=sl.page,
                        section="Abstract",
                        char_start=sl.char_start,
                        char_end=sl.char_end,
                        normalizer_version=sl.normalizer_version,
                        page_text_sha256=sl.page_text_sha256,
                    ),
                    quote=sl.exact_quote,
                    content_sha256=doc.content_sha256,
                    verified=True,
                )
            ]
    return [
        Evidence(
            evidence_id=f"ev:contrib:{work.work_id}:meta",
            kind="work_contribution",
            work_id=work.work_id,
            version_id=None,
            source_url=source_url,
            locator=EvidenceLocator(kind="metadata_record", note="Title metadata contribution anchor"),
            quote=work.title,
            verified=True,
        )
    ]


def _discover_document_acronyms(name: str, doc: ParsedPaperDocument | None) -> list[str]:
    """Domain-general acronym discovery: find initials of method title words that appear verbatim in opening pages."""
    if doc is None or not doc.pages:
        return []
    opening_txt = "\n".join(p.markdown[:2800] for p in doc.pages[:4])
    head_words = [
        w
        for w in re.findall(r"[A-Za-z]+", name)
        if w.lower()
        not in {"the", "a", "an", "of", "for", "and", "in", "on", "to", "with", "model", "system", "framework", "method"}
    ]
    found: list[str] = []
    if 2 <= len(head_words) <= 6:
        cand_acr = "".join(w[0].upper() for w in head_words)
        if len(cand_acr) >= 2 and re.search(rf"\b{re.escape(cand_acr)}\b", opening_txt):
            found.append(cand_acr)
            for suffix in ("model", "system", "framework"):
                phrase = f"{cand_acr} {suffix}"
                if re.search(rf"\b{re.escape(phrase)}\b", opening_txt, re.IGNORECASE):
                    found.append(phrase)
    return found


def extract_work_contributions_deterministic(
    work: Work,
    doc: ParsedPaperDocument | None = None,
    *,
    source_url: str | None = None,
) -> tuple[list[Contribution], list[Evidence]]:
    """Domain-general deterministic contribution extraction (zero scholar/paper hardcoding)."""
    title = (work.title or work.work_id).strip()
    aliases: list[str] = []
    name = title
    if ":" in title:
        prefix = title.split(":", 1)[0].strip()
        if 2 <= len(prefix) <= 40 and len(prefix.split()) <= 5:
            name = prefix
            aliases.append(prefix)
    # Detect explicit parenthesized acronyms in title
    for acr in re.findall(r"\(([A-Za-z][A-Za-z0-9\-]{1,14})\)", title):
        if acr not in aliases:
            aliases.append(acr)
    for acr in _discover_document_acronyms(name, doc):
        if acr not in aliases:
            aliases.append(acr)
    if name not in aliases and len(name) <= 40:
        aliases.insert(0, name)

    evs = _build_contribution_evidence(work, doc, source_url=source_url)
    contrib = Contribution(
        contribution_id=f"contrib:{work.work_id}:1",
        work_id=work.work_id,
        name=name,
        kind="method",
        aliases=aliases[:6],
        generic_mechanisms=[],
        evidence_ids=[ev.evidence_id for ev in evs],
    )
    return [contrib], evs


async def extract_work_contributions_async(
    work: Work,
    doc: ParsedPaperDocument | None = None,
    *,
    gateway: LLMGateway | None = None,
    source_url: str | None = None,
) -> tuple[list[Contribution], list[Evidence]]:
    """1-shot structured LLM contribution extraction with automatic deterministic fallback."""
    if gateway is None or doc is None or not doc.pages:
        return extract_work_contributions_deterministic(work, doc, source_url=source_url)

    opening_md = "\n\n".join(
        f"--- Page {p.page_num} ---\n{p.markdown[:2800]}" for p in doc.pages[:4]
    )
    res = await gateway.chat_structured(
        messages=[
            {"role": "system", "content": CONTRIBUTION_EXTRACTOR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Target Paper Title: {work.title}\n"
                    f"Authors: {', '.join((work.authors or [])[:8])}\n"
                    f"Year: {work.year or 'unknown'}\n\n"
                    f"Opening Pages:\n{opening_md}\n\n"
                    "Return concise structured JSON with `name`, `kind`, `aliases` (target-exclusive names/acronyms only, e.g. method acronym), "
                    "and `generic_mechanisms` (non-exclusive field techniques)."
                ),
            },
        ],
        response_model=_LLMContributionSchema,
        role="contribution_extractor",
        edge_id=f"target:{work.work_id}",
        step_id=f"contrib_{work.work_id}",
        max_tokens=800,
    )
    if not res.ok or res.parsed is None:
        return extract_work_contributions_deterministic(work, doc, source_url=source_url)

    out: _LLMContributionSchema = res.parsed
    evs = _build_contribution_evidence(work, doc, source_url=source_url)
    doc_acrs = _discover_document_acronyms(out.name, doc)
    aliases = list(dict.fromkeys(a.strip() for a in [out.name, *out.aliases, *doc_acrs] if a and a.strip()))[:8]
    generics = list(dict.fromkeys(g.strip() for g in out.generic_mechanisms if g and g.strip()))[:8]
    contrib = Contribution(
        contribution_id=f"contrib:{work.work_id}:1",
        work_id=work.work_id,
        name=out.name.strip(),
        kind=out.kind,
        aliases=aliases,
        generic_mechanisms=generics,
        evidence_ids=[ev.evidence_id for ev in evs],
    )
    return [contrib], evs


# ---------------------------------------------------------------------------
# 3. Chronology, Overlap, Abstract Enrichment & Stratified Sampling
# ---------------------------------------------------------------------------


def classify_author_overlap(
    target_work: Work,
    citing_work: Work,
    scholar_names: Sequence[str],
) -> Literal["self_citation", "coauthor_overlap", "no_overlap_found", "unknown"]:
    if not any(x.strip() for x in citing_work.authors) or not any(x.strip() for x in target_work.authors):
        return "unknown"
    scholar_norm = {_norm_author_name(n) for n in scholar_names if n.strip()}
    citing_norm = {_norm_author_name(a) for a in citing_work.authors if a.strip()}
    target_norm = {_norm_author_name(a) for a in target_work.authors if a.strip()}
    if citing_norm & scholar_norm:
        return "self_citation"
    if citing_norm & (target_norm - scholar_norm):
        return "coauthor_overlap"
    # Initials may hide overlap. Do not assert either identity or independence.
    for citing in citing_norm:
        for original in target_norm | scholar_norm:
            a, b = citing.split(), original.split()
            if (len(a) > 1 and len(b) > 1 and a[-1] == b[-1] and
                    min(len(a[0]), len(b[0])) == 1 and a[0][0] == b[0][0]):
                return "unknown"
    return "no_overlap_found"


def classify_chronology(
    *,
    target_published_range: DateRange | None,
    target_preprint_range: DateRange | None,
    citing_range: DateRange | None,
) -> Literal["strict_post_publication", "post_preprint_only", "undetermined", "invalid_order"]:
    if citing_range is None or not citing_range.date_from:
        return "undetermined"
    c_low = citing_range.date_from
    c_high = citing_range.date_to or c_low

    if target_published_range and target_published_range.date_to:
        t_pub_high = target_published_range.date_to
        t_pub_low = target_published_range.date_from or t_pub_high
        if c_low > t_pub_high:
            return "strict_post_publication"
        if c_high < t_pub_low:
            if target_preprint_range and target_preprint_range.date_to:
                if c_low > target_preprint_range.date_to:
                    return "post_preprint_only"
                if not target_preprint_range.date_from or c_high >= target_preprint_range.date_from:
                    return "undetermined"
            return "invalid_order"
        if target_preprint_range and target_preprint_range.date_to and c_low > target_preprint_range.date_to:
            return "post_preprint_only"
        return "undetermined"

    if target_preprint_range and target_preprint_range.date_to:
        if c_low > target_preprint_range.date_to:
            return "post_preprint_only"
        if c_high < (target_preprint_range.date_from or target_preprint_range.date_to):
            return "invalid_order"
    return "undetermined"


class CandidateFeatures(StrictModel):
    honor_leads: list[str] = Field(default_factory=list)
    contribution_leads: list[str] = Field(default_factory=list)
    alias_matches: list[str] = Field(default_factory=list)
    s2_intents: list[str] = Field(default_factory=list)
    has_s2_context: bool = False
    abstract_availability: Literal["shared_snippet", "enriched_abstract", "upstream_abstract", "none"] = "none"
    author_overlap: Literal["self_citation", "coauthor_overlap", "no_overlap_found", "unknown"] = "unknown"
    source_availability: Literal["trusted_pdf_url", "doi_mappable_open_url", "unsupported_or_paywalled_url", "no_link"] = "no_link"


LiteratureType = Literal["research", "survey", "monograph"]

# A monograph series is named in the venue; its title usually carries no signal at all.
_MONOGRAPH_SOURCE_RE = re.compile(r"\b(?:foundations and trends|synthesis lectures|now publishers|lecture notes in|synthesis lectures on)\b", re.I)
_SURVEY_SOURCE_RE = re.compile(r"\b(?:computing surveys|communications surveys|surveys (?:and|&) tutorials)\b", re.I)
_SURVEY_TITLE_RE = re.compile(
    r"\bsurvey\b|\boverview\b|\btutorial\b|\bliterature review\b|\b(?:a|the) review\b(?:\s+of\b|\s+on\b)?|^review\b|:\s*review\b",
    re.I,
)


def literature_type(title: str | None, *, work_type: str | None = None, source_name: str | None = None) -> LiteratureType:
    """Survey or monograph by three signals: the work type, the venue's name, and the title.

    OpenAlex types most computer-science surveys as `article`, so the type alone decides little. A
    monograph can only be recognised by its series in the venue name.
    """
    if work_type == "book" or _MONOGRAPH_SOURCE_RE.search(source_name or ""):
        return "monograph"
    if work_type == "review" or _SURVEY_SOURCE_RE.search(source_name or "") or _SURVEY_TITLE_RE.search(title or ""):
        return "survey"
    return "research"


def row_literature_type(row: Any) -> LiteratureType:
    """A sampling row's literature type; rows frozen before the venue was recorded fall back to the title."""
    return row.literature_type or literature_type(row.title)


class AbstractEnrichmentResult(StrictModel):
    abstracts_by_citing: dict[str, str] = Field(default_factory=dict)
    mode: Literal["disabled", "offline_cache_only", "online_budgeted"] = "offline_cache_only"
    total_candidates: int = 0
    upstream_present_count: int = 0
    cache_hit_count: int = 0
    newly_fetched_count: int = 0
    missing_after_enrichment_count: int = 0
    external_queries_used: int = 0
    budget_exhausted: bool = False
    notes: list[str] = Field(default_factory=list)


def enrich_citing_candidates_abstracts(
    raw_citing_rows: Sequence[dict[str, Any]],
    *,
    allow_network: bool = False,
    enabled: bool = True,
    cache_dir: Path | None = None,
    ledger: StudyLedger | None = None,
    study_id: str | None = None,
    max_queries: int = 3,
    batch_size: int = 50,
    http_get: Callable[..., Any] | None = None,
) -> AbstractEnrichmentResult:
    """Enrich missing citing candidate abstracts with local disk caching and atomic budget tracking."""
    if not enabled:
        return AbstractEnrichmentResult(
            mode="disabled",
            total_candidates=len(raw_citing_rows),
            missing_after_enrichment_count=len(raw_citing_rows),
            notes=["Abstract enrichment explicitly disabled."],
        )

    meta_cache_dir = (cache_dir or CACHE) / "metadata_abstracts"
    abstracts: dict[str, str] = {}
    rows_by_id: dict[str, list[dict[str, Any]]] = {}
    upstream_cnt = 0
    cache_hits = 0
    to_fetch_ids: list[str] = []

    def _apply_row_enrichment(cid: str, payload: dict[str, Any]) -> None:
        for r in rows_by_id.get(cid, []):
            if not r.get("arxiv_id") and payload.get("arxiv_id"):
                r["arxiv_id"] = payload["arxiv_id"]
            alt_list = list(r.get("alternate_pdf_urls") or [])
            for u in payload.get("alternate_pdf_urls") or []:
                if isinstance(u, str) and u and u != r.get("pdf_url") and u not in alt_list:
                    alt_list.append(u)
            if alt_list:
                r["alternate_pdf_urls"] = alt_list
            if not r.get("authorships_detail") and payload.get("authorships"):
                r["authorships_detail"] = payload["authorships"]
            if "work_type" in payload and not r.get("work_type") and payload.get("work_type"):
                r["work_type"] = payload["work_type"]
            if "source_name" in payload and not r.get("source_name") and payload.get("source_name"):
                r["source_name"] = payload["source_name"]

    for row in raw_citing_rows:
        cid = str(row.get("id") or "").strip()
        if not cid:
            continue
        if isinstance(row, dict):
            rows_by_id.setdefault(cid, []).append(row)
        up_abs = str(row.get("abstract") or "").strip()
        if not up_abs and isinstance(row.get("abstract_inverted_index"), dict):
            up_abs = reconstruct_openalex_abstract(row.get("abstract_inverted_index"))
        cache_file = meta_cache_dir / f"{cid}.json"
        cached: dict[str, Any] | None = None
        if cache_file.is_file():
            try:
                loaded = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cached = loaded
                    _apply_row_enrichment(cid, cached)
            except Exception:
                cached = None
        has_lit_fields = ("work_type" in row and "source_name" in row) or (
            cached is not None and "work_type" in cached and "source_name" in cached
        )
        if up_abs:
            abstracts[cid] = up_abs
            upstream_cnt += 1
            if not allow_network or (
                ((cached is not None and "authorships" in cached) or row.get("authorships_detail"))
                and has_lit_fields
            ):
                continue
        elif cached is not None:
            c_abs = str(cached.get("abstract") or "").strip()
            has_enrichment_fields = "authorships" in cached and "alternate_pdf_urls" in cached and has_lit_fields
            if not allow_network or has_enrichment_fields:
                if c_abs:
                    abstracts[cid] = c_abs
                    cache_hits += 1
                    continue
                if cached.get("checked_empty") is True:
                    cache_hits += 1
                    continue
            else:
                if c_abs:
                    abstracts[cid] = c_abs
                    cache_hits += 1
        if cid.startswith("W") and cid[1:].isdigit() and cid not in to_fetch_ids:
            to_fetch_ids.append(cid)

    if not allow_network:
        return AbstractEnrichmentResult(
            abstracts_by_citing=abstracts,
            mode="offline_cache_only",
            total_candidates=len(raw_citing_rows),
            upstream_present_count=upstream_cnt,
            cache_hit_count=cache_hits,
            missing_after_enrichment_count=max(0, len(raw_citing_rows) - len(abstracts)),
            notes=["Offline mode: read local abstract cache only."],
        )

    queries_used = 0
    newly_fetched = 0
    budget_exhausted = False
    notes: list[str] = []
    meta_cache_dir.mkdir(parents=True, exist_ok=True)
    step = max(1, min(50, batch_size))

    for start in range(0, len(to_fetch_ids), step):
        if queries_used >= max_queries:
            notes.append(f"Reached per-target abstract query cap ({max_queries}).")
            break
        if ledger is not None and study_id is not None:
            if not ledger.record_external_usage(study_id, external_queries=1):
                budget_exhausted = True
                notes.append("External query budget exhausted.")
                break
        queries_used += 1
        chunk = to_fetch_ids[start : start + step]
        fetched_map, status_code, detail = fetch_openalex_works_enrichment_batch(
            chunk, allow_network=True, http_get=http_get
        )
        if status_code != 200:
            notes.append(f"OpenAlex batch query failed: {detail}")
            continue
        now_iso = datetime.now(timezone.utc).isoformat()
        for wid in chunk:
            enr = fetched_map.get(wid) or {}
            abs_txt = str(enr.get("abstract") or "")
            cache_obj = {
                "work_id": wid,
                "abstract": abs_txt,
                "arxiv_id": enr.get("arxiv_id"),
                "alternate_pdf_urls": enr.get("alternate_pdf_urls") or [],
                "authorships": enr.get("authorships") or [],
                "work_type": enr.get("work_type"),
                "source_name": enr.get("source_name"),
                "checked_empty": not bool(abs_txt),
                "source": "openalex_batch",
                "retrieved_at": now_iso,
            }
            (meta_cache_dir / f"{wid}.json").write_text(
                json.dumps(cache_obj, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            _apply_row_enrichment(wid, cache_obj)
            if abs_txt and wid not in abstracts:
                abstracts[wid] = abs_txt
                newly_fetched += 1
            elif abs_txt:
                abstracts[wid] = abs_txt

    return AbstractEnrichmentResult(
        abstracts_by_citing=abstracts,
        mode="online_budgeted",
        total_candidates=len(raw_citing_rows),
        upstream_present_count=upstream_cnt,
        cache_hit_count=cache_hits,
        newly_fetched_count=newly_fetched,
        missing_after_enrichment_count=max(0, len(raw_citing_rows) - len(abstracts)),
        external_queries_used=queries_used,
        budget_exhausted=budget_exhausted,
        notes=notes,
    )


def _detect_derivative_acronym_stem_matches(
    text: str,
    contributions: Sequence[Contribution],
) -> list[str]:
    hits: list[str] = []
    if not text.strip():
        return hits
    for c in contributions:
        for term in (c.name, *c.aliases):
            m = re.match(r"^([A-Za-z]+[0-9]+[A-Za-z0-9]*)-([A-Za-z]{2,10})$", term.strip())
            if not m:
                continue
            pfx, sfx = m.group(1), m.group(2)
            pat1 = re.compile(rf"\b({re.escape(pfx)}[A-Za-z0-9]{{1,3}}-{re.escape(sfx)})\b", re.IGNORECASE)
            pat2 = re.compile(rf"\b([A-Za-z]{{1,4}}-{re.escape(pfx)}(?:-{re.escape(sfx)})?)\b", re.IGNORECASE)
            for pm in (*pat1.finditer(text), *pat2.finditer(text)):
                tag = f"derivative:{pm.group(1)}"
                if tag.lower() not in [h.lower() for h in hits]:
                    hits.append(tag)
    return hits


def _classify_row_source_availability(
    row: dict[str, Any],
) -> Literal["trusted_pdf_url", "doi_mappable_open_url", "unsupported_or_paywalled_url", "no_link"]:
    for key in ("pdf_url", "checked_url"):
        val = str(row.get(key) or "").strip()
        if val and resolve_authorized_open_pdf_url(val) is not None:
            return "trusted_pdf_url"
    if map_doi_to_authorized_open_urls(row.get("doi")):
        return "doi_mappable_open_url"
    if row.get("pdf_url") or row.get("checked_url"):
        return "unsupported_or_paywalled_url"
    return "no_link"


class SampledCitationRow(StrictModel):
    citing_work_id: str
    title: str
    year: int | None = None
    cited_by_count: int = 0
    authors: list[str] = Field(default_factory=list)
    upstream_status: str | None = None
    pdf_url: str | None = None
    checked_url: str | None = None
    sample_group: SampleGroup
    selection_rationale: str
    honor_clues: list[str] = Field(default_factory=list)
    contribution_clues: list[str] = Field(default_factory=list)
    features: CandidateFeatures = Field(default_factory=CandidateFeatures)
    dev_contact_disclosed: bool = False
    blind_test_eligible: bool = True
    dev_contact_note: str | None = None
    # Unset on rows frozen before the venue and work type were recorded.
    literature_type: LiteratureType | None = None


class TargetCitationSamplingPlan(StrictModel):
    target_work_id: str
    raw_recalled_count: int
    deduplicated_pool_count: int
    random_seed: int
    strata_pool_counts: dict[str, int]
    feature_hit_counts: dict[str, int] = Field(default_factory=dict)
    abstract_enrichment_audit: dict[str, Any] = Field(default_factory=dict)
    strata_fallback_disclosure: str | None = None
    initial_sample: list[SampledCitationRow]
    reserve_honor_leads: list[SampledCitationRow] = Field(default_factory=list)
    reserve_contribution_leads: list[SampledCitationRow] = Field(default_factory=list)
    reserve_remainder: list[SampledCitationRow] = Field(default_factory=list)
    supplement_sample: list[SampledCitationRow] = Field(default_factory=list)
    supplement_reason: str | None = None


class _LLMLeadItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    citing_work_id: str
    predicted_role: Literal["adopt_or_extend", "reuse_resource", "explicit_evaluation", "critique_or_limitation"]
    rationale: str


class _LLMLeadSelectionOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    selected_leads: list[_LLMLeadItem]


def _deduplicate_citing_rows(raw_citing_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered_input = sorted(
        raw_citing_rows,
        key=lambda r: (-int(r.get("cited_by_count") or 0), str(r["id"])),
    )
    deduped: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for row in ordered_input:
        wid = str(row["id"])
        doi = normalize_doi(row.get("doi")) or ""
        first_auth = _compact_alnum((row.get("authors") or [""])[0])
        title_key = _compact_alnum(str(row.get("title") or ""))
        ta_key = f"{first_auth}:{title_key[:48]}" if title_key else ""
        if wid in seen_keys or (doi and f"doi:{doi}" in seen_keys) or (ta_key and f"ta:{ta_key}" in seen_keys):
            continue
        seen_keys.add(wid)
        if doi:
            seen_keys.add(f"doi:{doi}")
        if ta_key:
            seen_keys.add(f"ta:{ta_key}")
        deduped.append(row)
    return deduped


def _row_exceeds_citation_cutoff(row: dict[str, Any], cutoff_date: str | None) -> bool:
    """True iff a candidate citing paper's publication date/year strictly exceeds `citation_cutoff_date`."""
    if not cutoff_date or len(cutoff_date.strip()) < 4:
        return False
    cutoff = cutoff_date.strip()
    pub_date = str(row.get("publication_date") or "").strip()
    if len(pub_date) >= 10 and re.match(r"^\d{4}-\d{2}-\d{2}", pub_date):
        return pub_date[:10] > cutoff[:10]
    yr = row.get("year")
    if isinstance(yr, int) and cutoff[:4].isdigit():
        return yr > int(cutoff[:4])
    return False


def sample_citations_for_target(
    *,
    target_work: Work,
    contributions: Sequence[Contribution],
    raw_citing_rows: Sequence[dict[str, Any]],
    shared_snippets_by_citing: dict[str, list[str]] | None = None,
    enriched_abstracts_by_citing: dict[str, str] | None = None,
    abstract_enrichment_audit: dict[str, Any] | None = None,
    scholar_names: Sequence[str] | None = None,
    contract: StudyInputContract,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
    llm_selected_leads: Sequence[tuple[str, str, str]] | None = None,
    excluded_citing_work_ids: set[str] | None = None,
) -> TargetCitationSamplingPlan:
    """Deduplicate first, apply cutoff/exclusion guards, compute multi-label features, then stratify."""
    snippets_map = shared_snippets_by_citing or {}
    enriched_abs_map = enriched_abstracts_by_citing or {}
    cfg = contract.citation_sampling
    cutoff_date = contract.scope.citation_cutoff_date
    eff_scholar_names = list(
        scholar_names or [contract.disambiguation.primary_name, *contract.disambiguation.english_names]
    )
    excl_ids = set(excluded_citing_work_ids or ())

    raw_deduped = _deduplicate_citing_rows(raw_citing_rows)
    cutoff_excluded_cnt = 0
    blind_excluded_cnt = 0
    deduped: list[dict[str, Any]] = []
    for row in raw_deduped:
        cid = str(row["id"])
        if cid in excl_ids:
            blind_excluded_cnt += 1
            continue
        if _row_exceeds_citation_cutoff(row, cutoff_date):
            cutoff_excluded_cnt += 1
            continue
        deduped.append(row)
    deduped_ids = {str(r["id"]) for r in deduped}
    llm_lead_rank: dict[str, tuple[int, str, str]] = {}
    for rank_idx, (l_cid, l_role, l_why) in enumerate(llm_selected_leads or ()):
        if l_cid in deduped_ids and l_cid not in llm_lead_rank:
            llm_lead_rank[l_cid] = (rank_idx, l_role, l_why)

    primary_names = list(dict.fromkeys(c.name.strip() for c in contributions if len(c.name.strip()) >= 3))
    alias_terms = list(dict.fromkeys(a.strip() for c in contributions for a in c.aliases if len(a.strip()) >= 3))
    contrib_terms = [*primary_names, *[a for a in alias_terms if a not in primary_names]]

    evaluated_rows: list[SampledCitationRow] = []
    feature_counts = {
        "honor_leads": 0,
        "contribution_leads": 0,
        "dual_honor_and_contribution_leads": 0,
        "alias_matches": 0,
        "abstract_available": 0,
        "open_source_available": 0,
        "no_author_overlap": 0,
    }

    for row in deduped:
        cid = str(row["id"])
        title = str(row.get("title") or "")
        authors = list(row.get("authors") or [])
        cited = int(row.get("cited_by_count") or 0)

        h_clues: list[str] = []
        for a in authors:
            for h_rec in honor_registry.lookup_candidates(a):
                if not h_rec.is_publishable_official_evidence():
                    continue
                clue = f"{a} ({h_rec.honor})"
                if clue not in h_clues:
                    h_clues.append(clue)

        up_abs = str(row.get("abstract") or "").strip()
        if not up_abs and isinstance(row.get("abstract_inverted_index"), dict):
            up_abs = reconstruct_openalex_abstract(row.get("abstract_inverted_index"))
        s2_ctxs = [str(s).strip() for s in (row.get("s2_contexts") or []) if isinstance(s, str) and str(s).strip()]
        s2_ints = [str(s).strip() for s in (row.get("s2_intents") or []) if isinstance(s, str) and str(s).strip()]
        snips = [*s2_ctxs, *(snippets_map.get(cid) or [])]
        enr_abs = enriched_abs_map.get(cid, "").strip()
        if snips:
            abs_avail: Literal["shared_snippet", "enriched_abstract", "upstream_abstract", "none"] = "shared_snippet"
            aux_text = " ".join([*snips, up_abs, enr_abs])
        elif up_abs:
            abs_avail = "upstream_abstract"
            aux_text = up_abs
        elif enr_abs:
            abs_avail = "enriched_abstract"
            aux_text = enr_abs
        else:
            abs_avail = "none"
            aux_text = ""

        c_clues: list[str] = []
        a_matches: list[str] = []
        if cid in llm_lead_rank:
            _rk, l_role, _l_why = llm_lead_rank[cid]
            c_clues.append(f"llm_semantic:{l_role}")
        haystack = f"{title} {aux_text}".strip()
        for term in contrib_terms:
            if text_mentions_any_alias(haystack, [term]):
                low_t = term.lower()
                if low_t not in c_clues:
                    c_clues.append(low_t)
                if term in alias_terms and low_t not in a_matches:
                    a_matches.append(low_t)
        for deriv in _detect_derivative_acronym_stem_matches(title, contributions):
            if deriv.lower() not in c_clues:
                c_clues.append(deriv.lower())
            if deriv.lower() not in a_matches:
                a_matches.append(deriv.lower())
        if row.get("status") == "matched" and not c_clues:
            c_clues.append("verified_marker_hit")

        overlap_cls = classify_author_overlap(
            target_work,
            Work(work_id=cid, title=title or cid, authors=authors, year=row.get("year"), role="citing"),
            eff_scholar_names,
        )
        src_avail = _classify_row_source_availability(row)
        feats = CandidateFeatures(
            honor_leads=list(h_clues),
            contribution_leads=list(c_clues),
            alias_matches=list(a_matches),
            s2_intents=s2_ints,
            has_s2_context=bool(s2_ctxs),
            abstract_availability=abs_avail,
            author_overlap=overlap_cls,
            source_availability=src_avail,
        )

        if h_clues:
            feature_counts["honor_leads"] += 1
        if c_clues:
            feature_counts["contribution_leads"] += 1
        if h_clues and c_clues:
            feature_counts["dual_honor_and_contribution_leads"] += 1
        if a_matches:
            feature_counts["alias_matches"] += 1
        if abs_avail != "none":
            feature_counts["abstract_available"] += 1
        if src_avail in {"trusted_pdf_url", "doi_mappable_open_url"}:
            feature_counts["open_source_available"] += 1
        if overlap_cls == "no_author_overlap" or overlap_cls == "no_overlap_found":
            feature_counts["no_author_overlap"] += 1

        primary_group: SampleGroup = (
            "honor_lead" if h_clues else ("contribution_lead" if c_clues else "remainder_random")
        )
        if primary_group == "honor_lead":
            rationale = f"Matched honor lead(s): {h_clues}" + (f" + contrib {c_clues}" if c_clues else "")
        elif primary_group == "contribution_lead":
            if cid in llm_lead_rank:
                _rk, l_role, l_why = llm_lead_rank[cid]
                rationale = f"LLM semantic lead ({l_role}): {l_why[:160]}"
            else:
                rationale = f"Matched contribution/alias clue(s): {c_clues} (abstract={abs_avail})"
        else:
            rationale = f"Sampled from remainder pool with fixed seed={cfg.random_seed}."

        evaluated_rows.append(
            SampledCitationRow(
                citing_work_id=cid,
                title=title,
                year=row.get("year"),
                cited_by_count=cited,
                authors=authors,
                upstream_status=row.get("status"),
                pdf_url=row.get("pdf_url"),
                checked_url=row.get("checked_url"),
                sample_group=primary_group,
                selection_rationale=rationale,
                honor_clues=list(h_clues),
                contribution_clues=list(c_clues),
                features=feats,
                literature_type=literature_type(title, work_type=row.get("work_type"), source_name=row.get("source_name")),
            )
        )

    q_h = cfg.strata_quotas.honor_lead
    q_c = cfg.strata_quotas.contribution_lead
    q_r = cfg.strata_quotas.remainder_random

    all_honor = sorted(
        [r for r in evaluated_rows if r.features.honor_leads],
        key=lambda r: (-len(r.features.honor_leads), -r.cited_by_count, r.citing_work_id),
    )
    picked_h = all_honor[:q_h]
    picked_h_ids = {r.citing_work_id for r in picked_h}

    def _contrib_lead_priority_tier(r: SampledCitationRow) -> int:
        has_llm = r.citing_work_id in llm_lead_rank
        has_method_intent = any(
            it.lower() in {"methodology", "extends"} for it in r.features.s2_intents
        )
        has_strong_det = bool(r.features.alias_matches) or has_method_intent
        has_open = r.features.source_availability in {"trusted_pdf_url", "doi_mappable_open_url"}
        if has_llm and has_strong_det:
            return 0
        if has_strong_det and has_open:
            return 1
        if has_llm:
            return 2
        return 3

    eligible_contrib = sorted(
        [r for r in evaluated_rows if r.features.contribution_leads and r.citing_work_id not in picked_h_ids],
        key=lambda r: (
            _contrib_lead_priority_tier(r),
            llm_lead_rank[r.citing_work_id][0] if r.citing_work_id in llm_lead_rank else 10_000,
            0 if r.features.source_availability in {"trusted_pdf_url", "doi_mappable_open_url"} else 1,
            -len(r.features.alias_matches),
            -len(r.features.contribution_leads),
            -r.cited_by_count,
            r.citing_work_id,
        ),
    )
    picked_c = [
        r.model_copy(
            update={
                "sample_group": "contribution_lead",
                "selection_rationale": f"Dual-hit allocated to contribution_lead: contrib={r.features.contribution_leads}",
            }
        )
        if r.sample_group != "contribution_lead"
        else r
        for r in eligible_contrib[:q_c]
    ]
    picked_hc_ids = picked_h_ids | {r.citing_work_id for r in picked_c}

    rem_h = [r for r in all_honor if r.citing_work_id not in picked_hc_ids]
    rem_c = [r for r in eligible_contrib[q_c:] if r.citing_work_id not in picked_hc_ids and not r.features.honor_leads]
    pure_rem = [r for r in evaluated_rows if not r.features.honor_leads and not r.features.contribution_leads]

    rem_ordered = sorted(pure_rem, key=lambda r: r.citing_work_id)
    seed_int = int(hashlib.sha256(f"{cfg.random_seed}:{target_work.work_id}".encode("utf-8")).hexdigest()[:12], 16)
    random.Random(seed_int).shuffle(rem_ordered)

    needed_r = q_r + (q_h - len(picked_h)) + (q_c - len(picked_c))
    picked_r = rem_ordered[:needed_r]
    rem_r = rem_ordered[needed_r:]

    selected = [*picked_h, *picked_c, *picked_r]
    if len(selected) < cfg.initial_pairs_per_work:
        extra_pool = [*rem_h, *rem_c]
        selected.extend(extra_pool[: cfg.initial_pairs_per_work - len(selected)])
        picked_ids = {s.citing_work_id for s in selected}
        rem_h = [r for r in rem_h if r.citing_work_id not in picked_ids]
        rem_c = [r for r in rem_c if r.citing_work_id not in picked_ids]

    dev_needles = [n.strip().lower() for n in cfg.dev_contact_identifiers if n and n.strip()]

    def _tag_dev(item: SampledCitationRow) -> SampledCitationRow:
        probe = " ".join([item.citing_work_id, item.pdf_url or "", item.checked_url or ""]).lower()
        matched_dev = [n for n in dev_needles if n in probe]
        if matched_dev:
            return item.model_copy(
                update={
                    "dev_contact_disclosed": True,
                    "blind_test_eligible": False,
                    "dev_contact_note": f"开发期已接触回归样本（命中标识 {matched_dev[0]}，禁入独立盲测集）。",
                }
            )
        try:
            eligible, reason = check_blind_test_isolation(
                citing_work_id=item.citing_work_id,
                title=item.title,
                identifiers=[x for x in (item.pdf_url, item.checked_url) if x],
            )
            if not eligible and reason:
                return item.model_copy(
                    update={"dev_contact_disclosed": True, "blind_test_eligible": False, "dev_contact_note": reason}
                )
        except FileNotFoundError:
            pass
        return item

    selected = [_tag_dev(r) for r in selected]
    rem_h = [_tag_dev(r) for r in rem_h]
    rem_c = [_tag_dev(r) for r in rem_c]
    rem_r = [_tag_dev(r) for r in rem_r]

    fallback_note = None
    if len(picked_c) < q_c:
        fallback_note = (
            f"去重池中共命中目标专属贡献/别名特征 {feature_counts['contribution_leads']} 篇，"
            f"contribution_lead 组入选 {len(picked_c)} 篇，余下 {q_c - len(picked_c)} 席由固定种子（seed={cfg.random_seed}）余组确定性补足。"
        )

    enr_audit_out = dict(abstract_enrichment_audit or {})
    if cutoff_excluded_cnt:
        enr_audit_out["cutoff_date_excluded_count"] = cutoff_excluded_cnt
    if blind_excluded_cnt:
        enr_audit_out["locked_blind_excluded_count"] = blind_excluded_cnt

    return TargetCitationSamplingPlan(
        target_work_id=target_work.work_id,
        raw_recalled_count=len(raw_citing_rows),
        deduplicated_pool_count=len(deduped),
        random_seed=cfg.random_seed,
        strata_pool_counts={
            "honor_lead": len(all_honor),
            "contribution_lead": len([r for r in evaluated_rows if r.features.contribution_leads and not r.features.honor_leads]),
            "contribution_lead_multi_label_total": feature_counts["contribution_leads"],
            "remainder_random": len(pure_rem),
        },
        feature_hit_counts=feature_counts,
        abstract_enrichment_audit=enr_audit_out,
        strata_fallback_disclosure=fallback_note,
        initial_sample=selected,
        reserve_honor_leads=rem_h,
        reserve_contribution_leads=rem_c,
        reserve_remainder=rem_r,
    )


async def select_citation_leads_with_llm_async(
    *,
    target_work: Work,
    contributions: Sequence[Contribution],
    raw_citing_rows: Sequence[dict[str, Any]],
    shared_snippets_by_citing: dict[str, list[str]] | None = None,
    enriched_abstracts_by_citing: dict[str, str] | None = None,
    scholar_names: Sequence[str] | None = None,
    gateway: LLMGateway | None = None,
    max_candidates_in_prompt: int = 50,
    max_leads_to_pick: int = 8,
) -> list[tuple[str, str, str]]:
    """Use 1 structured LLM call per target work to semantically screen high-potential citation leads."""
    if gateway is None:
        return []
    snippets_map = shared_snippets_by_citing or {}
    enriched_abs_map = enriched_abstracts_by_citing or {}
    eff_scholar_names = list(scholar_names or [])
    deduped = _deduplicate_citing_rows(raw_citing_rows)
    valid_ids = {str(r["id"]) for r in deduped}

    cand_lines: list[str] = []
    for row in deduped:
        cid = str(row["id"])
        title = str(row.get("title") or "").strip()
        authors = list(row.get("authors") or [])
        overlap = classify_author_overlap(
            target_work,
            Work(work_id=cid, title=title or cid, authors=authors, year=row.get("year"), role="citing"),
            eff_scholar_names,
        )
        if overlap == "self_citation":
            continue
        s2_ctxs = [str(s).strip() for s in (row.get("s2_contexts") or []) if isinstance(s, str) and str(s).strip()]
        s2_ints = [str(s).strip() for s in (row.get("s2_intents") or []) if isinstance(s, str) and str(s).strip()]
        snips = snippets_map.get(cid) or []
        abs_txt = str(row.get("abstract") or "").strip() or enriched_abs_map.get(cid, "").strip()
        if not title and not s2_ctxs and not snips and not abs_txt:
            continue
        open_avail = _classify_row_source_availability(row) in {"trusted_pdf_url", "doi_mappable_open_url"} or bool(row.get("arxiv_id"))
        ctx_part = ""
        if s2_ints:
            ctx_part += f" | s2_intents={s2_ints}"
        if s2_ctxs:
            ctx_part += f" | s2_context={' // '.join(c[:220] for c in s2_ctxs[:2])}"
        elif snips:
            ctx_part += f" | snippet={' // '.join(c[:180] for c in snips[:2])}"
        if abs_txt:
            ctx_part += f" | abstract={abs_txt[:280]}"
        cand_lines.append(
            f"- id={cid} | year={row.get('year')} | open_pdf={open_avail} | title={title}{ctx_part}"
        )
        if len(cand_lines) >= max_candidates_in_prompt:
            break

    if not cand_lines:
        return []

    contrib_desc = "; ".join(
        f"{c.name} ({c.kind}, aliases={c.aliases})" for c in contributions
    ) or target_work.title
    res = await gateway.chat_structured(
        messages=[
            {"role": "system", "content": LEAD_SELECTOR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Target Paper: {target_work.title} ({target_work.year or 'unknown'})\n"
                    f"Primary Contribution(s): {contrib_desc}\n\n"
                    f"Candidate Citing Papers ({len(cand_lines)}):\n"
                    + "\n".join(cand_lines)
                    + f"\n\nSelect up to {max_leads_to_pick} highest-potential citing_work_id leads in priority order."
                ),
            },
        ],
        response_model=_LLMLeadSelectionOutput,
        role="lead_selector",
        edge_id=f"leads:{target_work.work_id}",
        step_id=f"lead_select_{target_work.work_id}",
        max_tokens=900,
    )
    if not res.ok or res.parsed is None:
        return []

    verified: list[tuple[str, str, str]] = []
    seen_out: set[str] = set()
    for item in res.parsed.selected_leads:
        cid = item.citing_work_id.strip()
        if cid in valid_ids and cid not in seen_out:
            seen_out.add(cid)
            verified.append((cid, item.predicted_role, item.rationale.strip()))
        if len(verified) >= max_leads_to_pick:
            break
    return verified


async def sample_citations_for_target_async(
    *,
    target_work: Work,
    contributions: Sequence[Contribution],
    raw_citing_rows: Sequence[dict[str, Any]],
    shared_snippets_by_citing: dict[str, list[str]] | None = None,
    enriched_abstracts_by_citing: dict[str, str] | None = None,
    abstract_enrichment_audit: dict[str, Any] | None = None,
    scholar_names: Sequence[str] | None = None,
    contract: StudyInputContract,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
    gateway: LLMGateway | None = None,
    enable_llm_lead_selection: bool = True,
    excluded_citing_work_ids: set[str] | None = None,
) -> TargetCitationSamplingPlan:
    """Async wrapper running 1-shot LLM semantic lead selection (with deterministic ID verification) when online."""
    eff_scholar_names = list(
        scholar_names or [contract.disambiguation.primary_name, *contract.disambiguation.english_names]
    )
    excl_ids = set(excluded_citing_work_ids or ())
    filtered_for_llm = [
        r
        for r in raw_citing_rows
        if str(r.get("id") or "") not in excl_ids
        and not _row_exceeds_citation_cutoff(r, contract.scope.citation_cutoff_date)
    ]
    llm_leads: list[tuple[str, str, str]] = []
    if gateway is not None and enable_llm_lead_selection:
        llm_leads = await select_citation_leads_with_llm_async(
            target_work=target_work,
            contributions=contributions,
            raw_citing_rows=filtered_for_llm,
            shared_snippets_by_citing=shared_snippets_by_citing,
            enriched_abstracts_by_citing=enriched_abstracts_by_citing,
            scholar_names=eff_scholar_names,
            gateway=gateway,
            max_leads_to_pick=max(6, contract.citation_sampling.strata_quotas.contribution_lead * 2),
        )
    enr_audit = dict(abstract_enrichment_audit or {})
    if llm_leads:
        enr_audit["llm_semantic_leads_selected"] = [cid for cid, _, _ in llm_leads]
    return sample_citations_for_target(
        target_work=target_work,
        contributions=contributions,
        raw_citing_rows=raw_citing_rows,
        shared_snippets_by_citing=shared_snippets_by_citing,
        enriched_abstracts_by_citing=enriched_abstracts_by_citing,
        abstract_enrichment_audit=enr_audit,
        scholar_names=eff_scholar_names,
        contract=contract,
        honor_registry=honor_registry,
        llm_selected_leads=llm_leads or None,
        excluded_citing_work_ids=excl_ids or None,
    )


def decide_one_round_supplement(
    plan: TargetCitationSamplingPlan,
    *,
    attributable_verified_count: int | None = None,
    diagnostic: SupplementDiagnosticInput | None = None,
    min_readable_fulltexts: int = 4,
    remaining_llm_requests: int | None = None,
    remaining_fulltext_fetches: int | None = None,
    already_supplemented_rounds: int = 0,
    max_supplement_rounds: int = 1,
    max_supplement: int = 3,
) -> TargetCitationSamplingPlan:
    """Multi-factor recorded 1-round supplement decision (<=3 pairs/work, never chasing positive praise)."""
    updated = plan.model_copy(deep=True)
    if max_supplement <= 0 or max_supplement_rounds <= 0:
        updated.supplement_reason = "no_supplement_configured"
        return updated
    if already_supplemented_rounds >= max_supplement_rounds or updated.supplement_sample:
        updated.supplement_reason = "max_supplement_rounds_reached"
        return updated

    reasons: list[str] = []
    needs_general_pool = False
    if diagnostic is not None:
        eff_min = min(min_readable_fulltexts, max(1, diagnostic.initial_edges_total))
        if diagnostic.initial_edges_total > 0 and diagnostic.readable_fulltext_count < eff_min:
            reasons.append(f"insufficient_readable_fulltext({diagnostic.readable_fulltext_count}<{eff_min})")
            needs_general_pool = True
        if diagnostic.substantive_finding_edges_count == 0:
            reasons.append(
                "only_background_or_mention_findings"
                if diagnostic.attributable_published_edges_count > 0
                else "zero_attributable_claims_in_initial_sample"
            )
            needs_general_pool = True
        elif (
            diagnostic.substantive_usage_or_reuse_edges_count is not None
            and diagnostic.substantive_usage_or_reuse_edges_count == 0
            and diagnostic.critique_or_negative_edges_count == 0
        ):
            reasons.append("zero_substantive_adoption_or_reuse_in_initial_sample")
            needs_general_pool = True
        if diagnostic.unresolved_conflict_edges_count > 0 and diagnostic.substantive_finding_edges_count == 0:
            reasons.append(f"unresolved_evidence_conflicts({diagnostic.unresolved_conflict_edges_count})")
            needs_general_pool = True
    elif (attributable_verified_count or 0) == 0:
        reasons.append("zero_attributable_claims_in_initial_sample")
        needs_general_pool = True

    if updated.reserve_contribution_leads:
        reasons.append("uninvestigated_high_value_contribution_leads")
    if updated.reserve_honor_leads:
        reasons.append("uninvestigated_high_value_honor_leads")

    if not reasons:
        updated.supplement_reason = "no_supplement_needed:substantive_findings_present_and_high_value_leads_exhausted"
        return updated

    eff_cap = max_supplement
    if remaining_llm_requests is not None:
        if remaining_llm_requests // 2 <= 0:
            updated.supplement_reason = "supplement_skipped_insufficient_llm_budget:" + "+".join(reasons)
            return updated
        eff_cap = min(eff_cap, remaining_llm_requests // 2)
    if remaining_fulltext_fetches is not None:
        if remaining_fulltext_fetches <= 0:
            updated.supplement_reason = "supplement_skipped_insufficient_fulltext_fetch_budget:" + "+".join(reasons)
            return updated
        eff_cap = min(eff_cap, remaining_fulltext_fetches)

    high_value = sorted(
        [*updated.reserve_honor_leads, *updated.reserve_contribution_leads],
        key=lambda r: (
            0 if (r.features.honor_leads and r.features.contribution_leads) else 1,
            -len(r.features.contribution_leads),
            -len(r.features.honor_leads),
            -r.cited_by_count,
            r.citing_work_id,
        ),
    )
    rem_pool = list(updated.reserve_remainder) if needs_general_pool else []
    pool = [*high_value, *rem_pool]
    if not pool:
        updated.supplement_reason = "supplement_triggered_but_reserve_pool_empty:" + "+".join(reasons)
        return updated

    chosen = [
        r.model_copy(
            update={
                "sample_group": "supplement",
                "selection_rationale": f"1-round supplement (orig={r.sample_group}): {r.selection_rationale}",
            }
        )
        for r in pool[:eff_cap]
    ]
    chosen_ids = {c.citing_work_id for c in chosen}
    updated.reserve_honor_leads = [r for r in updated.reserve_honor_leads if r.citing_work_id not in chosen_ids]
    updated.reserve_contribution_leads = [r for r in updated.reserve_contribution_leads if r.citing_work_id not in chosen_ids]
    updated.reserve_remainder = [r for r in updated.reserve_remainder if r.citing_work_id not in chosen_ids]
    updated.supplement_sample = chosen
    updated.supplement_reason = f"supplemented_{len(chosen)}_pairs:" + "+".join(reasons)
    return updated
