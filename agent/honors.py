"""Independent citing-author byline & notable-scholar honor audit (`agent/honors.py`).

Key guarantees:
1. Completely isolated from content-claim extraction & L4 semantic verification (eliminating
   authority-halo bias).
2. Preserves original author-list positions before excluding the target scholar (preventing
   second-author -> first-author role shift bugs).
3. Verifies both authoritative honor registry records (with affiliation disambiguation and
   non-retroactive award-year checks) AND printed byline Fellow designations (IEEE / ACL /
   ACM / ISCA / AAAI Fellow).
4. Pins every verified byline quote deterministically onto frozen `norm-v2` page-1 coordinates.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Literal, Sequence
import unicodedata
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from backend.storage import CACHE, ROOT as REPO_ROOT

from .audit_norm import AuditPageIndex
from .contracts import (
    CitationEdge,
    Evidence,
    EvidenceLocator,
    PersonAttribution,
    StrictModel,
    Work,
    WorkVersion,
)
from .grounding import ground_quote
from .http_clients import fetch_author_honor_evidence_bundle, is_offline_enforced
from .ledger import StudyLedger
from .llm import LLMGateway
from .prompts import ONLINE_HONOR_VERIFIER_SYSTEM_PROMPT

DEFAULT_HONOR_REGISTRY_PATH = REPO_ROOT / "agent" / "config" / "honor_registry.json"

_PRINTED_FELLOW_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^\s*(?:[0-9*†‡§]+\s*)?,\s*(?:(?:Life|Senior)\s+)?Fellow,\s*IEEE\b", re.IGNORECASE), "IEEE Fellow"),
    (re.compile(r"^\s*(?:[0-9*†‡§]+\s*)?,\s*(?:IEEE|Life\s+IEEE)\s+Fellow\b", re.IGNORECASE), "IEEE Fellow"),
    (re.compile(r"^\s*(?:[0-9*†‡§]+\s*)?,\s*Fellow,\s*ACM\b|^\s*(?:[0-9*†‡§]+\s*)?,\s*ACM\s+Fellow\b", re.IGNORECASE), "ACM Fellow"),
    (re.compile(r"^\s*(?:[0-9*†‡§]+\s*)?,\s*ACL\s+Fellow\b|^\s*(?:[0-9*†‡§]+\s*)?,\s*Fellow,\s*ACL\b", re.IGNORECASE), "ACL Fellow"),
    (re.compile(r"^\s*(?:[0-9*†‡§]+\s*)?,\s*ISCA\s+Fellow\b|^\s*(?:[0-9*†‡§]+\s*)?,\s*Fellow,\s*ISCA\b", re.IGNORECASE), "ISCA Fellow"),
    (re.compile(r"^\s*(?:[0-9*†‡§]+\s*)?,\s*AAAI\s+Fellow\b|^\s*(?:[0-9*†‡§]+\s*)?,\s*Fellow,\s*AAAI\b", re.IGNORECASE), "AAAI Fellow"),
)


class AuthoritativeHonorRecord(StrictModel):
    person_id: str
    canonical_name: str
    name_aliases: list[str] = Field(default_factory=list)
    affiliation_keywords: list[str] = Field(default_factory=list)
    honor: str
    awarded_at: str | None = None
    source_url: str
    source_locator: str
    verbatim_quote: str = ""
    fact_summary: str = ""
    official_quote: str = ""
    quote_verified_against_source: bool = False
    source_page_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    verification_status: Literal["verified_official", "candidate_lead_only"] = "verified_official"
    checked_at: str = "2026-12-18"

    def is_publishable_official_evidence(self) -> bool:
        """True iff this registry entry is explicitly verified against an official URL with a real verbatim quote."""
        return (
            self.verification_status == "verified_official"
            and bool(self.source_url and self.source_url.strip().startswith(("https://", "http://")))
            and self.quote_verified_against_source is True
            and bool(self.source_page_sha256)
            and len(self.verbatim_quote.strip()) >= 15
        )


def strip_diacritics(text: str) -> str:
    collapsed = re.sub(r"\s*[\u00a8\u00b4\u02c6\u02c7\u00b8\u02dc]\s*(?=[A-Za-z])", "", text)
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKD", collapsed)
        if not unicodedata.combining(ch)
    )


def normalize_person_name(name: str) -> str:
    folded = strip_diacritics(name)
    cleaned = re.sub(r"[\u2010-\u2015\u2212.\-]+", " ", folded.lower())
    return " ".join(cleaned.split())


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", normalize_person_name(text)).strip("_") or "person"


class HonorAuditRegistry(StrictModel):
    """Auditable honor roster entries with explicit check dates and affiliation disambiguation."""

    checked_catalogs: list[dict[str, str]] = Field(default_factory=list)
    records: list[AuthoritativeHonorRecord] = Field(default_factory=list)

    def lookup_candidates(self, author_name: str) -> list[AuthoritativeHonorRecord]:
        norm = normalize_person_name(author_name)
        if not norm:
            return []
        q_tokens = norm.split()
        out: list[AuthoritativeHonorRecord] = []
        for rec in self.records:
            names = [rec.canonical_name, *rec.name_aliases]
            norm_names = [normalize_person_name(n) for n in names if n.strip()]
            if norm in norm_names:
                out.append(rec)
                continue
            if len(q_tokens) >= 2 and len(q_tokens[0]) >= 3 and len(q_tokens[-1]) >= 3:
                if any(
                    len(nn.split()) >= 2
                    and nn.split()[0] == q_tokens[0]
                    and nn.split()[-1] == q_tokens[-1]
                    for nn in norm_names
                ):
                    out.append(rec)
        return out


class EdgeIdentityAuditSummary(StrictModel):
    total_byline_author_slots: int = 0
    checked_non_target_author_slots: int = 0
    candidate_matched_count: int = 0
    pdf_byline_located_count: int = 0
    verified_identity_count: int = 0
    verified_honor_count: int = 0
    homonym_or_affiliation_ambiguities: list[dict[str, Any]] = Field(default_factory=list)
    verified_sources_and_dates: list[dict[str, Any]] = Field(default_factory=list)
    uncovered_scope_notes: list[str] = Field(default_factory=list)


def load_honor_registry(registry_path: Path | str | None = None) -> HonorAuditRegistry:
    if registry_path is None:
        resolved = DEFAULT_HONOR_REGISTRY_PATH
    else:
        cand = Path(registry_path)
        resolved = cand if cand.is_absolute() else (REPO_ROOT / cand)
    if resolved.is_file():
        return HonorAuditRegistry.model_validate_json(resolved.read_text(encoding="utf-8"))
    return HonorAuditRegistry()


DEFAULT_HONOR_REGISTRY = load_honor_registry()


def _detect_printed_fellow(after_author_text: str) -> str | None:
    for pat, label in _PRINTED_FELLOW_PATTERNS:
        if pat.match(after_author_text):
            return label
    return None


def _locate_author_on_page1(
    author_name: str,
    audit_pages: AuditPageIndex,
) -> tuple[int, int] | None:
    if not audit_pages.pages:
        return None
    p1_text = audit_pages.pages[0].normalized_page_text
    # Ignore names in acknowledgements, body citations and the abstract.
    front = re.split(r"(?i)\babstract\b|摘\s*要\s*[：:]", p1_text, maxsplit=1)[0][:1800]
    sl = ground_quote(
        author_name,
        audit_pages,
        page_hint=1,
        allow_full_scan_fallback=False,
        allow_fuzzy=False,
    )
    if sl is not None and sl.page == 1 and sl.char_end <= len(front):
        before = front[sl.char_start-1:sl.char_start] if sl.char_start else ""
        after = front[sl.char_end:sl.char_end+1]
        if not before.isalpha() and not after.isalpha():
            return (sl.char_start, sl.char_end)

    f_tokens = [
        t
        for t in re.split(r"[\s.\u2010-\u2015\-]+", normalize_person_name(author_name))
        if t
    ]
    if len(f_tokens) < 2:
        return None

    def _raw_char_pat(ch: str) -> str:
        return f"[{re.escape(ch)}À-ÿ]" if ch.isalpha() else re.escape(ch)

    first_raw = r"[\s\u00a8\u00b4\u02c6\u02c7\u00b8\u02dc]*".join(
        _raw_char_pat(ch) for ch in f_tokens[0]
    )
    last_raw = r"[\s\u00a8\u00b4\u02c6\u02c7\u00b8\u02dc]*".join(
        _raw_char_pat(ch) for ch in f_tokens[-1]
    )
    pat = re.compile(
        r"(?<![A-Za-z])"
        + first_raw
        + r"(?:[\s.\u2010-\u2015\-]+[A-Za-zÀ-ÿ\u00a8\u00b4\u02c7\u00b8]+\.?){0,3}[\s.\u2010-\u2015\-]+"
        + last_raw
        + r"(?![A-Za-z])",
        re.IGNORECASE,
    )
    for m in pat.finditer(front):
        tokens = normalize_person_name(m[0]).split()
        if tokens and tokens[0] == f_tokens[0] and tokens[-1] == f_tokens[-1]:
            return (m.start(), m.end())
    return None


def audit_person_attributions_for_version(
    *,
    edge: CitationEdge,
    citing_work: Work,
    citing_version: WorkVersion,
    audit_pages: AuditPageIndex,
    version_date_evidence_id: str | None,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
    extra_requested_names: Sequence[str] = (),
    excluded_scholar_names: Sequence[str] = (),
) -> tuple[list[Evidence], list[PersonAttribution], EdgeIdentityAuditSummary]:
    """Independently verify citing author bylines & honors on `audit_pages` page 1."""
    total_slots = len(citing_work.authors)
    if not audit_pages.pages:
        return (
            [],
            [],
            EdgeIdentityAuditSummary(
                total_byline_author_slots=total_slots,
                uncovered_scope_notes=["Document has 0 normalized pages; PDF page-1 byline unreadable."],
            ),
        )

    p1 = audit_pages.pages[0]
    p1_text = p1.normalized_page_text
    p1_low = strip_diacritics(p1_text).lower()

    excluded_exact = {n.strip() for n in excluded_scholar_names if n and n.strip()}
    excluded_norm = {
        normalize_person_name(n)
        for n in excluded_scholar_names
        if n and normalize_person_name(n)
    }

    # Preserve original author index BEFORE filtering excluded target scholar names!
    # (`orig_pos` is 0-based index in `citing_work.authors`, or None for extra requested names.)
    candidates: list[tuple[int | None, str]] = []
    seen_names: set[str] = set()
    for orig_idx, raw_name in enumerate(citing_work.authors):
        cleaned = raw_name.strip()
        if not cleaned or cleaned in seen_names:
            continue
        seen_names.add(cleaned)
        if cleaned in excluded_exact or normalize_person_name(cleaned) in excluded_norm:
            continue
        candidates.append((orig_idx, cleaned))
    for raw_name in extra_requested_names:
        cleaned = raw_name.strip()
        if not cleaned or cleaned in seen_names:
            continue
        seen_names.add(cleaned)
        if cleaned in excluded_exact or normalize_person_name(cleaned) in excluded_norm:
            continue
        candidates.append((None, cleaned))

    version_year: int | None = None
    for d_str in (citing_version.date_range.date_from, citing_version.date_range.date_to):
        if d_str:
            ym = re.search(r"\b(19\d{2}|20\d{2})\b", d_str)
            if ym:
                version_year = int(ym.group(1))
                break
    # Catalog publication year is not proof of the date of this particular version.
    if not citing_version.date_range.date_from:
        version_year = None

    new_evidences: list[Evidence] = []
    attributions: list[PersonAttribution] = []
    candidate_matched_cnt = 0
    pdf_located_cnt = 0
    verified_identity_cnt = 0
    ambiguities: list[dict[str, Any]] = []
    verified_sources: list[dict[str, Any]] = []

    for slot_idx, (orig_pos, author_name) in enumerate(candidates):
        honor_matches = honor_registry.lookup_candidates(author_name)
        matched_span = _locate_author_on_page1(author_name, audit_pages)

        # Only resolve initials through explicit aliases in a unique, corroborated
        # roster record. Never infer a full name from just first initial + surname.
        if matched_span is None and honor_matches:
            options = {
                (rec.person_id, span)
                for rec in honor_matches if rec.is_publishable_official_evidence()
                and any(strip_diacritics(kw).lower() in p1_low for kw in rec.affiliation_keywords if kw.strip())
                and normalize_person_name(author_name) in {
                    normalize_person_name(n) for n in [rec.canonical_name, *rec.name_aliases]
                }
                for span in [_locate_author_on_page1(rec.canonical_name, audit_pages)]
                if span and span[0] < 1600 and not re.search(r"(?i)\babstract\b", p1_text[:span[0]])
            }
            if len(options) == 1:
                person_id, matched_span = options.pop()
                honor_matches = [r for r in honor_matches if r.person_id == person_id]
        if matched_span is None:
            if honor_matches:
                candidate_matched_cnt += 1
                ambiguities.append(
                    {
                        "author_name": author_name,
                        "reason": "metadata_name_matched_roster_but_absent_from_pdf_page1_byline",
                        "candidate_honors": [r.honor for r in honor_matches],
                        "expected_affiliations": [
                            kw for r in honor_matches for kw in r.affiliation_keywords
                        ],
                    }
                )
            continue

        pdf_located_cnt += 1
        after_author = p1_text[matched_span[1] : matched_span[1] + 55]
        printed_fellow = _detect_printed_fellow(after_author)
        if honor_matches or printed_fellow:
            candidate_matched_cnt += 1

        verified_record: AuthoritativeHonorRecord | None = None
        unverified_candidate_rec: AuthoritativeHonorRecord | None = None
        for rec in honor_matches:
            if (
                not rec.affiliation_keywords
                or any(strip_diacritics(kw).lower() in p1_low for kw in rec.affiliation_keywords)
            ):
                if (rec.is_publishable_official_evidence()
                        and rec.source_url.split("#")[0] != (audit_pages.source_url or "").split("#")[0]):
                    verified_record = rec
                    break
                if unverified_candidate_rec is None:
                    unverified_candidate_rec = rec

        if verified_record and len({r.person_id for r in honor_matches
                                    if r.is_publishable_official_evidence()
                                    and (not r.affiliation_keywords or any(
                                        strip_diacritics(k).lower() in p1_low for k in r.affiliation_keywords))}) > 1:
            verified_record = None
        if honor_matches and verified_record is None and not printed_fellow:
            if unverified_candidate_rec is not None:
                ambiguities.append(
                    {
                        "author_name": author_name,
                        "reason": "candidate_lead_only_missing_verified_official_quote",
                        "candidate_honors": [unverified_candidate_rec.honor],
                        "expected_affiliations": list(unverified_candidate_rec.affiliation_keywords),
                        "source_locator": unverified_candidate_rec.source_locator,
                    }
                )
            else:
                ambiguities.append(
                    {
                        "author_name": author_name,
                        "reason": "homonym_or_uncorroborated_affiliation_on_pdf_page1",
                        "candidate_honors": [r.honor for r in honor_matches],
                        "expected_affiliations": [
                            kw for r in honor_matches for kw in r.affiliation_keywords
                        ],
                    }
                )

        if verified_record is None and not printed_fellow:
            if author_name not in extra_requested_names:
                continue

        if verified_record:
            verified_identity_cnt += 1
        cs, ce = matched_span
        line_start = p1_text.rfind("\n", 0, cs) + 1
        line_end = p1_text.find("\n", ce)
        if line_end == -1:
            line_end = min(len(p1_text), ce + 120)
        slice_start = max(line_start, cs - 20)
        slice_end = min(line_end, ce + 100)
        byline_quote = p1_text[slice_start:slice_end]

        ver_slug = _slug(audit_pages.version_id)
        byline_ev_id = f"ev:byline:{edge.edge_id}:{ver_slug}:{slot_idx}"
        src_url = (
            f"{audit_pages.source_url}#page=1"
            if audit_pages.source_url and "#page=" not in audit_pages.source_url
            else audit_pages.source_url
        )
        new_evidences.append(
            Evidence(
                evidence_id=byline_ev_id,
                kind="byline",
                work_id=citing_work.work_id,
                version_id=audit_pages.version_id,
                source_url=src_url,
                locator=EvidenceLocator(
                    kind="pdf_char_range",
                    page=1,
                    section="Front Matter",
                    char_start=slice_start,
                    char_end=slice_end,
                    normalizer_version=audit_pages.normalizer_version,
                    page_text_sha256=p1.text_sha256,
                ),
                quote=byline_quote,
                content_sha256=audit_pages.content_sha256,
                excerpt_only=False,
                verified=True,
            )
        )

        # True role derived from original un-filtered author index
        role: Literal["first_author", "coauthor", "single_author"]
        if orig_pos == 0 and total_slots == 1:
            role = "single_author"
        elif orig_pos == 0:
            role = "first_author"
        else:
            role = "coauthor"
        role_cn = "第一作者" if role in {"first_author", "single_author"} else "共同作者"

        if verified_record is None and printed_fellow:
            ambiguities.append({
                "author_name": author_name, "candidate_honors": [printed_fellow],
                "reason": "printed_honor_needs_independent_source",
                "byline_evidence_id": byline_ev_id,
            })
            continue

        if verified_record is not None:
            honor_ev_id = f"ev:honor:{edge.edge_id}:{ver_slug}:{verified_record.person_id}"
            award_year = (
                int(verified_record.awarded_at[:4])
                if (verified_record.awarded_at and verified_record.awarded_at[:4].isdigit())
                else None
            )
            new_evidences.append(
                Evidence(
                    evidence_id=honor_ev_id,
                    kind="honor",
                    work_id=None,
                    version_id=None,
                    source_url=verified_record.source_url,
                    retrieved_at=verified_record.checked_at,
                    locator=EvidenceLocator(
                        kind="web_snapshot",
                        url=verified_record.source_url,
                        note=verified_record.source_locator,
                    ),
                    quote=verified_record.verbatim_quote.strip(),
                    verified=True,
                    metadata={
                        "awarded_at": verified_record.awarded_at,
                        "verification_status": verified_record.verification_status,
                        "official_source_locator": verified_record.source_locator,
                        "fact_summary": verified_record.fact_summary,
                        "quote_type": "verbatim_official_quote",
                        "source_page_sha256": verified_record.source_page_sha256,
                    },
                )
            )

            if award_year is None or version_year is None:
                temp_rel: Literal[
                    "prior_or_concurrent",
                    "subsequent_to_version",
                    "unknown_award_date",
                ] = "unknown_award_date"
            elif award_year > version_year:
                temp_rel = "subsequent_to_version"
            else:
                temp_rel = "prior_or_concurrent"

            support_group = [byline_ev_id, honor_ev_id]
            if version_date_evidence_id:
                support_group.insert(1, version_date_evidence_id)

            if temp_rel == "subsequent_to_version":
                stmt = (
                    f"该版施引论文（{version_year}）{role_cn} {verified_record.canonical_name} "
                    f"后于 {verified_record.awarded_at} 年入选 {verified_record.honor}（不前推为撰文当年头衔，亦不视为个人推荐）。"
                )
            elif temp_rel == "prior_or_concurrent":
                stmt = (
                    f"该版施引论文{role_cn} {verified_record.canonical_name} 为已核实 {verified_record.honor} "
                    f"（{verified_record.awarded_at} 年入选；仅陈述署名参与，不推断为个人背书）。"
                )
            else:
                stmt = (
                    f"该版施引论文{role_cn} {verified_record.canonical_name} 列入 {verified_record.honor} 名录（授予年份未确认，不推断撰文当年头衔）。"
                )

            attributions.append(
                PersonAttribution(
                    attribution_id=f"attr:{edge.edge_id}:{ver_slug}:{verified_record.person_id}",
                    edge_id=edge.edge_id,
                    person_id=verified_record.person_id,
                    person_name=verified_record.canonical_name,
                    version_id=audit_pages.version_id,
                    role=role,
                    honor=verified_record.honor,
                    awarded_at=verified_record.awarded_at,
                    temporal_relation=temp_rel,
                    text=stmt,
                    support_sets=[support_group],
                )
            )
            verified_sources.append(
                {
                    "person_name": verified_record.canonical_name,
                    "honor": verified_record.honor,
                    "awarded_at": verified_record.awarded_at,
                    "temporal_relation": temp_rel,
                    "source_url": verified_record.source_url,
                    "checked_at": verified_record.checked_at,
                }
            )

    uncovered_notes: list[str] = [
        "Audited against configured ACL/ISCA/ACM/IEEE Fellow domain subset; unindexed authors are never labeled non-notable."
    ]
    if pdf_located_cnt < len(candidates):
        uncovered_notes.append(
            f"{len(candidates) - pdf_located_cnt} metadata author(s) were not matched verbatim on PDF page 1."
        )

    audit_summary = EdgeIdentityAuditSummary(
        total_byline_author_slots=total_slots,
        checked_non_target_author_slots=len(candidates),
        candidate_matched_count=candidate_matched_cnt,
        pdf_byline_located_count=pdf_located_cnt,
        verified_identity_count=verified_identity_cnt,
        verified_honor_count=len(attributions),
        homonym_or_affiliation_ambiguities=ambiguities,
        verified_sources_and_dates=verified_sources,
        uncovered_scope_notes=uncovered_notes,
    )
    return new_evidences, attributions, audit_summary


def audit_person_attributions_across_versions(
    *,
    edge: CitationEdge,
    citing_work: Work,
    versions_with_pages: Sequence[tuple[WorkVersion, AuditPageIndex, str | None]],
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
    excluded_scholar_names: Sequence[str] = (),
) -> tuple[list[Evidence], list[PersonAttribution], EdgeIdentityAuditSummary]:
    """Audit citing authors across all inspected versions of an edge and merge summaries."""
    all_evs: list[Evidence] = []
    all_attrs: list[PersonAttribution] = []
    seen_ev_ids: set[str] = set()
    seen_attr_keys: set[tuple[str, str]] = set()
    last_summary = EdgeIdentityAuditSummary(total_byline_author_slots=len(citing_work.authors))

    for ver, pages, date_ev_id in versions_with_pages:
        evs, attrs, summary = audit_person_attributions_for_version(
            edge=edge,
            citing_work=citing_work,
            citing_version=ver,
            audit_pages=pages,
            version_date_evidence_id=date_ev_id,
            honor_registry=honor_registry,
            excluded_scholar_names=excluded_scholar_names,
        )
        for ev in evs:
            if ev.evidence_id not in seen_ev_ids:
                seen_ev_ids.add(ev.evidence_id)
                all_evs.append(ev)
        for att in attrs:
            key = (att.person_id, att.version_id)
            if key not in seen_attr_keys:
                seen_attr_keys.add(key)
                all_attrs.append(att)
        last_summary = summary

    last_summary = last_summary.model_copy(update={"verified_honor_count": len(all_attrs)})
    return all_evs, all_attrs, last_summary


class _LLMOnlineHonorJudgment(BaseModel):
    model_config = ConfigDict(extra="ignore")

    person_matched: bool
    holds_recognized_honor: bool
    honor_title: str | None
    awarded_year: int | None
    source_index: int | None
    verbatim_quote: str | None
    rationale: str


def _normalize_quote_for_containment(text: str) -> str:
    trans = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "\u00a0": " "})
    return " ".join(text.translate(trans).split())


def _quote_exists_verbatim_in_source(quote_text: str | None, source_text: str | None) -> bool:
    """Deterministic hard check: `quote_text` must appear verbatim (modulo whitespace/quote glyphs) in `source_text`."""
    if not quote_text or not source_text:
        return False
    nq = _normalize_quote_for_containment(quote_text)
    ns = _normalize_quote_for_containment(source_text)
    return len(nq) >= 15 and nq in ns


def identify_core_author_slots(
    citing_work: Work,
    audit_pages: AuditPageIndex,
    excluded_scholar_names: Sequence[str] = (),
    *,
    max_core_authors: int = 3,
) -> list[tuple[int, str, tuple[int, int]]]:
    """Identify core non-target authors (first/single, last/senior, or Page-1 `*`/`†`/corresponding) located on Page 1."""
    if not audit_pages.pages or not citing_work.authors:
        return []
    p1_text = audit_pages.pages[0].normalized_page_text
    excluded_exact = {n.strip() for n in excluded_scholar_names if n and n.strip()}
    excluded_norm = {
        normalize_person_name(n)
        for n in excluded_scholar_names
        if n and normalize_person_name(n)
    }

    total = len(citing_work.authors)
    core: list[tuple[int, str, tuple[int, int]]] = []
    seen_norm: set[str] = set()

    for orig_idx, raw_name in enumerate(citing_work.authors):
        cleaned = raw_name.strip()
        n_norm = normalize_person_name(cleaned)
        if not cleaned or not n_norm or n_norm in seen_norm:
            continue
        seen_norm.add(n_norm)
        if cleaned in excluded_exact or n_norm in excluded_norm:
            continue
        span = _locate_author_on_page1(cleaned, audit_pages)
        if span is None:
            continue
        cs, ce = span
        trailing = p1_text[ce : min(len(p1_text), ce + 20)]
        local_line = p1_text[max(0, cs - 30) : min(len(p1_text), ce + 110)].lower()
        is_corr = any(sym in trailing for sym in ("*", "†", "‡", "§", "✉")) or "correspond" in local_line
        is_first = orig_idx == 0
        is_last = total >= 2 and orig_idx == total - 1
        if _detect_printed_fellow(p1_text[ce:ce+55]):
            core.insert(0, (orig_idx, cleaned, span))
        elif is_first or is_last or is_corr:
            core.append((orig_idx, cleaned, span))
    return core[:max_core_authors]


_HEADER_NOISE_SUBSTRINGS: tuple[str, ...] = (
    "proceedings of",
    "transactions on",
    "association for",
    "annual meeting",
    "conference on",
    "journal of",
    "international conference",
    "workshop on",
    "findings of",
)

_INST_KW = r"(?:University|Institute|Laboratory|Labs|College|Academy|School|Hospital|Center|Centre)"
_PROPER_PHRASE = r"[A-Z][A-Za-z&'\-.]*(?:\s+(?:[A-Z][A-Za-z&'\-.]*|of|for|and|the|at|in)){0,6}"
_EN_INST_PATTERN = re.compile(
    rf"({_PROPER_PHRASE}\s+{_INST_KW}(?:\s+(?:of|for|at)\s+{_PROPER_PHRASE})?"
    rf"|{_INST_KW}\s+(?:of|for)\s+{_PROPER_PHRASE})"
)
_CJK_INST_PATTERN = re.compile(r"([\u4e00-\u9fff]{2,22}(?:大学|学院|研究院|研究所|实验室))")


def _extract_author_affiliation_hint(
    author_name: str,
    raw_citing_row: dict[str, Any] | None,
    p1_text: str,
    author_span_end: int = 0,
) -> str:
    target_norm = normalize_person_name(author_name)
    t_tokens = target_norm.split()
    for auth in (raw_citing_row or {}).get("authorships_detail") or []:
        if not isinstance(auth, dict):
            continue
        cand_norm = normalize_person_name(str(auth.get("display_name") or ""))
        c_tokens = cand_norm.split()
        exact_or_fl = cand_norm == target_norm or (
            len(t_tokens) >= 2
            and len(c_tokens) >= 2
            and t_tokens[0] == c_tokens[0]
            and t_tokens[-1] == c_tokens[-1]
        )
        if exact_or_fl:
            insts = [str(x).strip() for x in (auth.get("institutions") or []) if str(x).strip()]
            for inst_cand in insts:
                low_c = inst_cand.lower()
                if not any(noise in low_c for noise in _HEADER_NOISE_SUBSTRINGS):
                    return inst_cand[:100]

    start_idx = max(0, min(len(p1_text), author_span_end))
    window = p1_text[start_idx : min(len(p1_text), start_idx + 950)]
    abs_m = re.search(r"\bAbstract\b|摘\s*要", window, re.IGNORECASE)
    if abs_m:
        window = window[: abs_m.start()]

    for cjk_m in _CJK_INST_PATTERN.finditer(window):
        cand = cjk_m.group(1).strip()
        if len(cand) >= 4:
            return cand[:100]

    for en_m in _EN_INST_PATTERN.finditer(window):
        cand = " ".join(en_m.group(1).split()).strip(" ,.;:-*†‡§0123456789")
        low_c = cand.lower()
        if len(cand) >= 6 and not any(noise in low_c for noise in _HEADER_NOISE_SUBSTRINGS):
            return cand[:100]
    return ""


def _independent_page(source: dict[str, Any], paper_url: str | None) -> bool:
    url = str(source.get("source_url") or "")
    if source.get("provider") not in {"author_official_homepage", "society_directory"}:
        return False
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return False
    return (parts.scheme == "https" and bool(host)
            and url.split("#")[0] != (paper_url or "").split("#")[0]
            and not parts.path.lower().endswith(".pdf")
            and not re.search(r"(?:^|\.)(?:arxiv|wikipedia|wikidata|openalex)\.org$", host))


def _honor_quote_matches(author: str, title: str, quote: str) -> bool:
    words = set(re.findall(r"\w+", normalize_person_name(quote)))
    required = normalize_person_name(author).split()
    return bool(required and required[-1] in words and required[0] in words
                and all(token in words for token in re.findall(r"\w+", title.lower())))


async def verify_core_authors_online_honors_async(
    *,
    edge: CitationEdge,
    citing_work: Work,
    citing_version: WorkVersion,
    audit_pages: AuditPageIndex,
    version_date_evidence_id: str | None,
    existing_attributions: Sequence[PersonAttribution],
    existing_summary: EdgeIdentityAuditSummary,
    gateway: LLMGateway,
    ledger: StudyLedger | None = None,
    study_id: str | None = None,
    recognized_honors: Sequence[str] = (),
    raw_citing_row: dict[str, Any] | None = None,
    excluded_scholar_names: Sequence[str] = (),
    allow_network: bool = False,
    cache_dir: Path = CACHE,
    session_cache: dict[str, dict[str, Any]] | None = None,
    max_online_queries_per_study: int = 12,
    http_get: Callable[..., Any] | None = None,
    http_post: Callable[..., Any] | None = None,
) -> tuple[list[Evidence], list[PersonAttribution], EdgeIdentityAuditSummary, int]:
    """Post-L4 online honor verification for core authors on positive edges with dual deterministic hard checks."""
    if not allow_network or is_offline_enforced() or not audit_pages.pages:
        return [], [], existing_summary, 0

    version_year: int | None = None
    for d_str in (citing_version.date_range.date_from, citing_version.date_range.date_to):
        if d_str:
            ym = re.search(r"\b(19\d{2}|20\d{2})\b", d_str)
            if ym:
                version_year = int(ym.group(1))
                break
    # Catalog publication year is not proof of the date of this particular version.
    if not citing_version.date_range.date_from:
        version_year = None

    already_verified_norms = {
        normalize_person_name(a.person_name or a.person_id)
        for a in existing_attributions
        if a.honor
    }
    core_slots = identify_core_author_slots(
        citing_work, audit_pages, excluded_scholar_names
    )
    if not core_slots:
        return [], [], existing_summary, 0

    p1 = audit_pages.pages[0]
    p1_text = p1.normalized_page_text
    total_slots = len(citing_work.authors)
    ver_slug = _slug(audit_pages.version_id)
    online_cache_dir = cache_dir / "honors_online"
    honors_list_str = ", ".join(recognized_honors) if recognized_honors else (
        "Turing Award, Nobel Prize, Fields Medal, National Academy Academician / 院士, ACM Fellow, IEEE Fellow, ACL Fellow, AAAI Fellow, ISCA Fellow"
    )

    new_evs: list[Evidence] = []
    new_attrs: list[PersonAttribution] = []
    verified_sources = list(existing_summary.verified_sources_and_dates)
    queries_made = 0

    for orig_idx, author_name, (cs, ce) in core_slots:
        n_norm = normalize_person_name(author_name)
        if n_norm in already_verified_norms:
            continue
        aff_hint = _extract_author_affiliation_hint(
            author_name, raw_citing_row, p1_text, author_span_end=ce
        )
        ckey = hashlib.sha256(f"v3|{n_norm}|{aff_hint.lower()[:80]}|{citing_work.work_id}".encode("utf-8")).hexdigest()[:24]

        cached_entry: dict[str, Any] | None = None
        if session_cache is not None and ckey in session_cache:
            cached_entry = session_cache[ckey]
        else:
            cfile = online_cache_dir / f"{ckey}.json"
            if cfile.is_file():
                try:
                    loaded = json.loads(cfile.read_text(encoding="utf-8"))
                    # Accept cached negative entries ONLY when actual online sources were retrieved & evaluated
                    if isinstance(loaded, dict) and (
                        loaded.get("verified_honor") is not None
                        or int(loaded.get("sources_checked_count") or 0) > 0
                    ):
                        cached_entry = loaded
                        if session_cache is not None:
                            session_cache[ckey] = cached_entry
                except Exception:
                    cached_entry = None

        if cached_entry is None:
            # Cap study-wide online honor queries so unindexed authors never exhaust shared external_queries quota
            if session_cache is not None:
                study_q_meta = session_cache.get("__meta_online_queries__")
                current_study_q = int((study_q_meta or {}).get("count", 0)) if isinstance(study_q_meta, dict) else 0
            else:
                current_study_q = queries_made
            if current_study_q >= max_online_queries_per_study:
                break
            if ledger is not None and study_id is not None:
                if not ledger.record_external_usage(study_id, external_queries=1):
                    break
            queries_made += 1
            if session_cache is not None:
                session_cache["__meta_online_queries__"] = {"count": current_study_q + 1}
            sources = await asyncio.to_thread(
                fetch_author_honor_evidence_bundle,
                author_name,
                affiliation_hint=aff_hint,
                allow_network=True,
                http_get=http_get,
                http_post=http_post,
            )
            checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            verified_honor_payload: dict[str, Any] | None = None
            llm_evaluated_ok = False

            # Discovery snippets, self-declared profiles and knowledge graphs
            # are leads only. Verify a retrieved primary page, not a search hit.
            sources = [s for s in sources if _independent_page(s, audit_pages.source_url)]
            if sources:
                src_blocks = "\n\n".join(
                    f"[Source {i}] provider={s['provider']} | url={s['source_url']}\n{s['text']}"
                    for i, s in enumerate(sources)
                )
                llm_res = await gateway.chat_structured(
                    messages=[
                        {"role": "system", "content": ONLINE_HONOR_VERIFIER_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Citing Paper Title: {citing_work.title}\n"
                                f"Citing Paper Year: {version_year or 'unknown'}\n"
                                f"Target Author to Verify: {author_name}\n"
                                f"Author Affiliation Hint: {aff_hint or 'see Page 1 front matter below'}\n"
                                f"Page-1 Front Matter Excerpt:\n{p1_text[:1200]}\n\n"
                                f"Recognized Top Scholarly Honors:\n{honors_list_str}\n\n"
                                f"Retrieved Sources:\n{src_blocks}"
                            ),
                        },
                    ],
                    response_model=_LLMOnlineHonorJudgment,
                    role="honor_verifier",
                    edge_id=edge.edge_id,
                    step_id=f"online_honor_{_slug(author_name)}",
                    max_tokens=1400,
                )
                if llm_res.ok and llm_res.parsed is not None:
                    llm_evaluated_ok = True
                    j = llm_res.parsed
                    if (
                        j.person_matched
                        and j.holds_recognized_honor
                        and j.honor_title
                        and j.verbatim_quote
                        and j.source_index is not None
                        and 0 <= j.source_index < len(sources)
                    ):
                        chosen_src = sources[j.source_index]
                        s_url = str(chosen_src.get("source_url") or "").strip()
                        s_txt = str(chosen_src.get("text") or "")
                        # Deterministic Hard Check 1: exact verbatim quote containment in retrieved source text!
                        if (_quote_exists_verbatim_in_source(j.verbatim_quote, s_txt)
                                and (not recognized_honors or j.honor_title.strip() in recognized_honors)
                                and _honor_quote_matches(author_name, j.honor_title, j.verbatim_quote[:480])):
                            verified_honor_payload = {
                                "honor_title": j.honor_title.strip(),
                                "awarded_year": j.awarded_year if (j.awarded_year and 1900 <= j.awarded_year <= 2100 and re.findall(r"\b(?:19|20)\d{2}\b", j.verbatim_quote[:480]) == [str(j.awarded_year)]) else None,
                                "source_url": s_url,
                                "provider": str(chosen_src.get("provider") or "web"),
                                "verbatim_quote": j.verbatim_quote.strip()[:480],
                                "page_sha256": hashlib.sha256(s_txt.encode("utf-8")).hexdigest(),
                                "checked_at": checked_at,
                                "rationale": j.rationale.strip()[:240],
                            }

            cached_entry = {
                "author_name": author_name,
                "affiliation_hint": aff_hint,
                "checked_at": checked_at,
                "sources_checked_count": len(sources),
                "retrieval_status": (
                    "evaluated"
                    if (sources and llm_evaluated_ok)
                    else ("llm_failed" if sources else "empty_or_unreachable")
                ),
                "verified_honor": verified_honor_payload,
            }
            # Persist to disk ONLY when >=1 real online source was retrieved and evaluated (prevents 403/timeout negative-cache poisoning)
            if sources and llm_evaluated_ok:
                try:
                    online_cache_dir.mkdir(parents=True, exist_ok=True)
                    (online_cache_dir / f"{ckey}.json").write_text(
                        json.dumps(cached_entry, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
            if session_cache is not None:
                session_cache[ckey] = cached_entry

        vh = (cached_entry or {}).get("verified_honor")
        if not isinstance(vh, dict) or not vh.get("honor_title") or not vh.get("source_url") or not vh.get("verbatim_quote"):
            continue

        if recognized_honors and vh["honor_title"] not in recognized_honors:
            continue
        # Deterministic Hard Check 2: temporal relation vs THIS edge's version_year
        award_yr = vh.get("awarded_year")
        if not isinstance(award_yr, int) or version_year is None:
            temp_rel: Literal["prior_or_concurrent", "subsequent_to_version", "unknown_award_date"] = "unknown_award_date"
        elif award_yr > version_year:
            temp_rel = "subsequent_to_version"
        else:
            temp_rel = "prior_or_concurrent"

        line_start = p1_text.rfind("\n", 0, cs) + 1
        line_end = p1_text.find("\n", ce)
        if line_end == -1:
            line_end = min(len(p1_text), ce + 120)
        slice_start = max(line_start, cs - 20)
        slice_end = min(line_end, ce + 100)
        byline_quote = p1_text[slice_start:slice_end]

        byline_ev_id = f"ev:byline:{edge.edge_id}:{ver_slug}:online_{orig_idx}"
        src_pdf_url = (
            f"{audit_pages.source_url}#page=1"
            if audit_pages.source_url and "#page=" not in audit_pages.source_url
            else audit_pages.source_url
        )
        new_evs.append(
            Evidence(
                evidence_id=byline_ev_id,
                kind="byline",
                work_id=citing_work.work_id,
                version_id=audit_pages.version_id,
                source_url=src_pdf_url,
                locator=EvidenceLocator(
                    kind="pdf_char_range",
                    page=1,
                    section="Front Matter",
                    char_start=slice_start,
                    char_end=slice_end,
                    normalizer_version=audit_pages.normalizer_version,
                    page_text_sha256=p1.text_sha256,
                ),
                quote=byline_quote,
                content_sha256=audit_pages.content_sha256,
                excerpt_only=False,
                verified=True,
            )
        )

        person_slug = _slug(author_name)
        honor_ev_id = f"ev:honor_online:{edge.edge_id}:{ver_slug}:{person_slug}"
        award_str = str(award_yr) if isinstance(award_yr, int) else None
        new_evs.append(
            Evidence(
                evidence_id=honor_ev_id,
                kind="honor",
                work_id=None,
                version_id=None,
                source_url=str(vh["source_url"]),
                retrieved_at=str(vh.get("checked_at") or "online"),
                locator=EvidenceLocator(
                    kind="web_snapshot",
                    url=str(vh["source_url"]),
                    note=f"Online verified source ({vh.get('provider', 'web')})",
                ),
                quote=str(vh["verbatim_quote"]),
                content_sha256=None,
                verified=True,
                metadata={
                    "awarded_at": award_str,
                    "page_sha256": vh.get("page_sha256"),
                    "provider": vh.get("provider"),
                },
            )
        )

        role: Literal["first_author", "coauthor", "single_author"]
        if orig_idx == 0 and total_slots == 1:
            role = "single_author"
        elif orig_idx == 0:
            role = "first_author"
        else:
            role = "coauthor"
        role_cn = "第一作者" if role in {"first_author", "single_author"} else "共同作者"

        support_group = [byline_ev_id, honor_ev_id]
        if version_date_evidence_id:
            support_group.insert(1, version_date_evidence_id)

        h_title = str(vh["honor_title"])
        if temp_rel == "subsequent_to_version":
            stmt = (
                f"该版施引论文（{version_year}）{role_cn} {author_name} "
                f"后于 {award_str} 年入选 {h_title}（不前推为撰文当年头衔，亦不视为个人推荐）。"
            )
        elif temp_rel == "prior_or_concurrent":
            stmt = (
                f"该版施引论文{role_cn} {author_name} 为已核实 {h_title} "
                f"（{award_str} 年入选；仅陈述署名参与，不推断为个人背书）。"
            )
        else:
            stmt = (
                f"该版施引论文{role_cn} {author_name} 经在线权威来源核实为 {h_title}（授予年份未载明，不推断撰文当年头衔）。"
            )

        new_attrs.append(
            PersonAttribution(
                attribution_id=f"attr:{edge.edge_id}:{ver_slug}:online_{person_slug}",
                edge_id=edge.edge_id,
                person_id=f"person:{person_slug}",
                person_name=author_name,
                version_id=audit_pages.version_id,
                role=role,
                honor=h_title,
                awarded_at=award_str,
                temporal_relation=temp_rel,
                affiliation_in_version=aff_hint or None,
                text=stmt,
                support_sets=[support_group],
            )
        )
        verified_sources.append(
            {
                "person_name": author_name,
                "honor": h_title,
                "awarded_at": award_str,
                "temporal_relation": temp_rel,
                "source_url": str(vh["source_url"]),
                "checked_at": str(vh.get("checked_at") or "online"),
            }
        )
        already_verified_norms.add(n_norm)

    updated_summary = existing_summary.model_copy(
        update={
            "verified_identity_count": existing_summary.verified_identity_count + len(new_attrs),
            "verified_honor_count": existing_summary.verified_honor_count + len(new_attrs),
            "verified_sources_and_dates": verified_sources,
        }
    )
    return new_evs, new_attrs, updated_summary, queries_made
