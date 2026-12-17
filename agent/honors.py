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

from pathlib import Path
import re
from typing import Any, Literal, Sequence
import unicodedata

from pydantic import Field

from backend.storage import ROOT as REPO_ROOT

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
    checked_at: str = "2026-12-15"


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
    sl = ground_quote(
        author_name,
        audit_pages,
        page_hint=1,
        allow_full_scan_fallback=False,
        allow_fuzzy=False,
    )
    if sl is not None and sl.page == 1:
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
    m = pat.search(p1_text)
    return (m.start(), m.end()) if m else None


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
    if version_year is None and citing_work.year:
        version_year = citing_work.year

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
        for rec in honor_matches:
            if (
                not rec.affiliation_keywords
                or any(strip_diacritics(kw).lower() in p1_low for kw in rec.affiliation_keywords)
                or printed_fellow
            ):
                verified_record = rec
                break

        if honor_matches and verified_record is None and not printed_fellow:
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
            honor_ev_id = f"ev:honor_byline:{edge.edge_id}:{ver_slug}:{slot_idx}"
            new_evidences.append(
                Evidence(
                    evidence_id=honor_ev_id,
                    kind="honor",
                    work_id=None,
                    version_id=None,
                    source_url=audit_pages.source_url,
                    locator=EvidenceLocator(
                        kind="pdf_char_range",
                        page=1,
                        char_start=slice_start,
                        char_end=slice_end,
                        normalizer_version=audit_pages.normalizer_version,
                        page_text_sha256=p1.text_sha256,
                        note=f"Printed {printed_fellow} designation in paper byline",
                    ),
                    quote=byline_quote,
                    content_sha256=audit_pages.content_sha256,
                    verified=True,
                    metadata={"awarded_year": version_year},
                )
            )
            support_group = [byline_ev_id, honor_ev_id]
            if version_date_evidence_id:
                support_group.insert(1, version_date_evidence_id)
            temp_byline: Literal["prior_or_concurrent", "unknown_award_date"] = (
                "prior_or_concurrent" if version_year is not None else "unknown_award_date"
            )
            attributions.append(
                PersonAttribution(
                    attribution_id=f"attr:{edge.edge_id}:{ver_slug}:{slot_idx}",
                    edge_id=edge.edge_id,
                    person_id=f"person:{_slug(author_name)}",
                    person_name=author_name,
                    version_id=audit_pages.version_id,
                    role=role,
                    honor=printed_fellow,
                    awarded_at=str(version_year) if version_year else None,
                    temporal_relation=temp_byline,
                    text=f"该版施引论文{role_cn} {author_name} 署名标注为 {printed_fellow}（共同署名不自动代表个人推荐）。",
                    support_sets=[support_group],
                )
            )
            verified_sources.append(
                {
                    "person_name": author_name,
                    "honor": printed_fellow,
                    "awarded_at": str(version_year) if version_year else None,
                    "temporal_relation": temp_byline,
                    "source_url": audit_pages.source_url,
                    "checked_at": "in_paper_byline",
                }
            )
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
                        note=verified_record.source_locator,
                    ),
                    quote=(
                        f"{verified_record.canonical_name} — {verified_record.honor}"
                        + (f" ({verified_record.awarded_at})" if verified_record.awarded_at else "")
                    ),
                    verified=True,
                    metadata={"awarded_at": verified_record.awarded_at},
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
