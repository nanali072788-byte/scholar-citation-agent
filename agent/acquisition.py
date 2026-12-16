"""Unified material acquisition, multi-signal identity verification, and version registration (`agent/acquisition`).

Eliminates duplicate acquisition paths across target and citing works (T2.2 & T2.3) and enforces
the strict, immutable pipeline order:

    acquire PDF bytes
    -> compute actual byte `content_sha256` (never URL cache hash!)
    -> whole-document `norm-v2` page normalization (`pdf_norm.normalize_document_pages`)
    -> extract actual PDF front-matter title region, byline authors, version & dates
    -> multi-signal identity verification (`confirmed` | `ambiguous` | `mismatch`)
    -> freeze `WorkVersion` (with non-null verifiable `snapshot_ref`) & `DocumentSnapshot`
    -> construct `ParsedDocumentIndex` ONCE with frozen `version_id` (zero post-hoc mutation)
    -> persist records & audit log.
"""
from __future__ import annotations

import calendar
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Literal, Sequence
import unicodedata
from urllib.parse import quote, urljoin, urlsplit

from pydantic import Field
import pypdf
import requests

from backend.storage import CACHE
from backend.tools.pdf import public_url

from .pdf_norm import (
    NORMALIZER_VERSION,
    NormalizedDocumentPages,
    extract_raw_pages_from_pdf,
    normalize_document_pages,
)
from .reading import ParsedDocumentIndex, index_normalized_document
from .schemas import (
    AccessRecord,
    AccessStatus,
    DateRange,
    DocumentIdentityRecord,
    DocumentSnapshot,
    ExcludedMarker,
    PageSnapshot,
    ParseRecord,
    SharedExcerptHint,
    StrictModel,
    Work,
    WorkVersion,
)
from .store import StudyStore

MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_REDIRECT_HOPS = 5

AUTHORIZED_OPEN_PDF_HOSTS: frozenset[str] = frozenset(
    {
        "aclanthology.org",
        "www.aclweb.org",
        "aclweb.org",
        "arxiv.org",
        "export.arxiv.org",
        "www.isca-archive.org",
        "isca-archive.org",
        "proceedings.neurips.cc",
        "papers.nips.cc",
        "hal.science",
        "openreview.net",
        "proceedings.mlr.press",
        "raw.githubusercontent.com",
        "openaccess.thecvf.com",
    }
)

CandidateSourceStage = Literal[
    "local_cache",
    "trusted_open_url",
    "deterministic_doi_mapping",
    "controlled_open_query",
    "public_preprint_fallback",
]

IdentityVerdict = Literal["confirmed", "ambiguous", "mismatch"]


# ---------------------------------------------------------------------------
# 1. Domain & Audit Models for Acquisition and Identity Verification
# ---------------------------------------------------------------------------


class CandidateMaterialSource(StrictModel):
    stage: CandidateSourceStage
    url: str | None = None
    local_path: str | None = None
    expected_stage: Literal["published", "preprint", "unknown"] = "unknown"
    provenance_note: str = ""


class AcquisitionAttemptLog(StrictModel):
    stage: str
    url: str | None = None
    local_path: str | None = None
    outcome: str
    detail: str = ""
    http_status: int | None = None
    redirect_chain: list[str] = Field(default_factory=list)
    content_sha256: str | None = None


class IdentityVerificationResult(StrictModel):
    verdict: IdentityVerdict
    matched_title: str | None = None
    verified_byline_authors: list[str] = Field(default_factory=list)
    pdf_byline_excerpt: str | None = None
    embedded_arxiv_id: str | None = None
    embedded_doi: str | None = None
    extracted_year: int | None = None
    signals_matched: list[str] = Field(default_factory=list)
    conflict_signals: list[str] = Field(default_factory=list)
    explanation: str = ""


class MaterialAcquisitionResult(StrictModel):
    work_id: str
    role: Literal["target", "citing", "candidate"] = "citing"
    access_status: str
    stop_reason: str | None = None
    resolved_url: str | None = None
    local_pdf_path: str | None = None
    version: WorkVersion | None = None
    snapshot: DocumentSnapshot
    doc_index: ParsedDocumentIndex | None = None
    identity_result: IdentityVerificationResult | None = None
    candidates_generated: list[CandidateMaterialSource] = Field(
        default_factory=list
    )
    attempts: list[AcquisitionAttemptLog] = Field(default_factory=list)
    fulltext_fetches_used: int = 0
    external_queries_used: int = 0


# ---------------------------------------------------------------------------
# 2. URL Normalization & Pure Ordered Candidate Source Generation
# ---------------------------------------------------------------------------


def normalize_doi_string(raw_doi: str | None) -> str | None:
    if not raw_doi:
        return None
    cleaned = raw_doi.strip()
    for pfx in ("https://doi.org/", "http://doi.org/", "doi:"):
        if cleaned.lower().startswith(pfx):
            cleaned = cleaned[len(pfx) :]
            break
    cleaned = cleaned.strip().rstrip(".")
    return cleaned.lower() or None


def resolve_authorized_open_pdf_url(raw_url: str | None) -> str | None:
    """Normalize a known legal open-access PDF URL; return `None` if host/scheme is out of scope."""
    if not raw_url or not str(raw_url).strip():
        return None
    trimmed = str(raw_url).strip()
    base = public_url(trimmed)
    if base:
        return base
    try:
        parts = urlsplit(trimmed)
    except ValueError:
        return None
    if parts.scheme not in {"https", "http"}:
        return None
    host = parts.netloc.lower()
    if host not in AUTHORIZED_OPEN_PDF_HOSTS:
        return None
    path_str = parts.path
    if host in {"arxiv.org", "export.arxiv.org"}:
        host = "arxiv.org"
        if path_str.startswith("/abs/"):
            path_str = "/pdf/" + path_str[len("/abs/") :]
    if host in {"www.aclweb.org", "aclweb.org"}:
        m = re.fullmatch(r"/(?:anthology/)?([A-Za-z0-9._\-]+?)(?:\.pdf)?/?", path_str)
        if m:
            return f"https://aclanthology.org/{m.group(1)}.pdf"
    if host == "aclanthology.org":
        m = re.fullmatch(r"/([A-Za-z0-9._\-]+?)(?:\.pdf)?/?", path_str)
        if m:
            return f"https://aclanthology.org/{m.group(1)}.pdf"
    return f"https://{host}{path_str}" + (f"?{parts.query}" if parts.query else "")


def map_doi_to_authorized_open_urls(
    raw_doi: str | None,
) -> list[tuple[str, Literal["published", "preprint", "unknown"], str]]:
    """Deterministic, tested open-access DOI mappings (zero network).

    Handles:
    - ACL Anthology DOIs: `10.18653/v1/<acl_id>`
      * Modern IDs (`2020.acl-main.1`..`2026.*`): `https://aclanthology.org/<id>.pdf`
      * Legacy IDs (`p18-1133`, `n19-1423`, `w17-5501`): canonical uppercase prefix `P18-1133.pdf`
        followed by lowercase fallback `p18-1133.pdf`.
    - arXiv DOIs: `10.48550/arxiv.<id>` -> `https://arxiv.org/pdf/<id>.pdf` (`preprint`).
    """
    doi = normalize_doi_string(raw_doi)
    if not doi:
        return []
    mapped: list[tuple[str, Literal["published", "preprint", "unknown"], str]] = []
    if doi.startswith("10.18653/v1/"):
        acl_id = doi[len("10.18653/v1/") :].strip("/")
        if re.fullmatch(r"[A-Za-z0-9._\-]+", acl_id):
            if re.fullmatch(r"[a-z]{1,2}\d{2}-\d{3,5}", acl_id):
                # Pre-2020 ACL Anthology canonicalizes venue letters to uppercase (e.g. P18-1133)
                dash_idx = acl_id.index("-")
                prefix = acl_id[:dash_idx]
                alpha_part = re.match(r"^[a-z]+", prefix)
                if alpha_part:
                    elen = len(alpha_part.group(0))
                    upper_id = prefix[:elen].upper() + acl_id[elen:]
                    mapped.append(
                        (
                            f"https://aclanthology.org/{upper_id}.pdf",
                            "published",
                            f"acl_doi_mapping:{doi}->{upper_id}",
                        )
                    )
            mapped.append(
                (
                    f"https://aclanthology.org/{acl_id}.pdf",
                    "published",
                    f"acl_doi_mapping:{doi}->{acl_id}",
                )
            )
    elif doi.startswith("10.48550/arxiv."):
        arxiv_id = doi[len("10.48550/arxiv.") :].strip("/")
        if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", arxiv_id):
            mapped.append(
                (
                    f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                    "preprint",
                    f"arxiv_doi_mapping:{doi}",
                )
            )
    return mapped


def _infer_stage_from_url(
    url: str | None,
    default: Literal["published", "preprint", "unknown"] = "unknown",
) -> Literal["published", "preprint", "unknown"]:
    if not url:
        return default
    low = url.lower()
    if "arxiv.org/" in low:
        return "preprint"
    if any(
        h in low
        for h in (
            "aclanthology.org/",
            "isca-archive.org/",
            "proceedings.neurips.cc/",
            "proceedings.mlr.press/",
            "openaccess.thecvf.com/",
        )
    ):
        return "published"
    return default


def generate_candidate_sources(
    work: Work,
    *,
    raw_row: dict[str, Any] | None = None,
    cache_dir: Path = CACHE,
    sha_cache_index: dict[str, Path] | None = None,
) -> tuple[list[CandidateMaterialSource], bool]:
    """Pure, zero-network ordered candidate generator.

    Returns `(ordered_candidates, had_unsupported_raw_url)`.
    Order:
    1. `local_cache` (content_sha256 match or URL-hash cache hit)
    2. `trusted_open_url` (`checked_url`, `pdf_url`, `source_url`)
    3. `deterministic_doi_mapping` (`10.18653/v1/...`, `10.48550/arxiv....`)
    """
    row = raw_row or {}
    raw_urls: list[tuple[str, str]] = []
    for key in ("checked_url", "pdf_url", "source"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            raw_urls.append((key, val.strip()))
    src_u = work.source_ids.get("source_url")
    if src_u and all(src_u != u for _, u in raw_urls):
        raw_urls.append(("work_source_url", src_u))

    doi = row.get("doi") or work.source_ids.get("doi")
    doi_mapped = map_doi_to_authorized_open_urls(doi)

    had_unsupported_url = False
    trusted_urls: list[tuple[str, Literal["published", "preprint", "unknown"], str]] = []
    seen_urls: set[str] = set()

    for label, u in raw_urls:
        if "openalex.org/W" in u:
            continue
        norm_u = resolve_authorized_open_pdf_url(u)
        if norm_u is None:
            had_unsupported_url = True
            continue
        if norm_u not in seen_urls:
            seen_urls.add(norm_u)
            trusted_urls.append(
                (norm_u, _infer_stage_from_url(norm_u), f"trusted_{label}")
            )

    doi_candidates: list[tuple[str, Literal["published", "preprint", "unknown"], str]] = []
    for m_url, m_stage, m_note in doi_mapped:
        if m_url not in seen_urls:
            seen_urls.add(m_url)
            doi_candidates.append((m_url, m_stage, m_note))

    # Stage 1: Check local cache first (both content_sha256 and URL-hash files)
    local_candidates: list[CandidateMaterialSource] = []
    seen_paths: set[str] = set()

    upstream_sha = row.get("sha256")
    if isinstance(upstream_sha, str) and len(upstream_sha) == 64 and sha_cache_index:
        cpath = sha_cache_index.get(upstream_sha)
        if cpath is not None and cpath.is_file():
            seen_paths.add(str(cpath))
            first_u = trusted_urls[0][0] if trusted_urls else None
            local_candidates.append(
                CandidateMaterialSource(
                    stage="local_cache",
                    url=first_u,
                    local_path=str(cpath),
                    expected_stage=_infer_stage_from_url(first_u),
                    provenance_note=f"cache_by_content_sha256:{upstream_sha[:12]}",
                )
            )

    url_probe_list: list[tuple[str, str, Literal["published", "preprint", "unknown"]]] = []
    for norm_u, stg, _ in [*trusted_urls, *doi_candidates]:
        url_probe_list.append((norm_u, norm_u, stg))
    for _lbl, raw_u in raw_urls:
        norm_u = resolve_authorized_open_pdf_url(raw_u)
        if norm_u and raw_u != norm_u:
            url_probe_list.append((raw_u, norm_u, _infer_stage_from_url(norm_u)))

    if cache_dir.is_dir():
        for cache_key_url, canonical_u, stg in url_probe_list:
            ukey = hashlib.sha256(cache_key_url.encode("utf-8")).hexdigest()
            cfile = cache_dir / f"{ukey}.pdf"
            if cfile.is_file() and str(cfile) not in seen_paths:
                try:
                    if cfile.read_bytes()[:5] == b"%PDF-":
                        seen_paths.add(str(cfile))
                        local_candidates.append(
                            CandidateMaterialSource(
                                stage="local_cache",
                                url=canonical_u,
                                local_path=str(cfile),
                                expected_stage=stg,
                                provenance_note=f"cache_by_url_key:{ukey[:12]}",
                            )
                        )
                except OSError:
                    pass

    # Stage 2 & 3: Network-eligible trusted open URLs and deterministic DOI mappings
    remote_trusted = [
        CandidateMaterialSource(
            stage="trusted_open_url",
            url=u,
            expected_stage=stg,
            provenance_note=note,
        )
        for u, stg, note in trusted_urls
    ]
    remote_doi = [
        CandidateMaterialSource(
            stage="deterministic_doi_mapping",
            url=u,
            expected_stage=stg,
            provenance_note=note,
        )
        for u, stg, note in doi_candidates
    ]

    return [*local_candidates, *remote_trusted, *remote_doi], had_unsupported_url


# ---------------------------------------------------------------------------
# 3. Version / Date Extraction & Multi-Signal Identity Verification
# ---------------------------------------------------------------------------

_MONTH_NAME_TO_NUM: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_ARXIV_PAGE1_STAMP_RE = re.compile(
    r"arXiv:\s*(\d{4}\.\d{4,5}(?:v(\d+))?)\s*\[[^\]]+\]\s*(\d{1,2})\s+([A-Za-z]{3,9})\.?\s+(19\d{2}|20\d{2})",
    re.IGNORECASE,
)

_PROCEEDINGS_CROSS_MONTH_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\s*[–—\-]\s*"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),?\s+(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)

_PROCEEDINGS_SAME_MONTH_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\s*[–—\-]\s*(\d{1,2}),?\s+(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)

_ARXIV_ID_YYMM_RE = re.compile(
    r"(?:arxiv(?:\.org/(?:pdf|abs)/|[:\s]+)|abs/)(\d{2})(\d{2})\.\d{4,5}(?:v\d+)?",
    re.IGNORECASE,
)

_ARXIV_BASE_ID_RE = re.compile(
    r"arXiv:\s*(\d{4}\.\d{4,5})(?:v(\d+))?",
    re.IGNORECASE,
)

_EMBEDDED_DOI_RE = re.compile(
    r"\b(?:DOI:\s*|https?://doi\.org/)(10\.\d{4,9}/[A-Za-z0-9._;()/\-:]+)",
    re.IGNORECASE,
)

_TITLE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "for",
        "in",
        "on",
        "to",
        "with",
        "and",
        "via",
        "by",
        "from",
        "at",
        "as",
        "is",
        "are",
    }
)

_CONFLICT_PREFIX_RE = re.compile(
    r"\b(?:erratum\s+to|erratum\s*:|corrigendum\s+to|corrigendum\s*:|"
    r"retraction\s+of|retracted\s*:|comment\s+on|comments\s+on|"
    r"reply\s+to|response\s+to|book\s+review\s*:|review\s+of)\s*$",
    re.IGNORECASE,
)

_SUBTITLE_EXTENSION_RE = re.compile(
    r"^\s*(?::\s*[A-Za-z0-9]{2,}|[–—\-]\s+[A-Za-z0-9]{2,}|"
    r"\b(?:for|with|via|using|towards|under|in|on|across|from|of|by|based)\s+[A-Za-z0-9][A-Za-z0-9\-]{2,})",
    re.IGNORECASE,
)


def _fold_ascii(text: str) -> str:
    text = (
        text.replace("ı", "i")
        .replace("İ", "I")
        .replace("ß", "ss")
        .replace("ø", "o")
        .replace("Ø", "O")
        .replace("ł", "l")
        .replace("Ł", "L")
        .replace("æ", "ae")
        .replace("œ", "oe")
    )
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )


def _arxiv_yymm_to_month_range(yy_str: str, mm_str: str) -> DateRange | None:
    yy, mm = int(yy_str), int(mm_str)
    if not (7 <= yy <= 35 and 1 <= mm <= 12):
        return None
    year = 2000 + yy
    last_day = calendar.monthrange(year, mm)[1]
    return DateRange(
        date_from=f"{year:04d}-{mm:02d}-01",
        date_to=f"{year:04d}-{mm:02d}-{last_day:02d}",
        date_basis="month_bound",
    )


def infer_base_version_id(
    work_id: str,
    url: str | None,
    year: int | None,
) -> str:
    if url:
        arxiv_m = re.search(
            r"arxiv\.org/(?:pdf|abs)/(\d{4}\.\d{4,5}(?:v\d+)?)",
            url,
            re.IGNORECASE,
        )
        if arxiv_m:
            return f"arXiv:{arxiv_m.group(1)}"
        acl_m = re.search(
            r"aclanthology\.org/([A-Za-z0-9._\-]+?)(?:\.pdf)?(?:$|\?)",
            url,
            re.IGNORECASE,
        )
        if acl_m:
            return f"acl:{acl_m.group(1)}"
        isca_m = re.search(
            r"isca-archive\.org/([^/]+/[^/?]+?)(?:\.pdf)?(?:$|\?)",
            url,
            re.IGNORECASE,
        )
        if isca_m:
            return f"isca:{isca_m.group(1)}"
        hal_m = re.search(r"hal\.science/(hal-\d+(?:v\d+)?)", url, re.IGNORECASE)
        if hal_m:
            return f"hal:{hal_m.group(1)}"
    return f"ver:{work_id}:{year or 'unknown'}"


def extract_version_and_date_from_pages(
    pages: Sequence[PageSnapshot] | None,
    *,
    work_id: str,
    source_url: str | None,
    fallback_year: int | None,
) -> tuple[str, str | None, Literal["published", "preprint", "unknown"], DateRange]:
    """Resolve frozen `(version_id, version_label, publication_stage, DateRange)` BEFORE indexing."""
    base_vid = infer_base_version_id(work_id, source_url, fallback_year)
    stage: Literal["published", "preprint", "unknown"] = _infer_stage_from_url(
        source_url, default="unknown"
    )

    if pages:
        p1_raw = pages[0].raw_page or pages[0].normalized_page_text
        p1_norm = pages[0].normalized_page_text
        stamp_m = _ARXIV_PAGE1_STAMP_RE.search(p1_raw) or _ARXIV_PAGE1_STAMP_RE.search(
            p1_norm
        )
        if stamp_m:
            arxiv_full_id = stamp_m.group(1)
            v_num = stamp_m.group(2)
            day = int(stamp_m.group(3))
            mon_num = _MONTH_NAME_TO_NUM.get(stamp_m.group(4).lower().rstrip("."))
            yr = int(stamp_m.group(5))
            # Check if published conference line also appears at top of page 1
            if re.search(
                r"\bPublished\s+as\s+a\s+conference\s+paper\s+at\b",
                p1_norm[:320],
                re.IGNORECASE,
            ):
                eff_stage: Literal["published", "preprint", "unknown"] = "preprint"
            else:
                eff_stage = "preprint"
            if mon_num and 1 <= day <= 31:
                iso_d = f"{yr:04d}-{mon_num:02d}-{day:02d}"
                return (
                    f"arXiv:{arxiv_full_id}",
                    f"v{v_num}" if v_num else None,
                    eff_stage,
                    DateRange(
                        date_from=iso_d,
                        date_to=iso_d,
                        date_basis="submission_history",
                    ),
                )

        header_head = p1_norm[:520]
        cm = _PROCEEDINGS_CROSS_MONTH_RE.search(header_head)
        if cm:
            m1 = _MONTH_NAME_TO_NUM.get(cm.group(1).lower())
            d1 = int(cm.group(2))
            m2 = _MONTH_NAME_TO_NUM.get(cm.group(3).lower())
            d2 = int(cm.group(4))
            yr = int(cm.group(5))
            if m1 and m2 and 1 <= d1 <= 31 and 1 <= d2 <= 31:
                return (
                    base_vid,
                    None,
                    "published" if stage == "unknown" else stage,
                    DateRange(
                        date_from=f"{yr:04d}-{m1:02d}-{d1:02d}",
                        date_to=f"{yr:04d}-{m2:02d}-{d2:02d}",
                        date_basis="proceedings_month",
                    ),
                )

        sm = _PROCEEDINGS_SAME_MONTH_RE.search(header_head)
        if sm:
            m1 = _MONTH_NAME_TO_NUM.get(sm.group(1).lower())
            d1 = int(sm.group(2))
            d2 = int(sm.group(3))
            yr = int(sm.group(4))
            if m1 and 1 <= d1 <= d2 <= 31:
                return (
                    base_vid,
                    None,
                    "published" if stage == "unknown" else stage,
                    DateRange(
                        date_from=f"{yr:04d}-{m1:02d}-{d1:02d}",
                        date_to=f"{yr:04d}-{m1:02d}-{d2:02d}",
                        date_basis="proceedings_month",
                    ),
                )

        iso_lead = re.match(r"^(20\d{2}-\d{2}-\d{2})\b", header_head.strip())
        if iso_lead:
            d_str = iso_lead.group(1)
            return (
                base_vid,
                None,
                stage,
                DateRange(date_from=d_str, date_to=d_str, date_basis="exact_day"),
            )

    if source_url:
        ym = _ARXIV_ID_YYMM_RE.search(source_url)
        if ym:
            m_range = _arxiv_yymm_to_month_range(ym.group(1), ym.group(2))
            if m_range is not None:
                if (
                    isinstance(fallback_year, int)
                    and m_range.date_to is not None
                    and f"{fallback_year:04d}-12-31" > m_range.date_to
                ):
                    m_range = DateRange(
                        date_from=m_range.date_from,
                        date_to=f"{fallback_year:04d}-12-31",
                        date_basis="month_bound",
                    )
                return base_vid, None, "preprint", m_range

    if isinstance(fallback_year, int) and 1800 <= fallback_year <= 2200:
        return (
            base_vid,
            None,
            stage,
            DateRange(
                date_from=f"{fallback_year:04d}-01-01",
                date_to=f"{fallback_year:04d}-12-31",
                date_basis="year_bound",
            ),
        )
    return base_vid, None, stage, DateRange()


def _extract_front_title_zones(pages: Sequence[PageSnapshot]) -> list[str]:
    """Extract front-matter title/byline zones (pages 1..2, truncated before Abstract/Introduction)."""
    zones: list[str] = []
    for idx, p in enumerate(pages[:2]):
        txt = p.normalized_page_text
        if not txt.strip():
            continue
        # Only include page 2 if page 1 looks like a repository cover page (HAL, FnTIR, etc.) or lacks Abstract
        if idx == 1:
            p1_txt = pages[0].normalized_page_text
            is_cover_p1 = (
                bool(
                    re.search(
                        r"\b(?:HAL\s+Id:|Accepted\s+Manuscript|Downloaded\s+from|Cover\s+Page)\b",
                        p1_txt[:600],
                        re.IGNORECASE,
                    )
                )
                or not re.search(r"\bAbstract\b", p1_txt, re.IGNORECASE)
            )
            if not is_cover_p1:
                continue

        m_cut = re.search(
            r"(?:^|\n|\s)(?:Abstract(?:\s*[—:\-.]|\n|\s+[A-Z])|1\.?\s+Introduction\b|I\.?\s+INTRODUCTION\b)",
            txt,
        )
        if m_cut and m_cut.start() > 25:
            zones.append(txt[: m_cut.start() + 16])
        else:
            zones.append(txt[:1600])
    return zones


def _match_title_in_front_zones(
    expected_title: str,
    title_zones: Sequence[str],
    first_author_surname: str | None,
) -> tuple[bool, bool, str]:
    """Return `(matched, has_extension_or_commentary_conflict, note)`.

    Never confirms by colon-prefix alone or bare LCS ratio:
    requires full-title order-preserving local match within the title zone (allowing bounded
    decorative icon tokens like `spacee` or small-caps token concatenation).
    """
    exp_fold = _fold_ascii(expected_title).lower()
    exp_tokens = re.findall(r"[a-z0-9]+", exp_fold)
    if not exp_tokens:
        return False, False, "empty_expected_title"

    content_tokens = [
        t
        for t in exp_tokens
        if t not in _TITLE_STOPWORDS
        and (len(t) >= 3 or any(c.isdigit() for c in t))
    ]
    compact_exp = "".join(exp_tokens)

    for zone_raw in title_zones:
        zone_fold = _fold_ascii(zone_raw)
        zone_low = zone_fold.lower()

        # Tokenize with character spans so we can inspect immediately preceding & following text!
        tok_matches = list(re.finditer(r"[a-z0-9]+", zone_low))
        zone_tokens = [m.group(0) for m in tok_matches]

        # 1. Order-preserving bounded-gap token alignment (handles normal titles & decorative icons)
        for start_i, zt in enumerate(zone_tokens):
            if zt != exp_tokens[0] and not (
                len(exp_tokens[0]) >= 4 and zt.startswith(exp_tokens[0])
            ):
                continue
            pos = start_i
            matched: list[str] = [exp_tokens[0]]
            ok = True
            for et in exp_tokens[1:]:
                found_at: int | None = None
                for look in range(pos + 1, min(len(zone_tokens), pos + 4)):
                    cand = zone_tokens[look]
                    if cand == et or (len(et) >= 4 and et in cand):
                        found_at = look
                        break
                if found_at is not None:
                    matched.append(et)
                    pos = found_at
                elif et in _TITLE_STOPWORDS or len(et) <= 2:
                    continue
                else:
                    ok = False
                    break

            if ok and (pos - start_i) <= len(exp_tokens) + 4:
                matched_set = set(matched)
                if all(ct in matched_set for ct in content_tokens):
                    char_s = tok_matches[start_i].start()
                    char_e = tok_matches[pos].end()
                    prefix_ctx = zone_fold[max(0, char_s - 40) : char_s]
                    if _CONFLICT_PREFIX_RE.search(prefix_ctx):
                        return (
                            False,
                            True,
                            f"commentary_or_erratum_prefix:{prefix_ctx.strip()}",
                        )
                    # Guard against longer title sharing a short prefix (`Transfer Learning` vs `Transfer Learning for ...`)
                    suffix_ctx = zone_fold[char_e : min(len(zone_fold), char_e + 55)]
                    if first_author_surname:
                        fa_m = re.search(
                            re.escape(first_author_surname),
                            suffix_ctx,
                            re.IGNORECASE,
                        )
                        if fa_m:
                            suffix_ctx = suffix_ctx[: fa_m.start()]
                    if len(exp_tokens) <= 5 and _SUBTITLE_EXTENSION_RE.search(
                        suffix_ctx
                    ):
                        return (
                            False,
                            True,
                            f"longer_title_extension_detected:{suffix_ctx.strip()[:40]}",
                        )
                    gap = (pos - start_i + 1) - len(matched)
                    mode = (
                        "exact_ordered_title_zone"
                        if gap == 0
                        else f"ordered_title_zone_with_icon_tolerance(gap={gap})"
                    )
                    return True, False, mode

        # 2. Small-caps / space-collapsed title fallback (e.g. `AUTOMATICVIDEOGENERATION` or `PLOT MACHINES`)
        compact_zone = "".join(zone_tokens)
        c_idx = compact_zone.find(compact_exp)
        if c_idx >= 0:
            # Map back to approximate character span in `zone_low`
            acc = 0
            start_tok_i = 0
            end_tok_i = len(tok_matches) - 1
            for ti, tm in enumerate(tok_matches):
                tlen = len(tm.group(0))
                if acc <= c_idx < acc + tlen:
                    start_tok_i = ti
                if acc < c_idx + len(compact_exp) <= acc + tlen:
                    end_tok_i = ti
                    break
                acc += tlen
            char_s = tok_matches[start_tok_i].start()
            char_e = tok_matches[end_tok_i].end()
            prefix_ctx = zone_fold[max(0, char_s - 40) : char_s]
            if _CONFLICT_PREFIX_RE.search(prefix_ctx):
                return (
                    False,
                    True,
                    f"commentary_or_erratum_prefix:{prefix_ctx.strip()}",
                )
            suffix_ctx = zone_fold[char_e : min(len(zone_fold), char_e + 55)]
            if len(exp_tokens) <= 5 and _SUBTITLE_EXTENSION_RE.search(suffix_ctx):
                return (
                    False,
                    True,
                    f"longer_title_extension_detected:{suffix_ctx.strip()[:40]}",
                )
            return True, False, "compact_title_zone_match"

    return False, False, "title_missing_from_front_matter"


def _corroborate_pdf_authors(
    expected_authors: Sequence[str],
    pages: Sequence[PageSnapshot],
    expected_title: str,
) -> tuple[bool, list[str], str | None, str]:
    """Verify actual PDF byline authors without backfilling unverified metadata names."""
    front_text = "\n".join(p.normalized_page_text[:2400] for p in pages[:2])
    front_fold = _fold_ascii(front_text).lower()
    back_fold = (
        _fold_ascii("\n".join(p.normalized_page_text for p in pages[-2:])).lower()
        if len(pages) > 2
        else ""
    )
    combined_author_haystack = front_fold + "\n" + back_fold

    # Extract readable PDF byline excerpt around first matched author on page 1/2
    byline_excerpt: str | None = None
    if not expected_authors:
        return True, [], None, "no_expected_authors_in_metadata"

    verified_authors: list[str] = []
    first_author_matched = False

    for idx, auth in enumerate(expected_authors):
        parts = re.findall(r"[a-z]+", _fold_ascii(auth).lower())
        if not parts:
            continue
        surname = parts[-1]
        first = parts[0]
        given_initial = first[0] if len(parts) >= 2 and first else None

        candidate_surnames = [surname]
        if len(parts) >= 2 and len(first) > len(surname) and len(first) >= 3:
            candidate_surnames.append(first)

        matched_this = False
        for sname in candidate_surnames:
            if len(sname) < 2:
                continue
            pat = r"(?<![a-z])" + sname[0] + r"\s?" + re.escape(sname[1:])
            hits = list(re.finditer(pat, combined_author_haystack))
            if not hits:
                continue
            # For single-author papers or short common surnames (`li`, `yu`, `wu`), check given initial nearby
            if len(expected_authors) == 1 or len(sname) <= 2:
                if given_initial:
                    init_ok = any(
                        given_initial
                        in combined_author_haystack[
                            max(0, h.start() - 24) : min(
                                len(combined_author_haystack), h.end() + 18
                            )
                        ]
                        for h in hits
                    )
                    if not init_ok:
                        continue
            matched_this = True
            if byline_excerpt is None:
                fh = re.search(pat, front_fold)
                if fh:
                    s_pos = max(0, fh.start() - 20)
                    e_pos = min(len(front_text), fh.end() + 140)
                    byline_excerpt = re.sub(
                        r"\s+", " ", front_text[s_pos:e_pos]
                    ).strip()
            break

        if matched_this:
            verified_authors.append(auth)
            if idx == 0:
                first_author_matched = True

    total = len(expected_authors)
    ratio = len(verified_authors) / max(1, total)

    if total == 1:
        if len(verified_authors) == 1:
            return True, verified_authors, byline_excerpt, "single_author_verified(1/1)"
        return False, [], None, "single_author_missing_from_pdf"

    if (first_author_matched and (len(verified_authors) >= 2 or ratio >= 0.4)) or (
        ratio >= 0.5 and len(verified_authors) >= 2
    ):
        return (
            True,
            verified_authors,
            byline_excerpt,
            f"pdf_byline_verified({len(verified_authors)}/{total})",
        )

    # Check explicit consortium/team byline on page 1 when individual contributors are listed
    lead_tokens = re.findall(r"[a-z]+", _fold_ascii(expected_title).lower())
    if (
        lead_tokens
        and len(lead_tokens[0]) >= 3
        and re.search(r"\b(?:team|consortium)\b", front_fold[:800])
        and lead_tokens[0][:4] in front_fold[:800]
        and len(verified_authors) >= 1
    ):
        return (
            True,
            verified_authors,
            byline_excerpt or "Consortium/Team byline",
            f"consortium_byline_verified({len(verified_authors)}/{total})",
        )

    return (
        False,
        verified_authors,
        byline_excerpt,
        f"insufficient_pdf_author_overlap({len(verified_authors)}/{total})",
    )


def verify_document_identity(
    *,
    work: Work,
    pages: Sequence[PageSnapshot],
    source_url: str | None = None,
    raw_row: dict[str, Any] | None = None,
    requested_version_id: str | None = None,
    extracted_date_range: DateRange | None = None,
) -> IdentityVerificationResult:
    """Multi-signal document identity verification returning `confirmed | ambiguous | mismatch`.

    Evaluates 5 independent signals:
    1. Front-matter title-zone order-preserving match (rejecting colon-only prefixes, commentary
       prefixes, and extended titles).
    2. Actual PDF byline author corroboration.
    3. Embedded DOI / arXiv stable identifier match & conflict check.
    4. Publication / submission year consistency.
    5. Explicit document-type / requested-version conflict checks.
    """
    row = raw_row or {}
    signals: list[str] = []
    conflicts: list[str] = []

    if not pages:
        return IdentityVerificationResult(
            verdict="mismatch",
            conflict_signals=["empty_pdf_pages"],
            explanation="PDF yielded zero normalized pages.",
        )

    p1_raw = pages[0].raw_page or pages[0].normalized_page_text
    front_combined = "\n".join(p.normalized_page_text[:1800] for p in pages[:2])

    # Extract embedded arXiv ID & DOI from PDF front matter
    emb_arxiv_m = _ARXIV_BASE_ID_RE.search(p1_raw) or _ARXIV_BASE_ID_RE.search(
        front_combined
    )
    emb_arxiv_base = emb_arxiv_m.group(1) if emb_arxiv_m else None
    emb_arxiv_ver = (
        f"{emb_arxiv_m.group(1)}v{emb_arxiv_m.group(2)}"
        if (emb_arxiv_m and emb_arxiv_m.group(2))
        else emb_arxiv_base
    )

    emb_doi_m = _EMBEDDED_DOI_RE.search(front_combined)
    emb_doi = normalize_doi_string(emb_doi_m.group(1)) if emb_doi_m else None

    # Signal 5a: Reference-only / supplementary-only / retraction document guard
    if source_url and source_url.lower().endswith("_reference.pdf"):
        conflicts.append("reference_list_only_pdf_url")
    if (
        len(pages) <= 2
        and re.match(r"^\s*References\b", pages[0].normalized_page_text, re.IGNORECASE)
    ):
        conflicts.append("reference_list_only_document")

    # Signal 3: Stable identifier check (arXiv / DOI) & requested version check
    expected_doi = normalize_doi_string(
        row.get("doi") or work.source_ids.get("doi")
    )
    expected_arxiv_base: str | None = None
    for probe in (
        source_url or "",
        str(row.get("pdf_url") or ""),
        str(row.get("checked_url") or ""),
        expected_doi or "",
    ):
        am = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?", probe)
        if am:
            expected_arxiv_base = am.group(1)
            break

    if emb_arxiv_base and expected_arxiv_base:
        if emb_arxiv_base == expected_arxiv_base:
            signals.append(f"arxiv_id_match:{emb_arxiv_ver}")
        else:
            conflicts.append(
                f"arxiv_id_conflict:expected={expected_arxiv_base},pdf={emb_arxiv_base}"
            )

    if requested_version_id and requested_version_id.lower().startswith("arxiv:"):
        req_ver_m = re.search(r"(\d{4}\.\d{4,5})v(\d+)$", requested_version_id)
        if req_ver_m and emb_arxiv_m and emb_arxiv_m.group(2):
            if (
                req_ver_m.group(1) != emb_arxiv_m.group(1)
                or req_ver_m.group(2) != emb_arxiv_m.group(2)
            ):
                conflicts.append(
                    f"requested_arxiv_version_conflict:requested={requested_version_id},pdf=arXiv:{emb_arxiv_ver}"
                )

    if emb_doi and expected_doi and not expected_doi.startswith("10.48550/arxiv."):
        if emb_doi == expected_doi:
            signals.append(f"doi_match:{emb_doi}")
        elif not emb_doi.startswith("10.48550/arxiv."):
            conflicts.append(f"doi_conflict:expected={expected_doi},pdf={emb_doi}")

    # Signal 1: Front-matter title-zone order-preserving match
    first_surname: str | None = None
    if work.authors:
        ap = re.findall(r"[a-z]+", _fold_ascii(work.authors[0]).lower())
        if ap:
            first_surname = ap[-1]

    title_zones = _extract_front_title_zones(pages)
    title_ok, title_conflict, title_note = _match_title_in_front_zones(
        work.title, title_zones, first_surname
    )
    if title_ok:
        signals.append(f"title_match:{title_note}")
    if title_conflict:
        conflicts.append(f"title_conflict:{title_note}")

    # Signal 2: Actual PDF byline author corroboration
    authors_ok, verified_authors, byline_excerpt, author_note = (
        _corroborate_pdf_authors(work.authors, pages, work.title)
    )
    if authors_ok:
        signals.append(f"author_match:{author_note}")
    elif work.authors:
        conflicts.append(f"author_conflict:{author_note}")

    # Signal 4: Publication / submission year consistency
    extracted_year: int | None = None
    if extracted_date_range and extracted_date_range.date_from:
        ym = re.match(r"^(\d{4})", extracted_date_range.date_from)
        if ym:
            extracted_year = int(ym.group(1))
    if work.year is not None and extracted_year is not None:
        year_diff = abs(extracted_year - work.year)
        if year_diff <= 2:
            signals.append(f"year_consistent:{extracted_year}~{work.year}")
        elif extracted_year < work.year and (work.year - extracted_year) <= 4:
            # Legitimate preprint-to-journal publication lag (e.g. 2009 journal vs 2011 HAL deposit)
            signals.append(f"year_preprint_lag:{extracted_year}->{work.year}")
        elif extracted_year > work.year and (extracted_year - work.year) <= 3 and "hal.science" in (source_url or ""):
            signals.append(f"year_repository_deposit:{work.year}->{extracted_year}")
        else:
            conflicts.append(
                f"year_gap_conflict:expected={work.year},pdf={extracted_year}"
            )

    # Tri-state adjudication (`confirmed` | `ambiguous` | `mismatch`)
    hard_id_conflict = any(
        c.startswith(
            (
                "arxiv_id_conflict:",
                "requested_arxiv_version_conflict:",
                "doi_conflict:",
                "title_conflict:",
                "reference_list_only_",
            )
        )
        for c in conflicts
    )
    if hard_id_conflict or not title_ok:
        return IdentityVerificationResult(
            verdict="mismatch",
            matched_title=None,
            verified_byline_authors=verified_authors,
            pdf_byline_excerpt=byline_excerpt,
            embedded_arxiv_id=emb_arxiv_ver,
            embedded_doi=emb_doi,
            extracted_year=extracted_year,
            signals_matched=signals,
            conflict_signals=conflicts or [title_note],
            explanation=f"Identity mismatch: title_ok={title_ok} ({title_note}); conflicts={conflicts}",
        )

    if not authors_ok:
        # Same title but zero / insufficient author overlap -> mismatch when 0 authors match, else ambiguous
        verdict: IdentityVerdict = (
            "mismatch" if len(verified_authors) == 0 else "ambiguous"
        )
        return IdentityVerificationResult(
            verdict=verdict,
            matched_title=work.title if verdict == "ambiguous" else None,
            verified_byline_authors=verified_authors,
            pdf_byline_excerpt=byline_excerpt,
            embedded_arxiv_id=emb_arxiv_ver,
            embedded_doi=emb_doi,
            extracted_year=extracted_year,
            signals_matched=signals,
            conflict_signals=conflicts,
            explanation=f"Title matched but PDF author check failed ({author_note}).",
        )

    if any(c.startswith("year_gap_conflict:") for c in conflicts):
        return IdentityVerificationResult(
            verdict="ambiguous",
            matched_title=work.title,
            verified_byline_authors=verified_authors,
            pdf_byline_excerpt=byline_excerpt,
            embedded_arxiv_id=emb_arxiv_ver,
            embedded_doi=emb_doi,
            extracted_year=extracted_year,
            signals_matched=signals,
            conflict_signals=conflicts,
            explanation=f"Title and authors matched, but large year discrepancy requires manual check: {conflicts}",
        )

    return IdentityVerificationResult(
        verdict="confirmed",
        matched_title=work.title,
        verified_byline_authors=verified_authors,
        pdf_byline_excerpt=byline_excerpt,
        embedded_arxiv_id=emb_arxiv_ver,
        embedded_doi=emb_doi,
        extracted_year=extracted_year,
        signals_matched=signals,
        conflict_signals=[],
        explanation=f"Multi-signal identity confirmed ({', '.join(signals)}).",
    )


# ---------------------------------------------------------------------------
# 4. Controlled Network Executor (Offline-Blocked, Hop-by-Hop Redirect Checked)
# ---------------------------------------------------------------------------


def _ensure_network_permitted(allow_network: bool) -> None:
    if not allow_network or os.environ.get("AGENT_OFFLINE_ONLY") == "1":
        raise AssertionError(
            "Network access is strictly prohibited when allow_network=False or AGENT_OFFLINE_ONLY=1"
        )


def download_authorized_pdf(
    url: str,
    *,
    allow_network: bool,
    cache_dir: Path = CACHE,
    session_get: Callable[..., Any] | None = None,
) -> tuple[Path | None, AcquisitionAttemptLog]:
    """Download an open-access PDF with hop-by-hop redirect host checking, size limit, and `%PDF-` check."""
    norm_url = resolve_authorized_open_pdf_url(url)
    if not norm_url:
        return None, AcquisitionAttemptLog(
            stage="download",
            url=url,
            outcome="unsupported_source",
            detail="URL host or scheme outside authorized open-access scope",
        )

    if not allow_network or os.environ.get("AGENT_OFFLINE_ONLY") == "1":
        return None, AcquisitionAttemptLog(
            stage="download",
            url=norm_url,
            outcome="not_cached",
            detail="Offline mode active; network download skipped",
        )

    _ensure_network_permitted(allow_network)
    getter = session_get or requests.get

    for attempt in (1, 2):
        if attempt > 1:
            time.sleep(1.2)
        curr_url = norm_url
        chain: list[str] = [curr_url]
        try:
            t0 = time.monotonic()
            resp = None
            for _hop in range(MAX_REDIRECT_HOPS + 1):
                resp = getter(
                    curr_url,
                    timeout=(10, 30),
                    allow_redirects=False,
                    stream=True,
                    headers={"User-Agent": "SJTU-NLP-ScholarCitationAgent/1.0"},
                )
                if resp.status_code in {301, 302, 303, 307, 308}:
                    loc = resp.headers.get("Location")
                    resp.close()
                    if not loc:
                        return None, AcquisitionAttemptLog(
                            stage="download",
                            url=norm_url,
                            outcome="download_failed",
                            detail="Redirect missing Location header",
                            http_status=resp.status_code,
                            redirect_chain=chain,
                        )
                    next_url = urljoin(curr_url, loc)
                    chain.append(next_url)
                    next_parts = urlsplit(next_url)
                    if (
                        next_parts.scheme not in {"https", "http"}
                        or next_parts.netloc.lower() not in AUTHORIZED_OPEN_PDF_HOSTS
                    ):
                        return None, AcquisitionAttemptLog(
                            stage="download",
                            url=norm_url,
                            outcome="redirect_out_of_scope",
                            detail=f"Redirect escaped authorized hosts to {next_parts.netloc}",
                            http_status=resp.status_code,
                            redirect_chain=chain,
                        )
                    curr_url = next_url
                    continue
                break
            else:
                return None, AcquisitionAttemptLog(
                    stage="download",
                    url=norm_url,
                    outcome="download_failed",
                    detail="Exceeded maximum redirect hops",
                    redirect_chain=chain,
                )

            assert resp is not None
            try:
                if resp.status_code in {429, 500, 502, 503, 504}:
                    if attempt == 1:
                        continue
                    return None, AcquisitionAttemptLog(
                        stage="download",
                        url=norm_url,
                        outcome="download_failed",
                        detail=f"Transient HTTP {resp.status_code}",
                        http_status=resp.status_code,
                        redirect_chain=chain,
                    )
                if resp.status_code != 200:
                    return None, AcquisitionAttemptLog(
                        stage="download",
                        url=norm_url,
                        outcome="download_failed",
                        detail=f"HTTP {resp.status_code}",
                        http_status=resp.status_code,
                        redirect_chain=chain,
                    )

                ctype = (resp.headers.get("Content-Type") or "").lower()
                buf = bytearray()
                timed_out = False
                too_large = False
                for chunk in resp.iter_content(65536):
                    if time.monotonic() - t0 > 45.0:
                        timed_out = True
                        break
                    buf.extend(chunk)
                    if len(buf) > MAX_PDF_BYTES:
                        too_large = True
                        break
            finally:
                resp.close()

            if too_large:
                return None, AcquisitionAttemptLog(
                    stage="download",
                    url=norm_url,
                    outcome="payload_too_large",
                    detail=f"Exceeded {MAX_PDF_BYTES} bytes",
                    http_status=200,
                    redirect_chain=chain,
                )
            raw_bytes = bytes(buf)
            if timed_out or not raw_bytes.startswith(b"%PDF-"):
                if attempt == 1 and timed_out:
                    continue
                return None, AcquisitionAttemptLog(
                    stage="download",
                    url=norm_url,
                    outcome="invalid_pdf_response",
                    detail=f"timed_out={timed_out}, content_type={ctype!r}, magic={raw_bytes[:12]!r}",
                    http_status=200,
                    redirect_chain=chain,
                )

            content_sha = hashlib.sha256(raw_bytes).hexdigest()
            cache_dir.mkdir(parents=True, exist_ok=True)
            url_key = hashlib.sha256(norm_url.encode("utf-8")).hexdigest()
            dest = cache_dir / f"{url_key}.pdf"
            dest.write_bytes(raw_bytes)
            return dest, AcquisitionAttemptLog(
                stage="download",
                url=norm_url,
                local_path=dest.name,
                outcome="ok",
                detail=f"Downloaded {len(raw_bytes)} bytes",
                http_status=200,
                redirect_chain=chain,
                content_sha256=content_sha,
            )
        except requests.RequestException as exc:
            if attempt == 1:
                continue
            return None, AcquisitionAttemptLog(
                stage="download",
                url=norm_url,
                outcome="download_failed",
                detail=f"{type(exc).__name__}: {exc}",
                redirect_chain=chain,
            )
    return None, AcquisitionAttemptLog(
        stage="download",
        url=norm_url,
        outcome="download_failed",
        detail="Exhausted download attempts",
    )


def query_open_version_candidates_online(
    work: Work,
    *,
    raw_row: dict[str, Any] | None = None,
    allow_network: bool,
    store: StudyStore | None = None,
    study_id: str | None = None,
    session_get: Callable[..., Any] | None = None,
) -> tuple[list[CandidateMaterialSource], list[AcquisitionAttemptLog], int]:
    """Controlled Stage 4 & 5 open-version / preprint lookup within `max_external_queries` budget.

    Strictly returns `([], [], 0)` when `allow_network=False`.
    """
    if not allow_network or os.environ.get("AGENT_OFFLINE_ONLY") == "1":
        return [], [], 0

    _ensure_network_permitted(allow_network)
    getter = session_get or requests.get
    row = raw_row or {}
    doi = normalize_doi_string(row.get("doi") or work.source_ids.get("doi"))
    discovered: list[CandidateMaterialSource] = []
    logs: list[AcquisitionAttemptLog] = []
    queries_spent = 0
    seen_urls: set[str] = set()

    # 1. OpenAlex work locations query (`best_oa_location` + `locations`)
    if work.work_id.startswith("W"):
        if store is not None and study_id is not None:
            if not store.record_fulltext_or_external_usage(
                study_id, external_query_delta=1
            ):
                logs.append(
                    AcquisitionAttemptLog(
                        stage="controlled_open_query",
                        outcome="outside_budget",
                        detail="max_external_queries exhausted before OpenAlex location lookup",
                    )
                )
                return discovered, logs, queries_spent
        queries_spent += 1
        oa_url = f"https://api.openalex.org/works/{work.work_id}"
        params: dict[str, str] = {}
        oa_key = os.environ.get("OPENALEX_API_KEY", "").strip()
        if oa_key:
            params["api_key"] = oa_key
        try:
            resp = getter(
                oa_url,
                params=params or None,
                timeout=12,
                headers={"User-Agent": "SJTU-NLP-ScholarCitationAgent/1.0"},
            )
            if resp.status_code == 200:
                payload = resp.json()
                locs = []
                if payload.get("best_oa_location"):
                    locs.append(payload["best_oa_location"])
                if payload.get("primary_location"):
                    locs.append(payload["primary_location"])
                locs.extend(payload.get("locations") or [])
                for loc in locs:
                    for key in ("pdf_url", "landing_page_url"):
                        cand_u = resolve_authorized_open_pdf_url(loc.get(key))
                        if cand_u and cand_u not in seen_urls:
                            seen_urls.add(cand_u)
                            stg = _infer_stage_from_url(cand_u)
                            discovered.append(
                                CandidateMaterialSource(
                                    stage=(
                                        "public_preprint_fallback"
                                        if stg == "preprint"
                                        else "controlled_open_query"
                                    ),
                                    url=cand_u,
                                    expected_stage=stg,
                                    provenance_note=f"openalex_locations:{work.work_id}",
                                )
                            )
                ids_obj = payload.get("ids") or {}
                oa_doi = normalize_doi_string(ids_obj.get("doi") or payload.get("doi"))
                for m_url, m_stage, m_note in map_doi_to_authorized_open_urls(oa_doi):
                    if m_url not in seen_urls:
                        seen_urls.add(m_url)
                        discovered.append(
                            CandidateMaterialSource(
                                stage=(
                                    "public_preprint_fallback"
                                    if m_stage == "preprint"
                                    else "controlled_open_query"
                                ),
                                url=m_url,
                                expected_stage=m_stage,
                                provenance_note=f"openalex_{m_note}",
                            )
                        )
                logs.append(
                    AcquisitionAttemptLog(
                        stage="controlled_open_query",
                        url=oa_url,
                        outcome="ok",
                        detail=f"Found {len(discovered)} authorized open candidate(s)",
                        http_status=200,
                    )
                )
            else:
                logs.append(
                    AcquisitionAttemptLog(
                        stage="controlled_open_query",
                        url=oa_url,
                        outcome="query_failed",
                        detail=f"HTTP {resp.status_code}",
                        http_status=resp.status_code,
                    )
                )
        except Exception as exc:
            logs.append(
                AcquisitionAttemptLog(
                    stage="controlled_open_query",
                    url=oa_url,
                    outcome="query_failed",
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )

    # 2. Semantic Scholar DOI -> `openAccessPdf` / `externalIds.ArXiv` fallback if still empty
    if not discovered and doi:
        if store is not None and study_id is not None:
            if not store.record_fulltext_or_external_usage(
                study_id, external_query_delta=1
            ):
                logs.append(
                    AcquisitionAttemptLog(
                        stage="public_preprint_fallback",
                        outcome="outside_budget",
                        detail="max_external_queries exhausted before S2 preprint lookup",
                    )
                )
                return discovered, logs, queries_spent
        queries_spent += 1
        s2_url = (
            f"https://api.semanticscholar.org/graph/v1/paper/DOI:{quote(doi, safe='')}"
            "?fields=title,year,openAccessPdf,externalIds"
        )
        headers = {"User-Agent": "SJTU-NLP-ScholarCitationAgent/1.0"}
        s2_key = os.environ.get("S2_API_KEY", "").strip()
        if s2_key:
            headers["x-api-key"] = s2_key
        try:
            resp = getter(s2_url, timeout=12, headers=headers)
            if resp.status_code == 200:
                payload = resp.json()
                oa_pdf = (payload.get("openAccessPdf") or {}).get("url")
                norm_oa = resolve_authorized_open_pdf_url(oa_pdf)
                if norm_oa and norm_oa not in seen_urls:
                    seen_urls.add(norm_oa)
                    stg = _infer_stage_from_url(norm_oa)
                    discovered.append(
                        CandidateMaterialSource(
                            stage=(
                                "public_preprint_fallback"
                                if stg == "preprint"
                                else "controlled_open_query"
                            ),
                            url=norm_oa,
                            expected_stage=stg,
                            provenance_note=f"s2_openAccessPdf:{doi}",
                        )
                    )
                ext_ids = payload.get("externalIds") or {}
                arxiv_id = ext_ids.get("ArXiv")
                if isinstance(arxiv_id, str) and re.fullmatch(
                    r"\d{4}\.\d{4,5}(?:v\d+)?", arxiv_id.strip()
                ):
                    arx_u = f"https://arxiv.org/pdf/{arxiv_id.strip()}.pdf"
                    if arx_u not in seen_urls:
                        seen_urls.add(arx_u)
                        discovered.append(
                            CandidateMaterialSource(
                                stage="public_preprint_fallback",
                                url=arx_u,
                                expected_stage="preprint",
                                provenance_note=f"s2_externalIds_arxiv:{arxiv_id.strip()}",
                            )
                        )
                logs.append(
                    AcquisitionAttemptLog(
                        stage="public_preprint_fallback",
                        url=s2_url,
                        outcome="ok",
                        detail=f"Total open candidates={len(discovered)}",
                        http_status=200,
                    )
                )
            else:
                logs.append(
                    AcquisitionAttemptLog(
                        stage="public_preprint_fallback",
                        url=s2_url,
                        outcome="query_failed",
                        detail=f"HTTP {resp.status_code}",
                        http_status=resp.status_code,
                    )
                )
        except Exception as exc:
            logs.append(
                AcquisitionAttemptLog(
                    stage="public_preprint_fallback",
                    url=s2_url,
                    outcome="query_failed",
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )

    return discovered, logs, queries_spent


# ---------------------------------------------------------------------------
# 5. Strict Ingestion & Unified Work Material Registration Pipeline
# ---------------------------------------------------------------------------


def ingest_pdf_with_strict_identity(
    pdf_path: Path | str,
    *,
    work: Work,
    source_url: str | None = None,
    url_cache_key: str | None = None,
    source_run_id: str = "unified_acquisition",
    source_kind: Literal[
        "backend_run",
        "shared_snapshot",
        "authorized_open",
        "local_import",
    ] = "authorized_open",
    candidate_stage_hint: Literal["published", "preprint", "unknown"] = "unknown",
    requested_version_id: str | None = None,
    raw_row: dict[str, Any] | None = None,
    excluded_markers: Sequence[ExcludedMarker] = (),
) -> tuple[WorkVersion, DocumentSnapshot, ParsedDocumentIndex | None, IdentityVerificationResult]:
    """Execute the strict T2.3 single-document pipeline without post-indexing `version_id` mutation.

    Order:
    1. Read file bytes & compute actual byte `content_sha256` (never URL cache key!).
    2. Whole-document `norm-v2` normalization (`normalize_document_pages`).
    3. Extract actual PDF version, label, publication stage, and `DateRange`.
    4. Multi-signal identity verification (`confirmed` | `ambiguous` | `mismatch`).
    5. Freeze `WorkVersion` (with non-null `snapshot_ref`) & `DocumentSnapshot`.
    6. Build `ParsedDocumentIndex` ONCE with frozen `version_id` (only when `confirmed`).
    """
    path = Path(pdf_path)
    _raw_bytes, content_sha256, raw_pages = extract_raw_pages_from_pdf(path)
    if not raw_pages or not any(p.strip() for p in raw_pages):
        raise ValueError("no_text")

    if url_cache_key and url_cache_key == content_sha256:
        raise ValueError("url_cache_key must never equal file content_sha256")

    norm_doc: NormalizedDocumentPages = normalize_document_pages(
        raw_pages, normalizer_version=NORMALIZER_VERSION
    )

    frozen_vid, frozen_vlabel, extracted_stage, date_range = (
        extract_version_and_date_from_pages(
            norm_doc.pages,
            work_id=work.work_id,
            source_url=source_url,
            fallback_year=work.year,
        )
    )
    if requested_version_id and frozen_vid.startswith("ver:"):
        frozen_vid = requested_version_id

    eff_stage: Literal["published", "preprint", "unknown"] = (
        extracted_stage
        if extracted_stage != "unknown"
        else (
            candidate_stage_hint
            if candidate_stage_hint != "unknown"
            else ("published" if work.role == "target" else "unknown")
        )
    )

    id_res = verify_document_identity(
        work=work,
        pages=norm_doc.pages,
        source_url=source_url,
        raw_row=raw_row,
        requested_version_id=requested_version_id,
        extracted_date_range=date_range,
    )

    if id_res.verdict == "confirmed":
        id_status: Literal[
            "confirmed",
            "upstream_title_checked",
            "seed_only",
            "title_mismatch",
            "unverified",
            "conflict",
        ] = "confirmed"
    elif id_res.verdict == "ambiguous":
        id_status = "unverified"
    else:
        id_status = (
            "conflict"
            if any(
                c.startswith(("arxiv_id_conflict:", "doi_conflict:", "author_conflict:"))
                for c in id_res.conflict_signals
            )
            else "title_mismatch"
        )

    snapshot_doc_id = f"snap:{work.work_id}:{frozen_vid}"
    now_iso = datetime.now(timezone.utc).isoformat()

    snapshot = DocumentSnapshot(
        snapshot_doc_id=snapshot_doc_id,
        source_run_id=source_run_id,
        source_kind=source_kind,
        provider_work_id=work.work_id,
        source_url=source_url,
        retrieved_at=now_iso,
        version_id=frozen_vid,
        version_label=frozen_vlabel,
        date_from=date_range.date_from,
        date_to=date_range.date_to,
        date_basis=date_range.date_basis,
        access=AccessRecord(
            status="ok",
            source_url=source_url,
            checked_url=source_url if id_res.verdict == "confirmed" else None,
            local_path=path.name,
            note=id_res.explanation if id_res.verdict != "confirmed" else None,
        ),
        identity=DocumentIdentityRecord(
            status=id_status,
            verification_verdict=id_res.verdict,
            matched_title=id_res.matched_title,
            byline_authors=list(id_res.verified_byline_authors),
            pdf_byline_excerpt=id_res.pdf_byline_excerpt,
            signals_matched=list(id_res.signals_matched),
            conflict_signals=list(id_res.conflict_signals),
            note=id_res.explanation,
        ),
        parse=ParseRecord(
            status="ok",
            readable_fulltext=True,
            normalizer_version=norm_doc.normalizer_version,
            page_count=len(norm_doc.pages),
        ),
        content_sha256=content_sha256,
        url_cache_key=url_cache_key,
        hash_producer="self_verified",
        hash_independently_verified=True,
        parser="pypdf",
        parser_version=pypdf.__version__,
        text_sha256=norm_doc.text_sha256,
        pages_ref=f"snapshot:{snapshot_doc_id}",
        pages=norm_doc.pages,
        excluded_markers=list(excluded_markers),
    )

    frozen_version = WorkVersion(
        version_id=frozen_vid,
        work_id=work.work_id,
        version_label=frozen_vlabel,
        date_range=date_range,
        publication_stage=eff_stage,
        source_url=source_url,
        snapshot_ref=snapshot_doc_id,
    )

    if id_res.verdict != "confirmed":
        return frozen_version, snapshot, None, id_res

    # Build final structural index ONCE using the already-frozen `version_id`!
    doc_index = index_normalized_document(
        norm_doc,
        version_id=frozen_vid,
        work_id=work.work_id,
        content_sha256=content_sha256,
        source_url=source_url,
        excluded_markers=excluded_markers,
    )
    assert doc_index.version_id == frozen_version.version_id
    return frozen_version, snapshot, doc_index, id_res


def _persist_snapshot_and_audit(
    store: StudyStore | None,
    study_id: str | None,
    *,
    version: WorkVersion | None,
    snapshot: DocumentSnapshot,
    attempts: Sequence[AcquisitionAttemptLog],
) -> None:
    if store is None or study_id is None:
        return
    # Persist lightweight verifiable snapshot metadata (without duplicating multi-MB raw page strings)
    snap_meta = snapshot.model_dump(mode="json", exclude={"pages", "blocks"})
    snap_meta["page_sha256_list"] = [p.text_sha256 for p in snapshot.pages]
    snap_meta["acquisition_attempts"] = [a.model_dump(mode="json") for a in attempts]
    store.upsert_record(
        study_id,
        "document_snapshot",
        snapshot.snapshot_doc_id,
        snap_meta,
    )
    if version is not None:
        store.upsert_record(
            study_id,
            "version",
            version.version_id,
            version.model_dump(mode="json"),
        )


def acquire_and_register_work_material(
    work: Work,
    *,
    raw_row: dict[str, Any] | None = None,
    allow_network: bool = False,
    enable_open_version_discovery: bool = True,
    store: StudyStore | None = None,
    study_id: str | None = None,
    cache_dir: Path = CACHE,
    sha_cache_index: dict[str, Path] | None = None,
    shared_excerpts: Sequence[SharedExcerptHint] = (),
    excluded_markers: Sequence[ExcludedMarker] = (),
    requested_version_id: str | None = None,
    source_run_id: str = "unified_acquisition",
    session_get: Callable[..., Any] | None = None,
) -> MaterialAcquisitionResult:
    """Unified acquisition, multi-signal identity verification, and registration for target & citing works."""
    row = raw_row or {}
    candidates, had_unsupported_url = generate_candidate_sources(
        work,
        raw_row=row,
        cache_dir=cache_dir,
        sha_cache_index=sha_cache_index,
    )
    attempts: list[AcquisitionAttemptLog] = []
    fetches_used = 0
    queries_used = 0

    last_conflict_snapshot: DocumentSnapshot | None = None
    last_conflict_version: WorkVersion | None = None
    last_conflict_id: IdentityVerificationResult | None = None
    last_failure_status: str | None = None

    def _try_candidates(cand_list: Sequence[CandidateMaterialSource]) -> MaterialAcquisitionResult | None:
        nonlocal fetches_used, last_conflict_snapshot, last_conflict_version, last_conflict_id, last_failure_status
        for cand in cand_list:
            pdf_file: Path | None = None
            resolved_u = cand.url
            if cand.stage == "local_cache" and cand.local_path:
                p = Path(cand.local_path)
                if p.is_file():
                    pdf_file = p
                    attempts.append(
                        AcquisitionAttemptLog(
                            stage=cand.stage,
                            url=cand.url,
                            local_path=p.name,
                            outcome="cache_hit",
                            detail=cand.provenance_note,
                        )
                    )
            elif cand.url:
                # Re-check cache in case an earlier candidate or concurrent step already wrote it
                ukey = hashlib.sha256(cand.url.encode("utf-8")).hexdigest()
                cached_p = cache_dir / f"{ukey}.pdf"
                if cached_p.is_file() and cached_p.read_bytes()[:5] == b"%PDF-":
                    pdf_file = cached_p
                    attempts.append(
                        AcquisitionAttemptLog(
                            stage=cand.stage,
                            url=cand.url,
                            local_path=cached_p.name,
                            outcome="cache_hit",
                            detail=cand.provenance_note,
                        )
                    )
                elif not allow_network or os.environ.get("AGENT_OFFLINE_ONLY") == "1":
                    last_failure_status = last_failure_status or "not_cached"
                    attempts.append(
                        AcquisitionAttemptLog(
                            stage=cand.stage,
                            url=cand.url,
                            outcome="not_cached",
                            detail="Offline mode; candidate URL not in local cache",
                        )
                    )
                    continue
                else:
                    if store is not None and study_id is not None:
                        if not store.record_fulltext_or_external_usage(
                            study_id, fulltext_delta=1
                        ):
                            last_failure_status = "outside_budget"
                            attempts.append(
                                AcquisitionAttemptLog(
                                    stage=cand.stage,
                                    url=cand.url,
                                    outcome="outside_budget",
                                    detail="max_fulltext_fetches exhausted",
                                )
                            )
                            break
                    fetches_used += 1
                    pdf_file, dl_log = download_authorized_pdf(
                        cand.url,
                        allow_network=allow_network,
                        cache_dir=cache_dir,
                        session_get=session_get,
                    )
                    dl_log.stage = cand.stage
                    attempts.append(dl_log)
                    if pdf_file is None:
                        if dl_log.outcome == "redirect_out_of_scope":
                            last_failure_status = "unsupported_source"
                        else:
                            last_failure_status = "download_failed"
                        continue

            if pdf_file is None:
                continue

            url_key = (
                hashlib.sha256(resolved_u.encode("utf-8")).hexdigest()
                if resolved_u
                else None
            )
            try:
                ver, snap, doc_idx, id_res = ingest_pdf_with_strict_identity(
                    pdf_file,
                    work=work,
                    source_url=resolved_u,
                    url_cache_key=url_key,
                    source_run_id=source_run_id,
                    source_kind="authorized_open",
                    candidate_stage_hint=cand.expected_stage,
                    requested_version_id=requested_version_id,
                    raw_row=row,
                    excluded_markers=excluded_markers,
                )
            except Exception as exc:
                last_failure_status = "parse_failed"
                attempts.append(
                    AcquisitionAttemptLog(
                        stage=cand.stage,
                        url=resolved_u,
                        local_path=pdf_file.name,
                        outcome="parse_failed",
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue

            if id_res.verdict == "confirmed" and doc_idx is not None:
                _persist_snapshot_and_audit(
                    store,
                    study_id,
                    version=ver,
                    snapshot=snap,
                    attempts=attempts,
                )
                if store is not None and study_id is not None:
                    store.append_event_and_edge_state(
                        study_id,
                        source="rule",
                        action="acquire_work_material",
                        reason=(
                            f"Verified {work.role} {work.work_id} ({ver.version_id}, stage={ver.publication_stage}): "
                            f"{id_res.explanation}"
                        ),
                        result_ids=[ver.version_id, snap.snapshot_doc_id],
                        cost={
                            "fulltext_fetches": fetches_used,
                            "external_queries": queries_used,
                        },
                    )
                return MaterialAcquisitionResult(
                    work_id=work.work_id,
                    role=work.role,
                    access_status="ok",
                    stop_reason=None,
                    resolved_url=resolved_u,
                    local_pdf_path=str(pdf_file),
                    version=ver,
                    snapshot=snap,
                    doc_index=doc_idx,
                    identity_result=id_res,
                    candidates_generated=list(candidates),
                    attempts=attempts,
                    fulltext_fetches_used=fetches_used,
                    external_queries_used=queries_used,
                )

            # Identity was `ambiguous` or `mismatch`: record audit trail and try next candidate if any!
            last_conflict_snapshot = snap
            last_conflict_version = ver
            last_conflict_id = id_res
            attempts.append(
                AcquisitionAttemptLog(
                    stage=cand.stage,
                    url=resolved_u,
                    local_path=pdf_file.name,
                    outcome=f"identity_{id_res.verdict}",
                    detail=id_res.explanation,
                    content_sha256=snap.content_sha256,
                )
            )
        return None

    # Pass 1: Local cache + trusted open URLs + deterministic DOI mappings
    hit = _try_candidates(candidates)
    if hit is not None:
        return hit

    # Pass 2: Controlled online open-version / preprint fallback (only when online & enabled)
    if (
        allow_network
        and enable_open_version_discovery
        and os.environ.get("AGENT_OFFLINE_ONLY") != "1"
        and last_failure_status != "outside_budget"
    ):
        extra_cands, q_logs, q_spent = query_open_version_candidates_online(
            work,
            raw_row=row,
            allow_network=allow_network,
            store=store,
            study_id=study_id,
            session_get=session_get,
        )
        queries_used += q_spent
        attempts.extend(q_logs)
        existing_urls = {c.url for c in candidates if c.url}
        novel_cands = [c for c in extra_cands if c.url and c.url not in existing_urls]
        candidates.extend(novel_cands)
        if novel_cands:
            hit2 = _try_candidates(novel_cands)
            if hit2 is not None:
                return hit2

    # Unresolved or identity-rejected fallback: freeze honest non-substantive snapshot & version!
    if last_conflict_snapshot is not None and last_conflict_id is not None:
        stop_why = f"identity_{last_conflict_id.verdict}:{','.join(last_conflict_id.conflict_signals) or 'unverified'}"
        # Mark access_status so downstream edges never enter substantive claim extraction
        eff_access = "parse_failed"
        _persist_snapshot_and_audit(
            store,
            study_id,
            version=last_conflict_version,
            snapshot=last_conflict_snapshot,
            attempts=attempts,
        )
        return MaterialAcquisitionResult(
            work_id=work.work_id,
            role=work.role,
            access_status=eff_access,
            stop_reason=stop_why,
            resolved_url=last_conflict_snapshot.source_url,
            local_pdf_path=last_conflict_snapshot.access.local_path,
            version=last_conflict_version,
            snapshot=last_conflict_snapshot,
            doc_index=None,
            identity_result=last_conflict_id,
            candidates_generated=candidates,
            attempts=attempts,
            fulltext_fetches_used=fetches_used,
            external_queries_used=queries_used,
        )

    # Determine exact missing-material `AccessStatus`
    raw_up_status = row.get("status")
    if shared_excerpts:
        final_access: AccessStatus = "excerpt_only"
    elif last_failure_status in {
        "outside_budget",
        "download_failed",
        "not_cached",
        "unsupported_source",
    }:
        final_access = last_failure_status  # type: ignore[assignment]
    elif had_unsupported_url or raw_up_status == "unsupported_source":
        final_access = "unsupported_source"
    elif not candidates:
        final_access = "no_link"
    else:
        final_access = "not_cached"

    fallback_url = (
        candidates[0].url
        if candidates and candidates[0].url
        else (row.get("checked_url") or row.get("pdf_url"))
    )
    fb_vid, fb_vlabel, fb_stage, fb_drange = extract_version_and_date_from_pages(
        None,
        work_id=work.work_id,
        source_url=fallback_url,
        fallback_year=work.year,
    )
    snap_id = f"snap:{work.work_id}:{fb_vid}"
    unres_snap = DocumentSnapshot(
        snapshot_doc_id=snap_id,
        source_run_id=source_run_id,
        source_kind="shared_snapshot" if shared_excerpts else "authorized_open",
        provider_work_id=work.work_id,
        source_url=fallback_url or row.get("source"),
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        version_id=fb_vid,
        version_label=fb_vlabel,
        date_from=fb_drange.date_from,
        date_to=fb_drange.date_to,
        date_basis=fb_drange.date_basis,
        access=AccessRecord(
            status=final_access,
            source_url=row.get("pdf_url"),
            checked_url=row.get("checked_url"),
            note=f"Unresolved after {len(attempts)} attempt(s)",
        ),
        identity=DocumentIdentityRecord(
            status="unverified",
            verification_verdict="unverified",
        ),
        parse=ParseRecord(
            status="excerpt_only" if shared_excerpts else "not_attempted",
            readable_fulltext=False,
        ),
        shared_excerpts=list(shared_excerpts),
        excluded_markers=list(excluded_markers),
    )
    unres_ver = WorkVersion(
        version_id=fb_vid,
        work_id=work.work_id,
        version_label=fb_vlabel,
        date_range=fb_drange,
        publication_stage=fb_stage,
        source_url=fallback_url,
        snapshot_ref=snap_id,
    )
    _persist_snapshot_and_audit(
        store,
        study_id,
        version=unres_ver,
        snapshot=unres_snap,
        attempts=attempts,
    )
    return MaterialAcquisitionResult(
        work_id=work.work_id,
        role=work.role,
        access_status=final_access,
        stop_reason=f"awaiting_verified_fulltext:{final_access}",
        resolved_url=fallback_url,
        local_pdf_path=None,
        version=unres_ver,
        snapshot=unres_snap,
        doc_index=None,
        identity_result=None,
        candidates_generated=candidates,
        attempts=attempts,
        fulltext_fetches_used=fetches_used,
        external_queries_used=queries_used,
    )
