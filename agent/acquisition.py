"""Unified material acquisition, RapidFuzz 5-signal identity verification, and PDF parsing (`agent/acquisition.py`).

Immutable pipeline order:
1. Generate ordered candidates (local cache -> trusted open URL -> deterministic DOI mapping
   -> optional budget-controlled OpenAlex / S2 open-version lookup).
2. Download or read cached PDF bytes strictly from authorized open hosts.
3. Parse dual representation (`pymupdf4llm` clean Markdown + frozen `norm-v2` audit pages)
   via `agent.parser.parse_pdf_document` and extract version/date via `extract_version_and_date`.
4. Verify PDF identity (`confirmed | ambiguous | mismatch`) using 5 orthogonal signals:
   title similarity (`RapidFuzz`), author surname overlap, embedded arXiv ID, embedded DOI,
   and publication year.
5. Freeze `WorkVersion` + `DocumentSnapshot` (never mixing `url_cache_key` with `content_sha256`).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
from typing import Any, Callable, Literal, Sequence

from pydantic import ConfigDict, Field
import pypdf
from rapidfuzz import fuzz

from backend.storage import CACHE

from .audit_norm import NORMALIZER_VERSION
from .contracts import (
    AccessRecord,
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
from .grounding import fold_ascii
from .http_clients import (
    download_authorized_open_pdf,
    fetch_arxiv_open_pdf_by_title,
    fetch_openalex_work_locations,
    fetch_openreview_open_pdf_by_title,
    fetch_s2_open_pdf_by_doi,
    fetch_unpaywall_open_pdf_by_doi,
    fetch_bibliographic_open_urls,
    infer_stage_from_url,
    is_offline_enforced,
    map_doi_to_authorized_open_urls,
    normalize_doi,
    resolve_authorized_open_pdf_url,
)
from .ledger import StudyLedger
from .parser import ParsedPaperDocument, extract_version_and_date, parse_pdf_document

CandidateSourceStage = Literal[
    "local_cache",
    "trusted_open_url",
    "deterministic_doi_mapping",
    "controlled_open_query",
    "public_preprint_fallback",
]
IdentityVerdict = Literal["confirmed", "ambiguous", "mismatch"]

_ARXIV_ID_RE = re.compile(r"(?:arxiv[:\s/]+|abs/|pdf/)(\d{4}\.\d{4,5})(?:v(\d+))?", re.IGNORECASE)
_DOI_IN_TEXT_RE = re.compile(r"\b(10\.\d{4,9}/[^\s,;\"'<>()\[\]{}⟨⟩«»›‹（）【】《》]+)", re.IGNORECASE)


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
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    work_id: str
    role: Literal["target", "citing", "candidate"] = "citing"
    access_status: str
    stop_reason: str | None = None
    resolved_url: str | None = None
    local_pdf_path: str | None = None
    version: WorkVersion | None = None
    snapshot: DocumentSnapshot
    parsed_doc: ParsedPaperDocument | None = None
    identity_result: IdentityVerificationResult | None = None
    candidates_generated: list[CandidateMaterialSource] = Field(default_factory=list)
    attempts: list[AcquisitionAttemptLog] = Field(default_factory=list)
    fulltext_fetches_used: int = 0
    external_queries_used: int = 0


# ---------------------------------------------------------------------------
# 1. Pure Ordered Candidate Source Generation (Zero Network)
# ---------------------------------------------------------------------------


def generate_candidate_sources(
    work: Work,
    *,
    raw_row: dict[str, Any] | None = None,
    cache_dir: Path = CACHE,
    sha_cache_index: dict[str, Path] | None = None,
) -> tuple[list[CandidateMaterialSource], bool]:
    """Generate ordered acquisition candidates: local_cache -> trusted_open_url -> DOI mapping."""
    row = raw_row or {}
    raw_urls: list[tuple[str, str]] = []
    for key in ("checked_url", "pdf_url", "source"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            raw_urls.append((key, val.strip()))
    for alt_u in row.get("alternate_pdf_urls") or []:
        if isinstance(alt_u, str) and alt_u.strip() and all(alt_u.strip() != u for _, u in raw_urls):
            raw_urls.append(("alternate_pdf_url", alt_u.strip()))
    raw_arx = str(row.get("arxiv_id") or "").strip()
    if raw_arx and re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", raw_arx):
        arx_u = f"https://arxiv.org/pdf/{raw_arx}.pdf"
        if all(arx_u != u for _, u in raw_urls):
            raw_urls.append(("arxiv_id", arx_u))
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
            trusted_urls.append((norm_u, infer_stage_from_url(norm_u), f"trusted_{label}"))

    doi_candidates = [
        (u, stg, note) for u, stg, note in doi_mapped if u not in seen_urls and not seen_urls.add(u)  # type: ignore[func-returns-value]
    ]

    local_candidates: list[CandidateMaterialSource] = []
    seen_paths: set[str] = set()

    # Check explicit content_sha256 match first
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
                    expected_stage=infer_stage_from_url(first_u),
                    provenance_note=f"cache_by_content_sha256:{upstream_sha[:12]}",
                )
            )

    # Check URL-hash cache files
    url_probes: list[tuple[str, str, Literal["published", "preprint", "unknown"]]] = [
        (u, u, stg) for u, stg, _ in [*trusted_urls, *doi_candidates]
    ]
    for _lbl, raw_u in raw_urls:
        norm_u = resolve_authorized_open_pdf_url(raw_u)
        if norm_u and raw_u != norm_u:
            url_probes.append((raw_u, norm_u, infer_stage_from_url(norm_u)))

    if cache_dir.is_dir():
        for key_u, canon_u, stg in url_probes:
            ukey = hashlib.sha256(key_u.encode("utf-8")).hexdigest()
            cfile = cache_dir / f"{ukey}.pdf"
            if cfile.is_file() and str(cfile) not in seen_paths:
                try:
                    if cfile.read_bytes()[:5] == b"%PDF-":
                        seen_paths.add(str(cfile))
                        local_candidates.append(
                            CandidateMaterialSource(
                                stage="local_cache",
                                url=canon_u,
                                local_path=str(cfile),
                                expected_stage=stg,
                                provenance_note=f"cache_by_url_key:{ukey[:12]}",
                            )
                        )
                except OSError:
                    pass

    remote_trusted = [
        CandidateMaterialSource(stage="trusted_open_url", url=u, expected_stage=stg, provenance_note=note)
        for u, stg, note in trusted_urls
    ]
    remote_doi = [
        CandidateMaterialSource(stage="deterministic_doi_mapping", url=u, expected_stage=stg, provenance_note=note)
        for u, stg, note in doi_candidates
    ]
    return [*local_candidates, *remote_trusted, *remote_doi], had_unsupported_url


# ---------------------------------------------------------------------------
# 2. RapidFuzz 5-Signal Tri-State Identity Verification
# ---------------------------------------------------------------------------


def _alnum_compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", fold_ascii(text).lower())


def _extract_expected_arxiv(work: Work, raw_row: dict[str, Any] | None, source_url: str | None) -> str | None:
    row = raw_row or {}
    explicit_arx = str(row.get("arxiv_id") or "").strip()
    if explicit_arx and re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", explicit_arx):
        return re.sub(r"v\d+$", "", explicit_arx, flags=re.IGNORECASE)
    for val in (
        source_url,
        row.get("checked_url"),
        row.get("pdf_url"),
        *(row.get("alternate_pdf_urls") or []),
        row.get("doi"),
        work.source_ids.get("doi"),
        work.source_ids.get("source_url"),
    ):
        if not val:
            continue
        m = _ARXIV_ID_RE.search(str(val))
        if m:
            return m.group(1)
    return None


def verify_document_identity(
    *,
    work: Work,
    pages: Sequence[PageSnapshot],
    source_url: str | None = None,
    raw_row: dict[str, Any] | None = None,
    extracted_date_range: DateRange | None = None,
) -> IdentityVerificationResult:
    """Verify PDF front matter against expected `Work` metadata using 5 orthogonal signals."""
    if not pages:
        return IdentityVerificationResult(
            verdict="mismatch",
            conflict_signals=["empty_document"],
            explanation="PDF has 0 readable pages.",
        )

    front_raw = pages[0].normalized_page_text[:3200]
    if len(pages) >= 2 and len(front_raw) < 1200:
        front_raw = front_raw + "\n" + pages[1].normalized_page_text[:2000]
    front_folded = fold_ascii(front_raw)
    front_low = front_folded.lower()
    front_compact = _alnum_compact(front_raw[:2200])

    signals: list[str] = []
    conflicts: list[str] = []

    # Signal 1: Title match via RapidFuzz + compact containment (immune to tight-kerning & LaTeX hyphens)
    exp_title = (work.title or "").strip()
    title_compact = _alnum_compact(exp_title)
    title_matched = False
    title_strong = False
    matched_title_str: str | None = None
    if len(title_compact) >= 8:
        title_zone = front_low[:1600]
        p_ratio = fuzz.partial_ratio(fold_ascii(exp_title).lower(), title_zone)
        ts_ratio = fuzz.token_set_ratio(fold_ascii(exp_title).lower(), title_zone)
        compact_in = title_compact in front_compact or (
            len(title_compact) >= 20 and title_compact[:20] in front_compact and title_compact[-12:] in front_compact
        )
        if compact_in or (p_ratio >= 88.0 and ts_ratio >= 82.0):
            title_matched = True
            title_strong = True
            matched_title_str = exp_title
            signals.append(f"title_strong(partial={p_ratio:.0f},token_set={ts_ratio:.0f})")
        elif p_ratio >= 76.0 and ts_ratio >= 72.0:
            title_matched = True
            matched_title_str = exp_title
            signals.append(f"title_fuzzy(partial={p_ratio:.0f},token_set={ts_ratio:.0f})")
        else:
            conflicts.append(f"title_mismatch(partial={p_ratio:.0f},token_set={ts_ratio:.0f})")

    # Signal 2: Author surname overlap on front matter
    verified_authors: list[str] = []
    for auth in (work.authors or [])[:12]:
        parts = [p for p in re.split(r"[\s.\-]+", fold_ascii(auth).lower()) if len(p) >= 2]
        if not parts:
            continue
        surname = parts[-1]
        if re.search(rf"(?<![a-z]){re.escape(surname)}(?![a-z])", front_low) or (
            len(surname) >= 4 and surname in front_compact
        ):
            verified_authors.append(auth)
    if verified_authors:
        signals.append(f"byline_authors({len(verified_authors)}/{min(len(work.authors), 12)})")
    elif work.authors:
        conflicts.append("author_overlap_absent")

    # Signal 3: Embedded arXiv ID check
    m_emb_arx = _ARXIV_ID_RE.search(front_raw[:1500])
    emb_arx = m_emb_arx.group(1) if m_emb_arx else None
    exp_arx = _extract_expected_arxiv(work, raw_row, source_url)
    if emb_arx and exp_arx:
        if emb_arx == exp_arx:
            signals.append(f"arxiv_id_match:{emb_arx}")
        else:
            conflicts.append(f"arxiv_id_conflict:expected={exp_arx},got={emb_arx}")

    # Signal 4: Embedded DOI check
    m_emb_doi = _DOI_IN_TEXT_RE.search(front_raw[:2200])
    emb_doi = normalize_doi(m_emb_doi.group(1)) if m_emb_doi else None
    exp_doi = normalize_doi((raw_row or {}).get("doi") or work.source_ids.get("doi"))
    if emb_doi and exp_doi:
        if emb_doi == exp_doi:
            signals.append(f"doi_match:{emb_doi}")
        elif not emb_doi.startswith("10.48550/arxiv.") and not exp_doi.startswith("10.48550/arxiv."):
            conflicts.append(f"doi_conflict:expected={exp_doi},got={emb_doi}")

    # Signal 5: Publication year sanity
    ext_year: int | None = None
    if extracted_date_range and extracted_date_range.date_from:
        ym = re.match(r"^(19\d{2}|20\d{2})", extracted_date_range.date_from)
        if ym:
            ext_year = int(ym.group(1))
    if ext_year and work.year:
        if abs(ext_year - int(work.year)) <= 2:
            signals.append(f"year_consistent:{ext_year}")

    hard_id_conflict = any(c.startswith(("arxiv_id_conflict:", "doi_conflict:")) for c in conflicts)
    if hard_id_conflict or (not title_matched and not any(s.startswith(("arxiv_id_match:", "doi_match:")) for s in signals)):
        return IdentityVerificationResult(
            verdict="mismatch",
            matched_title=matched_title_str,
            verified_byline_authors=verified_authors,
            pdf_byline_excerpt=front_raw[:280],
            embedded_arxiv_id=emb_arx,
            embedded_doi=emb_doi,
            extracted_year=ext_year,
            signals_matched=signals,
            conflict_signals=conflicts,
            explanation="Identity verification failed: " + "; ".join(conflicts or ["no title/id match"]),
        )

    if title_strong and (verified_authors or not work.authors or len(signals) >= 2):
        verdict: IdentityVerdict = "confirmed"
    elif title_matched and verified_authors:
        verdict = "confirmed"
    elif any(s.startswith(("arxiv_id_match:", "doi_match:")) for s in signals) and (title_matched or verified_authors):
        verdict = "confirmed"
    else:
        verdict = "ambiguous"

    return IdentityVerificationResult(
        verdict=verdict,
        matched_title=matched_title_str,
        verified_byline_authors=verified_authors,
        pdf_byline_excerpt=front_raw[:280],
        embedded_arxiv_id=emb_arx,
        embedded_doi=emb_doi,
        extracted_year=ext_year,
        signals_matched=signals,
        conflict_signals=conflicts,
        explanation=(
            f"Identity {verdict}: matched={signals}" + (f", warnings={conflicts}" if conflicts else "")
        ),
    )


# ---------------------------------------------------------------------------
# 3. Unified Ingestion & Material Registration
# ---------------------------------------------------------------------------


def ingest_pdf_with_strict_identity(
    pdf_path: Path | str,
    *,
    work: Work,
    source_url: str | None = None,
    url_cache_key: str | None = None,
    source_run_id: str = "unified_acquisition",
    source_kind: Literal["backend_run", "shared_snapshot", "authorized_open", "local_import"] = "authorized_open",
    candidate_stage_hint: Literal["published", "preprint", "unknown"] = "unknown",
    requested_version_id: str | None = None,
    raw_row: dict[str, Any] | None = None,
    excluded_markers: Sequence[ExcludedMarker] = (),
) -> tuple[WorkVersion, DocumentSnapshot, ParsedPaperDocument | None, IdentityVerificationResult]:
    """Parse PDF once into dual representation, verify identity, and freeze `WorkVersion` + `DocumentSnapshot`."""
    path = Path(pdf_path)
    tmp_doc = parse_pdf_document(path, work_id=work.work_id, version_id=requested_version_id or "pending")
    if not tmp_doc.audit_pages.pages or not any(p.normalized_page_text.strip() for p in tmp_doc.audit_pages.pages):
        raise ValueError("no_text")

    content_sha256 = tmp_doc.content_sha256
    if url_cache_key and url_cache_key == content_sha256:
        raise ValueError("url_cache_key must never equal file content_sha256")

    p1_text = tmp_doc.audit_pages.pages[0].normalized_page_text
    ver_label, extracted_stage, date_range = extract_version_and_date(
        p1_text,
        source_url=source_url,
        fallback_year=work.year,
    )
    if ver_label.startswith("arXiv:"):
        frozen_vid = ver_label
    elif requested_version_id:
        frozen_vid = requested_version_id
    else:
        yr_tag = (date_range.date_from or str(work.year or "unknown"))[:4]
        frozen_vid = f"ver:{work.work_id}:{yr_tag}"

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
        pages=tmp_doc.audit_pages.pages,
        source_url=source_url,
        raw_row=raw_row,
        extracted_date_range=date_range,
    )
    if id_res.verdict == "confirmed":
        id_status: Literal["confirmed", "upstream_title_checked", "seed_only", "title_mismatch", "unverified", "conflict"] = "confirmed"
    elif id_res.verdict == "ambiguous":
        id_status = "unverified"
    else:
        id_status = (
            "conflict"
            if any(c.startswith(("arxiv_id_conflict:", "doi_conflict:")) for c in id_res.conflict_signals)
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
        version_label=ver_label,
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
            normalizer_version=NORMALIZER_VERSION,
            page_count=len(tmp_doc.audit_pages.pages),
        ),
        content_sha256=content_sha256,
        url_cache_key=url_cache_key,
        hash_producer="self_verified",
        hash_independently_verified=True,
        parser="pymupdf4llm+pypdf",
        parser_version=pypdf.__version__,
        text_sha256=tmp_doc.audit_pages.text_sha256,
        pages_ref=f"snapshot:{snapshot_doc_id}",
        pages=tmp_doc.audit_pages.pages,
        excluded_markers=list(excluded_markers),
    )

    frozen_version = WorkVersion(
        version_id=frozen_vid,
        work_id=work.work_id,
        version_label=ver_label,
        date_range=date_range,
        publication_stage=eff_stage,
        source_url=source_url,
        snapshot_ref=snapshot_doc_id,
    )

    if id_res.verdict != "confirmed":
        return frozen_version, snapshot, None, id_res

    final_doc = tmp_doc.model_copy(update={"version_id": frozen_vid})
    return frozen_version, snapshot, final_doc, id_res


def _build_failure_snapshot(
    *,
    work: Work,
    access_status: str,
    note: str,
    source_url: str | None,
    source_run_id: str,
    shared_excerpts: Sequence[SharedExcerptHint],
    excluded_markers: Sequence[ExcludedMarker],
) -> DocumentSnapshot:
    now_iso = datetime.now(timezone.utc).isoformat()
    valid_status: Literal[
        "ok", "not_cached", "no_link", "unsupported_source",
        "outside_budget", "download_failed", "excerpt_only", "missing", "unavailable",
    ] = access_status if access_status in {  # type: ignore[assignment]
        "ok", "not_cached", "no_link", "unsupported_source",
        "outside_budget", "download_failed", "excerpt_only", "missing", "unavailable",
    } else "unavailable"
    return DocumentSnapshot(
        snapshot_doc_id=f"snap:{work.work_id}:unavailable",
        source_run_id=source_run_id,
        source_kind="authorized_open",
        provider_work_id=work.work_id,
        source_url=source_url,
        retrieved_at=now_iso,
        access=AccessRecord(status=valid_status, source_url=source_url, note=note),
        identity=DocumentIdentityRecord(status="unverified", verification_verdict="unverified"),
        parse=ParseRecord(status="excerpt_only" if shared_excerpts else "not_attempted", readable_fulltext=False, page_count=0),
        error=note,
        shared_excerpts=list(shared_excerpts),
        excluded_markers=list(excluded_markers),
    )


def acquire_and_register_work_material(
    work: Work,
    *,
    raw_row: dict[str, Any] | None = None,
    allow_network: bool = False,
    enable_open_version_discovery: bool = True,
    ledger: StudyLedger | None = None,
    study_id: str | None = None,
    cache_dir: Path = CACHE,
    sha_cache_index: dict[str, Path] | None = None,
    shared_excerpts: Sequence[SharedExcerptHint] = (),
    excluded_markers: Sequence[ExcludedMarker] = (),
    requested_version_id: str | None = None,
    source_run_id: str = "unified_acquisition",
    http_get: Callable[..., Any] | None = None,
) -> MaterialAcquisitionResult:
    """Acquire, identity-verify, and parse a work's PDF across local cache & authorized open hosts."""
    candidates, had_unsupported = generate_candidate_sources(
        work,
        raw_row=raw_row,
        cache_dir=cache_dir,
        sha_cache_index=sha_cache_index,
    )
    attempts: list[AcquisitionAttemptLog] = []
    fetches_used = 0
    queries_used = 0
    last_id_res: IdentityVerificationResult | None = None
    last_snap: DocumentSnapshot | None = None
    last_ver: WorkVersion | None = None
    net_allowed = allow_network and not is_offline_enforced()

    def _try_candidate(cand: CandidateMaterialSource) -> MaterialAcquisitionResult | None:
        nonlocal fetches_used, last_id_res, last_snap, last_ver
        pdf_file: Path | None = None
        url_key: str | None = None

        if cand.local_path:
            pdf_file = Path(cand.local_path)
            if cand.url:
                url_key = hashlib.sha256(cand.url.encode("utf-8")).hexdigest()
        elif cand.url:
            if not net_allowed:
                attempts.append(AcquisitionAttemptLog(stage=cand.stage, url=cand.url, outcome="not_cached", detail="Offline mode"))
                return None
            if ledger is not None and study_id is not None:
                if not ledger.record_external_usage(study_id, fulltext_fetches=1):
                    attempts.append(AcquisitionAttemptLog(stage=cand.stage, url=cand.url, outcome="outside_budget", detail="max_fulltext_fetches exhausted"))
                    return None
            fetches_used += 1
            pdf_file, meta = download_authorized_open_pdf(
                cand.url, cache_dir=cache_dir, allow_network=True, http_get=http_get
            )
            attempts.append(
                AcquisitionAttemptLog(
                    stage=cand.stage,
                    url=cand.url,
                    local_path=meta.get("local_path"),
                    outcome=str(meta.get("outcome") or "download_failed"),
                    detail=str(meta.get("detail") or ""),
                    http_status=meta.get("http_status"),
                    redirect_chain=list(meta.get("redirect_chain") or []),
                    content_sha256=meta.get("content_sha256"),
                )
            )
            if pdf_file is None:
                return None
            url_key = hashlib.sha256(cand.url.encode("utf-8")).hexdigest()
        else:
            return None

        try:
            ver, snap, doc, id_res = ingest_pdf_with_strict_identity(
                pdf_file,
                work=work,
                source_url=cand.url,
                url_cache_key=url_key,
                source_run_id=source_run_id,
                source_kind="local_import" if cand.stage == "local_cache" else "authorized_open",
                candidate_stage_hint=cand.expected_stage,
                requested_version_id=requested_version_id,
                raw_row=raw_row,
                excluded_markers=excluded_markers,
            )
        except Exception as exc:
            attempts.append(AcquisitionAttemptLog(stage=cand.stage, url=cand.url, local_path=pdf_file.name, outcome="parse_failed", detail=f"{type(exc).__name__}: {exc}"))
            return None

        last_ver, last_snap, last_id_res = ver, snap, id_res
        attempts.append(
            AcquisitionAttemptLog(
                stage=cand.stage,
                url=cand.url,
                local_path=pdf_file.name,
                outcome=f"identity_{id_res.verdict}",
                detail=id_res.explanation,
                content_sha256=snap.content_sha256,
            )
        )
        if id_res.verdict == "confirmed" and doc is not None:
            if ledger is not None and study_id is not None:
                snap_meta = snap.model_dump(mode="json", exclude={"pages", "blocks"})
                snap_meta["page_sha256_list"] = [p.text_sha256 for p in snap.pages]
                ledger.upsert_record(study_id=study_id, kind="document_snapshot", record_key=snap.snapshot_doc_id, payload=snap_meta)
                ledger.upsert_record(study_id=study_id, kind="version", record_key=ver.version_id, payload=ver.model_dump(mode="json"))
            return MaterialAcquisitionResult(
                work_id=work.work_id,
                role=work.role,
                access_status="ok",
                resolved_url=cand.url,
                local_pdf_path=str(pdf_file),
                version=ver,
                snapshot=snap,
                parsed_doc=doc,
                identity_result=id_res,
                candidates_generated=list(candidates),
                attempts=attempts,
                fulltext_fetches_used=fetches_used,
                external_queries_used=queries_used,
            )
        return None

    for cand in candidates:
        res = _try_candidate(cand)
        if res is not None:
            return res

    # Controlled Stage 4/5 online open-version discovery (OpenAlex + S2) if still unresolved
    if net_allowed and enable_open_version_discovery:
        seen_urls = {c.url for c in candidates if c.url}
        # Try each provider only after all previous URLs failed identity or
        # download. A broken metadata URL must not suppress later fallbacks.
        doi = normalize_doi((raw_row or {}).get("doi") or work.source_ids.get("doi"))
        queries = []
        if re.fullmatch(r"W\d+", work.work_id):
            queries.append(("openalex:" + work.work_id, fetch_openalex_work_locations, (work.work_id,)))
        if doi:
            queries.append(("unpaywall:DOI:" + doi, fetch_unpaywall_open_pdf_by_doi, (doi,)))
            queries.append(("s2:DOI:" + doi, fetch_s2_open_pdf_by_doi, (doi,)))
        if len(work.title.strip()) >= 16:
            queries.append(("arxiv:title", fetch_arxiv_open_pdf_by_title, (work.title, work.year)))
            queries.append(("openreview:title", fetch_openreview_open_pdf_by_title, (work.title, work.year)))
        if len(work.title.strip()) >= 12:
            queries.append(("dblp:title", fetch_bibliographic_open_urls, (work.title, work.year)))
        for provider, lookup, args in queries:
            if ledger is not None and study_id is not None and not ledger.record_external_usage(
                    study_id, external_queries=1):
                attempts.append(AcquisitionAttemptLog(stage="controlled_open_query", url=provider,
                                                     outcome="outside_budget", detail="external_query_limit"))
                break
            queries_used += 1
            urls, code, detail = lookup(*args, allow_network=True, http_get=http_get)
            # `url` names the provider here (e.g. `dblp:title`), so the trace reads host × status × stage directly.
            attempts.append(AcquisitionAttemptLog(stage="controlled_open_query", url=provider,
                outcome="ok" if code == 200 else "query_failed",
                detail=detail if code == 200 else f"provider_failed:{detail}",
                http_status=code))
            for u, stg, note in urls:
                if u in seen_urls or not resolve_authorized_open_pdf_url(u):
                    continue
                seen_urls.add(u)
                cand = CandidateMaterialSource(
                    stage="public_preprint_fallback" if stg == "preprint" else "controlled_open_query",
                    url=u, expected_stage=stg, provenance_note=note)
                candidates.append(cand)
                res = _try_candidate(cand)
                if res is not None:
                    return res

    # Determine truthful terminal access status
    if any(a.outcome == "outside_budget" for a in attempts):
        status, stop = "outside_budget", "budget_exhausted_during_acquisition"
    elif last_id_res is not None:
        status = "download_failed"
        stop = f"identity_{last_id_res.verdict}:{last_id_res.explanation[:140]}"
    elif any(a.outcome == "not_cached" for a in attempts):
        status, stop = "not_cached", "offline_pdf_not_cached"
    elif any(a.outcome in {"download_failed", "invalid_pdf_response", "payload_too_large", "redirect_out_of_scope", "challenge_page"} for a in attempts):
        # Name the download that failed, not a provider query that ran after it.
        status = "download_failed"
        stop = [a for a in attempts if a.outcome in {"download_failed", "invalid_pdf_response", "payload_too_large", "redirect_out_of_scope", "challenge_page"}][-1].detail[:160]
    elif had_unsupported:
        status, stop = "unsupported_source", "non_open_or_paywalled_source_url"
    else:
        status, stop = "no_link", "no_authorized_open_pdf_link"

    fail_snap = last_snap or _build_failure_snapshot(
        work=work,
        access_status=status,
        note=stop,
        source_url=(raw_row or {}).get("pdf_url") or (raw_row or {}).get("checked_url"),
        source_run_id=source_run_id,
        shared_excerpts=shared_excerpts,
        excluded_markers=excluded_markers,
    )
    return MaterialAcquisitionResult(
        work_id=work.work_id,
        role=work.role,
        access_status=status,
        stop_reason=stop,
        version=last_ver,
        snapshot=fail_snap,
        parsed_doc=None,
        identity_result=last_id_res,
        candidates_generated=candidates,
        attempts=attempts,
        fulltext_fetches_used=fetches_used,
        external_queries_used=queries_used,
    )


def acquire_alternate_open_pdf_version(
    work: Work,
    *,
    exclude_content_sha256s: set[str],
    exclude_urls: set[str],
    raw_row: dict[str, Any] | None = None,
    allow_network: bool = False,
    ledger: StudyLedger | None = None,
    study_id: str | None = None,
    cache_dir: Path = CACHE,
    sha_cache_index: dict[str, Path] | None = None,
    source_run_id: str = "unified_acquisition",
    http_get: Callable[..., Any] | None = None,
) -> MaterialAcquisitionResult | None:
    """Attempt at most 1 distinct alternate open PDF version (e.g. arXiv preprint when conference PDF omitted references)."""
    candidates, _ = generate_candidate_sources(
        work,
        raw_row=raw_row,
        cache_dir=cache_dir,
        sha_cache_index=sha_cache_index,
    )
    norm_excl_urls = {resolve_authorized_open_pdf_url(u) or u for u in exclude_urls if u}
    net_allowed = allow_network and not is_offline_enforced()

    def _is_untried(c: CandidateMaterialSource) -> bool:
        if c.local_path:
            try:
                sha = hashlib.sha256(Path(c.local_path).read_bytes()).hexdigest()
                if sha in exclude_content_sha256s:
                    return False
                return True
            except OSError:
                return False
        if c.url:
            nu = resolve_authorized_open_pdf_url(c.url) or c.url
            return nu not in norm_excl_urls
        return False

    untried = [c for c in candidates if _is_untried(c)]
    attempts: list[AcquisitionAttemptLog] = []
    fetches_used = 0
    queries_used = 0

    if not untried and net_allowed:
        seen_urls = {resolve_authorized_open_pdf_url(c.url) or c.url for c in candidates if c.url} | norm_excl_urls
        if work.work_id.startswith("W"):
            if ledger is None or study_id is None or ledger.record_external_usage(study_id, external_queries=1):
                queries_used += 1
                oa_urls, _code, _detail = fetch_openalex_work_locations(work.work_id, allow_network=True, http_get=http_get)
                for u, stg, note in oa_urls:
                    nu = resolve_authorized_open_pdf_url(u) or u
                    if nu not in seen_urls:
                        seen_urls.add(nu)
                        untried.append(
                            CandidateMaterialSource(
                                stage="public_preprint_fallback" if stg == "preprint" else "controlled_open_query",
                                url=u,
                                expected_stage=stg,
                                provenance_note=note,
                            )
                        )
        doi = normalize_doi((raw_row or {}).get("doi") or work.source_ids.get("doi"))
        if not untried and doi:
            if ledger is None or study_id is None or ledger.record_external_usage(study_id, external_queries=1):
                queries_used += 1
                s2_urls, _code, _detail = fetch_s2_open_pdf_by_doi(doi, allow_network=True, http_get=http_get)
                for u, stg, note in s2_urls:
                    nu = resolve_authorized_open_pdf_url(u) or u
                    if nu not in seen_urls:
                        seen_urls.add(nu)
                        untried.append(
                            CandidateMaterialSource(
                                stage="public_preprint_fallback",
                                url=u,
                                expected_stage=stg,
                                provenance_note=note,
                            )
                        )

    # Prefer local cached alternates first, then preprint / alternate open URLs; try at most 2 untried URLs to land 1 confirmed PDF
    tried_remote = 0
    for cand in untried:
        pdf_file: Path | None = None
        url_key: str | None = None
        if cand.local_path:
            pdf_file = Path(cand.local_path)
            if cand.url:
                url_key = hashlib.sha256(cand.url.encode("utf-8")).hexdigest()
        elif cand.url:
            if not net_allowed or tried_remote >= 1:
                continue
            if ledger is not None and study_id is not None:
                if not ledger.record_external_usage(study_id, fulltext_fetches=1):
                    break
            tried_remote += 1
            fetches_used += 1
            pdf_file, meta = download_authorized_open_pdf(
                cand.url, cache_dir=cache_dir, allow_network=True, http_get=http_get
            )
            attempts.append(
                AcquisitionAttemptLog(
                    stage=cand.stage,
                    url=cand.url,
                    local_path=meta.get("local_path"),
                    outcome=str(meta.get("outcome") or "download_failed"),
                    detail=str(meta.get("detail") or ""),
                    http_status=meta.get("http_status"),
                    content_sha256=meta.get("content_sha256"),
                )
            )
            if pdf_file is None:
                continue
            url_key = hashlib.sha256(cand.url.encode("utf-8")).hexdigest()
        else:
            continue

        try:
            file_sha = hashlib.sha256(pdf_file.read_bytes()).hexdigest()
            if file_sha in exclude_content_sha256s:
                continue
            ver, snap, doc, id_res = ingest_pdf_with_strict_identity(
                pdf_file,
                work=work,
                source_url=cand.url,
                url_cache_key=url_key,
                source_run_id=source_run_id,
                source_kind="local_import" if cand.stage == "local_cache" else "authorized_open",
                candidate_stage_hint=cand.expected_stage,
                raw_row=raw_row,
            )
        except Exception:
            continue

        if id_res.verdict == "confirmed" and doc is not None:
            if ledger is not None and study_id is not None:
                snap_meta = snap.model_dump(mode="json", exclude={"pages", "blocks"})
                snap_meta["page_sha256_list"] = [p.text_sha256 for p in snap.pages]
                ledger.upsert_record(study_id=study_id, kind="document_snapshot", record_key=snap.snapshot_doc_id, payload=snap_meta)
                ledger.upsert_record(study_id=study_id, kind="version", record_key=ver.version_id, payload=ver.model_dump(mode="json"))
            return MaterialAcquisitionResult(
                work_id=work.work_id,
                role=work.role,
                access_status="ok",
                resolved_url=cand.url,
                local_pdf_path=str(pdf_file),
                version=ver,
                snapshot=snap,
                parsed_doc=doc,
                identity_result=id_res,
                candidates_generated=untried,
                attempts=attempts,
                fulltext_fetches_used=fetches_used,
                external_queries_used=queries_used,
            )
    return None
