"""Fulltext normalization, structural indexing, in-text slicing, and context builder (`agent/reading`).

Key design rules:
1. All locators and `[char_start, char_end)` half-open slices are defined on deterministic,
   versioned `normalized_page_text` (`NORMALIZER_VERSION = "norm-v2"`) with `text_sha256`.
2. `raw_page` is stored alongside every `PageSnapshot` for human inspection; no brittle reverse
   hyphenation offset mapping is used.
3. Supports numbered citations (`[18]`), numeric ranges (`[7]–[9]`), grouped citations
   (`[11, 12, 2]` and `(Wen et al., 2017b; Ren et al., 2018)`), author-year with `a/b` suffixes
   (`Ren et al. (2018b)` vs `2018a`), footnote vs. bibliography separation, and duplicate-sentence
   disambiguation.
4. `build_context(task, document, findings, budget, role)` is a pure, deterministic, unit-testable
   function that reassembles model context from raw materials each round.
"""
from __future__ import annotations

import calendar
import hashlib
import re
from pathlib import Path
from typing import Any, Literal, Sequence

import pypdf
from pypdf import PdfReader
from pydantic import Field

from .biblio import (
    CitationMention,
    ReadingFindingsState,
    ReferenceEntry,
    ReferenceEntryBindingDiagnostic,
    SentenceAttributionReport,
    TargetReferenceBinding,
    VersionWorkspaceRegistry,
    attribute_sentence_to_target,
    bind_target_references_from_list,
    expand_numeric_citation_text,
    extract_sentence_mentions,
    parse_reference_entry_metadata,
    segment_reference_blocks,
    text_mentions_any_alias,
)
from .pdf_norm import (
    NORMALIZER_VERSION,
    NormalizedDocumentPages,
    PageNormalizationState,
    RawPageBlock,
    extract_raw_pages_from_pdf,
    join_wrapped_lines as _join_wrapped_lines,
    normalize_document_pages,
    normalize_page_text,
    normalize_page_to_blocks,
    normalize_page_with_state,
)
from .schemas import (
    AccessRecord,
    Contribution,
    DateRange,
    DocumentIdentityRecord,
    DocumentSnapshot,
    Evidence,
    EvidenceLocator,
    ExcludedMarker,
    InspectOutlineAction,
    InspectReferenceAction,
    L4DebiasedProposition,
    NumberedRawSentence,
    PageSnapshot,
    ParseRecord,
    ReadPassagesAction,
    SearchDocumentAction,
    StrictModel,
    Work,
)

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "al.",
        "et al.",
        "e.g.",
        "i.e.",
        "fig.",
        "figs.",
        "tab.",
        "sec.",
        "secs.",
        "eq.",
        "eqs.",
        "vs.",
        "v.",
        "cf.",
        "dr.",
        "prof.",
        "mr.",
        "ms.",
        "no.",
        "vol.",
        "pp.",
        "proc.",
        "conf.",
        "trans.",
        "inc.",
        "ltd.",
        "approx.",
        "resp.",
    }
)


# ---------------------------------------------------------------------------
# Indexed Structural Models
# ---------------------------------------------------------------------------


class SectionSpan(StrictModel):
    section_id: str
    title: str
    start_page: int = Field(ge=1)
    end_page: int = Field(ge=1)
    heading_char_start: int | None = None
    heading_char_end: int | None = None


class IndexedSentence(StrictModel):
    sentence_id: str
    paragraph_id: str
    section: str
    page: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    text: str
    normalizer_version: str = NORMALIZER_VERSION
    page_text_sha256: str
    is_duplicate_text: bool = False
    mentions: list[CitationMention] = Field(default_factory=list)

    def to_locator(self) -> EvidenceLocator:
        return EvidenceLocator(
            kind="pdf_char_range",
            page=self.page,
            section=self.section,
            paragraph_id=self.paragraph_id,
            sentence_ids=[self.sentence_id],
            char_start=self.char_start,
            char_end=self.char_end,
            normalizer_version=self.normalizer_version,
            page_text_sha256=self.page_text_sha256,
        )


class IndexedParagraph(StrictModel):
    paragraph_id: str
    section: str
    page: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    text: str
    sentence_ids: list[str] = Field(default_factory=list)


class IndexedCaption(StrictModel):
    caption_id: str
    section: str
    page: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    text: str
    page_text_sha256: str


class FootnoteEntry(StrictModel):
    footnote_id: str
    footnote_number: str
    page: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    text: str


class ParsedDocumentIndex(StrictModel):
    version_id: str
    work_id: str
    normalizer_version: str = NORMALIZER_VERSION
    content_sha256: str | None = None
    text_sha256: str
    source_url: str | None = None
    pages: list[PageSnapshot]
    sections: list[SectionSpan] = Field(default_factory=list)
    paragraphs: list[IndexedParagraph] = Field(default_factory=list)
    sentences: list[IndexedSentence] = Field(default_factory=list)
    captions: list[IndexedCaption] = Field(default_factory=list)
    references: list[ReferenceEntry] = Field(default_factory=list)
    footnotes: list[FootnoteEntry] = Field(default_factory=list)
    excluded_markers: list[ExcludedMarker] = Field(default_factory=list)

    def page_by_num(self, page_num: int) -> PageSnapshot | None:
        if 1 <= page_num <= len(self.pages):
            page = self.pages[page_num - 1]
            if page.page_num == page_num:
                return page
        return next((p for p in self.pages if p.page_num == page_num), None)

    def sentence_map(self) -> dict[str, IndexedSentence]:
        return {s.sentence_id: s for s in self.sentences}

    def reference_map(self) -> dict[str, ReferenceEntry]:
        return {r.entry_id: r for r in self.references}

    def verify_slice(self, page_num: int, char_start: int, char_end: int) -> str:
        page = self.page_by_num(page_num)
        if page is None:
            raise ValueError(f"Page {page_num} not found in document {self.version_id}")
        if not (0 <= char_start < char_end <= len(page.normalized_page_text)):
            raise ValueError(
                f"Invalid half-open slice [{char_start}, {char_end}) on page {page_num} "
                f"(len={len(page.normalized_page_text)})"
            )
        return page.normalized_page_text[char_start:char_end]


# ---------------------------------------------------------------------------
# Normalization & Block / Sentence / Citation Parsing
# ---------------------------------------------------------------------------


# Keep `_RawBlock` alias for backwards compatibility with internal tests
_RawBlock = RawPageBlock


def _split_paragraph_sentences(
    para_text: str,
    base_offset: int,
) -> list[tuple[int, int, str]]:
    """Split a normalized paragraph into `(char_start, char_end, text)` half-open slices."""
    if not para_text:
        return []
    boundaries: list[int] = [0]
    n = len(para_text)
    i = 0
    while i < n:
        ch = para_text[i]
        if ch in ".?!":
            # Check if followed by optional closing quote/bracket + space + capital/digit/bracket
            end_punct = i + 1
            while end_punct < n and para_text[end_punct] in "\"'”’)]:":
                end_punct += 1
            if end_punct < n and para_text[end_punct] == " ":
                next_pos = end_punct + 1
                while next_pos < n and para_text[next_pos] == " ":
                    next_pos += 1
                if next_pos < n and (
                    para_text[next_pos].isupper()
                    or para_text[next_pos].isdigit()
                    or para_text[next_pos] in "[“\"("
                ):
                    # Check abbreviation guard
                    window_left = para_text[max(0, i - 12) : i + 1].lower()
                    last_word = window_left.split()[-1] if window_left.split() else ""
                    is_single_initial = bool(re.search(r"(?:^|\s)[A-Z]\.$", para_text[max(0, i - 3) : i + 1]))
                    is_decimal = i > 0 and para_text[i - 1].isdigit() and end_punct < n and para_text[end_punct].isdigit()
                    if (
                        last_word not in _ABBREVIATIONS
                        and not window_left.endswith("et al.")
                        and not is_single_initial
                        and not is_decimal
                    ):
                        boundaries.append(next_pos)
                        i = next_pos
                        continue
        i += 1

    boundaries.append(n)
    slices: list[tuple[int, int, str]] = []
    for s_idx in range(len(boundaries) - 1):
        raw_s = boundaries[s_idx]
        raw_e = boundaries[s_idx + 1]
        while raw_s < raw_e and para_text[raw_s].isspace():
            raw_s += 1
        while raw_e > raw_s and para_text[raw_e - 1].isspace():
            raw_e -= 1
        if raw_e > raw_s:
            slices.append(
                (
                    base_offset + raw_s,
                    base_offset + raw_e,
                    para_text[raw_s:raw_e],
                )
            )
    return slices


# ---------------------------------------------------------------------------
# Citation Mention Extraction (Numeric, Ranges, Groups, Author-Year + Suffix)
# ---------------------------------------------------------------------------

# Citation mention & reference entry helpers delegated to `agent.biblio`
_parse_reference_entry_metadata = parse_reference_entry_metadata


# ---------------------------------------------------------------------------
# Full Document Index Builder & PDF Hydration
# ---------------------------------------------------------------------------


def index_normalized_document(
    norm_doc: NormalizedDocumentPages,
    *,
    version_id: str,
    work_id: str,
    content_sha256: str | None = None,
    source_url: str | None = None,
    excluded_markers: Sequence[ExcludedMarker] = (),
) -> ParsedDocumentIndex:
    """Build a deterministic `ParsedDocumentIndex` from an already-normalized `NormalizedDocumentPages`."""
    normalizer_version = norm_doc.normalizer_version
    page_snapshots = norm_doc.pages
    sections: list[SectionSpan] = []
    paragraphs: list[IndexedParagraph] = []
    sentences: list[IndexedSentence] = []
    captions: list[IndexedCaption] = []
    references: list[ReferenceEntry] = segment_reference_blocks(
        norm_doc.pages,
        norm_doc.page_blocks,
        normalizer_version=normalizer_version,
    )
    footnotes: list[FootnoteEntry] = []

    current_section = "Front Matter"

    for snap, blocks in zip(norm_doc.pages, norm_doc.page_blocks):
        page_num = snap.page_num

        para_idx = 0
        sent_idx = 0
        cap_idx = 0
        fn_idx = 0

        for blk in blocks:
            # Verify block slice invariance on normalized_page_text
            assert snap.normalized_page_text[blk.char_start : blk.char_end] == blk.text

            if blk.kind == "heading":
                current_section = blk.text
                if sections:
                    sections[-1].end_page = max(sections[-1].start_page, page_num)
                sections.append(
                    SectionSpan(
                        section_id=f"SEC_{len(sections) + 1:02d}",
                        title=blk.text,
                        start_page=page_num,
                        end_page=page_num,
                        heading_char_start=blk.char_start,
                        heading_char_end=blk.char_end,
                    )
                )
            elif blk.kind == "caption":
                cap_idx += 1
                captions.append(
                    IndexedCaption(
                        caption_id=f"C_p{page_num}_{cap_idx:02d}",
                        section=current_section,
                        page=page_num,
                        char_start=blk.char_start,
                        char_end=blk.char_end,
                        text=blk.text,
                        page_text_sha256=snap.text_sha256,
                    )
                )
            elif blk.kind == "footnote":
                fn_idx += 1
                footnotes.append(
                    FootnoteEntry(
                        footnote_id=f"FN_p{page_num}_{fn_idx:02d}",
                        footnote_number=str(blk.meta.get("footnote_number", fn_idx)),
                        page=page_num,
                        char_start=blk.char_start,
                        char_end=blk.char_end,
                        text=blk.text,
                    )
                )
            elif blk.kind == "reference":
                continue
            elif blk.kind == "paragraph":
                para_idx += 1
                pid = f"P_p{page_num}_{para_idx:03d}"
                sent_slices = _split_paragraph_sentences(blk.text, blk.char_start)
                p_sent_ids: list[str] = []
                for s_start, s_end, s_text in sent_slices:
                    assert snap.normalized_page_text[s_start:s_end] == s_text
                    sent_idx += 1
                    sid = f"S_p{page_num}_{sent_idx:03d}"
                    p_sent_ids.append(sid)
                    mentions = extract_sentence_mentions(
                        s_text,
                        sentence_id=sid,
                        page=page_num,
                        sent_char_start=s_start,
                    )
                    sentences.append(
                        IndexedSentence(
                            sentence_id=sid,
                            paragraph_id=pid,
                            section=current_section,
                            page=page_num,
                            char_start=s_start,
                            char_end=s_end,
                            text=s_text,
                            normalizer_version=normalizer_version,
                            page_text_sha256=snap.text_sha256,
                            mentions=mentions,
                        )
                    )
                paragraphs.append(
                    IndexedParagraph(
                        paragraph_id=pid,
                        section=current_section,
                        page=page_num,
                        char_start=blk.char_start,
                        char_end=blk.char_end,
                        text=blk.text,
                        sentence_ids=p_sent_ids,
                    )
                )

    if sections and page_snapshots:
        sections[-1].end_page = len(page_snapshots)

    counts: dict[str, int] = {}
    for s in sentences:
        counts[s.text] = counts.get(s.text, 0) + 1
    for s in sentences:
        if counts[s.text] > 1:
            s.is_duplicate_text = True

    return ParsedDocumentIndex(
        version_id=version_id,
        work_id=work_id,
        normalizer_version=normalizer_version,
        content_sha256=content_sha256,
        text_sha256=norm_doc.text_sha256,
        source_url=source_url,
        pages=page_snapshots,
        sections=sections,
        paragraphs=paragraphs,
        sentences=sentences,
        captions=captions,
        references=references,
        footnotes=footnotes,
        excluded_markers=list(excluded_markers),
    )


def index_raw_pages(
    raw_pages: Sequence[str],
    *,
    version_id: str,
    work_id: str,
    content_sha256: str | None = None,
    source_url: str | None = None,
    excluded_markers: Sequence[ExcludedMarker] = (),
    normalizer_version: str = NORMALIZER_VERSION,
) -> ParsedDocumentIndex:
    """Build a deterministic `ParsedDocumentIndex` from 1-ordered raw PDF page strings."""
    norm_doc = normalize_document_pages(
        raw_pages, normalizer_version=normalizer_version
    )
    return index_normalized_document(
        norm_doc,
        version_id=version_id,
        work_id=work_id,
        content_sha256=content_sha256,
        source_url=source_url,
        excluded_markers=excluded_markers,
    )


def load_pdf_into_snapshot_and_index(
    pdf_path: Path | str,
    *,
    work_id: str,
    version_id: str,
    expected_title: str | None = None,
    source_run_id: str = "local_pdf",
    source_kind: Literal[
        "backend_run",
        "shared_snapshot",
        "authorized_open",
        "local_import",
    ] = "authorized_open",
    source_url: str | None = None,
    url_cache_key: str | None = None,
    version_label: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    date_basis: Literal[
        "exact_day",
        "month_bound",
        "year_bound",
        "submission_history",
        "proceedings_month",
        "unknown",
    ] = "unknown",
    byline_authors: Sequence[str] = (),
    excluded_markers: Sequence[ExcludedMarker] = (),
) -> tuple[DocumentSnapshot, ParsedDocumentIndex]:
    """Read a local PDF with `pypdf`, verify SHA-256 & multi-signal identity, and build snapshot + index."""
    from .acquisition import verify_document_identity

    path = Path(pdf_path)
    _raw_bytes, content_sha256, raw_pages = extract_raw_pages_from_pdf(path)
    if not raw_pages or not any(p.strip() for p in raw_pages):
        raise ValueError("no_text")

    norm_doc = normalize_document_pages(
        raw_pages, normalizer_version=NORMALIZER_VERSION
    )
    doc_index = index_normalized_document(
        norm_doc,
        version_id=version_id,
        work_id=work_id,
        content_sha256=content_sha256,
        source_url=source_url,
        excluded_markers=excluded_markers,
    )

    if expected_title:
        probe_work = Work(
            work_id=work_id,
            title=expected_title,
            authors=list(byline_authors),
        )
        id_res = verify_document_identity(
            work=probe_work,
            pages=norm_doc.pages,
            source_url=source_url,
        )
        if id_res.verdict == "confirmed":
            identity_rec = DocumentIdentityRecord(
                status="confirmed",
                verification_verdict="confirmed",
                matched_title=expected_title,
                byline_authors=list(id_res.verified_byline_authors),
                pdf_byline_excerpt=id_res.pdf_byline_excerpt,
                signals_matched=list(id_res.signals_matched),
                note=id_res.explanation,
            )
        elif id_res.verdict == "ambiguous":
            identity_rec = DocumentIdentityRecord(
                status="unverified",
                verification_verdict="ambiguous",
                matched_title=expected_title,
                byline_authors=list(id_res.verified_byline_authors),
                pdf_byline_excerpt=id_res.pdf_byline_excerpt,
                signals_matched=list(id_res.signals_matched),
                conflict_signals=list(id_res.conflict_signals),
                note=id_res.explanation,
            )
        else:
            identity_rec = DocumentIdentityRecord(
                status="title_mismatch",
                verification_verdict="mismatch",
                matched_title=None,
                byline_authors=list(id_res.verified_byline_authors),
                pdf_byline_excerpt=id_res.pdf_byline_excerpt,
                signals_matched=list(id_res.signals_matched),
                conflict_signals=list(id_res.conflict_signals),
                note=id_res.explanation,
            )
    else:
        identity_rec = DocumentIdentityRecord(
            status="confirmed",
            verification_verdict="confirmed",
            matched_title=None,
            byline_authors=list(byline_authors),
        )

    snapshot = DocumentSnapshot(
        snapshot_doc_id=f"snap:{work_id}:{version_id}",
        source_run_id=source_run_id,
        source_kind=source_kind,
        provider_work_id=work_id,
        source_url=source_url,
        version_id=version_id,
        version_label=version_label,
        date_from=date_from,
        date_to=date_to,
        date_basis=date_basis,
        access=AccessRecord(
            status="ok",
            source_url=source_url,
            checked_url=source_url if identity_rec.status == "confirmed" else None,
            local_path=str(path.name),
        ),
        identity=identity_rec,
        parse=ParseRecord(
            status="ok",
            readable_fulltext=True,
            normalizer_version=doc_index.normalizer_version,
            page_count=len(doc_index.pages),
        ),
        content_sha256=content_sha256,
        url_cache_key=url_cache_key,
        hash_producer="self_verified",
        hash_independently_verified=True,
        parser="pypdf",
        parser_version=pypdf.__version__,
        text_sha256=doc_index.text_sha256,
        pages_ref=f"memory:{version_id}",
        pages=doc_index.pages,
        excluded_markers=list(excluded_markers),
    )
    return snapshot, doc_index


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


def extract_pdf_version_and_date(
    doc: ParsedDocumentIndex | None,
    *,
    source_url: str | None,
    fallback_year: int | None,
) -> tuple[str | None, str | None, DateRange]:
    """Extract verifiable `(refined_version_id, version_label, DateRange)` from PDF stamp/header/URL.

    Never fabricates unknown months or days; uses exact embedded stamps when present in the PDF,
    month bounds for `arXiv:YYMM` identifiers, and year bounds when only a publication year is known.
    """
    # 1. Check page-1 embedded arXiv submission stamp (`arXiv:2506.02863v2 [eess.AS] 26 Sep 2025`)
    if doc is not None and doc.pages:
        p1_raw = doc.pages[0].raw_page or doc.pages[0].normalized_page_text
        p1_norm = doc.pages[0].normalized_page_text
        stamp_m = _ARXIV_PAGE1_STAMP_RE.search(p1_raw) or _ARXIV_PAGE1_STAMP_RE.search(p1_norm)
        if stamp_m:
            arxiv_full_id = stamp_m.group(1)
            v_num = stamp_m.group(2)
            day = int(stamp_m.group(3))
            mon_num = _MONTH_NAME_TO_NUM.get(stamp_m.group(4).lower().rstrip("."))
            yr = int(stamp_m.group(5))
            if mon_num and 1 <= day <= 31:
                iso_d = f"{yr:04d}-{mon_num:02d}-{day:02d}"
                return (
                    f"arXiv:{arxiv_full_id}",
                    f"v{v_num}" if v_num else None,
                    DateRange(
                        date_from=iso_d,
                        date_to=iso_d,
                        date_basis="submission_history",
                    ),
                )

        # 2. Check page-1 conference proceedings header dates (first 520 chars)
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
                    None,
                    None,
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
                    None,
                    None,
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
                None,
                None,
                DateRange(date_from=d_str, date_to=d_str, date_basis="exact_day"),
            )

    # 3. URL arXiv YYMM month bound (when fulltext PDF was not parsed or had no stamp)
    if source_url:
        ym = _ARXIV_ID_YYMM_RE.search(source_url)
        if ym:
            m_range = _arxiv_yymm_to_month_range(ym.group(1), ym.group(2))
            if m_range is not None:
                # Without a parsed PDF stamp, later revisions could extend up to fallback_year end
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
                return None, None, m_range

    # 4. Year-only fallback
    if isinstance(fallback_year, int) and 1800 <= fallback_year <= 2200:
        return (
            None,
            None,
            DateRange(
                date_from=f"{fallback_year:04d}-01-01",
                date_to=f"{fallback_year:04d}-12-31",
                date_basis="year_bound",
            ),
        )
    return None, None, DateRange()


def extract_preprint_date_range_from_texts(
    texts: Sequence[str],
    *,
    published_range: DateRange | None = None,
) -> DateRange | None:
    """Extract earliest verifiable `arXiv:YYMM` preprint month bound from metadata/bibliography texts."""
    candidates: list[DateRange] = []
    for txt in texts:
        if not txt:
            continue
        for m in _ARXIV_ID_YYMM_RE.finditer(txt):
            dr = _arxiv_yymm_to_month_range(m.group(1), m.group(2))
            if dr is not None and dr.date_to is not None:
                if (
                    published_range is None
                    or published_range.date_from is None
                    or dr.date_to <= published_range.date_from
                ):
                    candidates.append(dr)
    if not candidates:
        return None
    return min(candidates, key=lambda r: r.date_from or "9999-99-99")


# ---------------------------------------------------------------------------
# Reference Binding & Exact Quote Slicing
# ---------------------------------------------------------------------------


def bind_target_references(
    doc: ParsedDocumentIndex,
    *,
    target_work: Work,
    extra_identifiers: Sequence[str] = (),
) -> TargetReferenceBinding:
    """Bind `doc.references` entries to `target_work` via `agent.biblio` multi-signal binder."""
    return bind_target_references_from_list(
        doc.references,
        target_work=target_work,
        excluded_markers=doc.excluded_markers,
        extra_identifiers=extra_identifiers,
    )


class QuoteLocalizationResult(StrictModel):
    status: Literal["unique", "ambiguous_duplicate", "not_found"]
    quote: str
    locator: EvidenceLocator | None = None
    candidate_locators: list[EvidenceLocator] = Field(default_factory=list)


def locate_exact_quote(
    doc: ParsedDocumentIndex,
    quote_substring: str,
    *,
    page: int | None = None,
    sentence_id: str | None = None,
) -> QuoteLocalizationResult:
    """Locate an exact half-open `[char_start, char_end)` slice on `normalized_page_text`.

    When a substring occurs multiple times across pages/paragraphs without `page` or
    `sentence_id` disambiguation, returns `status='ambiguous_duplicate'` rather than guessing.
    """
    needle = quote_substring.strip()
    if not needle:
        return QuoteLocalizationResult(status="not_found", quote=needle)

    candidates: list[EvidenceLocator] = []
    if sentence_id is not None:
        sent = doc.sentence_map().get(sentence_id)
        if sent is None or (page is not None and sent.page != page):
            return QuoteLocalizationResult(status="not_found", quote=needle)
        page_obj = doc.page_by_num(sent.page)
        assert page_obj is not None
        local_hits = [
            m.start() for m in re.finditer(re.escape(needle), sent.text)
        ]
        for h in local_hits:
            cs = sent.char_start + h
            ce = cs + len(needle)
            assert page_obj.normalized_page_text[cs:ce] == needle
            candidates.append(
                EvidenceLocator(
                    kind="pdf_char_range",
                    page=sent.page,
                    section=sent.section,
                    paragraph_id=sent.paragraph_id,
                    sentence_ids=[sent.sentence_id],
                    char_start=cs,
                    char_end=ce,
                    normalizer_version=doc.normalizer_version,
                    page_text_sha256=page_obj.text_sha256,
                )
            )
    else:
        target_pages = (
            [p for p in doc.pages if p.page_num == page]
            if page is not None
            else doc.pages
        )
        sents_by_page: dict[int, list[IndexedSentence]] = {}
        for s in doc.sentences:
            sents_by_page.setdefault(s.page, []).append(s)

        for p_obj in target_pages:
            for m in re.finditer(re.escape(needle), p_obj.normalized_page_text):
                cs, ce = m.start(), m.end()
                overlapping = [
                    s
                    for s in sents_by_page.get(p_obj.page_num, [])
                    if not (s.char_end <= cs or s.char_start >= ce)
                ]
                sec = overlapping[0].section if overlapping else None
                pid = overlapping[0].paragraph_id if len(overlapping) == 1 else None
                sids = [s.sentence_id for s in overlapping]
                candidates.append(
                    EvidenceLocator(
                        kind="pdf_char_range",
                        page=p_obj.page_num,
                        section=sec,
                        paragraph_id=pid,
                        sentence_ids=sids,
                        char_start=cs,
                        char_end=ce,
                        normalizer_version=doc.normalizer_version,
                        page_text_sha256=p_obj.text_sha256,
                    )
                )

    if not candidates:
        return QuoteLocalizationResult(status="not_found", quote=needle)
    if len(candidates) > 1:
        return QuoteLocalizationResult(
            status="ambiguous_duplicate",
            quote=needle,
            candidate_locators=candidates,
        )
    return QuoteLocalizationResult(
        status="unique",
        quote=needle,
        locator=candidates[0],
        candidate_locators=candidates,
    )


def evidence_from_sentence_ids(
    doc: ParsedDocumentIndex,
    sentence_ids: Sequence[str],
    *,
    evidence_id: str,
    kind: Literal["body", "caption", "byline", "work_contribution"] = "body",
) -> Evidence:
    """Deterministically slice raw sentence(s) from `doc` into an `Evidence` record."""
    smap = doc.sentence_map()
    selected: list[IndexedSentence] = []
    for sid in sentence_ids:
        if sid not in smap:
            raise ValueError(f"Unknown sentence_id {sid!r} in {doc.version_id}")
        selected.append(smap[sid])
    if not selected:
        raise ValueError("sentence_ids must not be empty")

    first = selected[0]
    page_obj = doc.page_by_num(first.page)
    assert page_obj is not None

    if all(s.page == first.page for s in selected):
        ordered = sorted(selected, key=lambda s: s.char_start)
        cs = ordered[0].char_start
        ce = ordered[-1].char_end
        quote = page_obj.normalized_page_text[cs:ce]
        locator = EvidenceLocator(
            kind="pdf_char_range",
            page=first.page,
            section=ordered[0].section,
            paragraph_id=(
                ordered[0].paragraph_id
                if len({s.paragraph_id for s in ordered}) == 1
                else None
            ),
            sentence_ids=[s.sentence_id for s in ordered],
            char_start=cs,
            char_end=ce,
            normalizer_version=doc.normalizer_version,
            page_text_sha256=page_obj.text_sha256,
        )
    else:
        # Cross-page selection: anchor locator on first sentence's exact slice and join quotes
        quote = " ".join(s.text for s in selected)
        locator = EvidenceLocator(
            kind="pdf_char_range",
            page=first.page,
            section=first.section,
            paragraph_id=first.paragraph_id,
            sentence_ids=[s.sentence_id for s in selected],
            char_start=first.char_start,
            char_end=first.char_end,
            normalizer_version=doc.normalizer_version,
            page_text_sha256=page_obj.text_sha256,
            note="multi_page_sentences",
        )

    url_with_page = (
        f"{doc.source_url}#page={first.page}"
        if doc.source_url and "#page=" not in doc.source_url
        else doc.source_url
    )
    return Evidence(
        evidence_id=evidence_id,
        kind=kind,
        work_id=doc.work_id,
        version_id=doc.version_id,
        source_url=url_with_page,
        locator=locator,
        quote=quote,
        content_sha256=doc.content_sha256,
        excerpt_only=False,
        verified=True,
    )


def evidences_from_sentence_ids(
    doc: ParsedDocumentIndex,
    sentence_ids: Sequence[str],
    *,
    evidence_id_prefix: str,
    kind: Literal["body", "caption", "byline", "work_contribution"] = "body",
) -> list[Evidence]:
    """Slice each sentence_id into its own exact single-page `[char_start, char_end)` `Evidence`."""
    if not sentence_ids:
        raise ValueError("sentence_ids must not be empty")
    dedup_sids = list(dict.fromkeys(sentence_ids))
    if len(dedup_sids) == 1:
        return [
            evidence_from_sentence_ids(
                doc, dedup_sids, evidence_id=evidence_id_prefix, kind=kind
            )
        ]
    return [
        evidence_from_sentence_ids(
            doc, [sid], evidence_id=f"{evidence_id_prefix}:s{idx + 1}", kind=kind
        )
        for idx, sid in enumerate(dedup_sids)
    ]


# ---------------------------------------------------------------------------
# Reading Actions Executor (`read(action, doc)`) & `build_context`
# ---------------------------------------------------------------------------


class ReadingActionResult(StrictModel):
    action: str
    version_id: str
    status: Literal["ok", "version_mismatch", "not_found", "invalid_id"]
    observed_ids: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)
    notice: str | None = None


def _dehyphen_lower(text: str) -> str:
    return text.lower().replace("-", "")


def read(
    action: (
        InspectOutlineAction
        | SearchDocumentAction
        | ReadPassagesAction
        | InspectReferenceAction
    ),
    doc: ParsedDocumentIndex,
) -> ReadingActionResult:
    """Execute a registered document-reading action strictly against `doc.version_id`."""
    if action.version_id != doc.version_id:
        return ReadingActionResult(
            action=action.action,
            version_id=action.version_id,
            status="version_mismatch",
            notice=(
                f"Requested version_id={action.version_id!r} does not match "
                f"registered document version_id={doc.version_id!r}."
            ),
        )

    if isinstance(action, InspectOutlineAction):
        return ReadingActionResult(
            action="inspect_outline",
            version_id=doc.version_id,
            status="ok",
            observed_ids=[s.section_id for s in doc.sections],
            payload={
                "page_count": len(doc.pages),
                "sections": [s.model_dump() for s in doc.sections],
                "captions": [
                    {
                        "caption_id": c.caption_id,
                        "page": c.page,
                        "section": c.section,
                        "text": c.text[:200],
                    }
                    for c in doc.captions
                ],
                "reference_count": len(doc.references),
                "footnote_count": len(doc.footnotes),
            },
        )

    if isinstance(action, SearchDocumentAction):
        hits: list[dict[str, Any]] = []
        observed: list[str] = []
        for raw_q in action.queries:
            q = raw_q.strip()
            if not q:
                continue
            q_low = q.lower()
            q_dehyp = _dehyphen_lower(q)
            q_hits = 0
            for sent in doc.sentences:
                if q_low in sent.text.lower() or (
                    len(q_dehyp) >= 4 and q_dehyp in _dehyphen_lower(sent.text)
                ):
                    q_hits += 1
                    if len(hits) < 40:
                        hits.append(
                            {
                                "query": q,
                                "sentence_id": sent.sentence_id,
                                "paragraph_id": sent.paragraph_id,
                                "page": sent.page,
                                "section": sent.section,
                                "char_start": sent.char_start,
                                "char_end": sent.char_end,
                                "text": sent.text,
                                "is_grouped_citation": any(
                                    m.is_grouped for m in sent.mentions
                                ),
                            }
                        )
                        if sent.sentence_id not in observed:
                            observed.append(sent.sentence_id)
            for cap in doc.captions:
                if q_low in cap.text.lower() or (
                    len(q_dehyp) >= 4 and q_dehyp in _dehyphen_lower(cap.text)
                ):
                    if len(hits) < 40:
                        hits.append(
                            {
                                "query": q,
                                "caption_id": cap.caption_id,
                                "page": cap.page,
                                "section": cap.section,
                                "char_start": cap.char_start,
                                "char_end": cap.char_end,
                                "text": cap.text,
                            }
                        )
                        if cap.caption_id not in observed:
                            observed.append(cap.caption_id)

        return ReadingActionResult(
            action="search_document",
            version_id=doc.version_id,
            status="ok",
            observed_ids=observed,
            payload={"hits": hits, "total_returned": len(hits)},
            notice="index_miss_not_proof_of_absence",
        )

    if isinstance(action, ReadPassagesAction):
        smap = doc.sentence_map()
        pmap = {p.paragraph_id: p for p in doc.paragraphs}
        cmap = {c.caption_id: c for c in doc.captions}
        ordered_sids = [s.sentence_id for s in doc.sentences]
        sid_to_idx = {sid: idx for idx, sid in enumerate(ordered_sids)}

        unknown_ids: list[str] = []
        selected_sids: list[str] = []
        selected_captions: list[IndexedCaption] = []

        def _add_sid(sid: str) -> None:
            if sid not in selected_sids:
                selected_sids.append(sid)

        for pid in action.passage_ids:
            if pid in smap:
                idx = sid_to_idx[pid]
                window = range(max(0, idx - 2), min(len(ordered_sids), idx + 3)) if action.include_adjacent else [idx]
                for w_i in window:
                    _add_sid(ordered_sids[w_i])
            elif pid in pmap:
                para = pmap[pid]
                for sid in para.sentence_ids:
                    _add_sid(sid)
                if action.include_adjacent and para.sentence_ids:
                    first_i = sid_to_idx[para.sentence_ids[0]]
                    last_i = sid_to_idx[para.sentence_ids[-1]]
                    if first_i > 0:
                        _add_sid(ordered_sids[first_i - 1])
                    if last_i + 1 < len(ordered_sids):
                        _add_sid(ordered_sids[last_i + 1])
            elif pid in cmap:
                selected_captions.append(cmap[pid])
            else:
                unknown_ids.append(pid)

        for page_num in action.pages:
            if page_num < 1 or page_num > len(doc.pages):
                unknown_ids.append(f"page:{page_num}")
                continue
            for s in doc.sentences:
                if s.page == page_num:
                    _add_sid(s.sentence_id)
            for c in doc.captions:
                if c.page == page_num and c not in selected_captions:
                    selected_captions.append(c)

        if unknown_ids and not selected_sids and not selected_captions:
            return ReadingActionResult(
                action="read_passages",
                version_id=doc.version_id,
                status="invalid_id",
                payload={"unknown_ids": unknown_ids},
                notice=f"Unknown passage/page IDs: {unknown_ids}",
            )

        # Include captions on touched pages when include_adjacent=True
        if action.include_adjacent:
            touched_pages = {smap[sid].page for sid in selected_sids}
            for c in doc.captions:
                if c.page in touched_pages and c not in selected_captions:
                    selected_captions.append(c)

        sentences_out = [
            {
                "sentence_id": smap[sid].sentence_id,
                "paragraph_id": smap[sid].paragraph_id,
                "page": smap[sid].page,
                "section": smap[sid].section,
                "char_start": smap[sid].char_start,
                "char_end": smap[sid].char_end,
                "text": smap[sid].text,
                "mentions": [m.model_dump() for m in smap[sid].mentions],
            }
            for sid in selected_sids
        ]
        captions_out = [c.model_dump() for c in selected_captions]
        observed = [
            *[s["sentence_id"] for s in sentences_out],
            *[c["caption_id"] for c in captions_out],
        ]
        return ReadingActionResult(
            action="read_passages",
            version_id=doc.version_id,
            status="ok",
            observed_ids=observed,
            payload={
                "sentences": sentences_out,
                "captions": captions_out,
                "unknown_ids": unknown_ids,
            },
        )

    if isinstance(action, InspectReferenceAction):
        matched_refs: list[ReferenceEntry] = []
        matched_footnotes: list[FootnoteEntry] = []

        def _add_ref(r: ReferenceEntry) -> None:
            if r not in matched_refs:
                matched_refs.append(r)

        for raw_m in action.markers:
            m = raw_m.strip()
            if not m:
                continue
            # 1. Direct entry_id lookup (`REF_8`, `REF_p87_012`)
            for r in doc.references:
                if r.entry_id == m:
                    _add_ref(r)

            # 2. Bracketed numeric / range / group marker (`[8]`, `[7]–[9]`, `[11, 12, 2]`, or bare `8`)
            num_keys: list[str] = []
            if m.startswith("[") and "]" in m:
                num_keys, _, _ = expand_numeric_citation_text(m)
            elif m.isdigit():
                num_keys = [m]
            for nk in num_keys:
                for r in doc.references:
                    if r.ref_number == nk:
                        _add_ref(r)
                for fn in doc.footnotes:
                    if fn.footnote_number == nk and fn not in matched_footnotes:
                        matched_footnotes.append(fn)

            # 3. Author-year / suffix / title substring lookup (`Ren et al., 2018b`, `2018a`)
            ay_match = re.search(
                r"([A-Z][A-Za-z'’\-]+).*?((?:19|20)\d{2}[a-z]?)",
                m,
            )
            if ay_match:
                key = f"{ay_match.group(1).lower()}_{ay_match.group(2).lower()}"
                for r in doc.references:
                    if key in r.author_year_keys or (
                        ay_match.group(1).lower() in r.text.lower()
                        and ay_match.group(2).lower() in r.text.lower()
                    ):
                        _add_ref(r)
            else:
                m_low = m.lower()
                if len(m_low) >= 4 and not num_keys:
                    for r in doc.references:
                        if m_low in r.text.lower():
                            _add_ref(r)

        return ReadingActionResult(
            action="inspect_reference",
            version_id=doc.version_id,
            status="ok" if matched_refs else "not_found",
            observed_ids=[r.entry_id for r in matched_refs],
            payload={
                "references": [r.model_dump() for r in matched_refs],
                "same_number_footnotes": [
                    fn.model_dump() for fn in matched_footnotes
                ],
            },
            notice=(
                "footnotes_separated_from_references"
                if matched_footnotes
                else None
            ),
        )

    raise TypeError(f"Unsupported reading action: {type(action)!r}")


# ---------------------------------------------------------------------------
# Pure, Testable `build_context(task, document, findings, budget, role)`
# ---------------------------------------------------------------------------


class ReadingTaskSpec(StrictModel):
    edge_id: str
    target_work: Work
    contributions: list[Contribution] = Field(default_factory=list)
    available_versions: list[str] = Field(default_factory=list)


class ReadingContextBudget(StrictModel):
    remaining_rounds: int = 3
    remaining_llm_requests: int = 20
    # 75,000 normalized chars (~18k-22k tokens) covers standard 6-18 page conference/journal papers
    # in full on 512k-context models, reserving structured outline+anchor mode for 30-100+ page surveys.
    short_doc_char_threshold: int = 75000
    max_anchor_previews: int = 25
    counterexample_batch_index: int = 0
    counterexample_batch_size: int = 12


def find_explicit_anchor_sentences(
    doc: ParsedDocumentIndex,
    *,
    binding: TargetReferenceBinding | None,
    aliases: Sequence[str],
) -> list[IndexedSentence]:
    """Find all sentences explicitly mentioning bound reference keys or target-exclusive aliases."""
    bound_nums = set(binding.matched_ref_numbers) if binding else set()
    bound_ay_keys = set(binding.matched_author_year_keys) if binding else set()
    conflict_ay_keys = set(binding.conflicting_author_year_keys) if binding else set()
    bound_years = set(binding.matched_year_labels) if binding else set()
    conflict_years = set(binding.conflicting_year_labels) if binding else set()
    excluded_pages_markers = [
        (m.page, (m.marker or "").strip().lower())
        for m in doc.excluded_markers
        if (m.marker or "").strip()
    ]

    anchors: list[IndexedSentence] = []

    for sent in doc.sentences:
        sent_low = sent.text.lower()
        has_bound_ref = False
        has_conflict_ref = False

        for men in sent.mentions:
            if men.style == "numeric" and (set(men.ref_keys) & bound_nums):
                has_bound_ref = True
            elif men.style == "author_year":
                m_keys = set(men.ref_keys)
                if bound_ay_keys and (m_keys & bound_ay_keys):
                    has_bound_ref = True
                elif conflict_ay_keys and (m_keys & conflict_ay_keys):
                    has_conflict_ref = True
                elif (
                    not bound_ay_keys
                    and not bound_nums
                    and men.year_label
                    and men.year_label in conflict_years
                    and men.year_label not in bound_years
                ):
                    has_conflict_ref = True

        hits_backend_excluded = any(
            em in sent_low
            for p, em in excluded_pages_markers
            if p == sent.page
        )
        alias_hit = text_mentions_any_alias(sent.text, aliases)

        if hits_backend_excluded and not has_bound_ref and not alias_hit:
            continue
        if has_bound_ref or (
            alias_hit and not has_conflict_ref and not hits_backend_excluded
        ):
            anchors.append(sent)

    return anchors


def build_context(
    task: ReadingTaskSpec,
    document: ParsedDocumentIndex | None,
    findings: ReadingFindingsState,
    budget: ReadingContextBudget,
    role: Literal["explorer", "l4_falsifier", "person_verifier"] = "explorer",
) -> dict[str, Any]:
    """Pure deterministic context assembler.

    - `l4_falsifier`: strips ALL initial rationales, author names, honors, and citation counts;
      exposes ONLY the neutral structured proposition and raw numbered sentences.
    - `explorer`: reassembles from raw materials each round. Short documents are supplied in full;
      long documents provide outline, captions, all explicit anchors, alias distribution across
      sections, read passages, and never silently drop counter/limiting sentences.
    """
    if role == "l4_falsifier":
        if findings.l4_proposition is None:
            raise ValueError("l4_falsifier role requires findings.l4_proposition")
        prop = findings.l4_proposition
        l4_ctx: dict[str, Any] = {
            "role": "l4_falsifier",
            "mode": "debiased_proposition_falsification",
            "proposition": {
                "proposition_id": prop.proposition_id,
                "subject": prop.subject,
                "action": prop.action,
                "object": prop.object,
                "scope": prop.scope,
                "sentiment": prop.sentiment,
                "sentiment_target": prop.sentiment_target,
                "neutral_statement": prop.neutral_statement,
            },
            "numbered_sentences": [
                s.model_dump() for s in prop.numbered_sentences
            ],
            "allowed_verdicts": [
                "SUPPORTED",
                "CONTRADICTED",
                "AMBIGUOUS",
                "INSUFFICIENT_CONTEXT",
            ],
            "counterexample_optional": True,
        }
        if prop.target_in_text_markers or prop.target_exclusive_aliases or prop.non_exclusive_generic_mechanisms:
            l4_ctx["neutral_target_grounding"] = {
                "target_in_text_markers": list(prop.target_in_text_markers),
                "target_exclusive_aliases": list(prop.target_exclusive_aliases),
                "non_exclusive_generic_mechanisms": list(
                    prop.non_exclusive_generic_mechanisms
                ),
            }
        return l4_ctx

    # Note: explorer context never receives target/citing author honor titles or citation counts!
    target_summary = {
        "work_id": task.target_work.work_id,
        "title": task.target_work.title,
        "year": task.target_work.year,
        "contributions": [
            {
                "contribution_id": c.contribution_id,
                "name": c.name,
                "kind": c.kind,
                "aliases": c.aliases,
                "generic_mechanisms": c.generic_mechanisms,
            }
            for c in task.contributions
        ],
    }

    if document is None:
        return {
            "role": role,
            "edge_id": task.edge_id,
            "target": target_summary,
            "document_available": False,
            "available_versions": task.available_versions,
            "open_gaps": findings.open_gaps or ["no_readable_fulltext"],
            "budget": {
                "remaining_rounds": budget.remaining_rounds,
                "remaining_llm_requests": budget.remaining_llm_requests,
            },
        }

    total_chars = sum(len(p.normalized_page_text) for p in document.pages)
    is_short_doc = total_chars <= budget.short_doc_char_threshold
    smap = document.sentence_map()

    aliases: list[str] = [task.target_work.title]
    for c in task.contributions:
        aliases.append(c.name)
        aliases.extend(c.aliases)

    binding = findings.binding or bind_target_references(
        document, target_work=task.target_work
    )
    anchors = find_explicit_anchor_sentences(
        document, binding=binding, aliases=aliases
    )

    # Alias distribution across sections
    alias_dist: dict[str, int] = {}
    for a in anchors:
        alias_dist[a.section] = alias_dist.get(a.section, 0) + 1

    # Counterexamples / limiting sentences: NEVER silently dropped; batched if exceeding window
    all_counter_sids = [
        sid for sid in findings.counter_or_limiting_sentence_ids if sid in smap
    ]
    start_c = budget.counterexample_batch_index * budget.counterexample_batch_size
    end_c = start_c + budget.counterexample_batch_size
    counter_batch = [
        {
            "sentence_id": sid,
            "page": smap[sid].page,
            "section": smap[sid].section,
            "text": smap[sid].text,
        }
        for sid in all_counter_sids[start_c:end_c]
    ]

    supporting_view = [
        {
            "sentence_id": sid,
            "page": smap[sid].page,
            "section": smap[sid].section,
            "text": smap[sid].text,
        }
        for sid in findings.supporting_sentence_ids
        if sid in smap
    ]

    read_view = [
        {
            "sentence_id": sid,
            "page": smap[sid].page,
            "section": smap[sid].section,
            "text": smap[sid].text,
        }
        for sid in findings.read_sentence_ids
        if sid in smap
    ]

    base_ctx: dict[str, Any] = {
        "role": role,
        "edge_id": task.edge_id,
        "target": target_summary,
        "document_available": True,
        "version_id": document.version_id,
        "page_count": len(document.pages),
        "delivery_mode": "full_short_document" if is_short_doc else "structured_long_document",
        "reference_binding": binding.model_dump(),
        "backend_excluded_markers": [
            m.model_dump() for m in document.excluded_markers
        ],
        "supporting_sentences": supporting_view,
        "counter_or_limiting_sentences": {
            "total": len(all_counter_sids),
            "batch_index": budget.counterexample_batch_index,
            "has_more_batches": end_c < len(all_counter_sids),
            "items": counter_batch,
        },
        "open_gaps": findings.open_gaps,
        "history_notes_non_evidentiary": findings.history_summary[-6:],
        "latest_tool_result": findings.latest_action_result,
        "budget": {
            "remaining_rounds": budget.remaining_rounds,
            "remaining_llm_requests": budget.remaining_llm_requests,
        },
    }

    if is_short_doc:
        base_ctx["full_text_already_delivered"] = True
        base_ctx["delivery_mode_instruction"] = (
            "FULL DOCUMENT ALREADY DELIVERED: Every sentence (`full_sentences`), caption (`captions`), "
            "and bibliography entry (`references`) of this paper version is already provided below, along "
            "with `explicit_anchor_sentence_ids` and `explicit_anchor_previews`. Inspect all anchor sentences "
            "and surrounding paragraphs directly in `full_sentences` and call `submit` (or `abstain` / "
            "`request_version` / `verify_person`) directly. Do NOT call `search_document`, `read_passages`, "
            "`inspect_outline`, or `inspect_reference` on an already complete `full_short_document`."
        )
        base_ctx["explicit_anchor_sentence_ids"] = [a.sentence_id for a in anchors]
        base_ctx["explicit_anchor_previews"] = [
            {
                "sentence_id": a.sentence_id,
                "paragraph_id": a.paragraph_id,
                "page": a.page,
                "section": a.section,
                "is_grouped_citation": any(m.is_grouped for m in a.mentions),
            }
            for a in anchors
        ]
        base_ctx["matched_references"] = [
            {
                "entry_id": r.entry_id,
                "ref_number": r.ref_number,
                "year_label": r.year_label,
                "page": r.page,
                "text": r.text,
            }
            for r in document.references
            if r.entry_id in set(binding.matched_entry_ids)
            or r.entry_id in set(binding.conflicting_entry_ids)
        ]
        base_ctx["full_sentences"] = [
            {
                "sentence_id": s.sentence_id,
                "page": s.page,
                "section": s.section,
                "text": s.text,
            }
            for s in document.sentences
        ]
        base_ctx["captions"] = [
            {
                "caption_id": c.caption_id,
                "page": c.page,
                "section": c.section,
                "text": c.text,
            }
            for c in document.captions
        ]
        base_ctx["references"] = [
            {
                "entry_id": r.entry_id,
                "ref_number": r.ref_number,
                "year_label": r.year_label,
                "page": r.page,
                "text": r.text,
            }
            for r in document.references
        ]
    else:
        base_ctx["outline"] = [s.model_dump() for s in document.sections]
        base_ctx["captions"] = [
            {
                "caption_id": c.caption_id,
                "page": c.page,
                "section": c.section,
                "text": c.text,
            }
            for c in document.captions[:20]
        ]
        base_ctx["alias_and_anchor_distribution"] = alias_dist
        base_ctx["explicit_anchors_total"] = len(anchors)
        base_ctx["explicit_anchor_previews"] = [
            {
                "sentence_id": a.sentence_id,
                "paragraph_id": a.paragraph_id,
                "page": a.page,
                "section": a.section,
                "text": a.text,
                "is_grouped_citation": any(m.is_grouped for m in a.mentions),
            }
            for a in anchors[: budget.max_anchor_previews]
        ]
        base_ctx["matched_references"] = [
            r.model_dump()
            for r in document.references
            if r.entry_id in set(binding.matched_entry_ids)
            or r.entry_id in set(binding.conflicting_entry_ids)
        ]
        base_ctx["read_passages"] = read_view

    return base_ctx
