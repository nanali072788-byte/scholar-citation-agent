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

    def caption_map(self) -> dict[str, IndexedCaption]:
        return {c.caption_id: c for c in self.captions}

    def footnote_map(self) -> dict[str, FootnoteEntry]:
        return {f.footnote_id: f for f in self.footnotes}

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


def evidences_from_caption_ids(
    doc: ParsedDocumentIndex,
    caption_ids: Sequence[str],
    *,
    evidence_id_prefix: str,
) -> list[Evidence]:
    """Slice each `caption_id` into its exact `norm-v2` `[char_start, char_end)` `Evidence(kind='caption')`."""
    cmap = doc.caption_map()
    dedup = list(dict.fromkeys(caption_ids))
    out: list[Evidence] = []
    for idx, cid in enumerate(dedup):
        cap = cmap.get(cid)
        if cap is None:
            raise ValueError(f"Unknown caption_id {cid!r} in {doc.version_id}")
        quote = doc.verify_slice(cap.page, cap.char_start, cap.char_end)
        eid = evidence_id_prefix if len(dedup) == 1 else f"{evidence_id_prefix}:c{idx + 1}"
        url_with_page = (
            f"{doc.source_url}#page={cap.page}"
            if doc.source_url and "#page=" not in doc.source_url
            else doc.source_url
        )
        out.append(
            Evidence(
                evidence_id=eid,
                kind="caption",
                work_id=doc.work_id,
                version_id=doc.version_id,
                source_url=url_with_page,
                locator=EvidenceLocator(
                    kind="pdf_char_range",
                    page=cap.page,
                    section=cap.section,
                    sentence_ids=[cap.caption_id],
                    char_start=cap.char_start,
                    char_end=cap.char_end,
                    normalizer_version=doc.normalizer_version,
                    page_text_sha256=cap.page_text_sha256,
                ),
                quote=quote,
                content_sha256=doc.content_sha256,
                excerpt_only=False,
                verified=True,
            )
        )
    return out


def evidences_from_footnote_ids(
    doc: ParsedDocumentIndex,
    footnote_ids: Sequence[str],
    *,
    evidence_id_prefix: str,
) -> list[Evidence]:
    """Slice each `footnote_id` into its exact `norm-v2` `[char_start, char_end)` `Evidence(kind='footnote')`."""
    fmap = doc.footnote_map()
    dedup = list(dict.fromkeys(footnote_ids))
    out: list[Evidence] = []
    for idx, fid in enumerate(dedup):
        fn = fmap.get(fid)
        if fn is None:
            raise ValueError(f"Unknown footnote_id {fid!r} in {doc.version_id}")
        page_obj = doc.page_by_num(fn.page)
        if page_obj is None:
            raise ValueError(f"Page {fn.page} missing in {doc.version_id}")
        quote = doc.verify_slice(fn.page, fn.char_start, fn.char_end)
        eid = evidence_id_prefix if len(dedup) == 1 else f"{evidence_id_prefix}:f{idx + 1}"
        url_with_page = (
            f"{doc.source_url}#page={fn.page}"
            if doc.source_url and "#page=" not in doc.source_url
            else doc.source_url
        )
        out.append(
            Evidence(
                evidence_id=eid,
                kind="footnote",
                work_id=doc.work_id,
                version_id=doc.version_id,
                source_url=url_with_page,
                locator=EvidenceLocator(
                    kind="pdf_char_range",
                    page=fn.page,
                    sentence_ids=[fn.footnote_id],
                    char_start=fn.char_start,
                    char_end=fn.char_end,
                    normalizer_version=doc.normalizer_version,
                    page_text_sha256=page_obj.text_sha256,
                ),
                quote=quote,
                content_sha256=doc.content_sha256,
                excerpt_only=False,
                verified=True,
            )
        )
    return out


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
        from .retrieval import DocumentSearchIndex

        hits: list[dict[str, Any]] = []
        observed: list[str] = []
        seen_ids: set[str] = set()
        for raw_q in action.queries:
            q = raw_q.strip()
            if not q:
                continue
            q_low = q.lower()
            q_dehyp = _dehyphen_lower(q)
            for sent in doc.sentences:
                if q_low in sent.text.lower() or (
                    len(q_dehyp) >= 4 and q_dehyp in _dehyphen_lower(sent.text)
                ):
                    if len(hits) < 30 and sent.sentence_id not in seen_ids:
                        seen_ids.add(sent.sentence_id)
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
                                "match_kind": "exact",
                                "is_grouped_citation": any(
                                    m.is_grouped for m in sent.mentions
                                ),
                            }
                        )
                        observed.append(sent.sentence_id)
            for cap in doc.captions:
                if q_low in cap.text.lower() or (
                    len(q_dehyp) >= 4 and q_dehyp in _dehyphen_lower(cap.text)
                ):
                    if len(hits) < 30 and cap.caption_id not in seen_ids:
                        seen_ids.add(cap.caption_id)
                        hits.append(
                            {
                                "query": q,
                                "caption_id": cap.caption_id,
                                "page": cap.page,
                                "section": cap.section,
                                "char_start": cap.char_start,
                                "char_end": cap.char_end,
                                "text": cap.text,
                                "match_kind": "exact",
                            }
                        )
                        observed.append(cap.caption_id)

        # Augment with section-aware Okapi BM25 ranking (up to token-bounded cap) when multi-term queries exist
        if len(hits) < 25 and doc.sentences:
            bm25_res = DocumentSearchIndex(doc).search(
                action.queries,
                max_items=25 - len(hits),
                max_return_tokens=2200,
            )
            smap_bm = doc.sentence_map()
            cmap_bm = doc.caption_map()
            for bh in bm25_res.hits:
                if bh.material_id in seen_ids or len(hits) >= 30:
                    continue
                seen_ids.add(bh.material_id)
                if bh.material_id in smap_bm:
                    s_obj = smap_bm[bh.material_id]
                    hits.append(
                        {
                            "query": " ".join(action.queries)[:80],
                            "sentence_id": s_obj.sentence_id,
                            "paragraph_id": s_obj.paragraph_id,
                            "page": s_obj.page,
                            "section": s_obj.section,
                            "char_start": s_obj.char_start,
                            "char_end": s_obj.char_end,
                            "text": s_obj.text,
                            "match_kind": "bm25",
                            "bm25_score": round(bh.score, 3),
                            "is_grouped_citation": any(
                                m.is_grouped for m in s_obj.mentions
                            ),
                        }
                    )
                    observed.append(s_obj.sentence_id)
                elif bh.material_id in cmap_bm:
                    c_obj = cmap_bm[bh.material_id]
                    hits.append(
                        {
                            "query": " ".join(action.queries)[:80],
                            "caption_id": c_obj.caption_id,
                            "page": c_obj.page,
                            "section": c_obj.section,
                            "char_start": c_obj.char_start,
                            "char_end": c_obj.char_end,
                            "text": c_obj.text,
                            "match_kind": "bm25",
                            "bm25_score": round(bh.score, 3),
                        }
                    )
                    observed.append(c_obj.caption_id)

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

        from .retrieval import DEFAULT_TOKEN_ESTIMATOR

        max_sentences_per_call = 30
        max_tokens_per_call = 4500
        sentences_out: list[dict[str, Any]] = []
        used_toks = 0
        for sid in selected_sids:
            if len(sentences_out) >= max_sentences_per_call:
                break
            entry = {
                "sentence_id": smap[sid].sentence_id,
                "paragraph_id": smap[sid].paragraph_id,
                "page": smap[sid].page,
                "section": smap[sid].section,
                "char_start": smap[sid].char_start,
                "char_end": smap[sid].char_end,
                "text": smap[sid].text,
                "mentions": [m.model_dump() for m in smap[sid].mentions],
            }
            entry_toks = DEFAULT_TOKEN_ESTIMATOR.estimate(entry) + 4
            if sentences_out and (used_toks + entry_toks) > max_tokens_per_call:
                break
            sentences_out.append(entry)
            used_toks += entry_toks

        total_matched_sents = len(selected_sids)
        truncated_count = max(0, total_matched_sents - len(sentences_out))
        captions_out = [c.model_dump() for c in selected_captions[:15]]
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
                "total_matching_sentences": total_matched_sents,
                "has_more": truncated_count > 0,
                "remaining_sentence_count": truncated_count,
                "remaining_sentence_ids_preview": selected_sids[
                    len(sentences_out) : len(sentences_out) + 15
                ],
                "estimated_tokens": used_toks,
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
# Pure, Testable `build_context` (delegated to `agent.context`)
# ---------------------------------------------------------------------------

from .context import (  # noqa: E402
    ContextAssembly,
    ReadingContextBudget,
    ReadingTaskSpec,
    assemble_context,
    build_context,
    estimate_serialized_tokens,
    find_explicit_anchor_sentences,
)
