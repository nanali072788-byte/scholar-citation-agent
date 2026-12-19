"""Layout-aware PDF parsing, visual region extraction, chronology & paragraph search (`agent/parser.py`).

Uses `pymupdf4llm` (ONNX GNN layout engine) as the primary reading representation:
- Clean multi-column reading order, intact Markdown tables, intact vector-figure text,
  stripped page headers/footers, and cleanly separated bibliography items.
- Automatic fallback to basic `pymupdf4llm` / `pymupdf` text if a malformed PDF link
  triggers a layout parser exception (e.g. broken named destination `'R'`).
- For huge monographs (>45 pages), parses fast text for global indexing/TOC and applies
  layout-aware Markdown lazily on front matter, references, and requested pages.
- Shares one canonical PyMuPDF visual region renderer (`render_visual_region`) and one
  canonical PDF version/date extractor (`extract_version_and_date`).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Literal

import pymupdf
import pymupdf4llm
import pymupdf4llm.helpers.document_layout as _doc_layout
from pydantic import BaseModel, ConfigDict, Field
from rank_bm25 import BM25Okapi

from .audit_norm import (
    NORMALIZER_VERSION,
    NormalizedDocumentPages,
    extract_raw_pages_from_pdf,
    normalize_document_pages,
)
from .contracts import DateRange, EvidenceLocator

_ENCODING: Any | None = None
_OFFLINE_FALLBACK_ACTIVE: bool = False

_REF_HEADING_RE = re.compile(
    r"^(?:#{1,4}\s*)?\*{0,2}(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+)?"
    r"(?:References|Bibliography|Works\s+Cited|Literature\s+Cited)\*{0,2}\s*:?\s*$",
    re.IGNORECASE,
)
_APPENDIX_HEADING_RE = re.compile(
    r"^(?:#{1,4}\s*)?\*{0,2}(?:Appendix(?:\s+[A-Z0-9]+)?|Supplementary(?:\s+Material)?|"
    r"[A-Z](?:\.\d+)+\s+\S+)",
    re.IGNORECASE,
)
_SINGLE_LETTER_APPENDIX_RE = re.compile(
    r"^(?:#{1,4}\s+\*{0,2}|\*\*)([A-Z])\.?\s+([A-Z][A-Za-z0-9\-/,:() ]{2,90}?)\*{0,2}\s*$"
)
_REF_ENTRY_SIGNAL_RE = re.compile(
    r"\b(?:19|20)\d{2}[a-z]?\b|\bet\s+al\.|,\s*[A-Z]\.|;\s*[A-Z]",
    re.IGNORECASE,
)
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
_BOLD_HEADING_RE = re.compile(r"^\*\*([A-Z0-9][^*\n]{2,90})\*\*\s*$")


def _is_appendix_heading(stripped: str) -> bool:
    """Detect section headings that transition out of References into Appendices without matching bibliography entries."""
    if not stripped or _REF_HEADING_RE.match(stripped):
        return False
    if _APPENDIX_HEADING_RE.match(stripped):
        return True
    if _SINGLE_LETTER_APPENDIX_RE.match(stripped) and not _REF_ENTRY_SIGNAL_RE.search(stripped):
        return True
    return False


def _get_encoding() -> Any | None:
    """Lazily load `cl100k_base`; cache offline cache-miss fallback under explicit `AGENT_OFFLINE_ONLY=1`."""
    global _ENCODING, _OFFLINE_FALLBACK_ACTIVE
    if _ENCODING is not None:
        return _ENCODING
    offline_flag = os.environ.get("AGENT_OFFLINE_ONLY", "").strip().lower() in {"1", "true", "yes"}
    if _OFFLINE_FALLBACK_ACTIVE and offline_flag:
        return None
    try:
        import tiktoken

        _ENCODING = tiktoken.get_encoding("cl100k_base")
        _OFFLINE_FALLBACK_ACTIVE = False
        return _ENCODING
    except Exception:
        if offline_flag:
            _OFFLINE_FALLBACK_ACTIVE = True
            return None
        raise

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "as",
        "by", "at", "from", "that", "this", "these", "those", "is", "are", "was",
        "were", "be", "been", "being", "we", "our", "it", "its", "their", "they",
        "can", "may", "also", "such", "into", "using", "used", "use", "based",
        "which", "not", "but", "however", "while", "more", "most", "other", "than",
    }
)

_MONTH_NAME_TO_NUM: dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_ARXIV_STAMP_RE = re.compile(
    r"arXiv\s*:\s*(\d{4}\.\d{4,5})(v\d+)?\s*(?:\[[^\]]+\])?\s*"
    r"(?:(\d{1,2})\s+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)\s+((?:19|20)\d{2}))?",
    re.IGNORECASE,
)
_ARXIV_YYMM_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|arXiv:)(\d{2})(\d{2})\.\d{4,5}(v\d+)?", re.IGNORECASE)
_PROC_CROSS_MONTH_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+"
    r"(\d{1,2})\s*[–\-]\s*"
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+"
    r"(\d{1,2}),?\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_PROC_SAME_MONTH_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+"
    r"(\d{1,2})(?:\s*[–\-]\s*(\d{1,2}))?,?\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)


def count_tokens(text: str) -> int:
    """Count BPE tokens using `cl100k_base` (with deterministic fallback only under offline cache-miss)."""
    if not text:
        return 0
    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return max(1, (len(text) + 3) // 4)


def tokenize_search_terms(text: str) -> list[str]:
    """Tokenize academic prose for BM25, splitting hyphenated/dotted compounds while keeping originals."""
    tokens: list[str] = []
    for raw in re.findall(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*|[\u4e00-\u9fff]{1,2}", text.lower()):
        if raw not in _STOPWORDS and len(raw) >= 2:
            tokens.append(raw)
        if any(sep in raw for sep in ("-", "_", ".", "/")):
            for part in re.split(r"[-_./]+", raw):
                if part and part not in _STOPWORDS and len(part) >= 2:
                    tokens.append(part)
    return tokens


class VisualRegionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region_id: str
    kind: Literal["picture", "table"]
    page: int = Field(ge=1)
    bbox: list[float] = Field(min_length=4, max_length=4)
    caption: str = ""


class ParsedPage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_num: int = Field(ge=1)
    markdown: str
    token_count: int = Field(ge=0)
    is_references_page: bool = False
    used_layout: bool = True


class SectionOutlineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section_id: str
    title: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)


class ParagraphUnit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paragraph_id: str
    page: int = Field(ge=1)
    section: str
    text: str


class ParsedPaperDocument(BaseModel):
    """Dual-representation parsed academic paper (clean Markdown reading view + frozen `norm-v2` audit view)."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    work_id: str
    version_id: str
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pdf_path: str | None = None
    parse_mode: Literal["pymupdf4llm_layout", "pymupdf4llm_basic", "pymupdf_hybrid_long", "pymupdf_text_fallback"]
    page_count: int = Field(ge=1)
    pages: list[ParsedPage] = Field(default_factory=list)
    references_pages: list[int] = Field(default_factory=list)
    raw_reference_items: list[tuple[int, str]] = Field(default_factory=list)
    outline: list[SectionOutlineItem] = Field(default_factory=list)
    visual_regions: list[VisualRegionItem] = Field(default_factory=list)
    paragraphs: list[ParagraphUnit] = Field(default_factory=list)
    body_markdown: str = ""
    body_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    audit_pages: NormalizedDocumentPages

    def page_markdown(self, page_num: int) -> str:
        """Return clean Markdown for 1-based `page_num`, upgrading lazily via layout on long monographs."""
        if not (1 <= page_num <= len(self.pages)):
            return ""
        pg = self.pages[page_num - 1]
        if not pg.used_layout and self.pdf_path:
            upgraded = _render_selected_pages_markdown(Path(self.pdf_path), [page_num])
            if page_num in upgraded:
                pg.markdown = upgraded[page_num]
                pg.token_count = count_tokens(pg.markdown)
                pg.used_layout = True
        return pg.markdown

    def render_visual_catalog(self, *, max_items: int = 24) -> str:
        """Compact Markdown directory of detected figures and tables with exact bboxes."""
        if not self.visual_regions:
            return "(No figure/table bounding boxes detected.)"
        lines: list[str] = []
        for vr in self.visual_regions[:max_items]:
            bb = [round(v, 1) for v in vr.bbox]
            cap = vr.caption[:180] if vr.caption else f"{vr.kind} on page {vr.page}"
            lines.append(f"- `{vr.region_id}` ({vr.kind}, page {vr.page}, bbox={bb}): {cap}")
        return "\n".join(lines)

    def render_outline(self, *, max_items: int = 60) -> str:
        if not self.outline:
            return f"- Full document (pages 1–{self.page_count})"
        return "\n".join(
            f"- {sec.section_id}: {sec.title} (pages {sec.page_start}–{sec.page_end})"
            for sec in self.outline[:max_items]
        )


class ParagraphSearchIndex:
    """Paragraph-level Okapi BM25 + exact substring index with optional lazy full-document coverage."""

    def __init__(self, doc: ParsedPaperDocument, *, include_all_pages: bool = False) -> None:
        self.doc = doc
        self.include_all_pages = include_all_pages
        self.paragraphs: list[ParagraphUnit] = list(doc.paragraphs)
        self._source_zones: list[Literal["body", "references_or_post_ref_page"]] = [
            "body" for _ in self.paragraphs
        ]
        self._index_built = False
        self._tokenized: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def _ensure_index(self) -> None:
        if self._index_built:
            return
        if self.include_all_pages:
            covered_pages = {p.page for p in self.paragraphs}
            extra_counter = 0
            for pg in self.doc.pages:
                if pg.page_num in covered_pages:
                    continue
                md_text = self.doc.page_markdown(pg.page_num)
                if not md_text:
                    continue
                curr_sec = "References / Post-Reference Page"
                for chunk in re.split(r"\n\s*\n", md_text):
                    cleaned = chunk.strip()
                    if not cleaned:
                        continue
                    first_line = cleaned.splitlines()[0].strip()
                    hm = _MD_HEADING_RE.match(first_line) or _BOLD_HEADING_RE.match(first_line)
                    if hm and len(first_line) <= 120:
                        title = re.sub(r"[*_`]+", "", hm.group(hm.lastindex or 1)).strip()
                        if title:
                            curr_sec = title
                    extra_counter += 1
                    self.paragraphs.append(
                        ParagraphUnit(
                            paragraph_id=f"P_all_p{pg.page_num}_{extra_counter:04d}",
                            page=pg.page_num,
                            section=curr_sec,
                            text=cleaned,
                        )
                    )
                    self._source_zones.append("references_or_post_ref_page")

        self._tokenized = [tokenize_search_terms(p.text) for p in self.paragraphs]
        safe_corpus = [toks if toks else ["_empty_"] for toks in self._tokenized]
        self._bm25 = BM25Okapi(safe_corpus) if safe_corpus else None
        self._index_built = True

    def search(
        self,
        queries: list[str],
        *,
        top_k: int = 8,
        window_neighbors: int = 1,
    ) -> list[dict[str, Any]]:
        self._ensure_index()
        if not self.paragraphs or not queries or self._bm25 is None:
            return []

        scores = [0.0] * len(self.paragraphs)
        exact_hits = [False] * len(self.paragraphs)
        q_lowers = [q.strip().lower() for q in queries if q and q.strip()]

        for q in q_lowers:
            q_toks = tokenize_search_terms(q)
            if q_toks:
                bm_scores = self._bm25.get_scores(q_toks)
                for idx, sc in enumerate(bm_scores):
                    if sc > scores[idx]:
                        scores[idx] = float(sc)
            for idx, para in enumerate(self.paragraphs):
                if q in para.text.lower():
                    exact_hits[idx] = True
                    scores[idx] += 5.0

        ranked = [
            idx
            for idx in range(len(self.paragraphs))
            if scores[idx] > 0.0 or exact_hits[idx]
        ]
        # Prefer body pages on equal/close relevance while preserving strong hits from omitted/appendix pages
        ranked.sort(
            key=lambda i: (
                exact_hits[i],
                scores[i] + (1.0 if self._source_zones[i] == "body" else 0.0),
                self._source_zones[i] == "body",
            ),
            reverse=True,
        )
        selected = ranked[:top_k]

        # Expand each hit with ±window_neighbors within the same source zone, merging overlaps in document order
        covered: set[int] = set()
        results: list[dict[str, Any]] = []
        for hit_idx in selected:
            if hit_idx in covered:
                continue
            hit_zone = self._source_zones[hit_idx]
            lo = hit_idx
            while lo > max(0, hit_idx - window_neighbors) and self._source_zones[lo - 1] == hit_zone:
                lo -= 1
            hi = hit_idx
            while hi < min(len(self.paragraphs) - 1, hit_idx + window_neighbors) and self._source_zones[hi + 1] == hit_zone:
                hi += 1
            for j in range(lo, hi + 1):
                covered.add(j)
            window_paras = self.paragraphs[lo : hi + 1]
            results.append(
                {
                    "page": self.paragraphs[hit_idx].page,
                    "section": self.paragraphs[hit_idx].section,
                    "source": hit_zone,
                    "score": round(scores[hit_idx], 3),
                    "exact_match": exact_hits[hit_idx],
                    "markdown": "\n\n".join(p.text for p in window_paras),
                }
            )
        return results


def _box_text(box: dict[str, Any]) -> str:
    lines: list[str] = []
    for tl in box.get("textlines") or []:
        spans = tl.get("spans") or []
        txt = "".join(str(sp.get("text") or "") for sp in spans).strip()
        if txt:
            lines.append(txt)
    return " ".join(lines).strip()


def _extract_visual_regions_from_layout_json(layout_json: dict[str, Any]) -> list[VisualRegionItem]:
    regions: list[VisualRegionItem] = []
    for pg in layout_json.get("pages") or []:
        p_num = int(pg.get("page_number") or 0)
        if p_num <= 0:
            continue
        boxes = pg.get("boxes") or []
        captions: list[tuple[tuple[float, float, float, float], str]] = []
        for b in boxes:
            if b.get("boxclass") == "caption":
                txt = _box_text(b)
                if txt:
                    captions.append(((b["x0"], b["y0"], b["x1"], b["y1"]), txt))
        pic_idx = 0
        tbl_idx = 0
        for b in boxes:
            cls = b.get("boxclass")
            if cls not in {"picture", "table"}:
                continue
            x0, y0, x1, y1 = float(b["x0"]), float(b["y0"]), float(b["x1"]), float(b["y1"])
            if (x1 - x0) < 35.0 or (y1 - y0) < 25.0:
                continue
            # Pair with nearest caption by vertical gap + horizontal overlap
            best_cap = ""
            best_dist = 1e9
            for (cx0, cy0, cx1, cy1), ctxt in captions:
                h_overlap = max(0.0, min(x1, cx1) - max(x0, cx0))
                if h_overlap <= 0.0 and abs((x0 + x1) / 2 - (cx0 + cx1) / 2) > 220.0:
                    continue
                v_gap = min(abs(cy0 - y1), abs(y0 - cy1))
                if v_gap < best_dist and v_gap <= 140.0:
                    best_dist = v_gap
                    best_cap = ctxt
            if cls == "picture":
                pic_idx += 1
                rid = f"FIG_p{p_num}_{pic_idx}"
            else:
                tbl_idx += 1
                rid = f"TBL_p{p_num}_{tbl_idx}"
            regions.append(
                VisualRegionItem(
                    region_id=rid,
                    kind=cls,
                    page=p_num,
                    bbox=[round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                    caption=best_cap,
                )
            )
    return regions


def _render_selected_pages_markdown(pdf_path: Path, page_numbers_1based: list[int]) -> dict[int, str]:
    """Render specific 1-based pages with `pymupdf4llm` layout (with safe fallback)."""
    zero_based = sorted({p - 1 for p in page_numbers_1based if p >= 1})
    if not zero_based:
        return {}
    doc = pymupdf.open(pdf_path)
    try:
        valid_pages = [p for p in zero_based if p < len(doc)]
        if not valid_pages:
            return {}
        try:
            chunks = pymupdf4llm.to_markdown(
                doc,
                pages=valid_pages,
                header=False,
                footer=False,
                use_ocr=False,
                page_chunks=True,
                show_progress=False,
            )
            return {int(c["metadata"]["page_number"]): str(c["text"]) for c in chunks}
        except Exception:
            return {p + 1: doc[p].get_text("text", sort=True) for p in valid_pages}
    finally:
        doc.close()


_LIKELY_REF_BULLET_RE = re.compile(
    r"^(?:[-*+•]\s+|\[\d{1,4}\]\s+).*\b(?:19|20)\d{2}[a-z]?\b"
)


def _extract_reference_items_from_pages(
    pages: list[ParsedPage],
) -> tuple[list[int], list[tuple[int, str]], str]:
    """Identify references pages, split bullet/numbered items, and assemble clean body Markdown."""
    in_refs = False
    ref_pages: list[int] = []
    ref_items: list[tuple[int, str]] = []
    body_parts: list[str] = []

    for pg in pages:
        lines = pg.markdown.splitlines()
        has_ref_heading_on_page = any(_REF_HEADING_RE.match(ln.strip()) for ln in lines)
        body_lines: list[str] = []
        ref_lines: list[str] = []
        page_had_refs = False

        for line in lines:
            stripped = line.strip()
            if not in_refs and _REF_HEADING_RE.match(stripped):
                in_refs = True
                page_had_refs = True
                continue
            if in_refs and _is_appendix_heading(stripped):
                in_refs = False
                body_lines.append(line)
                continue
            # Handle 2-column ACL transition pages where right-column ref bullets precede `## References`
            if not in_refs and has_ref_heading_on_page and _LIKELY_REF_BULLET_RE.match(stripped):
                page_had_refs = True
                ref_lines.append(line)
                continue
            if in_refs:
                page_had_refs = True
                ref_lines.append(line)
            else:
                body_lines.append(line)

        if page_had_refs:
            pg.is_references_page = True
            ref_pages.append(pg.page_num)
            _append_parsed_ref_lines(ref_items, pg.page_num, ref_lines)

        body_chunk = "\n".join(body_lines).strip()
        if body_chunk:
            body_parts.append(f"--- Page {pg.page_num} ---\n{body_chunk}")

    return ref_pages, ref_items, "\n\n".join(body_parts)


def _append_parsed_ref_lines(
    out: list[tuple[int, str]],
    page_num: int,
    ref_lines: list[str],
) -> None:
    """Split Markdown references lines into individual bibliography items."""
    bullet_or_num_re = re.compile(r"^(?:[-*+•]\s+|\[\d{1,4}\]\s+|\d{1,4}[.)]\s+)")
    acc: list[str] = []

    def flush() -> None:
        nonlocal acc
        text = " ".join(s.strip() for s in acc if s.strip()).strip()
        text = re.sub(r"^(?:[-*+•]\s+)", "", text)
        if text:
            # Check if this first item on a new page is actually a continuation tail
            if (
                out
                and out[-1][0] == page_num - 1
                and not bullet_or_num_re.match(acc[0].strip())
                and not re.match(r"^[A-Z][A-Za-z'’\-]+,\s+[A-Z]", text)
                and not out[-1][1].rstrip().endswith((".", ")", "/"))
            ):
                prev_p, prev_t = out[-1]
                out[-1] = (prev_p, f"{prev_t} {text}")
            else:
                out.append((page_num, text))
        acc = []

    for raw in ref_lines:
        s = raw.strip()
        if not s:
            flush()
            continue
        if bullet_or_num_re.match(s):
            flush()
            acc = [s]
        else:
            acc.append(s)
    flush()


def _build_outline_and_paragraphs(
    pages: list[ParsedPage],
) -> tuple[list[SectionOutlineItem], list[ParagraphUnit]]:
    outline: list[SectionOutlineItem] = []
    paragraphs: list[ParagraphUnit] = []
    curr_section = "Front Matter"
    sec_counter = 0
    para_counter = 0

    for pg in pages:
        if pg.is_references_page:
            continue
        chunks = re.split(r"\n\s*\n", pg.markdown)
        for chunk in chunks:
            cleaned = chunk.strip()
            if not cleaned:
                continue
            first_line = cleaned.splitlines()[0].strip()
            hm = _MD_HEADING_RE.match(first_line) or _BOLD_HEADING_RE.match(first_line)
            if hm and len(first_line) <= 120:
                title = re.sub(r"[*_`]+", "", hm.group(hm.lastindex or 1)).strip()
                if title and not _REF_HEADING_RE.match(title):
                    if outline:
                        outline[-1].page_end = max(outline[-1].page_end, pg.page_num)
                    sec_counter += 1
                    curr_section = title
                    outline.append(
                        SectionOutlineItem(
                            section_id=f"SEC_{sec_counter:02d}",
                            title=title,
                            page_start=pg.page_num,
                            page_end=pg.page_num,
                        )
                    )
                    rest = "\n".join(cleaned.splitlines()[1:]).strip()
                    if not rest:
                        continue
                    cleaned = rest
            para_counter += 1
            paragraphs.append(
                ParagraphUnit(
                    paragraph_id=f"P_p{pg.page_num}_{para_counter:04d}",
                    page=pg.page_num,
                    section=curr_section,
                    text=cleaned,
                )
            )

    if outline:
        last_body_page = max((p.page_num for p in pages if not p.is_references_page), default=len(pages))
        outline[-1].page_end = max(outline[-1].page_end, last_body_page)
    return outline, paragraphs


def parse_pdf_document(
    pdf_path: Path | str,
    *,
    work_id: str,
    version_id: str,
    long_doc_page_threshold: int = 45,
) -> ParsedPaperDocument:
    """Parse a PDF into both clean reading Markdown and frozen `norm-v2` audit pages."""
    path = Path(pdf_path)
    _, content_sha256, raw_pypdf_pages = extract_raw_pages_from_pdf(path)
    audit_pages = normalize_document_pages(raw_pypdf_pages, normalizer_version=NORMALIZER_VERSION)

    doc = pymupdf.open(path)
    try:
        npages = len(doc)
        parsed_pages: list[ParsedPage] = []
        visual_regions: list[VisualRegionItem] = []
        parse_mode: Literal[
            "pymupdf4llm_layout",
            "pymupdf4llm_basic",
            "pymupdf_hybrid_long",
            "pymupdf_text_fallback",
        ]

        if npages <= long_doc_page_threshold:
            try:
                layout_doc = _doc_layout.parse_document(
                    doc,
                    use_ocr=False,
                    show_progress=False,
                    force_text=True,
                )
                md_chunks = layout_doc.to_markdown(
                    header=False,
                    footer=False,
                    page_chunks=True,
                    show_progress=False,
                )
                layout_json = json.loads(layout_doc.to_json())
                visual_regions = _extract_visual_regions_from_layout_json(layout_json)
                for idx, chunk in enumerate(md_chunks):
                    md_text = str(chunk.get("text") or "")
                    parsed_pages.append(
                        ParsedPage(
                            page_num=idx + 1,
                            markdown=md_text,
                            token_count=count_tokens(md_text),
                            used_layout=True,
                        )
                    )
                parse_mode = "pymupdf4llm_layout"
            except Exception:
                # Fallback 1: pymupdf4llm without GNN layout (avoids malformed link bugs like W3101652466)
                try:
                    pymupdf4llm.use_layout(False)
                    md_chunks = pymupdf4llm.to_markdown(
                        doc,
                        page_chunks=True,
                        show_progress=False,
                    )
                    for idx, chunk in enumerate(md_chunks):
                        md_text = str(chunk.get("text") or "")
                        parsed_pages.append(
                            ParsedPage(
                                page_num=idx + 1,
                                markdown=md_text,
                                token_count=count_tokens(md_text),
                                used_layout=False,
                            )
                        )
                    parse_mode = "pymupdf4llm_basic"
                except Exception:
                    for idx in range(npages):
                        txt = doc[idx].get_text("text", sort=True)
                        parsed_pages.append(
                            ParsedPage(
                                page_num=idx + 1,
                                markdown=txt,
                                token_count=count_tokens(txt),
                                used_layout=False,
                            )
                        )
                    parse_mode = "pymupdf_text_fallback"
                finally:
                    if pymupdf._layout_available():
                        pymupdf4llm.use_layout(True)
        else:
            # Hybrid fast path for monographs/surveys (>45 pages): fast PyMuPDF text scan first,
            # then upgrade front matter + detected References pages via `pymupdf4llm` layout.
            raw_fast_pages = [doc[i].get_text("text", sort=True) for i in range(npages)]
            ref_start_idx: int | None = None
            for idx, txt in enumerate(raw_fast_pages):
                for ln in txt.splitlines()[:12]:
                    if _REF_HEADING_RE.match(ln.strip()):
                        ref_start_idx = idx
                        break
                if ref_start_idx is not None:
                    break
            upgrade_pages: list[int] = [1, 2]
            if ref_start_idx is not None:
                # Upgrade up to 25 bibliography pages for crisp bulleted reference extraction
                upgrade_pages.extend(range(ref_start_idx + 1, min(npages, ref_start_idx + 26) + 1))
            upgraded_map = _render_selected_pages_markdown(path, upgrade_pages)
            for idx in range(npages):
                p_num = idx + 1
                md_text = upgraded_map.get(p_num, raw_fast_pages[idx])
                parsed_pages.append(
                    ParsedPage(
                        page_num=p_num,
                        markdown=md_text,
                        token_count=count_tokens(md_text),
                        used_layout=(p_num in upgraded_map),
                    )
                )
            parse_mode = "pymupdf_hybrid_long"
    finally:
        doc.close()

    ref_pages, raw_ref_items, body_md = _extract_reference_items_from_pages(parsed_pages)
    outline, paragraphs = _build_outline_and_paragraphs(parsed_pages)
    total_tokens = sum(p.token_count for p in parsed_pages)
    body_tokens = count_tokens(body_md)

    return ParsedPaperDocument(
        work_id=work_id,
        version_id=version_id,
        content_sha256=content_sha256,
        pdf_path=str(path),
        parse_mode=parse_mode,
        page_count=len(parsed_pages),
        pages=parsed_pages,
        references_pages=ref_pages,
        raw_reference_items=raw_ref_items,
        outline=outline,
        visual_regions=visual_regions,
        paragraphs=paragraphs,
        body_markdown=body_md,
        body_tokens=body_tokens,
        total_tokens=total_tokens,
        audit_pages=audit_pages,
    )


def get_pymupdf_renderer_metadata() -> dict[str, str]:
    ver = getattr(pymupdf, "__version__", None) or str(getattr(pymupdf, "version", ("unknown",))[0])
    return {"renderer": "pymupdf", "renderer_version": str(ver)}


def render_visual_region(
    pdf_path: Path | str,
    *,
    page: int,
    bbox: list[float],
    dpi: int = 150,
    associated_caption: str | None = None,
) -> tuple[bytes, EvidenceLocator]:
    """Deterministically crop a PDF region to PNG and build an auditable `EvidenceLocator`."""
    if len(bbox) != 4:
        raise ValueError(f"Expected 4 bbox coordinates, got {bbox!r}")
    norm_bbox = [round(float(v), 2) for v in bbox]
    x0, y0, x1, y1 = norm_bbox
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid empty/inverted bbox: {norm_bbox}")

    doc = pymupdf.open(str(pdf_path))
    try:
        if not (1 <= page <= len(doc)):
            raise ValueError(f"Visual region page {page} out of range 1..{len(doc)}")
        pg = doc[page - 1]
        rect = pymupdf.Rect(x0, y0, x1, y1) & pg.rect
        if rect.is_empty:
            raise ValueError(f"Clipped bbox {norm_bbox} is empty on page {page}")
        pix = pg.get_pixmap(clip=rect, dpi=dpi)
        png_bytes = pix.tobytes("png")
    finally:
        doc.close()

    region_sha = hashlib.sha256(png_bytes).hexdigest()
    locator = EvidenceLocator(
        kind="pdf_visual_region",
        page=page,
        bbox=norm_bbox,
        render_dpi=dpi,
        region_sha256=region_sha,
        associated_caption=associated_caption,
    )
    return png_bytes, locator


def _arxiv_yymm_to_month_range(yy: str, mm: str) -> tuple[str, str] | None:
    yr = 2000 + int(yy)
    mo = int(mm)
    if not (1 <= mo <= 12):
        return None
    last_day = 31 if mo in {1, 3, 5, 7, 8, 10, 12} else (30 if mo in {4, 6, 9, 11} else (29 if yr % 4 == 0 else 28))
    return f"{yr:04d}-{mo:02d}-01", f"{yr:04d}-{mo:02d}-{last_day:02d}"


def extract_version_and_date(
    first_page_text: str,
    *,
    source_url: str | None = None,
    fallback_year: int | None = None,
) -> tuple[str, Literal["preprint", "published", "unknown"], DateRange]:
    """Single canonical extractor for PDF version label, publication stage, and conservative DateRange."""
    # Scan the entire first page because rotated vertical arXiv margin stamps often appear at the end of pypdf's page-1 stream.
    head = first_page_text or ""
    url = source_url or ""

    # 1. Explicit page-1 arXiv stamp
    m_arxiv = _ARXIV_STAMP_RE.search(head)
    if m_arxiv:
        aid, ver, day_s, mon_s, yr_s = m_arxiv.groups()
        ver_label = f"arXiv:{aid}{ver or ''}"
        if day_s and mon_s and yr_s:
            mo = _MONTH_NAME_TO_NUM.get(mon_s.lower()[:3])
            if mo:
                iso = f"{int(yr_s):04d}-{mo:02d}-{int(day_s):02d}"
                return ver_label, "preprint", DateRange(date_from=iso, date_to=iso, date_basis="submission_history")
        ym = _arxiv_yymm_to_month_range(aid[:2], aid[2:4])
        if ym:
            return ver_label, "preprint", DateRange(date_from=ym[0], date_to=ym[1], date_basis="month_bound")

    # 2. Conference/proceedings date range on page 1
    m_cross = _PROC_CROSS_MONTH_RE.search(head)
    if m_cross:
        m1, d1, m2, d2, yr = m_cross.groups()
        mo1 = _MONTH_NAME_TO_NUM.get(m1.lower()[:3])
        mo2 = _MONTH_NAME_TO_NUM.get(m2.lower()[:3])
        if mo1 and mo2:
            return (
                f"published:{yr}",
                "published",
                DateRange(
                    date_from=f"{int(yr):04d}-{mo1:02d}-{int(d1):02d}",
                    date_to=f"{int(yr):04d}-{mo2:02d}-{int(d2):02d}",
                    date_basis="proceedings_month",
                ),
            )
    m_same = _PROC_SAME_MONTH_RE.search(head)
    if m_same:
        m1, d1, d2, yr = m_same.groups()
        mo1 = _MONTH_NAME_TO_NUM.get(m1.lower()[:3])
        if mo1:
            end_d = int(d2) if d2 else int(d1)
            return (
                f"published:{yr}",
                "published",
                DateRange(
                    date_from=f"{int(yr):04d}-{mo1:02d}-{int(d1):02d}",
                    date_to=f"{int(yr):04d}-{mo1:02d}-{end_d:02d}",
                    date_basis="proceedings_month",
                ),
            )

    # 3. arXiv URL fallback
    m_full_url = re.search(r"arxiv\.org/(?:pdf|abs)/(\d{4}\.\d{4,5}(?:v\d+)?)", url, re.IGNORECASE)
    if m_full_url:
        full_aid = m_full_url.group(1)
        ym = _arxiv_yymm_to_month_range(full_aid[:2], full_aid[2:4])
        if ym:
            return f"arXiv:{full_aid}", "preprint", DateRange(date_from=ym[0], date_to=ym[1], date_basis="month_bound")
    m_url = _ARXIV_YYMM_RE.search(url)
    if m_url:
        yy, mm, ver = m_url.groups()
        ym = _arxiv_yymm_to_month_range(yy, mm)
        if ym:
            return f"arXiv:{yy}{mm}{ver or ''}", "preprint", DateRange(date_from=ym[0], date_to=ym[1], date_basis="month_bound")

    # 4. Fallback year
    if fallback_year:
        stage: Literal["preprint", "published", "unknown"] = (
            "preprint" if "arxiv.org" in url.lower() else "published"
        )
        return (
            f"{stage}:{fallback_year}",
            stage,
            DateRange(
                date_from=f"{fallback_year:04d}-01-01",
                date_to=f"{fallback_year:04d}-12-31",
                date_basis="year_bound",
            ),
        )
    return "unknown", "unknown", DateRange(date_from=None, date_to=None, date_basis="unknown")
