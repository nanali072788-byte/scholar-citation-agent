"""Calibrated token accounting, section-aware BM25 retrieval, and Level B/C PDF layout tools (`agent/retrieval`).

Implements P4 document understanding & retrieval capabilities without mutating Level A `norm-v2`
character coordinates or page SHA-256 hashes:
1. `CalibratedTokenEstimator`: Single unified token estimator calibrated from real gateway `usage`.
2. `DocumentSearchIndex`: Deterministic zero-network section-aware Okapi BM25 + exact alias/marker
   search over sentences, captions, and footnotes, with dual `max_items` + `max_return_tokens`
   cursor pagination.
3. `extract_level_b_layout_overlay`: Lightweight deterministic PyMuPDF (`pymupdf`) layout overlay
   extracting bounding boxes, figure/table regions, structured tables, and footnotes per 1-based page.
4. `render_pdf_visual_region`: Level C selective cropped-region PNG renderer producing deterministic
   `region_sha256` and `EvidenceLocator(kind="pdf_visual_region", ...)` for multimodal verification.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from pydantic import Field

from .reading import IndexedSentence, ParsedDocumentIndex
from .schemas import EvidenceLocator, StrictModel

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*|[\u4e00-\u9fff]", re.IGNORECASE)
_FIGURE_CAPTION_RE = re.compile(r"^\s*(?:Fig(?:ure)?\.?\s*\d+|Table\s*\d+|Tab\.?\s*\d+)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Unified Usage-Calibrated Token Estimator
# ---------------------------------------------------------------------------


class CalibratedTokenEstimator:
    """Single unified serialized-payload token estimator with EWMA real-usage calibration."""

    def __init__(self, initial_scale: float = 1.0) -> None:
        self._scale: float = max(0.5, min(2.5, float(initial_scale)))
        self._observations: int = 0

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def observations(self) -> int:
        return self._observations

    def raw_estimate(self, payload: Any) -> int:
        text = (
            payload
            if isinstance(payload, str)
            else json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
        cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other_chars = len(text) - cjk_chars
        return max(1, int(cjk_chars / 1.5 + other_chars / 3.8))

    def estimate(self, payload: Any) -> int:
        return max(1, int(math.ceil(self.raw_estimate(payload) * self._scale)))

    def calibrate_from_usage(
        self, estimated_tokens: int, actual_prompt_tokens: int
    ) -> float:
        """Update EWMA scale factor from observed gateway `prompt_tokens`."""
        if estimated_tokens <= 0 or actual_prompt_tokens <= 0:
            return self._scale
        ratio = max(0.5, min(2.5, actual_prompt_tokens / float(estimated_tokens)))
        alpha = 0.35 if self._observations > 0 else 0.5
        self._scale = (1.0 - alpha) * self._scale + alpha * ratio
        self._observations += 1
        return self._scale


DEFAULT_TOKEN_ESTIMATOR = CalibratedTokenEstimator()


# ---------------------------------------------------------------------------
# 2. Section-Aware Okapi BM25 + Exact Alias/Citation-Marker Search Index
# ---------------------------------------------------------------------------


def _tokenize_for_bm25(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text or "")]


class SearchHitItem(StrictModel):
    material_id: str
    kind: str  # "sentence" | "caption" | "footnote"
    page: int = Field(ge=1)
    section: str = "body"
    score: float
    exact_match: bool = False
    text: str


class PaginatedSearchResult(StrictModel):
    query: str
    total_hits: int
    offset: int
    returned_count: int
    has_more: bool
    next_cursor: int | None = None
    estimated_tokens: int = 0
    hits: list[SearchHitItem] = Field(default_factory=list)


class DocumentSearchIndex:
    """Deterministic section-aware Okapi BM25 + exact-phrase index over a `ParsedDocumentIndex`."""

    def __init__(self, doc: ParsedDocumentIndex, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.doc = doc
        self.k1 = k1
        self.b = b
        self._items: list[tuple[str, str, int, str, str, list[str], Counter[str]]] = []
        self._df: Counter[str] = Counter()

        for s in doc.sentences:
            toks = _tokenize_for_bm25(f"{s.section} {s.text}")
            tf = Counter(toks)
            self._items.append((s.sentence_id, "sentence", s.page, s.section, s.text, toks, tf))
            for t in tf:
                self._df[t] += 1

        for c in doc.captions:
            toks = _tokenize_for_bm25(f"{c.section} {c.text}")
            tf = Counter(toks)
            self._items.append((c.caption_id, "caption", c.page, c.section, c.text, toks, tf))
            for t in tf:
                self._df[t] += 1

        for fn in doc.footnotes:
            toks = _tokenize_for_bm25(fn.text)
            tf = Counter(toks)
            self._items.append((fn.footnote_id, "footnote", fn.page, "footnote", fn.text, toks, tf))
            for t in tf:
                self._df[t] += 1

        self._n_docs = max(1, len(self._items))
        self._avgdl = (
            sum(len(it[5]) for it in self._items) / float(self._n_docs)
            if self._items
            else 1.0
        )

    def search(
        self,
        queries: Sequence[str] | str,
        *,
        section_filter: str | None = None,
        offset: int = 0,
        max_items: int = 20,
        max_return_tokens: int = 2500,
        estimator: CalibratedTokenEstimator = DEFAULT_TOKEN_ESTIMATOR,
    ) -> PaginatedSearchResult:
        q_list = [queries] if isinstance(queries, str) else [q for q in queries if q and q.strip()]
        joined_query = " | ".join(q_list)
        if not q_list:
            return PaginatedSearchResult(
                query="", total_hits=0, offset=0, returned_count=0, has_more=False
            )

        q_lowers = [q.strip().lower() for q in q_list]
        q_tokens = list(dict.fromkeys(tok for q in q_list for tok in _tokenize_for_bm25(q)))
        sec_filter_low = section_filter.strip().lower() if section_filter else None

        scored: list[SearchHitItem] = []
        for mid, kind, page, section, text, toks, tf in self._items:
            if sec_filter_low and sec_filter_low not in section.lower():
                continue
            text_low = text.lower()
            exact = any(ql in text_low for ql in q_lowers)
            dl = max(1, len(toks))
            bm25 = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq <= 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))
                bm25 += idf * (freq * (self.k1 + 1.0)) / (
                    freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                )
            if exact:
                bm25 += 4.0
            if kind == "caption" and (exact or bm25 > 0.0):
                bm25 += 0.5
            if bm25 > 0.0:
                scored.append(
                    SearchHitItem(
                        material_id=mid,
                        kind=kind,
                        page=page,
                        section=section,
                        score=round(bm25, 4),
                        exact_match=exact,
                        text=text,
                    )
                )

        scored.sort(key=lambda h: (-int(h.exact_match), -h.score, h.page, h.material_id))
        total = len(scored)
        start = max(0, offset)
        selected: list[SearchHitItem] = []
        used_toks = 0
        for hit in scored[start:]:
            if len(selected) >= max_items:
                break
            item_toks = estimator.estimate(hit.model_dump()) + 4
            if selected and (used_toks + item_toks) > max_return_tokens:
                break
            selected.append(hit)
            used_toks += item_toks

        next_idx = start + len(selected)
        has_more = next_idx < total
        return PaginatedSearchResult(
            query=joined_query,
            total_hits=total,
            offset=start,
            returned_count=len(selected),
            has_more=has_more,
            next_cursor=next_idx if has_more else None,
            estimated_tokens=used_toks,
            hits=selected,
        )


def paginate_sentences_with_token_budget(
    sentences: Sequence[IndexedSentence],
    *,
    offset: int = 0,
    max_items: int = 20,
    max_return_tokens: int = 2500,
    visible_ids: set[str] | None = None,
    estimator: CalibratedTokenEstimator = DEFAULT_TOKEN_ESTIMATOR,
) -> dict[str, Any]:
    """Paginate sentences under BOTH item-count and token-budget ceilings without duplicating visible text."""
    vis = visible_ids or set()
    total = len(sentences)
    start = max(0, offset)
    items: list[dict[str, Any]] = []
    used_toks = 0
    newly_delivered_ids: list[str] = []

    for sent in sentences[start:]:
        if len(items) >= max_items:
            break
        already_visible = sent.sentence_id in vis
        entry = {
            "sentence_id": sent.sentence_id,
            "page": sent.page,
            "section": sent.section,
            "text": (
                f"[ALREADY_VISIBLE_IN_CURRENT_CONTEXT:{sent.sentence_id}]"
                if already_visible
                else sent.text
            ),
        }
        entry_toks = estimator.estimate(entry) + 4
        if items and (used_toks + entry_toks) > max_return_tokens:
            break
        items.append(entry)
        used_toks += entry_toks
        if not already_visible:
            newly_delivered_ids.append(sent.sentence_id)

    next_idx = start + len(items)
    has_more = next_idx < total
    return {
        "total_matching_sentences": total,
        "offset": start,
        "returned_count": len(items),
        "has_more": has_more,
        "next_cursor": next_idx if has_more else None,
        "estimated_tokens": used_toks,
        "newly_delivered_sentence_ids": newly_delivered_ids,
        "sentences": items,
    }


# ---------------------------------------------------------------------------
# 3. Level B PyMuPDF Layout Overlay & Level C Selective Visual Region Renderer
# ---------------------------------------------------------------------------


class LayoutBlockOverlay(StrictModel):
    block_id: str
    page: int = Field(ge=1)
    kind: str  # "caption" | "table" | "footnote" | "figure_region"
    bbox: list[float]
    text: str


class LevelBLayoutOverlay(StrictModel):
    pdf_sha256: str
    page_count: int = Field(ge=0)
    captions: list[LayoutBlockOverlay] = Field(default_factory=list)
    tables: list[LayoutBlockOverlay] = Field(default_factory=list)
    footnotes: list[LayoutBlockOverlay] = Field(default_factory=list)
    figure_regions: list[LayoutBlockOverlay] = Field(default_factory=list)


def get_pymupdf_renderer_metadata() -> dict[str, str]:
    """Return deterministic PyMuPDF renderer name and version metadata for visual evidence auditing."""
    import pymupdf

    ver = str(getattr(pymupdf, "__version__", None) or getattr(pymupdf, "VersionBind", "unknown"))
    return {"renderer": "pymupdf", "renderer_version": ver}


def extract_level_b_layout_overlay(
    pdf_path: Path | str,
    *,
    max_table_scan_pages: int = 40,
) -> LevelBLayoutOverlay:
    """Extract auxiliary Level B bounding-box blocks (captions, tables, footnotes, figures) via PyMuPDF.

    Strictly read-only overlay; never alters Level A `norm-v2` page text or character offsets.
    """
    import pymupdf

    path = Path(pdf_path)
    pdf_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    doc = pymupdf.open(path)
    captions: list[LayoutBlockOverlay] = []
    tables: list[LayoutBlockOverlay] = []
    footnotes: list[LayoutBlockOverlay] = []
    figures: list[LayoutBlockOverlay] = []

    try:
        page_count = len(doc)
        for p_idx in range(page_count):
            page = doc[p_idx]
            p_num = p_idx + 1
            rect = page.rect
            page_h = max(1.0, float(rect.height))

            # Text blocks with bounding boxes
            for b_idx, blk in enumerate(page.get_text("blocks")):
                x0, y0, x1, y1, txt = blk[0], blk[1], blk[2], blk[3], str(blk[4] or "").strip()
                if not txt:
                    continue
                bbox = [round(float(x0), 2), round(float(y0), 2), round(float(x1), 2), round(float(y1), 2)]
                if _FIGURE_CAPTION_RE.match(txt):
                    captions.append(
                        LayoutBlockOverlay(
                            block_id=f"LVB_CAP_p{p_num}_{b_idx}",
                            page=p_num,
                            kind="caption",
                            bbox=bbox,
                            text=re.sub(r"\s+", " ", txt)[:600],
                        )
                    )
                elif y0 >= page_h * 0.82 and ("http" in txt.lower() or re.match(r"^\d+\s+", txt)):
                    footnotes.append(
                        LayoutBlockOverlay(
                            block_id=f"LVB_FN_p{p_num}_{b_idx}",
                            page=p_num,
                            kind="footnote",
                            bbox=bbox,
                            text=re.sub(r"\s+", " ", txt)[:500],
                        )
                    )

            # Embedded raster/vector image bounding boxes as candidate figure regions
            for img_idx, img_info in enumerate(page.get_image_info(xrefs=False)):
                ib = img_info.get("bbox")
                if ib and len(ib) == 4:
                    w = float(ib[2]) - float(ib[0])
                    h = float(ib[3]) - float(ib[1])
                    if w >= 60.0 and h >= 40.0:
                        figures.append(
                            LayoutBlockOverlay(
                                block_id=f"LVB_FIG_p{p_num}_{img_idx}",
                                page=p_num,
                                kind="figure_region",
                                bbox=[round(float(v), 2) for v in ib],
                                text=f"Figure image region on page {p_num}",
                            )
                        )

            # Lightweight deterministic table finder when supported by PyMuPDF
            if p_num <= max_table_scan_pages:
                try:
                    finder = page.find_tables()
                    for t_idx, tbl in enumerate(finder.tables or []):
                        tb = list(tbl.bbox)
                        rows = tbl.extract() or []
                        flat = " | ".join(
                            " ; ".join(str(cell or "").strip() for cell in row)
                            for row in rows[:8]
                        )
                        if flat.strip():
                            tables.append(
                                LayoutBlockOverlay(
                                    block_id=f"LVB_TBL_p{p_num}_{t_idx}",
                                    page=p_num,
                                    kind="table",
                                    bbox=[round(float(v), 2) for v in tb],
                                    text=re.sub(r"\s+", " ", flat)[:800],
                                )
                            )
                except Exception:
                    pass
    finally:
        doc.close()

    return LevelBLayoutOverlay(
        pdf_sha256=pdf_sha,
        page_count=page_count,
        captions=captions,
        tables=tables,
        footnotes=footnotes,
        figure_regions=figures,
    )


def render_pdf_visual_region(
    pdf_path: Path | str,
    *,
    page: int,
    bbox: Sequence[float],
    dpi: int = 150,
    associated_caption: str | None = None,
) -> tuple[bytes, EvidenceLocator]:
    """Render an exact cropped PDF region to PNG and build a deterministic `pdf_visual_region` locator."""
    import pymupdf

    if page < 1 or len(bbox) != 4:
        raise ValueError("render_pdf_visual_region requires 1-based page and 4-element bbox")
    rounded_bbox = [round(float(v), 2) for v in bbox]
    if rounded_bbox[2] <= rounded_bbox[0] or rounded_bbox[3] <= rounded_bbox[1]:
        raise ValueError(f"Invalid bbox {rounded_bbox}: require x1 > x0 and y1 > y0")
    path = Path(pdf_path)
    doc = pymupdf.open(path)
    try:
        if page > len(doc):
            raise ValueError(f"Page {page} out of range (1..{len(doc)})")
        pg = doc[page - 1]
        clip = pymupdf.Rect(
            rounded_bbox[0], rounded_bbox[1], rounded_bbox[2], rounded_bbox[3]
        )
        pix = pg.get_pixmap(dpi=dpi, clip=clip)
        png_bytes = pix.tobytes("png")
    finally:
        doc.close()

    reg_sha = hashlib.sha256(png_bytes).hexdigest()
    locator = EvidenceLocator(
        kind="pdf_visual_region",
        page=page,
        bbox=rounded_bbox,
        render_dpi=dpi,
        region_sha256=reg_sha,
        associated_caption=associated_caption,
    )
    return png_bytes, locator
