"""LangExtract-inspired deterministic quote-to-coordinate grounder (`agent/grounding.py`).

Bridges the clean Markdown reading view (`pymupdf4llm`) back to exact frozen
`norm-v2` character intervals `[char_start, char_end)` and `page_text_sha256`
so the LLM never needs to cite synthetic internal sentence/reference IDs while
every exported evidence item remains 100% byte-verifiable by `audit-snapshot`.

Alignment cascade:
1. Exact ASCII-folded word-token subsequence match.
2. Tight-kerning exact alphanumeric alignment (solves `pypdf` glued text such as
   `hasbecomethepredominantform...Younget al., 2010`).
3. LCS / SequenceMatcher token alignment with dual coverage (>=0.72) and span
   density (>=0.48) gates (solves footnote superscripts and minor punctuation drift).
4. RapidFuzz partial alignment on alphanumeric-compacted text (solves combined
   kerning + superscript noise on the hinted page).
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

from .audit_norm import NormalizedDocumentPages
from .contracts import EvidenceLocator

MatchStage = Literal[
    "exact_tokens",
    "exact_alnum_kerning",
    "fuzzy_tokens_lcs",
    "fuzzy_alnum_kerning",
]

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TRAILING_CLOSERS = frozenset({".", ")", "]", '"', "”", ";", ","})


def fold_ascii(text: str) -> str:
    """Fold Unicode diacritics and typographic punctuation to plain ASCII."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    for match in _WORD_RE.finditer(text):
        folded = fold_ascii(match.group(0)).lower()
        if folded:
            spans.append((folded, match.start(), match.end()))
    return spans


def _strip_markdown_syntax(quote: str) -> str:
    """Remove lightweight Markdown emphasis/links/br tags emitted by `pymupdf4llm`."""
    cleaned = quote.replace("<br>", " ").replace("<br/>", " ")
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[*_`]+", "", cleaned)
    cleaned = re.sub(r"^\s*[-•*+]\s+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _expand_span_boundaries(norm_text: str, cs: int, ce: int, raw_quote: str) -> tuple[int, int]:
    """Include immediate matching opening/closing brackets or period when present."""
    q_strip = raw_quote.strip()
    if q_strip.startswith("[") and cs > 0 and norm_text[cs - 1] == "[":
        cs -= 1
    elif q_strip.startswith("(") and cs > 0 and norm_text[cs - 1] == "(":
        cs -= 1
    while ce < len(norm_text) and norm_text[ce] in _TRAILING_CLOSERS:
        if q_strip and q_strip[-1] == norm_text[ce]:
            ce += 1
            break
        if norm_text[ce] in {".", ")", "]"} and ce + 1 <= len(norm_text):
            ce += 1
            if norm_text[ce - 1] == ".":
                break
        else:
            break
    return cs, ce


class GroundedSlice(BaseModel):
    """Exact verified slice inside a frozen `norm-v2` PDF page."""

    model_config = ConfigDict(extra="forbid")

    page: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    page_text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalizer_version: str
    exact_quote: str
    match_stage: MatchStage
    coverage: float = Field(ge=0.0, le=1.0)
    density: float = Field(ge=0.0, le=1.0)

    def to_locator(self, *, section: str | None = None) -> EvidenceLocator:
        return EvidenceLocator(
            kind="pdf_char_range",
            page=self.page,
            section=section,
            char_start=self.char_start,
            char_end=self.char_end,
            normalizer_version=self.normalizer_version,
            page_text_sha256=self.page_text_sha256,
        )


def _align_on_page(
    quote: str,
    *,
    page_num: int,
    norm_text: str,
    page_sha256: str,
    normalizer_version: str,
    allow_fuzzy: bool = True,
    min_coverage: float = 0.72,
    min_density: float = 0.48,
) -> GroundedSlice | None:
    cleaned_quote = _strip_markdown_syntax(quote)
    if not cleaned_quote or not norm_text:
        return None

    q_spans = _tokenize_with_spans(cleaned_quote)
    s_spans = _tokenize_with_spans(norm_text)
    if not q_spans or not s_spans:
        return None

    q_toks = [t for t, _, _ in q_spans]
    s_toks = [t for t, _, _ in s_spans]
    m, n = len(q_toks), len(s_toks)

    # Stage 1: Exact token subsequence match
    if m <= n:
        first_tok = q_toks[0]
        for i in range(n - m + 1):
            if s_toks[i] == first_tok and s_toks[i : i + m] == q_toks:
                cs, ce = _expand_span_boundaries(norm_text, s_spans[i][1], s_spans[i + m - 1][2], cleaned_quote)
                return GroundedSlice(
                    page=page_num,
                    char_start=cs,
                    char_end=ce,
                    page_text_sha256=page_sha256,
                    normalizer_version=normalizer_version,
                    exact_quote=norm_text[cs:ce],
                    match_stage="exact_tokens",
                    coverage=1.0,
                    density=1.0,
                )

    # Stage 2: Tight-kerning exact alphanumeric match
    q_alnum = "".join(q_toks)
    s_char_indices: list[int] = []
    s_alnum_chars: list[str] = []
    for idx, ch in enumerate(norm_text):
        if ch.isalnum():
            folded = fold_ascii(ch).lower()
            for fc in folded:
                if fc.isalnum():
                    s_alnum_chars.append(fc)
                    s_char_indices.append(idx)
    s_alnum = "".join(s_alnum_chars)

    if len(q_alnum) >= 8:
        pos = s_alnum.find(q_alnum)
        if pos >= 0:
            cs = s_char_indices[pos]
            ce = s_char_indices[pos + len(q_alnum) - 1] + 1
            cs, ce = _expand_span_boundaries(norm_text, cs, ce, cleaned_quote)
            return GroundedSlice(
                page=page_num,
                char_start=cs,
                char_end=ce,
                page_text_sha256=page_sha256,
                normalizer_version=normalizer_version,
                exact_quote=norm_text[cs:ce],
                match_stage="exact_alnum_kerning",
                coverage=1.0,
                density=1.0,
            )

    if not allow_fuzzy:
        return None

    # Stage 3: Token SequenceMatcher LCS with coverage + density gates
    if m >= 3:
        matcher = difflib.SequenceMatcher(None, s_toks, q_toks, autojunk=False)
        blocks = [b for b in matcher.get_matching_blocks() if b.size > 0]
        best: tuple[tuple[float, float, int], int, int] | None = None
        for i_start in range(len(blocks)):
            matched = 0
            for i_end in range(i_start, len(blocks)):
                matched += blocks[i_end].size
                s_start = blocks[i_start].a
                s_end = blocks[i_end].a + blocks[i_end].size
                span_len = max(1, s_end - s_start)
                cov = matched / m
                dens = matched / span_len
                if cov >= min_coverage and dens >= min_density:
                    key = (round(cov, 4), round(dens, 4), -span_len)
                    if best is None or key > best[0]:
                        best = (key, s_start, s_end)
        if best is not None:
            (cov, dens, _), s_start, s_end = best
            cs, ce = _expand_span_boundaries(
                norm_text, s_spans[s_start][1], s_spans[s_end - 1][2], cleaned_quote
            )
            return GroundedSlice(
                page=page_num,
                char_start=cs,
                char_end=ce,
                page_text_sha256=page_sha256,
                normalizer_version=normalizer_version,
                exact_quote=norm_text[cs:ce],
                match_stage="fuzzy_tokens_lcs",
                coverage=min(1.0, cov),
                density=min(1.0, dens),
            )

    # Stage 4: Combined tight-kerning + superscript noise fuzzy alnum alignment
    if len(q_alnum) >= 18 and len(s_alnum) >= len(q_alnum):
        alignment = fuzz.partial_ratio_alignment(q_alnum, s_alnum, score_cutoff=88.0)
        if alignment is not None and alignment.dest_end > alignment.dest_start:
            dest_start = max(0, alignment.dest_start)
            dest_end = min(len(s_char_indices), alignment.dest_end)
            if dest_end > dest_start:
                cs = s_char_indices[dest_start]
                ce = s_char_indices[dest_end - 1] + 1
                cs, ce = _expand_span_boundaries(norm_text, cs, ce, cleaned_quote)
                score_frac = round(min(1.0, alignment.score / 100.0), 4)
                return GroundedSlice(
                    page=page_num,
                    char_start=cs,
                    char_end=ce,
                    page_text_sha256=page_sha256,
                    normalizer_version=normalizer_version,
                    exact_quote=norm_text[cs:ce],
                    match_stage="fuzzy_alnum_kerning",
                    coverage=score_frac,
                    density=score_frac,
                )

    return None


def ground_quote(
    quote: str,
    audit_pages: NormalizedDocumentPages,
    *,
    page_hint: int | None = None,
    allow_adjacent_pages: bool = True,
    allow_full_scan_fallback: bool = True,
    allow_fuzzy: bool = True,
    min_coverage: float = 0.72,
    min_density: float = 0.48,
) -> GroundedSlice | None:
    """Deterministically pin a natural quote to an exact `norm-v2` character slice.

    Searches `page_hint` first, optionally adjacent pages (`page_hint ± 1`) when
    `allow_adjacent_pages` is True, and remaining pages when `allow_full_scan_fallback` is True.
    """
    if not quote or not quote.strip() or not audit_pages.pages:
        return None

    total = len(audit_pages.pages)
    candidate_pages: list[int] = []
    if page_hint is not None and 1 <= page_hint <= total:
        candidate_pages.append(page_hint)
        if allow_adjacent_pages:
            if page_hint - 1 >= 1:
                candidate_pages.append(page_hint - 1)
            if page_hint + 1 <= total:
                candidate_pages.append(page_hint + 1)
    if allow_full_scan_fallback or not candidate_pages:
        seen = set(candidate_pages)
        candidate_pages.extend(p for p in range(1, total + 1) if p not in seen)

    # Prefer exact stages on hinted/adjacent pages before accepting fuzzy matches
    fuzzy_fallback: GroundedSlice | None = None
    for idx, p_num in enumerate(candidate_pages):
        snap = audit_pages.pages[p_num - 1]
        res = _align_on_page(
            quote,
            page_num=p_num,
            norm_text=snap.normalized_page_text,
            page_sha256=snap.text_sha256,
            normalizer_version=snap.normalizer_version,
            allow_fuzzy=allow_fuzzy,
            min_coverage=min_coverage,
            min_density=min_density,
        )
        if res is None:
            continue
        if res.match_stage in {"exact_tokens", "exact_alnum_kerning"}:
            return res
        if fuzzy_fallback is None or (res.coverage, res.density) > (
            fuzzy_fallback.coverage,
            fuzzy_fallback.density,
        ):
            fuzzy_fallback = res
        # If we already got a strong fuzzy hit on the exact hinted page, stop early
        if idx == 0 and res.coverage >= 0.85 and res.density >= 0.70:
            return res

    return fuzzy_fallback
