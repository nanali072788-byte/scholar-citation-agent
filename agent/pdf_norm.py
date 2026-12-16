"""Deterministic PDF page normalization (`norm-v2`) with explicit cross-page state (`agent/pdf_norm`).

Pure normalization responsibilities (T2.1):
1. Ligature & C0/DEL control-character cleanup (`_LIGATURES`).
2. Line-wrap dehyphenation preserving compound technical prefixes, acronyms, and capitalized forms.
3. Explicit `PageNormalizationState` carrying cross-page `in_references` state sequentially across
   pages `1..N` so multi-page bibliographies produce deterministic block boundaries, `PageSnapshot`
   `normalized_page_text`, `text_sha256`, and half-open `[char_start, char_end)` slice coordinates.
4. Strictly preserves 100% byte-for-byte compatibility with `NORMALIZER_VERSION = "norm-v2"`.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
import re
from typing import Any, Sequence

from pydantic import Field
from pypdf import PdfReader

from .schemas import PageSnapshot, StrictModel

logging.getLogger("pypdf").setLevel(logging.ERROR)

NORMALIZER_VERSION = "norm-v2"

_CONTROL_CHAR_CLEANUP = {
    code: " "
    for code in [*range(0x00, 0x20), 0x7F]
    if code not in (0x09, 0x0A, 0x0D)
}

_LIGATURES = str.maketrans(
    {
        **_CONTROL_CHAR_CLEANUP,
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",
        "\u2009": " ",
        "\u200b": "",
        "\ufeff": "",
    }
)

# Prefixes where a line-wrap hyphen should be preserved (e.g. `cross-\nattention` -> `cross-attention`)
_COMPOUND_HYPHEN_PREFIXES: frozenset[str] = frozenset(
    {
        "non",
        "cross",
        "self",
        "multi",
        "semi",
        "pre",
        "post",
        "co",
        "sub",
        "inter",
        "intra",
        "anti",
        "auto",
        "bi",
        "re",
        "de",
        "over",
        "under",
        "zero",
        "few",
        "one",
        "two",
        "three",
        "end",
        "to",
        "state",
        "of",
        "the",
        "text",
        "fine",
        "high",
        "low",
        "real",
        "open",
        "closed",
        "long",
        "short",
        "task",
        "slot",
        "domain",
        "data",
        "flow",
        "line",
        "graph",
        "speech",
        "audio",
        "word",
        "frame",
        "utterance",
        "token",
        "level",
        "based",
        "driven",
        "aware",
        "free",
        "wise",
        "scale",
        "time",
        "step",
        "source",
        "target",
    }
)

_UNNUMBERED_HEADINGS_RE = re.compile(
    r"^(?:Abstract|Introduction|Background|Related\s+Work|Preliminaries|Method|Methods|"
    r"Methodology|Approach|Model|Architecture|Experiments|Experimental\s+Setup|"
    r"Results|Analysis|Discussion|Limitations|Conclusion|Conclusions|"
    r"Acknowledgments|Acknowledgements|References|Bibliography|Appendix(?:\s+[A-Z0-9]+)?)$",
    re.IGNORECASE,
)

_NUMBERED_HEADING_RE = re.compile(
    r"^(?:§\s*)?(?:"
    r"(?:[1-9](?:\.\d+){0,3}\.?)|"
    r"(?:[IVX]{1,5}(?:-[A-Z])?\.?)"
    r")\s+[A-Z][A-Za-z0-9,\-:;/()'\s]{1,85}$"
)

_NON_HEADING_AFFIL_OR_DATE_RE = re.compile(
    r"\b(?:University|Institute|Laboratory|School\s+of|Department\s+of|"
    r"January|February|March|April|May|June|July|August|September|October|November|December)\b",
    re.IGNORECASE,
)

_CAPTION_RE = re.compile(
    r"^(?:Table|Figure|Fig\.|Tab\.)\s*\d+[A-Za-z]?\s*[:.]\s+.+"
)

_BRACKET_REF_START_RE = re.compile(r"^\[(\d{1,3})\]\s+(.+)$")
_DOT_REF_START_RE = re.compile(r"^(\d{1,3})\.\s+([A-Z\"“].+)$")

# Springer / Vancouver commaless author-year entry start:
# e.g. `Young S, Gašić M, ... (2010)` or `Yih Wt, He X, Gao J (2015)` or `Williams JD (2013)`
_SPRINGER_AUTHOR_YEAR_REF_START_RE = re.compile(
    r"^([A-Z][A-Za-z'’\-]{1,25})\s+[A-Z]{1,3}[a-z]?(?:,\s+[A-Z]|\s*\((?:19|20)\d{2}[a-z]?\))"
)

# Author-year reference entry start inside References section:
# e.g. `G. Ren, W. Ni, ... 2018a.` or `Liliang Ren, Kaige Xie, ... 2018b.` or `Y ushen Chen, ...` or Springer `Young S, ...`
_AUTHOR_YEAR_REF_START_RE = re.compile(
    r"^(?:[A-Z]\.\s*[A-Z]\s?[A-Za-z'’\-]+|[A-Z]\s?[A-Za-z'’\-]+,\s+[A-Z]|[A-Z]\s?[a-z]+\s+[A-Z]\s?[A-Za-z'’\-]+,|[A-Z][A-Za-z'’\-]{1,25}\s+[A-Z]{1,3}[a-z]?(?:,\s+[A-Z]|\s*\((?:19|20)\d{2}[a-z]?\)))"
)
_YEAR_WITH_SUFFIX_RE = re.compile(r"\b((?:19|20)\d{2}[a-z]?)\b")

_FOOTNOTE_BOTTOM_RE = re.compile(
    r"^(\d{1,2})\s*(https?://\S+|(?:We|Our|The|Code|Audio|Data|Available|See|Note|In\s+this|http)\b.+)$"
)


class PageNormalizationState(StrictModel):
    """Explicit cross-page parser state propagated sequentially from page 1 to page N."""

    in_references: bool = False
    last_page_num: int = 0
    normalizer_version: str = NORMALIZER_VERSION


class RawPageBlock(StrictModel):
    """Normalized block on a single 1-based PDF page with half-open `[char_start, char_end)`."""

    kind: str
    text: str
    char_start: int = 0
    char_end: int = 0
    meta: dict[str, Any] = Field(default_factory=dict)


class NormalizedDocumentPages(StrictModel):
    """Result of normalizing an entire PDF's raw pages `1..N` in original document order."""

    normalizer_version: str = NORMALIZER_VERSION
    pages: list[PageSnapshot] = Field(default_factory=list)
    page_blocks: list[list[RawPageBlock]] = Field(default_factory=list)
    text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    final_state: PageNormalizationState = Field(
        default_factory=PageNormalizationState
    )


def join_wrapped_lines(prev: str, curr: str) -> str:
    if not prev:
        return curr
    if (
        prev.endswith("-")
        and len(prev) >= 2
        and prev[-2].isalnum()
        and curr
        and curr[0].isalnum()
    ):
        token_match = re.search(r"([A-Za-z0-9]+)-$", prev)
        prefix = token_match.group(1) if token_match else ""
        keep_hyphen = (
            prefix.lower() in _COMPOUND_HYPHEN_PREFIXES
            or any(ch.isdigit() for ch in prefix)
            or (len(prefix) >= 2 and prefix.isupper())
            or curr[0].isupper()
        )
        if keep_hyphen:
            return prev + curr
        return prev[:-1] + curr
    return prev + " " + curr


def _is_heading_line(line: str, in_references: bool) -> bool:
    if len(line) > 95 or line.endswith((".", ",", ";", ":")):
        return False
    if _UNNUMBERED_HEADINGS_RE.fullmatch(line):
        return True
    if in_references:
        # Inside references, only major Appendix / Acknowledgments headers end References
        return bool(
            re.fullmatch(
                r"(?:Appendix(?:\s+[A-Z0-9]+)?|Acknowledgments|Acknowledgements)",
                line,
                re.IGNORECASE,
            )
        )
    if _NUMBERED_HEADING_RE.fullmatch(line):
        if _NON_HEADING_AFFIL_OR_DATE_RE.search(line):
            return False
        # Guard against short numeric table rows or dates
        alpha_words = re.findall(r"[A-Za-z]{2,}", line)
        return 1 <= len(alpha_words) <= 12
    return False


def _is_references_heading(line: str) -> bool:
    cleaned = re.sub(
        r"^(?:§?\d+(?:\.\d+)*\.?|[IVX]+\.?)\s+", "", line
    ).strip()
    return cleaned.lower() in {"references", "bibliography"}


def _looks_like_new_author_year_ref(line: str, prev_acc: str) -> bool:
    if not _AUTHOR_YEAR_REF_START_RE.match(line):
        return False
    if not prev_acc:
        return True
    prev_has_year = bool(_YEAR_WITH_SUFFIX_RE.search(prev_acc))
    if prev_has_year and _SPRINGER_AUTHOR_YEAR_REF_START_RE.match(line):
        return True
    prev_has_page_or_url_tail = bool(
        re.search(
            r"(?:\d+\s*[–\-]\s*\d+|https?://\S+|arXiv:\S+|doi:\S+|arXiv\s+preprint)\.?$",
            prev_acc.rstrip(),
            re.IGNORECASE,
        )
    )
    prev_ends_entry = (
        prev_acc.rstrip().endswith((".", ")", "/")) or prev_has_page_or_url_tail
    )
    return (prev_has_year and prev_ends_entry) or prev_has_page_or_url_tail


def normalize_page_with_state(
    raw_page: str,
    page_num: int,
    state: PageNormalizationState | None = None,
) -> tuple[PageSnapshot, list[RawPageBlock], PageNormalizationState]:
    """Deterministically normalize one raw PDF page using explicit `PageNormalizationState`."""
    cur_state = state or PageNormalizationState()
    in_references = cur_state.in_references
    normalizer_version = cur_state.normalizer_version

    cleaned = raw_page.translate(_LIGATURES).replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = cleaned.split("\n")
    lines: list[tuple[int, str, bool]] = []
    blank_pending = False
    for idx, rl in enumerate(raw_lines):
        collapsed = re.sub(r"[ \t\f\v]+", " ", rl).strip()
        if not collapsed:
            blank_pending = True
            continue
        if (
            (idx == 0 or idx == len(raw_lines) - 1)
            and collapsed.isdigit()
            and len(collapsed) <= 4
        ):
            continue
        lines.append((idx, collapsed, blank_pending))
        blank_pending = False

    blocks: list[RawPageBlock] = []
    curr_kind: str | None = None
    curr_text = ""
    curr_meta: dict[str, Any] = {}

    def flush() -> None:
        nonlocal curr_kind, curr_text, curr_meta
        if curr_kind and curr_text:
            blocks.append(RawPageBlock(kind=curr_kind, text=curr_text, meta=curr_meta))
        curr_kind = None
        curr_text = ""
        curr_meta = {}

    total_nonempty = len(lines)
    for pos, (_raw_idx, line, had_blank) in enumerate(lines):
        is_bottom_quarter = total_nonempty >= 4 and pos >= int(total_nonempty * 0.72)

        # 1. Footnote at bottom of page (not inside References)
        if not in_references and (is_bottom_quarter or total_nonempty <= 3):
            fn_match = _FOOTNOTE_BOTTOM_RE.match(line)
            if fn_match:
                flush()
                blocks.append(
                    RawPageBlock(
                        kind="footnote",
                        text=line,
                        meta={"footnote_number": fn_match.group(1)},
                    )
                )
                continue

        # 2. Section heading
        if _is_heading_line(line, in_references):
            flush()
            blocks.append(RawPageBlock(kind="heading", text=line))
            if _is_references_heading(line):
                in_references = True
            elif in_references:
                in_references = False
            continue

        # 3. Table / Figure caption (outside References)
        if not in_references and _CAPTION_RE.match(line):
            flush()
            curr_kind = "caption"
            curr_text = line
            continue

        # 4. Inside References section: group lines into distinct reference entries
        if in_references:
            b_match = _BRACKET_REF_START_RE.match(line)
            d_match = _DOT_REF_START_RE.match(line) if not b_match else None
            if b_match:
                flush()
                curr_kind = "reference"
                curr_text = line
                curr_meta = {"ref_number": b_match.group(1)}
                continue
            if d_match:
                flush()
                curr_kind = "reference"
                curr_text = line
                curr_meta = {"ref_number": d_match.group(1)}
                continue
            if (
                curr_kind != "reference"
                or had_blank
                or _looks_like_new_author_year_ref(line, curr_text)
            ):
                if (
                    curr_kind == "reference"
                    and not _AUTHOR_YEAR_REF_START_RE.match(line)
                    and not had_blank
                ):
                    curr_text = join_wrapped_lines(curr_text, line)
                else:
                    flush()
                    curr_kind = "reference"
                    curr_text = line
                    curr_meta = {}
            else:
                curr_text = join_wrapped_lines(curr_text, line)
            continue

        # 5. Bracketed reference list even if References heading had unusual formatting
        b_outside = _BRACKET_REF_START_RE.match(line)
        if b_outside and re.match(r"^[A-Z]", b_outside.group(2)):
            if (
                curr_kind == "reference"
                or is_bottom_quarter
                or "," in b_outside.group(2)
                or _YEAR_WITH_SUFFIX_RE.search(line)
            ):
                flush()
                in_references = True
                curr_kind = "reference"
                curr_text = line
                curr_meta = {"ref_number": b_outside.group(1)}
                continue

        # 6. Regular paragraph (or caption continuation if no blank line and short)
        if (
            curr_kind == "caption"
            and not had_blank
            and len(curr_text) < 220
            and not curr_text.endswith(".")
        ):
            curr_text = join_wrapped_lines(curr_text, line)
            continue

        if curr_kind == "paragraph" and not had_blank:
            curr_text = join_wrapped_lines(curr_text, line)
        else:
            flush()
            curr_kind = "paragraph"
            curr_text = line

    flush()

    offset = 0
    pieces: list[str] = []
    for idx, blk in enumerate(blocks):
        if idx > 0:
            pieces.append("\n")
            offset += 1
        blk.char_start = offset
        pieces.append(blk.text)
        offset += len(blk.text)
        blk.char_end = offset

    normalized_text = "".join(pieces)
    text_digest = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
    snap = PageSnapshot(
        page_num=page_num,
        normalized_page_text=normalized_text,
        normalizer_version=normalizer_version,
        text_sha256=text_digest,
        raw_page=raw_page,
    )
    next_state = PageNormalizationState(
        in_references=in_references,
        last_page_num=page_num,
        normalizer_version=normalizer_version,
    )
    return snap, blocks, next_state


def normalize_page_to_blocks(
    raw_page: str,
    page_num: int,
    *,
    in_references: bool = False,
    normalizer_version: str = NORMALIZER_VERSION,
) -> tuple[PageSnapshot, list[RawPageBlock], bool]:
    """Compatible wrapper around `normalize_page_with_state`."""
    snap, blocks, next_state = normalize_page_with_state(
        raw_page,
        page_num,
        PageNormalizationState(
            in_references=in_references,
            last_page_num=max(0, page_num - 1),
            normalizer_version=normalizer_version,
        ),
    )
    return snap, blocks, next_state.in_references


def normalize_page_text(
    raw_page: str,
    page_num: int = 1,
    *,
    normalizer_version: str = NORMALIZER_VERSION,
) -> PageSnapshot:
    """Convenience single-page normalizer returning a `PageSnapshot`."""
    snap, _, _ = normalize_page_to_blocks(
        raw_page, page_num, normalizer_version=normalizer_version
    )
    return snap


def normalize_document_pages(
    raw_pages: Sequence[str],
    *,
    normalizer_version: str = NORMALIZER_VERSION,
) -> NormalizedDocumentPages:
    """Normalize an ordered full-document page sequence `1..N`, preserving cross-page state."""
    state = PageNormalizationState(
        in_references=False,
        last_page_num=0,
        normalizer_version=normalizer_version,
    )
    page_snapshots: list[PageSnapshot] = []
    all_blocks: list[list[RawPageBlock]] = []

    for idx, raw_page in enumerate(raw_pages):
        page_num = idx + 1
        snap, blocks, state = normalize_page_with_state(raw_page, page_num, state)
        page_snapshots.append(snap)
        all_blocks.append(blocks)

    doc_text_digest = hashlib.sha256(
        "\n\f\n".join(p.normalized_page_text for p in page_snapshots).encode("utf-8")
    ).hexdigest()

    return NormalizedDocumentPages(
        normalizer_version=normalizer_version,
        pages=page_snapshots,
        page_blocks=all_blocks,
        text_sha256=doc_text_digest,
        final_state=state,
    )


def extract_raw_pages_from_pdf(
    pdf_path: Path | str,
) -> tuple[bytes, str, list[str]]:
    """Read raw PDF bytes, compute `content_sha256`, and extract raw page strings `1..N`."""
    path = Path(pdf_path)
    raw_bytes = path.read_bytes()
    if not raw_bytes.startswith(b"%PDF-"):
        raise ValueError("invalid_pdf_header")
    content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    reader = PdfReader(path)
    raw_pages = [page.extract_text() or "" for page in reader.pages]
    return raw_bytes, content_sha256, raw_pages
