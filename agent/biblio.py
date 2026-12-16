"""Bibliography entry segmentation, multi-signal target binding, mention attribution, and per-version workspace isolation (`agent/biblio`).

Separates three distinct bibliographic problems (T3):
1. Reference entry segmentation & cross-page continuation (`segment_reference_blocks`):
   - Preserves `norm-v2` `PageSnapshot.normalized_page_text` and single-page `[char_start, char_end)`
     `EvidenceLocator` slices 100% unchanged while linking cross-page continuation fragments via
     `full_entry_text` and `continuation_*` metadata so split multi-page entries never lose title,
     year, or identifier signals.
2. Multi-signal deterministic entry-to-target binding (`bind_target_references`):
   - Combines full-title / ordered token match, author surname corroboration, year & preprint<->published
     stage compatibility, and DOI / arXiv / ACL stable identifiers.
   - Explicitly detects DOI-vs-title conflicts, near-title homonyms (never matching a generic
     colon-prefix without author+year corroboration!), and same-surname same-year `2018a/2018b`
     suffix conflicts, recording per-entry match and conflict diagnostics.
3. In-text mention-to-entry & contribution attribution (`attribute_sentence_to_target`):
   - Resolves numbered (`[8]`), range (`[7]–[9]`), grouped (`[11, 12, 2]`, `(A, 2017; B, 2018)`),
     and author-year `a/b` mentions to bound `entry_id`s and target-exclusive `Contribution`s
     while distinguishing non-exclusive `generic_mechanisms` and footnotes.

Also provides `VersionExplorationWorkspace` enforcing strict per-version isolation of delivered IDs,
read sentence IDs, evidence IDs, supporting/limiting/counterexample sentences, reference bindings,
and open gaps so bare IDs like `S_p2_013` never bleed across versions.
"""
from __future__ import annotations

import re
from typing import Any, Literal, Sequence
import unicodedata

from pydantic import Field

from .pdf_norm import (
    NORMALIZER_VERSION,
    RawPageBlock,
    _SPRINGER_AUTHOR_YEAR_REF_START_RE,
    _YEAR_WITH_SUFFIX_RE,
)
from .schemas import (
    Contribution,
    EvidenceLocator,
    ExcludedMarker,
    L4DebiasedProposition,
    PageSnapshot,
    StrictModel,
    Work,
)

# ---------------------------------------------------------------------------
# 1. Citation Mention & Reference Entry Models
# ---------------------------------------------------------------------------

_NUMERIC_CITATION_RE = re.compile(
    r"\[\s*\d{1,3}\s*\]\s*[–—\-]{1,2}\s*\[\s*\d{1,3}\s*\]"
    r"|\[\s*\d{1,3}(?:\s*[–—\-]{1,2}\s*\d{1,3})?(?:\s*,\s*\d{1,3}(?:\s*[–—\-]{1,2}\s*\d{1,3})?)*\s*\]"
)

_PAREN_AUTHOR_YEAR_GROUP_RE = re.compile(
    r"\(([^()]{4,220}?(?:19|20)\d{2}[a-z]?[^()]{0,120})\)"
)

_NARRATIVE_AUTHOR_YEAR_RE = re.compile(
    r"(?:(?<=\b)|(?<=[a-z]))(?:"
    r"([A-Z][A-Za-z'’\-]+)(?:\s+et\s+al\.?|\s+(?:and|&)\s+[A-Z][A-Za-z'’\-]+)"
    r"|([A-Z][A-Za-z'’\-]{2,}?)et\s+al\.?"
    r"|([A-Z][A-Za-z'’\-]+)"
    r")\s*\(((?:19|20)\d{2}[a-z]?)(?:\s*,\s*((?:19|20)\d{2}[a-z]?))*\)"
)

_PAREN_ITEM_AUTHOR_YEAR_RE = re.compile(
    r"(?:"
    r"([A-Z][A-Za-z'’\-]+)(?:\s+et\s+al\.?|\s+(?:and|&)\s+[A-Z][A-Za-z'’\-]+)"
    r"|([A-Z][A-Za-z'’\-]{2,}?)et\s+al\.?"
    r"|([A-Z][A-Za-z'’\-]+)"
    r"),?\s*((?:19|20)\d{2}[a-z]?)\b"
)

_REF_DOI_RE = re.compile(
    r"(?:doi(?:\.org/|:\s*)|\b)(10\.\d{4,9}/[A-Za-z0-9._;()/\-:]+)",
    re.IGNORECASE,
)
_REF_ARXIV_RE = re.compile(
    r"(?:arxiv(?:\.org/(?:abs|pdf)/|:\s*|\s+preprint\s+arXiv:))(\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)
_REF_ACL_ID_RE = re.compile(
    r"aclanthology\.org/([A-Za-z0-9._\-]+?)(?:\.pdf)?(?:\b|$)",
    re.IGNORECASE,
)

_BIB_STOPWORDS: frozenset[str] = frozenset(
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


def _alnum_compact(text: str) -> str:
    return "".join(re.findall(r"[a-z0-9]+", _fold_ascii(text).lower()))


class CitationMention(StrictModel):
    mention_id: str
    sentence_id: str
    page: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    raw_text: str
    style: Literal["numeric", "author_year"]
    ref_keys: list[str] = Field(default_factory=list)
    year_label: str | None = None
    author_surname: str | None = None
    is_grouped: bool = False
    is_range: bool = False


class ReferenceEntry(StrictModel):
    entry_id: str
    ref_number: str | None = None
    authors_prefix: str | None = None
    year_label: str | None = None
    author_year_keys: list[str] = Field(default_factory=list)
    page: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    text: str
    normalizer_version: str = NORMALIZER_VERSION
    page_text_sha256: str
    # Additive cross-page continuation metadata (never alters single-page `text` or `[char_start, char_end)`)
    full_entry_text: str | None = None
    continuation_page: int | None = None
    continuation_char_start: int | None = None
    continuation_char_end: int | None = None
    is_cross_page_continuation_tail: bool = False

    @property
    def effective_text(self) -> str:
        return self.full_entry_text or self.text

    def to_locator(self) -> EvidenceLocator:
        return EvidenceLocator(
            kind="pdf_char_range",
            page=self.page,
            section="References",
            char_start=self.char_start,
            char_end=self.char_end,
            normalizer_version=self.normalizer_version,
            page_text_sha256=self.page_text_sha256,
            note=f"ref_entry={self.entry_id}",
        )


class ReferenceEntryBindingDiagnostic(StrictModel):
    entry_id: str
    ref_number: str | None = None
    year_label: str | None = None
    decision: Literal["matched", "conflicting_same_author_year", "rejected_conflict"]
    matched_signals: list[str] = Field(default_factory=list)
    conflict_signals: list[str] = Field(default_factory=list)


class TargetReferenceBinding(StrictModel):
    target_work_id: str
    status: Literal["bound", "ambiguous", "unbound"]
    matched_entry_ids: list[str] = Field(default_factory=list)
    matched_ref_numbers: list[str] = Field(default_factory=list)
    matched_year_labels: list[str] = Field(default_factory=list)
    matched_author_year_keys: list[str] = Field(default_factory=list)
    conflicting_entry_ids: list[str] = Field(default_factory=list)
    conflicting_year_labels: list[str] = Field(default_factory=list)
    conflicting_author_year_keys: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    entry_diagnostics: list[ReferenceEntryBindingDiagnostic] = Field(
        default_factory=list
    )


class SentenceAttributionReport(StrictModel):
    sentence_id: str
    directly_cites_target: bool = False
    matched_entry_ids: list[str] = Field(default_factory=list)
    matched_mention_ids: list[str] = Field(default_factory=list)
    citation_multiplicity: Literal["none", "singleton", "grouped", "range"] = "none"
    matched_alias_terms: list[str] = Field(default_factory=list)
    matched_contribution_ids: list[str] = Field(default_factory=list)
    generic_mechanism_terms: list[str] = Field(default_factory=list)
    generic_mechanism_only: bool = False
    has_suffix_conflict_only: bool = False
    hits_backend_excluded_marker: bool = False


# ---------------------------------------------------------------------------
# 2. Subproblem 1 — Reference Entry Segmentation & Cross-Page Continuation
# ---------------------------------------------------------------------------


_NON_AUTHOR_SURNAME_STOPWORDS: frozenset[str] = frozenset(
    {
        "proceedings",
        "proc",
        "arxiv",
        "preprint",
        "journal",
        "transactions",
        "workshop",
        "conference",
        "volume",
        "pages",
        "ieee",
        "acm",
        "acl",
        "emnlp",
        "naacl",
        "icassp",
        "interspeech",
        "sigdial",
        "findings",
        "advances",
        "international",
        "annual",
        "association",
        "university",
        "department",
        "press",
    }
)


def parse_reference_entry_metadata(
    *,
    entry_id: str,
    page: int,
    char_start: int,
    char_end: int,
    text: str,
    ref_number: str | None,
    page_sha256: str,
    normalizer_version: str = NORMALIZER_VERSION,
    full_entry_text: str | None = None,
    continuation_page: int | None = None,
    continuation_char_start: int | None = None,
    continuation_char_end: int | None = None,
    is_cross_page_continuation_tail: bool = False,
) -> ReferenceEntry:
    """Parse surname, year label (`2018a/2018b`), and `author_year_keys` from a reference block."""
    eff_source = full_entry_text or text
    body = re.sub(r"^(?:\[\d{1,3}\]|\d{1,3}\.)\s*", "", eff_source).strip()
    years = _YEAR_WITH_SUFFIX_RE.findall(body)
    suffixed = [y.lower() for y in years if y[-1].isalpha()]
    year_label = suffixed[0] if suffixed else (years[0].lower() if years else None)

    surname: str | None = None
    body_ascii = _fold_ascii(body)
    springer_first = re.match(
        r"^([A-Z][A-Za-z'’\-]+)\s+(?:[A-Z]{1,3}|Jr\.?|Sr\.?)(?:,\s*[A-Z]|\s*\((?:19|20)\d{2}[a-z]?\))",
        body_ascii,
    )
    comma_first = re.match(r"^([A-Z]\s?[A-Za-z'’\-]+),", body_ascii)
    init_first = re.match(r"^(?:[A-Z]\.\s*)+([A-Z]\s?[A-Za-z'’\-]+)\b", body_ascii)
    given_first = re.match(
        r"^[A-Z]\s?[a-z'’]+(?:-[A-Z]\s?[a-z'’]+)?\s+(?:[A-Z]\.\s*){0,2}([A-Z]\s?[A-Za-z'’\-]+)\b",
        body_ascii,
    )
    if init_first:
        surname = re.sub(r"\s+", "", init_first.group(1))
    elif springer_first:
        surname = re.sub(r"\s+", "", springer_first.group(1))
    elif comma_first and len(re.sub(r"\s+", "", comma_first.group(1))) > 1:
        after_comma = body_ascii[comma_first.end() :].lstrip()
        if re.match(r"^[A-Z](?:\.|\b\s*(?:and|&|,))", after_comma):
            surname = re.sub(r"\s+", "", comma_first.group(1))
        elif given_first:
            surname = re.sub(r"\s+", "", given_first.group(1))
        else:
            surname = re.sub(r"\s+", "", comma_first.group(1))
    elif given_first:
        surname = re.sub(r"\s+", "", given_first.group(1))

    if surname and surname.lower() in _NON_AUTHOR_SURNAME_STOPWORDS:
        surname = None

    ay_keys: list[str] = []
    if surname and year_label:
        ay_keys.append(f"{surname.lower()}_{year_label}")
        if year_label[-1].isalpha():
            ay_keys.append(f"{surname.lower()}_{year_label[:-1]}")

    return ReferenceEntry(
        entry_id=entry_id,
        ref_number=ref_number,
        authors_prefix=body[:80],
        year_label=year_label,
        author_year_keys=ay_keys,
        page=page,
        char_start=char_start,
        char_end=char_end,
        text=text,
        normalizer_version=normalizer_version,
        page_text_sha256=page_sha256,
        full_entry_text=full_entry_text,
        continuation_page=continuation_page,
        continuation_char_start=continuation_char_start,
        continuation_char_end=continuation_char_end,
        is_cross_page_continuation_tail=is_cross_page_continuation_tail,
    )


_CONTINUATION_TAIL_START_RE = re.compile(
    r"^[a-z]|^(?i:pages?\s+\d|pp\.\s*\d|vol\.\s*\d|volume\s+\d|"
    r"in\s+(?:proceedings|proc\.|advances|findings|transactions|journal|international|annual|ieee|acm)\b|"
    r"arxiv(?:\s+preprint|:)|https?://|doi:|10\.\d{4,9}/|\d+\s*[–\-]\s*\d+\.?$)"
)

_RUNNING_REF_PAGE_HEADER_RE = re.compile(
    r"^(?:(?:REFERENCES|BIBLIOGRAPHY|LITERATURE\s+CITED|WORKS\s+CITED)\s+\d{1,4}"
    r"|\d{1,4}\s+(?:REFERENCES|BIBLIOGRAPHY|LITERATURE\s+CITED|WORKS\s+CITED))\s+(?=[A-Z\[\d])",
    re.IGNORECASE,
)

_RUNNING_REF_PAGE_FOOTER_RE = re.compile(
    r"(?<=[.)/0-9])\s+(?:Preprint(?:\s*\(v\d+(?:\.\d+)*\)|\.\s*Under\s+review\.?)?)\s*$",
    re.IGNORECASE,
)

_NON_GIVEN_WORD_LOOKAHEAD = (
    r"(?!(?:In|On|At|By|Of|To|For|From|With|The|An|Proceedings|Journal|"
    r"Transactions|Workshop|Conference|Advances|Findings|International|Annual|"
    r"Association|Computational|Computer|Dialogue|Dialog|Natural|Spoken|Speech|"
    r"Machine|Learning|Neural|Artificial|Intelligence|Volume|Pages)\b)"
)
_GIVEN_NAME_TOKEN_PAT = (
    _NON_GIVEN_WORD_LOOKAHEAD + r"[A-Z][a-z'’]{1,18}(?:-[A-Z][a-z'’]{1,18})?"
)
_SURNAME_TOKEN_PAT = (
    r"(?:(?:Van|Von|De|Del|Della|Di|Le|La)\s+(?:der\s+|den\s+)?)?"
    r"[A-Z][A-Za-z'’\-]{1,25}"
)

_FLEX_AUTHOR_YEAR_ENTRY_HEAD_RE = re.compile(
    r"^(?:"
    r"(?:(?:Van|Von|De|Del|Della|Di|Le|La)\s+(?:der\s+|den\s+)?)?[A-Z]\s?[A-Za-z'’\-]{1,28},\s*(?:[A-Z](?:\.|[\-\s][A-Z]\.)|[A-Z][a-z]{1,18})"
    r"|[A-Z][A-Za-z'’\-]{1,25}\s+[A-Z]{1,3}[a-z]?(?:,\s*[A-Z]|\s*\((?:19|20)\d{2}[a-z]?\))"
    r"|(?:[A-Z]\.\s*){1,3}[A-Z][a-z'’\-]{1,25}\s*(?:,|\band\b|\(|\.\s*\(?(?:19|20)\d{2}[a-z]?\)?)"
    rf"|{_GIVEN_NAME_TOKEN_PAT}\s+(?:[A-Z]\.\s*){{0,2}}{_SURNAME_TOKEN_PAT},"
    rf"|{_GIVEN_NAME_TOKEN_PAT}\s+(?:[A-Z]\.\s*){{0,2}}{_SURNAME_TOKEN_PAT}\s+(?:and|&)\s+(?:[A-Z]\.\s*|{_GIVEN_NAME_TOKEN_PAT}\s+){{1,3}}{_SURNAME_TOKEN_PAT}\.?\s*\(?(?:19|20)\d{{2}}[a-z]?\)?"
    rf"|{_GIVEN_NAME_TOKEN_PAT}\s+(?:[A-Z]\.\s*){{0,2}}{_SURNAME_TOKEN_PAT}\.\s*\(?(?:19|20)\d{{2}}[a-z]?\)?[\.,)]"
    r")"
)

_NON_ENTRY_END_ABBREV_RE = re.compile(
    r"\b(?:al|ed|eds|vol|no|pp|proc|trans|conf|dept|univ|jr|sr|inc|ltd|vs|fig|eq|ch|sec|chap|ser|tech|rep)\.$",
    re.IGNORECASE,
)
_SINGLE_INITIAL_END_RE = re.compile(r"(?:^|[\s,(\-])([A-Z])\.$")


def _looks_like_standalone_new_ref_entry_start(text: str) -> bool:
    """True when `text` begins with a complete new author-year entry header + publication year."""
    head_ascii = _fold_ascii(text.strip()[:220])
    if not head_ascii:
        return False
    if _CONTINUATION_TAIL_START_RE.match(head_ascii):
        return False
    if not _FLEX_AUTHOR_YEAR_ENTRY_HEAD_RE.match(head_ascii):
        return False
    head_no_doi = _REF_DOI_RE.sub("", head_ascii)
    return bool(_YEAR_WITH_SUFFIX_RE.search(head_no_doi))


def _trim_running_header_footer_offsets(
    raw_text: str,
    *,
    is_first_ref_on_page: bool,
    is_last_ref_on_page: bool,
    has_ref_number: bool,
) -> tuple[int, int]:
    """Return relative `[rel_start, rel_end)` inside `raw_text` stripping running headers/footers."""
    rel_s = 0
    rel_e = len(raw_text)
    if is_first_ref_on_page and not has_ref_number:
        m_hdr = _RUNNING_REF_PAGE_HEADER_RE.match(raw_text[rel_s:rel_e])
        if m_hdr:
            rel_s += m_hdr.end()
    if is_last_ref_on_page:
        m_ftr = _RUNNING_REF_PAGE_FOOTER_RE.search(raw_text[rel_s:rel_e])
        if m_ftr:
            rel_e = rel_s + m_ftr.start()
    while rel_s < rel_e and raw_text[rel_s].isspace():
        rel_s += 1
    while rel_e > rel_s and raw_text[rel_e - 1].isspace():
        rel_e -= 1
    if rel_s >= rel_e:
        return 0, len(raw_text)
    return rel_s, rel_e


def _is_spurious_bare_ref_number(
    raw_text: str,
    prev_entries: Sequence[ReferenceEntry],
) -> bool:
    """Detect bare `N.` line wraps inside unnumbered bibliographies (e.g. `Challenge\\n2. In Proceedings...`)."""
    stripped = raw_text.lstrip()
    if stripped.startswith("["):
        return False
    m = re.match(r"^(\d{1,3})\.\s+", stripped)
    if not m:
        return False
    after_num = _fold_ascii(stripped[m.end() :].strip())
    if _CONTINUATION_TAIL_START_RE.match(after_num):
        return True
    non_tail_prev = [r for r in prev_entries if not r.is_cross_page_continuation_tail]
    if (
        len(non_tail_prev) >= 3
        and all(r.ref_number is None for r in non_tail_prev[-3:])
        and not prev_entries[-1].text.rstrip().endswith((".", ")"))
    ):
        return True
    return False


def _subsplit_merged_reference_span(
    span_text: str,
    *,
    allow_leading_continuation_tail: bool = False,
) -> list[tuple[int, int]]:
    """Split a merged unnumbered multi-entry block into relative `[sub_s, sub_e)` entry spans."""
    spans: list[tuple[int, int]] = []
    cur = 0
    for m in re.finditer(r"\.\s+(?=[A-Z])", span_text):
        cand_end = m.start() + 1  # include terminating `.`
        left = span_text[cur:cand_end]
        left_body = re.sub(r"^\s*\d{1,3}\.\s+", "", left.strip())
        is_leading_tail = (
            cur == 0
            and allow_leading_continuation_tail
            and not _looks_like_standalone_new_ref_entry_start(left)
            and (
                bool(_CONTINUATION_TAIL_START_RE.match(_fold_ascii(left_body)))
                or len(left.strip()) < 140
            )
        )
        if not is_leading_tail:
            if len(left) < 40:
                continue
            left_no_doi = _REF_DOI_RE.sub("", left)
            if not _YEAR_WITH_SUFFIX_RE.search(left_no_doi):
                continue
        if _SINGLE_INITIAL_END_RE.search(left) or _NON_ENTRY_END_ABBREV_RE.search(left):
            continue
        right_start = m.end()
        right = span_text[right_start:]
        if not _looks_like_standalone_new_ref_entry_start(right):
            continue
        spans.append((cur, cand_end))
        cur = right_start
    if cur < len(span_text):
        spans.append((cur, len(span_text)))
    return spans or [(0, len(span_text))]


def _is_cross_page_continuation(
    prev_entry: ReferenceEntry,
    curr_text: str,
    curr_ref_number: str | None,
    curr_page: int,
) -> bool:
    if curr_ref_number is not None:
        return False
    if curr_page != prev_entry.page + 1:
        return False
    stripped = curr_text.strip()
    if not stripped:
        return False
    prev_txt = prev_entry.text.rstrip()
    # Numbered bibliography where the top of next page lacks `[N]` / `N.` -> guaranteed continuation!
    if prev_entry.ref_number is not None:
        return True
    # Guard: if `prev_entry` already has a year + substantive body AND `stripped` begins a complete
    # standalone new author-year entry (`Young, S., ... (2010). "..."`), NEVER merge across pages!
    if (
        prev_entry.year_label is not None
        and len(prev_txt) >= 40
        and _looks_like_standalone_new_ref_entry_start(stripped)
    ):
        return False
    # Unnumbered author-year bibliography: continuation if previous line didn't finish or current line looks like venue/pages/lowercase tail
    if not prev_txt.endswith((".", ")")) or prev_entry.year_label is None:
        return True
    if _CONTINUATION_TAIL_START_RE.match(stripped):
        return True
    return False


def segment_reference_blocks(
    pages: Sequence[PageSnapshot],
    page_blocks: Sequence[Sequence[RawPageBlock]],
    *,
    normalizer_version: str = NORMALIZER_VERSION,
) -> list[ReferenceEntry]:
    """Build `ReferenceEntry` records across pages while linking cross-page continuations.

    Important compatibility guarantee:
    - `PageSnapshot.normalized_page_text` and `text_sha256` remain 100% immutable (`norm-v2`).
    - Every `ReferenceEntry`'s `[char_start, char_end)` and `text` is an exact single-page slice
      on `snap.normalized_page_text` (`snap.normalized_page_text[char_start:char_end] == text`),
      with running page headers/footers trimmed and tight-kerned multi-entry blocks cleanly separated.
    - When an entry genuinely spills onto page `p+1`, the head entry on page `p` receives
      `full_entry_text` combining both halves while the tail fragment is marked
      `is_cross_page_continuation_tail=True`.
    """
    references: list[ReferenceEntry] = []
    ref_counter = 0

    for snap, blocks in zip(pages, page_blocks):
        page_num = snap.page_num
        ref_indices = [idx for idx, b in enumerate(blocks) if b.kind == "reference"]
        if not ref_indices:
            continue
        first_ref_idx = ref_indices[0]
        last_ref_idx = ref_indices[-1]
        first_ref_on_page = True

        for b_idx in ref_indices:
            blk = blocks[b_idx]
            ref_num = blk.meta.get("ref_number")
            if ref_num is not None and _is_spurious_bare_ref_number(blk.text, references):
                ref_num = None
            rel_s, rel_e = _trim_running_header_footer_offsets(
                blk.text,
                is_first_ref_on_page=(b_idx == first_ref_idx),
                is_last_ref_on_page=(b_idx == last_ref_idx),
                has_ref_number=(ref_num is not None),
            )
            trimmed = blk.text[rel_s:rel_e]
            prev_unclosed_unnumbered = bool(
                references
                and references[-1].ref_number is None
                and (
                    not references[-1].text.rstrip().endswith((".", ")"))
                    or _CONTINUATION_TAIL_START_RE.match(
                        _fold_ascii(re.sub(r"^\s*\d{1,3}\.\s+", "", trimmed.strip()))
                    )
                )
            )
            sub_spans = (
                [(0, len(trimmed))]
                if ref_num is not None
                else _subsplit_merged_reference_span(
                    trimmed,
                    allow_leading_continuation_tail=prev_unclosed_unnumbered,
                )
            )

            for sub_idx, (sub_s, sub_e) in enumerate(sub_spans):
                sub_text = trimmed[sub_s:sub_e]
                abs_start = blk.char_start + rel_s + sub_s
                abs_end = blk.char_start + rel_s + sub_e
                sub_ref_num = ref_num if sub_idx == 0 else None

                ref_counter += 1
                entry_id = (
                    f"REF_{sub_ref_num}"
                    if sub_ref_num
                    and not any(r.entry_id == f"REF_{sub_ref_num}" for r in references)
                    else f"REF_p{page_num}_{ref_counter:03d}"
                )

                is_cont = False
                if (
                    first_ref_on_page
                    and references
                    and _is_cross_page_continuation(
                        references[-1], sub_text, sub_ref_num, page_num
                    )
                ):
                    is_cont = True
                elif (
                    sub_idx == 0
                    and sub_ref_num is None
                    and prev_unclosed_unnumbered
                    and references
                    and page_num == references[-1].page
                    and not _looks_like_standalone_new_ref_entry_start(sub_text)
                ):
                    is_cont = True

                if is_cont:
                    prev = references[-1]
                    merged_text = f"{prev.effective_text} {sub_text}"
                    references[-1] = parse_reference_entry_metadata(
                        entry_id=prev.entry_id,
                        page=prev.page,
                        char_start=prev.char_start,
                        char_end=prev.char_end,
                        text=prev.text,
                        ref_number=prev.ref_number,
                        page_sha256=prev.page_text_sha256,
                        normalizer_version=normalizer_version,
                        full_entry_text=merged_text,
                        continuation_page=page_num,
                        continuation_char_start=abs_start,
                        continuation_char_end=abs_end,
                        is_cross_page_continuation_tail=prev.is_cross_page_continuation_tail,
                    )

                first_ref_on_page = False
                references.append(
                    parse_reference_entry_metadata(
                        entry_id=entry_id,
                        page=page_num,
                        char_start=abs_start,
                        char_end=abs_end,
                        text=sub_text,
                        ref_number=sub_ref_num,
                        page_sha256=snap.text_sha256,
                        normalizer_version=normalizer_version,
                        is_cross_page_continuation_tail=is_cont,
                    )
                )
    return references


# ---------------------------------------------------------------------------
# 3. Subproblem 2 — Multi-Signal Deterministic Entry-to-Target Binding
# ---------------------------------------------------------------------------


def text_mentions_any_alias(text: str, aliases: Sequence[str]) -> bool:
    """Match target-exclusive names/aliases with strict token boundaries."""
    if not text or not aliases:
        return False
    for raw_al in aliases:
        al = raw_al.strip()
        al_alnum = re.sub(r"[^A-Za-z0-9]+", "", al)
        if len(al_alnum) < 3:
            continue
        parts = [re.escape(p) for p in re.split(r"[\s\-]+", al) if p]
        if not parts:
            continue
        joiner = (
            r"[\s\-]*"
            if ("-" in al or any(ch.isdigit() for ch in al))
            else r"[\s\-]+"
        )
        pat_str = r"(?<![A-Za-z0-9])" + joiner.join(parts) + r"(?![A-Za-z0-9])"
        is_short_upper = (
            len(al_alnum) <= 4 and al_alnum.isalpha() and al == al.upper()
        )
        flags = 0 if is_short_upper else re.IGNORECASE
        if re.search(pat_str, text, flags):
            return True
    return False


def _extract_target_identifiers(
    target_work: Work,
    extra_identifiers: Sequence[str],
) -> tuple[set[str], set[str], set[str]]:
    """Return `(known_dois, known_arxiv_bases, known_acl_ids)` for `target_work`."""
    dois: set[str] = set()
    arxivs: set[str] = set()
    acls: set[str] = set()

    for raw in [*target_work.source_ids.values(), *extra_identifiers]:
        if not raw:
            continue
        s = raw.strip()
        low = s.lower()
        for pfx in ("https://doi.org/", "http://doi.org/", "doi:"):
            if low.startswith(pfx):
                d = low[len(pfx) :].strip("/").rstrip(".")
                if d.startswith("10."):
                    dois.add(d)
                if d.startswith("10.18653/v1/"):
                    acls.add(d[len("10.18653/v1/") :])
                if d.startswith("10.48550/arxiv."):
                    arxivs.add(d[len("10.48550/arxiv.") :].split("v")[0])
        if low.startswith("10."):
            d = low.rstrip(".")
            dois.add(d)
            if d.startswith("10.18653/v1/"):
                acls.add(d[len("10.18653/v1/") :])
            if d.startswith("10.48550/arxiv."):
                arxivs.add(d[len("10.48550/arxiv.") :].split("v")[0])
        for am in re.finditer(r"(\d{4}\.\d{4,5})(?:v\d+)?", s):
            arxivs.add(am.group(1))
        acl_m = _REF_ACL_ID_RE.search(s)
        if acl_m:
            acls.add(acl_m.group(1).lower())
    return dois, arxivs, acls


def _extract_author_surnames(authors: Sequence[str]) -> list[str]:
    surnames: list[str] = []
    for a in authors:
        toks = re.findall(r"[a-z]+", _fold_ascii(a).lower())
        if toks:
            surnames.append(toks[-1])
    return surnames


def _ref_contains_surname(ref_fold_low: str, surname: str) -> bool:
    if len(surname) < 2:
        return False
    # Tolerate single-space kerning inside surname (`y ushen`, `y ang`)
    pat = r"(?<![a-z])" + surname[0] + r"\s?" + re.escape(surname[1:]) + r"\b"
    return bool(re.search(pat, ref_fold_low))


def _check_title_match_in_ref(
    target_title: str,
    ref_fold_low: str,
    ref_compact: str,
) -> tuple[bool, str | None]:
    """Check full-title match (never bare generic colon-prefix!) in a bibliography entry."""
    exp_fold = _fold_ascii(target_title).lower()
    exp_tokens = re.findall(r"[a-z0-9]+", exp_fold)
    if not exp_tokens:
        return False, None
    full_compact = "".join(exp_tokens)

    # 1. Exact compact full-title match with boundary guard for short titles
    idx = ref_compact.find(full_compact)
    if idx >= 0:
        if len(exp_tokens) <= 4:
            # Ensure short titles like `Transfer Learning` don't match `Deep Transfer Learning for Vision`
            has_digit = any(any(c.isdigit() for c in t) for t in exp_tokens)
            tail_delim = r"[.:,;”\"'(\[]" if has_digit else r"[.,;”\"'(\[]"
            word_pat = (
                r"(?<![a-z0-9])"
                + r"[\s\-:]+".join(re.escape(t) for t in exp_tokens)
                + rf"(?=\s*{tail_delim}|$)"
            )
            if not re.search(word_pat, ref_fold_low):
                return False, None
        return True, "full_title_compact"

    # 2. High-recall ordered content-token match (>= 88% content words in order, >= 4 content words)
    content_tokens = [
        t
        for t in exp_tokens
        if t not in _BIB_STOPWORDS and (len(t) >= 3 or any(c.isdigit() for c in t))
    ]
    if len(content_tokens) >= 4:
        ref_tokens = re.findall(r"[a-z0-9]+", ref_fold_low)
        pos = 0
        in_order_hits = 0
        for ct in content_tokens:
            for j in range(pos, len(ref_tokens)):
                if ref_tokens[j] == ct or (len(ct) >= 5 and ct in ref_tokens[j]):
                    in_order_hits += 1
                    pos = j + 1
                    break
        if in_order_hits / len(content_tokens) >= 0.88 and (
            exp_tokens[0] in ref_tokens
        ):
            return (
                True,
                f"ordered_content_tokens({in_order_hits}/{len(content_tokens)})",
            )

    return False, None


def bind_target_references_from_list(
    references: Sequence[ReferenceEntry],
    *,
    target_work: Work,
    excluded_markers: Sequence[ExcludedMarker] = (),
    extra_identifiers: Sequence[str] = (),
) -> TargetReferenceBinding:
    """Multi-signal deterministic reference binder with conflict explanations."""
    known_dois, known_arxivs, known_acls = _extract_target_identifiers(
        target_work, extra_identifiers
    )
    non_arxiv_target_dois = {
        d for d in known_dois if not d.startswith("10.48550/arxiv.")
    }

    target_surnames = _extract_author_surnames(target_work.authors)
    first_surname = target_surnames[0] if target_surnames else None
    target_year = target_work.year
    target_year_str = str(target_year) if target_year else None

    short_prefix = (
        target_work.title.split(":", 1)[0].strip()
        if ":" in target_work.title
        else ""
    )
    short_prefix_compact = _alnum_compact(short_prefix)
    is_distinctive_prefix = bool(
        short_prefix_compact
        and 4 <= len(short_prefix_compact) <= 18
        and (
            any(c.isdigit() for c in short_prefix)
            or sum(c.isupper() for c in short_prefix) >= 3
            or len(short_prefix.split()) <= 2
        )
    )
    specific_long_prefix = (
        short_prefix_compact if len(short_prefix_compact) >= 18 else ""
    )

    matched_entries: list[ReferenceEntry] = []
    ambiguous_conflict_entries: list[ReferenceEntry] = []
    diagnostics: list[ReferenceEntryBindingDiagnostic] = []

    for ref in references:
        if ref.is_cross_page_continuation_tail:
            continue

        eff_txt = ref.effective_text
        ref_fold = _fold_ascii(eff_txt).lower()
        ref_compact = _alnum_compact(eff_txt)

        signals: list[str] = []
        conflicts: list[str] = []

        # 1. Identifier check (DOI / arXiv / ACL ID)
        ref_dois = {
            m.group(1).lower().rstrip(".") for m in _REF_DOI_RE.finditer(eff_txt)
        }
        ref_non_arxiv_dois = {
            d for d in ref_dois if not d.startswith("10.48550/arxiv.")
        }
        ref_arxivs = {m.group(1) for m in _REF_ARXIV_RE.finditer(eff_txt)}
        for d in ref_dois:
            if d.startswith("10.48550/arxiv."):
                ref_arxivs.add(d[len("10.48550/arxiv.") :].split("v")[0])
            if d.startswith("10.18653/v1/"):
                acl_code = d[len("10.18653/v1/") :]
                if acl_code in known_acls:
                    signals.append(f"acl_id_match:{acl_code}")

        for am in _REF_ACL_ID_RE.finditer(eff_txt):
            ac = am.group(1).lower()
            if ac in known_acls:
                signals.append(f"acl_url_match:{ac}")

        if ref_dois & known_dois:
            signals.append(f"doi_match:{sorted(ref_dois & known_dois)[0]}")
        conflicting_non_arxiv_dois = ref_non_arxiv_dois - non_arxiv_target_dois
        if conflicting_non_arxiv_dois and non_arxiv_target_dois:
            conflicts.append(
                f"doi_conflict:ref={sorted(conflicting_non_arxiv_dois)[0]}!=target={sorted(non_arxiv_target_dois)[0]}"
            )
        elif len(ref_non_arxiv_dois) > 1:
            conflicts.append(
                f"chimeric_multi_doi_entry:{','.join(sorted(ref_non_arxiv_dois))}"
            )

        if ref_arxivs & known_arxivs:
            signals.append(f"arxiv_match:{sorted(ref_arxivs & known_arxivs)[0]}")
        conflicting_arxivs = ref_arxivs - known_arxivs
        if conflicting_arxivs and known_arxivs:
            conflicts.append(
                f"arxiv_conflict:ref={sorted(conflicting_arxivs)[0]}!=target={sorted(known_arxivs)[0]}"
            )
        elif len(ref_arxivs) > 1:
            conflicts.append(
                f"chimeric_multi_arxiv_entry:{','.join(sorted(ref_arxivs))}"
            )

        # 2. Author overlap check
        matched_surnames = [
            s for s in target_surnames if _ref_contains_surname(ref_fold, s)
        ]
        first_author_hit = bool(
            first_surname and _ref_contains_surname(ref_fold, first_surname)
        )
        if first_author_hit:
            signals.append(f"first_author_match:{first_surname}")
        if len(matched_surnames) >= 2:
            signals.append(
                f"multi_author_match:{len(matched_surnames)}/{len(target_surnames)}"
            )

        # 3. Year / preprint<->published compatibility check
        ref_years = [
            int(y[:4]) for y in _YEAR_WITH_SUFFIX_RE.findall(eff_txt) if y[:4].isdigit()
        ]
        year_compatible = True
        if target_year is not None and ref_years:
            min_diff = min(abs(ry - target_year) for ry in ref_years)
            if min_diff == 0:
                signals.append(f"year_exact:{target_year}")
            elif min_diff <= 2:
                signals.append(f"year_stage_compatible:{ref_years[0]}~{target_year}")
            else:
                year_compatible = False

        # 4. Title match check
        full_title_ok, title_mode = _check_title_match_in_ref(
            target_work.title, ref_fold, ref_compact
        )
        if full_title_ok and title_mode:
            signals.append(f"title_match:{title_mode}")

        # Colon-prefix match ONLY when corroborated by author AND year compatibility!
        prefix_corroborated = False
        if not full_title_ok and year_compatible and (first_author_hit or len(matched_surnames) >= 2):
            if is_distinctive_prefix and short_prefix_compact in ref_compact:
                prefix_corroborated = True
                signals.append(f"distinctive_prefix_with_author_year:{short_prefix}")
            elif specific_long_prefix and specific_long_prefix in ref_compact:
                prefix_corroborated = True
                signals.append("specific_colon_title_with_author_year")

        has_id_match = any(
            s.startswith(("doi_match:", "arxiv_match:", "acl_id_match:", "acl_url_match:"))
            for s in signals
        )
        has_title_or_corroborated_prefix = full_title_ok or prefix_corroborated

        if not has_id_match and not has_title_or_corroborated_prefix:
            continue

        # Check conflict rules (including primary entry-head author+year vs target metadata guard)!
        if target_surnames and not matched_surnames and not has_id_match:
            conflicts.append("zero_target_authors_in_reference_entry")
        if not year_compatible and not has_id_match:
            conflicts.append(f"year_mismatch:ref={ref_years},target={target_year}")
        if ref.author_year_keys and target_surnames:
            head_key = ref.author_year_keys[0]
            if "_" in head_key:
                head_surname, head_ylbl = head_key.rsplit("_", 1)
                head_yr = int(head_ylbl[:4]) if head_ylbl[:4].isdigit() else None
                head_surname_matches_any_target = any(
                    head_surname == ts
                    or (len(head_surname) >= 4 and len(ts) >= 4 and (head_surname.startswith(ts[:4]) or ts.startswith(head_surname[:4])))
                    for ts in target_surnames
                )
                if not head_surname_matches_any_target and (
                    not has_id_match
                    or (
                        target_year is not None
                        and head_yr is not None
                        and abs(head_yr - target_year) > 2
                    )
                ):
                    conflicts.append(
                        f"head_author_year_conflict:{head_key}!=target({first_surname}_{target_year})"
                    )

        if conflicts:
            # Explicit DOI/arXiv/author conflict on a candidate entry -> do NOT silently bind!
            ambiguous_conflict_entries.append(ref)
            diagnostics.append(
                ReferenceEntryBindingDiagnostic(
                    entry_id=ref.entry_id,
                    ref_number=ref.ref_number,
                    year_label=ref.year_label,
                    decision="rejected_conflict",
                    matched_signals=signals,
                    conflict_signals=conflicts,
                )
            )
            continue

        matched_entries.append(ref)
        diagnostics.append(
            ReferenceEntryBindingDiagnostic(
                entry_id=ref.entry_id,
                ref_number=ref.ref_number,
                year_label=ref.year_label,
                decision="matched",
                matched_signals=signals,
                conflict_signals=[],
            )
        )

    # Identify conflicting same-surname, same-base-year entries (`2018a` vs `2018b`)
    conflicting_entries: list[ReferenceEntry] = []
    if first_surname and target_year_str:
        matched_ids = {r.entry_id for r in matched_entries}
        matched_are_unnumbered = any(r.ref_number is None for r in matched_entries)
        for ref in references:
            if ref.is_cross_page_continuation_tail or ref.entry_id in matched_ids:
                continue
            has_letter_suffix = bool(ref.year_label and ref.year_label[-1].isalpha())
            if (
                not matched_are_unnumbered
                and ref.ref_number is not None
                and not has_letter_suffix
            ):
                continue
            if ref.year_label and ref.year_label.startswith(target_year_str):
                if any(
                    k.startswith(f"{first_surname}_") for k in ref.author_year_keys
                ):
                    conflicting_entries.append(ref)
                    diagnostics.append(
                        ReferenceEntryBindingDiagnostic(
                            entry_id=ref.entry_id,
                            ref_number=ref.ref_number,
                            year_label=ref.year_label,
                            decision="conflicting_same_author_year",
                            conflict_signals=[
                                f"same_surname_base_year:{first_surname}_{ref.year_label}"
                            ],
                        )
                    )

    notes: list[str] = []
    if conflicting_entries:
        notes.append(
            "same_surname_year_conflict_entries:"
            + ",".join(f"{r.entry_id}({r.year_label})" for r in conflicting_entries)
        )
    if ambiguous_conflict_entries:
        notes.append(
            "identifier_or_author_conflict_entries:"
            + ",".join(r.entry_id for r in ambiguous_conflict_entries)
        )

    if len(matched_entries) >= 1:
        status: Literal["bound", "ambiguous", "unbound"] = "bound"
    elif ambiguous_conflict_entries:
        status = "ambiguous"
    else:
        status = "unbound"

    conflicting_ay_keys: list[str] = []
    for ref in conflicting_entries:
        for k in ref.author_year_keys:
            if (
                ref.year_label
                and k.endswith(f"_{ref.year_label}")
                and k not in conflicting_ay_keys
            ):
                conflicting_ay_keys.append(k)

    matched_ay_keys: list[str] = []
    has_conflict = len(conflicting_entries) > 0
    for ref in matched_entries:
        added_for_ref = False
        if ref.author_year_keys:
            for k in ref.author_year_keys:
                k_surname = k.rsplit("_", 1)[0] if "_" in k else ""
                if k_surname in _NON_AUTHOR_SURNAME_STOPWORDS:
                    continue
                if target_surnames and not any(
                    k_surname == ts
                    or (
                        len(k_surname) >= 4
                        and len(ts) >= 4
                        and (k_surname.startswith(ts[:4]) or ts.startswith(k_surname[:4]))
                    )
                    for ts in target_surnames
                ):
                    continue
                if (
                    has_conflict
                    and ref.year_label
                    and ref.year_label[-1].isalpha()
                    and not k.endswith(f"_{ref.year_label}")
                ):
                    continue
                if k not in matched_ay_keys:
                    matched_ay_keys.append(k)
                added_for_ref = True
        if (
            not added_for_ref
            and first_surname
            and ref.year_label
            and _ref_contains_surname(_fold_ascii(ref.effective_text).lower(), first_surname)
        ):
            fallback_key = f"{first_surname}_{ref.year_label}"
            if fallback_key not in matched_ay_keys:
                matched_ay_keys.append(fallback_key)

    return TargetReferenceBinding(
        target_work_id=target_work.work_id,
        status=status,
        matched_entry_ids=[r.entry_id for r in matched_entries],
        matched_ref_numbers=[
            r.ref_number for r in matched_entries if r.ref_number is not None
        ],
        matched_year_labels=[
            r.year_label for r in matched_entries if r.year_label is not None
        ],
        matched_author_year_keys=matched_ay_keys,
        conflicting_entry_ids=[
            *[r.entry_id for r in conflicting_entries],
            *[
                r.entry_id
                for r in ambiguous_conflict_entries
                if r.entry_id not in {c.entry_id for c in conflicting_entries}
            ],
        ],
        conflicting_year_labels=[
            r.year_label for r in conflicting_entries if r.year_label is not None
        ],
        conflicting_author_year_keys=conflicting_ay_keys,
        notes=notes,
        entry_diagnostics=diagnostics,
    )


class ReferenceReverseVerificationReport(StrictModel):
    """Structured audit record for F2.4 reverse bibliography verification & autonomous recovery."""

    triggered: bool = False
    observed_signals: list[str] = Field(default_factory=list)
    detected_conflicts: list[str] = Field(default_factory=list)
    recheck_reason: str = ""
    inspected_raw_material_ids: list[str] = Field(default_factory=list)
    recovered_entry_ids: list[str] = Field(default_factory=list)
    previous_binding_status: str = ""
    previous_matched_entry_ids: list[str] = Field(default_factory=list)
    previous_author_year_keys: list[str] = Field(default_factory=list)
    new_binding_status: str = ""
    new_matched_entry_ids: list[str] = Field(default_factory=list)
    new_author_year_keys: list[str] = Field(default_factory=list)
    previous_anchor_count: int = 0
    new_anchor_count: int = 0
    rebinding_outcome: Literal[
        "not_needed",
        "rebound_recovered",
        "confirmed_valid_zero_anchors",
        "remained_ambiguous",
        "remained_unbound",
    ] = "not_needed"
    impact_summary: str = ""


def _count_direct_target_body_anchors(
    doc: Any,
    binding: TargetReferenceBinding,
    target_aliases: Sequence[str],
    known_dois: Sequence[str] = (),
) -> int:
    bound_nums = set(binding.matched_ref_numbers)
    bound_ay = set(binding.matched_author_year_keys)
    ref_spans = [
        (r.page, r.char_start, r.char_end) for r in getattr(doc, "references", ())
    ]
    doi_para_ids = {
        s.paragraph_id
        for s in getattr(doc, "sentences", ())
        if known_dois and any(d.lower() in s.text.lower() for d in known_dois)
    }
    hits = 0
    for s in getattr(doc, "sentences", ()):
        if any(
            rp == s.page and not (s.char_end <= rcs or s.char_start >= rce)
            for rp, rcs, rce in ref_spans
        ):
            continue
        if s.paragraph_id in doi_para_ids:
            continue
        matched = False
        for m in s.mentions:
            if m.style == "numeric" and (set(m.ref_keys) & bound_nums):
                matched = True
                break
            if m.style == "author_year" and (set(m.ref_keys) & bound_ay):
                matched = True
                break
        if not matched and target_aliases and text_mentions_any_alias(s.text, target_aliases):
            matched = True
        if matched:
            hits += 1
    return hits


def diagnose_and_recover_reference_binding(
    doc: Any,
    current_binding: TargetReferenceBinding,
    *,
    target_work: Work,
    target_aliases: Sequence[str] = (),
    extra_identifiers: Sequence[str] = (),
    recent_search_queries: Sequence[str] = (),
) -> tuple[TargetReferenceBinding, ReferenceReverseVerificationReport]:
    """Detect zero-anchor / metadata-conflict / misplaced-DOI anomalies and recover valid binding."""
    eff_aliases = list(dict.fromkeys([target_work.title, *target_aliases]))
    target_surnames = _extract_author_surnames(target_work.authors)
    first_surname = target_surnames[0] if target_surnames else None
    target_year = target_work.year
    known_dois, known_arxivs, known_acls = _extract_target_identifiers(
        target_work, extra_identifiers
    )
    prev_anchors = _count_direct_target_body_anchors(
        doc, current_binding, eff_aliases, known_dois=sorted(known_dois)
    )

    observed: list[str] = [
        f"binding_status={current_binding.status}",
        f"matched_entries={current_binding.matched_entry_ids}",
        f"matched_author_year_keys={current_binding.matched_author_year_keys}",
        f"body_anchor_hits={prev_anchors}",
    ]
    conflicts: list[str] = []
    inspected_ids: list[str] = []

    if current_binding.status == "bound" and prev_anchors == 0:
        conflicts.append("bound_with_zero_body_anchors")

    # Check if bound author_year_keys conflict with target metadata
    for ay in current_binding.matched_author_year_keys:
        if "_" not in ay:
            continue
        ay_surname, ay_ylbl = ay.rsplit("_", 1)
        ay_yr = int(ay_ylbl[:4]) if ay_ylbl[:4].isdigit() else None
        surname_ok = (not target_surnames) or any(
            ay_surname == ts
            or (len(ay_surname) >= 4 and len(ts) >= 4 and (ay_surname.startswith(ts[:4]) or ts.startswith(ay_surname[:4])))
            for ts in target_surnames
        )
        year_ok = (
            target_year is None
            or ay_yr is None
            or abs(ay_yr - target_year) <= 2
        )
        if not surname_ok or not year_ok:
            conflicts.append(
                f"bound_author_year_metadata_conflict:{ay}!=target({first_surname}_{target_year})"
            )

    # Check if target DOI/arXiv/ACL identifier exists on pages outside currently bound entries
    rmap = {r.entry_id: r for r in getattr(doc, "references", ())}
    bound_pages_spans = {
        (rmap[eid].page, rmap[eid].char_start, rmap[eid].char_end)
        for eid in current_binding.matched_entry_ids
        if eid in rmap
    }
    pages_with_unclaimed_id: list[int] = []
    all_id_needles = [
        *sorted(known_dois),
        *sorted(known_arxivs),
        *sorted(known_acls),
    ]
    for snap in getattr(doc, "pages", ()):
        low_pg = snap.normalized_page_text.lower()
        for needle in all_id_needles:
            idx = low_pg.find(needle.lower())
            if idx >= 0:
                in_bound_span = any(
                    pg == snap.page_num and cs <= idx < ce
                    for pg, cs, ce in bound_pages_spans
                )
                if not in_bound_span and snap.page_num not in pages_with_unclaimed_id:
                    pages_with_unclaimed_id.append(snap.page_num)
    if pages_with_unclaimed_id:
        conflicts.append(
            f"target_identifier_outside_bound_entry:pages={pages_with_unclaimed_id}"
        )

    # Check if recent exploration queries searched for a non-target author surname
    if recent_search_queries and target_surnames:
        for q in recent_search_queries:
            q_low = _fold_ascii(q).lower()
            ay_m = re.search(r"\b([a-z]{3,20})[_\s]+(?:et\s+al\.?\s*,?\s*)?((?:19|20)\d{2})\b", q_low)
            if ay_m:
                q_sur = ay_m.group(1)
                if q_sur not in set(target_surnames) and q_sur != "et":
                    conflicts.append(f"query_targets_non_target_author:{q}")

    if current_binding.status in {"ambiguous", "unbound"} and (
        pages_with_unclaimed_id or current_binding.conflicting_entry_ids
    ):
        conflicts.append(f"recoverable_{current_binding.status}_binding")

    if not conflicts:
        return current_binding, ReferenceReverseVerificationReport(
            triggered=False,
            observed_signals=observed,
            previous_binding_status=current_binding.status,
            previous_matched_entry_ids=list(current_binding.matched_entry_ids),
            previous_author_year_keys=list(current_binding.matched_author_year_keys),
            new_binding_status=current_binding.status,
            new_matched_entry_ids=list(current_binding.matched_entry_ids),
            new_author_year_keys=list(current_binding.matched_author_year_keys),
            previous_anchor_count=prev_anchors,
            new_anchor_count=prev_anchors,
            rebinding_outcome="not_needed",
        )

    # Triggered! Inspect candidate references & raw pages to attempt exact-slice recovery
    recovered_ids: list[str] = []
    updated_refs: list[ReferenceEntry] = []
    existing_spans: set[tuple[int, int, int]] = set()

    # Step A: Re-verify and sub-split any merged unnumbered `ReferenceEntry` in `doc.references`
    for ref in getattr(doc, "references", ()):
        inspected_ids.append(ref.entry_id)
        snap = doc.page_by_num(ref.page)
        if snap is None or ref.ref_number is not None:
            updated_refs.append(ref)
            existing_spans.add((ref.page, ref.char_start, ref.char_end))
            continue
        sub_spans = _subsplit_merged_reference_span(ref.text)
        if len(sub_spans) <= 1:
            updated_refs.append(ref)
            existing_spans.add((ref.page, ref.char_start, ref.char_end))
            continue
        for sub_idx, (sub_s, sub_e) in enumerate(sub_spans, start=1):
            abs_s = ref.char_start + sub_s
            abs_e = ref.char_start + sub_e
            sub_txt = snap.normalized_page_text[abs_s:abs_e]
            sub_id = f"{ref.entry_id}_sub{sub_idx}"
            new_entry = parse_reference_entry_metadata(
                entry_id=sub_id,
                page=ref.page,
                char_start=abs_s,
                char_end=abs_e,
                text=sub_txt,
                ref_number=None,
                page_sha256=snap.text_sha256,
                normalizer_version=ref.normalizer_version,
            )
            updated_refs.append(new_entry)
            existing_spans.add((ref.page, abs_s, abs_e))
            recovered_ids.append(sub_id)

    # Step B: Scan raw pages (e.g. non-standard bibliography heading or unclaimed DOI pages)
    candidate_page_nums = list(
        dict.fromkeys(
            [
                *pages_with_unclaimed_id,
                *(
                    [p.page_num for p in getattr(doc, "pages", ())[-max(1, min(15, len(doc.pages))):]]
                    if not updated_refs
                    else []
                ),
            ]
        )
    )
    for pg_num in candidate_page_nums:
        snap = doc.page_by_num(pg_num)
        if snap is None:
            continue
        inspected_ids.append(f"PAGE_{pg_num}")
        pg_txt = snap.normalized_page_text
        off = 0
        for line_idx, line in enumerate(pg_txt.split("\n"), start=1):
            line_start = off
            line_end = off + len(line)
            off = line_end + 1
            if not line.strip():
                continue
            rel_s, rel_e = _trim_running_header_footer_offsets(
                line,
                is_first_ref_on_page=(line_idx == 1),
                is_last_ref_on_page=True,
                has_ref_number=bool(re.match(r"^(?:\[\d{1,3}\]|\d{1,3}\.)\s+", line)),
            )
            trimmed = line[rel_s:rel_e]
            for sub_idx, (sub_s, sub_e) in enumerate(_subsplit_merged_reference_span(trimmed), start=1):
                abs_s = line_start + rel_s + sub_s
                abs_e = line_start + rel_s + sub_e
                if any(
                    ep == pg_num and not (abs_e <= ecs or abs_s >= ece)
                    for ep, ecs, ece in existing_spans
                ):
                    continue
                cand_txt = pg_txt[abs_s:abs_e]
                cand_fold = _fold_ascii(cand_txt).lower()
                cand_comp = _alnum_compact(cand_txt)
                has_id = any(nd.lower() in cand_fold for nd in all_id_needles)
                title_ok, _ = _check_title_match_in_ref(target_work.title, cand_fold, cand_comp)
                if not has_id and not title_ok:
                    continue
                m_num = re.match(r"^(?:\[(\d{1,3})\]|(\d{1,3})\.)\s+", cand_txt)
                r_num = (m_num.group(1) or m_num.group(2)) if m_num else None
                rec_id = f"REF_REC_p{pg_num}_{line_idx}_{sub_idx}"
                rec_entry = parse_reference_entry_metadata(
                    entry_id=rec_id,
                    page=pg_num,
                    char_start=abs_s,
                    char_end=abs_e,
                    text=cand_txt,
                    ref_number=r_num,
                    page_sha256=snap.text_sha256,
                )
                updated_refs.append(rec_entry)
                existing_spans.add((pg_num, abs_s, abs_e))
                recovered_ids.append(rec_id)

    doc.references = updated_refs
    new_binding = bind_target_references_from_list(
        updated_refs,
        target_work=target_work,
        excluded_markers=getattr(doc, "excluded_markers", ()),
        extra_identifiers=extra_identifiers,
    )
    new_anchors = _count_direct_target_body_anchors(
        doc, new_binding, eff_aliases, known_dois=sorted(known_dois)
    )

    binding_changed = (
        new_binding.status != current_binding.status
        or new_binding.matched_entry_ids != current_binding.matched_entry_ids
        or new_binding.matched_author_year_keys != current_binding.matched_author_year_keys
    )
    if new_binding.status == "bound" and (binding_changed or new_anchors > prev_anchors):
        outcome: Literal[
            "not_needed",
            "rebound_recovered",
            "confirmed_valid_zero_anchors",
            "remained_ambiguous",
            "remained_unbound",
        ] = "rebound_recovered"
        impact = (
            f"Rebound from {current_binding.matched_entry_ids}({current_binding.matched_author_year_keys}) "
            f"to {new_binding.matched_entry_ids}({new_binding.matched_author_year_keys}); "
            f"body anchor hits {prev_anchors} -> {new_anchors}."
        )
    elif new_binding.status == "bound":
        outcome = "confirmed_valid_zero_anchors"
        impact = (
            f"Verified bound entry {new_binding.matched_entry_ids} matches target metadata without conflict; "
            f"0 explicit in-text markers detected (requires fulltext/search inspection)."
        )
    elif new_binding.status == "ambiguous":
        outcome = "remained_ambiguous"
        impact = f"Target binding remained ambiguous after reverse check ({new_binding.conflicting_entry_ids})."
    else:
        outcome = "remained_unbound"
        impact = "Target work absent from bibliography after scanning candidate reference pages."

    report = ReferenceReverseVerificationReport(
        triggered=True,
        observed_signals=observed,
        detected_conflicts=conflicts,
        recheck_reason=f"Triggered reverse bibliography verification due to: {', '.join(conflicts)}",
        inspected_raw_material_ids=inspected_ids[:40],
        recovered_entry_ids=recovered_ids,
        previous_binding_status=current_binding.status,
        previous_matched_entry_ids=list(current_binding.matched_entry_ids),
        previous_author_year_keys=list(current_binding.matched_author_year_keys),
        new_binding_status=new_binding.status,
        new_matched_entry_ids=list(new_binding.matched_entry_ids),
        new_author_year_keys=list(new_binding.matched_author_year_keys),
        previous_anchor_count=prev_anchors,
        new_anchor_count=new_anchors,
        rebinding_outcome=outcome,
        impact_summary=impact,
    )
    return new_binding, report


# ---------------------------------------------------------------------------
# 4. Subproblem 3 — In-Text Mention Parsing & Sentence-to-Entry/Contribution Attribution
# ---------------------------------------------------------------------------


def expand_numeric_citation_text(raw: str) -> tuple[list[str], bool, bool]:
    """Parse `[8]`, `[7]–[9]`, `[11, 12, 2]`, `[2, 5-7]` -> `(ref_keys, is_grouped, is_range)`."""
    cross_bracket = re.fullmatch(
        r"\[\s*(\d{1,3})\s*\]\s*[–—\-]{1,2}\s*\[\s*(\d{1,3})\s*\]",
        raw.strip(),
    )
    if cross_bracket:
        lo, hi = int(cross_bracket.group(1)), int(cross_bracket.group(2))
        if 1 <= lo <= hi <= 500 and (hi - lo) <= 50:
            keys = [str(k) for k in range(lo, hi + 1)]
            return keys, len(keys) > 1, True
        return [], False, False

    inner = raw.strip()[1:-1]
    parts = [p.strip() for p in inner.split(",") if p.strip()]
    keys: list[str] = []
    has_range = False
    for part in parts:
        rm = re.fullmatch(r"(\d{1,3})\s*[–—\-]{1,2}\s*(\d{1,3})", part)
        if rm:
            lo, hi = int(rm.group(1)), int(rm.group(2))
            if lo == 0 or lo > hi or (hi - lo) > 50:
                return [], False, False
            has_range = True
            for k in range(lo, hi + 1):
                sk = str(k)
                if sk not in keys:
                    keys.append(sk)
        elif part.isdigit():
            val = int(part)
            if val == 0 or val > 500:
                return [], False, False
            sk = str(val)
            if sk not in keys:
                keys.append(sk)
        else:
            return [], False, False
    return keys, (len(keys) > 1 or has_range), has_range


def extract_sentence_mentions(
    sentence_text: str,
    *,
    sentence_id: str,
    page: int,
    sent_char_start: int,
) -> list[CitationMention]:
    mentions: list[CitationMention] = []
    m_counter = 0
    occupied_spans: list[tuple[int, int]] = []

    for hit in _NUMERIC_CITATION_RE.finditer(sentence_text):
        keys, is_grouped, is_range = expand_numeric_citation_text(hit.group(0))
        if not keys:
            continue
        m_counter += 1
        s_off = sent_char_start + hit.start()
        e_off = sent_char_start + hit.end()
        occupied_spans.append((hit.start(), hit.end()))
        mentions.append(
            CitationMention(
                mention_id=f"{sentence_id}:M{m_counter}",
                sentence_id=sentence_id,
                page=page,
                char_start=s_off,
                char_end=e_off,
                raw_text=hit.group(0),
                style="numeric",
                ref_keys=keys,
                is_grouped=is_grouped,
                is_range=is_range,
            )
        )

    for hit in _PAREN_AUTHOR_YEAR_GROUP_RE.finditer(sentence_text):
        inner = hit.group(1)
        sub_hits = list(_PAREN_ITEM_AUTHOR_YEAR_RE.finditer(inner))
        if not sub_hits:
            continue
        is_group = len(sub_hits) > 1 or ";" in inner
        occupied_spans.append((hit.start(), hit.end()))
        for sh in sub_hits:
            surname = sh.group(1) or sh.group(2) or sh.group(3)
            ylabel = sh.group(4)
            key = f"{surname.lower()}_{ylabel.lower()}"
            m_counter += 1
            mentions.append(
                CitationMention(
                    mention_id=f"{sentence_id}:M{m_counter}",
                    sentence_id=sentence_id,
                    page=page,
                    char_start=sent_char_start + hit.start() + 1 + sh.start(),
                    char_end=sent_char_start + hit.start() + 1 + sh.end(),
                    raw_text=sh.group(0),
                    style="author_year",
                    ref_keys=[key],
                    year_label=ylabel.lower(),
                    author_surname=surname,
                    is_grouped=is_group,
                    is_range=False,
                )
            )

    for hit in _NARRATIVE_AUTHOR_YEAR_RE.finditer(sentence_text):
        if any(
            not (hit.end() <= os_s or hit.start() >= os_e)
            for os_s, os_e in occupied_spans
        ):
            continue
        surname = hit.group(1) or hit.group(2) or hit.group(3)
        paren_pos = sentence_text.find("(", hit.start())
        years_in_paren = (
            _YEAR_WITH_SUFFIX_RE.findall(sentence_text[paren_pos : hit.end()])
            if paren_pos >= 0
            else []
        )
        if not years_in_paren:
            years_in_paren = [hit.group(4)]
        is_group = len(years_in_paren) > 1
        for ylabel in years_in_paren:
            key = f"{surname.lower()}_{ylabel.lower()}"
            m_counter += 1
            mentions.append(
                CitationMention(
                    mention_id=f"{sentence_id}:M{m_counter}",
                    sentence_id=sentence_id,
                    page=page,
                    char_start=sent_char_start + hit.start(),
                    char_end=sent_char_start + hit.end(),
                    raw_text=hit.group(0),
                    style="author_year",
                    ref_keys=[key],
                    year_label=ylabel.lower(),
                    author_surname=surname,
                    is_grouped=is_group,
                    is_range=False,
                )
            )

    return mentions


def attribute_sentence_to_target(
    sentence: Any,
    *,
    references: Sequence[ReferenceEntry],
    binding: TargetReferenceBinding,
    contributions: Sequence[Contribution] = (),
    target_title: str | None = None,
    excluded_markers: Sequence[ExcludedMarker] = (),
) -> SentenceAttributionReport:
    """Resolve which bound `ReferenceEntry` and `Contribution` a sentence points to."""
    num_to_eid = {
        r.ref_number: r.entry_id
        for r in references
        if r.ref_number is not None and r.entry_id in set(binding.matched_entry_ids)
    }
    ay_to_eids: dict[str, list[str]] = {}
    for r in references:
        if r.entry_id not in set(binding.matched_entry_ids):
            continue
        for k in r.author_year_keys:
            ay_to_eids.setdefault(k, []).append(r.entry_id)

    bound_nums = set(binding.matched_ref_numbers)
    bound_ay = set(binding.matched_author_year_keys)
    conflict_ay = set(binding.conflicting_author_year_keys)
    conflict_years = set(binding.conflicting_year_labels)
    bound_years = set(binding.matched_year_labels)

    matched_eids: list[str] = []
    matched_mids: list[str] = []
    has_singleton = False
    has_range = False
    has_group = False
    conflict_hits = 0
    ay_mentions_total = 0

    for m in sentence.mentions:
        hit_this = False
        if m.style == "numeric":
            overlap_nums = [nk for nk in m.ref_keys if nk in bound_nums]
            if overlap_nums:
                hit_this = True
                for nk in overlap_nums:
                    eid = num_to_eid.get(nk)
                    if eid and eid not in matched_eids:
                        matched_eids.append(eid)
        elif m.style == "author_year":
            ay_mentions_total += 1
            overlap_ay = [ak for ak in m.ref_keys if ak in bound_ay]
            if overlap_ay:
                hit_this = True
                for ak in overlap_ay:
                    for eid in ay_to_eids.get(ak, binding.matched_entry_ids):
                        if eid not in matched_eids:
                            matched_eids.append(eid)
            elif (conflict_ay and (set(m.ref_keys) & conflict_ay)) or (
                not conflict_ay
                and m.year_label
                and m.year_label in conflict_years
                and m.year_label not in bound_years
            ):
                conflict_hits += 1

        if hit_this:
            matched_mids.append(m.mention_id)
            if not m.is_grouped and not m.is_range:
                has_singleton = True
            elif m.is_range:
                has_range = True
            else:
                has_group = True

    if has_singleton:
        mult: Literal["none", "singleton", "grouped", "range"] = "singleton"
    elif has_range:
        mult = "range"
    elif has_group:
        mult = "grouped"
    else:
        mult = "none"

    matched_aliases: list[str] = []
    matched_contribs: list[str] = []
    generic_hits: list[str] = []

    if target_title and text_mentions_any_alias(sentence.text, [target_title]):
        matched_aliases.append(target_title)

    for c in contributions:
        c_terms = [c.name, *c.aliases]
        for term in c_terms:
            if text_mentions_any_alias(sentence.text, [term]):
                if term not in matched_aliases:
                    matched_aliases.append(term)
                if c.contribution_id not in matched_contribs:
                    matched_contribs.append(c.contribution_id)
        for gm in c.generic_mechanisms:
            if text_mentions_any_alias(sentence.text, [gm]) and gm not in generic_hits:
                generic_hits.append(gm)

    sent_low = sentence.text.lower()
    hits_excluded = any(
        (em.marker or "").strip().lower() in sent_low
        for em in excluded_markers
        if em.page == sentence.page and (em.marker or "").strip()
    )

    directly_cites = bool(matched_mids or matched_aliases) and not (
        hits_excluded and not matched_mids
    )
    suffix_conflict_only = (
        not matched_mids
        and not matched_aliases
        and ay_mentions_total > 0
        and conflict_hits == ay_mentions_total
    )
    generic_only = bool(generic_hits) and not directly_cites

    return SentenceAttributionReport(
        sentence_id=sentence.sentence_id,
        directly_cites_target=directly_cites,
        matched_entry_ids=matched_eids,
        matched_mention_ids=matched_mids,
        citation_multiplicity=mult,
        matched_alias_terms=matched_aliases,
        matched_contribution_ids=matched_contribs,
        generic_mechanism_terms=generic_hits,
        generic_mechanism_only=generic_only,
        has_suffix_conflict_only=suffix_conflict_only,
        hits_backend_excluded_marker=hits_excluded,
    )


# ---------------------------------------------------------------------------
# 5. Strict Per-Version Exploration Workspace Isolation
# ---------------------------------------------------------------------------


class ReadingFindingsState(StrictModel):
    """Per-version exploration & reading state (strictly isolated to one `version_id`)."""

    version_id: str | None = None
    binding: TargetReferenceBinding | None = None
    delivered_sentence_ids: list[str] = Field(default_factory=list)
    delivered_caption_ids: list[str] = Field(default_factory=list)
    delivered_reference_ids: list[str] = Field(default_factory=list)
    read_sentence_ids: list[str] = Field(default_factory=list)
    read_table_ids: list[str] = Field(default_factory=list)
    supporting_sentence_ids: list[str] = Field(default_factory=list)
    limiting_sentence_ids: list[str] = Field(default_factory=list)
    counterexample_sentence_ids: list[str] = Field(default_factory=list)
    counter_or_limiting_sentence_ids: list[str] = Field(default_factory=list)
    version_evidence_ids: list[str] = Field(default_factory=list)
    open_gaps: list[str] = Field(default_factory=list)
    history_summary: list[str] = Field(default_factory=list)
    latest_action_result: dict[str, Any] | None = None
    l4_proposition: L4DebiasedProposition | None = None

    def record_delivered_ids(
        self,
        *,
        sentence_ids: Sequence[str] = (),
        caption_ids: Sequence[str] = (),
        reference_ids: Sequence[str] = (),
    ) -> None:
        for sid in sentence_ids:
            if sid not in self.delivered_sentence_ids:
                self.delivered_sentence_ids.append(sid)
        for cid in caption_ids:
            if cid not in self.delivered_caption_ids:
                self.delivered_caption_ids.append(cid)
        for rid in reference_ids:
            if rid not in self.delivered_reference_ids:
                self.delivered_reference_ids.append(rid)


class VersionWorkspaceRegistry(StrictModel):
    """Container isolating `ReadingFindingsState` strictly by `version_id`.

    Switching active version via `switch_to(new_version_id)` never carries bare sentence IDs,
    delivered material sets, supporting/limiting/counterexample sentences, reference bindings,
    or open gaps from a prior version!
    """

    workspaces: dict[str, ReadingFindingsState] = Field(default_factory=dict)

    def get_or_create(self, version_id: str) -> ReadingFindingsState:
        if version_id not in self.workspaces:
            self.workspaces[version_id] = ReadingFindingsState(
                version_id=version_id
            )
        return self.workspaces[version_id]
