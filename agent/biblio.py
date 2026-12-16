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
    r"\b([A-Z][A-Za-z'’\-]+)(?:\s+et\s+al\.?|\s+(?:and|&)\s+[A-Z][A-Za-z'’\-]+)?\s*\(((?:19|20)\d{2}[a-z]?)(?:\s*,\s*((?:19|20)\d{2}[a-z]?))*\)"
)

_PAREN_ITEM_AUTHOR_YEAR_RE = re.compile(
    r"([A-Z][A-Za-z'’\-]+)(?:\s+et\s+al\.?|\s+(?:and|&)\s+[A-Z][A-Za-z'’\-]+)?,?\s*((?:19|20)\d{2}[a-z]?)\b"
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
    springer_first = _SPRINGER_AUTHOR_YEAR_REF_START_RE.match(body_ascii)
    comma_first = re.match(r"^([A-Z]\s?[A-Za-z'’\-]+),", body_ascii)
    init_first = re.match(r"^(?:[A-Z]\.\s*)+([A-Z]\s?[A-Za-z'’\-]+)\b", body_ascii)
    given_first = re.match(
        r"^[A-Z]\s?[a-z]+\s+(?:[A-Z]\.\s*)?([A-Z]\s?[A-Za-z'’\-]+)\b",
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
    r"^(?:[a-z]|pages?\s+\d|pp\.\s*\d|vol\.\s*\d|volume\s+\d|"
    r"in\s+(?:proceedings|proc\.|advances|findings|transactions|journal|international|annual|ieee|acm)\b|"
    r"arxiv(?:\s+preprint|:)|https?://|doi:|10\.\d{4,9}/|\d+\s*[–\-]\s*\d+\.?$)",
    re.IGNORECASE,
)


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
    - Entry IDs (`REF_<num>` or `REF_p<page>_<counter:03d>`) and single-page `[char_start, char_end)`
      `text` slices remain 100% identical to `norm-v2`.
    - When an entry spills onto page `p+1`, the head entry on page `p` receives `full_entry_text`
      combining both halves and is re-parsed for `year_label` / `author_year_keys`, while the tail
      fragment is marked `is_cross_page_continuation_tail=True` so binding never double-counts or
      misses split titles/years!
    """
    references: list[ReferenceEntry] = []
    ref_counter = 0

    for snap, blocks in zip(pages, page_blocks):
        page_num = snap.page_num
        first_ref_on_page = True
        for blk in blocks:
            if blk.kind != "reference":
                continue
            ref_counter += 1
            ref_num = blk.meta.get("ref_number")
            entry_id = (
                f"REF_{ref_num}"
                if ref_num
                and not any(r.entry_id == f"REF_{ref_num}" for r in references)
                else f"REF_p{page_num}_{ref_counter:03d}"
            )

            is_cont = False
            if (
                first_ref_on_page
                and references
                and _is_cross_page_continuation(
                    references[-1], blk.text, ref_num, page_num
                )
            ):
                is_cont = True
                prev = references[-1]
                merged_text = f"{prev.text} {blk.text}"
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
                    continuation_char_start=blk.char_start,
                    continuation_char_end=blk.char_end,
                    is_cross_page_continuation_tail=False,
                )

            first_ref_on_page = False
            references.append(
                parse_reference_entry_metadata(
                    entry_id=entry_id,
                    page=page_num,
                    char_start=blk.char_start,
                    char_end=blk.char_end,
                    text=blk.text,
                    ref_number=ref_num,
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
        elif ref_non_arxiv_dois and non_arxiv_target_dois:
            if not (ref_non_arxiv_dois & non_arxiv_target_dois):
                conflicts.append(
                    f"doi_conflict:ref={sorted(ref_non_arxiv_dois)[0]}!=target={sorted(non_arxiv_target_dois)[0]}"
                )

        if ref_arxivs & known_arxivs:
            signals.append(f"arxiv_match:{sorted(ref_arxivs & known_arxivs)[0]}")
        elif ref_arxivs and known_arxivs:
            if not (ref_arxivs & known_arxivs):
                conflicts.append(
                    f"arxiv_conflict:ref={sorted(ref_arxivs)[0]}!=target={sorted(known_arxivs)[0]}"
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

        # Check conflict rules!
        if target_surnames and not matched_surnames and not has_id_match:
            conflicts.append("zero_target_authors_in_reference_entry")
        if not year_compatible and not has_id_match:
            conflicts.append(f"year_mismatch:ref={ref_years},target={target_year}")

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
        if ref.author_year_keys:
            for k in ref.author_year_keys:
                if (
                    has_conflict
                    and ref.year_label
                    and ref.year_label[-1].isalpha()
                    and not k.endswith(f"_{ref.year_label}")
                ):
                    continue
                if k not in matched_ay_keys:
                    matched_ay_keys.append(k)
        elif (
            first_surname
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
            surname = sh.group(1)
            ylabel = sh.group(2)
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
        surname = hit.group(1)
        paren_pos = sentence_text.find("(", hit.start())
        years_in_paren = (
            _YEAR_WITH_SUFFIX_RE.findall(sentence_text[paren_pos : hit.end()])
            if paren_pos >= 0
            else []
        )
        if not years_in_paren:
            years_in_paren = [hit.group(2)]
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
