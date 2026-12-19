"""Clean bibliography parsing, RapidFuzz target binding & disambiguation (`agent/bibliography.py`).

Improvements over the legacy regex stack:
1. Consumes cleanly separated Markdown list items from `pymupdf4llm` (eliminating
   hundreds of lines of ACL line-wrap / running-header / merged-block workarounds).
2. Normalizes leading zeros in numeric references (`[07]` -> `"7"`).
3. Uses exact ASCII-folded surnames (never 4-char prefixes, eliminating `Chen == Cheng`).
4. Extracts arXiv IDs ONLY from explicit `arXiv:` / `arxiv.org/` / `10.48550/arXiv.` prefixes
   (never matching random digits inside IEEE DOIs).
5. Fixes the `2018a/2018b` (`2024a/2024b`) base-year bug: detects same-author-same-year
   conflicts against the MATCHED bibliography entry's base year rather than `target_work.year`.
6. Supports an optional structured LLM disambiguation fallback for the rare (~5%) untitled
   or malformed bibliography entries, grounding the chosen entry back to `norm-v2`.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Awaitable, Literal

from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

from .grounding import GroundedSlice, fold_ascii, ground_quote
from .parser import ParsedPaperDocument
from .contracts import Work

_REF_NUM_PREFIX_RE = re.compile(r"^(?:\[\s*(\d{1,4})\s*\]|(\d{1,4})[.)])\s+")
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s,;)\]>\"'⟨⟩«»›‹（）【】《》]+)", re.IGNORECASE)
_EXPLICIT_ARXIV_RE = re.compile(
    r"(?:arXiv\s*[:.]\s*|arxiv\.org/(?:abs|pdf)/|10\.48550/arXiv\.|\bCoRR[\s,]+abs/|\babs/)(\d{4}\.\d{4,5})(?:v\d+)?\b",
    re.IGNORECASE,
)
_YEAR_LABEL_RE = re.compile(r"\b((?:19|20)\d{2}[a-z]?)\b")
_PAREN_YEAR_RE = re.compile(r"\(\s*((?:19|20)\d{2}[a-z]?)\s*\)")
_AFTER_DOT_YEAR_RE = re.compile(r"\.\s+((?:19|20)\d{2}[a-z]?)[.,]\s+")


class ParsedReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref_id: str
    page: int = Field(ge=1)
    raw_text: str
    ref_number: str | None = None
    first_author_surname: str = ""
    year_label: str | None = None
    base_year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    grounded: GroundedSlice | None = None


class ReferenceBindingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["bound", "ambiguous", "unmatched"]
    matched_refs: list[ParsedReference] = Field(default_factory=list)
    conflict_refs: list[ParsedReference] = Field(default_factory=list)
    target_markers: list[str] = Field(default_factory=list)
    conflict_markers: list[str] = Field(default_factory=list)
    diagnostic: str = ""
    used_llm_fallback: bool = False


class _LLMBiblioChoice(BaseModel):
    model_config = ConfigDict(extra="ignore")

    matched_ref_ids: list[str]
    conflict_ref_ids: list[str]
    reason: str


def normalize_doi(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", raw.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"^doi\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.rstrip(".,;)]}>\"' ")
    return cleaned.lower() if cleaned.startswith("10.") else None


def extract_explicit_arxiv_id(raw: str | None) -> str | None:
    if not raw:
        return None
    m = _EXPLICIT_ARXIV_RE.search(raw)
    return m.group(1) if m else None


def _clean_md_text(text: str) -> str:
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    t = re.sub(r"[*_`]+", "", t)
    return re.sub(r"\s+", " ", t).strip()


def _extract_first_surname(entry_text: str) -> str:
    """Extract canonical ASCII-folded lowercase surname of the first author in a reference."""
    body = _REF_NUM_PREFIX_RE.sub("", _clean_md_text(entry_text)).strip()
    head = body[:100]
    # Format A: `Young, S., ...` or `Chen, Y., ...`
    m_comma = re.match(r"^([A-Za-zÀ-ÖØ-öø-ÿ'’\-]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ'’\-]+)?)\s*,", head)
    if m_comma:
        cand = m_comma.group(1).strip()
        # Distinguish `Yushen Chen, ...` (First Last,) from `Young, S.` (Last, Initial)
        parts = cand.split()
        if len(parts) == 1:
            return fold_ascii(parts[0]).lower().strip(".,;:'\"-")
        # If part[0] is initials like `Y.` or `S. J.`, surname is last part
        if len(parts) >= 2:
            # Handle tight-kerning `Y ushen Chen` -> if first token is 1 letter without dot, check next
            return fold_ascii(parts[-1]).lower().strip(".,;:'\"-")
    # Format B: `Y. Chen, ...` or `Yushen Chen, ...`
    m_first_last = re.match(r"^(?:[A-Z]\.\s*)+([A-Za-zÀ-ÖØ-öø-ÿ'’\-]+)", head)
    if m_first_last:
        return fold_ascii(m_first_last.group(1)).lower().strip(".,;:'\"-")
    # Format C: `Young S, ...` (Springer commaless)
    m_springer = re.match(r"^([A-Za-zÀ-ÖØ-öø-ÿ'’\-]{2,25})\s+[A-Z]{1,3}\b", head)
    if m_springer:
        return fold_ascii(m_springer.group(1)).lower().strip(".,;:'\"-")
    # Format D: `Yushen Chen and ...` / `Alice Zhang. 2021.` / `Yushen Chen et al.` (ACL/NeurIPS commaless)
    m_et_al = re.match(r"^([A-Za-zÀ-ÖØ-öø-ÿ'’\-]{2,30})\s+et\s+al\b", head)
    if m_et_al:
        return fold_ascii(m_et_al.group(1)).lower().strip(".,;:'\"-")
    m_full_name = re.match(
        r"^(?:[A-Za-zÀ-ÖØ-öø-ÿ'’\-]+\.?\s+){1,3}([A-Za-zÀ-ÖØ-öø-ÿ'’\-]{2,30})(?=\s+(?:and\b|et\s+al\b|&)|\s*[.(])",
        head,
    )
    if m_full_name:
        return fold_ascii(m_full_name.group(1)).lower().strip(".,;:'\"-")
    return ""


def _extract_publication_year_label(entry_text: str) -> tuple[str | None, int | None]:
    """Extract publication year (preferring explicit parenthesized / post-author year over title/venue years)."""
    cleaned = _clean_md_text(entry_text)
    # 1. Explicit `(2010)` or `(2018a)` near author block
    m_paren = _PAREN_YEAR_RE.search(cleaned[:260])
    if m_paren:
        yl = m_paren.group(1).lower()
        return yl, int(yl[:4])
    # 2. ACL/author-year style `. 2024a.` or `. 2024.`
    m_dot = _AFTER_DOT_YEAR_RE.search(cleaned[:260])
    if m_dot:
        yl = m_dot.group(1).lower()
        return yl, int(yl[:4])
    # 3. Fallback: prefer suffixed year (`2018a`), else last plausible year in entry (outside arXiv IDs/DOIs)
    without_ids = _DOI_RE.sub("", _EXPLICIT_ARXIV_RE.sub("", cleaned))
    years = [y.lower() for y in _YEAR_LABEL_RE.findall(without_ids) if 1950 <= int(y[:4]) <= 2030]
    if not years:
        return None, None
    suffixed = [y for y in years if y[-1].isalpha()]
    chosen = suffixed[0] if suffixed else years[-1]
    return chosen, int(chosen[:4])


def parse_references(doc: ParsedPaperDocument) -> list[ParsedReference]:
    """Build structured `ParsedReference` items from `ParsedPaperDocument`."""
    raw_items: list[tuple[int, str]] = list(doc.raw_reference_items)
    if not raw_items:
        # Fallback to norm-v2 blocks marked `kind == "reference"`
        for p_idx, blocks in enumerate(doc.audit_pages.page_blocks):
            for blk in blocks:
                if blk.kind == "reference" and blk.text.strip():
                    raw_items.append((p_idx + 1, blk.text.strip()))

    refs: list[ParsedReference] = []
    per_page_counter: dict[int, int] = {}
    for page_num, raw_text in raw_items:
        cleaned = _clean_md_text(raw_text)
        if len(cleaned) < 18:
            continue
        m_num = _REF_NUM_PREFIX_RE.match(cleaned)
        ref_num: str | None = None
        if m_num:
            num_str = m_num.group(1) or m_num.group(2)
            ref_num = str(int(num_str))  # strip leading zeros consistently
        per_page_counter[page_num] = per_page_counter.get(page_num, 0) + 1
        ref_id = f"REF_{ref_num}" if ref_num else f"REF_p{page_num}_{per_page_counter[page_num]:03d}"

        doi_m = _DOI_RE.search(cleaned)
        doi = normalize_doi(doi_m.group(1)) if doi_m else None
        arxiv_id = extract_explicit_arxiv_id(cleaned)
        year_label, base_year = _extract_publication_year_label(cleaned)
        surname = _extract_first_surname(cleaned)

        refs.append(
            ParsedReference(
                ref_id=ref_id,
                page=page_num,
                raw_text=cleaned,
                ref_number=ref_num,
                first_author_surname=surname,
                year_label=year_label,
                base_year=base_year,
                doi=doi,
                arxiv_id=arxiv_id,
            )
        )
    return refs


def _target_identifiers(target: Work) -> tuple[set[str], set[str]]:
    dois: set[str] = set()
    arxivs: set[str] = set()
    for val in (target.source_ids or {}).values():
        if not val:
            continue
        s = str(val)
        d = normalize_doi(s)
        if d:
            dois.add(d)
        a = extract_explicit_arxiv_id(s)
        if a:
            arxivs.add(a)
    return dois, arxivs


def _target_surnames(target: Work) -> list[str]:
    surnames: list[str] = []
    for name in target.authors or []:
        parts = [p for p in re.split(r"[\s,]+", name.strip()) if p]
        if parts:
            surnames.append(fold_ascii(parts[-1]).lower().strip(".,;:'\"-"))
    return surnames


def _entry_contains_exact_surname(entry_text: str, surname: str) -> bool:
    """Exact word-level surname check (allows single internal kerning space like `Y u`, never prefix collision)."""
    if not surname or len(surname) < 2:
        return False
    folded = fold_ascii(entry_text).lower()
    if re.search(rf"(?<![a-z]){re.escape(surname)}(?![a-z])", folded):
        return True
    # Single kerning space after first character (e.g. `k. y u` / `c hen`)
    spaced = f"{re.escape(surname[0])}\\s+{re.escape(surname[1:])}"
    return bool(re.search(rf"(?<![a-z]){spaced}(?![a-z])", folded))


def _score_reference_candidate(
    ref: ParsedReference,
    target: Work,
    target_dois: set[str],
    target_arxivs: set[str],
    target_surnames: list[str],
) -> tuple[float, list[str]]:
    reasons: list[str] = []
    # 1. Authoritative identifier match (exact DOI or explicit arXiv ID)
    if ref.doi and ref.doi in target_dois:
        return 100.0, ["exact_doi"]
    if ref.arxiv_id and ref.arxiv_id in target_arxivs:
        return 100.0, ["exact_arxiv"]

    # 2. Title similarity via RapidFuzz
    t_title = fold_ascii(target.title or "").lower()
    r_text = fold_ascii(ref.raw_text).lower()
    t_clean = re.sub(r"[^a-z0-9\s]", " ", t_title)
    t_clean = re.sub(r"\s+", " ", t_clean).strip()
    r_clean = re.sub(r"[^a-z0-9\s]", " ", r_text)
    r_clean = re.sub(r"\s+", " ", r_clean).strip()

    if not t_clean:
        return 0.0, []

    partial = float(fuzz.partial_ratio(t_clean, r_clean))
    token_set = float(fuzz.token_set_ratio(t_clean, r_clean))
    # Also check compact no-space title match for tight-kerning PDFs
    t_compact = t_clean.replace(" ", "")
    r_compact = r_clean.replace(" ", "")
    exact_compact = len(t_compact) >= 18 and t_compact in r_compact

    title_score = 98.0 if exact_compact else (0.65 * partial + 0.35 * token_set)

    # 3. Author corroboration (exact surname match — never 4-char prefix!)
    first_surname = target_surnames[0] if target_surnames else ""
    first_author_match = bool(first_surname and (ref.first_author_surname == first_surname or _entry_contains_exact_surname(ref.raw_text[:140], first_surname)))
    matched_surnames = sum(1 for sn in target_surnames if _entry_contains_exact_surname(ref.raw_text[:260], sn))

    # Guard against head-author conflicts (e.g. Yoon 2024 vs Young 2010)
    if first_surname and ref.first_author_surname and ref.first_author_surname != first_surname and not first_author_match:
        if not exact_compact:
            title_score -= 18.0

    score = title_score
    if exact_compact:
        reasons.append("exact_compact_title")
    elif title_score >= 82.0:
        reasons.append(f"title_sim={title_score:.1f}")
    if first_author_match:
        score += 6.0
        reasons.append("first_author")
    if matched_surnames >= 2:
        score += 4.0
        reasons.append(f"authors={matched_surnames}")
    if target.year and ref.base_year and abs(ref.base_year - target.year) <= 2:
        score += 2.0
        reasons.append(f"year={ref.year_label}")

    return score, reasons


def _build_markers(
    matched_refs: list[ParsedReference],
    conflict_refs: list[ParsedReference],
    target: Work,
) -> tuple[list[str], list[str]]:
    """Construct unambiguous in-text target markers and conflict markers."""
    target_markers: list[str] = []
    conflict_markers: list[str] = []

    target_surnames = _target_surnames(target)
    first_surname_cap = (target.authors[0].split()[-1] if target.authors else "").strip()

    for r in matched_refs:
        if r.ref_number:
            target_markers.append(f"[{r.ref_number}]")
        if first_surname_cap and r.year_label:
            target_markers.append(f"{first_surname_cap} et al., {r.year_label}")
            target_markers.append(f"{first_surname_cap} et al. ({r.year_label})")
            # Only add unsuffixed base year if there are NO same-surname-same-year conflicts
            if not conflict_refs and r.base_year and r.year_label != str(r.base_year):
                target_markers.append(f"{first_surname_cap} et al., {r.base_year}")

    for c in conflict_refs:
        if c.ref_number:
            conflict_markers.append(f"[{c.ref_number}]")
        if first_surname_cap and c.year_label:
            conflict_markers.append(f"{first_surname_cap} et al., {c.year_label}")
            conflict_markers.append(f"{first_surname_cap} et al. ({c.year_label})")

    return list(dict.fromkeys(target_markers)), list(dict.fromkeys(conflict_markers))


def _finalize_binding(
    doc: ParsedPaperDocument,
    all_refs: list[ParsedReference],
    matched: list[ParsedReference],
    target: Work,
    *,
    diagnostic: str,
    used_llm: bool = False,
) -> ReferenceBindingResult:
    # Ground each matched reference back onto norm-v2
    for ref in matched:
        if ref.grounded is None:
            ref.grounded = ground_quote(ref.raw_text, doc.audit_pages, page_hint=ref.page)

    # FIXED 2018a/2018b base-year conflict check: compare against MATCHED entries' base years!
    matched_ids = {r.ref_id for r in matched}
    matched_base_years = {r.base_year for r in matched if r.base_year is not None}
    target_first_surnames = {
        r.first_author_surname for r in matched if r.first_author_surname
    }
    if not target_first_surnames and target.authors:
        target_first_surnames.add(fold_ascii(target.authors[0].split()[-1]).lower())

    conflicts: list[ParsedReference] = []
    for ref in all_refs:
        if ref.ref_id in matched_ids:
            continue
        if (
            ref.first_author_surname
            and ref.first_author_surname in target_first_surnames
            and ref.base_year is not None
            and ref.base_year in matched_base_years
        ):
            conflicts.append(ref)

    t_markers, c_markers = _build_markers(matched, conflicts, target)
    return ReferenceBindingResult(
        status="bound" if matched else "unmatched",
        matched_refs=matched,
        conflict_refs=conflicts,
        target_markers=t_markers,
        conflict_markers=c_markers,
        diagnostic=diagnostic,
        used_llm_fallback=used_llm,
    )


def bind_target_reference(
    doc: ParsedPaperDocument,
    target: Work,
) -> ReferenceBindingResult:
    """Deterministically bind a target work to its reference entry(ies) in `doc`."""
    all_refs = parse_references(doc)
    if not all_refs:
        return ReferenceBindingResult(status="unmatched", diagnostic="no_references_parsed")

    target_dois, target_arxivs = _target_identifiers(target)
    target_surnames = _target_surnames(target)

    scored: list[tuple[float, list[str], ParsedReference]] = []
    for ref in all_refs:
        sc, reasons = _score_reference_candidate(ref, target, target_dois, target_arxivs, target_surnames)
        scored.append((sc, reasons, ref))
    scored.sort(key=lambda x: x[0], reverse=True)

    # 1. Exact DOI / arXiv hits win unconditionally
    exact_hits = [ref for sc, reasons, ref in scored if sc >= 100.0]
    if exact_hits:
        return _finalize_binding(
            doc, all_refs, exact_hits, target, diagnostic="matched_by_exact_identifier"
        )

    best_score, best_reasons, best_ref = scored[0]
    if best_score >= 90.0:
        # Also include any duplicate reference entry of the same paper (e.g. preprint + published) above 92
        matched = [ref for sc, _, ref in scored if sc >= max(92.0, best_score - 3.0)]
        return _finalize_binding(
            doc,
            all_refs,
            matched or [best_ref],
            target,
            diagnostic=f"matched_high_confidence:{best_score:.1f}:{','.join(best_reasons)}",
        )

    if 76.0 <= best_score < 90.0:
        return ReferenceBindingResult(
            status="ambiguous",
            matched_refs=[ref for sc, _, ref in scored[:5] if sc >= 70.0],
            diagnostic=f"ambiguous_top_score:{best_score:.1f}",
        )

    return ReferenceBindingResult(
        status="unmatched",
        diagnostic=f"below_threshold:top={best_score:.1f}",
    )


async def bind_target_reference_with_fallback(
    doc: ParsedPaperDocument,
    target: Work,
    *,
    llm_disambiguator: Callable[[Work, list[ParsedReference]], Awaitable[_LLMBiblioChoice]] | None = None,
) -> ReferenceBindingResult:
    """Bind deterministically first; invoke lightweight LLM disambiguation ONLY for ~5% ambiguous/unmatched cases."""
    res = bind_target_reference(doc, target)
    if res.status == "bound" or llm_disambiguator is None:
        return res

    all_refs = parse_references(doc)
    if not all_refs:
        return res

    target_dois, target_arxivs = _target_identifiers(target)
    target_surnames = _target_surnames(target)
    ranked = sorted(
        all_refs,
        key=lambda r: _score_reference_candidate(r, target, target_dois, target_arxivs, target_surnames)[0],
        reverse=True,
    )[:15]

    choice = await llm_disambiguator(target, ranked)
    ref_map = {r.ref_id: r for r in ranked}
    chosen = [ref_map[rid] for rid in dict.fromkeys(choice.matched_ref_ids) if rid in ref_map]
    # Deterministic sanity guard: one target work has at most 2 entries (preprint + published) in a bibliography
    if not chosen or len(chosen) > 2:
        return res
    return _finalize_binding(
        doc,
        all_refs,
        chosen,
        target,
        diagnostic=f"llm_disambiguated:{choice.reason[:120]}",
        used_llm=True,
    )


def find_target_anchor_windows(
    doc: ParsedPaperDocument,
    binding: ReferenceBindingResult,
    target: Work,
    *,
    aliases: list[str] | None = None,
    window_neighbors: int = 2,
    max_windows: int = 12,
) -> list[dict[str, Any]]:
    """Locate body paragraphs mentioning the target via bound markers or target-exclusive aliases.

    Returns coherent ±`window_neighbors` paragraph Markdown windows in document order (never reversed!).
    """
    if not doc.paragraphs:
        return []

    ref_nums = {r.ref_number for r in binding.matched_refs if r.ref_number}
    first_surname = fold_ascii(target.authors[0].split()[-1]).lower() if target.authors else ""
    matched_years = {r.year_label.lower() for r in binding.matched_refs if r.year_label}
    conflict_years = {r.year_label.lower() for r in binding.conflict_refs if r.year_label}

    # Compile safe alias patterns (explicitly skip short/generic strings < 4 chars)
    clean_aliases = [a.strip() for a in (aliases or []) if a and len(a.strip()) >= 4]
    if ":" in (target.title or ""):
        prefix = target.title.split(":", 1)[0].strip()
        if 3 <= len(prefix) <= 28 and len(prefix.split()) <= 3:
            clean_aliases.append(prefix)
    clean_aliases = list(dict.fromkeys(clean_aliases))

    def _matches_numeric(text: str) -> str | None:
        if not ref_nums:
            return None
        for m in re.finditer(r"\[(\d{1,4}(?:\s*[,;–\-]\s*\d{1,4})*)\]", text):
            inner = m.group(1)
            for part in re.split(r"[,;]", inner):
                bounds = re.split(r"[–\-]", part.strip())
                try:
                    lo = int(bounds[0].strip())
                    hi = int(bounds[-1].strip())
                except ValueError:
                    continue
                for rn in ref_nums:
                    if lo <= int(rn) <= hi:
                        return m.group(0)
        return None

    def _matches_author_year(text: str) -> str | None:
        if not first_surname or not matched_years:
            return None
        folded = fold_ascii(text).lower()
        # Allow markdown italics around `et al.` (`_et al._`), line breaks, and tight kerning (`Younget al.`)
        pat = re.compile(
            rf"(?<![a-z]){re.escape(first_surname)}(?:\b|(?=et\s*al))"
            rf"(?:(?:_?et\s+al\.?_?)|[^;]){{0,65}}?\b((?:19|20)\d{{2}}[a-z]?)\b"
        )
        for m in pat.finditer(folded):
            yr = m.group(1)
            if yr in conflict_years:
                continue
            if yr in matched_years or (not conflict_years and any(my[:4] == yr[:4] for my in matched_years)):
                return text[m.start() : m.end()]
        return None

    def _matches_alias(text: str) -> str | None:
        low = fold_ascii(text).lower()
        for al in clean_aliases:
            al_low = fold_ascii(al).lower()
            if re.search(rf"(?<![a-z0-9]){re.escape(al_low)}(?![a-z0-9])", low):
                return al
        return None

    hit_indices: list[tuple[int, str]] = []
    for idx, para in enumerate(doc.paragraphs):
        anchor = _matches_numeric(para.text) or _matches_author_year(para.text) or _matches_alias(para.text)
        if anchor:
            hit_indices.append((idx, anchor))

    # Merge overlapping paragraph windows cleanly in document order
    windows: list[dict[str, Any]] = []
    merged_ranges: list[tuple[int, int, list[str]]] = []
    for idx, anchor in hit_indices:
        lo = max(0, idx - window_neighbors)
        hi = min(len(doc.paragraphs) - 1, idx + window_neighbors)
        if merged_ranges and lo <= merged_ranges[-1][1] + 1:
            prev_lo, prev_hi, prev_anchors = merged_ranges[-1]
            merged_ranges[-1] = (prev_lo, max(prev_hi, hi), [*prev_anchors, anchor])
        else:
            merged_ranges.append((lo, hi, [anchor]))

    for lo, hi, anchors in merged_ranges[:max_windows]:
        slice_paras = doc.paragraphs[lo : hi + 1]
        p_start = slice_paras[0].page
        p_end = slice_paras[-1].page
        # Ensure pages in this window have layout-upgraded text if long monograph
        pages_text = "\n\n".join(
            f"--- Page {p.page} ({p.section}) ---\n{p.text}" for p in slice_paras
        )
        windows.append(
            {
                "page_start": p_start,
                "page_end": p_end,
                "section": slice_paras[0].section,
                "anchors": list(dict.fromkeys(anchors)),
                "markdown": pages_text,
            }
        )
    return windows
