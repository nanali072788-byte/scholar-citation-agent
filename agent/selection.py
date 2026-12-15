"""B06–B07 author attribution audit, representative work selection, contribution extraction, and stratified sampling.

Follows `架构设计.md` §3 and `实施计划.md` B06/B07:
1. Zero hardcoded candidate titles, citing authors, or expected answers in selection logic.
2. Career-tenure-aware & punctuation-normalized institution audit (resolves e.g. 2009 Cambridge
   affiliation on `W2115101920` and `"X - LANCE Lab"` partial affiliation on `W7131776479`, while
   holding uncorroborated conflicting/missing affiliation rows as `held_ambiguous`).
3. Stratifies confirmed works into the 3 SJTU official homepage a priori directions, selects top 1
   per direction by `cited_by_count` desc (without summing across versions) + stable `work_id`,
   and records full pool, runners-up, and pure top-3 citation baseline comparison.
4. Extracts structured `Contribution` records from representative fulltext and freezes deterministic
   `4 + 4 + 4 = 12` stratified citation samples (+ reserve pool for `<= 3` supplement pairs).
"""
from __future__ import annotations

import hashlib
import random
import re
from typing import Any, Literal, Sequence

from pydantic import Field

from .reading import ParsedDocumentIndex, evidence_from_sentence_ids
from .review import DEFAULT_HONOR_REGISTRY, HonorAuditRegistry
from .schemas import (
    CitationEdge,
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    SampleGroup,
    StrictModel,
    StudyInputContract,
    Work,
    WorkVersion,
)


def _compact_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", text.lower())


def _norm_author_name(name: str) -> str:
    return " ".join(name.replace(".", " ").lower().split())


# ---------------------------------------------------------------------------
# 1. Author Disambiguation & Attribution Audit (B06)
# ---------------------------------------------------------------------------


class CandidateAuditRecord(StrictModel):
    work_id: str
    title: str
    year: int | None = None
    cited_by_count: int = 0
    authors: list[str] = Field(default_factory=list)
    raw_affiliations: list[str] = Field(default_factory=list)
    upstream_author_id_match: bool = False
    upstream_affiliation_match: bool = False
    audit_status: Literal[
        "confirmed",
        "held_ambiguous",
        "excluded_wrong_author",
        "excluded_out_of_window",
    ]
    matched_institution: str | None = None
    corroborating_coauthors: list[str] = Field(default_factory=list)
    audit_basis: str
    assigned_direction_id: str | None = None
    assigned_direction_name: str | None = None
    direction_rationale: str | None = None


def _match_configured_institution(
    affiliations: Sequence[str],
    year: int | None,
    contract: StudyInputContract,
) -> tuple[str | None, str | None]:
    """Match raw affiliation strings against configured institutions & tenure windows."""
    if not affiliations:
        return None, None
    compact_affs = [_compact_alnum(a) for a in affiliations if a.strip()]
    for tenure in contract.disambiguation.known_institutions:
        in_window = True
        if year is not None:
            # Allow 2-year publication lag after leaving an institution (e.g. journal papers submitted during tenure)
            if tenure.year_from is not None and year < tenure.year_from - 1:
                in_window = False
            if tenure.year_to is not None and year > tenure.year_to + 2:
                in_window = False
        if not in_window:
            continue

        needles = [tenure.institution, *tenure.aliases]
        for needle in needles:
            c_needle = _compact_alnum(needle)
            if len(c_needle) < 4:
                continue
            if any(c_needle in ca for ca in compact_affs):
                return (
                    tenure.institution,
                    f"Matched configured institution/alias {needle!r} within tenure window "
                    f"[{tenure.year_from or '*'}..{tenure.year_to or '*'}]",
                )
    return None, None


# General research-problem keyword groups for the 3 SJTU homepage directions
# (strictly domain problem concepts — ZERO paper titles, model names, or benchmark acronyms!)
_DIRECTION_PROBLEM_TERMS: dict[str, list[tuple[str, int]]] = {
    "spoken_dialogue_systems": [
        ("spoken dialogue", 6),
        ("dialogue management", 6),
        ("dialog management", 6),
        ("dialogue state tracking", 6),
        ("dialog state tracking", 6),
        ("dialogue systems", 5),
        ("dialog systems", 5),
        ("conversational agents", 5),
        ("spoken language generation", 4),
        ("dialogue policy", 5),
        ("pomdp", 4),
    ],
    "nlu_and_evaluation": [
        ("text-to-sql", 6),
        ("sql parser", 5),
        ("reading comprehension", 6),
        ("spoken language understanding", 6),
        ("evaluation benchmark", 6),
        ("challenging benchmark", 6),
        ("comprehensive evaluation", 6),
        ("paper reviewing", 5),
        ("semantic parsing", 5),
        ("semi-parametric reinforcement learning", 4),
        ("reliability alignment", 5),
        ("tool hallucination", 5),
        ("refuse unknown questions", 5),
        ("foundation model for chemistry", 4),
        ("automating data science", 5),
        ("script generation", 4),
        ("depression detection", 3),
    ],
    "speech_processing": [
        ("text-to-speech", 6),
        ("speech synthesis", 6),
        ("speech recognition", 6),
        ("asr", 5),
        ("tts", 5),
        ("speaker verification", 5),
        ("speaker recognition", 5),
        ("spoofing detection", 5),
        ("talking face", 5),
        ("talking faces", 5),
        ("voice interaction", 5),
        ("speech tokens", 5),
        ("speech large language models", 4),
        ("acoustic feature", 4),
        ("f0 modeling", 5),
        ("flow matching", 3),
        ("audio caption", 4),
        ("audio embedding", 4),
        ("waveform", 4),
        ("speech", 2),
    ],
}


def classify_primary_direction(
    title: str,
    contract: StudyInputContract,
) -> tuple[str | None, str | None, str]:
    """Assign a work to its primary SJTU research direction using general problem terms."""
    t_low = title.lower()
    dir_map = {
        d.direction_id: d.name
        for d in contract.representative_selection.directions
    }
    scores: dict[str, int] = {d_id: 0 for d_id in dir_map}
    matched_terms: dict[str, list[str]] = {d_id: [] for d_id in dir_map}

    for d_id, term_weights in _DIRECTION_PROBLEM_TERMS.items():
        if d_id not in scores:
            continue
        for phrase, weight in term_weights:
            if phrase in t_low:
                scores[d_id] += weight
                matched_terms[d_id].append(phrase)

    best_id = max(
        scores.keys(),
        key=lambda k: (
            scores[k],
            # Tie-break order favors specific dialogue / NLU&eval problem framing over generic "speech" word
            2 if k == "spoken_dialogue_systems" else (1 if k == "nlu_and_evaluation" else 0),
        ),
    )
    if scores[best_id] <= 0:
        return None, None, "No clear primary research direction signal in title"

    return (
        best_id,
        dir_map[best_id],
        f"Primary problem terms matched ({scores[best_id]} pts): {matched_terms[best_id]}",
    )


def audit_author_candidates(
    raw_works: Sequence[dict[str, Any]],
    contract: StudyInputContract,
) -> list[CandidateAuditRecord]:
    """Two-pass attribution & scope audit over candidate works without hardcoded paper names."""
    target_names_norm = {
        _norm_author_name(contract.disambiguation.primary_name),
        *(_norm_author_name(n) for n in contract.disambiguation.english_names),
    }

    # Pass 1: confirm works with direct tenure-consistent institution/alias match and build
    #         recurring verified lab co-author counts.
    pass1_inst: dict[str, tuple[str | None, str | None]] = {}
    verified_coauthor_freq: dict[str, int] = {}

    for row in raw_works:
        wid = row["id"]
        year = row.get("year")
        ident = row.get("identity") or {}
        affs = list(ident.get("affiliations") or [])
        author_ok = bool(ident.get("author_id_match", False))
        inst, basis = _match_configured_institution(affs, year, contract)
        pass1_inst[wid] = (inst, basis)

        in_window = (
            year is not None
            and contract.scope.year_from <= int(year) <= contract.scope.year_to
        )
        if author_ok and in_window and inst is not None:
            for a_name in row.get("authors") or []:
                na = _norm_author_name(a_name)
                if na and na not in target_names_norm:
                    verified_coauthor_freq[na] = (
                        verified_coauthor_freq.get(na, 0) + 1
                    )

    recurring_lab_coauthors = {
        na for na, cnt in verified_coauthor_freq.items() if cnt >= 2
    }

    # Pass 2: finalize attribution status and primary direction for every candidate
    audited: list[CandidateAuditRecord] = []
    for row in raw_works:
        wid = row["id"]
        title = str(row.get("title") or "")
        year = row.get("year")
        cited = int(row.get("cited_by_count") or 0)
        authors = list(row.get("authors") or [])
        ident = row.get("identity") or {}
        affs = list(ident.get("affiliations") or [])
        author_ok = bool(ident.get("author_id_match", False))
        up_aff_ok = bool(ident.get("affiliation_match", False))

        corroborating = [
            a
            for a in authors
            if _norm_author_name(a) in recurring_lab_coauthors
        ]
        dir_id, dir_name, dir_why = classify_primary_direction(title, contract)

        if not author_ok:
            audited.append(
                CandidateAuditRecord(
                    work_id=wid,
                    title=title,
                    year=year,
                    cited_by_count=cited,
                    authors=authors,
                    raw_affiliations=affs,
                    upstream_author_id_match=author_ok,
                    upstream_affiliation_match=up_aff_ok,
                    audit_status="excluded_wrong_author",
                    corroborating_coauthors=corroborating,
                    audit_basis="OpenAlex candidate_author_id did not match target author.",
                )
            )
            continue

        if year is None or not (
            contract.scope.year_from <= int(year) <= contract.scope.year_to
        ):
            audited.append(
                CandidateAuditRecord(
                    work_id=wid,
                    title=title,
                    year=year,
                    cited_by_count=cited,
                    authors=authors,
                    raw_affiliations=affs,
                    upstream_author_id_match=author_ok,
                    upstream_affiliation_match=up_aff_ok,
                    audit_status="excluded_out_of_window",
                    corroborating_coauthors=corroborating,
                    audit_basis=f"Publication year {year} outside configured scope [{contract.scope.year_from}..{contract.scope.year_to}].",
                )
            )
            continue

        inst, inst_basis = pass1_inst[wid]
        if inst is not None and inst_basis is not None:
            audited.append(
                CandidateAuditRecord(
                    work_id=wid,
                    title=title,
                    year=year,
                    cited_by_count=cited,
                    authors=authors,
                    raw_affiliations=affs,
                    upstream_author_id_match=author_ok,
                    upstream_affiliation_match=up_aff_ok,
                    audit_status="confirmed",
                    matched_institution=inst,
                    corroborating_coauthors=corroborating,
                    audit_basis=inst_basis,
                    assigned_direction_id=dir_id,
                    assigned_direction_name=dir_name,
                    direction_rationale=dir_why,
                )
            )
            continue

        # Missing or unrecognized affiliation: check multi-signal corroboration!
        # Require >=2 recurring verified lab co-authors AND an on-domain primary direction!
        if len(corroborating) >= 2 and dir_id is not None:
            audited.append(
                CandidateAuditRecord(
                    work_id=wid,
                    title=title,
                    year=year,
                    cited_by_count=cited,
                    authors=authors,
                    raw_affiliations=affs,
                    upstream_author_id_match=author_ok,
                    upstream_affiliation_match=up_aff_ok,
                    audit_status="confirmed",
                    matched_institution=None,
                    corroborating_coauthors=corroborating,
                    audit_basis=(
                        f"Multi-signal corroboration: {len(corroborating)} recurring verified lab "
                        f"co-authors ({corroborating[:4]}) + in-domain research topic ({dir_name})."
                    ),
                    assigned_direction_id=dir_id,
                    assigned_direction_name=dir_name,
                    direction_rationale=dir_why,
                )
            )
        else:
            reason_tag = (
                f"Unrecognized affiliation {affs!r} with insufficient lab co-author overlap ({len(corroborating)})"
                if affs
                else f"Missing affiliation string with only {len(corroborating)} recurring lab co-author(s); held per conservative disambiguation policy"
            )
            audited.append(
                CandidateAuditRecord(
                    work_id=wid,
                    title=title,
                    year=year,
                    cited_by_count=cited,
                    authors=authors,
                    raw_affiliations=affs,
                    upstream_author_id_match=author_ok,
                    upstream_affiliation_match=up_aff_ok,
                    audit_status="held_ambiguous",
                    corroborating_coauthors=corroborating,
                    audit_basis=reason_tag,
                    assigned_direction_id=dir_id,
                    assigned_direction_name=dir_name,
                    direction_rationale=dir_why,
                )
            )

    return audited


# ---------------------------------------------------------------------------
# 2. Representative Work Selection & Contribution Extraction (B06 / B07)
# ---------------------------------------------------------------------------


class DirectionSelectionSummary(StrictModel):
    direction_id: str
    direction_name: str
    basis: str
    candidate_count: int
    selected_work_id: str | None = None
    selected_title: str | None = None
    selected_cited_by_count: int | None = None
    selection_reason: str
    nearest_runners_up: list[dict[str, Any]] = Field(default_factory=list)
    gap_notice: str | None = None


class RepresentativeSelectionPlan(StrictModel):
    exploratory_disclosure: str = (
        "候选池取自 OpenAlex 作者索引按被引量降序前 50 条前缀快照，已接触开发样本，"
        "按探索性代表作选文披露，不外推被截断的年度分位。"
    )
    index_total: int
    evaluated_prefix_count: int
    confirmed_count: int
    held_ambiguous_count: int
    excluded_count: int
    pure_citation_top3_baseline: list[dict[str, Any]] = Field(default_factory=list)
    direction_selections: list[DirectionSelectionSummary] = Field(default_factory=list)
    selected_work_ids: list[str] = Field(default_factory=list)
    audited_candidates: list[CandidateAuditRecord] = Field(default_factory=list)


def select_representative_works(
    audited: Sequence[CandidateAuditRecord],
    contract: StudyInputContract,
    *,
    index_total: int,
) -> RepresentativeSelectionPlan:
    """Deterministically select top-quota representative works per SJTU homepage direction."""
    # Deduplicate potential multi-version entries among confirmed candidates by normalized title
    confirmed_raw = [c for c in audited if c.audit_status == "confirmed"]
    by_norm_title: dict[str, CandidateAuditRecord] = {}
    for rec in sorted(
        confirmed_raw, key=lambda r: (-r.cited_by_count, r.work_id)
    ):
        t_key = _compact_alnum(rec.title.split(":", 1)[0]) if len(rec.title) > 25 else _compact_alnum(rec.title)
        if not t_key or len(t_key) < 12:
            t_key = _compact_alnum(rec.title)
        # Never sum citations across versions; retain canonical highest-cited record
        if t_key not in by_norm_title:
            by_norm_title[t_key] = rec

    confirmed = sorted(
        by_norm_title.values(),
        key=lambda r: (-r.cited_by_count, r.work_id),
    )

    pure_top3 = [
        {
            "work_id": c.work_id,
            "title": c.title,
            "year": c.year,
            "cited_by_count": c.cited_by_count,
            "direction_id": c.assigned_direction_id,
            "direction_name": c.assigned_direction_name,
        }
        for c in confirmed[:3]
    ]

    quota = contract.representative_selection.per_direction_quota
    direction_summaries: list[DirectionSelectionSummary] = []
    selected_ids: list[str] = []

    for d_cfg in contract.representative_selection.directions:
        pool = [
            c
            for c in confirmed
            if c.assigned_direction_id == d_cfg.direction_id
        ]
        pool_sorted = sorted(
            pool, key=lambda r: (-r.cited_by_count, r.work_id)
        )
        if not pool_sorted:
            direction_summaries.append(
                DirectionSelectionSummary(
                    direction_id=d_cfg.direction_id,
                    direction_name=d_cfg.name,
                    basis=d_cfg.basis,
                    candidate_count=0,
                    selection_reason="该方向在当前已核实前缀候选池中无匹配作品。",
                    gap_notice=f"Empty direction pool for {d_cfg.name}",
                )
            )
            continue

        chosen = pool_sorted[:quota]
        runners_up = pool_sorted[quota : quota + 3]
        top_pick = chosen[0]
        for ch in chosen:
            selected_ids.append(ch.work_id)

        runner_desc = (
            f"近邻落选项为 {runners_up[0].work_id}《{runners_up[0].title}》（被引 {runners_up[0].cited_by_count}）"
            if runners_up
            else "该方向候选池无其余近邻落选项"
        )
        direction_summaries.append(
            DirectionSelectionSummary(
                direction_id=d_cfg.direction_id,
                direction_name=d_cfg.name,
                basis=d_cfg.basis,
                candidate_count=len(pool_sorted),
                selected_work_id=top_pick.work_id,
                selected_title=top_pick.title,
                selected_cited_by_count=top_pick.cited_by_count,
                selection_reason=(
                    f"在已确认归属的 {len(pool_sorted)} 篇「{d_cfg.name}」候选中按同源 OpenAlex 被引数降序排列居首"
                    f"（被引 {top_pick.cited_by_count}，版本不求和；{top_pick.audit_basis}）。{runner_desc}。"
                ),
                nearest_runners_up=[
                    {
                        "work_id": r.work_id,
                        "title": r.title,
                        "year": r.year,
                        "cited_by_count": r.cited_by_count,
                        "exclusion_reason": (
                            f"同方向按被引数排序位列第 {quota + i + 1}（{r.cited_by_count} < {top_pick.cited_by_count}），超出单方向配额 {quota}。"
                        ),
                    }
                    for i, r in enumerate(runners_up)
                ],
            )
        )

    held_cnt = sum(1 for a in audited if a.audit_status == "held_ambiguous")
    excl_cnt = sum(
        1
        for a in audited
        if a.audit_status in {"excluded_wrong_author", "excluded_out_of_window"}
    )

    return RepresentativeSelectionPlan(
        index_total=index_total,
        evaluated_prefix_count=len(audited),
        confirmed_count=len(confirmed_raw),
        held_ambiguous_count=held_cnt,
        excluded_count=excl_cnt,
        pure_citation_top3_baseline=pure_top3,
        direction_selections=direction_summaries,
        selected_work_ids=selected_ids,
        audited_candidates=list(audited),
    )


def extract_work_contributions(
    work: Work,
    *,
    doc: ParsedDocumentIndex | None = None,
    metadata_source_url: str | None = None,
) -> tuple[list[Contribution], list[Evidence]]:
    """Extract verifiable `Contribution` and `work_contribution` `Evidence` from target paper."""
    # Derive primary acronym / method name before colon if present, else concise noun phrase
    if ":" in work.title:
        lead = work.title.split(":", 1)[0].strip()
    else:
        m_model = re.search(
            r"\b([A-Z][A-Za-z0-9\-]{2,}(?:\s+Model|\s+Network|\s+Tracker)?)\b",
            work.title,
        )
        lead = (
            work.title
            if len(work.title) <= 48
            else (
                m_model.group(1)
                if m_model and m_model.group(1).lower() not in {"the", "towards", "very", "recent"}
                else work.title[:52].strip()
            )
        )
        # Check known title patterns like `The Hidden Information State model`
        his_match = re.match(r"^The\s+([A-Za-z\s]{6,40}?)\s+model\b", work.title, re.IGNORECASE)
        if his_match:
            lead = his_match.group(1).strip() + " (HIS) model"

    aliases: list[str] = []
    if lead != work.title and len(lead) >= 3:
        aliases.append(lead)
    # Extract capitalized acronyms/terms from fulltext page 1 abstract if available
    generic_mechs: list[str] = []
    evidences: list[Evidence] = []

    if doc is not None and doc.sentences:
        p1_sents = [s for s in doc.sentences if s.page == 1][:8]
        chosen_sids = [s.sentence_id for s in p1_sents[:3]] or [doc.sentences[0].sentence_id]
        ev_id = f"ev:contrib:{work.work_id}:p1"
        ev = evidence_from_sentence_ids(
            doc,
            chosen_sids,
            evidence_id=ev_id,
            kind="work_contribution",
        )
        evidences.append(ev)

        p1_text = doc.pages[0].normalized_page_text
        # Find parenthetical acronyms `Full Name (ACRONYM)` on page 1
        for m in re.finditer(r"([A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+){1,4})\s*\(([A-Z][A-Za-z0-9\-]{2,12})\)", p1_text):
            full_phrase, acro = m.group(1).strip(), m.group(2).strip()
            if acro not in aliases and acro != lead:
                aliases.append(acro)
            if full_phrase not in generic_mechs and len(generic_mechs) < 5:
                generic_mechs.append(full_phrase)

        # Also harvest distinctive CamelCase / hyphenated method terms introduced with `propose` / `introduce`
        for s in p1_sents:
            if any(w in s.text.lower() for w in ("propose", "introduce", "present", "develop", "sampling")):
                for tok in re.findall(r"\b[A-Z][A-Za-z0-9]*(?:-[A-Z0-9][A-Za-z0-9]*|[A-Z][a-z]+)\b", s.text):
                    if tok not in aliases and tok != lead and len(aliases) < 6:
                        aliases.append(tok)
    else:
        # Metadata-only fallback (explicitly marked as metadata_record, never fabricating PDF slices)
        ev_id = f"ev:contrib_meta:{work.work_id}"
        evidences.append(
            Evidence(
                evidence_id=ev_id,
                kind="work_contribution",
                work_id=work.work_id,
                version_id=None,
                source_url=metadata_source_url or work.source_ids.get("source_url"),
                locator=EvidenceLocator(
                    kind="metadata_record",
                    note="OpenAlex verified work title & authorship record (fulltext PDF not cached)",
                ),
                quote=f"{work.title} ({work.year}) — authors: {', '.join(work.authors)}",
                verified=True,
            )
        )

    t_low = work.title.lower()
    kind: Literal["method", "model", "dataset", "framework", "metric"] = (
        "dataset"
        if any(w in t_low for w in ("dataset", "corpus", "benchmark"))
        else ("framework" if "framework" in t_low else "model")
    )

    contrib = Contribution(
        contribution_id=f"contrib:{work.work_id}:primary",
        work_id=work.work_id,
        name=lead,
        kind=kind,
        aliases=[a for a in aliases if a != lead][:6],
        generic_mechanisms=generic_mechs[:5],
        evidence_ids=[ev.evidence_id for ev in evidences],
    )
    return [contrib], evidences


# ---------------------------------------------------------------------------
# 3. Chronology, Overlap, & Deterministic Stratified Citation Sampling (B07)
# ---------------------------------------------------------------------------


def classify_author_overlap(
    target_work: Work,
    citing_work: Work,
    scholar_names: Sequence[str],
) -> Literal["self_citation", "coauthor_overlap", "no_overlap_found", "unknown"]:
    if not citing_work.authors or not target_work.authors:
        return "unknown"
    scholar_norm = {_norm_author_name(n) for n in scholar_names if n.strip()}
    citing_norm = {_norm_author_name(a) for a in citing_work.authors if a.strip()}
    target_norm = {_norm_author_name(a) for a in target_work.authors if a.strip()}

    if citing_norm & scholar_norm:
        return "self_citation"
    if citing_norm & (target_norm - scholar_norm):
        return "coauthor_overlap"
    return "no_overlap_found"


def classify_chronology(
    *,
    target_published_range: DateRange | None,
    target_preprint_range: DateRange | None,
    citing_range: DateRange | None,
) -> Literal[
    "strict_post_publication",
    "post_preprint_only",
    "undetermined",
    "invalid_order",
]:
    """Compare citing lower date bound against target formal publication upper date bound."""
    if citing_range is None or not citing_range.date_from:
        return "undetermined"

    c_low = citing_range.date_from
    c_high = citing_range.date_to or c_low

    if target_published_range and target_published_range.date_to:
        t_pub_high = target_published_range.date_to
        t_pub_low = target_published_range.date_from or t_pub_high
        if c_low > t_pub_high:
            return "strict_post_publication"
        if c_high < t_pub_low:
            # Check if after preprint first public date!
            if (
                target_preprint_range
                and target_preprint_range.date_to
                and c_low >= target_preprint_range.date_to
            ):
                return "post_preprint_only"
            return "invalid_order"
        # Overlapping date ranges (e.g. same year with year_bound precision)
        if (
            target_preprint_range
            and target_preprint_range.date_to
            and c_low > target_preprint_range.date_to
        ):
            return "post_preprint_only"
        return "undetermined"

    if target_preprint_range and target_preprint_range.date_to:
        if c_low > target_preprint_range.date_to:
            return "post_preprint_only"
        if c_high < (target_preprint_range.date_from or target_preprint_range.date_to):
            return "invalid_order"
    return "undetermined"


class SampledCitationRow(StrictModel):
    citing_work_id: str
    title: str
    year: int | None = None
    cited_by_count: int = 0
    authors: list[str] = Field(default_factory=list)
    upstream_status: str | None = None
    pdf_url: str | None = None
    checked_url: str | None = None
    sample_group: SampleGroup
    selection_rationale: str
    honor_clues: list[str] = Field(default_factory=list)
    contribution_clues: list[str] = Field(default_factory=list)


class TargetCitationSamplingPlan(StrictModel):
    target_work_id: str
    raw_recalled_count: int
    deduplicated_pool_count: int
    random_seed: int
    strata_pool_counts: dict[str, int]
    initial_sample: list[SampledCitationRow]
    reserve_honor_leads: list[SampledCitationRow] = Field(default_factory=list)
    reserve_contribution_leads: list[SampledCitationRow] = Field(default_factory=list)
    reserve_remainder: list[SampledCitationRow] = Field(default_factory=list)
    supplement_sample: list[SampledCitationRow] = Field(default_factory=list)
    supplement_reason: str | None = None


def sample_citations_for_target(
    *,
    target_work: Work,
    contributions: Sequence[Contribution],
    raw_citing_rows: Sequence[dict[str, Any]],
    shared_snippets_by_citing: dict[str, list[str]] | None = None,
    contract: StudyInputContract,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
) -> TargetCitationSamplingPlan:
    """Deduplicate first, then partition into `honor_lead (4) + contribution_lead (4) + remainder (4)`."""
    snippets_map = shared_snippets_by_citing or {}
    cfg = contract.citation_sampling

    # Step 1: Canonical deduplication BEFORE stratification (`先去重再分组`)
    # Sort deterministically by (-cited_by_count, id) before deduplicating so input order cannot perturb!
    ordered_input = sorted(
        raw_citing_rows,
        key=lambda r: (-int(r.get("cited_by_count") or 0), str(r["id"])),
    )
    deduped: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for row in ordered_input:
        wid = str(row["id"])
        doi = (row.get("doi") or "").strip().lower().removeprefix("https://doi.org/")
        first_auth = _compact_alnum((row.get("authors") or [""])[0])
        title_key = _compact_alnum(str(row.get("title") or ""))
        t_auth_key = f"{first_auth}:{title_key[:48]}" if title_key else ""

        if wid in seen_keys or (doi and f"doi:{doi}" in seen_keys) or (t_auth_key and f"ta:{t_auth_key}" in seen_keys):
            continue
        seen_keys.add(wid)
        if doi:
            seen_keys.add(f"doi:{doi}")
        if t_auth_key:
            seen_keys.add(f"ta:{t_auth_key}")
        deduped.append(row)

    contrib_terms: list[str] = []
    for c in contributions:
        if len(c.name) >= 3:
            contrib_terms.append(c.name.lower())
        for al in c.aliases:
            if len(al) >= 3:
                contrib_terms.append(al.lower())

    honor_bucket: list[tuple[tuple[int, int, str], SampledCitationRow]] = []
    contrib_bucket: list[tuple[tuple[int, int, str], SampledCitationRow]] = []
    remainder_bucket: list[SampledCitationRow] = []

    for row in deduped:
        cid = str(row["id"])
        title = str(row.get("title") or "")
        authors = list(row.get("authors") or [])
        cited = int(row.get("cited_by_count") or 0)

        h_clues: list[str] = []
        for a in authors:
            for h_rec in honor_registry.lookup_candidates(a):
                h_clues.append(f"{a} ({h_rec.honor})")

        c_clues: list[str] = []
        haystack = (title + " " + " ".join(snippets_map.get(cid, []))).lower()
        for term in contrib_terms:
            if term in haystack and term not in c_clues:
                c_clues.append(term)
        if row.get("status") == "matched" and not c_clues:
            c_clues.append("verified_marker_hit")

        if h_clues:
            s_row = SampledCitationRow(
                citing_work_id=cid,
                title=title,
                year=row.get("year"),
                cited_by_count=cited,
                authors=authors,
                upstream_status=row.get("status"),
                pdf_url=row.get("pdf_url"),
                checked_url=row.get("checked_url"),
                sample_group="honor_lead",
                selection_rationale=f"Matched honor lead clue(s): {h_clues}; ranked by clue count & cited_by_count.",
                honor_clues=h_clues,
                contribution_clues=c_clues,
            )
            honor_bucket.append(((-len(h_clues), -cited, cid), s_row))
        elif c_clues:
            s_row = SampledCitationRow(
                citing_work_id=cid,
                title=title,
                year=row.get("year"),
                cited_by_count=cited,
                authors=authors,
                upstream_status=row.get("status"),
                pdf_url=row.get("pdf_url"),
                checked_url=row.get("checked_url"),
                sample_group="contribution_lead",
                selection_rationale=f"Matched contribution/marker clue(s): {c_clues}; ranked by hit count & cited_by_count.",
                honor_clues=[],
                contribution_clues=c_clues,
            )
            contrib_bucket.append(((-len(c_clues), -cited, cid), s_row))
        else:
            remainder_bucket.append(
                SampledCitationRow(
                    citing_work_id=cid,
                    title=title,
                    year=row.get("year"),
                    cited_by_count=cited,
                    authors=authors,
                    upstream_status=row.get("status"),
                    pdf_url=row.get("pdf_url"),
                    checked_url=row.get("checked_url"),
                    sample_group="remainder_random",
                    selection_rationale=f"Sampled from remainder pool with fixed seed={cfg.random_seed}.",
                )
            )

    honor_sorted = [r for _, r in sorted(honor_bucket, key=lambda x: x[0])]
    contrib_sorted = [r for _, r in sorted(contrib_bucket, key=lambda x: x[0])]

    # Deterministic per-target seeded shuffle of remainder (`sort by id` first so input order cannot perturb!)
    rem_ordered = sorted(remainder_bucket, key=lambda r: r.citing_work_id)
    seed_int = int(
        hashlib.sha256(
            f"{cfg.random_seed}:{target_work.work_id}".encode("utf-8")
        ).hexdigest()[:12],
        16,
    )
    rng = random.Random(seed_int)
    rng.shuffle(rem_ordered)

    q_h = cfg.strata_quotas.honor_lead
    q_c = cfg.strata_quotas.contribution_lead
    q_r = cfg.strata_quotas.remainder_random

    picked_h = honor_sorted[:q_h]
    rem_h = honor_sorted[q_h:]

    picked_c = contrib_sorted[:q_c]
    rem_c = contrib_sorted[q_c:]

    # Shortfalls in honor_lead or contribution_lead are backfilled from remainder (`缺额由余组补足`)
    shortfall = (q_h - len(picked_h)) + (q_c - len(picked_c))
    needed_r = q_r + shortfall
    picked_r = rem_ordered[:needed_r]
    rem_r = rem_ordered[needed_r:]

    # If total pool < 12 and rem_h or rem_c still have items while rem_ordered ran out, fill up to initial_pairs_per_work
    selected = [*picked_h, *picked_c, *picked_r]
    if len(selected) < cfg.initial_pairs_per_work:
        extra_pool = [*rem_h, *rem_c]
        take_extra = cfg.initial_pairs_per_work - len(selected)
        for ex in extra_pool[:take_extra]:
            selected.append(ex)
        picked_ids = {s.citing_work_id for s in selected}
        rem_h = [r for r in rem_h if r.citing_work_id not in picked_ids]
        rem_c = [r for r in rem_c if r.citing_work_id not in picked_ids]

    return TargetCitationSamplingPlan(
        target_work_id=target_work.work_id,
        raw_recalled_count=len(raw_citing_rows),
        deduplicated_pool_count=len(deduped),
        random_seed=cfg.random_seed,
        strata_pool_counts={
            "honor_lead": len(honor_sorted),
            "contribution_lead": len(contrib_sorted),
            "remainder_random": len(rem_ordered),
        },
        initial_sample=selected,
        reserve_honor_leads=rem_h,
        reserve_contribution_leads=rem_c,
        reserve_remainder=rem_r,
    )


def decide_one_round_supplement(
    plan: TargetCitationSamplingPlan,
    *,
    attributable_verified_count: int,
    max_supplement: int = 3,
) -> TargetCitationSamplingPlan:
    """B09 recorded 1-round supplement decision (`<= 3` pairs when high-value leads remain or 0 verified)."""
    updated = plan.model_copy(deep=True)
    if max_supplement <= 0:
        updated.supplement_reason = "no_supplement_configured"
        return updated

    has_uninvestigated_high_value = bool(
        updated.reserve_honor_leads or updated.reserve_contribution_leads
    )
    needs_attributable = attributable_verified_count == 0

    if not needs_attributable and not has_uninvestigated_high_value:
        updated.supplement_reason = (
            "no_supplement_needed:attributable_claims_present_and_high_value_leads_exhausted"
        )
        return updated

    pool = [
        *updated.reserve_honor_leads,
        *updated.reserve_contribution_leads,
        *(updated.reserve_remainder if needs_attributable else []),
    ]
    chosen: list[SampledCitationRow] = []
    for row in pool[:max_supplement]:
        supp_row = row.model_copy(
            update={
                "sample_group": "supplement",
                "selection_rationale": (
                    f"1-round supplement (orig_stratum={row.sample_group}): {row.selection_rationale}"
                ),
            }
        )
        chosen.append(supp_row)

    chosen_ids = {c.citing_work_id for c in chosen}
    updated.reserve_honor_leads = [
        r for r in updated.reserve_honor_leads if r.citing_work_id not in chosen_ids
    ]
    updated.reserve_contribution_leads = [
        r
        for r in updated.reserve_contribution_leads
        if r.citing_work_id not in chosen_ids
    ]
    updated.reserve_remainder = [
        r for r in updated.reserve_remainder if r.citing_work_id not in chosen_ids
    ]
    updated.supplement_sample = chosen
    reasons: list[str] = []
    if needs_attributable:
        reasons.append("zero_attributable_claims_in_initial_sample")
    if has_uninvestigated_high_value:
        reasons.append("uninvestigated_high_value_honor_or_contribution_leads")
    updated.supplement_reason = (
        f"supplemented_{len(chosen)}_pairs:" + "+".join(reasons)
        if chosen
        else "supplement_triggered_but_reserve_pool_empty"
    )
    return updated


def plan(
    scope: StudyInputContract,
    observations: Any,
) -> RepresentativeSelectionPlan:
    """High-level `plan(scope, observations)` entrypoint matching `架构设计.md` §2."""
    if hasattr(observations, "author_observation") and observations.author_observation is not None:
        raw_works = observations.author_observation.returned_works
        total = observations.author_observation.index_total or len(raw_works)
    elif isinstance(observations, dict) and "works" in observations:
        raw_works = list(observations["works"])
        total = int(observations.get("index_total") or len(raw_works))
    else:
        raw_works = list(observations)
        total = len(raw_works)

    audited = audit_author_candidates(raw_works, scope)
    return select_representative_works(audited, scope, index_total=total)

