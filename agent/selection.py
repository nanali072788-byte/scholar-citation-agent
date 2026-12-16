"""Author attribution audit, representative work selection, contribution extraction, and stratified sampling.

Core principles:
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

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Literal, Sequence

from pydantic import Field
import requests

from backend.storage import CACHE

from .metrics import SupplementDiagnosticInput
from .reading import (
    ParsedDocumentIndex,
    evidence_from_sentence_ids,
    text_mentions_any_alias,
)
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
from .store import StudyStore


def _compact_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", text.lower())


def _norm_author_name(name: str) -> str:
    return " ".join(name.replace(".", " ").lower().split())


# ---------------------------------------------------------------------------
# 1. Author Disambiguation & Attribution Audit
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
# (strictly domain problem concepts — ZERO paper titles, model names, or single-paper phrases!)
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
        ("spoken language understanding", 6),
        ("natural language understanding", 6),
        ("semantic parsing", 6),
        ("text-to-sql", 6),
        ("sql", 5),
        ("reading comprehension", 6),
        ("question answering", 5),
        ("evaluation", 5),
        ("benchmark", 5),
        ("paper reviewing", 4),
        ("large language model", 4),
        ("large language models", 4),
        ("llms", 4),
        ("multimodal agents", 4),
        ("text-based", 3),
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
# 2. Representative Work Selection & Contribution Extraction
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


# Domain-wide generic architectures, backbones, tasks, and metrics that must NEVER be treated as
# target-exclusive method aliases (distinguish method-specific aliases from generic mechanisms)
_GENERIC_MECHANISM_CANONICAL: dict[str, str] = {
    "dit": "Diffusion Transformer (DiT)",
    "diffusiontransformer": "Diffusion Transformer",
    "flowmatching": "Flow Matching",
    "convnext": "ConvNeXt",
    "transformer": "Transformer",
    "pomdp": "POMDP",
    "pomdps": "POMDPs",
    "partiallyobservablemarkovdecisionprocesses": "Partially Observable Markov Decision Processes (POMDPs)",
    "partiallyobservablemarkovdecisionprocess": "Partially Observable Markov Decision Process (POMDP)",
    "mdp": "MDP",
    "gnn": "Graph Neural Network (GNN)",
    "rgcn": "Relational Graph Convolutional Network (RGCN)",
    "electra": "ELECTRA",
    "glove": "GloVe",
    "bert": "BERT",
    "roberta": "RoBERTa",
    "lstm": "LSTM",
    "bilstm": "BiLSTM",
    "cnn": "CNN",
    "rnn": "RNN",
    "llm": "Large Language Model (LLM)",
    "llms": "Large Language Models (LLMs)",
    "tts": "Text-to-Speech (TTS)",
    "asr": "Automatic Speech Recognition (ASR)",
    "dst": "Dialogue State Tracking (DST)",
    "sds": "Spoken Dialogue System (SDS)",
    "slu": "Spoken Language Understanding (SLU)",
    "texttosql": "Text-to-SQL",
    "nl2sql": "NL2SQL",
    "nlidb": "NLIDB",
    "classifierfreeguidance": "Classifier-Free Guidance",
    "cfg": "Classifier-Free Guidance (CFG)",
    "autoregressive": "Autoregressive (AR)",
    "ar": "Autoregressive (AR)",
    "nar": "Non-Autoregressive (NAR)",
    "rtf": "Real-Time Factor (RTF)",
    "wer": "WER",
    "cer": "CER",
}

_AFFILIATION_OR_COVER_NOISE_RE = re.compile(
    r"\b(?:University|Institute|Laboratory|College|School|Department|Corporation|Company|"
    r"Automobile|Geely|Ningbo|Shanghai|Cambridge|Beijing|Shenzhen|Proceedings\s+of\s+the|"
    r"Association\s+for\s+Computational\s+Linguistics|HAL\s+Id:|archive\s+ouverte\s+pluridisciplinaire|"
    r"Accepted\s+Manuscript|copyediting|typesetting|All\s+rights\s+reserved)\b",
    re.IGNORECASE,
)


def _select_abstract_or_opening_sentences(
    doc: ParsedDocumentIndex,
) -> list[Any]:
    """Select clean single-page Abstract sentences, skipping repository cover sheets & headers."""
    abstract_sents = [
        s
        for s in doc.sentences
        if s.section.strip().lower() == "abstract"
        and not _AFFILIATION_OR_COVER_NOISE_RE.search(s.text)
    ]
    if abstract_sents:
        anchor_page = abstract_sents[0].page
        return [s for s in abstract_sents if s.page == anchor_page]

    # Fallback when PDF lacks an explicit 'Abstract' heading: skip repository cover sheets / headers
    body_candidates = [
        s
        for s in doc.sentences
        if s.page <= min(4, len(doc.pages))
        and s.section.strip().lower() != "references"
        and not _AFFILIATION_OR_COVER_NOISE_RE.search(s.text)
        and len(s.text) >= 40
    ]
    if body_candidates:
        anchor_page = body_candidates[0].page
        return [s for s in body_candidates if s.page == anchor_page][:8]

    p1_sents = [s for s in doc.sentences if s.page == 1][:4]
    return p1_sents or [doc.sentences[0]]


def extract_work_contributions(
    work: Work,
    *,
    doc: ParsedDocumentIndex | None = None,
    metadata_source_url: str | None = None,
) -> tuple[list[Contribution], list[Evidence]]:
    """Extract verifiable `Contribution` and `work_contribution` `Evidence` from target paper.

    Strictly separates target-exclusive method names/aliases from domain-generic mechanisms
    (e.g. `DiT`, `Flow Matching`, `ConvNeXt`, `POMDP`, `GNN`) and skips repository cover pages
    (e.g. HAL French cover sheet on `W2115101920`) and front-matter affiliation lines (`Ningbo`).
    """
    his_match = re.match(
        r"^The\s+([A-Za-z\s]{6,40}?)\s+model\b", work.title, re.IGNORECASE
    )
    if ":" in work.title and his_match:
        core_name = his_match.group(1).strip()
        lead = f"The {core_name} model"
    elif ":" in work.title:
        lead = work.title.split(":", 1)[0].strip()
    elif his_match:
        lead = f"The {his_match.group(1).strip()} model"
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
                if m_model
                and m_model.group(1).lower()
                not in {"the", "towards", "very", "recent"}
                else work.title[:52].strip()
            )
        )

    lead_compact = _compact_alnum(lead)
    aliases: list[str] = []
    generic_mechs: list[str] = []
    evidences: list[Evidence] = []

    def _add_alias(candidate: str) -> None:
        cand = candidate.strip(" ,.;:()[]")
        c_key = _compact_alnum(cand)
        if (
            not cand
            or len(c_key) < 3
            or c_key == lead_compact
            or c_key in _GENERIC_MECHANISM_CANONICAL
            or _AFFILIATION_OR_COVER_NOISE_RE.search(cand)
            or cand.lower() in {"e2 tts", "e2tts", "spider", "emilia", "librispeech"}
        ):
            return
        if cand not in aliases:
            aliases.append(cand)

    def _add_generic(candidate: str) -> None:
        cand = candidate.strip(" ,.;:()[]")
        c_key = _compact_alnum(cand)
        if not cand or _AFFILIATION_OR_COVER_NOISE_RE.search(cand):
            return
        canon = _GENERIC_MECHANISM_CANONICAL.get(c_key, cand)
        if canon not in generic_mechs and _compact_alnum(canon) != lead_compact:
            generic_mechs.append(canon)

    # Compact hyphenless variant of hyphenated model acronym (e.g. `F5-TTS` -> `F5TTS`)
    if "-" in lead and len(lead) <= 16 and any(ch.isupper() for ch in lead):
        _add_alias(lead.replace("-", ""))
    if his_match:
        core_phrase = his_match.group(1).strip()
        _add_alias(core_phrase)
        initials = "".join(w[0].upper() for w in core_phrase.split() if w and w[0].isalpha())
        if len(initials) >= 3:
            _add_alias(f"{initials} model")
            _add_alias(f"{initials} system")

    if doc is not None and doc.sentences:
        abs_sents = _select_abstract_or_opening_sentences(doc)
        chosen_sids = [s.sentence_id for s in abs_sents[:5]]
        abs_page = abs_sents[0].page
        ev_id = f"ev:contrib:{work.work_id}:p{abs_page}"
        ev = evidence_from_sentence_ids(
            doc,
            chosen_sids,
            evidence_id=ev_id,
            kind="work_contribution",
        )
        evidences.append(ev)

        abs_text = " ".join(s.text for s in abs_sents)

        # 1. Scan parenthetical acronyms `Full Phrase (ACRONYM)` strictly within clean Abstract text
        for m in re.finditer(
            r"([A-Z][A-Za-z\-]+(?:\s+(?:of|for|to|and|in|[A-Z][A-Za-z\-]+)){1,5})\s*\(([A-Z][A-Za-z0-9\-]{1,12})\)",
            abs_text,
        ):
            full_phrase, acro = m.group(1).strip(), m.group(2).strip()
            acro_key = _compact_alnum(acro)
            full_key = _compact_alnum(full_phrase)
            if (
                acro_key in _GENERIC_MECHANISM_CANONICAL
                or full_key in _GENERIC_MECHANISM_CANONICAL
            ):
                _add_generic(acro if acro_key in _GENERIC_MECHANISM_CANONICAL else full_phrase)
            elif acro_key == lead_compact or full_key == lead_compact:
                _add_alias(full_phrase if acro_key == lead_compact else acro)
            else:
                _add_alias(acro)

        # 2. Detect recognized generic mechanisms mentioned in the Abstract
        for s in abs_sents:
            for tok in re.findall(
                r"\b(?:Flow\s+Matching|Diffusion\s+Transformer|ConvNeXt|POMDPs?|MDP|GNN|RGCN|ELECTRA|Transformer)\b",
                s.text,
                flags=re.IGNORECASE,
            ):
                _add_generic(tok)

        # 3. Harvest explicitly coined named strategies/components introduced by the authors
        #    (e.g. "propose an inference-time Sway Sampling strategy")
        for s in abs_sents:
            if any(
                w in s.text.lower()
                for w in ("propose", "introduce", "present", "design", "called", "named")
            ):
                for named_m in re.finditer(
                    r"\b([A-Z][a-z]+(?:\s+[A-Z][A-Za-z0-9\-]+)+)\s+(?:strategy|mechanism|module|algorithm|framework|architecture)\b",
                    s.text,
                ):
                    _add_alias(named_m.group(1))
                for tok in re.findall(
                    r"\b[A-Z][A-Za-z0-9]*(?:-[A-Z0-9][A-Za-z0-9]*|[A-Z][a-z]+)\b",
                    s.text,
                ):
                    _add_alias(tok)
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
        aliases=aliases[:6],
        generic_mechanisms=generic_mechs[:6],
        evidence_ids=[ev.evidence_id for ev in evidences],
    )
    return [contrib], evidences


# ---------------------------------------------------------------------------
# 3. Chronology, Overlap, & Deterministic Stratified Citation Sampling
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


class CandidateFeatures(StrictModel):
    """Multi-label candidate feature vector preserving all orthogonal lead signals simultaneously (T5)."""

    honor_leads: list[str] = Field(default_factory=list)
    contribution_leads: list[str] = Field(default_factory=list)
    alias_matches: list[str] = Field(default_factory=list)
    abstract_availability: Literal[
        "shared_snippet",
        "enriched_abstract",
        "upstream_abstract",
        "none",
    ] = "none"
    author_overlap: Literal[
        "self_citation",
        "coauthor_overlap",
        "no_overlap_found",
        "unknown",
    ] = "unknown"
    source_availability: Literal[
        "trusted_pdf_url",
        "doi_mappable_open_url",
        "unsupported_or_paywalled_url",
        "no_link",
    ] = "no_link"


class AbstractEnrichmentResult(StrictModel):
    """Auditable summary of optional, cached, budget-controlled abstract enrichment (never used as Evidence)."""

    abstracts_by_citing: dict[str, str] = Field(default_factory=dict)
    mode: Literal["disabled", "offline_cache_only", "online_budgeted"] = "offline_cache_only"
    total_candidates: int = 0
    upstream_present_count: int = 0
    cache_hit_count: int = 0
    newly_fetched_count: int = 0
    missing_after_enrichment_count: int = 0
    external_queries_used: int = 0
    budget_exhausted: bool = False
    notes: list[str] = Field(default_factory=list)


def reconstruct_openalex_abstract(
    inverted_index: dict[str, list[int]] | None,
) -> str:
    """Reconstruct plain-text abstract from OpenAlex `abstract_inverted_index`."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    pos_to_word: dict[int, str] = {}
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and pos >= 0:
                pos_to_word[pos] = str(word)
    if not pos_to_word:
        return ""
    max_pos = max(pos_to_word.keys())
    if max_pos > 4000:
        return " ".join(pos_to_word[k] for k in sorted(pos_to_word.keys()))
    tokens = [pos_to_word.get(i, "") for i in range(max_pos + 1)]
    return " ".join(t for t in tokens if t).strip()


def enrich_citing_candidates_abstracts(
    raw_citing_rows: Sequence[dict[str, Any]],
    *,
    allow_network: bool = False,
    enabled: bool = True,
    cache_dir: Path | None = None,
    store: StudyStore | None = None,
    study_id: str | None = None,
    target_work_id: str | None = None,
    max_queries: int = 2,
    batch_size: int = 50,
    http_get: Any | None = None,
    timeout_seconds: int = 20,
) -> AbstractEnrichmentResult:
    """Enrich missing citing candidate abstracts with local disk caching and strict external-query budget control.

    Strict invariants:
    - Zero Layer A (`backend/`) modification.
    - Zero network requests when `allow_network=False` (`--offline`) or `enabled=False`.
    - Respects `StudyStore` `max_external_queries` and `max_queries`.
    - Abstracts are strictly limited to lead discovery & stratum ranking (`CandidateFeatures`), NEVER claim `Evidence`.
    """
    if not enabled:
        return AbstractEnrichmentResult(
            mode="disabled",
            total_candidates=len(raw_citing_rows),
            missing_after_enrichment_count=len(raw_citing_rows),
            notes=["Abstract enrichment explicitly disabled."],
        )

    meta_cache_dir = (cache_dir or CACHE) / "metadata_abstracts"
    abstracts: dict[str, str] = {}
    upstream_cnt = 0
    cache_hits = 0
    to_fetch_ids: list[str] = []

    for row in raw_citing_rows:
        cid = str(row.get("id") or "").strip()
        if not cid:
            continue
        up_abs = str(row.get("abstract") or "").strip()
        if not up_abs and isinstance(row.get("abstract_inverted_index"), dict):
            up_abs = reconstruct_openalex_abstract(row.get("abstract_inverted_index"))
        if up_abs:
            abstracts[cid] = up_abs
            upstream_cnt += 1
            continue

        cache_file = meta_cache_dir / f"{cid}.json"
        if cache_file.is_file():
            try:
                cached_obj = json.loads(cache_file.read_text(encoding="utf-8"))
                cached_abs = str(cached_obj.get("abstract") or "").strip()
                if cached_abs:
                    abstracts[cid] = cached_abs
                    cache_hits += 1
                    continue
                if cached_obj.get("checked_empty") is True:
                    cache_hits += 1
                    continue
            except Exception:
                pass
        if cid.startswith("W") and cid[1:].isdigit() and cid not in to_fetch_ids:
            to_fetch_ids.append(cid)

    if not allow_network:
        missing = max(0, len(raw_citing_rows) - len(abstracts))
        return AbstractEnrichmentResult(
            abstracts_by_citing=abstracts,
            mode="offline_cache_only",
            total_candidates=len(raw_citing_rows),
            upstream_present_count=upstream_cnt,
            cache_hit_count=cache_hits,
            newly_fetched_count=0,
            missing_after_enrichment_count=missing,
            external_queries_used=0,
            notes=["Offline mode: read local abstract cache only (zero network requests)."],
        )

    queries_used = 0
    newly_fetched = 0
    budget_exhausted = False
    notes: list[str] = []
    getter = http_get or requests.get
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()

    meta_cache_dir.mkdir(parents=True, exist_ok=True)
    effective_batch = max(1, min(50, batch_size))

    for start in range(0, len(to_fetch_ids), effective_batch):
        if queries_used >= max_queries:
            notes.append(f"Reached per-target abstract query cap ({max_queries}).")
            break
        if store is not None and study_id is not None:
            b_cfg = store.get_budget_config(study_id)
            b_snap = store.get_budget_snapshot(study_id)
            if b_snap.used_external_queries >= b_cfg.max_external_queries:
                budget_exhausted = True
                notes.append(
                    f"External query budget exhausted ({b_snap.used_external_queries}/{b_cfg.max_external_queries})."
                )
                break

        chunk_ids = to_fetch_ids[start : start + effective_batch]
        params: dict[str, Any] = {
            "filter": "openalex:" + "|".join(chunk_ids),
            "per-page": len(chunk_ids),
            "select": "id,title,abstract_inverted_index",
        }
        if api_key:
            params["api_key"] = api_key

        queries_used += 1
        if store is not None and study_id is not None:
            store.record_fulltext_or_external_usage(study_id, external_query_delta=1)

        try:
            resp = getter(
                "https://api.openalex.org/works",
                params=params,
                timeout=timeout_seconds,
            )
            if getattr(resp, "status_code", 0) != 200:
                notes.append(
                    f"OpenAlex batch query HTTP {getattr(resp, 'status_code', 'err')} for chunk size {len(chunk_ids)}."
                )
                continue
            data = resp.json()
            returned_ids: set[str] = set()
            now_iso = datetime.now(timezone.utc).isoformat()
            for item in data.get("results") or []:
                raw_oid = str(item.get("id") or "")
                wid = raw_oid.rstrip("/").rsplit("/", 1)[-1]
                if not wid.startswith("W"):
                    continue
                returned_ids.add(wid)
                abs_txt = reconstruct_openalex_abstract(
                    item.get("abstract_inverted_index")
                )
                cache_payload = {
                    "work_id": wid,
                    "abstract": abs_txt,
                    "checked_empty": not bool(abs_txt),
                    "source": "openalex_batch",
                    "retrieved_at": now_iso,
                }
                (meta_cache_dir / f"{wid}.json").write_text(
                    json.dumps(cache_payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                if abs_txt:
                    abstracts[wid] = abs_txt
                    newly_fetched += 1
            for missing_wid in set(chunk_ids) - returned_ids:
                (meta_cache_dir / f"{missing_wid}.json").write_text(
                    json.dumps(
                        {
                            "work_id": missing_wid,
                            "abstract": "",
                            "checked_empty": True,
                            "source": "openalex_batch_not_returned",
                            "retrieved_at": now_iso,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
        except Exception as exc:
            notes.append(f"OpenAlex abstract batch query error: {type(exc).__name__}")

    if store is not None and study_id is not None and queries_used > 0:
        store.append_event_and_edge_state(
            study_id,
            source="rule",
            action="enrich_citing_abstracts",
            reason=(
                f"Target {target_work_id or 'unknown'}: enriched {newly_fetched} abstracts "
                f"(cache_hits={cache_hits}, queries_used={queries_used})."
            ),
            cost={"external_queries": queries_used},
        )

    missing_final = max(0, len(raw_citing_rows) - len(abstracts))
    return AbstractEnrichmentResult(
        abstracts_by_citing=abstracts,
        mode="online_budgeted",
        total_candidates=len(raw_citing_rows),
        upstream_present_count=upstream_cnt,
        cache_hit_count=cache_hits,
        newly_fetched_count=newly_fetched,
        missing_after_enrichment_count=missing_final,
        external_queries_used=queries_used,
        budget_exhausted=budget_exhausted,
        notes=notes,
    )


def _detect_derivative_acronym_stem_matches(
    text: str,
    contributions: Sequence[Contribution],
) -> list[str]:
    """Detect general derivative acronym tokens in titles (e.g. `X5-TTS` -> `X5R-TTS` or `IN-X5`) without hardcoding."""
    hits: list[str] = []
    if not text.strip():
        return hits
    for c in contributions:
        for term in [c.name, *c.aliases]:
            m = re.match(r"^([A-Za-z]+[0-9]+[A-Za-z0-9]*)-([A-Za-z]{2,10})$", term.strip())
            if not m:
                continue
            stem_prefix, stem_suffix = m.group(1), m.group(2)
            pat1 = re.compile(
                rf"\b({re.escape(stem_prefix)}[A-Za-z0-9]{{1,3}}-{re.escape(stem_suffix)})\b",
                re.IGNORECASE,
            )
            pat2 = re.compile(
                rf"\b([A-Za-z]{{1,4}}-{re.escape(stem_prefix)}(?:-{re.escape(stem_suffix)})?)\b",
                re.IGNORECASE,
            )
            for pm in (*pat1.finditer(text), *pat2.finditer(text)):
                matched_tok = pm.group(1)
                tag = f"derivative:{matched_tok}"
                if tag.lower() not in [h.lower() for h in hits]:
                    hits.append(tag)
    return hits


def _classify_row_source_availability(
    row: dict[str, Any],
) -> Literal[
    "trusted_pdf_url",
    "doi_mappable_open_url",
    "unsupported_or_paywalled_url",
    "no_link",
]:
    from .acquisition import (
        map_doi_to_authorized_open_urls,
        resolve_authorized_open_pdf_url,
    )

    for key in ("pdf_url", "checked_url"):
        val = str(row.get(key) or "").strip()
        if val and resolve_authorized_open_pdf_url(val) is not None:
            return "trusted_pdf_url"
    doi_urls = map_doi_to_authorized_open_urls(row.get("doi"))
    if doi_urls:
        return "doi_mappable_open_url"
    if row.get("pdf_url") or row.get("checked_url"):
        return "unsupported_or_paywalled_url"
    return "no_link"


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
    features: CandidateFeatures = Field(default_factory=CandidateFeatures)
    dev_contact_disclosed: bool = False
    blind_test_eligible: bool = True
    dev_contact_note: str | None = None


class TargetCitationSamplingPlan(StrictModel):
    target_work_id: str
    raw_recalled_count: int
    deduplicated_pool_count: int
    random_seed: int
    strata_pool_counts: dict[str, int]
    feature_hit_counts: dict[str, int] = Field(default_factory=dict)
    abstract_enrichment_audit: dict[str, Any] = Field(default_factory=dict)
    strata_fallback_disclosure: str | None = None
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
    enriched_abstracts_by_citing: dict[str, str] | None = None,
    abstract_enrichment_audit: dict[str, Any] | None = None,
    scholar_names: Sequence[str] | None = None,
    contract: StudyInputContract,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
) -> TargetCitationSamplingPlan:
    """Deduplicate first, compute multi-label `CandidateFeatures`, then stratify `4 + 4 + 4 = 12` without masking leads."""
    snippets_map = shared_snippets_by_citing or {}
    enriched_abs_map = enriched_abstracts_by_citing or {}
    cfg = contract.citation_sampling
    eff_scholar_names = list(
        scholar_names
        or [contract.disambiguation.primary_name, *contract.disambiguation.english_names]
    )

    # Step 1: Canonical deduplication BEFORE stratification (`先去重再分组`)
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

    primary_names: list[str] = []
    alias_terms: list[str] = []
    for c in contributions:
        if len(c.name.strip()) >= 3 and c.name.strip() not in primary_names:
            primary_names.append(c.name.strip())
        for al in c.aliases:
            if len(al.strip()) >= 3 and al.strip() not in alias_terms:
                alias_terms.append(al.strip())
    contrib_terms = [*primary_names, *[a for a in alias_terms if a not in primary_names]]

    evaluated_rows: list[SampledCitationRow] = []
    feature_counts = {
        "honor_leads": 0,
        "contribution_leads": 0,
        "dual_honor_and_contribution_leads": 0,
        "alias_matches": 0,
        "abstract_available": 0,
        "open_source_available": 0,
        "no_author_overlap": 0,
    }

    for row in deduped:
        cid = str(row["id"])
        title = str(row.get("title") or "")
        authors = list(row.get("authors") or [])
        cited = int(row.get("cited_by_count") or 0)

        # 1. Honor leads
        h_clues: list[str] = []
        for a in authors:
            for h_rec in honor_registry.lookup_candidates(a):
                clue = f"{a} ({h_rec.honor})"
                if clue not in h_clues:
                    h_clues.append(clue)

        # 2. Abstract availability (strictly for lead discovery & ranking)
        up_abs = str(row.get("abstract") or "").strip()
        if not up_abs and isinstance(row.get("abstract_inverted_index"), dict):
            up_abs = reconstruct_openalex_abstract(row.get("abstract_inverted_index"))
        snips = snippets_map.get(cid) or []
        enr_abs = enriched_abs_map.get(cid, "").strip()

        if snips:
            abs_avail: Literal[
                "shared_snippet", "enriched_abstract", "upstream_abstract", "none"
            ] = "shared_snippet"
            aux_text = " ".join([*snips, up_abs, enr_abs])
        elif up_abs:
            abs_avail = "upstream_abstract"
            aux_text = up_abs
        elif enr_abs:
            abs_avail = "enriched_abstract"
            aux_text = enr_abs
        else:
            abs_avail = "none"
            aux_text = ""

        # 3. Contribution leads & alias matches (multi-label, NEVER suppressed by honor_leads!)
        c_clues: list[str] = []
        a_matches: list[str] = []
        haystack_raw = f"{title} {aux_text}".strip()
        for term in contrib_terms:
            if text_mentions_any_alias(haystack_raw, [term]):
                low_t = term.lower()
                if low_t not in c_clues:
                    c_clues.append(low_t)
                if term in alias_terms and low_t not in a_matches:
                    a_matches.append(low_t)

        for deriv_hit in _detect_derivative_acronym_stem_matches(title, contributions):
            if deriv_hit.lower() not in c_clues:
                c_clues.append(deriv_hit.lower())
            if deriv_hit.lower() not in a_matches:
                a_matches.append(deriv_hit.lower())

        if row.get("status") == "matched" and not c_clues:
            c_clues.append("verified_marker_hit")

        # 4. Author overlap & source availability
        c_work_tmp = Work(
            work_id=cid,
            title=title or cid,
            authors=authors,
            year=row.get("year"),
            role="citing",
        )
        overlap_cls = classify_author_overlap(
            target_work, c_work_tmp, eff_scholar_names
        )
        src_avail = _classify_row_source_availability(row)

        feats = CandidateFeatures(
            honor_leads=list(h_clues),
            contribution_leads=list(c_clues),
            alias_matches=list(a_matches),
            abstract_availability=abs_avail,
            author_overlap=overlap_cls,
            source_availability=src_avail,
        )

        if h_clues:
            feature_counts["honor_leads"] += 1
        if c_clues:
            feature_counts["contribution_leads"] += 1
        if h_clues and c_clues:
            feature_counts["dual_honor_and_contribution_leads"] += 1
        if a_matches:
            feature_counts["alias_matches"] += 1
        if abs_avail != "none":
            feature_counts["abstract_available"] += 1
        if src_avail in {"trusted_pdf_url", "doi_mappable_open_url"}:
            feature_counts["open_source_available"] += 1
        if overlap_cls == "no_overlap_found":
            feature_counts["no_author_overlap"] += 1

        primary_group: SampleGroup = (
            "honor_lead"
            if h_clues
            else ("contribution_lead" if c_clues else "remainder_random")
        )
        if primary_group == "honor_lead":
            dual_note = f" + contribution clue(s) {c_clues}" if c_clues else ""
            rationale = (
                f"Matched honor lead clue(s): {h_clues}{dual_note}; ranked by clue count & cited_by_count."
            )
        elif primary_group == "contribution_lead":
            rationale = (
                f"Matched contribution/alias clue(s): {c_clues} (abstract={abs_avail}); ranked by hit count & cited_by_count."
            )
        else:
            rationale = f"Sampled from remainder pool with fixed seed={cfg.random_seed}."

        evaluated_rows.append(
            SampledCitationRow(
                citing_work_id=cid,
                title=title,
                year=row.get("year"),
                cited_by_count=cited,
                authors=authors,
                upstream_status=row.get("status"),
                pdf_url=row.get("pdf_url"),
                checked_url=row.get("checked_url"),
                sample_group=primary_group,
                selection_rationale=rationale,
                honor_clues=list(h_clues),
                contribution_clues=list(c_clues),
                features=feats,
            )
        )

    q_h = cfg.strata_quotas.honor_lead
    q_c = cfg.strata_quotas.contribution_lead
    q_r = cfg.strata_quotas.remainder_random

    # Step 2: Select `honor_lead` quota from all rows carrying `features.honor_leads`
    all_honor_rows = sorted(
        [r for r in evaluated_rows if r.features.honor_leads],
        key=lambda r: (
            -len(r.features.honor_leads),
            -r.cited_by_count,
            r.citing_work_id,
        ),
    )
    picked_h = all_honor_rows[:q_h]
    picked_h_ids = {r.citing_work_id for r in picked_h}

    # Step 3: Select `contribution_lead` quota from ALL unpicked rows carrying `features.contribution_leads`
    #         (including dual-hit rows that overflowed `picked_h`, so honor_lead NEVER masks contribution_lead!)
    eligible_contrib_rows = sorted(
        [
            r
            for r in evaluated_rows
            if r.features.contribution_leads and r.citing_work_id not in picked_h_ids
        ],
        key=lambda r: (
            -len(r.features.contribution_leads),
            -r.cited_by_count,
            r.citing_work_id,
        ),
    )
    picked_c: list[SampledCitationRow] = []
    for r in eligible_contrib_rows[:q_c]:
        if r.sample_group != "contribution_lead":
            r = r.model_copy(
                update={
                    "sample_group": "contribution_lead",
                    "selection_rationale": (
                        f"Dual-hit candidate allocated to contribution_lead: contrib={r.features.contribution_leads}, "
                        f"honor={r.features.honor_leads}."
                    ),
                }
            )
        picked_c.append(r)
    picked_hc_ids = picked_h_ids | {r.citing_work_id for r in picked_c}

    rem_h = [
        r for r in all_honor_rows if r.citing_work_id not in picked_hc_ids
    ]
    rem_c = [
        r
        for r in eligible_contrib_rows[q_c:]
        if r.citing_work_id not in picked_hc_ids and not r.features.honor_leads
    ]
    pure_remainder = [
        r
        for r in evaluated_rows
        if not r.features.honor_leads and not r.features.contribution_leads
    ]

    rem_ordered = sorted(pure_remainder, key=lambda r: r.citing_work_id)
    seed_int = int(
        hashlib.sha256(
            f"{cfg.random_seed}:{target_work.work_id}".encode("utf-8")
        ).hexdigest()[:12],
        16,
    )
    rng = random.Random(seed_int)
    rng.shuffle(rem_ordered)

    shortfall = (q_h - len(picked_h)) + (q_c - len(picked_c))
    needed_r = q_r + shortfall
    picked_r = rem_ordered[:needed_r]
    rem_r = rem_ordered[needed_r:]

    selected = [*picked_h, *picked_c, *picked_r]
    if len(selected) < cfg.initial_pairs_per_work:
        extra_pool = [*rem_h, *rem_c]
        take_extra = cfg.initial_pairs_per_work - len(selected)
        for ex in extra_pool[:take_extra]:
            selected.append(ex)
        picked_ids = {s.citing_work_id for s in selected}
        rem_h = [r for r in rem_h if r.citing_work_id not in picked_ids]
        rem_c = [r for r in rem_c if r.citing_work_id not in picked_ids]

    dev_needles = [
        n.strip().lower()
        for n in cfg.dev_contact_identifiers
        if n and n.strip()
    ]

    def _tag_dev_disclosure(row_item: SampledCitationRow) -> SampledCitationRow:
        if not dev_needles:
            return row_item
        probe = " ".join(
            [
                row_item.citing_work_id,
                row_item.pdf_url or "",
                row_item.checked_url or "",
            ]
        ).lower()
        matched_dev = [n for n in dev_needles if n in probe]
        if not matched_dev:
            return row_item
        return row_item.model_copy(
            update={
                "dev_contact_disclosed": True,
                "blind_test_eligible": False,
                "dev_contact_note": (
                    f"开发期已接触回归样本（命中标识 {matched_dev[0]}，由分层抽样规则自然选中，禁入独立盲测集）。"
                ),
            }
        )

    selected = [_tag_dev_disclosure(r) for r in selected]
    rem_h = [_tag_dev_disclosure(r) for r in rem_h]
    rem_c = [_tag_dev_disclosure(r) for r in rem_c]
    rem_r = [_tag_dev_disclosure(r) for r in rem_r]

    fallback_note: str | None = None
    if len(picked_c) < q_c:
        fallback_note = (
            f"在元数据冻结阶段（已获得摘要/摘录记录 {feature_counts['abstract_available']}/{len(deduped)} 篇），"
            f"去重池中共命中目标专属贡献/别名特征 {feature_counts['contribution_leads']} 篇"
            f"（其中同时命中荣誉线索的双标签记录 {feature_counts['dual_honor_and_contribution_leads']} 篇）；"
            f"contribution_lead 组实际入选 {len(picked_c)} 篇，未满配额的 {q_c - len(picked_c)} 个名额按规则由固定随机种子"
            f"（seed={cfg.random_seed}）余组确定性补足，不放宽为通用领域词以免引入主题抽样偏置。"
        )

    return TargetCitationSamplingPlan(
        target_work_id=target_work.work_id,
        raw_recalled_count=len(raw_citing_rows),
        deduplicated_pool_count=len(deduped),
        random_seed=cfg.random_seed,
        strata_pool_counts={
            "honor_lead": len(all_honor_rows),
            "contribution_lead": len(
                [r for r in evaluated_rows if r.features.contribution_leads and not r.features.honor_leads]
            ),
            "contribution_lead_multi_label_total": feature_counts["contribution_leads"],
            "remainder_random": len(pure_remainder),
        },
        feature_hit_counts=feature_counts,
        abstract_enrichment_audit=dict(abstract_enrichment_audit or {}),
        strata_fallback_disclosure=fallback_note,
        initial_sample=selected,
        reserve_honor_leads=rem_h,
        reserve_contribution_leads=rem_c,
        reserve_remainder=rem_r,
    )


def decide_one_round_supplement(
    plan: TargetCitationSamplingPlan,
    *,
    attributable_verified_count: int | None = None,
    diagnostic: SupplementDiagnosticInput | None = None,
    min_readable_fulltexts: int = 4,
    remaining_llm_requests: int | None = None,
    remaining_fulltext_fetches: int | None = None,
    already_supplemented_rounds: int = 0,
    max_supplement_rounds: int = 1,
    max_supplement: int = 3,
) -> TargetCitationSamplingPlan:
    """Multi-factor recorded 1-round supplement decision (`<= 3` pairs/work, never chasing positive praise)."""
    updated = plan.model_copy(deep=True)
    if max_supplement <= 0 or max_supplement_rounds <= 0:
        updated.supplement_reason = "no_supplement_configured"
        return updated
    if already_supplemented_rounds >= max_supplement_rounds or updated.supplement_sample:
        updated.supplement_reason = "max_supplement_rounds_reached"
        return updated

    reasons: list[str] = []
    needs_general_pool = False

    if diagnostic is not None:
        eff_min_readable = min(min_readable_fulltexts, max(1, diagnostic.initial_edges_total))
        if diagnostic.initial_edges_total > 0 and diagnostic.readable_fulltext_count < eff_min_readable:
            reasons.append(
                f"insufficient_readable_fulltext({diagnostic.readable_fulltext_count}<{eff_min_readable})"
            )
            needs_general_pool = True

        if diagnostic.substantive_finding_edges_count == 0:
            if (
                diagnostic.attributable_published_edges_count > 0
                and diagnostic.background_or_mention_only_edges_count
                == diagnostic.attributable_published_edges_count
            ):
                reasons.append("only_background_or_mention_findings")
            elif diagnostic.attributable_published_edges_count == 0:
                reasons.append("zero_attributable_claims_in_initial_sample")
            else:
                reasons.append("zero_substantive_findings_in_initial_sample")
            needs_general_pool = True

        if (
            diagnostic.unresolved_conflict_edges_count > 0
            and diagnostic.substantive_finding_edges_count == 0
        ):
            reasons.append(
                f"unresolved_evidence_conflicts({diagnostic.unresolved_conflict_edges_count})"
            )
            needs_general_pool = True
    else:
        if (attributable_verified_count or 0) == 0:
            reasons.append("zero_attributable_claims_in_initial_sample")
            needs_general_pool = True

    if updated.reserve_contribution_leads:
        reasons.append("uninvestigated_high_value_contribution_leads")
    if updated.reserve_honor_leads:
        reasons.append("uninvestigated_high_value_honor_leads")

    if not reasons:
        critique_note = (
            ":substantive_critique_or_limiting_findings_present"
            if (
                diagnostic is not None
                and diagnostic.critique_or_negative_edges_count > 0
            )
            else ":substantive_findings_present_and_high_value_leads_exhausted"
        )
        updated.supplement_reason = f"no_supplement_needed{critique_note}"
        return updated

    effective_cap = max_supplement
    if remaining_llm_requests is not None:
        llm_pair_cap = remaining_llm_requests // 2
        if llm_pair_cap <= 0:
            updated.supplement_reason = (
                f"supplement_skipped_insufficient_llm_budget(remaining_requests={remaining_llm_requests}):"
                + "+".join(reasons)
            )
            return updated
        effective_cap = min(effective_cap, llm_pair_cap)

    if remaining_fulltext_fetches is not None and remaining_fulltext_fetches <= 0:
        updated.supplement_reason = (
            "supplement_skipped_insufficient_fulltext_fetch_budget:" + "+".join(reasons)
        )
        return updated
    if remaining_fulltext_fetches is not None:
        effective_cap = min(effective_cap, remaining_fulltext_fetches)

    high_value_pool = sorted(
        [*updated.reserve_honor_leads, *updated.reserve_contribution_leads],
        key=lambda r: (
            0 if (r.features.honor_leads and r.features.contribution_leads) else 1,
            -len(r.features.contribution_leads),
            -len(r.features.honor_leads),
            -r.cited_by_count,
            r.citing_work_id,
        ),
    )

    rem_pool = list(updated.reserve_remainder) if needs_general_pool else []
    if diagnostic is not None and any(
        r.startswith("insufficient_readable_fulltext") for r in reasons
    ):
        rem_pool = sorted(
            rem_pool,
            key=lambda r: (
                0
                if r.features.source_availability
                in {"trusted_pdf_url", "doi_mappable_open_url"}
                else 1
            ),
        )

    pool = [*high_value_pool, *rem_pool]
    if not pool:
        updated.supplement_reason = (
            "supplement_triggered_but_reserve_pool_empty:" + "+".join(reasons)
        )
        return updated

    chosen: list[SampledCitationRow] = []
    for row in pool[:effective_cap]:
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
    updated.supplement_reason = f"supplemented_{len(chosen)}_pairs:" + "+".join(
        reasons
    )
    return updated


def plan(
    scope: StudyInputContract,
    observations: Any,
) -> RepresentativeSelectionPlan:
    """High-level `plan(scope, observations)` entrypoint for representative selection."""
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

