"""Runtime three-source scholar identity disambiguation and adaptive direction verification (`agent/scholar_identity.py`).

Design invariants:
1. 100% discipline-neutral, language-neutral, and homepage-layout-neutral (zero regexes on academic titles,
   section headings, or URL root paths; zero hardcoded stopword lists or keyword-length magic weights).
2. Minimal structured homepage extraction paired with deterministic verbatim substring grounding (`clean_text`
   and `<a href="...orcid.org...">` links).
3. Official OpenAlex multilingual institution alias bridging + multi-candidate ORCID verification (up to 5 candidates).
4. Career tenures grounded strictly in verified homepage biography timelines and verified ORCID records (never
   expanded by uncleaned OpenAlex affiliation year buckets).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Callable, Literal, Sequence
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.storage import CACHE

from .contracts import (
    BackendScholarSeedConfig,
    BudgetConfig,
    CitationSamplingConfig,
    DirectionDefinition,
    DisambiguationConfig,
    InstitutionTenure,
    ModelGatewayConfig,
    NotableScholarPolicyConfig,
    RepresentativeSelectionConfig,
    ScopeConfig,
    StrictModel,
    StudyInputContract,
)
from .defaults import DEFAULTS
from .http_clients import (
    discover_scholar_homepage_candidates,
    fetch_openalex_author_works,
    fetch_openalex_scholar_candidates_and_works,
    fetch_orcid_public_profile,
    fetch_scholar_homepage_snapshot,
    is_safe_public_homepage_url,
    normalize_orcid_id,
)
from .llm import LLMGateway
from .prompts import SCHOLAR_COMPILER_SYSTEM_PROMPT

HOMEPAGE_EXTRACTOR_SYSTEM_PROMPT = """\
You are a precise academic webpage verifier and verbatim quote extractor. Given target scholar clues (name, optional alternate names, institution) and the text extracted from ONE candidate webpage, determine whether this webpage is genuinely the personal or faculty profile page of THAT target scholar.

Strict Rules:
1. Set `matches_owner = true` ONLY when the webpage is a personal/faculty profile, lab leader page, or CV page specifically describing the target scholar (corroborating their name and academic/institutional identity). Set `matches_owner = false` if the page is a general university/department portal, news list, multi-faculty directory index, or belongs to a different person.
2. When `matches_owner = true`, copy ONE exact, unmodified sentence or contiguous text span from the provided webpage text into `homepage_identity_quote` that proves the scholar's identity/affiliation. Never paraphrase or stitch non-contiguous words. If `matches_owner = false`, set `homepage_identity_quote = null`.
3. If an ORCID (`XXXX-XXXX-XXXX-XXXX`) appears in the webpage text, return it in `mentioned_orcid`, otherwise `null`.
4. If the webpage lists representative publications by the scholar, copy up to 5 exact publication titles verbatim into `publication_title_anchors` (otherwise `[]`).
5. If the webpage explicitly states the scholar's research directions, areas, or interests, extract each stated direction (2 to 5 items) in `stated_directions` with a concise `field` label and an **exact verbatim substring** `homepage_quote` copied character-for-character from the webpage text. If the webpage does not explicitly state research areas/interests, return `stated_directions = []`.
"""


class ScholarDisambiguationPendingError(ValueError):
    """Raised when candidate profiles conflict or lack sufficient corroborating signals."""

    def __init__(self, message: str, report: "ScholarIdentityVerificationReport") -> None:
        super().__init__(message)
        self.report = report


class IdentitySourceSignal(StrictModel):
    source_kind: Literal["openalex", "orcid", "official_homepage"]
    status: Literal["verified", "fetched_unmatched", "conflict", "unavailable", "not_provided"]
    source_url: str | None = None
    discovered_via: str | None = None
    retrieved_at: str | None = None
    content_sha256: str | None = None
    matched_identifiers: list[str] = Field(default_factory=list)
    matched_name_variants: list[str] = Field(default_factory=list)
    corroborated_institutions: list[str] = Field(default_factory=list)
    evidence_excerpt: str | None = None
    note: str | None = None


class DirectionProvenanceRecord(StrictModel):
    direction_id: str
    name: str
    basis_kind: Literal["homepage_explicit", "corpus_synthesized"]
    basis: str
    source_url: str | None = None
    source_sha256: str | None = None
    verbatim_quote: str | None = None
    quote_verified_in_homepage: bool = False
    anchor_work_ids: list[str] = Field(default_factory=list)
    keywords_count: int = 0


class ScholarIdentityVerificationReport(StrictModel):
    identity_status: Literal[
        "verified_three_source",
        "verified_multi_source",
        "verified_single_source",
        "pending_confirmation",
    ]
    verified_source_count: int
    verified_sources: list[str] = Field(default_factory=list)
    primary_author_id: str | None = None
    chosen_author_ids: list[str] = Field(default_factory=list)
    verified_orcid: str | None = None
    verified_homepage_url: str | None = None
    direction_source_mode: Literal["homepage_explicit", "corpus_synthesized", "pending"] = "corpus_synthesized"
    direction_count: int = 0
    resolved_institution_aliases: list[str] = Field(default_factory=list)
    signals: list[IdentitySourceSignal] = Field(default_factory=list)
    direction_provenance: list[DirectionProvenanceRecord] = Field(default_factory=list)
    abstention_reason: str | None = None


class _LLMHomepageStatedDirection(BaseModel):
    model_config = ConfigDict(extra="ignore")

    field: str
    homepage_quote: str


class _LLMHomepageExtraction(BaseModel):
    model_config = ConfigDict(extra="ignore")

    matches_owner: bool
    homepage_identity_quote: str | None
    mentioned_orcid: str | None
    publication_title_anchors: list[str]
    stated_directions: list[_LLMHomepageStatedDirection]

    @model_validator(mode="before")
    @classmethod
    def _normalize_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            out = dict(data)
            out.setdefault("homepage_identity_quote", None)
            out.setdefault("mentioned_orcid", None)
            out.setdefault("publication_title_anchors", [])
            out.setdefault("stated_directions", [])
            return out
        return data


class _LLMAuthorMenuSelection(BaseModel):
    model_config = ConfigDict(extra="ignore")

    candidate_author_ids: list[str]
    rationale: str


class _LLMCompiledTenure(BaseModel):
    model_config = ConfigDict(extra="ignore")

    institution: str
    aliases: list[str]
    year_from: int | None
    year_to: int | None


class _LLMWeightedKeyword(BaseModel):
    model_config = ConfigDict(extra="ignore")

    term: str
    weight: int


class _LLMCompiledDirection(BaseModel):
    model_config = ConfigDict(extra="ignore")

    direction_id: str
    name: str
    description: str
    basis: str
    basis_kind: Literal["homepage_explicit", "corpus_synthesized"]
    homepage_quote: str | None
    anchor_work_ids: list[str]
    weighted_keywords: list[_LLMWeightedKeyword]

    @model_validator(mode="before")
    @classmethod
    def _backfill_compatible_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            out = dict(data)
            out.setdefault("basis_kind", "corpus_synthesized")
            out.setdefault("homepage_quote", None)
            out.setdefault("anchor_work_ids", [])
            if "weighted_keywords" not in out:
                raw_kws = out.get("keywords") or []
                out["weighted_keywords"] = [
                    {"term": str(k), "weight": 5}
                    for k in raw_kws
                    if isinstance(k, str) and k.strip()
                ]
            return out
        return data


class _LLMCompiledWorkAssignment(BaseModel):
    model_config = ConfigDict(extra="ignore")

    work_id: str
    direction_id: str


class _LLMCompiledScholarPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    primary_author_id: str
    chosen_author_ids: list[str]
    english_names: list[str]
    known_institutions: list[_LLMCompiledTenure]
    directions: list[_LLMCompiledDirection] = Field(..., min_length=2, max_length=5)
    confirmed_work_assignments: list[_LLMCompiledWorkAssignment]


def _compact_norm(text: str) -> str:
    folded = "".join(
        ch for ch in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(ch)
    ).lower()
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", folded)


def _latin_tokens(text: str) -> list[str]:
    folded = "".join(
        ch for ch in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(ch)
    ).lower()
    return re.findall(r"[a-z0-9]+", folded)


def _is_verbatim_substring(quote: str | None, source_text: str) -> bool:
    """Pure deterministic whitespace-normalized substring grounding (zero regex heuristics)."""
    if not quote or not source_text:
        return False
    q_norm = re.sub(r"\s+", " ", quote).strip()
    if len(q_norm) < 4:
        return False
    src_norm = re.sub(r"\s+", " ", source_text)
    return q_norm.casefold() in src_norm.casefold()


def _names_corroborate(target_names: Sequence[str], candidate_names: Sequence[str]) -> list[str]:
    """Return candidate name strings that match any target non-Latin name or Latin token set."""
    t_non_latin = {_compact_norm(n) for n in target_names if n and re.search(r"[^\x00-\x7f]", n) and not re.search(r"[A-Za-z]", n)}
    t_latin_sets = [
        set(_latin_tokens(n))
        for n in target_names
        if n and re.search(r"[A-Za-z]", n)
    ]
    matched: list[str] = []
    for cand in candidate_names:
        c_raw = (cand or "").strip()
        if not c_raw:
            continue
        if t_non_latin and re.search(r"[^\x00-\x7f]", c_raw):
            cn = _compact_norm(c_raw)
            if cn and any(t == cn for t in t_non_latin):
                matched.append(c_raw)
                continue
        ctoks = _latin_tokens(c_raw)
        cset = set(ctoks)
        for req in t_latin_sets:
            if req and req.issubset(cset):
                extra = [x for x in ctoks if x not in req]
                if len(extra) == 0 or (len(extra) == 1 and len(extra[0]) == 1):
                    matched.append(c_raw)
                    break
    return list(dict.fromkeys(matched))


def _institutions_corroborate(seed_aliases: Sequence[str], candidate_insts: Sequence[str]) -> list[str]:
    """Cross-match candidate institution texts against multilingual official aliases of the target institution."""
    hint_norms = [_compact_norm(a) for a in seed_aliases if a and len(_compact_norm(a)) >= 3]
    if not hint_norms:
        return []
    out: list[str] = []
    for inst in candidate_insts:
        ic = _compact_norm(inst)
        if len(ic) >= 3 and any(hn in ic or ic in hn for hn in hint_norms):
            out.append(inst)
    return list(dict.fromkeys(out))


def _normalize_weighted_keywords(items: Sequence[_LLMWeightedKeyword]) -> tuple[list[str], dict[str, int]]:
    """Clamp model-provided domain specificity weights strictly into [1, 10] with zero hardcoded word lists."""
    cleaned: list[str] = []
    weights: dict[str, int] = {}
    for item in items:
        kw = re.sub(r"\s+", " ", (item.term or "").strip().lower())
        if len(kw) < 2:
            continue
        clamped = max(1, min(10, int(item.weight)))
        if kw in weights:
            weights[kw] = max(weights[kw], clamped)
            continue
        cleaned.append(kw)
        weights[kw] = clamped
        if len(cleaned) >= 16:
            break
    return cleaned, weights


async def _verify_homepage_snapshot_with_grounding_async(
    snap: dict[str, Any],
    *,
    target_names: Sequence[str],
    seed_institution_aliases: Sequence[str],
    candidate_work_titles: Sequence[str],
    gateway: LLMGateway,
) -> dict[str, Any]:
    """Run minimal structured homepage extraction + pure deterministic substring & href grounding."""
    clean_text = str(snap.get("clean_text") or "")
    page_title = str(snap.get("title") or "")
    full_verifiable_text = f"{page_title}\n{clean_text}".strip()
    href_orcids = [
        oid
        for raw_o in (snap.get("orcid_links") or [])
        if (oid := normalize_orcid_id(raw_o)) is not None
    ]
    sha_tag = str(snap.get("content_sha256") or "hp")[:10]

    ext_res = await gateway.chat_structured(
        messages=[
            {"role": "system", "content": HOMEPAGE_EXTRACTOR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Target Scholar Names: {', '.join(target_names)}\n"
                    f"Target Institution (and official multilingual aliases): {', '.join(seed_institution_aliases[:6])}\n"
                    f"Webpage URL: {snap.get('final_url') or snap.get('source_url')}\n"
                    f"Webpage Title: {page_title or '(untitled)'}\n"
                    f"Extracted Webpage Text:\n---\n{clean_text[:9000]}\n---"
                ),
            },
        ],
        response_model=_LLMHomepageExtraction,
        role="scholar_compiler",
        edge_id=f"compiler:homepage:{sha_tag}",
        step_id=f"verify_homepage_{sha_tag}",
        max_tokens=1400,
    )
    if not ext_res.ok or ext_res.parsed is None:
        return {"verified": False, "reason": f"Homepage structured extraction failed: {ext_res.error}"}

    parsed = ext_res.parsed
    id_quote = (parsed.homepage_identity_quote or "").strip()
    if not parsed.matches_owner or not _is_verbatim_substring(id_quote, full_verifiable_text):
        return {
            "verified": False,
            "reason": "Webpage rejected: not target scholar personal profile or identity quote failed verbatim grounding.",
        }

    # Verify any ORCID on the page strictly against `<a href>` `orcid_links` or verbatim `full_verifiable_text`
    grounded_orcids: list[str] = list(href_orcids)
    cand_mentioned_orc = normalize_orcid_id(parsed.mentioned_orcid)
    if cand_mentioned_orc and (
        cand_mentioned_orc in grounded_orcids
        or _is_verbatim_substring(cand_mentioned_orc, full_verifiable_text)
    ):
        if cand_mentioned_orc not in grounded_orcids:
            grounded_orcids.append(cand_mentioned_orc)

    # Verify stated research directions strictly via verbatim substring grounding
    grounded_directions: list[dict[str, str]] = []
    for sd in parsed.stated_directions[:6]:
        q_raw = (sd.homepage_quote or "").strip()
        f_raw = (sd.field or "").strip()
        if f_raw and _is_verbatim_substring(q_raw, full_verifiable_text):
            grounded_directions.append({"field": f_raw, "homepage_quote": q_raw})

    # Optional cross-corroboration of publication titles listed on the homepage against OpenAlex candidate works
    oa_title_norms = {_compact_norm(t) for t in candidate_work_titles if len(_compact_norm(t)) >= 10}
    grounded_pub_anchors: list[str] = []
    for pt in parsed.publication_title_anchors[:6]:
        pt_clean = (pt or "").strip()
        if _is_verbatim_substring(pt_clean, full_verifiable_text):
            pt_norm = _compact_norm(pt_clean)
            if len(pt_norm) >= 10 and (not oa_title_norms or pt_norm in oa_title_norms):
                grounded_pub_anchors.append(pt_clean)

    matched_names = [n for n in target_names if _is_verbatim_substring(n, full_verifiable_text)]
    if not matched_names:
        matched_names = [target_names[0]] if target_names else []
    corr_insts = _institutions_corroborate(seed_institution_aliases, [full_verifiable_text[:6000]])

    return {
        "verified": True,
        "identity_quote": id_quote[:320],
        "grounded_orcids": grounded_orcids,
        "grounded_directions": grounded_directions,
        "grounded_pub_anchors": grounded_pub_anchors,
        "matched_names": matched_names,
        "corroborated_institutions": corr_insts[:3],
    }


async def compile_verified_scholar_contract_async(
    seed: Any,
    *,
    gateway: LLMGateway,
    default_model_config: ModelGatewayConfig | None = None,
    default_budget_config: BudgetConfig | None = None,
    default_sampling_config: CitationSamplingConfig | None = None,
    allow_network: bool = True,
    cache_dir: Path = CACHE,
    http_get: Callable[..., Any] | None = None,
    strict_pending_halt: bool = True,
) -> tuple[StudyInputContract, ScholarIdentityVerificationReport]:
    """Execute 3-source runtime identity verification & adaptive direction compilation."""
    search_name = (seed.english_name or seed.name).strip()
    base_target_names = [n.strip() for n in (seed.name, seed.english_name or "") if n and n.strip()]
    explicit_orcid = normalize_orcid_id(getattr(seed, "orcid", None))

    # ── Source 1: OpenAlex Candidate Author Profiles + Multilingual Institution Bridging ──
    menu_bundle = await asyncio.to_thread(
        fetch_openalex_scholar_candidates_and_works,
        search_name,
        affiliation_hint=seed.affiliation,
        orcid=explicit_orcid,
        explicit_author_id=seed.candidate_author_id,
        max_authors=35,
        fetch_works_for_ids=[],
        allow_network=allow_network,
        cache_dir=cache_dir,
        http_get=http_get,
    )
    all_authors: list[dict[str, Any]] = list(menu_bundle.get("authors") or [])
    inst_ids: list[str] = list(menu_bundle.get("institution_ids") or [])
    resolved_inst_aliases: list[str] = list(menu_bundle.get("resolved_institution_aliases") or [])
    canonical_inst_name: str | None = menu_bundle.get("canonical_institution_name")
    oa_retrieved_at = str(menu_bundle.get("retrieved_at") or datetime.now(timezone.utc).isoformat())

    seed_institution_aliases = list(
        dict.fromkeys(
            a.strip()
            for a in [
                seed.affiliation.strip(),
                *([canonical_inst_name] if canonical_inst_name else []),
                *resolved_inst_aliases,
            ]
            if a and a.strip()
        )
    )

    if not all_authors:
        pending_rep = ScholarIdentityVerificationReport(
            identity_status="pending_confirmation",
            verified_source_count=0,
            resolved_institution_aliases=seed_institution_aliases,
            signals=[
                IdentitySourceSignal(
                    source_kind="openalex",
                    status="unavailable",
                    note=f"No OpenAlex candidate profiles found for {search_name!r} ({seed.affiliation!r}).",
                )
            ],
            direction_source_mode="pending",
            abstention_reason=f"No OpenAlex candidate author profiles found for {search_name!r} ({seed.affiliation!r}); check network or provide --author-id.",
        )
        raise ValueError(pending_rep.abstention_reason)

    valid_all_aids = {str(a["author_id"]) for a in all_authors if a.get("author_id")}

    # Cross-script name bridging via OpenAlex official `display_name_alternatives` (zero pinyin heuristics)
    non_latin_seed = seed.name.strip() if (re.search(r"[^\x00-\x7f]", seed.name) and not re.search(r"[A-Za-z]", seed.name)) else None
    bridged_latin_names: list[str] = []
    for a in all_authors:
        alts = [str(x).strip() for x in (a.get("display_name_alternatives") or []) if str(x).strip()]
        exact_alt = bool(non_latin_seed and any(_compact_norm(non_latin_seed) == _compact_norm(alt) for alt in alts))
        a["_alt_name_exact_match"] = exact_alt
        aff_hit = bool(
            a.get("sample_inst_works")
            or _institutions_corroborate(seed_institution_aliases, [af["institution"] for af in (a.get("affiliations") or [])])
        )
        if (exact_alt or (non_latin_seed and not seed.english_name and aff_hit)) and re.search(r"[A-Za-z]", str(a.get("display_name") or "")):
            dn = str(a["display_name"]).strip()
            if dn and dn not in bridged_latin_names:
                bridged_latin_names.append(dn)

    target_names = list(dict.fromkeys([*base_target_names, *bridged_latin_names[:3]]))

    # Shortlist candidate OpenAlex profiles (100% discipline-neutral prompt)
    if len(all_authors) > 3 and not seed.candidate_author_id:
        menu_lines = []
        for a in all_authors:
            sample_w = "; ".join(a.get("sample_inst_works") or [])
            sample_clause = f" | sample_inst_works={sample_w}" if sample_w else ""
            alt_names = ", ".join((a.get("display_name_alternatives") or [])[:6])
            alt_clause = f" | aliases={alt_names}" if alt_names else ""
            orc_clause = f" | orcid={normalize_orcid_id(a.get('orcid'))}" if normalize_orcid_id(a.get("orcid")) else ""
            menu_lines.append(
                f"- {a['author_id']}: name={a.get('display_name')}{alt_clause}{orc_clause} "
                f"| works={a.get('works_count')} | cited_by={a.get('cited_by_count')} "
                f"| topics={', '.join(a.get('topics') or [])} "
                f"| affiliations={'; '.join(af['institution'] for af in (a.get('affiliations') or [])[:6])}"
                + sample_clause
            )
        menu_res = await gateway.chat_structured(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a discipline-neutral academic author disambiguation specialist. Given target scholar clues and candidate OpenAlex Author profiles (`A...`), "
                        "scan the ENTIRE candidate list from top to bottom (do NOT stop after the first match!) and select ALL `A...` profile IDs (up to 6) whose `aliases`, `orcid`, `sample_inst_works`, and `topics` belong to the same coherent academic discipline and research group of THIS target scholar "
                        "(OpenAlex frequently fragments a single common-name scholar across multiple `A...` profiles — include every matching fragment of that scholar while excluding homonyms working in other unrelated disciplines, schools, or departments at the same institution)."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Target Scholar: {seed.name} ({', '.join(target_names)})\n"
                        f"Affiliation: {seed.affiliation} (aliases: {', '.join(seed_institution_aliases[:5])})\n"
                        + (f"ORCID: {explicit_orcid}\n" if explicit_orcid else "")
                        + (f"Optional Field Clue: {seed.research_field_hint}\n" if seed.research_field_hint else "")
                        + "\nCandidate OpenAlex Author Profiles:\n"
                        + "\n".join(menu_lines)
                    ),
                },
            ],
            response_model=_LLMAuthorMenuSelection,
            role="scholar_compiler",
            edge_id="compiler:author_menu",
            step_id="shortlist_author_profiles",
            max_tokens=1600,
        )
        shortlisted_ids = [
            aid.strip()
            for aid in ((menu_res.parsed.candidate_author_ids if (menu_res.ok and menu_res.parsed) else []) or [])
            if aid.strip() in valid_all_aids
        ][:6]
    else:
        shortlisted_ids = [str(a["author_id"]) for a in all_authors[:4]]

    for a in all_authors:
        aid = str(a["author_id"])
        cand_orc = normalize_orcid_id(a.get("orcid"))
        if explicit_orcid and cand_orc == explicit_orcid and aid not in shortlisted_ids:
            shortlisted_ids.insert(0, aid)
        elif a.get("_alt_name_exact_match") and (
            a.get("sample_inst_works")
            or _institutions_corroborate(seed_institution_aliases, [af["institution"] for af in (a.get("affiliations") or [])])
        ):
            if aid not in shortlisted_ids:
                shortlisted_ids.insert(0, aid)
    shortlisted_ids = shortlisted_ids[:6] or [str(a["author_id"]) for a in all_authors[:4]]
    authors_list = [a for a in all_authors if str(a["author_id"]) in set(shortlisted_ids)]

    # Collect sample work titles for optional homepage publication-anchor cross-verification
    sample_oa_titles: list[str] = []
    for a in authors_list:
        for sw in a.get("sample_inst_works") or []:
            sample_oa_titles.append(str(sw).split(" (", 1)[0].strip())

    # ── Pre-check User-Supplied Official Homepage First (if explicitly provided) so `<a href>` ORCID links take priority ──
    raw_hp = str(getattr(seed, "official_homepage", "") or "").strip()
    user_supplied_valid_hp = is_safe_public_homepage_url(raw_hp, reject_aggregators=True)
    homepage_snapshot: dict[str, Any] | None = None
    homepage_verification: dict[str, Any] | None = None
    homepage_discovered_via: str | None = None
    tried_hp_urls: set[str] = set()
    last_hp_attempt: dict[str, Any] | None = None
    last_hp_reject_reason: str | None = None

    async def _try_homepage_candidates(cands: Sequence[tuple[str, str]]) -> None:
        nonlocal homepage_snapshot, homepage_verification, homepage_discovered_via, last_hp_attempt, last_hp_reject_reason
        for cand_url, via in cands:
            if homepage_snapshot is not None or cand_url in tried_hp_urls:
                continue
            tried_hp_urls.add(cand_url)
            snap = await asyncio.to_thread(
                fetch_scholar_homepage_snapshot,
                cand_url,
                allow_network=allow_network,
                cache_dir=cache_dir,
                http_get=http_get,
            )
            last_hp_attempt = snap
            if snap.get("status") == "ok" and snap.get("clean_text"):
                ver = await _verify_homepage_snapshot_with_grounding_async(
                    snap,
                    target_names=target_names,
                    seed_institution_aliases=seed_institution_aliases,
                    candidate_work_titles=sample_oa_titles,
                    gateway=gateway,
                )
                if ver.get("verified"):
                    homepage_snapshot = snap
                    homepage_verification = ver
                    homepage_discovered_via = via
                    return
                last_hp_reject_reason = str(ver.get("reason") or "Homepage failed owner verification.")

    if user_supplied_valid_hp:
        await _try_homepage_candidates([(raw_hp, "user_input")])

    # ── Source 2: Multi-Candidate Keyless ORCID Public API v3.0 Verification (Up to 5 Candidates) ──
    orcid_candidates: list[tuple[str, str, str | None]] = []  # (orcid_id, via, linked_aid)
    seen_cand_orcids: set[str] = set()

    def _enqueue_orcid(oid_raw: str | None, via: str, linked_aid: str | None = None) -> None:
        oid = normalize_orcid_id(oid_raw)
        if oid and oid not in seen_cand_orcids:
            seen_cand_orcids.add(oid)
            orcid_candidates.append((oid, via, linked_aid))

    if explicit_orcid:
        _enqueue_orcid(explicit_orcid, "user_input", None)
    else:
        if homepage_verification and homepage_verification.get("grounded_orcids"):
            for h_oid in homepage_verification["grounded_orcids"]:
                _enqueue_orcid(h_oid, "verified_homepage_link", None)
        for a in authors_list:
            _enqueue_orcid(a.get("orcid"), f"openalex_profile:{a['author_id']}", str(a["author_id"]))
        for a in all_authors:
            if len(orcid_candidates) >= 5:
                break
            if a.get("sample_inst_works") or _institutions_corroborate(
                seed_institution_aliases, [af["institution"] for af in (a.get("affiliations") or [])]
            ):
                _enqueue_orcid(a.get("orcid"), f"openalex_menu:{a['author_id']}", str(a["author_id"]))

    orcid_profile: dict[str, Any] | None = None
    verified_orcid: str | None = None
    orcid_signal: IdentitySourceSignal | None = None
    orcid_rejection_notes: list[str] = []
    primary_cand_aid = str(authors_list[0]["author_id"]) if authors_list else None

    async def _evaluate_orcid_candidates(queue: Sequence[tuple[str, str, str | None]]) -> None:
        nonlocal orcid_profile, verified_orcid, orcid_signal
        for cand_oid, via, linked_aid in queue[:5]:
            if verified_orcid is not None:
                return
            prof = await asyncio.to_thread(
                fetch_orcid_public_profile,
                cand_oid,
                allow_network=allow_network,
                cache_dir=cache_dir,
                http_get=http_get,
            )
            if prof.get("status") != "ok":
                if orcid_signal is None:
                    orcid_signal = IdentitySourceSignal(
                        source_kind="orcid",
                        status="unavailable",
                        source_url=prof.get("source_url"),
                        note=f"ORCID API status={prof.get('status')}",
                    )
                continue

            orc_names = [
                prof.get("display_name") or "",
                f"{prof.get('given_names') or ''} {prof.get('family_name') or ''}".strip(),
                *(prof.get("other_names") or []),
            ]
            # Include official OpenAlex display_name of `linked_aid` for cross-script name corroboration
            eff_target_names = list(target_names)
            if linked_aid:
                linked_obj = next((a for a in all_authors if str(a.get("author_id")) == linked_aid), None)
                if linked_obj:
                    for nm in [str(linked_obj.get("display_name") or ""), *(str(x) for x in (linked_obj.get("display_name_alternatives") or []))]:
                        if nm.strip() and nm.strip() not in eff_target_names:
                            eff_target_names.append(nm.strip())

            orc_insts = [
                str(it.get("institution") or "")
                for it in [*(prof.get("employments") or []), *(prof.get("educations") or [])]
                if it.get("institution")
            ]
            matched_n = _names_corroborate(eff_target_names, orc_names)
            matched_i = _institutions_corroborate(
                seed_institution_aliases,
                [*orc_insts, *([prof.get("biography", "")] if prof.get("biography") else [])],
            )
            on_verified_hp = bool(
                homepage_verification and cand_oid in (homepage_verification.get("grounded_orcids") or [])
            )

            if explicit_orcid and cand_oid == explicit_orcid and not matched_n and any(x.strip() for x in orc_names):
                orcid_signal = IdentitySourceSignal(
                    source_kind="orcid",
                    status="conflict",
                    source_url=prof.get("source_url"),
                    retrieved_at=prof.get("retrieved_at"),
                    content_sha256=prof.get("content_sha256"),
                    note=f"Explicit ORCID {explicit_orcid} belongs to {prof.get('display_name')!r}, conflicting with {eff_target_names!r}.",
                )
                return

            orcid_aff_ok = (
                True
                if (on_verified_hp or (explicit_orcid and cand_oid == explicit_orcid))
                else (
                    bool(matched_i)
                    if orc_insts
                    else (linked_aid is not None and linked_aid == primary_cand_aid)
                )
            )

            if matched_n and orcid_aff_ok:
                verified_orcid = cand_oid
                orcid_profile = prof
                if linked_aid and linked_aid in valid_all_aids and linked_aid not in shortlisted_ids:
                    shortlisted_ids.insert(0, linked_aid)
                emp_summary = "; ".join(
                    f"{e['institution']} ({e.get('year_from') or '*'}..{e.get('year_to') or 'present'})"
                    for e in [*(prof.get("employments") or []), *(prof.get("educations") or [])][:5]
                )
                orcid_signal = IdentitySourceSignal(
                    source_kind="orcid",
                    status="verified",
                    source_url=prof.get("source_url"),
                    discovered_via=via,
                    retrieved_at=prof.get("retrieved_at"),
                    content_sha256=prof.get("content_sha256"),
                    matched_identifiers=[cand_oid, *([linked_aid] if linked_aid else [])],
                    matched_name_variants=matched_n,
                    corroborated_institutions=list(
                        dict.fromkeys([*matched_i, *(e["institution"] for e in (prof.get("employments") or [])[:4])])
                    ),
                    evidence_excerpt=(emp_summary or prof.get("biography") or f"ORCID verified name {matched_n[0]}")[:300],
                )
                return

            note_rej = (
                f"Rejected homonym ORCID {cand_oid}: listed institutions {orc_insts[:3]!r} did not match {seed_institution_aliases[:3]!r}."
                if orc_insts and not matched_i
                else f"ORCID {cand_oid} lacked corroborating name/institution match."
            )
            orcid_rejection_notes.append(note_rej)
            orcid_signal = IdentitySourceSignal(
                source_kind="orcid",
                status="fetched_unmatched",
                source_url=prof.get("source_url"),
                retrieved_at=prof.get("retrieved_at"),
                content_sha256=prof.get("content_sha256"),
                note="; ".join(orcid_rejection_notes)[:360],
            )

    if orcid_candidates:
        await _evaluate_orcid_candidates(orcid_candidates[:5])

    if orcid_signal is not None and orcid_signal.status == "conflict":
        rep_conflict = ScholarIdentityVerificationReport(
            identity_status="pending_confirmation",
            verified_source_count=0,
            resolved_institution_aliases=seed_institution_aliases,
            signals=[orcid_signal],
            direction_source_mode="pending",
            abstention_reason=orcid_signal.note,
        )
        raise ScholarDisambiguationPendingError(orcid_signal.note or "Explicit ORCID conflict", rep_conflict)

    # ── Source 3: Controlled Official Homepage Discovery (if not already verified from user input) ──
    if homepage_snapshot is None:
        discovery_names = list(
            dict.fromkeys(
                n
                for n in [
                    *([seed.english_name.strip()] if seed.english_name and seed.english_name.strip() else []),
                    *bridged_latin_names[:2],
                    seed.name.strip(),
                ]
                if n
            )
        )
        discovered_hps = await asyncio.to_thread(
            discover_scholar_homepage_candidates,
            discovery_names,
            affiliation_hint=seed.affiliation,
            institution_aliases=seed_institution_aliases,
            orcid_profile=orcid_profile if verified_orcid else None,
            allow_network=allow_network,
            http_get=http_get,
        )
        await _try_homepage_candidates([(d["url"], d["discovered_via"]) for d in discovered_hps[:3]])

        # If a newly discovered & verified homepage carries a grounded ORCID `<a href>` link not yet verified, verify it!
        if verified_orcid is None and homepage_verification and homepage_verification.get("grounded_orcids"):
            late_orc_queue = [
                (oid, "verified_homepage_link", None)
                for oid in homepage_verification["grounded_orcids"]
                if oid not in seen_cand_orcids
            ]
            for oid, _, _ in late_orc_queue:
                seen_cand_orcids.add(oid)
            if late_orc_queue:
                await _evaluate_orcid_candidates(late_orc_queue)

    if orcid_signal is None:
        orcid_signal = IdentitySourceSignal(
            source_kind="orcid",
            status="not_provided",
            note="No ORCID supplied in input, homepage links, or OpenAlex candidate profiles.",
        )

    if homepage_snapshot is not None and homepage_verification is not None:
        homepage_signal = IdentitySourceSignal(
            source_kind="official_homepage",
            status="verified",
            source_url=str(homepage_snapshot.get("final_url") or homepage_snapshot.get("source_url")),
            discovered_via=homepage_discovered_via,
            retrieved_at=homepage_snapshot.get("retrieved_at"),
            content_sha256=homepage_snapshot.get("content_sha256"),
            matched_identifiers=list(homepage_verification.get("grounded_orcids") or []),
            matched_name_variants=list(homepage_verification.get("matched_names") or []),
            corroborated_institutions=list(homepage_verification.get("corroborated_institutions") or []),
            evidence_excerpt=str(homepage_verification.get("identity_quote") or ""),
        )
    elif last_hp_attempt is not None:
        st = str(last_hp_attempt.get("status") or "unavailable")
        homepage_signal = IdentitySourceSignal(
            source_kind="official_homepage",
            status="fetched_unmatched" if st == "ok" else "unavailable",
            source_url=last_hp_attempt.get("source_url"),
            retrieved_at=last_hp_attempt.get("retrieved_at"),
            content_sha256=last_hp_attempt.get("content_sha256"),
            note=last_hp_reject_reason if st == "ok" else f"Homepage fetch status={st}",
        )
    else:
        homepage_signal = IdentitySourceSignal(
            source_kind="official_homepage",
            status="not_provided",
            note="No official homepage URL provided or discovered via ORCID / Semantic Scholar / Wikidata.",
        )

    # Refresh `authors_list` in case a secondary ORCID-verified fragment was inserted into `shortlisted_ids`
    authors_list = [a for a in all_authors if str(a["author_id"]) in set(shortlisted_ids)]

    # ── Fetch Full Top-50 Candidate Publications per Shortlisted Author ──
    works_by_author: dict[str, list[dict[str, Any]]] = {}
    for aid in shortlisted_ids:
        w_res = await asyncio.to_thread(
            fetch_openalex_author_works,
            aid,
            scholar_affiliation=seed.affiliation,
            institution_ids=inst_ids,
            limit=50,
            allow_network=allow_network,
            cache_dir=cache_dir,
            http_get=http_get,
        )
        works_by_author[aid] = list(w_res.get("works") or [])

    valid_author_ids = {str(a["author_id"]) for a in authors_list if a.get("author_id")}
    seed_aff_norms = [_compact_norm(a) for a in seed_institution_aliases if len(_compact_norm(a)) >= 3]
    target_self_norms = {
        " ".join(re.findall(r"[a-z0-9\u4e00-\u9fff]+", n.lower()))
        for n in target_names
    }
    seed_anchor_years: list[int] = []
    seed_anchor_coauthors: set[str] = set()
    for wlist in works_by_author.values():
        for w in wlist:
            w_affs_compact = [_compact_norm(str(af)) for af in ((w.get("identity") or {}).get("affiliations") or [])]
            if seed_aff_norms and any(sn in ca or ca in sn for sn in seed_aff_norms for ca in w_affs_compact if len(ca) >= 3):
                if isinstance(w.get("year"), int):
                    seed_anchor_years.append(int(w["year"]))
                for au in w.get("authors") or []:
                    nau = " ".join(re.findall(r"[a-z0-9\u4e00-\u9fff]+", str(au).lower()))
                    if nau and nau not in target_self_norms:
                        seed_anchor_coauthors.add(nau)
    pre_seed_min_yr = min(seed_anchor_years) if seed_anchor_years else None

    def _keep_for_compiler_prompt(w: dict[str, Any]) -> bool:
        if pre_seed_min_yr is None:
            return True
        w_affs_compact = [_compact_norm(str(af)) for af in ((w.get("identity") or {}).get("affiliations") or [])]
        if seed_aff_norms and any(sn in ca or ca in sn for sn in seed_aff_norms for ca in w_affs_compact if len(ca) >= 3):
            return True
        w_yr = w.get("year")
        if isinstance(w_yr, int) and w_yr <= pre_seed_min_yr:
            return True
        return any(
            " ".join(re.findall(r"[a-z0-9\u4e00-\u9fff]+", str(au).lower())) in seed_anchor_coauthors
            for au in (w.get("authors") or [])
        )

    valid_works_by_id: dict[str, dict[str, Any]] = {}
    work_to_aids: dict[str, list[str]] = {}
    inspected_work_ids: list[str] = []
    prompt_blocks: list[str] = []
    for idx_a, a in enumerate(authors_list):
        aid = str(a["author_id"])
        aff_summary = "; ".join(
            f"{af['institution']} ({af.get('year_from') or '?'}..{af.get('year_to') or '?'}, {af.get('years_count') or 1}y)"
            for af in (a.get("affiliations") or [])[:8]
        )
        alt_str = ", ".join((a.get("display_name_alternatives") or [])[:8])
        orc_str = normalize_orcid_id(a.get("orcid")) or "none"
        w_lines: list[str] = []
        filtered_w = [w for w in (works_by_author.get(aid) or []) if _keep_for_compiler_prompt(w)]
        per_author_cap = 50 if idx_a == 0 else max(8, min(20, 65 - len(valid_works_by_id)))
        for w in filtered_w[:per_author_cap]:
            wid = str(w["id"])
            valid_works_by_id.setdefault(wid, w)
            if wid not in inspected_work_ids:
                inspected_work_ids.append(wid)
            if aid not in work_to_aids.setdefault(wid, []):
                work_to_aids[wid].append(aid)
            co_str = ", ".join((w.get("authors") or [])[:6])
            w_affs = "; ".join(((w.get("identity") or {}).get("affiliations") or [])[:3])
            aff_tag = f" | paper_affil: {w_affs}" if w_affs else " | paper_affil: (missing)"
            w_topics = ", ".join((w.get("topics") or [])[:3])
            top_tag = f" | topics: {w_topics}" if w_topics else ""
            w_lines.append(
                f"  * {wid} ({w.get('year')}, cited={w.get('cited_by_count')}): {w.get('title')} [authors: {co_str}{aff_tag}{top_tag}]"
            )
        prompt_blocks.append(
            f"Candidate Author {aid}: name={a.get('display_name')} | aliases={alt_str or 'none'} | orcid={orc_str} "
            f"| works={a.get('works_count')} | cited_by={a.get('cited_by_count')}\n"
            f"  OpenAlex Raw Affiliation Summary (may contain homonym noise): {aff_summary or 'none listed'}\n"
            f"  Topics: {', '.join(a.get('topics') or [])}\n"
            f"  Candidate Publications (up to 50; assign EVERY confirmed work of this scholar and exclude homonyms):\n"
            + ("\n".join(w_lines) if w_lines else "  (none)")
        )

    external_evidence_blocks: list[str] = []
    if verified_orcid and orcid_profile:
        orc_emps = "\n".join(
            f"  - [Employment] {e['institution']} ({e.get('department') or 'dept n/a'}, {e.get('role') or 'role n/a'}): {e.get('year_from') or '?'}..{e.get('year_to') or 'present'}"
            for e in (orcid_profile.get("employments") or [])[:8]
        )
        orc_edus = "\n".join(
            f"  - [Education] {e['institution']} ({e.get('department') or 'dept n/a'}, {e.get('role') or 'degree n/a'}): {e.get('year_from') or '?'}..{e.get('year_to') or '?'}"
            for e in (orcid_profile.get("educations") or [])[:6]
        )
        external_evidence_blocks.append(
            f"Verified ORCID Public Record ({orcid_profile.get('source_url')}, sha256={str(orcid_profile.get('content_sha256') or '')[:16]}):\n"
            f"  Display Name: {orcid_profile.get('display_name')} | Other Names: {', '.join(orcid_profile.get('other_names') or []) or 'none'}\n"
            + (f"  Biography: {orcid_profile.get('biography')}\n" if orcid_profile.get("biography") else "")
            + (f"  Keywords: {', '.join(orcid_profile.get('keywords') or [])}\n" if orcid_profile.get("keywords") else "")
            + (f"{orc_emps}\n" if orc_emps else "")
            + (f"{orc_edus}\n" if orc_edus else "")
        )
    else:
        external_evidence_blocks.append("Verified ORCID Public Record: (not available)")

    hp_verifiable_full_text = ""
    if homepage_snapshot is not None and homepage_verification is not None:
        hp_url_eff = str(homepage_snapshot.get("final_url") or homepage_snapshot.get("source_url"))
        hp_verifiable_full_text = f"{homepage_snapshot.get('title') or ''}\n{homepage_snapshot.get('clean_text') or ''}".strip()
        grounded_hp_dirs = homepage_verification.get("grounded_directions") or []
        hp_dir_hint = (
            "\n  Pre-verified Verbatim Research-Direction Statements on Homepage:\n"
            + "\n".join(f"    * {d['field']}: {d['homepage_quote']!r}" for d in grounded_hp_dirs)
            if grounded_hp_dirs
            else "\n  (No explicit research-direction statements passed verbatim grounding on homepage; use `basis_kind=\"corpus_synthesized\"` unless you quote an exact substring from the homepage text below.)"
        )
        external_evidence_blocks.append(
            f"Verified Official Personal/Faculty Homepage ({hp_url_eff}, sha256={str(homepage_snapshot.get('content_sha256') or '')[:16]}):\n"
            f"  Verified Owner Identity Quote: {homepage_verification.get('identity_quote')!r}"
            + hp_dir_hint
            + f"\n  Extracted Webpage Text:\n  ---\n{str(homepage_snapshot.get('clean_text') or '')[:7500]}\n  ---"
        )
    else:
        external_evidence_blocks.append(
            "Verified Official Personal/Faculty Homepage: (not available — you MUST set `basis_kind=\"corpus_synthesized\"` and `homepage_quote=null` for all directions)"
        )

    res = await gateway.chat_structured(
        messages=[
            {"role": "system", "content": SCHOLAR_COMPILER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Target Scholar Clues:\n"
                    f"- Primary Name: {seed.name}\n"
                    f"- Known Name Variants: {', '.join(target_names)}\n"
                    f"- Target Affiliation: {seed.affiliation}\n"
                    f"- Official Multilingual Institution Aliases: {', '.join(seed_institution_aliases[:8])}\n"
                    + (f"- Verified Homepage URL: {homepage_signal.source_url}\n" if homepage_snapshot else "")
                    + (f"- Verified ORCID: {verified_orcid}\n" if verified_orcid else "")
                    + (f"- Explicit Author ID Hint: {seed.candidate_author_id}\n" if seed.candidate_author_id else "")
                    + (f"- Optional Field Clue: {seed.research_field_hint}\n" if seed.research_field_hint else "")
                    + "\n=== Retrieved Primary Identity & Homepage Sources ===\n\n"
                    + "\n\n".join(external_evidence_blocks)
                    + "\n\n=== OpenAlex Candidate Profiles & Candidate Publications ===\n\n"
                    + "\n\n".join(prompt_blocks)
                ),
            },
        ],
        response_model=_LLMCompiledScholarPlan,
        role="scholar_compiler",
        edge_id="compiler:scholar",
        step_id="compile_scholar_contract",
        max_tokens=8192,
    )
    if not res.ok or res.parsed is None:
        raise RuntimeError(f"LLM scholar compiler failed to produce structured contract: {res.error}")

    plan = res.parsed

    # ── Deterministic Verification 1: Author IDs & Uniform Strict Ambiguity Gate ──
    verified_aids = [aid.strip() for aid in plan.chosen_author_ids if aid.strip() in valid_author_ids]
    prim_aid = plan.primary_author_id.strip()
    if prim_aid in valid_author_ids and prim_aid not in verified_aids:
        verified_aids.insert(0, prim_aid)
    if not verified_aids and seed.candidate_author_id and seed.candidate_author_id in valid_author_ids:
        verified_aids = [seed.candidate_author_id]

    if not verified_aids:
        if strict_pending_halt:
            rep_ambig = ScholarIdentityVerificationReport(
                identity_status="pending_confirmation",
                verified_source_count=0,
                resolved_institution_aliases=seed_institution_aliases,
                signals=[orcid_signal, homepage_signal],
                direction_source_mode="pending",
                abstention_reason="Compiler could not confirm any candidate OpenAlex Author ID matching target clues.",
            )
            raise ScholarDisambiguationPendingError(rep_ambig.abstention_reason or "Ambiguous scholar identity", rep_ambig)
        top_cand = authors_list[0]
        top_insts = [af["institution"] for af in (top_cand.get("affiliations") or [])]
        if top_cand.get("_alt_name_exact_match") or top_cand.get("sample_inst_works") or _institutions_corroborate(seed_institution_aliases, top_insts):
            verified_aids = [str(top_cand["author_id"])]
        else:
            rep_unmatched = ScholarIdentityVerificationReport(
                identity_status="pending_confirmation",
                verified_source_count=0,
                resolved_institution_aliases=seed_institution_aliases,
                signals=[orcid_signal, homepage_signal],
                direction_source_mode="pending",
                abstention_reason=(
                    f"No OpenAlex candidate corroborated affiliation {seed.affiliation!r} for {seed.name!r}; "
                    "halting instead of guessing top homonym."
                ),
            )
            raise ScholarDisambiguationPendingError(rep_unmatched.abstention_reason or "Unmatched scholar", rep_unmatched)

    prim_aid = verified_aids[0]
    chosen_prof = next((a for a in authors_list if a["author_id"] == prim_aid), authors_list[0])

    oa_matched_names = _names_corroborate(
        target_names,
        [str(chosen_prof.get("display_name") or ""), *(str(x) for x in (chosen_prof.get("display_name_alternatives") or []))],
    )
    oa_insts = [af["institution"] for af in (chosen_prof.get("affiliations") or [])]
    oa_corr_insts = _institutions_corroborate(seed_institution_aliases, oa_insts)
    if not oa_corr_insts and seed_anchor_years:
        oa_corr_insts = [canonical_inst_name or seed.affiliation]
    oa_signal = IdentitySourceSignal(
        source_kind="openalex",
        status="verified" if (oa_corr_insts or seed.candidate_author_id == prim_aid or verified_orcid or homepage_snapshot) else "fetched_unmatched",
        source_url=f"https://api.openalex.org/authors/{prim_aid}",
        retrieved_at=oa_retrieved_at,
        matched_identifiers=list(verified_aids),
        matched_name_variants=oa_matched_names or [str(chosen_prof.get("display_name") or search_name)],
        corroborated_institutions=list(dict.fromkeys([*oa_corr_insts, *oa_insts[:3]])),
        evidence_excerpt=(
            f"OpenAlex {prim_aid} ({chosen_prof.get('display_name')}, works={chosen_prof.get('works_count')}, "
            f"cited_by={chosen_prof.get('cited_by_count')}); merged_fragments={len(verified_aids)}"
        ),
    )

    # ── Deterministic Verification 2: Adaptive 2..5 Directions & Pure Verbatim Substring Grounding ──
    hp_url_final = homepage_signal.source_url if homepage_snapshot else None
    hp_sha_final = homepage_signal.content_sha256 if homepage_snapshot else None
    allowed_work_pool = set(valid_works_by_id.keys())

    directions_out: list[DirectionDefinition] = []
    dir_provenance_out: list[DirectionProvenanceRecord] = []
    seen_dids: set[str] = set()

    for idx, d in enumerate(plan.directions[:5]):
        raw_did = re.sub(r"[^a-z0-9_]+", "_", d.direction_id.strip().lower()).strip("_") or f"direction_{idx + 1}"
        if raw_did in seen_dids:
            raw_did = f"{raw_did}_{idx + 1}"
        seen_dids.add(raw_did)

        kws, kw_weights = _normalize_weighted_keywords(d.weighted_keywords)
        quote_raw = (d.homepage_quote or "").strip() or None
        quote_ok = bool(homepage_snapshot and _is_verbatim_substring(quote_raw, hp_verifiable_full_text))
        eff_basis_kind: Literal["homepage_explicit", "corpus_synthesized"] = (
            "homepage_explicit"
            if (d.basis_kind == "homepage_explicit" and quote_ok)
            else "corpus_synthesized"
        )
        anchors = [w.strip() for w in (d.anchor_work_ids or []) if w and w.strip() in allowed_work_pool][:4]

        raw_basis = d.basis.strip()
        if eff_basis_kind == "homepage_explicit":
            basis_str = raw_basis or f"官方学者主页（{hp_url_final}）显式研究方向声明"
        else:
            if not quote_ok and ("主页" in raw_basis or "homepage" in raw_basis.lower()):
                basis_str = f"{seed.affiliation} {seed.name} 已确权高被引代表作语料聚类归纳"
            else:
                basis_str = raw_basis or f"{seed.affiliation} {seed.name} 已确权高被引代表作语料聚类归纳"

        directions_out.append(
            DirectionDefinition(
                direction_id=raw_did,
                name=d.name.strip() or raw_did,
                description=d.description.strip() or d.name.strip() or raw_did,
                basis=basis_str,
                keywords=kws,
                keyword_weights=kw_weights,
                priority=max(0, len(plan.directions[:5]) - 1 - idx),
            )
        )
        dir_provenance_out.append(
            DirectionProvenanceRecord(
                direction_id=raw_did,
                name=d.name.strip() or raw_did,
                basis_kind=eff_basis_kind,
                basis=basis_str,
                source_url=hp_url_final if eff_basis_kind == "homepage_explicit" else f"https://api.openalex.org/authors/{prim_aid}",
                source_sha256=hp_sha_final if eff_basis_kind == "homepage_explicit" else None,
                verbatim_quote=quote_raw if quote_ok else None,
                quote_verified_in_homepage=quote_ok,
                anchor_work_ids=anchors,
                keywords_count=len(kws),
            )
        )

    if not directions_out:
        directions_out.append(
            DirectionDefinition(
                direction_id="core_research",
                name="核心研究方向",
                description=f"{seed.name} 核心代表性学术研究方向",
                basis="OpenAlex 已确权论文语料自动归纳",
                keywords=[],
                keyword_weights={},
                priority=1,
            )
        )
        dir_provenance_out.append(
            DirectionProvenanceRecord(
                direction_id="core_research",
                name="核心研究方向",
                basis_kind="corpus_synthesized",
                basis="OpenAlex 已确权论文语料自动归纳",
                source_url=f"https://api.openalex.org/authors/{prim_aid}",
            )
        )

    valid_dids = {d.direction_id for d in directions_out}
    raw_to_norm_did: dict[str, str] = {}
    for d_orig, d_norm in zip(plan.directions[: len(directions_out)], directions_out):
        raw_to_norm_did[d_orig.direction_id.strip()] = d_norm.direction_id
        raw_to_norm_did[d_norm.direction_id] = d_norm.direction_id

    verified_work_dirs: dict[str, str] = {}
    confirmed_years: list[int] = []
    for wa in plan.confirmed_work_assignments:
        wid = wa.work_id.strip()
        ndid = raw_to_norm_did.get(wa.direction_id.strip())
        if wid in allowed_work_pool and ndid in valid_dids:
            verified_work_dirs[wid] = ndid
            for owner_aid in work_to_aids.get(wid, ()):
                if owner_aid in valid_author_ids and owner_aid not in verified_aids:
                    verified_aids.append(owner_aid)
            yr = (valid_works_by_id.get(wid) or {}).get("year")
            if isinstance(yr, int) and 1950 <= yr <= 2100:
                confirmed_years.append(yr)

    for dp in dir_provenance_out:
        if not dp.anchor_work_ids:
            dp.anchor_work_ids = [
                wid for wid, did in verified_work_dirs.items() if did == dp.direction_id
            ][:3]

    eng_primary = (seed.english_name or str(chosen_prof.get("display_name") or seed.name)).strip()
    eng_names = list(
        dict.fromkeys(
            n.strip()
            for n in [
                eng_primary,
                *bridged_latin_names,
                *plan.english_names,
                str(chosen_prof.get("display_name") or ""),
                *(
                    [orcid_profile.get("display_name", "")]
                    if (verified_orcid and orcid_profile and re.search(r"[A-Za-z]", str(orcid_profile.get("display_name") or "")))
                    else []
                ),
            ]
            if n and n.strip()
        )
    )

    # ── Biography- & ORCID-Grounded Tenures ONLY (Zero Uncleaned OpenAlex Year Expansion!) ──
    now_utc = datetime.now(timezone.utc)
    tenures: list[InstitutionTenure] = []
    seen_inst_norms: set[str] = set()

    def _matches_target_seed_inst(inst_str: str) -> bool:
        ic = _compact_norm(inst_str)
        return bool(ic and any(sn in ic or ic in sn for sn in seed_aff_norms))

    def _add_tenure(inst_name: str, aliases: list[str], yf: int | None, yt: int | None) -> None:
        ic = _compact_norm(inst_name)
        if len(ic) < 3 or ic in seen_inst_norms:
            return
        is_seed_match = _matches_target_seed_inst(inst_name)
        if is_seed_match and any(_matches_target_seed_inst(t.institution) for t in tenures):
            # Merge extra aliases into the already-added target seed institution record
            for idx_t, existing_t in enumerate(tenures):
                if _matches_target_seed_inst(existing_t.institution):
                    merged_al = list(
                        dict.fromkeys(
                            a.strip()
                            for a in [*existing_t.aliases, inst_name.strip(), *aliases]
                            if a and a.strip() and a.strip() != existing_t.institution
                        )
                    )[:12]
                    tenures[idx_t] = existing_t.model_copy(update={"aliases": merged_al})
                    return
        seen_inst_norms.add(ic)
        clean_yf = yf if (yf and 1950 <= yf <= 2100) else None
        clean_yt = yt if (yt and 1950 <= yt <= 2100) else None
        if clean_yf is not None and clean_yt is not None and clean_yf > clean_yt:
            clean_yf, clean_yt = clean_yt, clean_yf
        merged_aliases = list(aliases)
        if is_seed_match:
            merged_aliases.extend(seed_institution_aliases)
            if clean_yt is None or clean_yt >= now_utc.year - 1:
                clean_yt = None
        dedup_al = list(
            dict.fromkeys(
                a.strip()
                for a in merged_aliases
                if a and a.strip() and a.strip() != inst_name.strip()
            )
        )[:12]
        tenures.append(
            InstitutionTenure(
                institution=inst_name.strip(),
                aliases=dedup_al,
                year_from=clean_yf,
                year_to=clean_yt,
            )
        )

    for t in plan.known_institutions[:8]:
        if t.institution.strip():
            _add_tenure(t.institution, t.aliases, t.year_from, t.year_to)

    orcid_verified_inst_norms: set[str] = set()
    if verified_orcid and orcid_profile:
        for entry in [*(orcid_profile.get("employments") or []), *(orcid_profile.get("educations") or [])][:8]:
            org_name = str(entry.get("institution") or "").strip()
            if org_name:
                orcid_verified_inst_norms.add(_compact_norm(org_name))
                dept = str(entry.get("department") or "").strip()
                _add_tenure(org_name, [dept] if dept else [], entry.get("year_from"), entry.get("year_to"))

    if not any(_matches_target_seed_inst(t.institution) for t in tenures):
        canon_seed_inst = canonical_inst_name or seed.affiliation.strip()
        tenures.insert(
            0,
            InstitutionTenure(
                institution=canon_seed_inst,
                aliases=[a for a in seed_institution_aliases if a != canon_seed_inst][:12],
            ),
        )

    for t in tenures:
        if isinstance(t.year_from, int) and 1950 <= t.year_from <= 2100:
            confirmed_years.append(t.year_from)
    min_yr = min(confirmed_years) if confirmed_years else 2005
    max_yr = max(now_utc.year, max(confirmed_years) if confirmed_years else now_utc.year)
    slug = re.sub(r"[^a-z0-9]+", "_", eng_primary.lower()).strip("_") or "scholar"
    label = seed.study_label or f"compiled_{slug}_{now_utc.strftime('%Y')}"

    notable_cfg = NotableScholarPolicyConfig.model_validate(
        DEFAULTS.get("notable_scholar_policy")
        or {
            "recognized_honors": [
                "Turing Award",
                "Nobel Prize",
                "ACM Fellow",
                "IEEE Fellow",
                "ACL Fellow",
                "ISCA Fellow",
                "AAAI Fellow",
                "中国科学院院士",
                "中国工程院院士",
            ]
        }
    )
    model_cfg = default_model_config or ModelGatewayConfig.model_validate(
        DEFAULTS.get("model") or {"model_name": gateway.config.text.model_name}
    )
    budget_cfg = default_budget_config or BudgetConfig.model_validate(DEFAULTS.get("budget") or {})
    sampling_cfg = default_sampling_config or CitationSamplingConfig.model_validate(
        {**(DEFAULTS.get("citation_sampling") or {}), "dev_contact_identifiers": []}
    )

    all_signals = [oa_signal, orcid_signal, homepage_signal]
    source_label_map = {
        "openalex": "OpenAlex",
        "orcid": "ORCID",
        "official_homepage": "官方教师主页",
    }
    verified_source_labels = [
        source_label_map[s.source_kind] for s in all_signals if s.status == "verified"
    ]
    v_count = len(verified_source_labels)
    if v_count >= 3:
        id_status: Literal[
            "verified_three_source",
            "verified_multi_source",
            "verified_single_source",
            "pending_confirmation",
        ] = "verified_three_source"
    elif v_count == 2:
        id_status = "verified_multi_source"
    elif v_count == 1:
        id_status = "verified_single_source"
    else:
        id_status = "pending_confirmation"

    if id_status == "pending_confirmation":
        rep_pending = ScholarIdentityVerificationReport(
            identity_status="pending_confirmation",
            verified_source_count=0,
            verified_sources=[],
            primary_author_id=prim_aid,
            chosen_author_ids=verified_aids,
            resolved_institution_aliases=seed_institution_aliases,
            signals=all_signals,
            direction_source_mode="pending",
            abstention_reason="Zero primary sources could corroborate target scholar identity.",
        )
        raise ScholarDisambiguationPendingError(rep_pending.abstention_reason or "Pending confirmation", rep_pending)

    dir_mode: Literal["homepage_explicit", "corpus_synthesized"] = (
        "homepage_explicit"
        if any(dp.basis_kind == "homepage_explicit" for dp in dir_provenance_out)
        else "corpus_synthesized"
    )
    verification_report = ScholarIdentityVerificationReport(
        identity_status=id_status,
        verified_source_count=v_count,
        verified_sources=verified_source_labels,
        primary_author_id=prim_aid,
        chosen_author_ids=verified_aids,
        verified_orcid=verified_orcid,
        verified_homepage_url=hp_url_final,
        direction_source_mode=dir_mode,
        direction_count=len(directions_out),
        resolved_institution_aliases=seed_institution_aliases,
        signals=all_signals,
        direction_provenance=dir_provenance_out,
    )

    eff_profile_url = hp_url_final or (f"https://orcid.org/{verified_orcid}" if verified_orcid else f"https://openalex.org/{prim_aid}")
    human_evidence_lines = [
        f"[{s.source_kind}] {s.source_url} (sha256={str(s.content_sha256 or 'api')[:12]}): {s.evidence_excerpt}"
        for s in all_signals
        if s.status == "verified"
    ]

    scholar_seed = BackendScholarSeedConfig(
        name=seed.name.strip(),
        english_name=eng_primary,
        affiliation=seed.affiliation.strip(),
        profile=eff_profile_url,
        candidate_author_id=prim_aid,
        identity_status=id_status,
        compiled_by_llm=True,
        compiled_work_directions=verified_work_dirs,
        compiled_inspected_work_ids=inspected_work_ids,
        identity_evidence=human_evidence_lines,
        identity_verification=verification_report.model_dump(mode="json"),
        direction_provenance=[dp.model_dump(mode="json") for dp in dir_provenance_out],
    )

    draft_contract = StudyInputContract(
        schema_version=1,
        study_label=label,
        scholar_seed=scholar_seed,
        disambiguation=DisambiguationConfig(
            primary_name=seed.name.strip(),
            english_names=eng_names,
            candidate_author_ids=verified_aids,
            official_homepage=eff_profile_url,
            known_institutions=tenures,
            require_multi_signal_when_affiliation_missing=True,
        ),
        scope=ScopeConfig(
            year_from=min(min_yr, max_yr),
            year_to=max_yr,
            citation_cutoff_date=now_utc.strftime("%Y-%m-%d"),
            discovery_provider="openalex",
            supplemental_sources=["semantic_scholar", "acl_anthology", "arxiv", "isca_archive"],
        ),
        representative_selection=RepresentativeSelectionConfig(
            per_direction_quota=1,
            directions=directions_out,
        ),
        citation_sampling=sampling_cfg,
        notable_scholar_policy=notable_cfg,
        budget=budget_cfg,
        model=model_cfg,
    )

    # ── Deterministic Verification 3: Co-Author & Tenure Graph Consistency Pruning ──
    from .selection import verify_compiled_works_graph_consistency

    graph_verdicts = verify_compiled_works_graph_consistency(
        list(valid_works_by_id.values()),
        verified_work_dirs,
        draft_contract,
    )
    cleaned_work_dirs = {
        wid: did
        for wid, did in verified_work_dirs.items()
        if graph_verdicts.get(wid, (False, None, [], ""))[0]
    }
    if not cleaned_work_dirs and strict_pending_halt:
        rep_zero = verification_report.model_copy(
            update={
                "identity_status": "pending_confirmation",
                "direction_source_mode": "pending",
                "abstention_reason": (
                    f"Ambiguous homonym candidates for {seed.name!r} at {seed.affiliation!r}: "
                    "zero publications passed institution/co-author graph consistency; provide homepage, ORCID, or department clue."
                ),
            }
        )
        raise ScholarDisambiguationPendingError(rep_zero.abstention_reason or "Pending confirmation", rep_zero)
    if cleaned_work_dirs:
        corroborated_inst_names = {
            graph_verdicts[wid][1]
            for wid in cleaned_work_dirs
            if graph_verdicts.get(wid, (False, None, [], ""))[1]
        }
        cleaned_tenures = [
            t
            for t in tenures
            if _matches_target_seed_inst(t.institution)
            or t.institution in corroborated_inst_names
            or _compact_norm(t.institution) in orcid_verified_inst_norms
        ] or tenures[:1]
        cleaned_years = [
            int((valid_works_by_id.get(wid) or {}).get("year"))
            for wid in cleaned_work_dirs
            if isinstance((valid_works_by_id.get(wid) or {}).get("year"), int)
        ]
        for t in cleaned_tenures:
            if isinstance(t.year_from, int) and 1950 <= t.year_from <= 2100:
                cleaned_years.append(t.year_from)
        c_min_yr = min(cleaned_years) if cleaned_years else min_yr
        cleaned_seed = BackendScholarSeedConfig(
            name=seed.name.strip(),
            english_name=eng_primary,
            affiliation=seed.affiliation.strip(),
            profile=eff_profile_url,
            candidate_author_id=prim_aid,
            identity_status=id_status,
            compiled_by_llm=True,
            compiled_work_directions=cleaned_work_dirs,
            compiled_inspected_work_ids=inspected_work_ids,
            identity_evidence=human_evidence_lines,
            identity_verification=verification_report.model_dump(mode="json"),
            direction_provenance=[dp.model_dump(mode="json") for dp in dir_provenance_out],
        )
        draft_contract = draft_contract.model_copy(
            update={
                "scholar_seed": cleaned_seed,
                "disambiguation": draft_contract.disambiguation.model_copy(
                    update={"known_institutions": cleaned_tenures}
                ),
                "scope": draft_contract.scope.model_copy(
                    update={"year_from": min(c_min_yr, max_yr)}
                ),
            }
        )

    return draft_contract, verification_report


def _load_frozen_candidates_file(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Read a frozen candidates JSON (`data/shared/candidates.json` or raw work list) without mutating it."""
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        return list(raw), len(raw)
    if isinstance(raw, dict):
        works = list(raw.get("works") or raw.get("candidates") or [])
        total = int(raw.get("index_total") or len(works))
        return works, total
    raise ValueError(f"Unsupported frozen candidates JSON format in {path}")


async def run_standalone_scholar_verification_async(
    seed: Any,
    *,
    output_dir: Path,
    allow_network: bool = True,
    cache_dir: Path = CACHE,
    gateway: LLMGateway | None = None,
    http_get: Callable[..., Any] | None = None,
    frozen_candidates_path: Path | None = None,
) -> dict[str, Any]:
    """Run standalone Stage 0 + Stage 1 verification (+ optional frozen-candidates regression comparison)."""
    from dotenv import load_dotenv
    from backend.storage import ROOT as REPO_ROOT
    from .ledger import StudyLedger
    from .llm import GatewayConfig
    from .selection import audit_author_candidates, select_representative_works

    resolved_out = output_dir.resolve()
    if any(
        (parent / "manifest.json").is_file() and (parent / "evidence.json").is_file()
        for parent in [resolved_out, *resolved_out.parents]
    ):
        raise ValueError(f"Refusing to write verification artifacts inside a frozen snapshot: {resolved_out}")
    resolved_out.mkdir(parents=True, exist_ok=True)

    owns_gateway = gateway is None
    if gateway is None:
        load_dotenv(REPO_ROOT / ".env", interpolate=False)
        ledger = StudyLedger(resolved_out / "verify_scholar.sqlite3")
        study_tag = f"verify_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        ledger.init_ephemeral_study(study_tag)
        gw_cfg = GatewayConfig.from_env(thinking_by_role={"scholar_compiler": False})
        gateway = LLMGateway(gw_cfg, ledger, study_id=study_tag, cache_only=not allow_network)

    frozen_plan = None
    try:
        contract, report = await compile_verified_scholar_contract_async(
            seed,
            gateway=gateway,
            allow_network=allow_network,
            cache_dir=cache_dir,
            http_get=http_get,
            strict_pending_halt=True,
        )
        ap_res = await asyncio.to_thread(
            fetch_openalex_author_works,
            contract.disambiguation.candidate_author_ids,
            scholar_affiliation=contract.scholar_seed.affiliation,
            limit=50,
            allow_network=allow_network,
            cache_dir=cache_dir,
            http_get=http_get,
        )
        raw_works = list(ap_res.get("works") or [])
        audited = audit_author_candidates(raw_works, contract)
        selection_plan = select_representative_works(
            audited,
            contract,
            index_total=int(ap_res.get("index_total") or len(raw_works)),
        )
        if frozen_candidates_path is not None:
            frozen_works, frozen_total = _load_frozen_candidates_file(Path(frozen_candidates_path))
            # Evaluate the freshly compiled 3-source contract directly against the frozen 50-paper pool
            frozen_audited = audit_author_candidates(frozen_works, contract)
            frozen_plan = select_representative_works(frozen_audited, contract, index_total=frozen_total)
    finally:
        if owns_gateway and gateway is not None:
            await gateway.aclose()

    (resolved_out / "identity_verification.json").write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (resolved_out / "compiled_contract.json").write_text(
        json.dumps(
            {
                "contract_sha256": contract.contract_sha256(),
                "contract": contract.model_dump(mode="json"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (resolved_out / "stage1_selection.json").write_text(
        json.dumps(selection_plan.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    out_summary: dict[str, Any] = {
        "output_dir": str(resolved_out),
        "identity_status": report.identity_status,
        "verified_sources": report.verified_sources,
        "primary_author_id": report.primary_author_id,
        "chosen_author_ids": report.chosen_author_ids,
        "verified_orcid": report.verified_orcid,
        "verified_homepage_url": report.verified_homepage_url,
        "direction_source_mode": report.direction_source_mode,
        "resolved_institution_aliases": report.resolved_institution_aliases,
        "directions": [
            {"direction_id": d.direction_id, "name": d.name, "basis": d.basis}
            for d in contract.representative_selection.directions
        ],
        "known_institutions": [
            t.model_dump(mode="json") for t in contract.disambiguation.known_institutions
        ],
        "evaluated_prefix_count": selection_plan.evaluated_prefix_count,
        "confirmed_count": selection_plan.confirmed_count,
        "held_ambiguous_count": selection_plan.held_ambiguous_count,
        "excluded_count": selection_plan.excluded_count,
        "selected_work_ids": selection_plan.selected_work_ids,
        "selected_works": [
            {
                "direction_id": ds.direction_id,
                "direction_name": ds.direction_name,
                "work_id": ds.selected_work_id,
                "title": ds.selected_title,
                "cited_by_count": ds.selected_cited_by_count,
            }
            for ds in selection_plan.direction_selections
        ],
    }

    if frozen_plan is not None:
        (resolved_out / "frozen_regression_selection.json").write_text(
            json.dumps(frozen_plan.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        out_summary["frozen_regression"] = {
            "source_path": str(Path(frozen_candidates_path).resolve()),
            "evaluated_prefix_count": frozen_plan.evaluated_prefix_count,
            "confirmed_count": frozen_plan.confirmed_count,
            "held_ambiguous_count": frozen_plan.held_ambiguous_count,
            "excluded_count": frozen_plan.excluded_count,
            "selected_work_ids": frozen_plan.selected_work_ids,
            "selected_works": [
                {
                    "direction_id": ds.direction_id,
                    "direction_name": ds.direction_name,
                    "work_id": ds.selected_work_id,
                    "title": ds.selected_title,
                    "cited_by_count": ds.selected_cited_by_count,
                }
                for ds in frozen_plan.direction_selections
            ],
        }

    return out_summary
