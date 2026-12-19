"""Study input loader and thin Layer A (`ScholarTools`) adapter (`agent/sources.py`).

Responsibilities:
1. Load & validate `agent/config/sjtu.json` (or custom scholar config) + `config/scholar.json`
   into `StudyInputContract` without modifying Layer A files.
2. Wrap `backend.tools.scholar.ScholarTools` cleanly while enforcing strict `(citing_id, target_id)`
   parameter order on `get_citation_contexts`.
3. Map raw OpenAlex/shared paper rows to `Work` records using canonical DOI normalization.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field

from backend.share import SHARED as DEFAULT_SHARED_DIR
from backend.storage import CACHE, ROOT as REPO_ROOT
from backend.tools.scholar import ScholarTools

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
    StudyConfigFile,
    StudyInputContract,
    Work,
)
from .http_clients import (
    fetch_openalex_author_works,
    fetch_openalex_citing_works,
    fetch_openalex_scholar_candidates_and_works,
    normalize_doi,
)
from .llm import LLMGateway
from .prompts import SCHOLAR_COMPILER_SYSTEM_PROMPT

WORK_ID_RE = re.compile(r"^W[0-9]+$")
DEFAULT_STUDY_CONFIG_PATH = REPO_ROOT / "agent" / "config" / "sjtu.json"
DEFAULT_SCHOLAR_CONFIG_PATH = REPO_ROOT / "config" / "scholar.json"


class ParameterOrderError(ValueError):
    """Raised when `citing_work_id` and `target_work_id` appear swapped or invalid."""


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_study_input(
    study_config_path: Path | str = DEFAULT_STUDY_CONFIG_PATH,
    scholar_config_path: Path | str | None = None,
    *,
    overrides: dict[str, Any] | None = None,
) -> StudyInputContract:
    """Load and validate `config/scholar.json` + study config into a reproducible `StudyInputContract`."""
    study_path = Path(study_config_path)
    raw_study = _read_json(study_path)
    if overrides:
        raw_study = {**raw_study, **overrides}
    study_cfg = StudyConfigFile.model_validate(raw_study)

    if scholar_config_path is not None:
        resolved_scholar_path = Path(scholar_config_path)
    else:
        cand = Path(study_cfg.scholar_config_path)
        resolved_scholar_path = cand if cand.is_absolute() else (REPO_ROOT / cand)

    scholar_seed = BackendScholarSeedConfig.model_validate(_read_json(resolved_scholar_path))
    return StudyInputContract(
        schema_version=1,
        study_label=study_cfg.study_label,
        scholar_seed=scholar_seed,
        disambiguation=study_cfg.disambiguation,
        scope=study_cfg.scope,
        representative_selection=study_cfg.representative_selection,
        citation_sampling=study_cfg.citation_sampling,
        notable_scholar_policy=study_cfg.notable_scholar_policy,
        budget=study_cfg.budget,
        model=study_cfg.model,
    )


class ZeroConfigScholarSeed(StrictModel):
    """Minimal identity clues required for 1-shot LLM compilation into `StudyInputContract`."""

    preset_kind: Literal["zero_config_scholar_seed"] = "zero_config_scholar_seed"
    study_label: str | None = None
    name: str = Field(min_length=1)
    english_name: str | None = None
    affiliation: str = Field(min_length=1)
    official_homepage: str = "https://openalex.org"
    orcid: str | None = None
    candidate_author_id: str | None = None
    research_field_hint: str | None = None


class _LLMCompiledTenure(BaseModel):
    model_config = ConfigDict(extra="ignore")

    institution: str
    aliases: list[str]
    year_from: int | None
    year_to: int | None


class _LLMCompiledDirection(BaseModel):
    model_config = ConfigDict(extra="ignore")

    direction_id: str
    name: str
    description: str
    basis: str
    keywords: list[str]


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
    directions: list[_LLMCompiledDirection]
    confirmed_work_assignments: list[_LLMCompiledWorkAssignment]


def is_zero_config_preset_file(path: Path | str) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    try:
        obj = _read_json(p)
        return isinstance(obj, dict) and obj.get("preset_kind") == "zero_config_scholar_seed"
    except Exception:
        return False


def load_zero_config_seed_from_file(path: Path | str) -> ZeroConfigScholarSeed:
    return ZeroConfigScholarSeed.model_validate(_read_json(Path(path)))


class _LLMAuthorMenuSelection(BaseModel):
    model_config = ConfigDict(extra="ignore")

    candidate_author_ids: list[str]
    rationale: str


async def compile_study_contract_with_llm_async(
    seed: ZeroConfigScholarSeed,
    *,
    gateway: LLMGateway,
    default_model_config: ModelGatewayConfig | None = None,
    default_budget_config: BudgetConfig | None = None,
    default_sampling_config: CitationSamplingConfig | None = None,
    allow_network: bool = True,
    cache_dir: Path = CACHE,
    http_get: Callable[..., Any] | None = None,
) -> StudyInputContract:
    """Compile minimal scholar identity clues + OpenAlex evidence into a validated `StudyInputContract`."""
    search_name = (seed.english_name or seed.name).strip()
    # Step A: Fetch wide candidate author menu (up to 20 profiles at target institution)
    menu_bundle = await asyncio.to_thread(
        fetch_openalex_scholar_candidates_and_works,
        search_name,
        affiliation_hint=seed.affiliation,
        orcid=seed.orcid,
        explicit_author_id=seed.candidate_author_id,
        max_authors=35,
        fetch_works_for_ids=[],
        allow_network=allow_network,
        cache_dir=cache_dir,
        http_get=http_get,
    )
    all_authors: list[dict[str, Any]] = list(menu_bundle.get("authors") or [])
    inst_ids: list[str] = list(menu_bundle.get("institution_ids") or [])
    if not all_authors:
        raise ValueError(
            f"No OpenAlex candidate author profiles found for {search_name!r} ({seed.affiliation!r}); check network or provide --author-id."
        )

    valid_all_aids = {str(a["author_id"]) for a in all_authors if a.get("author_id")}
    # Step B: When >3 homonym author profiles exist (common names), let LLM shortlist ALL matching split author IDs (up to 6) from the full menu (enriched with sample institution-anchored paper titles & raw departments)!
    if len(all_authors) > 3 and not seed.candidate_author_id:
        menu_lines = []
        for a in all_authors:
            sample_w = "; ".join(a.get("sample_inst_works") or [])
            sample_clause = f" | sample_inst_works={sample_w}" if sample_w else ""
            menu_lines.append(
                f"- {a['author_id']}: name={a.get('display_name')} | works={a.get('works_count')} | cited_by={a.get('cited_by_count')} "
                f"| topics={', '.join(a.get('topics') or [])} "
                f"| affiliations={'; '.join(af['institution'] for af in (a.get('affiliations') or [])[:5])}"
                + sample_clause
            )
        menu_res = await gateway.chat_structured(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an academic author disambiguation specialist. Given target scholar clues and candidate OpenAlex Author profiles (`A...`), "
                        "scan the ENTIRE candidate list from top to bottom (do NOT stop after the first match!) and select ALL `A...` profile IDs (up to 6) whose `sample_inst_works` or topics belong to this target scholar's field/lab "
                        "(OpenAlex frequently fragments a single Chinese/common-name scholar across 3–6 separate `A...` profiles at different citation ranks — include every matching fragment, while strictly excluding homonyms from unrelated schools/departments such as Medicine, Stomatology, Chemistry, Agriculture, Materials, or Mechanical Engineering)."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Target Scholar: {seed.name} ({seed.english_name or seed.name})\n"
                        f"Affiliation: {seed.affiliation}\n"
                        f"Homepage: {seed.official_homepage}\n"
                        + (f"Research Field Hint: {seed.research_field_hint}\n" if seed.research_field_hint else "")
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
    if not shortlisted_ids:
        shortlisted_ids = [str(a["author_id"]) for a in all_authors[:4]]

    authors_list = [a for a in all_authors if str(a["author_id"]) in set(shortlisted_ids)]
    works_by_author: dict[str, list[dict[str, Any]]] = {}
    for aid in shortlisted_ids:
        w_res = await asyncio.to_thread(
            fetch_openalex_author_works,
            aid,
            scholar_affiliation=seed.affiliation,
            institution_ids=inst_ids,
            limit=35,
            allow_network=allow_network,
            cache_dir=cache_dir,
            http_get=http_get,
        )
        works_by_author[aid] = list(w_res.get("works") or [])

    valid_author_ids = {str(a["author_id"]) for a in authors_list if a.get("author_id")}
    # Pre-filter obvious concurrent merged-bucket homonyms (non-seed institution, year > seed_min_year, 0 shared co-authors with seed-institution papers)
    # BEFORE prompting the LLM compiler so homonym topics (e.g. ZJU trajectory DB or Alibaba sentiment) never pollute synthesized research directions!
    seed_aff_low = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", seed.affiliation.lower())
    target_self_norms = {
        " ".join(re.findall(r"[a-z0-9\u4e00-\u9fff]+", n.lower()))
        for n in (seed.name, seed.english_name or "")
        if n and n.strip()
    }
    seed_anchor_years: list[int] = []
    seed_anchor_coauthors: set[str] = set()
    for wlist in works_by_author.values():
        for w in wlist:
            w_affs_compact = [
                re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(af).lower())
                for af in ((w.get("identity") or {}).get("affiliations") or [])
            ]
            if seed_aff_low and len(seed_aff_low) >= 4 and any(seed_aff_low in ca for ca in w_affs_compact):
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
        w_affs_compact = [
            re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(af).lower())
            for af in ((w.get("identity") or {}).get("affiliations") or [])
        ]
        if seed_aff_low and len(seed_aff_low) >= 4 and any(seed_aff_low in ca for ca in w_affs_compact):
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
    prompt_blocks: list[str] = []
    for a in authors_list:
        aid = str(a["author_id"])
        aff_summary = "; ".join(
            f"{af['institution']} ({af.get('year_from') or '?'}..{af.get('year_to') or '?'})"
            for af in (a.get("affiliations") or [])[:6]
        )
        w_lines: list[str] = []
        filtered_w = [w for w in (works_by_author.get(aid) or []) if _keep_for_compiler_prompt(w)]
        for w in filtered_w[:25]:
            wid = str(w["id"])
            valid_works_by_id.setdefault(wid, w)
            if aid not in work_to_aids.setdefault(wid, []):
                work_to_aids[wid].append(aid)
            co_str = ", ".join((w.get("authors") or [])[:6])
            w_affs = "; ".join(((w.get("identity") or {}).get("affiliations") or [])[:3])
            aff_tag = f" | paper_affil: {w_affs}" if w_affs else " | paper_affil: (missing)"
            w_lines.append(
                f"  * {wid} ({w.get('year')}, cited={w.get('cited_by_count')}): {w.get('title')} [authors: {co_str}{aff_tag}]"
            )
        prompt_blocks.append(
            f"Candidate Author {aid}: name={a.get('display_name')} | works={a.get('works_count')} | cited_by={a.get('cited_by_count')}\n"
            f"  Affiliations: {aff_summary or 'none listed'}\n"
            f"  Topics: {', '.join(a.get('topics') or [])}\n"
            f"  Top Publications (IMPORTANT: exclude any homonym contamination papers from unrelated fields or unrelated institutions!):\n"
            + ("\n".join(w_lines) if w_lines else "  (none)")
        )

    res = await gateway.chat_structured(
        messages=[
            {"role": "system", "content": SCHOLAR_COMPILER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Target Scholar Clues:\n"
                    f"- Primary Name: {seed.name}\n"
                    f"- English Name: {seed.english_name or seed.name}\n"
                    f"- Current Affiliation: {seed.affiliation}\n"
                    f"- Homepage: {seed.official_homepage}\n"
                    + (f"- ORCID: {seed.orcid}\n" if seed.orcid else "")
                    + (f"- Explicit Author ID Hint: {seed.candidate_author_id}\n" if seed.candidate_author_id else "")
                    + (f"- Research Field Hint: {seed.research_field_hint}\n" if seed.research_field_hint else "")
                    + "\nOpenAlex Candidate Profiles & Top Publications:\n\n"
                    + "\n\n".join(prompt_blocks)
                ),
            },
        ],
        response_model=_LLMCompiledScholarPlan,
        role="scholar_compiler",
        edge_id="compiler:scholar",
        step_id="compile_scholar_contract",
        max_tokens=3584,
    )
    if not res.ok or res.parsed is None:
        raise RuntimeError(f"LLM scholar compiler failed to produce structured contract: {res.error}")

    plan = res.parsed
    # Deterministic Verification 1: Author IDs MUST exist in retrieved OpenAlex candidate profiles!
    verified_aids = [aid.strip() for aid in plan.chosen_author_ids if aid.strip() in valid_author_ids]
    prim_aid = plan.primary_author_id.strip()
    if prim_aid in valid_author_ids and prim_aid not in verified_aids:
        verified_aids.insert(0, prim_aid)
    if not verified_aids:
        if seed.candidate_author_id and seed.candidate_author_id in valid_author_ids:
            verified_aids = [seed.candidate_author_id]
        else:
            verified_aids = [authors_list[0]["author_id"]]
    prim_aid = verified_aids[0]

    # Deterministic Verification 2: Unique snake_case directions (strictly <= 3) & real `W...` work IDs!
    directions_out: list[DirectionDefinition] = []
    seen_dids: set[str] = set()
    for idx, d in enumerate(plan.directions[:3]):
        raw_did = re.sub(r"[^a-z0-9_]+", "_", d.direction_id.strip().lower()).strip("_") or f"direction_{idx + 1}"
        if raw_did in seen_dids:
            raw_did = f"{raw_did}_{idx + 1}"
        seen_dids.add(raw_did)
        kws = [k.strip().lower() for k in d.keywords if k and k.strip()][:10]
        directions_out.append(
            DirectionDefinition(
                direction_id=raw_did,
                name=d.name.strip() or raw_did,
                description=d.description.strip() or d.name.strip() or raw_did,
                basis=d.basis.strip() or f"{seed.affiliation} {seed.name} OpenAlex 高被引论文集自动归纳",
                keywords=kws,
                priority=len(plan.directions) - idx,
            )
        )
    if not directions_out:
        directions_out.append(
            DirectionDefinition(
                direction_id="core_research",
                name="核心研究方向",
                description=f"{seed.name} 核心代表性学术研究方向",
                basis="OpenAlex 论文集自动归纳",
                keywords=[],
                priority=1,
            )
        )
    valid_dids = {d.direction_id for d in directions_out}
    # Map raw LLM direction_id to normalized direction_id
    raw_to_norm_did: dict[str, str] = {}
    for d_orig, d_norm in zip(plan.directions[: len(directions_out)], directions_out):
        raw_to_norm_did[d_orig.direction_id.strip()] = d_norm.direction_id
        raw_to_norm_did[d_norm.direction_id] = d_norm.direction_id

    allowed_work_pool = set(valid_works_by_id.keys())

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

    # Ensure English name alignment required by `StudyInputContract`
    chosen_prof = next((a for a in authors_list if a["author_id"] == prim_aid), authors_list[0])
    eng_primary = (seed.english_name or str(chosen_prof.get("display_name") or seed.name)).strip()
    eng_names = list(
        dict.fromkeys(
            n.strip()
            for n in [eng_primary, *plan.english_names, str(chosen_prof.get("display_name") or "")]
            if n and n.strip()
        )
    )

    tenures: list[InstitutionTenure] = []
    for t in plan.known_institutions[:8]:
        inst_name = t.institution.strip()
        if not inst_name:
            continue
        yf = t.year_from if (t.year_from and 1950 <= t.year_from <= 2100) else None
        yt = t.year_to if (t.year_to and 1950 <= t.year_to <= 2100) else None
        if yf is not None and yt is not None and yf > yt:
            yf, yt = yt, yf
        tenures.append(
            InstitutionTenure(
                institution=inst_name,
                aliases=[a.strip() for a in t.aliases if a and a.strip()][:6],
                year_from=yf,
                year_to=yt,
            )
        )
    if not any(seed.affiliation.lower() in t.institution.lower() for t in tenures):
        tenures.insert(0, InstitutionTenure(institution=seed.affiliation, aliases=[]))

    now_utc = datetime.now(timezone.utc)
    min_yr = min(confirmed_years) if confirmed_years else 2005
    max_yr = max(now_utc.year, max(confirmed_years) if confirmed_years else now_utc.year)
    slug = re.sub(r"[^a-z0-9]+", "_", eng_primary.lower()).strip("_") or "scholar"
    label = seed.study_label or f"compiled_{slug}_{now_utc.strftime('%Y')}"

    base_sjtu = _read_json(DEFAULT_STUDY_CONFIG_PATH) if DEFAULT_STUDY_CONFIG_PATH.is_file() else {}
    notable_cfg = NotableScholarPolicyConfig.model_validate(
        base_sjtu.get("notable_scholar_policy")
        or {"recognized_honors": ["Turing Award", "Nobel Prize", "ACM Fellow", "IEEE Fellow", "ACL Fellow", "ISCA Fellow", "AAAI Fellow", "中国科学院院士", "中国工程院院士"]}
    )
    model_cfg = default_model_config or ModelGatewayConfig.model_validate(
        base_sjtu.get("model") or {"model_name": gateway.config.text.model_name}
    )
    budget_cfg = default_budget_config or BudgetConfig.model_validate(base_sjtu.get("budget") or {})
    sampling_cfg = default_sampling_config or CitationSamplingConfig.model_validate(
        {**(base_sjtu.get("citation_sampling") or {}), "dev_contact_identifiers": []}
    )

    scholar_seed = BackendScholarSeedConfig(
        name=seed.name.strip(),
        english_name=eng_primary,
        affiliation=seed.affiliation.strip(),
        profile=seed.official_homepage.strip() or f"https://openalex.org/{prim_aid}",
        candidate_author_id=prim_aid,
        identity_status="llm_compiled_and_id_verified",
        compiled_by_llm=True,
        compiled_work_directions=verified_work_dirs,
    )

    draft_contract = StudyInputContract(
        schema_version=1,
        study_label=label,
        scholar_seed=scholar_seed,
        disambiguation=DisambiguationConfig(
            primary_name=seed.name.strip(),
            english_names=eng_names,
            candidate_author_ids=verified_aids,
            official_homepage=seed.official_homepage.strip() or f"https://openalex.org/{prim_aid}",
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

    # Deterministic Verification 3: Prune any merged-bucket homonym works & uncorroborated external institutions via co-author/tenure graph consistency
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
    if cleaned_work_dirs:
        corroborated_inst_names = {
            graph_verdicts[wid][1]
            for wid in cleaned_work_dirs
            if graph_verdicts.get(wid, (False, None, [], ""))[1]
        }
        cleaned_tenures = [
            t
            for t in tenures
            if seed.affiliation.lower() in t.institution.lower() or t.institution in corroborated_inst_names
        ] or tenures[:1]
        cleaned_years = [
            int((valid_works_by_id.get(wid) or {}).get("year"))
            for wid in cleaned_work_dirs
            if isinstance((valid_works_by_id.get(wid) or {}).get("year"), int)
        ]
        c_min_yr = min(cleaned_years) if cleaned_years else min_yr
        cleaned_seed = BackendScholarSeedConfig(
            name=seed.name.strip(),
            english_name=eng_primary,
            affiliation=seed.affiliation.strip(),
            profile=seed.official_homepage.strip() or f"https://openalex.org/{prim_aid}",
            candidate_author_id=prim_aid,
            identity_status="llm_compiled_and_graph_verified",
            compiled_by_llm=True,
            compiled_work_directions=cleaned_work_dirs,
        )
        return draft_contract.model_copy(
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

    return draft_contract


def paper_dict_to_work(
    row: dict[str, Any],
    role: Literal["target", "citing", "candidate"] = "citing",
) -> Work:
    """Convert an OpenAlex / `ScholarTools` paper dict into a validated `Work`."""
    wid = str(row["id"])
    source_ids: dict[str, str] = {"openalex": wid}
    norm_doi = normalize_doi(row.get("doi"))
    if norm_doi:
        source_ids["doi"] = norm_doi
    if row.get("source"):
        source_ids["source_url"] = str(row["source"])
    raw_arxiv = str(row.get("arxiv_id") or "").strip()
    if raw_arxiv:
        source_ids["arxiv"] = raw_arxiv
    return Work(
        work_id=wid,
        source_ids=source_ids,
        title=str(row.get("title") or wid),
        authors=list(row.get("authors") or []),
        year=row.get("year"),
        role=role,
    )


class ScholarMaterialAdapter:
    """Thin adapter around upstream Layer A `ScholarTools` with strict parameter-order checks."""

    def __init__(
        self,
        *,
        mode: Literal["auto", "offline", "shared", "online", "live"] = "offline",
        shared_dir: Path | str = DEFAULT_SHARED_DIR,
        pdf_limit: int = 0,
        tools: ScholarTools | None = None,
        scholar_affiliation: str = "",
        candidate_author_ids: Sequence[str] | None = None,
        cache_dir: Path | str = CACHE,
        http_get: Callable[..., Any] | None = None,
    ) -> None:
        self.shared_dir = Path(shared_dir)
        self.cache_dir = Path(cache_dir)
        self.scholar_affiliation = scholar_affiliation
        self.candidate_author_ids = list(candidate_author_ids or [])
        self._http_get = http_get
        eff_mode: Literal["offline", "auto", "online"] = (
            "offline"
            if mode in {"offline", "shared"}
            else ("online" if mode in {"online", "live"} else "auto")
        )
        self._allow_network = eff_mode != "offline"
        self.tools = tools or ScholarTools(mode=eff_mode, shared=self.shared_dir, pdf_limit=pdf_limit)
        self._known_targets: set[str] = set()
        self._custom_author_active = False
        self._recorded_upstream_sources: list[str] = []

    def _record_upstream(self, tag: str) -> None:
        if tag and tag not in self._recorded_upstream_sources:
            self._recorded_upstream_sources.append(tag)

    def get_recorded_upstream_run_ids(self) -> list[str]:
        if self._recorded_upstream_sources:
            return list(self._recorded_upstream_sources)
        meta = self.load_shared_metadata()
        if meta.get("run_id"):
            return [str(meta["run_id"])]
        return ["shared_bundle"]

    def get_seed_metadata(self, target_work_id: str) -> dict[str, Any]:
        """Return merged target seed metadata (e.g. `arxiv_id`, `alternate_years`) from session or shared snapshot."""
        recent = getattr(self.tools, "recent", {}) or {}
        if target_work_id in recent and isinstance(recent[target_work_id], dict):
            seed = recent[target_work_id].get("seed")
            if isinstance(seed, dict):
                return dict(seed)
        shared_file = self.shared_dir / f"{target_work_id}.json"
        if shared_file.is_file():
            try:
                bundle = _read_json(shared_file)
                if isinstance(bundle.get("seed"), dict):
                    return dict(bundle["seed"])
            except Exception:
                pass
        return {}

    def get_author_papers(self, author_id: str, limit: int = 50) -> dict[str, Any]:
        import hashlib as _hashlib

        aids = list(dict.fromkeys([author_id, *self.candidate_author_ids]))
        if len(aids) == 1:
            res = self.tools.get_author_papers(author_id, limit=limit)
            if res.get("status") != "unsupported_author":
                src = str(res.get("source") or "shared")
                cand_path = self.shared_dir / "candidates.json"
                if src == "shared" and cand_path.is_file():
                    h = _hashlib.sha256(cand_path.read_bytes()).hexdigest()[:12]
                    self._record_upstream(f"shared:candidates.json:sha256={h}")
                else:
                    self._record_upstream(f"{src}:author_papers:{author_id}:limit={limit}")
                return res
        self._custom_author_active = True
        res = fetch_openalex_author_works(
            aids,
            scholar_affiliation=self.scholar_affiliation,
            limit=limit,
            allow_network=self._allow_network,
            cache_dir=self.cache_dir,
            http_get=self._http_get,
        )
        self._record_upstream(f"openalex_author_works:{'+'.join(aids)}:limit={limit}")
        return res

    def get_citations(self, target_work_id: str, limit: int = 100) -> dict[str, Any]:
        import hashlib as _hashlib

        if not WORK_ID_RE.match(target_work_id):
            raise ParameterOrderError(f"Invalid target_work_id: {target_work_id!r}")
        self._known_targets.add(target_work_id)
        if self._custom_author_active:
            res = fetch_openalex_citing_works(
                target_work_id,
                limit=limit,
                allow_network=self._allow_network,
                cache_dir=self.cache_dir,
                http_get=self._http_get,
            )
            self._record_upstream(f"openalex_citations:{target_work_id}:limit={limit}")
        else:
            res = self.tools.get_citations(target_work_id, limit=limit)
            if res.get("status") in {"unavailable", "missing"} and self._allow_network:
                alt = fetch_openalex_citing_works(
                    target_work_id,
                    limit=limit,
                    allow_network=True,
                    cache_dir=self.cache_dir,
                    http_get=self._http_get,
                )
                if alt.get("citing"):
                    res = alt
                    self._record_upstream(f"openalex_citations:{target_work_id}:limit={limit}")
            else:
                src = str(res.get("source") or "shared")
                recent_b = (getattr(self.tools, "recent", {}) or {}).get(target_work_id)
                ret_at = str((recent_b or {}).get("retrieved_at") or "").strip() if isinstance(recent_b, dict) else ""
                shared_file_tmp = self.shared_dir / f"{target_work_id}.json"
                if src == "shared" and shared_file_tmp.is_file():
                    h = _hashlib.sha256(shared_file_tmp.read_bytes()).hexdigest()[:12]
                    self._record_upstream(f"shared:{target_work_id}.json:sha256={h}")
                elif ret_at:
                    self._record_upstream(f"{src}_citations:{target_work_id}:retrieved_at={ret_at}")
                else:
                    self._record_upstream(f"{src}_citations:{target_work_id}:limit={limit}")
        # Preserve any shared S2 contexts/intents/alternate URLs when online recall lacked S2 hints
        shared_file = self.shared_dir / f"{target_work_id}.json"
        if shared_file.is_file() and isinstance(res.get("citing"), list):
            try:
                shared_bundle = _read_json(shared_file)
                shared_by_id = {
                    str(r["id"]): r for r in (shared_bundle.get("citing") or []) if isinstance(r, dict) and r.get("id")
                }
                for row in res["citing"]:
                    if not isinstance(row, dict):
                        continue
                    s_row = shared_by_id.get(str(row.get("id") or ""))
                    if not s_row:
                        continue
                    for k in ("s2_contexts", "s2_intents", "s2_is_influential", "alternate_pdf_urls", "arxiv_id"):
                        if not row.get(k) and s_row.get(k):
                            row[k] = s_row[k]
            except Exception:
                pass
        return res

    def load_shared_snippets_by_citing(self, target_work_id: str) -> dict[str, list[str]]:
        """Load pre-extracted shared bundle context snippets for a target work when available locally."""
        shared_file = self.shared_dir / f"{target_work_id}.json"
        if not shared_file.is_file():
            return {}
        try:
            bundle = _read_json(shared_file)
            out: dict[str, list[str]] = {}
            for ctx in bundle.get("contexts") or []:
                if not isinstance(ctx, dict):
                    continue
                cid = str(ctx.get("citing_id") or "").strip()
                snip = str(ctx.get("snippet") or "").strip()
                if cid and snip:
                    out.setdefault(cid, []).append(snip)
            return out
        except Exception:
            return {}

    def get_citation_contexts(self, citing_work_id: str, target_work_id: str) -> dict[str, Any]:
        """Enforce strict `(citing_work_id, target_work_id)` order (never swapped!)."""
        if not WORK_ID_RE.match(citing_work_id) or not WORK_ID_RE.match(target_work_id):
            raise ParameterOrderError(
                f"Expected OpenAlex work IDs (citing, target), got ({citing_work_id!r}, {target_work_id!r})"
            )
        if citing_work_id == target_work_id:
            raise ParameterOrderError(f"citing_work_id == target_work_id ({citing_work_id!r})")
        if citing_work_id in self._known_targets and target_work_id not in self._known_targets:
            raise ParameterOrderError(
                f"Suspected swapped arguments to get_citation_contexts(citing={citing_work_id}, target={target_work_id})"
            )
        return self.tools.get_citation_contexts(citing_work_id, target_work_id)

    def get_fulltext(self, work_id: str) -> dict[str, Any]:
        return self.tools.get_fulltext(work_id)

    def load_shared_metadata(self) -> dict[str, Any]:
        meta_path = self.shared_dir / "metadata.json"
        if meta_path.is_file():
            return _read_json(meta_path)
        return {}
