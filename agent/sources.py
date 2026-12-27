"""Study input loader and thin backend (`ScholarTools`) adapter (`agent/sources.py`).

Responsibilities:
1. Load & validate `a study configuration` (or custom scholar config) + `config/scholar.json`
   into `StudyInputContract` without modifying input files.
2. Wrap `backend.tools.scholar.ScholarTools` cleanly while enforcing strict `(citing_id, target_id)`
   parameter order on `get_citation_contexts`.
3. Map raw OpenAlex/shared paper rows to `Work` records using canonical DOI normalization.
"""
from __future__ import annotations

from .defaults import DEFAULT_STUDY_CONFIG_PATH

import json
from pathlib import Path
import re
from typing import Any, Callable, Literal, Sequence

from pydantic import Field

from backend.share import SHARED as DEFAULT_SHARED_DIR
from backend.storage import CACHE, ROOT as REPO_ROOT
from backend.tools.scholar import ScholarTools

from .contracts import (
    BackendScholarSeedConfig,
    BudgetConfig,
    CitationSamplingConfig,
    ModelGatewayConfig,
    StrictModel,
    StudyConfigFile,
    StudyInputContract,
    Work,
)
from .http_clients import (
    fetch_openalex_author_works,
    fetch_openalex_citing_works,
    normalize_doi,
)
from .llm import LLMGateway

WORK_ID_RE = re.compile(r"^W[0-9]+$")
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
    """Compile minimal scholar identity clues + 3-source evidence into a validated `StudyInputContract`."""
    from .scholar_identity import compile_verified_scholar_contract_async

    contract, _report = await compile_verified_scholar_contract_async(
        seed,
        gateway=gateway,
        default_model_config=default_model_config,
        default_budget_config=default_budget_config,
        default_sampling_config=default_sampling_config,
        allow_network=allow_network,
        cache_dir=cache_dir,
        http_get=http_get,
        strict_pending_halt=True,
    )
    return contract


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
    """Thin adapter around upstream `ScholarTools` with strict parameter-order checks."""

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
        self._prefer_live_author_works = mode in {"online", "live"}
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
        if len(aids) == 1 and not self._prefer_live_author_works:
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
