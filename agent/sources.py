"""Study input loader and thin Layer A (`ScholarTools`) adapter (`agent/sources.py`).

Responsibilities:
1. Load & validate `agent/config/sjtu.json` (or custom scholar config) + `config/scholar.json`
   into `StudyInputContract` without modifying Layer A files.
2. Wrap `backend.tools.scholar.ScholarTools` cleanly while enforcing strict `(citing_id, target_id)`
   parameter order on `get_citation_contexts`.
3. Map raw OpenAlex/shared paper rows to `Work` records using canonical DOI normalization.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Literal

from backend.share import SHARED as DEFAULT_SHARED_DIR
from backend.storage import ROOT as REPO_ROOT
from backend.tools.scholar import ScholarTools

from .contracts import (
    BackendScholarSeedConfig,
    StudyConfigFile,
    StudyInputContract,
    Work,
)
from .http_clients import normalize_doi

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
    ) -> None:
        self.shared_dir = Path(shared_dir)
        eff_mode: Literal["offline", "auto", "online"] = (
            "offline"
            if mode in {"offline", "shared"}
            else ("online" if mode in {"online", "live"} else "auto")
        )
        self.tools = tools or ScholarTools(mode=eff_mode, shared=self.shared_dir, pdf_limit=pdf_limit)
        self._known_targets: set[str] = set()

    def get_author_papers(self, author_id: str, limit: int = 50) -> dict[str, Any]:
        return self.tools.get_author_papers(author_id, limit=limit)

    def get_citations(self, target_work_id: str, limit: int = 100) -> dict[str, Any]:
        if not WORK_ID_RE.match(target_work_id):
            raise ParameterOrderError(f"Invalid target_work_id: {target_work_id!r}")
        self._known_targets.add(target_work_id)
        return self.tools.get_citations(target_work_id, limit=limit)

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
