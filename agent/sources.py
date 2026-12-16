"""Input contract loader and offline `ScholarTools` material adapter (`agent/sources`).

Responsibilities:
1. Load and validate `config/scholar.json` + study scope (`agent/config/sjtu.json`) into
   `StudyInputContract` without mutating A's files.
2. Wrap A's `ScholarTools` in canonical call order:
   - `get_author_papers(author_id, limit)`
   - `get_citations(target_id, limit)`
   - `get_citation_contexts(citing_id, target_id)`  <-- strict `(citing_id, target_id)` order!
   - `get_fulltext(citing_id)`
3. Deduplicate prefix expansions (`limit=5` -> `limit=20` yields 20 unique items and 15 new IDs,
   never 5 + 20 = 25).
4. Preserve all upstream statuses (`ok`, `partial`, `missing`, `unavailable`, `unsupported_author`,
   `not_cached`), `warning`, `error`, `excerpt_only`, and A's `excluded` markers.
5. Map upstream records into `DocumentSnapshot`, keeping URL cache keys strictly separate from
   PDF `content_sha256` and never fabricating fulltext pages from `excerpt_only` snippets.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from backend.share import SHARED as DEFAULT_SHARED_DIR
from backend.storage import ROOT as REPO_ROOT
from backend.tools.pdf import public_url
from backend.tools.scholar import ScholarTools

from .publication import PublicationPolicy, PublicationResult, evaluate
from .reading import (
    NORMALIZER_VERSION,
    ParsedDocumentIndex,
    index_raw_pages,
    load_pdf_into_snapshot_and_index,
)
from .schemas import (
    AccessRecord,
    BackendScholarSeedConfig,
    CitationEdge,
    Claim,
    DocumentIdentityRecord,
    DocumentSnapshot,
    Evidence,
    EvidenceLocator,
    ExcludedMarker,
    ParseRecord,
    SharedExcerptHint,
    StrictModel,
    StudyConfigFile,
    StudyInputContract,
    Work,
)

WORK_ID_RE = re.compile(r"^W[0-9]+$")
DEFAULT_STUDY_CONFIG_PATH = REPO_ROOT / "agent" / "config" / "sjtu.json"
DEFAULT_SCHOLAR_CONFIG_PATH = REPO_ROOT / "config" / "scholar.json"
BASELINE_SHARED_REVISION = "c4584dcc634933085985b97d47700c2e1334bdad"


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
    """Convert `config/scholar.json` and study scope config into a validated `StudyInputContract`."""
    study_path = Path(study_config_path)
    raw_study = _read_json(study_path)
    if overrides:
        raw_study = {**raw_study, **overrides}
    study_cfg = StudyConfigFile.model_validate(raw_study)

    if scholar_config_path is not None:
        resolved_scholar_path = Path(scholar_config_path)
    else:
        candidate = Path(study_cfg.scholar_config_path)
        resolved_scholar_path = (
            candidate if candidate.is_absolute() else (REPO_ROOT / candidate)
        )

    scholar_seed = BackendScholarSeedConfig.model_validate(
        _read_json(resolved_scholar_path)
    )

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


# ---------------------------------------------------------------------------
# Observation Models
# ---------------------------------------------------------------------------


class AuthorPapersObservation(StrictModel):
    author_id: str
    requested_limit: int
    status: str
    source: str | None = None
    index_total: int | None = None
    warning: str | None = None
    error: str | None = None
    returned_works: list[dict[str, Any]] = Field(default_factory=list)
    new_work_ids: list[str] = Field(default_factory=list)
    cumulative_work_ids: list[str] = Field(default_factory=list)
    cumulative_unique_count: int = 0


class CitationsObservation(StrictModel):
    target_work_id: str
    requested_limit: int
    status: str
    source: str | None = None
    index_total: int | None = None
    warning: str | None = None
    error: str | None = None
    returned_citing: list[dict[str, Any]] = Field(default_factory=list)
    new_citing_ids: list[str] = Field(default_factory=list)
    cumulative_citing_ids: list[str] = Field(default_factory=list)
    cumulative_unique_count: int = 0


class CitationContextsObservation(StrictModel):
    citing_work_id: str
    target_work_id: str
    status: str
    checked_url: str | None = None
    excerpts: list[SharedExcerptHint] = Field(default_factory=list)
    all_excerpt_only: bool = True
    suspected_parameter_swap: bool = False


class FulltextObservation(StrictModel):
    work_id: str
    status: str
    url: str | None = None
    local_path: str | None = None
    url_cache_key: str | None = None
    content_sha256: str | None = None
    error: str | None = None


class ObservationRequest(StrictModel):
    author_id: str | None = None
    author_limit: int = Field(default=50, ge=1, le=100)
    target_work_ids: list[str] = Field(default_factory=list)
    citation_limit: int = Field(default=25, ge=1, le=100)
    fetch_contexts: bool = True
    attempt_fulltext: bool = True
    hydrate_cached_pdfs: bool = False


class ObservationBatch(StrictModel):
    author_observation: AuthorPapersObservation | None = None
    citation_observations: dict[str, CitationsObservation] = Field(
        default_factory=dict
    )
    context_observations: dict[str, CitationContextsObservation] = Field(
        default_factory=dict
    )
    fulltext_observations: dict[str, FulltextObservation] = Field(
        default_factory=dict
    )
    works: dict[str, Work] = Field(default_factory=dict)
    edges: list[CitationEdge] = Field(default_factory=list)
    snapshots: dict[str, DocumentSnapshot] = Field(default_factory=dict)
    document_indices: dict[str, ParsedDocumentIndex] = Field(
        default_factory=dict
    )
    shared_excerpt_evidence: list[Evidence] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers for `DocumentSnapshot` mapping
# ---------------------------------------------------------------------------


def _normalize_doi(raw_doi: str | None) -> str | None:
    if not raw_doi:
        return None
    cleaned = raw_doi.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    return cleaned.lower() or None


def _paper_dict_to_work(
    row: dict[str, Any],
    role: Literal["target", "citing", "candidate"],
) -> Work:
    source_ids: dict[str, str] = {"openalex": row["id"]}
    norm_doi = _normalize_doi(row.get("doi"))
    if norm_doi:
        source_ids["doi"] = norm_doi
    if row.get("source"):
        source_ids["source_url"] = str(row["source"])
    return Work(
        work_id=row["id"],
        source_ids=source_ids,
        title=row["title"],
        authors=list(row.get("authors") or []),
        year=row.get("year"),
        role=role,
    )


def _year_bounds(year: int | None) -> tuple[str | None, str | None, Literal["year_bound", "unknown"]]:
    if isinstance(year, int) and 1800 <= year <= 2200:
        return f"{year:04d}-01-01", f"{year:04d}-12-31", "year_bound"
    return None, None, "unknown"


def _map_upstream_access_status(
    citing_row: dict[str, Any],
    fulltext_obs: FulltextObservation | None,
    has_excerpts: bool,
) -> AccessRecord:
    upstream_status = citing_row.get("status")
    checked_url = citing_row.get("checked_url")
    raw_pdf_url = citing_row.get("pdf_url")

    if fulltext_obs and fulltext_obs.status == "ok" and fulltext_obs.local_path:
        return AccessRecord(
            status="ok",
            source_url=raw_pdf_url,
            checked_url=checked_url or fulltext_obs.url,
            local_path=fulltext_obs.local_path,
        )

    if upstream_status in {
        "no_link",
        "unsupported_source",
        "outside_budget",
        "download_failed",
    }:
        return AccessRecord(
            status=upstream_status,
            source_url=raw_pdf_url,
            checked_url=checked_url,
            note=citing_row.get("error"),
        )

    if has_excerpts:
        note = (
            f"fulltext={fulltext_obs.status}"
            if fulltext_obs is not None
            else "shared_excerpt_only"
        )
        return AccessRecord(
            status="excerpt_only",
            source_url=raw_pdf_url,
            checked_url=checked_url,
            note=note,
        )

    if fulltext_obs and fulltext_obs.status in {
        "not_cached",
        "missing",
        "unavailable",
    }:
        return AccessRecord(
            status=fulltext_obs.status,
            source_url=raw_pdf_url,
            checked_url=checked_url or fulltext_obs.url,
            note=fulltext_obs.error,
        )

    return AccessRecord(
        status="not_cached" if checked_url else "missing",
        source_url=raw_pdf_url,
        checked_url=checked_url,
    )


def build_citing_document_snapshot(
    *,
    target_work_id: str,
    citing_row: dict[str, Any],
    excerpts: list[SharedExcerptHint],
    fulltext_obs: FulltextObservation | None,
    source_run_id: str,
    retrieved_at: str | None,
    source_kind: Literal[
        "backend_run",
        "shared_snapshot",
        "authorized_open",
        "local_import",
    ] = "shared_snapshot",
) -> DocumentSnapshot:
    """Map A's citing row + shared contexts + local fulltext probe into `DocumentSnapshot`."""
    wid = citing_row["id"]
    upstream_status = citing_row.get("status")
    checked_url = citing_row.get("checked_url")
    raw_pdf_url = citing_row.get("pdf_url")
    canonical_pub_url = public_url(checked_url or raw_pdf_url)

    url_cache_key: str | None = None
    if fulltext_obs and fulltext_obs.url_cache_key:
        url_cache_key = fulltext_obs.url_cache_key
    elif canonical_pub_url:
        url_cache_key = hashlib.sha256(canonical_pub_url.encode("utf-8")).hexdigest()

    # File content hash vs URL hash strictly separated!
    content_sha256: str | None = None
    hash_producer: Literal[
        "self_verified",
        "upstream_backend",
        "upstream_shared",
        "none",
    ] = "none"
    hash_verified = False

    if fulltext_obs and fulltext_obs.content_sha256:
        content_sha256 = fulltext_obs.content_sha256
        hash_producer = "self_verified"
        hash_verified = True
    elif citing_row.get("sha256"):
        content_sha256 = str(citing_row["sha256"])
        hash_producer = (
            "upstream_shared"
            if source_kind == "shared_snapshot"
            else "upstream_backend"
        )
        hash_verified = False

    access = _map_upstream_access_status(
        citing_row, fulltext_obs, has_excerpts=bool(excerpts)
    )

    if upstream_status == "parse_failed" and citing_row.get("error") == "title_mismatch":
        identity_status: Literal[
            "confirmed",
            "upstream_title_checked",
            "seed_only",
            "title_mismatch",
            "unverified",
            "conflict",
        ] = "title_mismatch"
    elif checked_url:
        identity_status = (
            "confirmed" if hash_verified else "upstream_title_checked"
        )
    else:
        identity_status = "unverified"

    identity_meta = citing_row.get("identity") or {}
    identity = DocumentIdentityRecord(
        status=identity_status,
        matched_title=citing_row.get("title") if checked_url else None,
        byline_authors=list(citing_row.get("authors") or []),
        affiliations=list(identity_meta.get("affiliations") or []),
        author_id_match=identity_meta.get("author_id_match"),
        affiliation_match=identity_meta.get("affiliation_match"),
    )

    if upstream_status == "parse_failed":
        parse = ParseRecord(
            status="parse_failed",
            readable_fulltext=False,
        )
    elif excerpts and all(e.excerpt_only for e in excerpts):
        parse = ParseRecord(
            status="excerpt_only",
            readable_fulltext=False,
        )
    else:
        parse = ParseRecord(
            status="not_attempted",
            readable_fulltext=False,
        )

    excluded_markers = [
        ExcludedMarker(
            id=item.get("id"),
            page=int(item["page"]),
            marker=item.get("marker"),
            reason=str(item["reason"]),
            expected=item.get("expected"),
            excluded_by="backend_rule",
        )
        for item in (citing_row.get("excluded") or [])
    ]

    date_from, date_to, date_basis = _year_bounds(citing_row.get("year"))

    return DocumentSnapshot(
        snapshot_doc_id=f"snap:{target_work_id}:{wid}",
        source_run_id=source_run_id,
        source_kind=source_kind,
        provider_work_id=wid,
        source_url=checked_url or raw_pdf_url or citing_row.get("source"),
        retrieved_at=retrieved_at,
        version_id=None,
        version_label=None,
        date_from=date_from,
        date_to=date_to,
        date_basis=date_basis,
        access=access,
        identity=identity,
        parse=parse,
        error=citing_row.get("error") or (fulltext_obs.error if fulltext_obs else None),
        content_sha256=content_sha256,
        url_cache_key=url_cache_key,
        hash_producer=hash_producer,
        hash_independently_verified=hash_verified,
        parser=None,
        parser_version=None,
        text_sha256=None,
        pages_ref=None,
        pages=[],
        blocks=[],
        shared_excerpts=excerpts,
        excluded_markers=excluded_markers,
    )


# ---------------------------------------------------------------------------
# Offline-First `ScholarTools` Adapter
# ---------------------------------------------------------------------------


class ScholarToolsAdapter:
    """Stateful prefix-deduplicating adapter around A's `ScholarTools`."""

    def __init__(
        self,
        tools: ScholarTools | None = None,
        *,
        shared_dir: Path | str = DEFAULT_SHARED_DIR,
        require_offline: bool = True,
        strict_parameter_order: bool = True,
        shared_revision: str = BASELINE_SHARED_REVISION,
    ) -> None:
        self.shared_dir = Path(shared_dir)
        self.tools = (
            tools
            if tools is not None
            else ScholarTools(mode="offline", shared=self.shared_dir)
        )
        if require_offline and self.tools.mode != "offline":
            raise ValueError(
                f"ScholarToolsAdapter requires mode='offline', got {self.tools.mode!r}"
            )
        self.require_offline = require_offline
        self.strict_parameter_order = strict_parameter_order
        self.shared_revision = shared_revision

        # Prefix accumulators: keyed by author_id / target_work_id, preserving insertion order
        self._author_works_by_id: dict[str, dict[str, dict[str, Any]]] = {}
        self._citing_by_target: dict[str, dict[str, dict[str, Any]]] = {}
        self._bundle_meta_by_target: dict[str, dict[str, Any]] = {}

    def _validate_work_id(self, work_id: str, param_name: str) -> None:
        if not isinstance(work_id, str) or not WORK_ID_RE.fullmatch(work_id):
            raise ValueError(
                f"{param_name} must be an OpenAlex work ID ('W...'), got {work_id!r}"
            )

    def get_author_papers(
        self,
        author_id: str,
        limit: int = 20,
    ) -> AuthorPapersObservation:
        result = self.tools.get_author_papers(author_id, limit=limit)
        works = list(result.get("works") or [])
        seen = self._author_works_by_id.setdefault(author_id, {})
        new_ids: list[str] = []
        for row in works:
            wid = row["id"]
            if wid not in seen:
                seen[wid] = row
                new_ids.append(wid)
            else:
                seen[wid] = row

        return AuthorPapersObservation(
            author_id=author_id,
            requested_limit=limit,
            status=result["status"],
            source=result.get("source"),
            index_total=result.get("index_total"),
            warning=result.get("warning"),
            error=result.get("error"),
            returned_works=works,
            new_work_ids=new_ids,
            cumulative_work_ids=list(seen.keys()),
            cumulative_unique_count=len(seen),
        )

    def get_citations(
        self,
        target_work_id: str,
        limit: int = 20,
    ) -> CitationsObservation:
        self._validate_work_id(target_work_id, "target_work_id")
        result = self.tools.get_citations(target_work_id, limit=limit)
        citing = list(result.get("citing") or [])

        seen = self._citing_by_target.setdefault(target_work_id, {})
        new_ids: list[str] = []
        for row in citing:
            cid = row["id"]
            if cid not in seen:
                seen[cid] = row
                new_ids.append(cid)
            else:
                seen[cid] = row

        # Capture bundle metadata (retrieved_at, seed) if loaded into tools.recent or shared file
        raw_bundle = self.tools.recent.get(target_work_id)
        if raw_bundle is None:
            shared_file = self.shared_dir / f"{target_work_id}.json"
            if shared_file.is_file():
                raw_bundle = _read_json(shared_file)
        if raw_bundle is not None:
            self._bundle_meta_by_target[target_work_id] = {
                "retrieved_at": raw_bundle.get("retrieved_at"),
                "seed": raw_bundle.get("seed"),
            }

        return CitationsObservation(
            target_work_id=target_work_id,
            requested_limit=limit,
            status=result["status"],
            source=result.get("source"),
            index_total=result.get("index_total"),
            warning=result.get("warning"),
            error=result.get("error"),
            returned_citing=citing,
            new_citing_ids=new_ids,
            cumulative_citing_ids=list(seen.keys()),
            cumulative_unique_count=len(seen),
        )

    def get_citation_contexts(
        self,
        citing_work_id: str,
        target_work_id: str,
        *,
        expected_target_work_id: str | None = None,
    ) -> CitationContextsObservation:
        """Query contexts in strict `(citing_work_id, target_work_id)` order."""
        self._validate_work_id(citing_work_id, "citing_work_id")
        self._validate_work_id(target_work_id, "target_work_id")

        if citing_work_id == target_work_id:
            raise ParameterOrderError(
                f"citing_work_id and target_work_id must differ, got {citing_work_id!r}"
            )

        if (
            expected_target_work_id is not None
            and target_work_id != expected_target_work_id
        ):
            raise ParameterOrderError(
                f"target_work_id={target_work_id!r} does not match expected target "
                f"{expected_target_work_id!r} (check `(citing_id, target_id)` parameter order)"
            )

        # Detect accidental swap when `citing_work_id` is an active target seed whose citing list
        # includes `target_work_id`, while `target_work_id` has no target bundle at all!
        suspected_swap = False
        target_bundle_exists = (
            target_work_id in self.tools.recent
            or (self.shared_dir / f"{target_work_id}.json").is_file()
        )
        if (
            not target_bundle_exists
            and citing_work_id in self._citing_by_target
            and target_work_id in self._citing_by_target[citing_work_id]
        ):
            suspected_swap = True
            if self.strict_parameter_order:
                raise ParameterOrderError(
                    f"Suspected swapped parameters: first arg {citing_work_id!r} is a queried "
                    f"target seed and second arg {target_work_id!r} is its citing work. "
                    "Expected order: `(citing_work_id, target_work_id)`."
                )

        # Forward in exact `(citing_id, target_id)` positional order to A's ScholarTools
        result = self.tools.get_citation_contexts(citing_work_id, target_work_id)
        raw_contexts = list(result.get("contexts") or [])

        excerpts: list[SharedExcerptHint] = []
        for ctx in raw_contexts:
            if ctx.get("citing_id") != citing_work_id:
                raise AssertionError(
                    f"Context citing_id mismatch: expected {citing_work_id}, got {ctx.get('citing_id')}"
                )
            excerpts.append(
                SharedExcerptHint(
                    context_id=str(ctx["id"]),
                    citing_work_id=citing_work_id,
                    target_work_id=target_work_id,
                    page=int(ctx["page"]),
                    marker=str(ctx["marker"]),
                    title_pages=[int(p) for p in (ctx.get("title_pages") or [])],
                    snippet=str(ctx["snippet"]),
                    excerpt_only=bool(ctx.get("excerpt_only", False)),
                )
            )

        all_excerpt_only = all(e.excerpt_only for e in excerpts) if excerpts else True
        return CitationContextsObservation(
            citing_work_id=citing_work_id,
            target_work_id=target_work_id,
            status=result["status"],
            checked_url=result.get("url"),
            excerpts=excerpts,
            all_excerpt_only=all_excerpt_only,
            suspected_parameter_swap=suspected_swap,
        )

    def get_fulltext(self, work_id: str) -> FulltextObservation:
        self._validate_work_id(work_id, "work_id")
        result = self.tools.get_fulltext(work_id)
        url = result.get("url")
        local_path = result.get("path")
        url_cache_key = (
            hashlib.sha256(url.encode("utf-8")).hexdigest() if url else None
        )
        content_sha256: str | None = None
        if result["status"] == "ok" and local_path:
            pdf_file = Path(local_path)
            if pdf_file.is_file():
                content_sha256 = hashlib.sha256(pdf_file.read_bytes()).hexdigest()

        return FulltextObservation(
            work_id=work_id,
            status=result["status"],
            url=url,
            local_path=local_path,
            url_cache_key=url_cache_key,
            content_sha256=content_sha256,
            error=result.get("error"),
        )


def observe(
    request: ObservationRequest,
    *,
    adapter: ScholarToolsAdapter | None = None,
) -> ObservationBatch:
    """Execute canonical A -> B observation flow and construct snapshots & edges."""
    active_adapter = adapter or ScholarToolsAdapter()
    batch = ObservationBatch()

    if request.author_id is not None:
        author_obs = active_adapter.get_author_papers(
            request.author_id, limit=request.author_limit
        )
        batch.author_observation = author_obs
        if author_obs.warning:
            batch.warnings.append(
                f"author:{request.author_id}:{author_obs.warning}"
            )
        for row in author_obs.returned_works:
            batch.works[row["id"]] = _paper_dict_to_work(row, role="candidate")

    for target_id in request.target_work_ids:
        cit_obs = active_adapter.get_citations(
            target_id, limit=request.citation_limit
        )
        batch.citation_observations[target_id] = cit_obs
        if cit_obs.warning:
            batch.warnings.append(f"citations:{target_id}:{cit_obs.warning}")

        bundle_meta = active_adapter._bundle_meta_by_target.get(target_id, {})
        seed_row = bundle_meta.get("seed")
        if seed_row:
            batch.works[target_id] = _paper_dict_to_work(seed_row, role="target")
        elif target_id in batch.works:
            batch.works[target_id].role = "target"

        retrieved_at = bundle_meta.get("retrieved_at")
        source_run_id = (
            f"git:{active_adapter.shared_revision}:data/shared/{target_id}.json"
            if cit_obs.source in {"shared", "session", None}
            else f"online:{target_id}"
        )

        # Build edges and snapshots over cumulative unique citing records for target_id
        seen_citing = active_adapter._citing_by_target.get(target_id, {})
        for citing_id, citing_row in seen_citing.items():
            if citing_id not in batch.works:
                batch.works[citing_id] = _paper_dict_to_work(
                    citing_row, role="citing"
                )

            edge_key = f"edge:{target_id}<-{citing_id}"
            ctx_obs: CitationContextsObservation | None = None
            if request.fetch_contexts:
                ctx_obs = active_adapter.get_citation_contexts(
                    citing_id,
                    target_id,
                    expected_target_work_id=target_id,
                )
                batch.context_observations[edge_key] = ctx_obs

            ft_obs: FulltextObservation | None = None
            if request.attempt_fulltext:
                ft_obs = active_adapter.get_fulltext(citing_id)
                batch.fulltext_observations[citing_id] = ft_obs

            excerpts = ctx_obs.excerpts if ctx_obs else []
            snap = build_citing_document_snapshot(
                target_work_id=target_id,
                citing_row=citing_row,
                excerpts=excerpts,
                fulltext_obs=ft_obs,
                source_run_id=source_run_id,
                retrieved_at=retrieved_at,
                source_kind=(
                    "shared_snapshot"
                    if cit_obs.source in {"shared", "session", None}
                    else "backend_run"
                ),
            )
            if (
                request.hydrate_cached_pdfs
                and ft_obs is not None
                and ft_obs.status == "ok"
                and ft_obs.local_path
            ):
                snap, doc_idx = hydrate_snapshot_from_pdf(
                    snap,
                    Path(ft_obs.local_path),
                    expected_title=citing_row.get("title"),
                )
                if doc_idx is not None:
                    batch.document_indices[doc_idx.version_id] = doc_idx
            batch.snapshots[snap.snapshot_doc_id] = snap

            # Record shared excerpts ONLY as `excerpt_only=True` hints (never strong evidence)
            for hint in excerpts:
                ev_id = f"shared_excerpt:{target_id}:{hint.context_id}"
                batch.shared_excerpt_evidence.append(
                    Evidence(
                        evidence_id=ev_id,
                        kind="shared_excerpt",
                        work_id=citing_id,
                        version_id=None,
                        source_url=snap.source_url,
                        retrieved_at=retrieved_at,
                        locator=EvidenceLocator(
                            kind="pdf_page_note",
                            page=hint.page,
                            note=f"shared_marker={hint.marker}",
                        ),
                        quote=hint.snippet,
                        content_sha256=snap.content_sha256,
                        excerpt_only=True,
                        verified=False,
                    )
                )

            stop_reason = (
                None
                if snap.can_support_substantive_claim
                else f"awaiting_verified_fulltext:{snap.access.status}"
            )
            batch.edges.append(
                CitationEdge(
                    edge_id=edge_key,
                    target_work_id=target_id,
                    citing_work_id=citing_id,
                    version_ids=[snap.version_id] if snap.version_id else [],
                    access=snap.access.status,
                    binding="unverified",
                    chronology="undetermined",
                    overlap="unknown",
                    review_status=(
                        "pending"
                        if snap.can_support_substantive_claim
                        else "abstained"
                    ),
                    stop_reason=stop_reason,
                )
            )

    return batch


def hydrate_snapshot_from_pdf(
    base_snapshot: DocumentSnapshot,
    pdf_path: Path | str,
    *,
    version_id: str | None = None,
    expected_title: str | None = None,
) -> tuple[DocumentSnapshot, ParsedDocumentIndex | None]:
    """Hydrate an existing `DocumentSnapshot` with verified local PDF pages via `agent.reading`."""
    resolved_ver = (
        version_id
        or base_snapshot.version_id
        or f"ver:{base_snapshot.provider_work_id}"
    )
    try:
        loaded_snap, doc_idx = load_pdf_into_snapshot_and_index(
            pdf_path,
            work_id=base_snapshot.provider_work_id,
            version_id=resolved_ver,
            expected_title=expected_title,
            source_run_id=base_snapshot.source_run_id,
            source_kind=base_snapshot.source_kind,
            source_url=base_snapshot.source_url,
            url_cache_key=base_snapshot.url_cache_key,
            version_label=base_snapshot.version_label,
            date_from=base_snapshot.date_from,
            date_to=base_snapshot.date_to,
            date_basis=base_snapshot.date_basis,
            byline_authors=base_snapshot.identity.byline_authors,
            excluded_markers=base_snapshot.excluded_markers,
        )
        loaded_snap.snapshot_doc_id = base_snapshot.snapshot_doc_id
        loaded_snap.retrieved_at = base_snapshot.retrieved_at
        loaded_snap.shared_excerpts = list(base_snapshot.shared_excerpts)
        return loaded_snap, doc_idx
    except Exception as exc:
        failed = base_snapshot.model_copy(
            update={
                "parse": ParseRecord(
                    status="parse_failed", readable_fulltext=False
                ),
                "error": str(exc),
            }
        )
        return failed, None


def load_backend_parsed_archive(
    archive_json_path: Path | str,
    *,
    work_id: str,
    version_id: str,
    source_run_id: str,
    expected_title: str | None = None,
    byline_authors: list[str] | None = None,
    excluded_markers: list[ExcludedMarker] | None = None,
) -> tuple[DocumentSnapshot, ParsedDocumentIndex]:
    """Load A's `outputs/<run>/parsed/<work_id>.json` (`{sha256, url, pages}`) without re-parsing PDF."""
    raw = _read_json(Path(archive_json_path))
    raw_pages = list(raw.get("pages") or [])
    if not raw_pages:
        raise ValueError("empty_parsed_archive")
    upstream_sha = raw.get("sha256")
    url = raw.get("url")

    from .acquisition import verify_document_identity

    doc_idx = index_raw_pages(
        raw_pages,
        version_id=version_id,
        work_id=work_id,
        content_sha256=upstream_sha,
        source_url=url,
        excluded_markers=excluded_markers or [],
    )
    if expected_title:
        id_res = verify_document_identity(
            work=Work(
                work_id=work_id,
                title=expected_title,
                authors=list(byline_authors or []),
            ),
            pages=doc_idx.pages,
            source_url=url,
        )
        identity_rec = DocumentIdentityRecord(
            status="confirmed" if id_res.verdict == "confirmed" else (
                "unverified" if id_res.verdict == "ambiguous" else "title_mismatch"
            ),
            verification_verdict=id_res.verdict,
            matched_title=expected_title if id_res.verdict == "confirmed" else None,
            byline_authors=list(id_res.verified_byline_authors),
            pdf_byline_excerpt=id_res.pdf_byline_excerpt,
            signals_matched=list(id_res.signals_matched),
            conflict_signals=list(id_res.conflict_signals),
            note=id_res.explanation,
        )
    else:
        identity_rec = DocumentIdentityRecord(
            status="confirmed",
            verification_verdict="confirmed",
            byline_authors=list(byline_authors or []),
        )

    snap = DocumentSnapshot(
        snapshot_doc_id=f"snap:{work_id}:{version_id}",
        source_run_id=source_run_id,
        source_kind="backend_run",
        provider_work_id=work_id,
        source_url=url,
        version_id=version_id,
        access=AccessRecord(
            status="ok",
            source_url=url,
            checked_url=url if identity_rec.status == "confirmed" else None,
        ),
        identity=identity_rec,
        parse=ParseRecord(
            status="ok",
            readable_fulltext=True,
            normalizer_version=NORMALIZER_VERSION,
            page_count=len(doc_idx.pages),
        ),
        content_sha256=upstream_sha,
        hash_producer="upstream_backend" if upstream_sha else "none",
        hash_independently_verified=False,
        parser="backend_parsed_archive",
        parser_version=NORMALIZER_VERSION,
        text_sha256=doc_idx.text_sha256,
        pages_ref=str(Path(archive_json_path).name),
        pages=doc_idx.pages,
        excluded_markers=list(excluded_markers or []),
    )
    return snap, doc_idx


def evaluate_shared_only_batch(batch: ObservationBatch) -> PublicationResult:
    """Attempt to publish synthetic candidate claims from shared-only excerpts to prove 0 pass.

    Used by source guardrails & tests: even if a naive proposer attempted to turn every shared
    `excerpt_only` context into a substantive claim (`adopt` / `evaluate` / `extend`), L5
    offline publication deterministically blocks all of them (`published_claim_ids == []`).
    """
    provisional_claims: list[Claim] = []
    for ev in batch.shared_excerpt_evidence:
        # Extract target_id from `shared_excerpt:<target_id>:<context_id>`
        parts = ev.evidence_id.split(":", 2)
        target_id = parts[1] if len(parts) == 3 else "unknown"
        edge_id = f"edge:{target_id}<-{ev.work_id}"
        provisional_claims.append(
            Claim(
                claim_id=f"probe:{ev.evidence_id}",
                edge_id=edge_id,
                subject=str(ev.work_id),
                action="evaluate",
                object=target_id,
                scope="shared_excerpt_probe",
                sentiment="positive",
                sentiment_target=target_id,
                text=f"Provisional probe from shared excerpt {ev.evidence_id}",
                support_sets=[[ev.evidence_id]],
            )
        )

    return evaluate(
        provisional_claims,
        batch.shared_excerpt_evidence,
        PublicationPolicy(),
        edges=batch.edges,
    )
