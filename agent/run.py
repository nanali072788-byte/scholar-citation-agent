"""Batch execution orchestrator, crash-safe resume, and strict offline replay (`agent/run`).

Implements:
- `execute(config_path, ...)`: end-to-end scholar study -> selection -> targeted PDF fetch ->
  bounded-concurrency edge review -> 1-round supplement -> validated synthesis -> snapshot export.
- `resume(study_id, ...)`: resumes from SQLite `study.sqlite3` without repeating completed edges
  or double-paying interrupted in-flight requests.
- `replay(study_id, snapshot_id, offline=True, ...)`: zero-network, zero-LLM deterministic replay
  verifying manifest hashes, DNF support sets, publication statuses, and coverage statistics.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from typing import Any, Literal
from urllib.parse import urlsplit

from dotenv import load_dotenv
from pydantic import Field
import requests

from backend.share import SHARED as DEFAULT_SHARED_DIR
from backend.storage import CACHE, ROOT as REPO_ROOT, RUNS as DEFAULT_OUTPUTS_DIR
from backend.tools.pdf import public_url
from backend.tools.scholar import ScholarTools

from .acquisition import (
    MaterialAcquisitionResult,
    acquire_and_register_work_material,
    download_authorized_pdf,
    infer_base_version_id as _infer_version_id,
    resolve_authorized_open_pdf_url,
)
from .audit import (
    SnapshotPdfAuditResult,
    index_pdf_cache_by_sha256,
    verify_snapshot_pdf_slices,
)
from .gateway import FORMAT_REPAIR_PROMPT_TEMPLATE, OpenAICompatibleGateway
from .metrics import (
    build_edge_fact_row,
    compute_supplement_diagnostic,
)
from .publication import PublicationPolicy, PublicationResult, evaluate
from .reading import (
    ParsedDocumentIndex,
    bind_target_references,
    extract_pdf_version_and_date,
    extract_preprint_date_range_from_texts,
    load_pdf_into_snapshot_and_index,
)
from .report import (
    DEFAULT_HONOR_REGISTRY,
    HonorAuditRegistry,
    build_deterministic_fallback_synthesis,
    compute_coverage_summary,
    export_frozen_snapshot,
    validate_snapshot_directory,
    validate_synthesis_observation,
)
from .review import (
    EXPLORER_SYSTEM_PROMPT,
    L4_DEBIASED_SYSTEM_PROMPT,
    EdgeInvestigationOutcome,
    investigate_edge,
    load_honor_registry,
)
from .schemas import (
    AgentEvent,
    CitationEdge,
    Claim,
    Contribution,
    DateRange,
    Evidence,
    EvidenceBundleExport,
    ExcludedMarker,
    PersonAttribution,
    ReportItem,
    StrictModel,
    StudyInputContract,
    Work,
    WorkVersion,
)
from .selection import (
    RepresentativeSelectionPlan,
    SampledCitationRow,
    TargetCitationSamplingPlan,
    audit_author_candidates,
    classify_author_overlap,
    classify_chronology,
    decide_one_round_supplement,
    enrich_citing_candidates_abstracts,
    extract_work_contributions,
    sample_citations_for_target,
    select_representative_works,
)
from .sources import ScholarToolsAdapter, _paper_dict_to_work, load_study_input
from .store import StudyStore

SYNTHESIS_SYSTEM_PROMPT = """You summarize already-verified citation claims for ONE representative paper in Chinese.
STRICT CONSTRAINTS:
- Summarize ONLY the provided `approved_claims` within the stated sample size.
- Do NOT introduce any new numbers, percentages, scholar names, honors, or causal claims not present in `approved_claims`.
- Do NOT write unconditional generalizations (never say 'all subsequent works', 'universally superior', or 'personally recommended').
Output ONLY JSON: {"summary_zh": "<1-2 concise Chinese sentences>"}
"""


class _SynthesisDraft(StrictModel):
    summary_zh: str = Field(min_length=5)


class StudyRunSummary(StrictModel):
    study_id: str
    snapshot_id: str
    snapshot_dir: str
    selected_work_ids: list[str]
    total_edges: int
    published_claims: int
    published_attributions: int


class ReplayVerificationSummary(StrictModel):
    study_id: str
    snapshot_id: str
    offline_enforced: bool
    manifest_valid: bool
    published_claim_ids: list[str]
    published_attribution_ids: list[str]
    published_report_item_ids: list[str]
    coverage_matches_snapshot: bool
    pdf_audit: SnapshotPdfAuditResult | None = None


READONLY_HISTORICAL_STUDY_IDS: frozenset[str] = frozenset(
    {
        "sjtu_yukai_20261215",
        "sjtu_yukai_20261216_t8",
        "sjtu_yukai_20261216_c5",
    }
)


def _current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _current_git_dirty() -> bool:
    """Return True if the working tree has any modified, staged, or untracked non-OS-noise files.

    Fail-safe rule (F8): if `git status --porcelain` fails or raises an exception, return `True`
    (dirty / unverified) — NEVER fabricate a clean `False` status on error!
    """
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True,
        )
        meaningful_lines = [
            ln
            for ln in proc.stdout.splitlines()
            if ln.strip() and not ln.strip().endswith(".DS_Store")
        ]
        return bool(meaningful_lines)
    except Exception:
        return True


def _prompt_components_sha256() -> dict[str, str]:
    return {
        "explorer": hashlib.sha256(EXPLORER_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "l4_falsifier": hashlib.sha256(L4_DEBIASED_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "report_synthesizer": hashlib.sha256(SYNTHESIS_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "format_repair": hashlib.sha256(FORMAT_REPAIR_PROMPT_TEMPLATE.encode("utf-8")).hexdigest(),
    }


def _prompt_bundle_sha256() -> str:
    joined = "\n---\n".join(
        [
            EXPLORER_SYSTEM_PROMPT,
            L4_DEBIASED_SYSTEM_PROMPT,
            SYNTHESIS_SYSTEM_PROMPT,
            FORMAT_REPAIR_PROMPT_TEMPLATE,
        ]
    )
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def fetch_or_locate_authorized_pdf(
    raw_url: str | None,
    *,
    allow_network: bool,
    store: StudyStore,
    study_id: str,
    cache_dir: Path = CACHE,
) -> tuple[Path | None, str, str | None]:
    """Compatibility wrapper delegating PDF lookup & download to `agent.acquisition`."""
    if not raw_url:
        return None, "no_link", None
    norm_url = resolve_authorized_open_pdf_url(raw_url)
    if not norm_url:
        return None, "unsupported_source", None
    for u in ([norm_url, raw_url] if raw_url != norm_url else [norm_url]):
        cpath = cache_dir / (hashlib.sha256(u.encode("utf-8")).hexdigest() + ".pdf")
        if cpath.is_file() and cpath.read_bytes()[:5] == b"%PDF-":
            return cpath, "ok", norm_url
    if not allow_network:
        return None, "not_cached", norm_url
    if not store.record_fulltext_or_external_usage(study_id, fulltext_delta=1):
        return None, "outside_budget", norm_url
    dest, dl_log = download_authorized_pdf(
        norm_url, allow_network=allow_network, cache_dir=cache_dir
    )
    if dest is not None:
        return dest, "ok", norm_url
    if dl_log.outcome == "redirect_out_of_scope":
        return None, "unsupported_source", norm_url
    return None, "download_failed", norm_url


def _year_date_range(year: int | None) -> DateRange:
    if isinstance(year, int) and 1800 <= year <= 2200:
        return DateRange(
            date_from=f"{year:04d}-01-01",
            date_to=f"{year:04d}-12-31",
            date_basis="year_bound",
        )
    return DateRange()


class FrozenStudyPlan(StrictModel):
    """Frozen study selection & sampling plan persisted at Stage 1 (`freeze_study_plan`)."""

    study_id: str
    contract: StudyInputContract
    selection_plan: RepresentativeSelectionPlan
    works_map: dict[str, Work] = Field(default_factory=dict)
    versions_map: dict[str, WorkVersion] = Field(default_factory=dict)
    contribs_by_target: dict[str, list[Contribution]] = Field(default_factory=dict)
    target_evs_by_target: dict[str, list[Evidence]] = Field(default_factory=dict)
    sampling_plans: dict[str, TargetCitationSamplingPlan] = Field(default_factory=dict)
    citing_rows_by_target: dict[str, dict[str, dict[str, Any]]] = Field(
        default_factory=dict
    )
    upstream_totals: dict[str, int] = Field(default_factory=dict)
    upstream_run_ids: list[str] = Field(default_factory=list)


class MaterialAcquisitionCoordinator:
    """Per-work async lock & memoization preventing concurrent duplicate fulltext fetches & double billing."""

    def __init__(self, *, cache_dir: Path = CACHE) -> None:
        self.cache_dir = cache_dir
        self.sha_cache_index: dict[str, Path] = index_pdf_cache_by_sha256(cache_dir)
        self._work_locks: dict[str, asyncio.Lock] = {}
        self._memo: dict[str, MaterialAcquisitionResult] = {}

    async def acquire(
        self,
        work: Work,
        *,
        raw_row: dict[str, Any] | None,
        allow_network: bool,
        store: StudyStore,
        study_id: str,
        excluded_markers: Sequence[ExcludedMarker] = (),
        session_get: Any | None = None,
    ) -> MaterialAcquisitionResult:
        lock = self._work_locks.setdefault(work.work_id, asyncio.Lock())
        excl_sig = json.dumps(
            [m.model_dump(mode="json") for m in excluded_markers],
            sort_keys=True,
        )
        memo_key = f"{work.work_id}:{excl_sig}"
        async with lock:
            if memo_key in self._memo:
                return self._memo[memo_key]
            acq_res: MaterialAcquisitionResult = await asyncio.to_thread(
                acquire_and_register_work_material,
                work,
                raw_row=raw_row,
                allow_network=allow_network,
                store=store,
                study_id=study_id,
                cache_dir=self.cache_dir,
                sha_cache_index=self.sha_cache_index,
                excluded_markers=list(excluded_markers),
                source_run_id=study_id,
                session_get=session_get,
            )
            if (
                acq_res.local_pdf_path
                and acq_res.snapshot is not None
                and acq_res.snapshot.content_sha256
            ):
                p = Path(acq_res.local_pdf_path)
                if p.is_file():
                    self.sha_cache_index.setdefault(
                        acq_res.snapshot.content_sha256, p
                    )
            self._memo[memo_key] = acq_res
            return acq_res


def freeze_study_plan(
    *,
    study_id: str,
    contract: StudyInputContract,
    store: StudyStore,
    shared_dir: Path,
    source_mode: Literal["offline", "auto", "online"],
    allow_pdf_network: bool,
    honor_registry: HonorAuditRegistry,
    cache_dir: Path = CACHE,
) -> FrozenStudyPlan:
    """Stage 1 (`freeze_study_plan`): Load or deterministically freeze representative selection & initial sample."""
    saved_plan_rows = store.list_records(study_id, "selection_plan")
    works_map: dict[str, Work] = {
        w["work_id"]: Work.model_validate(w)
        for w in store.list_records(study_id, "work")
    }
    versions_map: dict[str, WorkVersion] = {
        v["version_id"]: WorkVersion.model_validate(v)
        for v in store.list_records(study_id, "version")
    }
    contribs_by_target: dict[str, list[Contribution]] = {}
    target_evs_by_target: dict[str, list[Evidence]] = {}
    sampling_plans: dict[str, TargetCitationSamplingPlan] = {}
    citing_rows_by_target: dict[str, dict[str, dict[str, Any]]] = {}
    upstream_totals: dict[str, int] = {}
    upstream_run_ids: list[str] = ["git:c4584dc:data/shared/candidates.json"]

    if saved_plan_rows:
        selection_plan = RepresentativeSelectionPlan.model_validate(
            saved_plan_rows[0]
        )
        for c_raw in store.list_records(study_id, "contribution"):
            c_obj = Contribution.model_validate(c_raw)
            contribs_by_target.setdefault(c_obj.work_id, []).append(c_obj)
        for ev_raw in store.list_records(study_id, "target_evidence"):
            ev_obj = Evidence.model_validate(ev_raw)
            if ev_obj.work_id:
                target_evs_by_target.setdefault(ev_obj.work_id, []).append(ev_obj)
        for sp_raw in store.list_records(study_id, "sampling_plan"):
            sp_obj = TargetCitationSamplingPlan.model_validate(sp_raw)
            sampling_plans[sp_obj.target_work_id] = sp_obj
        for cr_raw in store.list_records(study_id, "raw_citing_pool"):
            tid = cr_raw["target_work_id"]
            upstream_totals[tid] = int(cr_raw.get("index_total") or 0)
            citing_rows_by_target[tid] = {r["id"]: r for r in cr_raw["rows"]}
    else:
        author_id = contract.scholar_seed.candidate_author_id
        disc_tools = ScholarTools(
            mode=source_mode, shared=shared_dir, pdf_limit=0
        )
        disc_adapter = ScholarToolsAdapter(
            disc_tools,
            shared_dir=shared_dir,
            require_offline=(source_mode == "offline"),
        )
        auth_obs = disc_adapter.get_author_papers(author_id, limit=50)
        if auth_obs.source == "online":
            store.record_fulltext_or_external_usage(
                study_id, external_query_delta=1
            )

        raw_candidates_by_id = {r["id"]: r for r in auth_obs.returned_works}
        audited = audit_author_candidates(auth_obs.returned_works, contract)
        selection_plan = select_representative_works(
            audited,
            contract,
            index_total=auth_obs.index_total or len(audited),
        )
        store.upsert_record(
            study_id,
            "selection_plan",
            "primary",
            selection_plan.model_dump(mode="json"),
        )
        store.append_event_and_edge_state(
            study_id,
            source="rule",
            action="freeze_representative_selection",
            reason=(
                f"Selected {len(selection_plan.selected_work_ids)} representative works across "
                f"3 SJTU directions: {selection_plan.selected_work_ids}"
            ),
            result_ids=list(selection_plan.selected_work_ids),
        )

        per_seed_limit = min(
            100, contract.citation_sampling.per_seed_query_limit
        )
        sha_cache_idx = index_pdf_cache_by_sha256(cache_dir)
        for tid in selection_plan.selected_work_ids:
            t_raw = raw_candidates_by_id[tid]
            t_work = _paper_dict_to_work(t_raw, role="target")
            works_map[tid] = t_work
            store.upsert_record(
                study_id, "work", tid, t_work.model_dump(mode="json")
            )

            t_acq: MaterialAcquisitionResult = acquire_and_register_work_material(
                t_work,
                raw_row=t_raw,
                allow_network=allow_pdf_network,
                store=store,
                study_id=study_id,
                cache_dir=cache_dir,
                sha_cache_index=sha_cache_idx,
                source_run_id=study_id,
            )
            t_doc: ParsedDocumentIndex | None = t_acq.doc_index
            if t_acq.version is not None and t_acq.doc_index is not None:
                versions_map[t_acq.version.version_id] = t_acq.version

            contribs, t_evs = extract_work_contributions(
                t_work,
                doc=t_doc,
                metadata_source_url=t_raw.get("pdf_url") or t_raw.get("source"),
            )
            contribs_by_target[tid] = contribs
            target_evs_by_target[tid] = t_evs
            for c_obj in contribs:
                store.upsert_record(
                    study_id,
                    "contribution",
                    c_obj.contribution_id,
                    c_obj.model_dump(mode="json"),
                )
            for ev_obj in t_evs:
                store.upsert_record(
                    study_id,
                    "target_evidence",
                    ev_obj.evidence_id,
                    ev_obj.model_dump(mode="json"),
                )

            seed_tools = ScholarTools(
                mode=source_mode, shared=shared_dir, pdf_limit=0
            )
            seed_adapter = ScholarToolsAdapter(
                seed_tools,
                shared_dir=shared_dir,
                require_offline=(source_mode == "offline"),
            )
            cit_obs = seed_adapter.get_citations(tid, limit=per_seed_limit)
            if cit_obs.source == "online":
                store.record_fulltext_or_external_usage(
                    study_id, external_query_delta=1
                )
                upstream_run_ids.append(f"openalex_citations:{tid}")
            elif (shared_dir / f"{tid}.json").is_file():
                upstream_run_ids.append(f"git:c4584dc:data/shared/{tid}.json")

            upstream_totals[tid] = cit_obs.index_total or len(
                cit_obs.returned_citing
            )
            citing_rows_by_target[tid] = {
                r["id"]: r for r in cit_obs.returned_citing
            }
            store.upsert_record(
                study_id,
                "raw_citing_pool",
                tid,
                {
                    "target_work_id": tid,
                    "index_total": upstream_totals[tid],
                    "rows": cit_obs.returned_citing,
                },
            )

            shared_snippets: dict[str, list[str]] = {}
            if (shared_dir / f"{tid}.json").is_file():
                for r_row in cit_obs.returned_citing:
                    rcid = str(r_row.get("id") or "")
                    if rcid.startswith("W") and rcid != tid:
                        ctx_o = seed_adapter.get_citation_contexts(
                            rcid, tid, expected_target_work_id=tid
                        )
                        if ctx_o.excerpts:
                            shared_snippets[rcid] = [
                                ex.snippet for ex in ctx_o.excerpts
                            ]

            abs_enrichment = enrich_citing_candidates_abstracts(
                cit_obs.returned_citing,
                allow_network=allow_pdf_network,
                enabled=True,
                cache_dir=cache_dir,
                store=store,
                study_id=study_id,
                target_work_id=tid,
                max_queries=2,
            )

            s_plan = sample_citations_for_target(
                target_work=t_work,
                contributions=contribs,
                raw_citing_rows=cit_obs.returned_citing,
                shared_snippets_by_citing=shared_snippets or None,
                enriched_abstracts_by_citing=abs_enrichment.abstracts_by_citing,
                abstract_enrichment_audit=abs_enrichment.model_dump(mode="json"),
                contract=contract,
                honor_registry=honor_registry,
            )
            sampling_plans[tid] = s_plan
            store.upsert_record(
                study_id,
                "sampling_plan",
                tid,
                s_plan.model_dump(mode="json"),
            )

    return FrozenStudyPlan(
        study_id=study_id,
        contract=contract,
        selection_plan=selection_plan,
        works_map=works_map,
        versions_map=versions_map,
        contribs_by_target=contribs_by_target,
        target_evs_by_target=target_evs_by_target,
        sampling_plans=sampling_plans,
        citing_rows_by_target=citing_rows_by_target,
        upstream_totals=upstream_totals,
        upstream_run_ids=upstream_run_ids,
    )


async def run_edge_batch(
    *,
    plan_state: FrozenStudyPlan,
    pairs_to_run: Sequence[tuple[str, SampledCitationRow]],
    store: StudyStore,
    gateway: OpenAICompatibleGateway,
    honor_registry: HonorAuditRegistry,
    allow_pdf_network: bool,
    acq_coordinator: MaterialAcquisitionCoordinator,
    outcomes_by_edge: dict[str, EdgeInvestigationOutcome] | None = None,
    short_doc_char_threshold: int = 75000,
    max_anchor_previews_override: int | None = None,
    static_equal_budget_tokens: int | None = None,
    allow_exploration_tools: bool = True,
    enable_l3_semantic_checks: bool = True,
    enable_l4_verifier: bool = True,
    session_get: Any | None = None,
) -> dict[str, EdgeInvestigationOutcome]:
    """Stage 2 (`run_edge_batch`): Resume-aware bounded-concurrency investigation with deduplicated fetching."""
    study_id = plan_state.study_id
    contract = plan_state.contract
    sem = asyncio.Semaphore(contract.budget.concurrency)
    outcomes = outcomes_by_edge if outcomes_by_edge is not None else {}
    if not outcomes:
        for saved_out in store.list_records(study_id, "edge_outcome"):
            out_obj = EdgeInvestigationOutcome.model_validate(saved_out)
            outcomes[out_obj.edge.edge_id] = out_obj

    scholar_names = [
        contract.disambiguation.primary_name,
        *contract.disambiguation.english_names,
    ]

    async def _process_one(
        tid: str, s_row: SampledCitationRow
    ) -> EdgeInvestigationOutcome:
        cid = s_row.citing_work_id
        edge_id = f"edge:{tid}<-{cid}"
        if edge_id in outcomes:
            return outcomes[edge_id]

        async with sem:
            if edge_id in outcomes:
                return outcomes[edge_id]
            t_work = plan_state.works_map[tid]
            raw_c = plan_state.citing_rows_by_target.get(tid, {}).get(cid) or {
                "id": cid,
                "title": s_row.title,
                "authors": s_row.authors,
                "year": s_row.year,
                "pdf_url": s_row.pdf_url,
                "checked_url": s_row.checked_url,
                "status": s_row.upstream_status,
            }
            if cid not in plan_state.works_map:
                c_work = _paper_dict_to_work(raw_c, role="citing")
                plan_state.works_map[cid] = c_work
                store.upsert_record(
                    study_id, "work", cid, c_work.model_dump(mode="json")
                )
            else:
                c_work = plan_state.works_map[cid]

            t_vers_for_tid = [
                v
                for v in plan_state.versions_map.values()
                if v.work_id == tid
            ]
            t_range = (
                t_vers_for_tid[0].date_range
                if t_vers_for_tid
                else _year_date_range(t_work.year)
            )
            overlap = classify_author_overlap(t_work, c_work, scholar_names)

            excluded = [
                ExcludedMarker(
                    id=it.get("id"),
                    page=int(it["page"]),
                    marker=it.get("marker"),
                    reason=str(it["reason"]),
                    expected=it.get("expected"),
                    excluded_by="backend_rule",
                )
                for it in (raw_c.get("excluded") or [])
            ]

            c_acq = await acq_coordinator.acquire(
                c_work,
                raw_row=raw_c,
                allow_network=allow_pdf_network,
                store=store,
                study_id=study_id,
                excluded_markers=excluded,
                session_get=session_get,
            )

            access_status = c_acq.access_status
            stop_override = c_acq.stop_reason
            c_range = (
                c_acq.version.date_range
                if c_acq.version is not None
                else _year_date_range(c_work.year)
            )

            reg_docs: dict[str, ParsedDocumentIndex] = {}
            reg_vers: dict[str, WorkVersion] = {}
            reg_pdf_paths: dict[str, Path] = {}
            bound_ref_texts: list[str] = []

            if c_acq.doc_index is not None and c_acq.version is not None:
                v_obj = c_acq.version
                doc_idx = c_acq.doc_index
                assert doc_idx.version_id == v_obj.version_id
                t_bind_preview = bind_target_references(
                    doc_idx, target_work=t_work
                )
                rmap_preview = doc_idx.reference_map()
                bound_ref_texts = [
                    rmap_preview[rid].text
                    for rid in t_bind_preview.matched_entry_ids
                    if rid in rmap_preview
                ]
                reg_docs[v_obj.version_id] = doc_idx
                reg_vers[v_obj.version_id] = v_obj
                if c_acq.local_pdf_path:
                    lp = Path(c_acq.local_pdf_path)
                    if lp.is_file():
                        reg_pdf_paths[v_obj.version_id] = lp
                plan_state.versions_map[v_obj.version_id] = v_obj

            t_preprint_range = extract_preprint_date_range_from_texts(
                [
                    *t_work.source_ids.values(),
                    *(v.source_url or "" for v in t_vers_for_tid),
                    *bound_ref_texts,
                ],
                published_range=t_range,
            )
            chron = classify_chronology(
                target_published_range=t_range,
                target_preprint_range=t_preprint_range,
                citing_range=c_range,
            )

            edge = CitationEdge(
                edge_id=edge_id,
                target_work_id=tid,
                citing_work_id=cid,
                version_ids=list(reg_vers.keys()),
                sample_group=s_row.sample_group,
                access=access_status,
                chronology=chron,
                overlap=overlap,
                stop_reason=stop_override,
                dev_contact_disclosed=s_row.dev_contact_disclosed,
                blind_test_eligible=s_row.blind_test_eligible,
                dev_contact_note=s_row.dev_contact_note,
            )

            outcome = await investigate_edge(
                study_id=study_id,
                edge=edge,
                target_work=t_work,
                citing_work=c_work,
                contributions=plan_state.contribs_by_target.get(tid, []),
                target_evidences=plan_state.target_evs_by_target.get(tid, []),
                registered_docs=reg_docs,
                registered_versions=reg_vers,
                gateway=gateway,
                store=store,
                honor_registry=honor_registry,
                excluded_scholar_names=scholar_names,
                soft_rounds=contract.budget.soft_exploration_rounds_per_edge,
                hard_max_rounds=contract.budget.hard_max_rounds_per_edge,
                short_doc_char_threshold=short_doc_char_threshold,
                max_anchor_previews_override=max_anchor_previews_override,
                static_equal_budget_tokens=static_equal_budget_tokens,
                allow_exploration_tools=allow_exploration_tools,
                enable_l3_semantic_checks=enable_l3_semantic_checks,
                enable_l4_verifier=enable_l4_verifier,
                enable_level_c_visual=(allow_exploration_tools and allow_pdf_network),
                pdf_paths_by_version=reg_pdf_paths,
            )
            outcomes[edge_id] = outcome
            store.upsert_record(
                study_id,
                "edge_outcome",
                edge_id,
                outcome.model_dump(mode="json"),
            )
            return outcome

    if pairs_to_run:
        await asyncio.gather(*(_process_one(tid, row) for tid, row in pairs_to_run))
    return outcomes


async def run_supplement_pass(
    *,
    plan_state: FrozenStudyPlan,
    outcomes_by_edge: dict[str, EdgeInvestigationOutcome],
    store: StudyStore,
    gateway: OpenAICompatibleGateway,
    honor_registry: HonorAuditRegistry,
    allow_pdf_network: bool,
    acq_coordinator: MaterialAcquisitionCoordinator,
    short_doc_char_threshold: int = 75000,
    max_anchor_previews_override: int | None = None,
    static_equal_budget_tokens: int | None = None,
    allow_exploration_tools: bool = True,
    enable_l3_semantic_checks: bool = True,
    enable_l4_verifier: bool = True,
    session_get: Any | None = None,
) -> dict[str, EdgeInvestigationOutcome]:
    """Stage 3 (`run_supplement_pass`): Evaluate 1-round supplement diagnostic & execute supplement pairs."""
    study_id = plan_state.study_id
    contract = plan_state.contract
    supp_pairs: list[tuple[str, SampledCitationRow]] = []

    for tid in plan_state.selection_plan.selected_work_ids:
        s_plan = plan_state.sampling_plans[tid]
        if s_plan.supplement_reason is None:
            init_fact_rows = []
            for row in s_plan.initial_sample:
                eid_init = f"edge:{tid}<-{row.citing_work_id}"
                if eid_init not in outcomes_by_edge:
                    continue
                out_init = outcomes_by_edge[eid_init]
                ev_init_map = {e.evidence_id: e for e in out_init.evidence}
                init_fact_rows.append(
                    build_edge_fact_row(
                        out_init.edge,
                        works_map=plan_state.works_map,
                        versions_map=plan_state.versions_map,
                        ev_map=ev_init_map,
                        active_evidence_ids=set(
                            out_init.publication.active_evidence_ids
                        ),
                        edge_claims=out_init.publication.claims,
                        edge_attributions=out_init.publication.attributions,
                    )
                )
            supp_diag = compute_supplement_diagnostic(tid, init_fact_rows)
            b_snap_supp = store.get_budget_snapshot(study_id)
            b_cfg_supp = store.get_budget_config(study_id)
            rem_llm_supp = max(
                0,
                b_cfg_supp.max_llm_requests
                - b_cfg_supp.reserved_report_synthesis_requests
                - b_snap_supp.used_requests,
            )
            rem_fetch_supp = (
                max(
                    0,
                    b_cfg_supp.max_fulltext_fetches
                    - b_snap_supp.used_fulltext_fetches,
                )
                if allow_pdf_network
                else None
            )
            updated_plan = decide_one_round_supplement(
                s_plan,
                attributable_verified_count=supp_diag.attributable_published_edges_count,
                diagnostic=supp_diag,
                remaining_llm_requests=rem_llm_supp,
                remaining_fulltext_fetches=rem_fetch_supp,
                max_supplement=contract.citation_sampling.max_supplement_pairs_per_work,
            )
            plan_state.sampling_plans[tid] = updated_plan
            store.upsert_record(
                study_id,
                "sampling_plan",
                tid,
                updated_plan.model_dump(mode="json"),
            )
            store.append_event_and_edge_state(
                study_id,
                source="rule",
                action="decide_one_round_supplement",
                reason=f"Target {tid}: {updated_plan.supplement_reason}",
                result_ids=[
                    r.citing_work_id for r in updated_plan.supplement_sample
                ],
            )

        for row in plan_state.sampling_plans[tid].supplement_sample:
            supp_pairs.append((tid, row))

    if supp_pairs:
        await run_edge_batch(
            plan_state=plan_state,
            pairs_to_run=supp_pairs,
            store=store,
            gateway=gateway,
            honor_registry=honor_registry,
            allow_pdf_network=allow_pdf_network,
            acq_coordinator=acq_coordinator,
            outcomes_by_edge=outcomes_by_edge,
            short_doc_char_threshold=short_doc_char_threshold,
            max_anchor_previews_override=max_anchor_previews_override,
            static_equal_budget_tokens=static_equal_budget_tokens,
            allow_exploration_tools=allow_exploration_tools,
            enable_l3_semantic_checks=enable_l3_semantic_checks,
            enable_l4_verifier=enable_l4_verifier,
            session_get=session_get,
        )
    return outcomes_by_edge


async def synthesize_and_export(
    *,
    plan_state: FrozenStudyPlan,
    outcomes_by_edge: dict[str, EdgeInvestigationOutcome],
    output_root: Path,
    store: StudyStore,
    gateway: OpenAICompatibleGateway,
    honor_registry: HonorAuditRegistry,
    forbidden_secrets: Sequence[str] = (),
    enable_l4_verifier: bool = True,
    extra_manifest_meta: dict[str, Any] | None = None,
) -> StudyRunSummary:
    """Stage 4 (`synthesize_and_export`): Aggregate records, validate synthesis, & atomically export 7 files."""
    study_id = plan_state.study_id
    contract = plan_state.contract
    selection_plan = plan_state.selection_plan

    ordered_edges: list[CitationEdge] = []
    all_evidences: dict[str, Evidence] = {}
    all_claims: list[Claim] = []
    all_attrs: list[PersonAttribution] = []
    all_report_items: list[ReportItem] = []

    for tid in selection_plan.selected_work_ids:
        for ev in plan_state.target_evs_by_target.get(tid, []):
            all_evidences[ev.evidence_id] = ev
        s_plan = plan_state.sampling_plans[tid]
        for s_row in [*s_plan.initial_sample, *s_plan.supplement_sample]:
            eid = f"edge:{tid}<-{s_row.citing_work_id}"
            out = outcomes_by_edge[eid]
            ordered_edges.append(out.edge)
            for ev in out.evidence:
                all_evidences[ev.evidence_id] = ev
            all_claims.extend(out.claims)
            all_attrs.extend(out.attributions)
            all_report_items.extend(out.report_items)

    pol = PublicationPolicy(
        require_l4_for_strong_claims=enable_l4_verifier,
        enforce_semantics_projection_consistency=True,
    )
    interim_pub = evaluate(
        all_claims,
        list(all_evidences.values()),
        pol,
        attributions=all_attrs,
        edges=ordered_edges,
        versions=list(plan_state.versions_map.values()),
    )
    pub_claims_by_tid: dict[str, list[Claim]] = {}
    edge_to_tid = {e.edge_id: e.target_work_id for e in ordered_edges}
    for c in interim_pub.claims:
        if c.status == "published":
            pub_claims_by_tid.setdefault(edge_to_tid[c.edge_id], []).append(c)

    for tid in selection_plan.selected_work_ids:
        t_work = plan_state.works_map[tid]
        t_pub_claims = pub_claims_by_tid.get(tid, [])
        fallback_txt = build_deterministic_fallback_synthesis(
            t_work, t_pub_claims
        )
        if not t_pub_claims:
            all_report_items.append(
                ReportItem(
                    item_id=f"item:synthesis:{tid}",
                    target_work_id=tid,
                    kind="limitation_notice",
                    text=fallback_txt,
                    evidence_ids=[
                        ev.evidence_id
                        for ev in plan_state.target_evs_by_target.get(tid, [])
                    ],
                    status="fallback",
                    reason="no_published_claims_deterministic_notice",
                )
            )
            continue

        synth_payload = {
            "representative_title": t_work.title,
            "approved_claims_count": len(t_pub_claims),
            "approved_claims": [
                {
                    "claim_id": c.claim_id,
                    "action": c.action,
                    "scope": c.scope,
                    "sentiment": c.sentiment,
                    "text": c.text,
                }
                for c in t_pub_claims
            ],
        }
        syn_res = await gateway.invoke_json(
            study_id=study_id,
            step_id=f"synthesis:{tid}",
            role="report_synthesizer",
            messages=[
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Summarize ONLY the approved claims below in 1-2 concise Chinese sentences "
                        "and return ONLY JSON {\"summary_zh\": \"...\"}:\n\n"
                        + json.dumps(synth_payload, ensure_ascii=False, indent=2)
                    ),
                },
            ],
            response_model=_SynthesisDraft,
            max_tokens=400,
        )
        chosen_text = fallback_txt
        is_fallback = True
        if syn_res.ok and syn_res.parsed is not None:
            valid_syn, _why = validate_synthesis_observation(
                syn_res.parsed.summary_zh, t_pub_claims
            )
            if valid_syn:
                chosen_text = syn_res.parsed.summary_zh.strip()
                is_fallback = False

        all_report_items.append(
            ReportItem(
                item_id=f"item:synthesis:{tid}",
                target_work_id=tid,
                kind="synthesis_observation",
                text=chosen_text,
                claim_ids=[c.claim_id for c in t_pub_claims],
                status="fallback" if is_fallback else "published",
                reason=(
                    "deterministic_fallback"
                    if is_fallback
                    else "validated_llm_synthesis"
                ),
            )
        )

    final_pub = evaluate(
        all_claims,
        list(all_evidences.values()),
        pol,
        attributions=all_attrs,
        report_items=all_report_items,
        edges=ordered_edges,
        versions=list(plan_state.versions_map.values()),
    )
    fallback_ids = {
        ri.item_id for ri in all_report_items if ri.status == "fallback"
    }
    for ri in final_pub.report_items:
        if ri.item_id in fallback_ids and ri.status == "published":
            ri.status = "fallback"

    snapshot_id = datetime.now(timezone.utc).strftime("snap_%Y%m%dT%H%M%SZ")
    events_all = store.list_events(study_id)
    budget_snap = store.get_budget_snapshot(study_id)

    snap_dir = export_frozen_snapshot(
        output_root=output_root,
        study_id=study_id,
        snapshot_id=snapshot_id,
        git_commit=_current_git_commit(),
        git_dirty=_current_git_dirty(),
        upstream_run_ids=plan_state.upstream_run_ids,
        prompt_sha256=_prompt_bundle_sha256(),
        prompt_components_sha256=_prompt_components_sha256(),
        contract=contract,
        selection_plan=selection_plan,
        contributions=[
            c
            for tid in selection_plan.selected_work_ids
            for c in plan_state.contribs_by_target.get(tid, [])
        ],
        sampling_plans=plan_state.sampling_plans,
        upstream_index_totals=plan_state.upstream_totals,
        works=list(plan_state.works_map.values()),
        versions=list(plan_state.versions_map.values()),
        edges=ordered_edges,
        evidences=list(all_evidences.values()),
        publication=final_pub,
        events=events_all,
        budget_used=budget_snap,
        honor_registry=honor_registry,
        forbidden_secrets=forbidden_secrets,
        identity_audits_by_edge={
            eid: out.identity_audit for eid, out in outcomes_by_edge.items()
        },
        extra_manifest_meta=extra_manifest_meta,
    )

    return StudyRunSummary(
        study_id=study_id,
        snapshot_id=snapshot_id,
        snapshot_dir=str(snap_dir),
        selected_work_ids=list(selection_plan.selected_work_ids),
        total_edges=len(ordered_edges),
        published_claims=len(final_pub.published_claim_ids),
        published_attributions=len(final_pub.published_attribution_ids),
    )


async def _run_study_pipeline(
    *,
    study_id: str,
    contract: StudyInputContract,
    output_root: Path,
    shared_dir: Path,
    source_mode: Literal["offline", "auto", "online"],
    allow_pdf_network: bool,
    gateway_client: Any | None = None,
    honor_registry: HonorAuditRegistry | None = None,
    short_doc_char_threshold: int = 75000,
    max_anchor_previews_override: int | None = None,
    static_equal_budget_tokens: int | None = None,
    allow_exploration_tools: bool = True,
    enable_l3_semantic_checks: bool = True,
    enable_l4_verifier: bool = True,
    extra_manifest_meta: dict[str, Any] | None = None,
) -> StudyRunSummary:
    if study_id in READONLY_HISTORICAL_STUDY_IDS:
        raise PermissionError(
            f"Historical study_id {study_id!r} is permanently read-only and must never be overwritten."
        )
    active_honor_registry = honor_registry or load_honor_registry(
        contract.notable_scholar_policy.honor_registry_path
    )
    study_dir = output_root / study_id
    study_dir.mkdir(parents=True, exist_ok=True)
    store = StudyStore(study_dir / "study.sqlite3")
    store.init_or_load_study(study_id, contract)

    if os.getenv("PYTHON_DOTENV_DISABLED") != "1" and os.getenv("AGENT_OFFLINE_ONLY") != "1":
        load_dotenv(REPO_ROOT / ".env", interpolate=False)
    api_key_val = os.getenv(contract.model.api_key_env, "")
    forbidden_secrets = (api_key_val,) if api_key_val else ()

    gateway = OpenAICompatibleGateway(
        contract.model, store, client=gateway_client
    )
    try:
        plan_state = freeze_study_plan(
            study_id=study_id,
            contract=contract,
            store=store,
            shared_dir=shared_dir,
            source_mode=source_mode,
            allow_pdf_network=allow_pdf_network,
            honor_registry=active_honor_registry,
        )
        acq_coordinator = MaterialAcquisitionCoordinator(cache_dir=CACHE)
        initial_pairs = [
            (tid, row)
            for tid in plan_state.selection_plan.selected_work_ids
            for row in plan_state.sampling_plans[tid].initial_sample
        ]
        outcomes_by_edge = await run_edge_batch(
            plan_state=plan_state,
            pairs_to_run=initial_pairs,
            store=store,
            gateway=gateway,
            honor_registry=active_honor_registry,
            allow_pdf_network=allow_pdf_network,
            acq_coordinator=acq_coordinator,
            short_doc_char_threshold=short_doc_char_threshold,
            max_anchor_previews_override=max_anchor_previews_override,
            static_equal_budget_tokens=static_equal_budget_tokens,
            allow_exploration_tools=allow_exploration_tools,
            enable_l3_semantic_checks=enable_l3_semantic_checks,
            enable_l4_verifier=enable_l4_verifier,
        )
        await run_supplement_pass(
            plan_state=plan_state,
            outcomes_by_edge=outcomes_by_edge,
            store=store,
            gateway=gateway,
            honor_registry=active_honor_registry,
            allow_pdf_network=allow_pdf_network,
            acq_coordinator=acq_coordinator,
            short_doc_char_threshold=short_doc_char_threshold,
            max_anchor_previews_override=max_anchor_previews_override,
            static_equal_budget_tokens=static_equal_budget_tokens,
            allow_exploration_tools=allow_exploration_tools,
            enable_l3_semantic_checks=enable_l3_semantic_checks,
            enable_l4_verifier=enable_l4_verifier,
        )
        return await synthesize_and_export(
            plan_state=plan_state,
            outcomes_by_edge=outcomes_by_edge,
            output_root=output_root,
            store=store,
            gateway=gateway,
            honor_registry=active_honor_registry,
            forbidden_secrets=forbidden_secrets,
            enable_l4_verifier=enable_l4_verifier,
            extra_manifest_meta=extra_manifest_meta,
        )
    finally:
        await gateway.aclose()


def execute(
    config_path: Path | str,
    *,
    study_id: str | None = None,
    output_root: Path | str | None = None,
    shared_dir: Path | str = DEFAULT_SHARED_DIR,
    source_mode: Literal["offline", "auto", "online"] = "auto",
    allow_pdf_network: bool = True,
    overrides: dict[str, Any] | None = None,
    gateway_client: Any | None = None,
    experiment_mode: Literal[
        "fixed_window",
        "equal_budget_window",
        "autonomous_no_verifier",
        "full_agent",
    ] = "full_agent",
    equal_budget_tokens: int | None = None,
) -> StudyRunSummary:
    """Synchronous entrypoint for `python -m agent run --config ...`."""
    from .experiments import resolve_experiment_mode_kwargs

    contract = load_study_input(config_path, overrides=overrides)
    exp_kw = resolve_experiment_mode_kwargs(
        experiment_mode, equal_budget_tokens=equal_budget_tokens
    )
    default_prefix = (
        "study" if experiment_mode == "full_agent" else f"exp_{experiment_mode}"
    )
    resolved_study_id = study_id or datetime.now(timezone.utc).strftime(
        f"{default_prefix}_%Y%m%dT%H%M%SZ"
    )
    # Automatically isolate non-default experimental outputs unless `output_root` was explicitly passed!
    resolved_out_root = (
        Path(output_root)
        if output_root is not None
        else (
            DEFAULT_OUTPUTS_DIR
            if experiment_mode == "full_agent"
            else (DEFAULT_OUTPUTS_DIR / "experiments")
        )
    )
    return asyncio.run(
        _run_study_pipeline(
            study_id=resolved_study_id,
            contract=contract,
            output_root=resolved_out_root,
            shared_dir=Path(shared_dir),
            source_mode=source_mode,
            allow_pdf_network=allow_pdf_network and (source_mode != "offline"),
            gateway_client=gateway_client,
            short_doc_char_threshold=exp_kw["short_doc_char_threshold"],
            max_anchor_previews_override=exp_kw["max_anchor_previews_override"],
            static_equal_budget_tokens=exp_kw["static_equal_budget_tokens"],
            allow_exploration_tools=exp_kw["allow_exploration_tools"],
            enable_l3_semantic_checks=exp_kw["enable_l3_semantic_checks"],
            enable_l4_verifier=exp_kw["enable_l4_verifier"],
            extra_manifest_meta=(
                exp_kw["extra_manifest_meta"]
                if experiment_mode != "full_agent"
                else None
            ),
        )
    )


def resume(
    study_id: str,
    *,
    output_root: Path | str = DEFAULT_OUTPUTS_DIR,
    shared_dir: Path | str = DEFAULT_SHARED_DIR,
    source_mode: Literal["offline", "auto", "online"] = "auto",
    allow_pdf_network: bool = True,
    gateway_client: Any | None = None,
) -> StudyRunSummary:
    """Resume an existing `study_id` from its persisted SQLite contract & completed edge states."""
    if study_id in READONLY_HISTORICAL_STUDY_IDS:
        raise PermissionError(
            f"Historical study_id {study_id!r} is permanently read-only and must never be resumed/overwritten."
        )
    db_path = Path(output_root) / study_id / "study.sqlite3"
    if not db_path.is_file():
        raise FileNotFoundError(f"Study database not found: {db_path}")
    store = StudyStore(db_path)
    conn = store._connect()
    try:
        row = conn.execute(
            "SELECT input_contract_json FROM studies WHERE study_id = ?",
            (study_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Study {study_id!r} missing from studies table")
        contract = StudyInputContract.model_validate_json(
            row["input_contract_json"]
        )
    finally:
        conn.close()

    return asyncio.run(
        _run_study_pipeline(
            study_id=study_id,
            contract=contract,
            output_root=Path(output_root),
            shared_dir=Path(shared_dir),
            source_mode=source_mode,
            allow_pdf_network=allow_pdf_network and (source_mode != "offline"),
            gateway_client=gateway_client,
        )
    )


def replay(
    study_id: str,
    snapshot_id: str,
    *,
    offline: bool = True,
    output_root: Path | str = DEFAULT_OUTPUTS_DIR,
    honor_registry: HonorAuditRegistry | None = None,
    verify_pdf_slices: bool = False,
    cache_dir: Path | str = CACHE,
) -> ReplayVerificationSummary:
    """Strictly offline replay (`python -m agent replay --study ... --snapshot ... --offline`).

    Re-validates all manifest hashes and foreign keys, blocks socket connections when
    `offline=True`, recomputes L5 publication and coverage statistics from the frozen archive,
    and asserts exact reproduction of published conclusions and statistics.
    """
    snap_dir = Path(output_root) / study_id / "agent" / snapshot_id
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"Snapshot directory not found: {snap_dir}")

    orig_create_conn = socket.create_connection

    def _blocked_conn(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Network access is strictly prohibited during offline replay")

    if offline:
        socket.create_connection = _blocked_conn  # type: ignore[assignment]

    try:
        validate_snapshot_directory(snap_dir)
        inp_json = json.loads(
            (snap_dir / "input.json").read_text(encoding="utf-8")
        )
        inp_contract = StudyInputContract.model_validate(inp_json["contract"])
        active_honor_registry = honor_registry or load_honor_registry(
            inp_contract.notable_scholar_policy.honor_registry_path
        )
        sel_json = json.loads(
            (snap_dir / "selection.json").read_text(encoding="utf-8")
        )
        ev_json = json.loads(
            (snap_dir / "evidence.json").read_text(encoding="utf-8")
        )
        events_json = json.loads(
            (snap_dir / "events.json").read_text(encoding="utf-8")
        )
        cov_json = json.loads(
            (snap_dir / "coverage.json").read_text(encoding="utf-8")
        )

        ev_bundle = EvidenceBundleExport.model_validate(ev_json)
        archived_events = [
            AgentEvent.model_validate(e)
            for e in (events_json.get("events") or [])
        ]
        selection_plan = RepresentativeSelectionPlan.model_validate(
            sel_json["selection_plan"]
        )
        sampling_plans = {
            tid: TargetCitationSamplingPlan.model_validate(sp)
            for tid, sp in (sel_json.get("sampling_plans") or {}).items()
        }
        upstream_totals = {
            r["target_work_id"]: r["funnel"]["upstream_index_total"]
            for r in cov_json.get("per_representative_work", [])
        }

        archived_pub_claims = [
            c.claim_id for c in ev_bundle.claims if c.status == "published"
        ]
        archived_pub_attrs = [
            a.attribution_id
            for a in ev_bundle.attributions
            if a.status == "published"
        ]
        archived_pub_items = [
            r.item_id
            for r in ev_bundle.report_items
            if r.status in {"published", "fallback"}
        ]

        # Recompute L5 publication from scratch offline (enforcing F3 projection invariant on all post-F3 studies)
        recomputed_pub = evaluate(
            ev_bundle.claims,
            ev_bundle.evidence,
            PublicationPolicy(
                require_l4_for_strong_claims=True,
                enforce_semantics_projection_consistency=(
                    study_id not in READONLY_HISTORICAL_STUDY_IDS
                ),
            ),
            attributions=ev_bundle.attributions,
            report_items=ev_bundle.report_items,
            edges=ev_bundle.edges,
            versions=ev_bundle.versions,
        )

        if recomputed_pub.published_claim_ids != archived_pub_claims:
            raise ValueError(
                f"Replay published claims mismatch: recomputed={recomputed_pub.published_claim_ids} "
                f"vs archived={archived_pub_claims}"
            )
        if recomputed_pub.published_attribution_ids != archived_pub_attrs:
            raise ValueError(
                f"Replay published attributions mismatch: recomputed={recomputed_pub.published_attribution_ids} "
                f"vs archived={archived_pub_attrs}"
            )
        if recomputed_pub.published_report_item_ids != archived_pub_items:
            raise ValueError(
                f"Replay report_items mismatch: recomputed={recomputed_pub.published_report_item_ids} "
                f"vs archived={archived_pub_items}"
            )

        works_map = {w.work_id: w for w in ev_bundle.works}
        has_extended_cov = "stratified_fact_summary" in cov_json
        archived_catalogs = (
            (cov_json.get("identity_catalog_audit") or {}).get(
                "checked_catalogs"
            )
            if not has_extended_cov
            else None
        )
        recomputed_cov = compute_coverage_summary(
            study_id=study_id,
            snapshot_id=snapshot_id,
            selected_target_ids=selection_plan.selected_work_ids,
            works_map=works_map,
            sampling_plans=sampling_plans,
            upstream_index_totals=upstream_totals,
            edges=ev_bundle.edges,
            publication=recomputed_pub,
            honor_registry=active_honor_registry,
            versions=ev_bundle.versions,
            evidences=ev_bundle.evidence,
            events=archived_events,
            include_extended_metrics=has_extended_cov,
            checked_catalogs_override=archived_catalogs,
        )
        cov_match = recomputed_cov == cov_json
        if not cov_match:
            raise ValueError("Recomputed coverage.json differs from archived snapshot")

        pdf_audit_res: SnapshotPdfAuditResult | None = None
        if verify_pdf_slices:
            pdf_audit_res = verify_snapshot_pdf_slices(
                study_id,
                snapshot_id,
                output_root=output_root,
                cache_dir=cache_dir,
                strict=True,
                offline=offline,
            )

        return ReplayVerificationSummary(
            study_id=study_id,
            snapshot_id=snapshot_id,
            offline_enforced=offline,
            manifest_valid=True,
            published_claim_ids=recomputed_pub.published_claim_ids,
            published_attribution_ids=recomputed_pub.published_attribution_ids,
            published_report_item_ids=recomputed_pub.published_report_item_ids,
            coverage_matches_snapshot=cov_match,
            pdf_audit=pdf_audit_res,
        )
    finally:
        if offline:
            socket.create_connection = orig_create_conn  # type: ignore[assignment]
