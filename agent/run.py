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

from .audit import (
    SnapshotPdfAuditResult,
    verify_snapshot_pdf_slices,
)
from .gateway import OpenAICompatibleGateway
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


def _prompt_bundle_sha256() -> str:
    joined = "\n---\n".join(
        [EXPLORER_SYSTEM_PROMPT, L4_DEBIASED_SYSTEM_PROMPT, SYNTHESIS_SYSTEM_PROMPT]
    )
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


_AUTHORIZED_OPEN_PDF_HOSTS: frozenset[str] = frozenset(
    {
        "aclanthology.org",
        "www.aclweb.org",
        "aclweb.org",
        "arxiv.org",
        "www.isca-archive.org",
        "isca-archive.org",
        "proceedings.neurips.cc",
        "hal.science",
        "openreview.net",
        "proceedings.mlr.press",
        "raw.githubusercontent.com",
        "openaccess.thecvf.com",
    }
)


def resolve_authorized_open_pdf_url(raw_url: str | None) -> str | None:
    """Normalize known legal open-access PDF links (extending A's ACL/arXiv helper with ISCA/NeurIPS/HAL)."""
    if not raw_url:
        return None
    base = public_url(raw_url)
    if base:
        return base
    try:
        parts = urlsplit(raw_url.strip())
    except ValueError:
        return None
    if parts.scheme not in {"https", "http"}:
        return None
    host = parts.netloc.lower()
    if host not in _AUTHORIZED_OPEN_PDF_HOSTS:
        return None
    path_str = parts.path
    if host == "arxiv.org" and path_str.startswith("/abs/"):
        path_str = "/pdf/" + path_str[len("/abs/") :]
    normalized_scheme = "https"
    return f"{normalized_scheme}://{host}{path_str}" + (
        f"?{parts.query}" if parts.query else ""
    )


def fetch_or_locate_authorized_pdf(
    raw_url: str | None,
    *,
    allow_network: bool,
    store: StudyStore,
    study_id: str,
    cache_dir: Path = CACHE,
) -> tuple[Path | None, str, str | None]:
    """Locate cached PDF or download from an authorized open host within fulltext budget."""
    if not raw_url:
        return None, "no_link", None
    norm_url = resolve_authorized_open_pdf_url(raw_url)
    if not norm_url:
        return None, "unsupported_source", None

    # Check both normalized URL hash and raw URL hash in cache
    candidates = [norm_url]
    if raw_url != norm_url:
        candidates.append(raw_url)
    for u in candidates:
        cpath = cache_dir / (hashlib.sha256(u.encode("utf-8")).hexdigest() + ".pdf")
        if cpath.is_file() and cpath.read_bytes()[:5] == b"%PDF-":
            return cpath, "ok", u

    if not allow_network:
        return None, "not_cached", norm_url

    if not store.record_fulltext_or_external_usage(study_id, fulltext_delta=1):
        return None, "outside_budget", norm_url

    # Up to 2 attempts (initial + 1 transient backoff retry on timeout / connection reset / 429 / 5xx)
    for attempt in (1, 2):
        if attempt > 1:
            time.sleep(1.5)
        try:
            t0 = time.monotonic()
            with requests.get(
                norm_url,
                timeout=(10, 30),
                allow_redirects=True,
                stream=True,
                headers={"User-Agent": "SJTU-NLP-ScholarCitationAgent/1.0"},
            ) as resp:
                if resp.status_code in {429, 500, 502, 503, 504}:
                    if attempt == 1:
                        continue
                    return None, "download_failed", norm_url
                if resp.status_code != 200:
                    return None, "download_failed", norm_url
                buf = bytearray()
                timed_out = False
                too_large = False
                for chunk in resp.iter_content(65536):
                    if time.monotonic() - t0 > 45.0:
                        timed_out = True
                        break
                    buf.extend(chunk)
                    if len(buf) > 25 * 1024 * 1024:
                        too_large = True
                        break
                if too_large:
                    return None, "download_failed", norm_url
                if timed_out or not bytes(buf).startswith(b"%PDF-"):
                    if attempt == 1:
                        continue
                    return None, "download_failed", norm_url
            cache_dir.mkdir(parents=True, exist_ok=True)
            dest = cache_dir / (
                hashlib.sha256(norm_url.encode("utf-8")).hexdigest() + ".pdf"
            )
            dest.write_bytes(bytes(buf))
            return dest, "ok", norm_url
        except requests.RequestException:
            if attempt == 1:
                continue
            return None, "download_failed", norm_url
        except Exception:
            return None, "download_failed", norm_url
    return None, "download_failed", norm_url


def _infer_version_id(work_id: str, url: str | None, year: int | None) -> str:
    if url:
        arxiv_m = re.search(r"arxiv\.org/pdf/(\d{4}\.\d{4,5}(?:v\d+)?)", url)
        if arxiv_m:
            return f"arXiv:{arxiv_m.group(1)}"
        acl_m = re.search(r"aclanthology\.org/([A-Za-z0-9._\-]+)\.pdf", url)
        if acl_m:
            return f"acl:{acl_m.group(1)}"
        isca_m = re.search(r"isca-archive\.org/([^/]+/[^/]+)\.pdf", url)
        if isca_m:
            return f"isca:{isca_m.group(1)}"
    return f"ver:{work_id}:{year or 'unknown'}"


def _year_date_range(year: int | None) -> DateRange:
    if isinstance(year, int) and 1800 <= year <= 2200:
        return DateRange(
            date_from=f"{year:04d}-01-01",
            date_to=f"{year:04d}-12-31",
            date_basis="year_bound",
        )
    return DateRange()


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
) -> StudyRunSummary:
    active_honor_registry = honor_registry or load_honor_registry(
        contract.notable_scholar_policy.honor_registry_path
    )
    study_dir = output_root / study_id
    study_dir.mkdir(parents=True, exist_ok=True)
    store = StudyStore(study_dir / "study.sqlite3")
    store.init_or_load_study(study_id, contract)

    load_dotenv(REPO_ROOT / ".env", interpolate=False)
    api_key_val = os.getenv(contract.model.api_key_env, "")
    forbidden_secrets = (api_key_val,) if api_key_val else ()

    gateway = OpenAICompatibleGateway(
        contract.model, store, client=gateway_client
    )
    try:
        # ------------------------------------------------------------------
        # Step 1: Load or Freeze Selection Plan, Contributions, & Initial Sample
        # ------------------------------------------------------------------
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
        upstream_run_ids: list[str] = [
            f"git:c4584dc:data/shared/candidates.json"
        ]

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
                citing_rows_by_target[tid] = {
                    r["id"]: r for r in cr_raw["rows"]
                }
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

            raw_candidates_by_id = {
                r["id"]: r for r in auth_obs.returned_works
            }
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

            # Extract contributions & recall citations per representative work (seed-isolated ScholarTools!)
            per_seed_limit = min(
                100, contract.citation_sampling.per_seed_query_limit
            )
            for tid in selection_plan.selected_work_ids:
                t_raw = raw_candidates_by_id[tid]
                t_work = _paper_dict_to_work(t_raw, role="target")
                works_map[tid] = t_work
                store.upsert_record(
                    study_id, "work", tid, t_work.model_dump(mode="json")
                )

                t_pdf_path, _, t_resolved_url = fetch_or_locate_authorized_pdf(
                    t_raw.get("pdf_url"),
                    allow_network=allow_pdf_network,
                    store=store,
                    study_id=study_id,
                )
                t_doc: ParsedDocumentIndex | None = None
                _, _, t_pub_range = extract_pdf_version_and_date(
                    None,
                    source_url=t_resolved_url or t_raw.get("pdf_url"),
                    fallback_year=t_work.year,
                )
                if t_pdf_path is not None:
                    t_ver_id = _infer_version_id(
                        tid, t_resolved_url, t_work.year
                    )
                    try:
                        _, t_doc = load_pdf_into_snapshot_and_index(
                            t_pdf_path,
                            work_id=tid,
                            version_id=t_ver_id,
                            expected_title=t_work.title.split(":", 1)[0],
                            source_url=t_resolved_url,
                        )
                        t_ref_vid, t_vlabel, t_pub_range = extract_pdf_version_and_date(
                            t_doc,
                            source_url=t_resolved_url,
                            fallback_year=t_work.year,
                        )
                        if t_ref_vid and t_ref_vid != t_ver_id:
                            t_ver_id = t_ref_vid
                            t_doc = t_doc.model_copy(update={"version_id": t_ver_id})
                        t_ver = WorkVersion(
                            version_id=t_ver_id,
                            work_id=tid,
                            version_label=t_vlabel,
                            date_range=t_pub_range,
                            publication_stage="published",
                            source_url=t_resolved_url,
                        )
                        versions_map[t_ver_id] = t_ver
                        store.upsert_record(
                            study_id,
                            "version",
                            t_ver_id,
                            t_ver.model_dump(mode="json"),
                        )
                    except Exception:
                        t_doc = None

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

                # Seed-isolated ScholarTools instance with pdf_limit=0 (`用 pdf_limit=0 先抓元数据，冻结后定向取文`)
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
                    upstream_run_ids.append(
                        f"git:c4584dc:data/shared/{tid}.json"
                    )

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

                s_plan = sample_citations_for_target(
                    target_work=t_work,
                    contributions=contribs,
                    raw_citing_rows=cit_obs.returned_citing,
                    shared_snippets_by_citing=shared_snippets or None,
                    contract=contract,
                    honor_registry=active_honor_registry,
                )
                sampling_plans[tid] = s_plan
                store.upsert_record(
                    study_id,
                    "sampling_plan",
                    tid,
                    s_plan.model_dump(mode="json"),
                )

        # ------------------------------------------------------------------
        # Step 2: Helper to Investigate a Sampled Pair (Resume-Aware + Bounded Concurrency)
        # ------------------------------------------------------------------
        sem = asyncio.Semaphore(contract.budget.concurrency)
        outcomes_by_edge: dict[str, EdgeInvestigationOutcome] = {}
        for saved_out in store.list_records(study_id, "edge_outcome"):
            out_obj = EdgeInvestigationOutcome.model_validate(saved_out)
            outcomes_by_edge[out_obj.edge.edge_id] = out_obj

        scholar_names = [
            contract.disambiguation.primary_name,
            *contract.disambiguation.english_names,
        ]

        async def _process_sampled_row(
            tid: str, s_row: SampledCitationRow
        ) -> EdgeInvestigationOutcome:
            cid = s_row.citing_work_id
            edge_id = f"edge:{tid}<-{cid}"
            if edge_id in outcomes_by_edge:
                return outcomes_by_edge[edge_id]

            async with sem:
                t_work = works_map[tid]
                raw_c = citing_rows_by_target.get(tid, {}).get(cid) or {
                    "id": cid,
                    "title": s_row.title,
                    "authors": s_row.authors,
                    "year": s_row.year,
                    "pdf_url": s_row.pdf_url,
                    "checked_url": s_row.checked_url,
                    "status": s_row.upstream_status,
                }
                if cid not in works_map:
                    c_work = _paper_dict_to_work(raw_c, role="citing")
                    works_map[cid] = c_work
                    store.upsert_record(
                        study_id, "work", cid, c_work.model_dump(mode="json")
                    )
                else:
                    c_work = works_map[cid]

                t_vers_for_tid = [
                    v for v in versions_map.values() if v.work_id == tid
                ]
                t_range = (
                    t_vers_for_tid[0].date_range
                    if t_vers_for_tid
                    else _year_date_range(t_work.year)
                )
                raw_c_url = raw_c.get("checked_url") or raw_c.get("pdf_url")
                _, _, c_range = extract_pdf_version_and_date(
                    None, source_url=raw_c_url, fallback_year=c_work.year
                )
                overlap = classify_author_overlap(t_work, c_work, scholar_names)

                pdf_path, access_status, resolved_url = await asyncio.to_thread(
                    fetch_or_locate_authorized_pdf,
                    raw_c_url,
                    allow_network=allow_pdf_network,
                    store=store,
                    study_id=study_id,
                )

                reg_docs: dict[str, ParsedDocumentIndex] = {}
                reg_vers: dict[str, WorkVersion] = {}
                stop_override: str | None = None
                bound_ref_texts: list[str] = []

                if pdf_path is not None:
                    ver_id = _infer_version_id(cid, resolved_url, c_work.year)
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
                    try:
                        snap, doc_idx = await asyncio.to_thread(
                            load_pdf_into_snapshot_and_index,
                            pdf_path,
                            work_id=cid,
                            version_id=ver_id,
                            expected_title=c_work.title,
                            source_url=resolved_url,
                            byline_authors=c_work.authors,
                            excluded_markers=excluded,
                        )
                        if snap.identity.status == "title_mismatch":
                            access_status = "parse_failed"
                            stop_override = "parse_failed:title_mismatch"
                        else:
                            ref_vid, v_label, c_range = extract_pdf_version_and_date(
                                doc_idx,
                                source_url=resolved_url,
                                fallback_year=c_work.year,
                            )
                            if ref_vid and ref_vid != ver_id:
                                ver_id = ref_vid
                                doc_idx = doc_idx.model_copy(
                                    update={"version_id": ver_id}
                                )
                            t_bind_preview = bind_target_references(
                                doc_idx, target_work=t_work
                            )
                            rmap_preview = doc_idx.reference_map()
                            bound_ref_texts = [
                                rmap_preview[rid].text
                                for rid in t_bind_preview.matched_entry_ids
                                if rid in rmap_preview
                            ]
                            reg_docs[ver_id] = doc_idx
                            v_obj = WorkVersion(
                                version_id=ver_id,
                                work_id=cid,
                                version_label=v_label,
                                date_range=c_range,
                                publication_stage=(
                                    "preprint"
                                    if "arxiv:" in ver_id.lower()
                                    else "published"
                                ),
                                source_url=resolved_url,
                            )
                            reg_vers[ver_id] = v_obj
                            versions_map[ver_id] = v_obj
                            store.upsert_record(
                                study_id,
                                "version",
                                ver_id,
                                v_obj.model_dump(mode="json"),
                            )
                    except Exception as exc:
                        access_status = "parse_failed"
                        stop_override = f"parse_failed:{type(exc).__name__}"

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
                    contributions=contribs_by_target.get(tid, []),
                    target_evidences=target_evs_by_target.get(tid, []),
                    registered_docs=reg_docs,
                    registered_versions=reg_vers,
                    gateway=gateway,
                    store=store,
                    honor_registry=active_honor_registry,
                    excluded_scholar_names=scholar_names,
                    soft_rounds=contract.budget.soft_exploration_rounds_per_edge,
                    hard_max_rounds=contract.budget.hard_max_rounds_per_edge,
                )
                outcomes_by_edge[edge_id] = outcome
                store.upsert_record(
                    study_id,
                    "edge_outcome",
                    edge_id,
                    outcome.model_dump(mode="json"),
                )
                return outcome

        # Execute initial sample for each representative work
        for tid in selection_plan.selected_work_ids:
            s_plan = sampling_plans[tid]
            await asyncio.gather(
                *(_process_sampled_row(tid, row) for row in s_plan.initial_sample)
            )

        # ------------------------------------------------------------------
        # Step 3: Coverage Audit & Recorded 1-Round Supplement (`<= 3` pairs/work)
        # ------------------------------------------------------------------
        for tid in selection_plan.selected_work_ids:
            s_plan = sampling_plans[tid]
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
                            works_map=works_map,
                            versions_map=versions_map,
                            ev_map=ev_init_map,
                            active_evidence_ids=set(
                                out_init.publication.active_evidence_ids
                            ),
                            edge_claims=out_init.publication.claims,
                            edge_attributions=out_init.publication.attributions,
                        )
                    )
                supp_diag = compute_supplement_diagnostic(tid, init_fact_rows)
                updated_plan = decide_one_round_supplement(
                    s_plan,
                    attributable_verified_count=supp_diag.attributable_published_edges_count,
                    max_supplement=contract.citation_sampling.max_supplement_pairs_per_work,
                )
                sampling_plans[tid] = updated_plan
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

            if sampling_plans[tid].supplement_sample:
                await asyncio.gather(
                    *(
                        _process_sampled_row(tid, row)
                        for row in sampling_plans[tid].supplement_sample
                    )
                )

        # ------------------------------------------------------------------
        # Step 4: Aggregate All Records, Generate Validated Synthesis, & Export Snapshot
        # ------------------------------------------------------------------
        ordered_edges: list[CitationEdge] = []
        all_evidences: dict[str, Evidence] = {}
        all_claims: list[Claim] = []
        all_attrs: list[PersonAttribution] = []
        all_report_items: list[ReportItem] = []

        for tid in selection_plan.selected_work_ids:
            for ev in target_evs_by_target.get(tid, []):
                all_evidences[ev.evidence_id] = ev
            s_plan = sampling_plans[tid]
            for s_row in [*s_plan.initial_sample, *s_plan.supplement_sample]:
                eid = f"edge:{tid}<-{s_row.citing_work_id}"
                out = outcomes_by_edge[eid]
                ordered_edges.append(out.edge)
                for ev in out.evidence:
                    all_evidences[ev.evidence_id] = ev
                all_claims.extend(out.claims)
                all_attrs.extend(out.attributions)
                all_report_items.extend(out.report_items)

        # Pre-evaluate claims & attributions so synthesis only references published claims
        pol = PublicationPolicy(require_l4_for_strong_claims=True)
        interim_pub = evaluate(
            all_claims,
            list(all_evidences.values()),
            pol,
            attributions=all_attrs,
            edges=ordered_edges,
            versions=list(versions_map.values()),
        )
        pub_claims_by_tid: dict[str, list[Claim]] = {}
        edge_to_tid = {e.edge_id: e.target_work_id for e in ordered_edges}
        for c in interim_pub.claims:
            if c.status == "published":
                pub_claims_by_tid.setdefault(edge_to_tid[c.edge_id], []).append(c)

        for tid in selection_plan.selected_work_ids:
            t_work = works_map[tid]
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
                            for ev in target_evs_by_target.get(tid, [])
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
                            + json.dumps(
                                synth_payload, ensure_ascii=False, indent=2
                            )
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
            versions=list(versions_map.values()),
        )
        # Keep deterministic fallback status marker on fallback items that passed dependency checks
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
            upstream_run_ids=upstream_run_ids,
            prompt_sha256=_prompt_bundle_sha256(),
            contract=contract,
            selection_plan=selection_plan,
            contributions=[
                c
                for tid in selection_plan.selected_work_ids
                for c in contribs_by_target.get(tid, [])
            ],
            sampling_plans=sampling_plans,
            upstream_index_totals=upstream_totals,
            works=list(works_map.values()),
            versions=list(versions_map.values()),
            edges=ordered_edges,
            evidences=list(all_evidences.values()),
            publication=final_pub,
            events=events_all,
            budget_used=budget_snap,
            honor_registry=active_honor_registry,
            forbidden_secrets=forbidden_secrets,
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
    finally:
        await gateway.aclose()


def execute(
    config_path: Path | str,
    *,
    study_id: str | None = None,
    output_root: Path | str = DEFAULT_OUTPUTS_DIR,
    shared_dir: Path | str = DEFAULT_SHARED_DIR,
    source_mode: Literal["offline", "auto", "online"] = "auto",
    allow_pdf_network: bool = True,
    overrides: dict[str, Any] | None = None,
    gateway_client: Any | None = None,
) -> StudyRunSummary:
    """Synchronous entrypoint for `python -m agent run --config ...`."""
    contract = load_study_input(config_path, overrides=overrides)
    resolved_study_id = study_id or datetime.now(timezone.utc).strftime(
        "study_%Y%m%dT%H%M%SZ"
    )
    return asyncio.run(
        _run_study_pipeline(
            study_id=resolved_study_id,
            contract=contract,
            output_root=Path(output_root),
            shared_dir=Path(shared_dir),
            source_mode=source_mode,
            allow_pdf_network=allow_pdf_network and (source_mode != "offline"),
            gateway_client=gateway_client,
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

        # Recompute L5 publication from scratch offline
        recomputed_pub = evaluate(
            ev_bundle.claims,
            ev_bundle.evidence,
            PublicationPolicy(require_l4_for_strong_claims=True),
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
