"""Locked blind-set prediction (`predict-locked`) and deterministic gold evaluation (`evaluate-locked`) (`agent/blind_eval.py`).

Strict isolation & integrity invariants:
1. `predict_locked_blind_set` reads ONLY the frozen physical material lock (e.g., `blind_material_lock_27.json`),
   verifies its SHA-256 before and after execution, recursively rejects any payload containing
   `human_labels_populated=True` or populated `adjudicated_gold`, verifies zero dev-set overlap,
   verifies every readable PDF byte-for-byte against `locked_material.content_sha256`, and runs the
   sole authoritative `investigate_edge_clean` runner concurrently across readable items.
2. `evaluate_locked_predictions` refuses blank/unpopulated gold sheets, strictly validates 1-to-1
   `(edge_id, target_work_id, citing_work_id, version_id, content_sha256)` pairing, supports
   multi-claim optimal bipartite matching with page/interval evidence alignment, and marks
   zero-denominator metrics `"not_applicable"`.
"""
from __future__ import annotations

from .defaults import DEFAULT_STUDY_CONFIG_PATH

import asyncio
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal, Sequence

from pydantic import Field

from backend.storage import CACHE, ROOT as REPO_ROOT

from .audit import (
    DEFAULT_DEV_ISOLATION_PATH,
    check_blind_test_isolation,
    compute_agent_source_sha256,
    index_pdf_cache_by_sha256,
)
from .contracts import (
    CitationEdge,
    CitationSemantics,
    ClaimActionKind,
    Contribution,
    DateRange,
    Evidence,
    StrictModel,
    Work,
    WorkVersion,
    project_semantics_to_legacy,
)
from .honors import HonorAuditRegistry, load_honor_registry
from .ledger import StudyLedger
from .llm import LLMGateway
from .parser import ParsedPaperDocument, extract_version_and_date, parse_pdf_document
from .prompts import prompt_bundle_sha256, prompt_components_sha256
from .run import (
    build_gateway_config,
    current_git_commit,
    current_git_dirty,
    investigate_edge_clean,
)
from .selection import (
    classify_author_overlap,
    classify_chronology,
    extract_work_contributions_async,
    extract_work_contributions_deterministic,
)
from .sources import ScholarMaterialAdapter, load_study_input, paper_dict_to_work

ALL_CLAIM_ACTIONS: tuple[ClaimActionKind, ...] = (
    "adopt",
    "extend",
    "reuse_resource",
    "compare",
    "evaluate",
    "critique",
    "background",
    "mention",
)

PredictionPartitionKind = Literal[
    "development_predictions",
    "formal_study_predictions",
    "locked_blind_predictions",
]


class LockedBlindPredictionSummary(StrictModel):
    study_id: str
    prediction_partition: PredictionPartitionKind = "locked_blind_predictions"
    lock_manifest_path: str
    lock_manifest_sha256: str
    output_dir: str
    predictions_file: str
    manifest_file: str
    total_locked_items: int
    readable_evaluated_items: int
    coverage_loss_items: int
    dev_overlap_count: int
    published_claims_total: int
    abstained_readable_items: int
    git_commit: str
    git_dirty: bool
    agent_source_sha256: str
    prompt_bundle_sha256: str


class LockedBlindEvaluationReport(StrictModel):
    schema_version: int = 2
    prediction_partition: str
    study_id: str
    predictions_sha256: str
    gold_sha256: str
    annotation_schema: str
    gold_provenance: str
    total_locked_items: int
    readable_evaluated_items: int
    coverage_loss_items: int
    system_abstained_readable_items: int
    overall_action_metrics: dict[str, Any]
    overall_fine_semantics_metrics: dict[str, Any] = Field(default_factory=dict)
    fine_semantics_annotation_coverage: dict[str, Any] = Field(default_factory=dict)
    per_action_metrics: dict[str, dict[str, Any]]
    per_operation_metrics: dict[str, dict[str, Any]]
    citation_attribution_accuracy: dict[str, Any]
    target_attribution_accuracy: dict[str, Any] = Field(default_factory=dict)
    complete_evidence_chain_rate: dict[str, Any] = Field(default_factory=dict)
    structural_binding_completeness: dict[str, Any] = Field(default_factory=dict)
    evidence_alignment_metrics: dict[str, Any]
    evidence_granularity_breakdown: dict[str, int] = Field(default_factory=dict)
    span_or_quote_evidence_alignment_metrics: dict[str, Any] = Field(default_factory=dict)
    page_only_evidence_alignment_metrics: dict[str, Any] = Field(default_factory=dict)
    unsupported_claim_rate: dict[str, Any]
    false_rejection_rate: dict[str, Any]
    token_and_cost_metrics: dict[str, Any]
    per_item_pairing_and_matches: list[dict[str, Any]] = Field(default_factory=list)


def _paper_year_date_range(year: int | None) -> DateRange:
    if year is None:
        return DateRange(date_basis="unknown")
    return DateRange(date_from=f"{year:04d}-01-01", date_to=f"{year:04d}-12-31", date_basis="year_bound")


def _contains_human_gold_leak(obj: Any) -> bool:
    """Full-JSON recursive guard rejecting any file carrying populated human annotations."""
    if isinstance(obj, dict):
        if obj.get("human_labels_populated") is True:
            return True
        ag = obj.get("adjudicated_gold")
        if isinstance(ag, dict) and (ag.get("adjudicator_id") or ag.get("gold_claim_units")):
            return True
        return any(_contains_human_gold_leak(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_human_gold_leak(v) for v in obj)
    return False


async def _resolve_target_works_offline(
    target_work_ids: Sequence[str],
    *,
    author_id: str,
    shared_dir: Path,
    cache_dir: Path,
    sha_cache_idx: dict[str, Path],
    gateway: LLMGateway | None = None,
) -> dict[str, tuple[Work, DateRange, list[Contribution], list[Evidence]]]:
    """Load target work metadata & contributions strictly from local `data/shared` & `data/cache`."""
    candidates_file = shared_dir / "candidates.json"
    raw_by_id: dict[str, dict[str, Any]] = {}
    if candidates_file.is_file():
        cdata = json.loads(candidates_file.read_text(encoding="utf-8"))
        rows = (cdata.get("works") if cdata.get("works") is not None else cdata.get("papers")) if isinstance(cdata, dict) else cdata
        if isinstance(rows, list):
            for r in rows:
                if isinstance(r, dict) and r.get("id"):
                    raw_by_id[str(r["id"])] = r
    if not raw_by_id:
        adapter = ScholarMaterialAdapter(mode="shared", shared_dir=shared_dir)
        ap = adapter.get_author_papers(author_id, limit=100)
        for r in ap.get("works") or []:
            if isinstance(r, dict) and r.get("id"):
                raw_by_id[str(r["id"])] = r

    out: dict[str, tuple[Work, DateRange, list[Contribution], list[Evidence]]] = {}
    for tid in sorted(set(target_work_ids)):
        if tid not in raw_by_id:
            raise ValueError(f"Target work {tid!r} not found in offline shared candidates ({shared_dir}).")
        t_raw = raw_by_id[tid]
        t_work = paper_dict_to_work(t_raw, role="target")
        t_range = _paper_year_date_range(t_work.year)

        t_doc: ParsedPaperDocument | None = None
        cand_pdf: Path | None = None
        if t_raw.get("sha256") and str(t_raw["sha256"]) in sha_cache_idx:
            cand_pdf = sha_cache_idx[str(t_raw["sha256"])]
        elif (cache_dir / f"{tid}.pdf").is_file():
            cand_pdf = cache_dir / f"{tid}.pdf"
        if cand_pdf is not None:
            try:
                t_doc = parse_pdf_document(cand_pdf, work_id=tid, version_id=f"ver:{tid}:{t_work.year or 'unk'}")
            except Exception:
                t_doc = None

        if gateway is not None and t_doc is not None:
            contribs, t_evs = await extract_work_contributions_async(
                t_work, t_doc, gateway=gateway, source_url=t_raw.get("pdf_url") or t_raw.get("source")
            )
        else:
            contribs, t_evs = extract_work_contributions_deterministic(
                t_work, t_doc, source_url=t_raw.get("pdf_url") or t_raw.get("source")
            )
        out[tid] = (t_work, t_range, contribs, t_evs)
    return out


def _resolve_citing_authors_offline(
    target_work_id: str,
    citing_work_id: str,
    *,
    shared_dir: Path,
    memo_by_target: dict[str, dict[str, list[str]]] | None = None,
) -> list[str]:
    """Strictly offline citing-author lookup from local `data/shared/<target_id>.json` (zero live API fallback)."""
    if memo_by_target is not None and target_work_id in memo_by_target:
        return list(memo_by_target[target_work_id].get(citing_work_id, []))

    by_id: dict[str, list[str]] = {}
    shared_cit_file = shared_dir / f"{target_work_id}.json"
    if shared_cit_file.is_file():
        raw = json.loads(shared_cit_file.read_text(encoding="utf-8"))
        rows = (
            (raw.get("citing") or raw.get("citations") or raw.get("citing_works") or raw.get("papers"))
            if isinstance(raw, dict)
            else raw
        )
        if isinstance(rows, list):
            for r in rows:
                if isinstance(r, dict) and r.get("id"):
                    auths = r.get("authors") or []
                    if isinstance(auths, list):
                        by_id[str(r["id"])] = [
                            str(a.get("name") if isinstance(a, dict) else a).strip()
                            for a in auths
                            if str(a.get("name") if isinstance(a, dict) else a).strip()
                        ]
    if memo_by_target is not None:
        memo_by_target[target_work_id] = by_id
    return list(by_id.get(citing_work_id, []))


async def predict_locked_blind_set_async(
    *,
    lock_path: Path | str,
    study_id: str,
    config_path: Path | str = DEFAULT_STUDY_CONFIG_PATH,
    output_dir: Path | str | None = None,
    cache_dir: Path | str = CACHE,
    shared_dir: Path | str = REPO_ROOT / "data" / "shared",
    dev_isolation_manifest_path: Path | str = DEFAULT_DEV_ISOLATION_PATH,
    honor_registry: HonorAuditRegistry | None = None,
    gateway_client: Any | None = None,
    custom_target_works: dict[str, tuple[Work, DateRange, list[Contribution], list[Evidence]]] | None = None,
    experiment_mode: str = "full_agent",
) -> LockedBlindPredictionSummary:
    """Run clean `investigate_edge_clean` (or external/internal ablation mode) against a physically locked blind manifest."""
    from .experiments import investigate_edge_external_baseline, resolve_experiment_mode_kwargs

    exp_cfg = resolve_experiment_mode_kwargs(experiment_mode)  # type: ignore[arg-type]
    exp_spec = exp_cfg["spec"]
    lpath = Path(lock_path)
    if not lpath.is_file():
        raise FileNotFoundError(f"Locked blind manifest not found: {lpath}")
    lock_bytes_before = lpath.read_bytes()
    lock_sha_before = hashlib.sha256(lock_bytes_before).hexdigest()
    lock_data = json.loads(lock_bytes_before.decode("utf-8"))

    if _contains_human_gold_leak(lock_data):
        raise ValueError("Refusing to run predict-locked on a file containing populated human annotations!")
    if lock_data.get("sheet_kind") or "annotator" in lpath.name.lower() or "adjudication" in lpath.name.lower():
        raise ValueError(f"predict-locked requires physical material lock manifest, NOT {lpath.name!r}!")

    items = lock_data.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError(f"Locked blind manifest {lpath} contains no `items` list.")

    # Verify strict disjointness from dev_isolation_manifest
    dev_overlaps: list[str] = []
    for it in items:
        cwid = str(it["citing_work_id"])
        eligible, reason = check_blind_test_isolation(
            citing_work_id=cwid,
            title=it.get("title"),
            doi=it.get("doi"),
            identifiers=[it.get("doi") or ""],
            strict_exclude_historical_run=True,
            manifest_path=Path(dev_isolation_manifest_path),
        )
        if not eligible:
            dev_overlaps.append(f"{cwid}:{reason}")
    if dev_overlaps:
        raise ValueError(f"Locked blind pool violates dev-set isolation ({len(dev_overlaps)} items): {dev_overlaps[:5]}")

    contract = load_study_input(config_path)
    active_honors = honor_registry or load_honor_registry(contract.notable_scholar_policy.honor_registry_path)
    scholar_names = [contract.disambiguation.primary_name, *contract.disambiguation.english_names]

    out_dir = Path(output_dir) if output_dir is not None else (REPO_ROOT / "outputs" / "blind_predictions" / study_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = StudyLedger(out_dir / "study.sqlite3")
    ledger.init_or_load_study(study_id, contract, run_options={"partition": "locked_blind_predictions"})

    gw_cfg = build_gateway_config(contract)
    gateway = LLMGateway(gw_cfg, ledger, study_id=study_id, text_client=gateway_client)

    sdir = Path(shared_dir)
    cdir = Path(cache_dir)
    sha_cache_idx = index_pdf_cache_by_sha256(cdir)
    author_memo: dict[str, dict[str, list[str]]] = {}

    git_commit = current_git_commit()
    git_dirty = current_git_dirty()
    agent_src_sha, agent_src_files = compute_agent_source_sha256()
    p_bundle_sha = prompt_bundle_sha256()
    p_comp_sha = prompt_components_sha256()

    try:
        target_map = custom_target_works or await _resolve_target_works_offline(
            [str(it["target_work_id"]) for it in items],
            author_id=contract.scholar_seed.candidate_author_id,
            shared_dir=sdir,
            cache_dir=cdir,
            sha_cache_idx=sha_cache_idx,
            gateway=gateway,
        )

        sem_lock = asyncio.Semaphore(contract.budget.concurrency)

        async def _predict_one(idx_num: int, it: dict[str, Any]) -> tuple[dict[str, Any], bool, int, bool]:
            edge_id = str(it["edge_id"])
            tid = str(it["target_work_id"])
            cwid = str(it["citing_work_id"])
            t_work, t_range, contribs, target_evs = target_map[tid]
            lm = it.get("locked_material") or {}
            raw_readable = lm.get("readable_for_annotation") if "readable_for_annotation" in lm else it.get("readable_for_annotation")
            is_readable = bool(raw_readable) and str(lm.get("access_status") or "") == "ok"

            c_authors = list(it.get("authors") or []) or _resolve_citing_authors_offline(
                tid, cwid, shared_dir=sdir, memo_by_target=author_memo
            )
            c_year = it.get("year")
            c_work = Work(
                work_id=cwid,
                source_ids={"openalex": cwid, **({"doi": str(it["doi"])} if it.get("doi") else {})},
                title=str(it.get("title") or cwid),
                authors=c_authors,
                year=int(c_year) if isinstance(c_year, int) else None,
                role="citing",
            )
            overlap = classify_author_overlap(t_work, c_work, scholar_names)
            locked_vid = str(lm.get("locked_version_id") or f"ver:{cwid}:locked")

            if not is_readable:
                return (
                    {
                        "item_index": idx_num,
                        "edge_id": edge_id,
                        "partition": "locked_blind_coverage_loss",
                        "target_work_id": tid,
                        "citing_work_id": cwid,
                        "title": c_work.title,
                        "year": c_year,
                        "doi": it.get("doi"),
                        "blind_stratum": it.get("blind_stratum"),
                        "locked_version_id": locked_vid,
                        "content_sha256": lm.get("content_sha256"),
                        "readable_for_annotation": False,
                        "access_status": str(lm.get("access_status") or "unavailable"),
                        "binding": "unverified",
                        "chronology": "undetermined",
                        "overlap": overlap,
                        "review_status": "abstained",
                        "stop_reason": str(lm.get("stop_reason") or lm.get("access_status") or "coverage_loss"),
                        "rounds_executed": 0,
                        "published_predictions": [],
                        "rejected_or_abstained_candidates": [],
                        "published_person_attributions": [],
                        "edge_cost": {"llm_requests": 0, "prompt_tokens": 0, "completion_tokens": 0},
                    },
                    False,
                    0,
                    False,
                )

            expected_sha = str(lm.get("content_sha256") or "")
            if len(expected_sha) != 64:
                raise ValueError(f"Readable locked item {edge_id} missing valid 64-hex content_sha256!")

            pdf_path = sha_cache_idx.get(expected_sha)
            if pdf_path is None and lm.get("cache_filename"):
                for cand_p in (
                    cdir / Path(str(lm["cache_filename"])).name,
                    REPO_ROOT / str(lm["cache_filename"]),
                    cdir / str(lm["cache_filename"]),
                ):
                    if cand_p.is_file():
                        pdf_path = cand_p
                        break
            if pdf_path is None or not pdf_path.is_file():
                raise FileNotFoundError(
                    f"Locked PDF for {edge_id} (sha256={expected_sha}) not found in {cdir}; refusing to substitute!"
                )
            actual_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(f"Locked PDF SHA mismatch on {edge_id}: expected={expected_sha}, actual={actual_sha}")

            c_range = DateRange(
                date_from=lm.get("date_from"),
                date_to=lm.get("date_to"),
                date_basis=lm.get("date_basis") if lm.get("date_basis") in {"exact_day", "month_bound", "year_bound", "submission_history", "proceedings_month", "unknown"} else "unknown",
            )
            if not c_range.date_from and isinstance(c_year, int):
                c_range = _paper_year_date_range(c_year)
            pub_stage: Literal["published", "preprint", "unknown"] = (
                lm["publication_stage"] if lm.get("publication_stage") in {"published", "preprint", "unknown"} else "unknown"
            )
            v_obj = WorkVersion(
                version_id=locked_vid,
                work_id=cwid,
                version_label=lm.get("version_label"),
                date_range=c_range,
                publication_stage=pub_stage,
                source_url=lm.get("source_url"),
                snapshot_ref=lm.get("snapshot_ref"),
            )
            chron = classify_chronology(target_published_range=t_range, target_preprint_range=None, citing_range=c_range)
            edge = CitationEdge(
                edge_id=edge_id,
                target_work_id=tid,
                citing_work_id=cwid,
                version_ids=[locked_vid],
                sample_group="remainder_random",
                access="ok",
                chronology=chron,
                overlap=overlap,
                dev_contact_disclosed=False,
                blind_test_eligible=True,
            )

            async with sem_lock:
                doc = await asyncio.to_thread(parse_pdf_document, pdf_path, work_id=cwid, version_id=locked_vid)
                if not lm.get("date_from") and doc.audit_pages.pages:
                    _vl, _stg, parsed_dr = extract_version_and_date(
                        doc.audit_pages.pages[0].normalized_page_text,
                        source_url=lm.get("source_url"),
                        fallback_year=int(c_year) if isinstance(c_year, int) else None,
                    )
                    if parsed_dr.date_from:
                        c_range = parsed_dr
                        v_obj = v_obj.model_copy(update={"date_range": c_range})
                        edge = edge.model_copy(
                            update={
                                "chronology": classify_chronology(
                                    target_published_range=t_range,
                                    target_preprint_range=None,
                                    citing_range=c_range,
                                )
                            }
                        )
                if experiment_mode in {"vanilla_single_turn_llm", "bm25_top5_rag_no_biblio"}:
                    outcome = await investigate_edge_external_baseline(
                        mode=experiment_mode,  # type: ignore[arg-type]
                        study_id=study_id,
                        edge=edge,
                        target_work=t_work,
                        citing_work=c_work,
                        citing_version=v_obj,
                        doc=doc,
                        contributions=contribs,
                        target_evidences=target_evs,
                        gateway=gateway,
                    )
                else:
                    outcome = await investigate_edge_clean(
                        study_id=study_id,
                        edge=edge,
                        target_work=t_work,
                        citing_work=c_work,
                        citing_version=v_obj,
                        doc=doc,
                        contributions=contribs,
                        target_evidences=target_evs,
                        gateway=gateway,
                        ledger=ledger,
                        honor_registry=active_honors,
                        excluded_scholar_names=scholar_names,
                        allow_exploration_tools=bool(exp_cfg["allow_exploration_tools"]),
                        static_window_token_budget=exp_cfg["static_equal_budget_tokens"],
                        enable_l4_verifier=bool(exp_cfg["enable_l4_verifier"]),
                        experiment_unverified=not exp_spec.formal_report_eligible,
                        target_published_range=t_range,
                        target_preprint_range=None,
                    )

            ledger.upsert_record(
                study_id=study_id,
                kind="locked_blind_edge_outcome",
                record_key=edge_id,
                payload=outcome.model_dump(mode="json"),
            )

            ev_map = {e.evidence_id: e for e in outcome.evidence}
            pub_preds: list[dict[str, Any]] = []
            non_pub_preds: list[dict[str, Any]] = []
            for cl in outcome.claims:
                locs = [
                    {
                        "evidence_id": ev_map[er].evidence_id,
                        "kind": ev_map[er].kind,
                        "version_id": ev_map[er].version_id,
                        "content_sha256": ev_map[er].content_sha256,
                        "locator": ev_map[er].locator.model_dump(mode="json"),
                        "quote": ev_map[er].quote,
                    }
                    for grp in cl.support_sets
                    for er in grp
                    if er in ev_map
                ]
                lim_locs = [
                    {
                        "evidence_id": ev_map[lr].evidence_id,
                        "kind": ev_map[lr].kind,
                        "version_id": ev_map[lr].version_id,
                        "content_sha256": ev_map[lr].content_sha256,
                        "locator": ev_map[lr].locator.model_dump(mode="json"),
                        "quote": ev_map[lr].quote,
                    }
                    for lr in cl.limiting_evidence_ids
                    if lr in ev_map
                ]
                c_rec = {
                    "claim_id": cl.claim_id,
                    "status": cl.status,
                    "action": cl.action,
                    "subject": cl.subject,
                    "object": cl.object,
                    "scope": cl.scope,
                    "sentiment": cl.sentiment,
                    "sentiment_target": cl.sentiment_target,
                    "text": cl.text,
                    "semantics": cl.semantics.model_dump(mode="json") if cl.semantics else None,
                    "reason": cl.reason,
                    "evidence_locators": locs,
                    "limiting_evidence_locators": lim_locs,
                    "verification_chain": [r.model_dump(mode="json") for r in cl.review],
                }
                (pub_preds if cl.status == "published" else non_pub_preds).append(c_rec)

            edge_sql_reqs = ledger.list_llm_requests(study_id, edge_id=edge_id)
            if edge_sql_reqs:
                p_toks = sum(r.prompt_tokens for r in edge_sql_reqs)
                c_toks = sum(r.completion_tokens for r in edge_sql_reqs)
                ca_toks = sum(r.cached_tokens for r in edge_sql_reqs)
                n_reqs = len(edge_sql_reqs)
            else:
                p_toks = sum(t.prompt_tokens for t in outcome.telemetry) + outcome.l4_prompt_tokens
                c_toks = sum(t.completion_tokens for t in outcome.telemetry) + outcome.l4_completion_tokens
                ca_toks = sum(t.cached_tokens for t in outcome.telemetry)
                n_reqs = len(outcome.telemetry) + outcome.l4_calls

            return (
                {
                    "item_index": idx_num,
                    "edge_id": edge_id,
                    "partition": "locked_blind_readable",
                    "target_work_id": tid,
                    "citing_work_id": cwid,
                    "title": c_work.title,
                    "year": c_year,
                    "doi": it.get("doi"),
                    "blind_stratum": it.get("blind_stratum"),
                    "locked_version_id": locked_vid,
                    "content_sha256": expected_sha,
                    "readable_for_annotation": True,
                    "access_status": "ok",
                    "binding": outcome.edge.binding,
                    "chronology": outcome.edge.chronology,
                    "overlap": outcome.edge.overlap,
                    "review_status": outcome.edge.review_status,
                    "stop_reason": outcome.stop_reason,
                    "rounds_executed": outcome.rounds_executed,
                    "published_predictions": pub_preds,
                    "rejected_or_abstained_candidates": non_pub_preds,
                    "published_person_attributions": [
                        a.model_dump(mode="json") for a in outcome.attributions if a.status == "published"
                    ],
                    "edge_cost": {
                        "llm_requests": n_reqs,
                        "prompt_tokens": p_toks,
                        "cached_tokens": ca_toks,
                        "completion_tokens": c_toks,
                    },
                },
                True,
                len(pub_preds),
                len(pub_preds) == 0,
            )

        task_results = await asyncio.gather(*(_predict_one(i, it) for i, it in enumerate(items, 1)))
    finally:
        await gateway.aclose()

    # Verify lock manifest was untouched
    assert hashlib.sha256(lpath.read_bytes()).hexdigest() == lock_sha_before, "Locked manifest mutated!"

    predicted_items = [r[0] for r in task_results]
    readable_cnt = sum(1 for r in task_results if r[1])
    cov_loss_cnt = len(task_results) - readable_cnt
    published_claims_total = sum(r[2] for r in task_results)
    abstained_readable_cnt = sum(1 for r in task_results if r[3])

    b_snap = ledger.get_budget_snapshot(study_id)
    llm_reqs = ledger.list_llm_requests(study_id)
    sealed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    predictions_doc = {
        "schema_version": 2,
        "artifact_kind": "frozen_locked_blind_predictions",
        "prediction_partition": "locked_blind_predictions",
        "architecture": "clean_tool_calling",
        "experiment_mode": experiment_mode,
        "experiment_group_code": exp_spec.group_code,
        "study_id": study_id,
        "sealed_at_utc": sealed_at,
        "human_labels_read": False,
        "dev_overlap_count": 0,
        "provenance": {
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "agent_source_sha256": agent_src_sha,
            "agent_source_files": agent_src_files,
            "prompt_bundle_sha256": p_bundle_sha,
            "prompt_components_sha256": p_comp_sha,
            "contract_sha256": contract.contract_sha256(),
            "lock_manifest_path": lpath.name,
            "lock_manifest_sha256": lock_sha_before,
            "model_name": gw_cfg.text.model_name,
            "temperature": gw_cfg.temperature,
            "thinking_by_role": dict(gw_cfg.thinking_by_role),
            "budget_config": contract.budget.model_dump(mode="json"),
        },
        "summary_counts": {
            "total_locked_items": len(predicted_items),
            "readable_evaluated_items": readable_cnt,
            "coverage_loss_items": cov_loss_cnt,
            "published_claims_total": published_claims_total,
            "abstained_readable_items": abstained_readable_cnt,
            "llm_requests_total": len(llm_reqs),
            "prompt_tokens_total": b_snap.used_input_tokens,
            "completion_tokens_total": b_snap.used_output_tokens,
        },
        "items": predicted_items,
    }

    preds_file = out_dir / "frozen_locked_predictions.json"
    preds_bytes = (json.dumps(predictions_doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    preds_file.write_bytes(preds_bytes)
    preds_sha = hashlib.sha256(preds_bytes).hexdigest()

    manifest_doc = {
        "study_id": study_id,
        "prediction_partition": "locked_blind_predictions",
        "architecture": "clean_tool_calling",
        "sealed_at_utc": sealed_at,
        "frozen_predictions_file": "frozen_locked_predictions.json",
        "frozen_predictions_sha256": preds_sha,
        "lock_manifest_sha256": lock_sha_before,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "agent_source_sha256": agent_src_sha,
        "prompt_bundle_sha256": p_bundle_sha,
        "counts": predictions_doc["summary_counts"],
    }
    manifest_file = out_dir / "locked_prediction_manifest.json"
    manifest_file.write_text(json.dumps(manifest_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return LockedBlindPredictionSummary(
        study_id=study_id,
        prediction_partition="locked_blind_predictions",
        lock_manifest_path=str(lpath),
        lock_manifest_sha256=lock_sha_before,
        output_dir=str(out_dir),
        predictions_file=str(preds_file),
        manifest_file=str(manifest_file),
        total_locked_items=len(predicted_items),
        readable_evaluated_items=readable_cnt,
        coverage_loss_items=cov_loss_cnt,
        dev_overlap_count=0,
        published_claims_total=published_claims_total,
        abstained_readable_items=abstained_readable_cnt,
        git_commit=git_commit,
        git_dirty=git_dirty,
        agent_source_sha256=agent_src_sha,
        prompt_bundle_sha256=p_bundle_sha,
    )


def predict_locked_blind_set(**kwargs: Any) -> LockedBlindPredictionSummary:
    return asyncio.run(predict_locked_blind_set_async(**kwargs))


# ---------------------------------------------------------------------------
# Deterministic Pairing & Gold Evaluation (`evaluate-locked`)
# ---------------------------------------------------------------------------


def _safe_ratio(num: int, den: int) -> float | str:
    return "not_applicable" if den <= 0 else round(num / den, 4)


def _prf_dict(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p_den, r_den = tp + fp, tp + fn
    prec, rec = _safe_ratio(tp, p_den), _safe_ratio(tp, r_den)
    if isinstance(prec, float) and isinstance(rec, float) and (prec + rec) > 0:
        f1: float | str = round(2.0 * prec * rec / (prec + rec), 4)
    elif isinstance(prec, str) or isinstance(rec, str):
        f1 = "not_applicable"
    else:
        f1 = 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision_numerator": tp, "precision_denominator": p_den, "precision": prec,
        "recall_numerator": tp, "recall_denominator": r_den, "recall": rec, "f1": f1,
    }


_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_valid_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _normalize_quote_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _normalize_gold_claim_unit(unit: dict[str, Any]) -> dict[str, Any]:
    sem_raw = unit.get("semantics")
    action: str | None = str(unit["action"]).strip() if isinstance(unit.get("action"), str) and unit["action"].strip() else None
    raw_op = (sem_raw.get("operation") if isinstance(sem_raw, dict) else None) or unit.get("operation")
    raw_purp = (sem_raw.get("purpose") if isinstance(sem_raw, dict) else None) or unit.get("purpose")
    raw_mod = (sem_raw.get("modification") if isinstance(sem_raw, dict) else None) or unit.get("modification")
    operation: str | None = str(raw_op).strip() if isinstance(raw_op, str) and raw_op.strip() else None
    purpose: str | None = str(raw_purp).strip() if isinstance(raw_purp, str) and raw_purp.strip() else None
    modification: str | None = str(raw_mod).strip() if isinstance(raw_mod, str) and raw_mod.strip() else None
    sentiment: str = str(unit.get("sentiment") or "neutral").strip() or "neutral"

    if isinstance(sem_raw, dict):
        sem_obj = CitationSemantics.model_validate(sem_raw)
        proj_act, proj_sent, _ = project_semantics_to_legacy(sem_obj)
        action = action or proj_act
        sentiment = proj_sent
        operation = sem_obj.operation
        purpose = sem_obj.purpose
        if sem_raw.get("modification") is not None:
            modification = str(sem_obj.modification).strip() or None
    elif operation and purpose:
        sem_obj2 = CitationSemantics.model_validate(
            {
                "object": str(unit.get("object") or "target_work"),
                "operation": operation,
                "purpose": purpose,
                "modification": modification or "unknown",
                "evaluation": unit.get("evaluation"),
                "scope": str(unit.get("scope") or "cited_context"),
            }
        )
        proj_act2, proj_sent2, _ = project_semantics_to_legacy(sem_obj2)
        action = action or proj_act2
        sentiment = proj_sent2
    if not action:
        raise ValueError(f"Gold claim unit missing both `action` and `semantics`: {unit}")

    pages: set[int] = {int(p) for p in (unit.get("evidence_pages") or []) if _is_valid_int(p) and int(p) >= 1}
    if _is_valid_int(unit.get("page")) and int(unit["page"]) >= 1:
        pages.add(int(unit["page"]))

    spans: list[tuple[int, int, int]] = []
    quotes: list[str] = []
    for ev_loc in unit.get("evidence_locators") or unit.get("evidence_spans") or []:
        if isinstance(ev_loc, dict):
            pg = ev_loc.get("page")
            if _is_valid_int(pg) and int(pg) >= 1:
                pages.add(int(pg))
                cs, ce = ev_loc.get("char_start"), ev_loc.get("char_end")
                if _is_valid_int(cs) and _is_valid_int(ce) and int(cs) >= 0 and int(ce) > int(cs):
                    spans.append((int(pg), int(cs), int(ce)))
            if isinstance(ev_loc.get("quote"), str) and ev_loc["quote"].strip():
                quotes.append(ev_loc["quote"].strip())
    for q in unit.get("evidence_quotes") or []:
        if isinstance(q, str) and q.strip():
            quotes.append(q.strip())
    if isinstance(unit.get("quote"), str) and unit["quote"].strip():
        quotes.append(unit["quote"].strip())

    eval_target: str | None = None
    eval_raw = unit.get("evaluation")
    if isinstance(sem_raw, dict) and isinstance(sem_raw.get("evaluation"), dict):
        eval_raw = sem_raw.get("evaluation")
    if isinstance(eval_raw, dict) and isinstance(eval_raw.get("target"), str) and eval_raw["target"].strip():
        eval_target = eval_raw["target"].strip()

    requires_mod = (action in {"adopt", "extend"}) or (operation in {"adapt", "extend"})
    has_fine_semantics = (
        bool(operation)
        and bool(purpose)
        and (not requires_mod or (bool(modification) and modification != "unknown"))
        and (sentiment == "neutral" or bool(eval_target))
    )

    if spans:
        evidence_granularity = "char_span"
    elif quotes:
        evidence_granularity = "verbatim_quote"
    elif pages:
        evidence_granularity = "page_only"
    else:
        evidence_granularity = "none"

    return {
        "action": action,
        "operation": operation,
        "purpose": purpose,
        "modification": modification,
        "sentiment": sentiment,
        "eval_target": eval_target,
        "has_fine_semantics": has_fine_semantics,
        "evidence_granularity": evidence_granularity,
        "pages": pages,
        "spans": spans,
        "quotes": quotes,
    }


_QUOTE_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "been", "also", "into", "their", "they", "our", "we",
        "in", "on", "of", "to", "as", "by", "at", "an", "is", "be", "or", "it",
        "its", "do", "does", "did", "can", "may", "will", "such", "than", "then",
    }
)
_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "not", "never", "no", "without", "cannot", "cant", "dont", "doesnt",
        "didnt", "wont", "neither", "nor", "fail", "fails", "failed", "unable",
    }
)


def _token_set(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{2,}", text.lower())}


def _content_token_set(text: str) -> set[str]:
    return {t for t in _token_set(text) if t not in _QUOTE_STOPWORDS}


def _predicted_claim_matches_gold_evidence(pred_claim: dict[str, Any], gold_unit: dict[str, Any]) -> bool:
    """Strictly mutually exclusive evidence-granularity matching (never degrades failed span/quote to page)."""
    citing_kinds = {"body", "caption", "table", "footnote", "visual_region"}
    pred_locs = [l for l in (pred_claim.get("evidence_locators") or []) if isinstance(l, dict) and l.get("kind") in citing_kinds]
    if not pred_locs:
        return False

    # Level 1: Character-span overlap (strict; never degrades to quote or page on miss).
    if gold_unit["spans"]:
        for pl in pred_locs:
            loc = pl.get("locator") or {}
            pg, cs, ce = loc.get("page"), loc.get("char_start"), loc.get("char_end")
            if _is_valid_int(pg) and _is_valid_int(cs) and _is_valid_int(ce) and ce > cs:
                if any(pg == gpg and max(cs, gcs) < min(ce, gce) for gpg, gcs, gce in gold_unit["spans"]):
                    return True
        return False

    # Level 2: Verbatim quote alignment (strict; prevents empty-string & negation-flipped mismatches; never degrades to page).
    if gold_unit["quotes"]:
        for pl in pred_locs:
            pg = (pl.get("locator") or {}).get("page")
            if gold_unit["pages"] and _is_valid_int(pg) and int(pg) not in gold_unit["pages"]:
                continue
            pq = _normalize_quote_for_match(str(pl.get("quote") or ""))
            if not pq:
                continue
            ptoks = _token_set(pq)
            p_content = _content_token_set(pq)
            p_neg = bool(ptoks & _NEGATION_TOKENS)
            for raw_gq in gold_unit["quotes"]:
                gq = _normalize_quote_for_match(raw_gq)
                if not gq:
                    continue
                gtoks = _token_set(gq)
                g_content = _content_token_set(gq)
                g_neg = bool(gtoks & _NEGATION_TOKENS)
                min_len = min(len(pq), len(gq))
                if pq == gq and min_len >= 8:
                    return True
                # Substring containment requires >= 12 chars and consistent negation polarity
                if min_len >= 12 and p_neg == g_neg and (gq in pq or pq in gq):
                    return True
                # Fuzzy quote alignment requires matching negation polarity, >= 0.70 content-token overlap, and >= 0.55 sequence similarity
                min_content = min(len(p_content), len(g_content))
                if (
                    p_neg == g_neg
                    and min_content >= 2
                    and (len(p_content & g_content) / min_content) >= 0.70
                    and difflib.SequenceMatcher(None, pq, gq).ratio() >= 0.55
                ):
                    return True
        return False

    # Level 3: Page-only matching (explicitly tracked separately as `page_only` granularity).
    if gold_unit["pages"]:
        pred_pages = {
            int((pl.get("locator") or {}).get("page"))
            for pl in pred_locs
            if _is_valid_int((pl.get("locator") or {}).get("page"))
        }
        return bool(pred_pages & gold_unit["pages"])
    # Never treat unannotated gold evidence as automatically matched!
    return False


def _pred_matches_gold_semantics(
    pred_claim: dict[str, Any],
    gold_unit: dict[str, Any],
    *,
    strict_semantics: bool = False,
) -> bool:
    p_act = str(pred_claim.get("action") or "")
    if p_act != gold_unit["action"]:
        return False
    if not strict_semantics:
        return True
    if not gold_unit.get("has_fine_semantics"):
        return False
    p_sem = pred_claim.get("semantics") if isinstance(pred_claim.get("semantics"), dict) else {}
    p_op = str(p_sem.get("operation") or "").strip()
    p_purp = str(p_sem.get("purpose") or "").strip()
    p_mod = str(p_sem.get("modification") or "").strip()
    p_sent = str(pred_claim.get("sentiment") or "neutral").strip() or "neutral"
    if p_op != str(gold_unit.get("operation") or ""):
        return False
    if p_purp != str(gold_unit.get("purpose") or ""):
        return False
    requires_mod = (
        gold_unit["action"] in {"adopt", "extend"}
        or gold_unit.get("operation") in {"adapt", "extend"}
        or (bool(gold_unit.get("modification")) and gold_unit["modification"] != "unknown")
    )
    if requires_mod and p_mod != str(gold_unit.get("modification") or ""):
        return False
    if p_sent != str(gold_unit.get("sentiment") or "neutral"):
        return False
    if gold_unit.get("sentiment") != "neutral" or gold_unit.get("eval_target"):
        p_ev = p_sem.get("evaluation") if isinstance(p_sem.get("evaluation"), dict) else {}
        p_et = str(p_ev.get("target") or "").strip()
        if p_et != str(gold_unit.get("eval_target") or ""):
            return False
    return True


def _bipartite_match_claims(
    pred_claims: Sequence[dict[str, Any]],
    gold_units: Sequence[dict[str, Any]],
    *,
    require_evidence_match: bool = False,
    strict_semantics: bool = False,
    match_by_operation: bool = False,
) -> list[tuple[int, int, bool]]:
    """Maximum-cardinality bipartite matching between predicted claims and gold units."""
    adj: list[list[tuple[int, bool]]] = []
    for p in pred_claims:
        p_sem = p.get("semantics") if isinstance(p.get("semantics"), dict) else {}
        p_op = str(p_sem.get("operation") or "").strip()
        candidates: list[tuple[int, bool]] = []
        for g_idx, g in enumerate(gold_units):
            if match_by_operation:
                g_op = str(g.get("operation") or "").strip()
                if not p_op or not g_op or p_op != g_op:
                    continue
            elif not _pred_matches_gold_semantics(p, g, strict_semantics=strict_semantics):
                continue
            ev_ok = _predicted_claim_matches_gold_evidence(p, g)
            if require_evidence_match and not ev_ok:
                continue
            candidates.append((g_idx, ev_ok))
        candidates.sort(key=lambda pair: (not pair[1], pair[0]))
        adj.append(candidates)

    matched_gold: dict[int, tuple[int, bool]] = {}

    def _dfs(p_idx: int, visited: set[int]) -> bool:
        for g_idx, ev_ok in adj[p_idx]:
            if g_idx in visited:
                continue
            visited.add(g_idx)
            if g_idx not in matched_gold or _dfs(matched_gold[g_idx][0], visited):
                matched_gold[g_idx] = (p_idx, ev_ok)
                return True
        return False

    for p_idx in range(len(pred_claims)):
        _dfs(p_idx, set())

    return sorted([(p_idx, g_idx, ev_ok) for g_idx, (p_idx, ev_ok) in matched_gold.items()], key=lambda t: t[0])


def evaluate_locked_predictions(
    *,
    predictions_path: Path | str,
    gold_path: Path | str,
    output_path: Path | str | None = None,
) -> LockedBlindEvaluationReport:
    """Deterministically pair frozen blind predictions with adjudicated human gold & compute metrics."""
    pbytes = Path(predictions_path).read_bytes()
    gbytes = Path(gold_path).read_bytes()
    psha, gsha = hashlib.sha256(pbytes).hexdigest(), hashlib.sha256(gbytes).hexdigest()
    pred_doc = json.loads(pbytes.decode("utf-8"))
    gold_doc = json.loads(gbytes.decode("utf-8"))

    if pred_doc.get("prediction_partition") != "locked_blind_predictions":
        raise ValueError(f"Refusing to evaluate non-locked partition {pred_doc.get('prediction_partition')!r}.")
    if gold_doc.get("human_labels_populated") is not True:
        raise ValueError("Adjudicated gold file has `human_labels_populated != True`.")

    ann_schema = f"schema_v{gold_doc.get('schema_version')}"
    provenance = str(gold_doc.get("sheet_kind") or gold_doc.get("provenance") or "")
    if not gold_doc.get("schema_version") or not provenance:
        raise ValueError("Gold file missing required `schema_version` or `sheet_kind`/`provenance`.")

    # Top-level material lock manifest SHA-256 verification
    prov_dict = pred_doc.get("provenance") if isinstance(pred_doc.get("provenance"), dict) else {}
    pred_has_lock = ("lock_manifest_sha256" in prov_dict) or ("lock_manifest_sha256" in pred_doc)
    gold_has_lock = ("lock_manifest_sha256" in gold_doc) or ("material_lock_sha256" in gold_doc)
    pred_lock_sha = prov_dict.get("lock_manifest_sha256") if "lock_manifest_sha256" in prov_dict else pred_doc.get("lock_manifest_sha256")
    gold_lock_sha = gold_doc.get("lock_manifest_sha256") if "lock_manifest_sha256" in gold_doc else gold_doc.get("material_lock_sha256")
    require_lock = pred_doc.get("artifact_kind") == "frozen_locked_blind_predictions" or pred_has_lock or gold_has_lock
    if require_lock:
        if not isinstance(pred_lock_sha, str) or not _HEX64_RE.fullmatch(pred_lock_sha):
            raise ValueError(f"Invalid or missing prediction `lock_manifest_sha256`: {pred_lock_sha!r}.")
        if not isinstance(gold_lock_sha, str) or not _HEX64_RE.fullmatch(gold_lock_sha):
            raise ValueError(f"Invalid or missing gold `lock_manifest_sha256`: {gold_lock_sha!r}.")
        if pred_lock_sha != gold_lock_sha:
            raise ValueError(f"Top-level `lock_manifest_sha256` mismatch: pred={pred_lock_sha} vs gold={gold_lock_sha}.")

    pred_items, gold_items = pred_doc.get("items"), gold_doc.get("items")
    if not isinstance(pred_items, list) or not isinstance(gold_items, list) or len(pred_items) != len(gold_items):
        raise ValueError("Predictions and gold must contain equal-length `items` lists.")

    pred_by_edge = {str(it["edge_id"]): it for it in pred_items}
    gold_by_edge = {str(it["edge_id"]): it for it in gold_items}
    if set(pred_by_edge.keys()) != set(gold_by_edge.keys()):
        raise ValueError(f"Edge set mismatch: {sorted(set(pred_by_edge) ^ set(gold_by_edge))[:5]}")

    total_tp = total_fp = total_fn = ev_tp = ev_fp = ev_fn = 0
    fine_tp = fine_fp = fine_fn = 0
    sq_tp = sq_fp = sq_fn = po_tp = po_fp = po_fn = zero_gold_ev_fp = 0
    total_gold_units = annotated_fine_gold_units = op_annotated_gold_units = 0
    ev_gran_counts: dict[str, int] = {"char_span": 0, "verbatim_quote": 0, "page_only": 0}
    per_act: dict[str, list[int]] = {a: [0, 0, 0] for a in ALL_CLAIM_ACTIONS}
    per_op: dict[str, list[int]] = {}
    total_pred_claims = struct_bound_complete = target_attr_correct = complete_chain_correct = unsupported = readable = cov_loss = abstained = gold_pos_papers = false_rej = 0
    tot_pt = tot_ct = tot_reqs = 0
    pairing_rows: list[dict[str, Any]] = []

    for edge_id in sorted(pred_by_edge):
        pit, git = pred_by_edge[edge_id], gold_by_edge[edge_id]
        glm = git.get("locked_material") or {}
        g_vid = str(git.get("locked_version_id") or glm.get("locked_version_id") or "")
        g_sha = git.get("content_sha256") or glm.get("content_sha256")
        p_vid, p_sha = str(pit.get("locked_version_id") or ""), pit.get("content_sha256")

        if (
            str(pit.get("target_work_id")) != str(git.get("target_work_id"))
            or str(pit.get("citing_work_id")) != str(git.get("citing_work_id"))
            or p_vid != g_vid
            or (p_sha or None) != (g_sha or None)
        ):
            raise ValueError(f"Strict pairing mismatch on {edge_id}.")

        ag = git.get("adjudicated_gold")
        if not isinstance(ag, dict):
            raise ValueError(f"Gold item {edge_id} missing `adjudicated_gold`.")

        if not (bool(pit.get("readable_for_annotation")) and pit.get("access_status") == "ok"):
            cov_loss += 1
            pairing_rows.append({"edge_id": edge_id, "locked_version_id": p_vid, "content_sha256": p_sha, "disposition": "coverage_loss_excluded_from_semantic_negatives"})
            continue

        adj_id = ag.get("adjudicator_id")
        if not isinstance(adj_id, str) or not adj_id.strip():
            raise ValueError(f"Readable gold item {edge_id} missing non-empty `adjudicated_gold.adjudicator_id`.")
        if ag.get("reviewed") is not True:
            raise ValueError(
                f"Readable gold item {edge_id} must explicitly set `adjudicated_gold.reviewed == True` "
                f"(got {ag.get('reviewed')!r}); refusing unreviewed or partial gold."
            )

        readable += 1
        ec = pit.get("edge_cost") or {}
        tot_reqs += int(ec.get("llm_requests") or 0)
        tot_pt += int(ec.get("prompt_tokens") or 0)
        tot_ct += int(ec.get("completion_tokens") or 0)

        p_claims = list(pit.get("published_predictions") or [])
        g_units = [_normalize_gold_claim_unit(u) for u in (ag.get("gold_claim_units") or [])]
        rationale_txt = str(ag.get("adjudication_rationale") or ag.get("rationale") or "").strip()
        if not g_units and len(rationale_txt) < 5:
            raise ValueError(
                f"Readable gold item {edge_id} has 0 gold_claim_units without a valid `adjudication_rationale` "
                "(minimum 5 non-whitespace characters required)."
            )
        for u_idx, gu in enumerate(g_units):
            if gu["evidence_granularity"] == "none":
                raise ValueError(
                    f"Readable gold item {edge_id} gold_claim_units[{u_idx}] lacks valid evidence location "
                    "(requires at least one valid span, non-empty quote, or positive page)."
                )
            total_gold_units += 1
            if gu["has_fine_semantics"]:
                annotated_fine_gold_units += 1
            if gu.get("operation"):
                op_annotated_gold_units += 1
            ev_gran_counts[gu["evidence_granularity"]] += 1

        if not p_claims:
            abstained += 1
        if g_units:
            gold_pos_papers += 1
            if not p_claims:
                false_rej += 1

        sem_m = _bipartite_match_claims(p_claims, g_units, require_evidence_match=False)
        fine_m = _bipartite_match_claims(p_claims, g_units, require_evidence_match=False, strict_semantics=True)
        op_m = _bipartite_match_claims(p_claims, g_units, require_evidence_match=False, match_by_operation=True)
        ev_m = _bipartite_match_claims(p_claims, g_units, require_evidence_match=True)
        matched_p, matched_g, strict_p = {m[0] for m in sem_m}, {m[1] for m in sem_m}, {m[0] for m in ev_m}
        ev_matched_g = {m[1] for m in ev_m}
        op_matched_p, op_matched_g = {m[0] for m in op_m}, {m[1] for m in op_m}

        for _pi, gi, _ in ev_m:
            if g_units[gi]["evidence_granularity"] in {"char_span", "verbatim_quote"}:
                sq_tp += 1
            elif g_units[gi]["evidence_granularity"] == "page_only":
                po_tp += 1
        for gi, gu in enumerate(g_units):
            if gi not in ev_matched_g:
                if gu["evidence_granularity"] in {"char_span", "verbatim_quote"}:
                    sq_fn += 1
                elif gu["evidence_granularity"] == "page_only":
                    po_fn += 1
        unmatched_ev_p = len(p_claims) - len(ev_m)
        item_has_sq = any(gu["evidence_granularity"] in {"char_span", "verbatim_quote"} for gu in g_units)
        item_has_po = any(gu["evidence_granularity"] == "page_only" for gu in g_units)
        if item_has_sq and not item_has_po:
            sq_fp += unmatched_ev_p
        elif item_has_po and not item_has_sq:
            po_fp += unmatched_ev_p
        elif item_has_sq and item_has_po:
            sq_fp += unmatched_ev_p
            po_fp += unmatched_ev_p
        else:
            zero_gold_ev_fp += unmatched_ev_p

        for pi, pc in enumerate(p_claims):
            total_pred_claims += 1
            if pi in strict_p:
                target_attr_correct += 1
            locs = pc.get("evidence_locators") or []
            has_struct_binding = (
                any(isinstance(l, dict) and l.get("kind") == "reference_entry" for l in locs)
                and any(isinstance(l, dict) and l.get("kind") in {"body", "caption", "table", "visual_region"} for l in locs)
                and pit.get("binding") == "bound"
            )
            if has_struct_binding:
                struct_bound_complete += 1
                if pi in strict_p:
                    complete_chain_correct += 1

        total_tp += len(sem_m)
        total_fp += len(p_claims) - len(sem_m)
        total_fn += len(g_units) - len(sem_m)
        fine_tp += len(fine_m)
        fine_fp += len(p_claims) - len(fine_m)
        fine_fn += len(g_units) - len(fine_m)
        ev_tp += len(ev_m)
        ev_fp += len(p_claims) - len(ev_m)
        ev_fn += len(g_units) - len(ev_m)
        unsupported += len(p_claims) - len(strict_p)

        for pi, _gi, _ in sem_m:
            ak = str(p_claims[pi]["action"])
            per_act.setdefault(ak, [0, 0, 0])[0] += 1
        for pi, pc in enumerate(p_claims):
            if pi not in matched_p:
                ak = str(pc["action"])
                per_act.setdefault(ak, [0, 0, 0])[1] += 1
        for gi, gu in enumerate(g_units):
            if gi not in matched_g:
                ak = str(gu["action"])
                per_act.setdefault(ak, [0, 0, 0])[2] += 1

        # Compute `per_operation_metrics` strictly from explicit `operation` (NEVER fall back to coarse `action`!)
        for pi, _gi, _ in op_m:
            ok = str((p_claims[pi].get("semantics") or {}).get("operation") or "").strip()
            if ok:
                per_op.setdefault(ok, [0, 0, 0])[0] += 1
        for pi, pc in enumerate(p_claims):
            if pi not in op_matched_p:
                ok = str((pc.get("semantics") or {}).get("operation") or "").strip()
                if ok:
                    per_op.setdefault(ok, [0, 0, 0])[1] += 1
        for gi, gu in enumerate(g_units):
            if gi not in op_matched_g:
                ok = str(gu.get("operation") or "").strip()
                if ok:
                    per_op.setdefault(ok, [0, 0, 0])[2] += 1

        pairing_rows.append(
            {
                "edge_id": edge_id, "locked_version_id": p_vid, "content_sha256": p_sha,
                "disposition": "evaluated_readable",
                "predicted_claims_count": len(p_claims), "gold_claim_units_count": len(g_units),
                "semantic_tp": len(sem_m), "fine_semantic_tp": len(fine_m), "semantic_and_evidence_tp": len(ev_m),
                "fp": len(p_claims) - len(sem_m), "fn": len(g_units) - len(sem_m),
            }
        )

    fine_cov = {
        "annotated_gold_units": annotated_fine_gold_units,
        "operation_annotated_gold_units": op_annotated_gold_units,
        "total_gold_units": total_gold_units,
        "coverage_rate": _safe_ratio(annotated_fine_gold_units, total_gold_units),
        "operation_coverage_rate": _safe_ratio(op_annotated_gold_units, total_gold_units),
    }
    if total_gold_units > 0 and annotated_fine_gold_units < total_gold_units:
        overall_fine_metrics: dict[str, Any] = {
            "status": "not_applicable",
            "reason": "incomplete_fine_semantics_gold_coverage",
            "annotated_gold_units": annotated_fine_gold_units,
            "total_gold_units": total_gold_units,
            "tp": "not_applicable",
            "fp": "not_applicable",
            "fn": "not_applicable",
            "precision": "not_applicable",
            "recall": "not_applicable",
            "f1": "not_applicable",
        }
    else:
        overall_fine_metrics = _prf_dict(fine_tp, fine_fp, fine_fn)

    sq_gold_total = ev_gran_counts["char_span"] + ev_gran_counts["verbatim_quote"]
    po_gold_total = ev_gran_counts["page_only"]
    if sq_gold_total > 0:
        eff_sq_fp = sq_fp + (zero_gold_ev_fp if po_gold_total == 0 else 0)
        sq_metrics: dict[str, Any] = {
            **_prf_dict(sq_tp, eff_sq_fp, sq_fn),
            "gold_units_count": sq_gold_total,
            "zero_gold_paper_fp_excluded": zero_gold_ev_fp if po_gold_total > 0 else 0,
        }
    else:
        sq_metrics = {
            **_prf_dict(0, 0, 0),
            "gold_units_count": 0,
            "status": "not_applicable",
            "reason": "no_span_or_quote_gold_units",
        }
    if po_gold_total > 0:
        eff_po_fp = po_fp + (zero_gold_ev_fp if sq_gold_total == 0 else 0)
        po_metrics: dict[str, Any] = {
            **_prf_dict(po_tp, eff_po_fp, po_fn),
            "gold_units_count": po_gold_total,
            "zero_gold_paper_fp_excluded": zero_gold_ev_fp if sq_gold_total > 0 else 0,
        }
    else:
        po_metrics = {
            **_prf_dict(0, 0, 0),
            "gold_units_count": 0,
            "status": "not_applicable",
            "reason": "no_page_only_gold_units",
        }

    tot_toks = tot_pt + tot_ct
    target_attr_dict = {
        "numerator": target_attr_correct,
        "denominator": total_pred_claims,
        "rate": _safe_ratio(target_attr_correct, total_pred_claims),
        "definition": "gold_aligned_semantic_and_evidence_attribution_fair_across_baselines",
    }
    complete_chain_dict = {
        "numerator": complete_chain_correct,
        "denominator": total_pred_claims,
        "rate": _safe_ratio(complete_chain_correct, total_pred_claims),
        "definition": "bibliography_bound_and_body_grounded_and_gold_aligned_end_to_end",
    }
    report = LockedBlindEvaluationReport(
        prediction_partition=str(pred_doc.get("prediction_partition")),
        study_id=str(pred_doc.get("study_id") or "unknown"),
        predictions_sha256=psha,
        gold_sha256=gsha,
        annotation_schema=ann_schema,
        gold_provenance=provenance,
        total_locked_items=len(pred_items),
        readable_evaluated_items=readable,
        coverage_loss_items=cov_loss,
        system_abstained_readable_items=abstained,
        overall_action_metrics=_prf_dict(total_tp, total_fp, total_fn),
        overall_fine_semantics_metrics=overall_fine_metrics,
        fine_semantics_annotation_coverage=fine_cov,
        per_action_metrics={act: _prf_dict(*vals) for act, vals in per_act.items()},
        per_operation_metrics={op: _prf_dict(*vals) for op, vals in sorted(per_op.items())},
        citation_attribution_accuracy=target_attr_dict,
        target_attribution_accuracy=target_attr_dict,
        complete_evidence_chain_rate=complete_chain_dict,
        structural_binding_completeness={"numerator": struct_bound_complete, "denominator": total_pred_claims, "rate": _safe_ratio(struct_bound_complete, total_pred_claims)},
        evidence_alignment_metrics=_prf_dict(ev_tp, ev_fp, ev_fn),
        evidence_granularity_breakdown={**ev_gran_counts, "total_gold_units": total_gold_units},
        span_or_quote_evidence_alignment_metrics=sq_metrics,
        page_only_evidence_alignment_metrics=po_metrics,
        unsupported_claim_rate={"numerator": unsupported, "denominator": total_pred_claims, "rate": _safe_ratio(unsupported, total_pred_claims)},
        false_rejection_rate={"numerator": false_rej, "denominator": gold_pos_papers, "rate": _safe_ratio(false_rej, gold_pos_papers)},
        token_and_cost_metrics={
            "llm_requests_total": tot_reqs, "prompt_tokens_total": tot_pt,
            "completion_tokens_total": tot_ct, "total_tokens": tot_toks,
            "tokens_per_readable_paper": _safe_ratio(tot_toks, readable),
            "tokens_per_correct_finding": round(tot_toks / ev_tp, 2) if ev_tp > 0 else "not_applicable",
            "requests_per_correct_finding": round(tot_reqs / ev_tp, 4) if ev_tp > 0 else "not_applicable",
        },
        per_item_pairing_and_matches=pairing_rows,
    )
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def compare_locked_evaluations(
    prediction_paths: Sequence[Path | str],
    gold_path: Path | str,
    *,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate multiple frozen prediction files (e.g. E1/E2 external baselines + A/B/C/D) against one locked gold sheet."""
    rows: list[dict[str, Any]] = []
    full_reports: dict[str, Any] = {}
    for p_path in prediction_paths:
        p = Path(p_path)
        raw_pred = json.loads(p.read_text(encoding="utf-8"))
        rep = evaluate_locked_predictions(predictions_path=p, gold_path=gold_path)
        mode_tag = str(raw_pred.get("experiment_mode") or rep.study_id)
        group_tag = str(raw_pred.get("experiment_group_code") or "—")
        rows.append(
            {
                "study_id": rep.study_id,
                "experiment_mode": mode_tag,
                "group_code": group_tag,
                "readable_items": rep.readable_evaluated_items,
                "action_precision": rep.overall_action_metrics["precision"],
                "action_recall": rep.overall_action_metrics["recall"],
                "action_f1": rep.overall_action_metrics["f1"],
                "evidence_aligned_f1": rep.evidence_alignment_metrics["f1"],
                "unsupported_claim_rate": rep.unsupported_claim_rate["rate"],
                "false_rejection_rate": rep.false_rejection_rate["rate"],
                "total_tokens": rep.token_and_cost_metrics["total_tokens"],
                "llm_requests_total": rep.token_and_cost_metrics["llm_requests_total"],
            }
        )
        full_reports[rep.study_id] = rep.model_dump(mode="json")

    comparison = {
        "schema_version": 1,
        "artifact_kind": "locked_blind_multi_baseline_comparison",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gold_path": Path(gold_path).name,
        "comparison_table": rows,
        "reports_by_study": full_reports,
    }
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return comparison
