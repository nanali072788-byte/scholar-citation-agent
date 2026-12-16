"""Locked 27-paper blind prediction (`predict-locked`) and deterministic gold evaluation (`evaluate-locked`) (`agent/blind_eval`).

Strict isolation & integrity invariants (F6.1–F6.5):
1. `predict_locked_blind_set` reads ONLY the frozen physical material lock (`blind_material_lock_27.json`),
   verifies its SHA-256 before and after execution, NEVER reads human annotation files, rejects any
   input carrying `human_labels_populated=True`, verifies zero overlap with `dev_isolation_manifest.json`,
   verifies every readable PDF byte-for-byte against `locked_material.content_sha256` (zero re-sampling
   or PDF substitution), runs the sole authoritative `review.investigate_edge` Runner on readable items,
   and preserves coverage-loss items (`access_status != 'ok'`) without treating them as semantic negatives.
2. `evaluate_locked_predictions` refuses blank/unpopulated gold sheets (`human_labels_populated=False`),
   strictly checks 1-to-1 `(edge_id, target_work_id, citing_work_id, version_id, content_sha256,
   annotation_schema, provenance)` pairing (never silently pairing wrong versions or mismatched hashes),
   supports multi-claim papers with optimal bipartite claim-unit matching and page/interval evidence
   overlap, and marks zero-denominator metrics `"not_applicable"` rather than fabricating `0.0` or `1.0`.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Literal, Sequence

from pydantic import Field

from backend.storage import CACHE, ROOT as REPO_ROOT
from backend.tools.scholar import ScholarTools

from .acquisition import acquire_and_register_work_material
from .audit import (
    DEFAULT_DEV_ISOLATION_PATH,
    check_blind_test_isolation,
    compute_agent_source_sha256,
    index_pdf_cache_by_sha256,
    parse_pdf_full_document,
)
from .gateway import OpenAICompatibleGateway
from .reading import bind_target_references, extract_preprint_date_range_from_texts
from .review import (
    DEFAULT_HONOR_REGISTRY,
    EXPLORER_SYSTEM_PROMPT,
    HonorAuditRegistry,
    L4_DEBIASED_SYSTEM_PROMPT,
    investigate_edge,
    load_honor_registry,
)
from .run import (
    READONLY_HISTORICAL_STUDY_IDS,
    _current_git_commit,
    _current_git_dirty,
    _prompt_bundle_sha256,
    _prompt_components_sha256,
)
from .schemas import (
    CitationEdge,
    CitationSemantics,
    ClaimActionKind,
    Contribution,
    DateRange,
    Evidence,
    StrictModel,
    Work,
    WorkVersion,
    project_semantics_to_legacy_action,
)
from .selection import classify_author_overlap, classify_chronology, extract_work_contributions
from .sources import ScholarToolsAdapter, _paper_dict_to_work, load_study_input
from .store import StudyStore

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
    schema_version: int = 1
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
    per_action_metrics: dict[str, dict[str, Any]]
    per_operation_metrics: dict[str, dict[str, Any]]
    citation_attribution_accuracy: dict[str, Any]
    evidence_alignment_metrics: dict[str, Any]
    unsupported_claim_rate: dict[str, Any]
    false_rejection_rate: dict[str, Any]
    token_and_cost_metrics: dict[str, Any]
    per_item_pairing_and_matches: list[dict[str, Any]] = Field(default_factory=list)


def _paper_year_date_range(year: int | None) -> DateRange:
    if year is None:
        return DateRange(date_basis="unknown")
    return DateRange(
        date_from=f"{year:04d}-01-01",
        date_to=f"{year:04d}-12-31",
        date_basis="year_bound",
    )


def _prompt_fingerprints() -> tuple[str, dict[str, str]]:
    return _prompt_bundle_sha256(), _prompt_components_sha256()


def _resolve_target_works_offline(
    target_work_ids: Sequence[str],
    *,
    shared_dir: Path,
    cache_dir: Path,
    sha_cache_idx: dict[str, Path],
    author_id: str = "A5043098653",
    store: StudyStore | None = None,
    study_id: str | None = None,
) -> dict[str, tuple[Work, DateRange, list[Contribution], list[Evidence]]]:
    """Load target work metadata & contributions deterministically from local `data/shared` & `data/cache`."""
    candidates_file = shared_dir / "candidates.json"
    raw_by_id: dict[str, dict[str, Any]] = {}
    if candidates_file.is_file():
        cdata = json.loads(candidates_file.read_text(encoding="utf-8"))
        rows = (
            (cdata.get("works") if cdata.get("works") is not None else cdata.get("papers"))
            if isinstance(cdata, dict)
            else cdata
        )
        if isinstance(rows, list):
            for r in rows:
                if isinstance(r, dict) and r.get("id"):
                    raw_by_id[str(r["id"])] = r
    if not raw_by_id:
        tools = ScholarTools(mode="offline", shared=shared_dir, pdf_limit=0)
        adapter = ScholarToolsAdapter(tools, shared_dir=shared_dir, require_offline=True)
        obs = adapter.get_author_papers(author_id, limit=100)
        for r in obs.returned_works:
            if isinstance(r, dict) and r.get("id"):
                raw_by_id[str(r["id"])] = r

    out: dict[str, tuple[Work, DateRange, list[Contribution], list[Evidence]]] = {}
    for tid in sorted(set(target_work_ids)):
        if tid not in raw_by_id:
            raise ValueError(f"Target work {tid!r} not found in offline shared candidates ({shared_dir}).")
        t_raw = raw_by_id[tid]
        t_work = _paper_dict_to_work(t_raw, role="target")
        t_range = _paper_year_date_range(t_work.year)
        t_doc = None
        if store is not None and study_id is not None:
            try:
                t_acq = acquire_and_register_work_material(
                    t_work,
                    raw_row=t_raw,
                    allow_network=False,
                    store=store,
                    study_id=study_id,
                    cache_dir=cache_dir,
                    sha_cache_index=sha_cache_idx,
                    source_run_id=study_id,
                )
                t_doc = t_acq.doc_index
                if t_acq.version is not None and (
                    t_acq.version.date_range.date_from or t_acq.version.date_range.date_to
                ):
                    t_range = t_acq.version.date_range
            except Exception:
                t_doc = None
        if t_doc is None:
            cand_pdf = cache_dir / f"{tid}.pdf"
            if cand_pdf.is_file():
                try:
                    t_doc = parse_pdf_full_document(
                        cand_pdf,
                        work_id=tid,
                        version_id=f"ver:{tid}:{t_work.year or 'unk'}",
                    )
                except Exception:
                    t_doc = None
        contribs, t_evs = extract_work_contributions(
            t_work,
            doc=t_doc,
            metadata_source_url=t_raw.get("pdf_url") or t_raw.get("source"),
        )
        out[tid] = (t_work, t_range, contribs, t_evs)
    return out


def _resolve_citing_authors_offline(
    target_work_id: str,
    citing_work_id: str,
    *,
    shared_dir: Path,
    memo_by_target: dict[str, dict[str, list[str]]] | None = None,
    allow_cached_tools: bool = False,
) -> list[str]:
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
    if not by_id and allow_cached_tools and os.getenv("AGENT_OFFLINE_ONLY") != "1":
        try:
            tools = ScholarTools(mode="auto", shared=shared_dir, pdf_limit=0)
            rows = tools.get_citations(target_work_id, 100).get("citing", [])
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
        except Exception:
            pass
    if memo_by_target is not None:
        memo_by_target[target_work_id] = by_id
    return list(by_id.get(citing_work_id, []))


async def predict_locked_blind_set_async(
    *,
    lock_path: Path | str,
    study_id: str,
    config_path: Path | str = Path("agent/config/sjtu.json"),
    output_dir: Path | str | None = None,
    cache_dir: Path | str = CACHE,
    shared_dir: Path | str = REPO_ROOT / "data" / "shared",
    dev_isolation_manifest_path: Path | str = DEFAULT_DEV_ISOLATION_PATH,
    honor_registry: HonorAuditRegistry | None = None,
    gateway_client: Any | None = None,
    custom_target_works: dict[str, tuple[Work, DateRange, list[Contribution], list[Evidence]]] | None = None,
) -> LockedBlindPredictionSummary:
    """Run formal `investigate_edge` Runner strictly against a locked blind material manifest (F6.2 & F6.3)."""
    if study_id in READONLY_HISTORICAL_STUDY_IDS:
        raise ValueError(f"Refusing to write into protected historical study_id={study_id!r}.")

    lpath = Path(lock_path)
    if not lpath.is_file():
        raise FileNotFoundError(f"Locked blind manifest not found: {lpath}")
    lock_bytes_before = lpath.read_bytes()
    lock_sha_before = hashlib.sha256(lock_bytes_before).hexdigest()
    lock_data = json.loads(lock_bytes_before.decode("utf-8"))

    if lock_data.get("human_labels_populated") is True or "adjudicated_gold" in json.dumps(lock_data)[:400]:
        raise ValueError(
            "Refusing to run predict-locked on a file containing human annotations (`human_labels_populated=True`)!"
        )
    if lock_data.get("sheet_kind") or "annotator" in lpath.name.lower() or "adjudication" in lpath.name.lower():
        raise ValueError(
            f"predict-locked requires the physical material lock manifest, NOT human annotation sheet {lpath.name!r}!"
        )

    items = lock_data.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError(f"Locked blind manifest {lpath} contains no `items` list.")

    # Verify strict disjointness from dev_isolation_manifest (`dev_overlap_count == 0`)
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
        raise ValueError(
            f"Locked blind pool violates dev-set isolation ({len(dev_overlaps)} contaminated items): {dev_overlaps[:5]}"
        )

    contract = load_study_input(config_path)
    active_honors = honor_registry or load_honor_registry()
    scholar_names = [
        contract.disambiguation.primary_name,
        *contract.disambiguation.english_names,
    ]

    out_dir = Path(output_dir) if output_dir is not None else (REPO_ROOT / "outputs" / "blind_predictions" / study_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "study.sqlite3"
    store = StudyStore(db_path)
    store.init_or_load_study(study_id, contract)
    gateway = OpenAICompatibleGateway(
        contract.model,
        store,
        client=gateway_client,
    )

    cdir = Path(cache_dir)
    sdir = Path(shared_dir)
    sha_cache_idx = index_pdf_cache_by_sha256(cdir)
    target_ids = [str(it["target_work_id"]) for it in items]
    targets_bundle = (
        custom_target_works
        if custom_target_works is not None
        else _resolve_target_works_offline(
            target_ids,
            shared_dir=sdir,
            cache_dir=cdir,
            sha_cache_idx=sha_cache_idx,
            author_id=contract.scholar_seed.candidate_author_id,
            store=store,
            study_id=study_id,
        )
    )
    citing_authors_memo: dict[str, dict[str, list[str]]] = {}

    git_commit = _current_git_commit()
    git_dirty = _current_git_dirty()
    agent_src_sha, agent_src_files = compute_agent_source_sha256(REPO_ROOT)
    prompt_bundle_sha, prompt_components_sha = _prompt_fingerprints()

    predicted_items: list[dict[str, Any]] = []
    readable_cnt = 0
    cov_loss_cnt = 0
    published_claims_total = 0
    abstained_readable_cnt = 0

    try:
        for it in items:
            idx_num = int(it["item_index"])
            tid = str(it["target_work_id"])
            cwid = str(it["citing_work_id"])
            edge_id = str(it.get("edge_id") or f"edge:{tid}<-{cwid}")
            lm = dict(it["locked_material"])
            locked_vid = str(lm.get("locked_version_id") or f"ver:{cwid}:{it.get('year') or 'unk'}")
            expected_sha = lm.get("content_sha256")
            access_st = str(lm.get("access_status") or "missing")
            is_readable = bool(lm.get("readable_for_annotation")) and access_st == "ok"

            t_work, t_range, contribs, target_evs = targets_bundle[tid]
            c_authors = list(it.get("authors") or []) or _resolve_citing_authors_offline(
                tid,
                cwid,
                shared_dir=sdir,
                memo_by_target=citing_authors_memo,
                allow_cached_tools=(gateway_client is None),
            )
            c_year = int(it["year"]) if it.get("year") is not None else None
            c_src_ids: dict[str, str] = {}
            if it.get("doi"):
                c_src_ids["doi"] = str(it["doi"])
            c_work = Work(
                work_id=cwid,
                title=str(it.get("title") or cwid),
                authors=c_authors,
                year=c_year,
                source_ids=c_src_ids,
                role="citing",
            )
            c_range = _paper_year_date_range(c_year)
            overlap = classify_author_overlap(t_work, c_work, scholar_names)

            if not is_readable:
                cov_loss_cnt += 1
                loss_stop = str(it.get("stop_reason") or f"locked_coverage_loss:{access_st}")
                predicted_items.append(
                    {
                        "item_index": idx_num,
                        "edge_id": edge_id,
                        "partition": "coverage_loss_not_semantic_negative",
                        "target_work_id": tid,
                        "citing_work_id": cwid,
                        "title": c_work.title,
                        "year": c_year,
                        "doi": it.get("doi"),
                        "blind_stratum": it.get("blind_stratum"),
                        "locked_version_id": locked_vid,
                        "content_sha256": expected_sha,
                        "readable_for_annotation": False,
                        "access_status": access_st,
                        "review_status": "abstained",
                        "stop_reason": loss_stop,
                        "published_predictions": [],
                        "rejected_or_abstained_candidates": [],
                        "published_person_attributions": [],
                        "edge_cost": {
                            "llm_requests": 0,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                        },
                    }
                )
                continue

            readable_cnt += 1
            if not expected_sha or len(str(expected_sha)) != 64:
                raise ValueError(f"Readable locked item {edge_id} missing valid 64-hex content_sha256!")

            pdf_path = sha_cache_idx.get(str(expected_sha))
            if pdf_path is None and lm.get("cache_filename"):
                cand_p = cdir / str(lm["cache_filename"])
                if cand_p.is_file():
                    pdf_path = cand_p
            if pdf_path is None or not pdf_path.is_file():
                raise FileNotFoundError(
                    f"Locked PDF for {edge_id} (sha256={expected_sha}, cache_filename={lm.get('cache_filename')}) "
                    f"not found in {cdir}; refusing to substitute or re-download!"
                )

            # Parse & verify exact byte SHA-256 against `expected_sha`!
            doc_idx = parse_pdf_full_document(
                pdf_path,
                expected_content_sha256=str(expected_sha),
                version_id=locked_vid,
                work_id=cwid,
                source_url=lm.get("source_url"),
            )
            pub_stage: Literal["published", "preprint", "unknown"] = (
                lm["publication_stage"]
                if lm.get("publication_stage") in {"published", "preprint", "unknown"}
                else "unknown"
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

            t_bind_preview = bind_target_references(doc_idx, target_work=t_work)
            rmap_preview = doc_idx.reference_map()
            bound_ref_texts = [
                rmap_preview[rid].effective_text
                for rid in t_bind_preview.matched_entry_ids
                if rid in rmap_preview
            ]
            t_preprint_range = extract_preprint_date_range_from_texts(
                [
                    *t_work.source_ids.values(),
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
                citing_work_id=cwid,
                version_ids=[locked_vid],
                sample_group="remainder_random",
                access="ok",
                chronology=chron,
                overlap=overlap,
                dev_contact_disclosed=False,
                blind_test_eligible=True,
            )

            outcome = await investigate_edge(
                study_id=study_id,
                edge=edge,
                target_work=t_work,
                citing_work=c_work,
                contributions=contribs,
                target_evidences=target_evs,
                registered_docs={locked_vid: doc_idx},
                registered_versions={locked_vid: v_obj},
                gateway=gateway,
                store=store,
                honor_registry=active_honors,
                excluded_scholar_names=scholar_names,
                soft_rounds=contract.budget.soft_exploration_rounds_per_edge,
                hard_max_rounds=contract.budget.hard_max_rounds_per_edge,
                enable_l3_semantic_checks=True,
                enable_l4_verifier=True,
                enable_level_c_visual=True,
                pdf_paths_by_version={locked_vid: pdf_path},
            )
            store.upsert_record(
                study_id,
                "locked_blind_edge_outcome",
                edge_id,
                outcome.model_dump(mode="json"),
            )

            ev_map = {e.evidence_id: e for e in outcome.evidence}
            pub_preds: list[dict[str, Any]] = []
            non_pub_preds: list[dict[str, Any]] = []
            for cl in outcome.claims:
                locs: list[dict[str, Any]] = []
                for grp in cl.support_sets:
                    for eid_r in grp:
                        if eid_r in ev_map:
                            e_it = ev_map[eid_r]
                            locs.append(
                                {
                                    "evidence_id": e_it.evidence_id,
                                    "kind": e_it.kind,
                                    "version_id": e_it.version_id,
                                    "content_sha256": e_it.content_sha256,
                                    "locator": e_it.locator.model_dump(mode="json"),
                                    "quote": e_it.quote,
                                }
                            )
                lim_locs: list[dict[str, Any]] = []
                for leid_r in cl.limiting_evidence_ids:
                    if leid_r in ev_map:
                        le_it = ev_map[leid_r]
                        lim_locs.append(
                            {
                                "evidence_id": le_it.evidence_id,
                                "kind": le_it.kind,
                                "version_id": le_it.version_id,
                                "content_sha256": le_it.content_sha256,
                                "locator": le_it.locator.model_dump(mode="json"),
                                "quote": le_it.quote,
                            }
                        )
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
                if cl.status == "published":
                    pub_preds.append(c_rec)
                else:
                    non_pub_preds.append(c_rec)

            published_claims_total += len(pub_preds)
            if not pub_preds:
                abstained_readable_cnt += 1

            p_toks = sum(a.prompt_tokens for a in outcome.model_attempts)
            c_toks = sum(a.completion_tokens for a in outcome.model_attempts)
            predicted_items.append(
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
                    "content_sha256": str(expected_sha),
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
                        a.model_dump(mode="json")
                        for a in outcome.attributions
                        if a.status == "published"
                    ],
                    "budget_summary": outcome.budget_summary,
                    "edge_cost": {
                        "llm_requests": len(outcome.model_attempts),
                        "prompt_tokens": p_toks,
                        "completion_tokens": c_toks,
                    },
                }
            )
    finally:
        await gateway.aclose()

    # Re-verify physical lock manifest was NOT modified during execution!
    lock_sha_after = hashlib.sha256(lpath.read_bytes()).hexdigest()
    assert lock_sha_after == lock_sha_before, "Locked blind manifest was mutated during execution!"

    budget_snap = store.get_budget_snapshot(study_id)
    llm_reqs = store.list_llm_requests(study_id)
    sealed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    predictions_doc = {
        "schema_version": 2,
        "artifact_kind": "frozen_locked_blind_predictions",
        "prediction_partition": "locked_blind_predictions",
        "study_id": study_id,
        "sealed_at_utc": sealed_at,
        "human_labels_read": False,
        "dev_overlap_count": 0,
        "provenance": {
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "agent_source_sha256": agent_src_sha,
            "agent_source_files": agent_src_files,
            "prompt_bundle_sha256": prompt_bundle_sha,
            "prompt_components_sha256": prompt_components_sha,
            "contract_sha256": contract.contract_sha256(),
            "lock_manifest_path": lpath.name,
            "lock_manifest_sha256": lock_sha_before,
            "model_name": contract.model.model_name,
            "temperature": contract.model.temperature,
            "budget_config": contract.budget.model_dump(mode="json"),
        },
        "summary_counts": {
            "total_locked_items": len(predicted_items),
            "readable_evaluated_items": readable_cnt,
            "coverage_loss_items": cov_loss_cnt,
            "published_claims_total": published_claims_total,
            "abstained_readable_items": abstained_readable_cnt,
            "llm_requests_total": len(llm_reqs),
            "prompt_tokens_total": budget_snap.used_input_tokens,
            "completion_tokens_total": budget_snap.used_output_tokens,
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
        "sealed_at_utc": sealed_at,
        "frozen_predictions_file": "frozen_locked_predictions.json",
        "frozen_predictions_sha256": preds_sha,
        "lock_manifest_sha256": lock_sha_before,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "agent_source_sha256": agent_src_sha,
        "prompt_bundle_sha256": prompt_bundle_sha,
        "counts": predictions_doc["summary_counts"],
        "layer_c_handoff_notice": (
            "DO NOT open frozen_locked_predictions.json before completing Annotator 1, Annotator 2, "
            "and Adjudication in blind_adjudication_blank.json. Once adjudicated gold is finalized with "
            "human_labels_populated=true, run `python -m agent evaluate-locked --predictions "
            "frozen_locked_predictions.json --gold <ADJUDICATED_GOLD>`."
        ),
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
        prompt_bundle_sha256=prompt_bundle_sha,
    )


def predict_locked_blind_set(**kwargs: Any) -> LockedBlindPredictionSummary:
    """Synchronous entrypoint for `python -m agent predict-locked`."""
    return asyncio.run(predict_locked_blind_set_async(**kwargs))


# ---------------------------------------------------------------------------
# F6.4 Deterministic Pairing & Evaluation (`evaluate-locked`)
# ---------------------------------------------------------------------------


def _safe_ratio(num: int, den: int) -> float | str:
    if den <= 0:
        return "not_applicable"
    return round(num / den, 4)


def _prf_dict(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p_den = tp + fp
    r_den = tp + fn
    prec = _safe_ratio(tp, p_den)
    rec = _safe_ratio(tp, r_den)
    if isinstance(prec, float) and isinstance(rec, float) and (prec + rec) > 0:
        f1: float | str = round(2.0 * prec * rec / (prec + rec), 4)
    elif p_den == 0 and r_den == 0:
        f1 = "not_applicable"
    elif isinstance(prec, str) or isinstance(rec, str):
        f1 = "not_applicable"
    else:
        f1 = 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_numerator": tp,
        "precision_denominator": p_den,
        "precision": prec,
        "recall_numerator": tp,
        "recall_denominator": r_den,
        "recall": rec,
        "f1": f1,
    }


def _normalize_gold_claim_unit(unit: dict[str, Any]) -> dict[str, Any]:
    """Normalize an adjudicated gold claim unit (supports orthogonal `semantics` or projected `action`)."""
    sem_raw = unit.get("semantics")
    action: str | None = unit.get("action")
    operation: str | None = unit.get("operation")
    purpose: str | None = unit.get("purpose")
    sentiment: str = str(unit.get("sentiment") or "neutral")

    if isinstance(sem_raw, dict):
        sem_obj = CitationSemantics.model_validate(sem_raw)
        proj_act, proj_sent, _ = project_semantics_to_legacy_action(sem_obj)
        action = action or proj_act
        sentiment = proj_sent
        operation = sem_obj.operation
        purpose = sem_obj.purpose
    elif operation and purpose:
        sem_obj2 = CitationSemantics.model_validate(
            {
                "object": str(unit.get("object") or "target_work"),
                "operation": operation,
                "purpose": purpose,
                "modification": str(unit.get("modification") or "unknown"),
                "evaluation": unit.get("evaluation"),
                "scope": str(unit.get("scope") or "cited_context"),
            }
        )
        proj_act2, proj_sent2, _ = project_semantics_to_legacy_action(sem_obj2)
        action = action or proj_act2
        sentiment = proj_sent2
    if not action:
        raise ValueError(f"Gold claim unit missing both `action` and `semantics`: {unit}")

    pages: set[int] = set()
    for p in unit.get("evidence_pages") or []:
        if isinstance(p, int):
            pages.add(p)
    if isinstance(unit.get("page"), int):
        pages.add(int(unit["page"]))

    spans: list[tuple[int, int, int]] = []
    quotes: list[str] = []
    for ev_loc in unit.get("evidence_locators") or unit.get("evidence_spans") or []:
        if isinstance(ev_loc, dict):
            pg = ev_loc.get("page")
            if isinstance(pg, int):
                pages.add(pg)
                cs = ev_loc.get("char_start")
                ce = ev_loc.get("char_end")
                if isinstance(cs, int) and isinstance(ce, int) and ce > cs:
                    spans.append((pg, cs, ce))
            if ev_loc.get("quote"):
                quotes.append(str(ev_loc["quote"]))
    for q in unit.get("evidence_quotes") or []:
        if isinstance(q, str) and q.strip():
            quotes.append(q.strip())
    if isinstance(unit.get("quote"), str) and unit["quote"].strip():
        quotes.append(unit["quote"].strip())

    return {
        "action": action,
        "operation": operation,
        "purpose": purpose,
        "sentiment": sentiment,
        "pages": pages,
        "spans": spans,
        "quotes": quotes,
    }


def _token_set(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{2,}", text.lower())}


def _predicted_claim_matches_gold_evidence(
    pred_claim: dict[str, Any],
    gold_unit: dict[str, Any],
) -> bool:
    """Page & interval/token-overlap evidence alignment (avoids brittle exact-sentence string equality)."""
    citing_kinds = {"body", "caption", "table", "footnote", "visual_region"}
    pred_locs = [
        loc
        for loc in (pred_claim.get("evidence_locators") or [])
        if isinstance(loc, dict) and loc.get("kind") in citing_kinds
    ]
    if not pred_locs:
        return False

    gold_spans: list[tuple[int, int, int]] = gold_unit["spans"]
    gold_pages: set[int] = gold_unit["pages"]
    gold_quotes: list[str] = gold_unit["quotes"]

    if gold_spans:
        for pl in pred_locs:
            loc = pl.get("locator") or {}
            pg = loc.get("page")
            cs = loc.get("char_start")
            ce = loc.get("char_end")
            if isinstance(pg, int) and isinstance(cs, int) and isinstance(ce, int):
                for gpg, gcs, gce in gold_spans:
                    if pg == gpg and max(cs, gcs) < min(ce, gce):
                        return True

    if gold_quotes:
        for pl in pred_locs:
            loc = pl.get("locator") or {}
            pg = loc.get("page")
            if gold_pages and isinstance(pg, int) and pg not in gold_pages:
                continue
            pq = str(pl.get("quote") or "")
            ptoks = _token_set(pq)
            for gq in gold_quotes:
                if gq.lower() in pq.lower() or pq.lower() in gq.lower():
                    return True
                gtoks = _token_set(gq)
                if ptoks and gtoks:
                    inter = len(ptoks & gtoks)
                    if inter / max(1, min(len(ptoks), len(gtoks))) >= 0.45:
                        return True
        return False

    if gold_pages:
        pred_pages = {
            int((pl.get("locator") or {}).get("page"))
            for pl in pred_locs
            if isinstance((pl.get("locator") or {}).get("page"), int)
        }
        return bool(pred_pages & gold_pages)

    return True


def _bipartite_match_claims(
    pred_claims: Sequence[dict[str, Any]],
    gold_units: Sequence[dict[str, Any]],
    *,
    require_evidence_match: bool = False,
) -> list[tuple[int, int, bool]]:
    """Maximum-cardinality greedy/augmenting bipartite matching between predicted claims and gold units."""
    adj: list[list[tuple[int, bool]]] = []
    for p in pred_claims:
        p_act = str(p.get("action") or "")
        p_sem = p.get("semantics") or {}
        p_op = p_sem.get("operation")
        candidates: list[tuple[int, bool]] = []
        for g_idx, g in enumerate(gold_units):
            act_ok = (p_act == g["action"]) or (
                bool(p_op) and bool(g["operation"]) and p_op == g["operation"] and p_act == g["action"]
            )
            if not act_ok:
                continue
            ev_ok = _predicted_claim_matches_gold_evidence(p, g)
            if require_evidence_match and not ev_ok:
                continue
            candidates.append((g_idx, ev_ok))
        # Prefer candidates where BOTH semantics and evidence location align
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

    return sorted(
        [(p_idx, g_idx, ev_ok) for g_idx, (p_idx, ev_ok) in matched_gold.items()],
        key=lambda t: t[0],
    )


def evaluate_locked_predictions(
    *,
    predictions_path: Path | str,
    gold_path: Path | str,
    output_path: Path | str | None = None,
) -> LockedBlindEvaluationReport:
    """Deterministically pair frozen blind predictions with adjudicated human gold & compute metrics (F6.4)."""
    ppath = Path(predictions_path)
    gpath = Path(gold_path)
    pbytes = ppath.read_bytes()
    gbytes = gpath.read_bytes()
    psha = hashlib.sha256(pbytes).hexdigest()
    gsha = hashlib.sha256(gbytes).hexdigest()

    pred_doc = json.loads(pbytes.decode("utf-8"))
    gold_doc = json.loads(gbytes.decode("utf-8"))

    if pred_doc.get("prediction_partition") != "locked_blind_predictions":
        raise ValueError(
            f"Refusing to evaluate non-locked prediction partition {pred_doc.get('prediction_partition')!r}; "
            "formal study or dev predictions must never be paired with the independent locked blind gold!"
        )
    if gold_doc.get("human_labels_populated") is not True:
        raise ValueError(
            "Adjudicated gold file has `human_labels_populated != True`; complete Layer C dual-annotator "
            "blind labeling and adjudication before computing formal evaluation metrics."
        )

    ann_schema = f"schema_v{gold_doc.get('schema_version')}"
    provenance = str(gold_doc.get("sheet_kind") or gold_doc.get("provenance") or "")
    if not gold_doc.get("schema_version") or not provenance:
        raise ValueError("Gold file is missing required `schema_version` or `sheet_kind`/`provenance` metadata.")

    pred_items = pred_doc.get("items")
    gold_items = gold_doc.get("items")
    if not isinstance(pred_items, list) or not isinstance(gold_items, list):
        raise ValueError("Both predictions and gold JSON files must contain an `items` list.")
    if len(pred_items) != len(gold_items):
        raise ValueError(
            f"Item count mismatch between predictions ({len(pred_items)}) and gold ({len(gold_items)})."
        )

    pred_by_edge = {str(it["edge_id"]): it for it in pred_items}
    gold_by_edge = {str(it["edge_id"]): it for it in gold_items}
    if set(pred_by_edge.keys()) != set(gold_by_edge.keys()):
        diff = sorted(set(pred_by_edge.keys()) ^ set(gold_by_edge.keys()))
        raise ValueError(f"Edge set mismatch between predictions and gold: {diff[:5]}")

    total_tp = 0
    total_fp = 0
    total_fn = 0
    ev_tp = 0
    ev_fp = 0
    ev_fn = 0
    per_act_counts: dict[str, list[int]] = {a: [0, 0, 0] for a in ALL_CLAIM_ACTIONS}
    per_op_counts: dict[str, list[int]] = {}
    total_pred_claims = 0
    attr_correct_claims = 0
    unsupported_claims = 0
    readable_items = 0
    cov_loss_items = 0
    abstained_readable = 0
    gold_positive_readable_papers = 0
    false_rejected_papers = 0
    total_prompt_toks = 0
    total_comp_toks = 0
    total_reqs = 0
    pairing_rows: list[dict[str, Any]] = []

    for edge_id in sorted(pred_by_edge.keys()):
        pit = pred_by_edge[edge_id]
        git = gold_by_edge[edge_id]
        glm = git.get("locked_material") or {}
        g_vid = str(git.get("locked_version_id") or glm.get("locked_version_id") or "")
        g_sha = git.get("content_sha256") or glm.get("content_sha256")
        p_vid = str(pit.get("locked_version_id") or "")
        p_sha = pit.get("content_sha256")

        # Strict 5-tuple identity check (`target_work_id`, `citing_work_id`, `edge_id`, `version_id`, `content_sha256`)
        if (
            str(pit.get("target_work_id")) != str(git.get("target_work_id"))
            or str(pit.get("citing_work_id")) != str(git.get("citing_work_id"))
            or p_vid != g_vid
            or (p_sha or None) != (g_sha or None)
        ):
            raise ValueError(
                f"Strict pairing mismatch on {edge_id}: pred=({pit.get('target_work_id')}, "
                f"{pit.get('citing_work_id')}, {p_vid}, {p_sha}) vs gold=({git.get('target_work_id')}, "
                f"{git.get('citing_work_id')}, {g_vid}, {g_sha})"
            )

        ag = git.get("adjudicated_gold")
        if not isinstance(ag, dict):
            raise ValueError(f"Gold item {edge_id} missing `adjudicated_gold` object.")

        is_readable = bool(pit.get("readable_for_annotation")) and pit.get("access_status") == "ok"
        if not is_readable:
            cov_loss_items += 1
            pairing_rows.append(
                {
                    "edge_id": edge_id,
                    "locked_version_id": p_vid,
                    "content_sha256": p_sha,
                    "disposition": "coverage_loss_excluded_from_semantic_negatives",
                }
            )
            continue

        if not ag.get("adjudicator_id"):
            raise ValueError(f"Readable gold item {edge_id} is missing `adjudicated_gold.adjudicator_id`.")

        readable_items += 1
        ec = pit.get("edge_cost") or {}
        total_reqs += int(ec.get("llm_requests") or 0)
        total_prompt_toks += int(ec.get("prompt_tokens") or 0)
        total_comp_toks += int(ec.get("completion_tokens") or 0)

        p_claims = list(pit.get("published_predictions") or [])
        g_units = [_normalize_gold_claim_unit(u) for u in (ag.get("gold_claim_units") or [])]

        if not p_claims:
            abstained_readable += 1
        if g_units:
            gold_positive_readable_papers += 1
            if not p_claims:
                false_rejected_papers += 1

        for pc in p_claims:
            total_pred_claims += 1
            locs = pc.get("evidence_locators") or []
            has_ref = any(isinstance(l, dict) and l.get("kind") == "reference_entry" for l in locs)
            has_body = any(
                isinstance(l, dict) and l.get("kind") in {"body", "caption", "table", "visual_region"}
                for l in locs
            )
            if has_ref and has_body and pit.get("binding") == "bound":
                attr_correct_claims += 1

        sem_matches = _bipartite_match_claims(p_claims, g_units, require_evidence_match=False)
        strict_ev_matches = _bipartite_match_claims(p_claims, g_units, require_evidence_match=True)

        matched_p_idxs = {m[0] for m in sem_matches}
        matched_g_idxs = {m[1] for m in sem_matches}
        strict_p_idxs = {m[0] for m in strict_ev_matches}

        item_tp = len(sem_matches)
        item_fp = len(p_claims) - item_tp
        item_fn = len(g_units) - item_tp
        total_tp += item_tp
        total_fp += item_fp
        total_fn += item_fn

        ev_item_tp = len(strict_ev_matches)
        ev_tp += ev_item_tp
        ev_fp += len(p_claims) - ev_item_tp
        ev_fn += len(g_units) - ev_item_tp
        unsupported_claims += len(p_claims) - len(strict_p_idxs)

        for p_i, g_i, _ in sem_matches:
            act_k = str(p_claims[p_i]["action"])
            per_act_counts.setdefault(act_k, [0, 0, 0])[0] += 1
            op_k = str((p_claims[p_i].get("semantics") or {}).get("operation") or act_k)
            per_op_counts.setdefault(op_k, [0, 0, 0])[0] += 1
        for p_i, pc in enumerate(p_claims):
            if p_i not in matched_p_idxs:
                act_k = str(pc["action"])
                per_act_counts.setdefault(act_k, [0, 0, 0])[1] += 1
                op_k = str((pc.get("semantics") or {}).get("operation") or act_k)
                per_op_counts.setdefault(op_k, [0, 0, 0])[1] += 1
        for g_i, gu in enumerate(g_units):
            if g_i not in matched_g_idxs:
                act_k = str(gu["action"])
                per_act_counts.setdefault(act_k, [0, 0, 0])[2] += 1
                op_k = str(gu.get("operation") or act_k)
                per_op_counts.setdefault(op_k, [0, 0, 0])[2] += 1

        pairing_rows.append(
            {
                "edge_id": edge_id,
                "locked_version_id": p_vid,
                "content_sha256": p_sha,
                "disposition": "evaluated_readable",
                "predicted_claims_count": len(p_claims),
                "gold_claim_units_count": len(g_units),
                "semantic_tp": item_tp,
                "semantic_and_evidence_tp": ev_item_tp,
                "fp": item_fp,
                "fn": item_fn,
            }
        )

    tot_toks = total_prompt_toks + total_comp_toks
    report = LockedBlindEvaluationReport(
        prediction_partition=str(pred_doc.get("prediction_partition")),
        study_id=str(pred_doc.get("study_id") or "unknown"),
        predictions_sha256=psha,
        gold_sha256=gsha,
        annotation_schema=ann_schema,
        gold_provenance=provenance,
        total_locked_items=len(pred_items),
        readable_evaluated_items=readable_items,
        coverage_loss_items=cov_loss_items,
        system_abstained_readable_items=abstained_readable,
        overall_action_metrics=_prf_dict(total_tp, total_fp, total_fn),
        per_action_metrics={
            act: _prf_dict(vals[0], vals[1], vals[2])
            for act, vals in per_act_counts.items()
        },
        per_operation_metrics={
            op: _prf_dict(vals[0], vals[1], vals[2])
            for op, vals in sorted(per_op_counts.items())
        },
        citation_attribution_accuracy={
            "numerator": attr_correct_claims,
            "denominator": total_pred_claims,
            "rate": _safe_ratio(attr_correct_claims, total_pred_claims),
        },
        evidence_alignment_metrics=_prf_dict(ev_tp, ev_fp, ev_fn),
        unsupported_claim_rate={
            "numerator": unsupported_claims,
            "denominator": total_pred_claims,
            "rate": _safe_ratio(unsupported_claims, total_pred_claims),
        },
        false_rejection_rate={
            "numerator": false_rejected_papers,
            "denominator": gold_positive_readable_papers,
            "rate": _safe_ratio(false_rejected_papers, gold_positive_readable_papers),
        },
        token_and_cost_metrics={
            "llm_requests_total": total_reqs,
            "prompt_tokens_total": total_prompt_toks,
            "completion_tokens_total": total_comp_toks,
            "total_tokens": tot_toks,
            "tokens_per_readable_paper": _safe_ratio(tot_toks, readable_items),
            "tokens_per_correct_finding": (
                round(tot_toks / ev_tp, 2) if ev_tp > 0 else "not_applicable"
            ),
            "requests_per_correct_finding": (
                round(total_reqs / ev_tp, 4) if ev_tp > 0 else "not_applicable"
            ),
        },
        per_item_pairing_and_matches=pairing_rows,
    )

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return report
