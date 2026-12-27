"""Clean 4-stage citation study orchestrator, shared edge runner, faithful resume, and offline replay (`agent/run.py`).

Stages:
1. Input contract & representative work selection (config-driven, zero scholar hardcoding).
2. Material acquisition & target contribution extraction (unified `acquisition.py` + 1-shot LLM/fallback).
3. Concurrent edge investigation (`bibliography.py` -> `investigator.py` -> `verifier.py` -> `honors.py`)
   plus optional recorded 1-round supplement (`<= 3` pairs/work).
4. Deterministic L5 publication, optional grounded synthesis, and atomic 7-file frozen snapshot export.
"""
from __future__ import annotations

from .defaults import DEFAULTS
from .discovery import identity_keys

import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Callable, Literal, Sequence

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from backend.share import SHARED as DEFAULT_SHARED_DIR
from backend.storage import CACHE, ROOT as REPO_ROOT, RUNS as DEFAULT_OUTPUTS_DIR

from .acquisition import acquire_alternate_open_pdf_version, acquire_and_register_work_material
from .audit import (
    SnapshotPdfAuditResult,
    compute_agent_source_sha256,
    index_pdf_cache_by_sha256,
    offline_network_guard,
    verify_snapshot_pdf_slices,
)
from .audit_norm import AuditPageIndex
from .bibliography import (
    ParsedReference,
    ReferenceBindingResult,
    _LLMBiblioChoice,
    bind_target_reference,
    bind_target_reference_with_fallback,
    parse_references,
)
from .contracts import (
    AgentEvent,
    CitationEdge,
    Claim,
    Contribution,
    DateRange,
    Evidence,
    EvidenceBundleExport,
    EvidenceLocator,
    PersonAttribution,
    ReportItem,
    StrictModel,
    StudyInputContract,
    VerificationRecord,
    Work,
    WorkVersion,
)
from .ecosystem import analyze_open_source_ecosystem_async
from .grounding import ground_quote
from .honors import (
    DEFAULT_HONOR_REGISTRY,
    EdgeIdentityAuditSummary,
    HonorAuditRegistry,
    audit_person_attributions_for_version,
    load_honor_registry,
    verify_core_authors_online_honors_async,
)
from .investigator import InvestigationResult, TurnTelemetry, investigate_paper
from .ledger import StudyLedger
from .llm import EndpointConfig, GatewayConfig, LLMGateway
from .metrics import (
    CURRENT_METRICS_SCHEMA_VERSION,
    METRICS_SCHEMA_V1,
    MetricsSchemaVersion,
    build_study_fact_table,
    compute_supplement_diagnostic,
    is_explicit_target_positive_evaluation,
)
from .parser import ParsedPaperDocument
from .prompts import (
    BIBLIO_RESOLVER_SYSTEM_PROMPT,
    REPORT_SYNTHESIZER_SYSTEM_PROMPT,
    prompt_bundle_sha256,
    prompt_components_sha256,
)
from .publication import (
    PublicationPolicy,
    archival_publication_policy,
    derive_atomic_report_items,
    evaluate as evaluate_publication,
)
from .report import (
    build_deterministic_fallback_synthesis,
    compute_coverage_summary,
    export_frozen_snapshot,
    validate_snapshot_directory,
    validate_synthesis_observation,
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
    extract_work_contributions_async,
    sample_citations_for_target,
    sample_citations_for_target_async,
    select_representative_works,
)
from .sources import (
    DEFAULT_STUDY_CONFIG_PATH,
    ScholarMaterialAdapter,
    ZeroConfigScholarSeed,
    compile_study_contract_with_llm_async,
    is_zero_config_preset_file,
    load_study_input,
    load_zero_config_seed_from_file,
    paper_dict_to_work,
)
from .verifier import VerifiedClaimResult, verify_investigation_findings


class EdgeRunOutcome(StrictModel):
    """Complete result of running the clean investigation + verification + honor pipeline on one edge."""

    edge: CitationEdge
    citing_version: WorkVersion | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    attributions: list[PersonAttribution] = Field(default_factory=list)
    events: list[AgentEvent] = Field(default_factory=list)
    identity_audit: EdgeIdentityAuditSummary | None = None
    telemetry: list[TurnTelemetry] = Field(default_factory=list)
    l4_prompt_tokens: int = 0
    l4_completion_tokens: int = 0
    l4_calls: int = 0
    stop_reason: str = ""
    rounds_executed: int = 0


class StudyRunSummary(StrictModel):
    study_id: str
    snapshot_id: str
    snapshot_dir: str
    total_edges: int
    published_claims: int
    published_attributions: int
    published_report_items: int
    academic_report_dir: str | None = None
    academic_report_pdf: str | None = None


class ReplayVerificationResult(StrictModel):
    study_id: str
    snapshot_id: str
    offline_enforced: bool = True
    manifest_valid: bool = True
    snapshot_metrics_schema_version: str = METRICS_SCHEMA_V1
    current_metrics_schema_version: str = CURRENT_METRICS_SCHEMA_VERSION
    coverage_matches_snapshot: bool = True
    coverage_matches_current_metrics: bool = True
    coverage_diff_fields: dict[str, dict[str, Any]] = Field(default_factory=dict)
    published_claim_ids: list[str] = Field(default_factory=list)
    published_attribution_ids: list[str] = Field(default_factory=list)
    published_report_item_ids: list[str] = Field(default_factory=list)
    pdf_audit: SnapshotPdfAuditResult | None = None
    # PDF audit only: per reference-sourced exploration result, whether its entry was re-resolved in the parent PDF.
    exploration_reference_links: dict[str, dict[str, Any]] = Field(default_factory=dict)


def current_git_commit() -> str:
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


def current_git_dirty() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return bool(out)
    except Exception:
        return False


def build_gateway_config(contract: StudyInputContract) -> GatewayConfig:
    """Build dual-endpoint `GatewayConfig` honoring `.env` overrides and `contract.model`."""
    load_dotenv(REPO_ROOT / ".env", interpolate=False)
    m = contract.model
    text_url = os.getenv(m.base_url_env) or os.getenv("LLM_BASE_URL") or DEFAULTS["base_url"]
    text_key = os.getenv(m.api_key_env) or os.getenv("LLM_API_KEY") or "EMPTY"
    text_model = os.getenv("LLM_MODEL") or m.model_name
    env_rpm = os.getenv("LLM_RPM_LIMIT")
    eff_rpm = int(env_rpm) if (env_rpm and env_rpm.isdigit()) else m.rpm_limit

    text_cfg = EndpointConfig(
        base_url=text_url,
        api_key=text_key,
        model_name=text_model,
        rpm_limit=eff_rpm,
        timeout_seconds=float(m.timeout_seconds),
    )

    v_url = os.getenv(m.vision_base_url_env) or os.getenv("VISION_LLM_BASE_URL")
    v_key = os.getenv(m.vision_api_key_env) or os.getenv("VISION_LLM_API_KEY")
    v_model = os.getenv("VISION_LLM_MODEL") or m.vision_model_name
    vision_cfg: EndpointConfig | None = None
    if v_url or v_key or v_model:
        vision_cfg = EndpointConfig(
            base_url=v_url or text_url,
            api_key=v_key or text_key,
            model_name=v_model or text_model,
            rpm_limit=eff_rpm,
            timeout_seconds=float(m.timeout_seconds),
        )

    l4_url = os.getenv("L4_VERIFIER_BASE_URL")
    l4_key = os.getenv("L4_VERIFIER_API_KEY")
    l4_model = os.getenv("L4_VERIFIER_MODEL")
    l4_cfg: EndpointConfig | None = None
    if l4_url or l4_key or l4_model:
        l4_cfg = EndpointConfig(
            base_url=l4_url or text_url,
            api_key=l4_key or text_key,
            model_name=l4_model or text_model,
            rpm_limit=eff_rpm,
            timeout_seconds=float(m.timeout_seconds),
        )

    thinking = dict(m.thinking_by_role)
    for aux_role in (
        "biblio_resolver",
        "contribution_extractor",
        "report_synthesizer",
        "lead_selector",
        "honor_verifier",
        "scholar_compiler",
        "ecosystem_analyst",
        "l4_verifier_fill",
        "l4_verifier_eval_fill",
        "l4_verifier_rewrite",
        "vision",
    ):
        thinking.setdefault(aux_role, False)
    env_think = os.getenv("LLM_ENABLE_THINKING")
    if env_think is not None and env_think.strip() != "":
        flag = env_think.strip().lower() in {"1", "true", "yes", "on"}
        for r in (
            "explorer",
            "l4_verifier",
            "biblio_resolver",
            "contribution_extractor",
            "report_synthesizer",
            "lead_selector",
            "honor_verifier",
            "scholar_compiler",
            "ecosystem_analyst",
        ):
            thinking[r] = flag
        thinking.setdefault("vision", False)

    return GatewayConfig(
        text=text_cfg,
        vision=vision_cfg,
        l4_verifier=l4_cfg,
        temperature=m.temperature,
        thinking_by_role=thinking,
    )


def _date_evidence_for_version(
    edge_id: str,
    version: WorkVersion,
    *,
    source_url: str | None = None,
) -> Evidence:
    dr = version.date_range
    return Evidence(
        evidence_id=f"ev:date:{edge_id}:{version.version_id}",
        kind="date",
        work_id=version.work_id,
        version_id=version.version_id,
        source_url=source_url or version.source_url,
        locator=EvidenceLocator(
            kind="metadata_record",
            note=f"version_date_basis={dr.date_basis}",
        ),
        quote=f"version={version.version_id} date_range={dr.date_from or '?'}..{dr.date_to or '?'} basis={dr.date_basis}",
        verified=True,
        metadata={"date_from": dr.date_from, "date_to": dr.date_to, "date_basis": dr.date_basis},
    )


def _build_audit_index(doc: ParsedPaperDocument, source_url: str | None) -> AuditPageIndex:
    return AuditPageIndex(
        work_id=doc.work_id,
        version_id=doc.version_id,
        content_sha256=doc.content_sha256,
        normalizer_version=doc.audit_pages.normalizer_version,
        pages=doc.audit_pages.pages,
        text_sha256=doc.audit_pages.text_sha256,
        source_url=source_url,
    )


# ---------------------------------------------------------------------------
# Shared Clean Edge Investigation Coordinator (reused by run / blind_eval / experiments)
# ---------------------------------------------------------------------------


def _date_range_from_arxiv_id(raw_arxiv: str | None) -> DateRange | None:
    """Convert an arXiv identifier like `2410.06885` or `arXiv:2410.06885v1` into a conservative month bound."""
    if not raw_arxiv:
        return None
    m = re.search(r"(\d{4})\.\d{4,5}", str(raw_arxiv))
    if not m:
        return None
    yymm = m.group(1)
    yr = 2000 + int(yymm[:2])
    mo = int(yymm[2:4])
    if not (1 <= mo <= 12):
        return None
    last_day = (
        31
        if mo in {1, 3, 5, 7, 8, 10, 12}
        else (30 if mo in {4, 6, 9, 11} else (29 if yr % 4 == 0 else 28))
    )
    return DateRange(
        date_from=f"{yr:04d}-{mo:02d}-01",
        date_to=f"{yr:04d}-{mo:02d}-{last_day:02d}",
        date_basis="month_bound",
    )


DEFAULT_BLIND_EXCLUSION_MANIFEST_PATH = (
    REPO_ROOT / "agent" / "config" / "blind_set_exclusion_manifest.json"
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _safe_rel_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except Exception:
        return path.name


def load_blind_set_isolation_audit(
    output_root: Path,
    *,
    fallback_manifest_path: Path | None = DEFAULT_BLIND_EXCLUSION_MANIFEST_PATH,
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Load locked blind-test citing IDs with strict fail-fast validation & structured audit metadata.

    Search order:
    1. `<output_root>/p2_semantics/blind_material_lock_27.json` (physical lock)
    2. `outputs/p2_semantics/blind_material_lock_27.json` (default physical lock)
    3. `agent/config/blind_set_exclusion_manifest.json` (Git-tracked zero-prediction exclusion manifest)

    If a candidate file exists on disk but is corrupt/malformed, raises `ValueError` instead of
    silently falling back to an empty exclusion set.
    """
    candidates: list[tuple[Path, str]] = [
        (output_root / "p2_semantics" / "blind_material_lock_27.json", "physical_lock"),
        (DEFAULT_OUTPUTS_DIR / "p2_semantics" / "blind_material_lock_27.json", "physical_lock"),
    ]
    if fallback_manifest_path is not None:
        candidates.append((fallback_manifest_path, "git_exclusion_manifest"))

    seen_resolved: set[Path] = set()
    for lp, kind in candidates:
        res_p = lp.resolve()
        if res_p in seen_resolved or not lp.is_file():
            continue
        seen_resolved.add(res_p)
        raw_bytes = lp.read_bytes()
        try:
            doc = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupt blind-set exclusion file {lp.name}: {exc}") from exc
        if not isinstance(doc, dict) or not isinstance(doc.get("items"), list) or not doc["items"]:
            raise ValueError(f"Malformed blind-set exclusion file {lp.name}: missing non-empty `items` list.")

        out: dict[str, set[str]] = {}
        edge_cnt = 0
        blocked_keys = set()
        for idx, item in enumerate(doc["items"]):
            if not isinstance(item, dict):
                raise ValueError(f"Malformed entry at items[{idx}] in {lp.name}.")
            tid = str(item.get("target_work_id") or "").strip()
            cid = str(item.get("citing_work_id") or "").strip()
            if not tid or not cid:
                raise ValueError(f"Missing target_work_id/citing_work_id at items[{idx}] in {lp.name}.")
            blocked_keys.update(identity_keys(item))
            out.setdefault(tid, set()).add(cid)
            edge_cnt += 1

        if kind == "physical_lock":
            lock_sha = hashlib.sha256(raw_bytes).hexdigest()
        else:
            lock_sha = str(doc.get("source_lock_manifest_sha256") or "").strip()
            if not _HEX64_RE.fullmatch(lock_sha):
                raise ValueError(
                    f"Malformed Git exclusion manifest {lp.name}: invalid `source_lock_manifest_sha256` ({lock_sha!r})."
                )

        audit = {
            "enabled": True,
            "lock_source": _safe_rel_path(lp),
            "lock_source_kind": kind,
            "lock_manifest_sha256": lock_sha,
            "locked_citing_edges_total": edge_cnt,
            "identity_key_hashes": sorted(blocked_keys),
            "locked_citing_ids_by_target_counts": {t: len(s) for t, s in sorted(out.items())},
            "excluded_candidates_by_target": {},
            "excluded_candidates_total": 0,
            "historical_contact_disclosure": (
                f"本次正式运行依据 {edge_cnt} 条锁定盲测引用边排除施引文献；早期版本快照在锁定清单生成前曾接触部分同源文献，"
                "正式盲测结论仅以冻结锁之后的独立 blind_eval 为准。"
            ),
        }
        return out, audit

    return {}, {
        "enabled": False,
        "lock_source": None,
        "lock_source_kind": "none_found",
        "lock_manifest_sha256": None,
        "locked_citing_edges_total": 0,
        "locked_citing_ids_by_target_counts": {},
        "excluded_candidates_by_target": {},
        "excluded_candidates_total": 0,
        "historical_contact_disclosure": "未检测到锁定盲测隔离清单。",
    }


def _load_locked_blind_citing_ids_by_target(output_root: Path) -> dict[str, set[str]]:
    """Load physically locked or Git-tracked blind-test citing work IDs per target."""
    by_target, _audit = load_blind_set_isolation_audit(output_root)
    return by_target


def _infer_target_preprint_range_from_binding(
    binding: ReferenceBindingResult,
    target_work: Work,
) -> DateRange | None:
    """Infer a conservative preprint date range when the citing paper's bound reference cites a target preprint."""
    best: DateRange | None = None
    for mr in binding.matched_refs:
        if mr.arxiv_id and len(mr.arxiv_id) >= 4 and mr.arxiv_id[:4].isdigit():
            yr = 2000 + int(mr.arxiv_id[:2])
            mo = int(mr.arxiv_id[2:4])
            if 1 <= mo <= 12:
                last_day = (
                    31
                    if mo in {1, 3, 5, 7, 8, 10, 12}
                    else (30 if mo in {4, 6, 9, 11} else (29 if yr % 4 == 0 else 28))
                )
                cand = DateRange(
                    date_from=f"{yr:04d}-{mo:02d}-01",
                    date_to=f"{yr:04d}-{mo:02d}-{last_day:02d}",
                    date_basis="month_bound",
                )
                if best is None or (cand.date_from or "9999") < (best.date_from or "9999"):
                    best = cand
        elif mr.base_year is not None and target_work.year is not None and mr.base_year < target_work.year:
            cand = DateRange(
                date_from=f"{mr.base_year:04d}-01-01",
                date_to=f"{mr.base_year:04d}-12-31",
                date_basis="year_bound",
            )
            if best is None or (cand.date_from or "9999") < (best.date_from or "9999"):
                best = cand
    return best


async def investigate_edge_clean(
    *,
    study_id: str,
    edge: CitationEdge,
    target_work: Work,
    citing_work: Work,
    citing_version: WorkVersion,
    doc: ParsedPaperDocument,
    contributions: Sequence[Contribution],
    target_evidences: Sequence[Evidence],
    gateway: LLMGateway,
    ledger: StudyLedger,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
    excluded_scholar_names: Sequence[str] = (),
    allow_exploration_tools: bool = True,
    static_window_token_budget: int | None = None,
    enable_l4_verifier: bool = True,
    experiment_unverified: bool = False,
    target_published_range: DateRange | None = None,
    target_preprint_range: DateRange | None = None,
    raw_citing_row: dict[str, Any] | None = None,
    allow_network: bool = False,
    cache_dir: Path = CACHE,
    sha_cache_index: dict[str, Path] | None = None,
    recognized_honors: Sequence[str] = (),
    online_honor_cache: dict[str, dict[str, Any]] | None = None,
    http_get: Callable[..., Any] | None = None,
    http_post: Callable[..., Any] | None = None,
    on_event: Callable[[AgentEvent], None] | None = None,
    event_seq_start: int = 1,
    max_turns_tier1: int = 4,
    max_turns_tier2: int = 6,
) -> EdgeRunOutcome:
    """Run bibliography binding (+ 1-step fallback PDF switch) -> Append-Only investigation -> L4 -> honors -> L5."""
    out_edge = edge.model_copy(deep=True)

    aliases = list(dict.fromkeys(a for c in contributions for a in [c.name, *c.aliases] if a.strip()))
    generics = list(dict.fromkeys(g for c in contributions for g in c.generic_mechanisms if g.strip()))
    contrib_id = contributions[0].contribution_id if contributions else None
    target_contrib_ev_ids = [
        ev.evidence_id for ev in target_evidences if ev.kind == "work_contribution"
    ]

    events: list[AgentEvent] = []
    seq = event_seq_start

    def _add_event(
        source: Literal["model", "rule"],
        action: str,
        reason: str,
        *,
        result_ids: list[str] | None = None,
        stop_reason: str | None = None,
        cost: dict[str, Any] | None = None,
        req_ids: list[str] | None = None,
    ) -> None:
        nonlocal seq
        evt = AgentEvent(
            event_id=f"evt:{out_edge.edge_id}:{seq}",
            sequence=seq,
            edge_id=out_edge.edge_id,
            source=source,
            action=action,
            reason=reason,
            result_ids=result_ids or [],
            stop_reason=stop_reason,
            cost=cost or {},
            source_request_ids=req_ids or [],
        )
        events.append(evt)
        seq += 1
        if on_event is not None:
            try:
                on_event(evt)
            except Exception:
                pass

    async def _bind_doc_with_llm_fallback(
        cand_doc: ParsedPaperDocument,
        step_tag: str,
    ) -> ReferenceBindingResult:
        det = bind_target_reference(cand_doc, target_work)
        if det.status == "bound" or not parse_references(cand_doc):
            return det

        async def _llm_disambiguate(tgt: Work, ranked_refs: list[ParsedReference]) -> _LLMBiblioChoice:
            ref_lines = "\n".join(f"- {r.ref_id} (p.{r.page}): {r.raw_text[:320]}" for r in ranked_refs)
            t_ids = ", ".join(f"{k}={v}" for k, v in (tgt.source_ids or {}).items() if v)
            res = await gateway.chat_structured(
                messages=[
                    {"role": "system", "content": BIBLIO_RESOLVER_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Target Paper: {tgt.title}\n"
                            f"Authors: {', '.join((tgt.authors or [])[:8])}\n"
                            f"Year: {tgt.year or 'unknown'} | IDs: {t_ids or 'none'}\n\n"
                            f"Candidate Reference Entries:\n{ref_lines}"
                        ),
                    },
                ],
                response_model=_LLMBiblioChoice,
                role="biblio_resolver",
                edge_id=out_edge.edge_id,
                step_id=step_tag,
                max_tokens=400,
            )
            if res.ok and res.parsed is not None:
                _add_event(
                    "model",
                    "biblio_llm_disambiguate",
                    f"step={step_tag} matched={res.parsed.matched_ref_ids}",
                    result_ids=list(res.parsed.matched_ref_ids),
                    cost={
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "elapsed_ms": res.elapsed_ms,
                    },
                    req_ids=[res.request_key] if res.request_key else [],
                )
                return res.parsed
            return _LLMBiblioChoice(matched_ref_ids=[], conflict_ref_ids=[], reason="fallback_failed")

        return await bind_target_reference_with_fallback(
            cand_doc, target_work, llm_disambiguator=_llm_disambiguate
        )

    # 1. Bibliography binding + 1-step alternate open PDF self-healing BEFORE creating any version-bound evidence!
    binding: ReferenceBindingResult = await _bind_doc_with_llm_fallback(doc, "biblio_fallback_primary")
    if binding.status != "bound" and (raw_citing_row is not None or allow_network):
        alt_acq = await asyncio.to_thread(
            acquire_alternate_open_pdf_version,
            citing_work,
            exclude_content_sha256s={doc.content_sha256},
            exclude_urls={u for u in (citing_version.source_url,) if u},
            raw_row=raw_citing_row,
            allow_network=allow_network,
            ledger=ledger,
            study_id=study_id,
            cache_dir=cache_dir,
            sha_cache_index=sha_cache_index,
            source_run_id=study_id,
            http_get=http_get,
        )
        if alt_acq is not None and alt_acq.parsed_doc is not None and alt_acq.version is not None:
            alt_ver = alt_acq.version
            alt_doc = alt_acq.parsed_doc
            if alt_ver.version_id == citing_version.version_id:
                distinct_vid = f"{alt_ver.version_id}:alt_{alt_doc.content_sha256[:8]}"
                alt_ver = alt_ver.model_copy(update={"version_id": distinct_vid})
                alt_doc = alt_doc.model_copy(update={"version_id": distinct_vid})
            alt_binding = await _bind_doc_with_llm_fallback(alt_doc, "biblio_fallback_alternate")
            if alt_binding.status == "bound":
                discarded_vid = citing_version.version_id
                primary_diag = binding.diagnostic
                citing_version = alt_ver
                doc = alt_doc
                binding = alt_binding
                out_edge.chronology = classify_chronology(
                    target_published_range=target_published_range,
                    target_preprint_range=target_preprint_range,
                    citing_range=citing_version.date_range,
                )
                _add_event(
                    "rule",
                    "switch_to_alternate_version",
                    f"Switched from {discarded_vid} ({primary_diag}) to {citing_version.version_id} ({citing_version.source_url})",
                    result_ids=[citing_version.version_id],
                )

    # Lock edge strictly onto the single active `version_id` before constructing `date_ev` or `byline`
    out_edge.version_ids = [citing_version.version_id]
    all_evs: list[Evidence] = list(target_evidences)
    date_ev = _date_evidence_for_version(out_edge.edge_id, citing_version)
    all_evs.append(date_ev)

    # 2. Fast local Page-1 honor/byline audit (printed Fellow + local honor_registry.json)
    audit_idx = _build_audit_index(doc, citing_version.source_url)
    honor_evs, raw_attrs, id_audit = audit_person_attributions_for_version(
        edge=out_edge,
        citing_work=citing_work,
        citing_version=citing_version,
        audit_pages=audit_idx,
        version_date_evidence_id=date_ev.evidence_id,
        honor_registry=honor_registry,
        excluded_scholar_names=excluded_scholar_names,
    )
    all_evs.extend(honor_evs)
    out_edge.identity_audit = id_audit.model_dump(mode="json")

    out_edge.binding = (
        "bound"
        if binding.status == "bound"
        else ("ambiguous" if binding.status == "ambiguous" else "unbound")
    )
    if (
        binding.status == "bound"
        and out_edge.chronology in {"invalid_order", "undetermined"}
        and target_preprint_range is None
    ):
        inferred_pre = _infer_target_preprint_range_from_binding(binding, target_work)
        if inferred_pre is not None:
            refined = classify_chronology(
                target_published_range=target_published_range,
                target_preprint_range=inferred_pre,
                citing_range=citing_version.date_range,
            )
            if refined != out_edge.chronology:
                out_edge.chronology = refined
                _add_event(
                    "rule",
                    "refine_preprint_chronology",
                    f"bound_ref_preprint={inferred_pre.date_from}..{inferred_pre.date_to} -> {refined}",
                )
    _add_event(
        "rule",
        "bind_target_reference",
        f"binding={binding.status} ({binding.diagnostic})",
        result_ids=[r.ref_id for r in binding.matched_refs],
    )

    if binding.status != "bound" or not binding.matched_refs:
        out_edge.review_status = "abstained"
        out_edge.stop_reason = f"reference_binding_{binding.status}"
        _add_event("rule", "abstain_unbound", out_edge.stop_reason, stop_reason=out_edge.stop_reason)
        pub = evaluate_publication(
            [],
            all_evs,
            PublicationPolicy(require_independent_honor_source=True, require_l4_for_strong_claims=enable_l4_verifier),
            attributions=raw_attrs,
            edges=[out_edge],
            versions=[citing_version],
        )
        return EdgeRunOutcome(
            edge=out_edge,
            citing_version=citing_version,
            evidence=all_evs,
            claims=[],
            attributions=pub.attributions,
            events=events,
            identity_audit=id_audit,
            stop_reason=out_edge.stop_reason,
            rounds_executed=0,
        )

    # Ground primary matched reference entry onto frozen `norm-v2` coordinates
    ref_ev_ids: list[str] = []
    for r_idx, mr in enumerate(binding.matched_refs[:2], 1):
        r_slice = ground_quote(mr.raw_text, doc.audit_pages, page_hint=mr.page)
        if r_slice is not None:
            ref_eid = f"ev:ref:{out_edge.edge_id}:{r_idx}"
            all_evs.append(
                Evidence(
                    evidence_id=ref_eid,
                    kind="reference_entry",
                    work_id=citing_work.work_id,
                    version_id=doc.version_id,
                    source_url=citing_version.source_url,
                    locator=EvidenceLocator(
                        kind="pdf_char_range",
                        page=r_slice.page,
                        section="References",
                        char_start=r_slice.char_start,
                        char_end=r_slice.char_end,
                        normalizer_version=r_slice.normalizer_version,
                        page_text_sha256=r_slice.page_text_sha256,
                    ),
                    quote=r_slice.exact_quote,
                    content_sha256=doc.content_sha256,
                    verified=True,
                )
            )
            ref_ev_ids.append(ref_eid)
    if not ref_ev_ids:
        # Fallback metadata reference entry if PDF ref line was ungroundable
        mr0 = binding.matched_refs[0]
        ref_eid = f"ev:ref:{out_edge.edge_id}:meta"
        all_evs.append(
            Evidence(
                evidence_id=ref_eid,
                kind="reference_entry",
                work_id=citing_work.work_id,
                version_id=doc.version_id,
                source_url=citing_version.source_url,
                locator=EvidenceLocator(kind="pdf_page_note", page=mr0.page, note=f"ref_id={mr0.ref_id}"),
                quote=mr0.raw_text[:500],
                content_sha256=doc.content_sha256,
                verified=True,
            )
        )
        ref_ev_ids.append(ref_eid)

    # 3. Append-Only Native Tool Calling Investigation
    inv: InvestigationResult = await investigate_paper(
        edge_id=out_edge.edge_id,
        target=target_work,
        citing=citing_work,
        doc=doc,
        binding=binding,
        gateway=gateway,
        ledger=ledger,
        study_id=study_id,
        aliases=aliases,
        generic_mechanisms=generics,
        max_turns_tier1=max_turns_tier1,
        max_turns_tier2=max_turns_tier2,
        allow_exploration_tools=allow_exploration_tools,
        static_window_token_budget=static_window_token_budget,
    )
    for t in inv.telemetry:
        act_name = t.tool_names[0] if t.tool_names else "model_turn"
        _add_event(
            "model",
            act_name,
            f"tier={inv.tier} turn={t.turn} tools={t.tool_names}",
            cost={
                "prompt_tokens": t.prompt_tokens,
                "completion_tokens": t.completion_tokens,
                "cached_tokens": t.cached_tokens,
                "elapsed_ms": t.elapsed_ms,
            },
            req_ids=[t.request_key],
        )

    if inv.status == "failed":
        out_edge.review_status = "failed"
        out_edge.stop_reason = inv.stop_reason
        _add_event("rule", "fail_gateway", inv.stop_reason, stop_reason=inv.stop_reason)
        pub = evaluate_publication(
            [],
            all_evs,
            PublicationPolicy(require_independent_honor_source=True, require_l4_for_strong_claims=enable_l4_verifier),
            attributions=raw_attrs,
            edges=[out_edge],
            versions=[citing_version],
        )
        return EdgeRunOutcome(
            edge=out_edge,
            citing_version=citing_version,
            evidence=all_evs,
            claims=[],
            attributions=pub.attributions,
            events=events,
            identity_audit=id_audit,
            telemetry=inv.telemetry,
            stop_reason=inv.stop_reason,
            rounds_executed=len(inv.telemetry),
        )

    # 4. Semantic projection + Independent Debiased L4 Verification
    if enable_l4_verifier:
        verified_results: list[VerifiedClaimResult] = await verify_investigation_findings(
            investigation=inv,
            target=target_work,
            citing=citing_work,
            doc=doc,
            gateway=gateway,
            aliases=aliases,
            contributions=contributions,
        )
    else:
        # Ablation Group C (`autonomous_no_verifier`): deterministic projection only, zero L4 calls
        from .contracts import project_semantics_to_legacy

        verified_results = []
        for gf in inv.grounded_findings:
            ev_ids_tmp = [f"q:{s.page}:{s.char_start}-{s.char_end}" for s in gf.grounded_body]
            lim_ids_tmp = [f"q:{s.page}:{s.char_start}-{s.char_end}" for s in gf.grounded_limiting]
            sem = gf.finding.to_semantics(evidence_ids=ev_ids_tmp, limiting_ids=lim_ids_tmp)
            act, sent, stgt = project_semantics_to_legacy(sem, raw_operation=gf.finding.operation)
            verified_results.append(
                VerifiedClaimResult(
                    grounded=gf,
                    semantics=sem,
                    action=act,
                    sentiment=sent,
                    sentiment_target=stgt,
                    statement_zh=gf.finding.statement_zh.strip(),
                    l4_checked=False,
                    approved=True,
                )
            )

    # 5. Materialize `Evidence` & `Claim` records with exact `norm-v2` coordinates & DNF support_sets
    raw_claims: list[Claim] = []
    l4_pt = 0
    l4_ct = 0
    l4_calls = 0

    for c_idx, vc in enumerate(verified_results, 1):
        claim_id = f"claim:{out_edge.edge_id}:{c_idx}"
        body_ev_ids: list[str] = []
        lim_ev_ids: list[str] = []

        for q_i, sl in enumerate(vc.grounded.grounded_body, 1):
            eid = f"ev:body:{out_edge.edge_id}:{c_idx}:q{q_i}"
            all_evs.append(
                Evidence(
                    evidence_id=eid,
                    kind="body",
                    work_id=citing_work.work_id,
                    version_id=doc.version_id,
                    source_url=citing_version.source_url,
                    locator=EvidenceLocator(
                        kind="pdf_char_range",
                        page=sl.page,
                        char_start=sl.char_start,
                        char_end=sl.char_end,
                        normalizer_version=sl.normalizer_version,
                        page_text_sha256=sl.page_text_sha256,
                    ),
                    quote=sl.exact_quote,
                    content_sha256=doc.content_sha256,
                    verified=True,
                )
            )
            body_ev_ids.append(eid)

        for v_i, vo in enumerate(vc.grounded.visual_observations, 1):
            eid = f"ev:vis:{out_edge.edge_id}:{c_idx}:v{v_i}"
            all_evs.append(
                Evidence(
                    evidence_id=eid,
                    kind="visual_region",
                    work_id=citing_work.work_id,
                    version_id=doc.version_id,
                    source_url=citing_version.source_url,
                    locator=vo.locator,
                    quote=f"[{vo.region_id}] {vo.observation[:480]}",
                    content_sha256=doc.content_sha256,
                    verified=True,
                )
            )
            body_ev_ids.append(eid)

        for l_i, sl in enumerate(vc.grounded.grounded_limiting, 1):
            eid = f"ev:lim:{out_edge.edge_id}:{c_idx}:l{l_i}"
            all_evs.append(
                Evidence(
                    evidence_id=eid,
                    kind="body",
                    work_id=citing_work.work_id,
                    version_id=doc.version_id,
                    source_url=citing_version.source_url,
                    locator=EvidenceLocator(
                        kind="pdf_char_range",
                        page=sl.page,
                        char_start=sl.char_start,
                        char_end=sl.char_end,
                        normalizer_version=sl.normalizer_version,
                        page_text_sha256=sl.page_text_sha256,
                    ),
                    quote=sl.exact_quote,
                    content_sha256=doc.content_sha256,
                    verified=True,
                )
            )
            lim_ev_ids.append(eid)

        review_records: list[VerificationRecord] = [
            VerificationRecord(
                target_object_id=claim_id,
                layer="L2_source",
                check_name="quote_grounder_norm_v2",
                verdict="PASS",
                reason=f"Grounded {len(body_ev_ids)} body/visual + {len(ref_ev_ids)} ref slice(s) to norm-v2.",
                evidence_ids=[*ref_ev_ids[:1], *body_ev_ids],
            )
        ]
        if vc.l4_checked:
            l4_calls += 1
            l4_pt += vc.l4_prompt_tokens
            l4_ct += vc.l4_completion_tokens
            review_records.append(
                VerificationRecord(
                    target_object_id=claim_id,
                    layer="L4_semantic",
                    check_name="debiased_l4_verifier",
                    verdict=vc.l4_verdict or "INSUFFICIENT_CONTEXT",
                    reason=vc.l4_reason or "l4_checked",
                    evidence_ids=body_ev_ids,
                    round_index=1,
                    evaluated_subject=vc.evaluated_subject,
                    evaluation_phrase_verbatim=vc.evaluation_phrase_verbatim,
                    evaluation_subject_alignment=vc.evaluation_subject_alignment,
                    gate_action=vc.evaluation_gate_action,
                )
            )
            if vc.evaluation_gate_action in {
                "l4_evaluation_gate_downgrade",
                "l4_evaluation_incomplete",
                "l4_pure_evaluate_rejected",
            }:
                review_records.append(
                    VerificationRecord(
                        target_object_id=claim_id,
                        layer="L4_semantic",
                        check_name=vc.evaluation_gate_action,
                        verdict="SUPPORTED" if vc.approved else "REJECT",
                        reason=vc.evaluation_gate_reason or vc.evaluation_gate_action,
                        evidence_ids=body_ev_ids,
                        round_index=2,
                        evaluated_subject=vc.evaluated_subject,
                        evaluation_phrase_verbatim=vc.evaluation_phrase_verbatim,
                        evaluation_subject_alignment=vc.evaluation_subject_alignment,
                        gate_action=vc.evaluation_gate_action,
                    )
                )
            elif vc.l4_verdict == "RESTRICT_SCOPE" and vc.approved and vc.l4_revision_applied:
                review_records.append(
                    VerificationRecord(
                        target_object_id=claim_id,
                        layer="L4_semantic",
                        check_name="restrict_scope_applied",
                        verdict="SUPPORTED",
                        reason="Applied L4 RESTRICT_SCOPE revised_semantics and revised_statement_zh.",
                        evidence_ids=body_ev_ids,
                        round_index=2,
                        evaluated_subject=vc.evaluated_subject,
                        evaluation_phrase_verbatim=vc.evaluation_phrase_verbatim,
                        evaluation_subject_alignment=vc.evaluation_subject_alignment,
                        gate_action=vc.evaluation_gate_action,
                    )
                )
            l4_mode_tag = "heterogeneous" if gateway.config.is_heterogeneous_l4 else "homogeneous_fallback"
            _add_event(
                "model",
                "l4_falsification",
                f"claim={claim_id} verdict={vc.l4_verdict} approved={vc.approved} gate={vc.evaluation_gate_action or 'none'} mode={l4_mode_tag}",
                result_ids=[claim_id],
                cost={
                    "prompt_tokens": vc.l4_prompt_tokens,
                    "completion_tokens": vc.l4_completion_tokens,
                    "elapsed_ms": vc.l4_elapsed_ms,
                },
                req_ids=[vc.l4_request_key] if vc.l4_request_key else [],
            )

        support_group = list(dict.fromkeys([*target_contrib_ev_ids[:1], date_ev.evidence_id, *ref_ev_ids[:1], *body_ev_ids]))
        sem_final = vc.semantics.model_copy(
            update={"evidence_ids": body_ev_ids, "limiting_evidence_ids": lim_ev_ids}
        )
        raw_claims.append(
            Claim(
                claim_id=claim_id,
                edge_id=out_edge.edge_id,
                contribution_id=contrib_id,
                subject=citing_work.title[:120],
                action=vc.action,
                object=sem_final.object,
                scope=sem_final.scope,
                sentiment=vc.sentiment,
                sentiment_target=vc.sentiment_target,
                text=vc.statement_zh,
                support_sets=[support_group] if support_group else [],
                limiting_evidence_ids=lim_ev_ids,
                review=review_records,
                status="candidate" if vc.approved else "rejected",
                reason=None if vc.approved else (vc.l4_reason or "rejected_by_l4"),
                experiment_unverified=experiment_unverified,
                semantics=sem_final,
            )
        )

    # 5b. Post-L4 Real-Time Online Honor Verification for Core Authors on Approved Positive Edges
    has_positive_approved = any(
        c.status == "candidate"
        and (
            c.action in {"adopt", "extend", "reuse_resource"}
            or is_explicit_target_positive_evaluation(c)
        )
        for c in raw_claims
    )
    printed_lead = any(x.get("reason") == "printed_honor_needs_independent_source"
                       for x in id_audit.homonym_or_affiliation_ambiguities)
    if allow_network and out_edge.overlap != "self_citation" and (has_positive_approved or printed_lead):
        online_evs, online_attrs, id_audit, online_q = await verify_core_authors_online_honors_async(
            edge=out_edge,
            citing_work=citing_work,
            citing_version=citing_version,
            audit_pages=audit_idx,
            version_date_evidence_id=date_ev.evidence_id,
            existing_attributions=raw_attrs,
            existing_summary=id_audit,
            gateway=gateway,
            ledger=ledger,
            study_id=study_id,
            recognized_honors=recognized_honors,
            raw_citing_row=raw_citing_row,
            excluded_scholar_names=excluded_scholar_names,
            allow_network=allow_network,
            cache_dir=cache_dir,
            session_cache=online_honor_cache,
            http_get=http_get,
            http_post=http_post,
        )
        if online_evs or online_attrs or online_q > 0:
            all_evs.extend(online_evs)
            raw_attrs.extend(online_attrs)
            out_edge.identity_audit = id_audit.model_dump(mode="json")
            _add_event(
                "model",
                "online_honor_verification",
                f"queries={online_q} verified_new_honors={len(online_attrs)}",
                result_ids=[a.attribution_id for a in online_attrs],
            )

    # 6. Offline L5 Publication adjudication
    pub = evaluate_publication(
        raw_claims,
        all_evs,
        PublicationPolicy(
            require_independent_honor_source=True,
            require_l4_for_strong_claims=enable_l4_verifier,
            enforce_semantics_projection_consistency=True,
        ),
        attributions=raw_attrs,
        edges=[out_edge],
        versions=[citing_version],
    )

    # Separate rejected claims so L5 doesn't resurrect an explicitly L4-rejected candidate
    final_claims: list[Claim] = []
    rejected_ids = {c.claim_id for c in raw_claims if c.status == "rejected"}
    for c in pub.claims:
        if c.claim_id in rejected_ids and c.status == "published":
            c = c.model_copy(update={"status": "rejected", "reason": "l4_rejected"})
        final_claims.append(c)

    pub_cnt = sum(1 for c in final_claims if c.status == "published")
    out_edge.review_status = "completed" if pub_cnt > 0 else "abstained"
    out_edge.stop_reason = inv.stop_reason if pub_cnt > 0 else (inv.stop_reason or "no_published_claims")

    return EdgeRunOutcome(
        edge=out_edge,
        citing_version=citing_version,
        evidence=all_evs,
        claims=final_claims,
        attributions=pub.attributions,
        events=events,
        identity_audit=id_audit,
        telemetry=inv.telemetry,
        l4_prompt_tokens=l4_pt,
        l4_completion_tokens=l4_ct,
        l4_calls=l4_calls,
        stop_reason=out_edge.stop_reason,
        rounds_executed=len(inv.telemetry),
    )


# ---------------------------------------------------------------------------
# Full Study Runner (`execute` / `resume` / `replay`)
# ---------------------------------------------------------------------------


class _SynthesisOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    observation_zh: str = Field(min_length=10)


async def _synthesize_target_observation(
    *,
    target: Work,
    published_claims: Sequence[Claim],
    gateway: LLMGateway | None,
) -> tuple[str, bool]:
    """Generate a restrained 1–2 sentence Chinese synthesis observation validated against claims."""
    if not published_claims or gateway is None:
        return build_deterministic_fallback_synthesis(target, published_claims), False
    claims_bullet = "\n".join(
        f"- [{c.action}/{c.sentiment}] {c.text}（范围：{c.scope}）"
        for c in published_claims[:12]
    )
    res = await gateway.chat_structured(
        messages=[
            {"role": "system", "content": REPORT_SYNTHESIZER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"代表作：《{target.title}》（{target.year or '年份未知'}）\n"
                    f"已获准发布主张（共 {len(published_claims)} 条）：\n{claims_bullet}\n\n"
                    '请输出 JSON `{"observation_zh": "..."}`（1–2 句克制客观的中文综合观察，不超过 220 字）。'
                ),
            },
        ],
        response_model=_SynthesisOutput,
        role="report_synthesizer",
        edge_id=f"synth:{target.work_id}",
        step_id=f"synth_{target.work_id}",
        max_tokens=400,
    )
    if res.ok and res.parsed is not None:
        txt = res.parsed.observation_zh.strip()
        ok, _why = validate_synthesis_observation(txt, published_claims)
        if ok:
            return txt, True
    return build_deterministic_fallback_synthesis(target, published_claims), False


async def run_study_async(
    config_path: Path | str = DEFAULT_STUDY_CONFIG_PATH,
    *,
    study_id: str | None = None,
    output_root: Path | str | None = None,
    source_mode: Literal["auto", "offline", "shared", "live"] = "auto",
    allow_pdf_network: bool = True,
    experiment_mode: str = "full_agent",
    equal_budget_tokens: int | None = None,
    shared_dir: Path | str = DEFAULT_SHARED_DIR,
    cache_dir: Path | str = CACHE,
    gateway_client: Any | None = None,
    zero_config_seed: ZeroConfigScholarSeed | None = None,
    on_event: Callable[[AgentEvent], None] | None = None,
    is_resume: bool = False,
    explore_per_target: int = 0,
    generate_academic_report: bool = True,
) -> StudyRunSummary:
    """Execute or resume a complete 4-stage citation investigation study and export frozen 7-file snapshot."""
    from .experiments import investigate_edge_external_baseline, resolve_experiment_mode_kwargs

    exp_cfg = resolve_experiment_mode_kwargs(experiment_mode, equal_budget_tokens=equal_budget_tokens)  # type: ignore[arg-type]
    exp_spec = exp_cfg["spec"]
    eff_out_root = Path(output_root) if output_root is not None else (
        DEFAULT_OUTPUTS_DIR if exp_spec.formal_report_eligible else (DEFAULT_OUTPUTS_DIR / "experiments")
    )
    eff_study_id = study_id or datetime.now(timezone.utc).strftime("study_%Y%m%dT%H%M%SZ")
    study_dir = eff_out_root / eff_study_id
    if not 0 <= explore_per_target <= 5:
        raise ValueError("explore_per_target must be in [0, 5]")
    if not is_resume and (study_dir / "study.sqlite3").exists():
        raise FileExistsError("Study already exists. Use resume or choose a fresh study ID.")
    study_dir.mkdir(parents=True, exist_ok=True)
    ledger = StudyLedger(study_dir / "study.sqlite3")
    eff_allow_net = allow_pdf_network and source_mode != "offline" and os.getenv("AGENT_OFFLINE_ONLY") != "1"

    gateway: LLMGateway | None = None
    try:
        if is_resume:
            contract, saved_opts = ledger.load_contract(eff_study_id)
            explore_per_target = int(saved_opts.get("explore_per_target", 0))
            offline_requested = source_mode == "offline" or not allow_pdf_network
            source_mode = "offline" if offline_requested else saved_opts.get("source_mode", source_mode)
            allow_pdf_network = bool(saved_opts.get("allow_pdf_network", allow_pdf_network))
            experiment_mode = str(saved_opts.get("experiment_mode", experiment_mode))
            exp_cfg = resolve_experiment_mode_kwargs(experiment_mode, equal_budget_tokens=equal_budget_tokens)  # type: ignore[arg-type]
            exp_spec = exp_cfg["spec"]
            eff_allow_net = allow_pdf_network and source_mode != "offline" and os.getenv("AGENT_OFFLINE_ONLY") != "1"
            gw_cfg = build_gateway_config(contract)
            gateway = LLMGateway(gw_cfg, ledger, study_id=eff_study_id, text_client=gateway_client, cache_only=not eff_allow_net and gateway_client is None)
        else:
            run_opts = {
                "source_mode": source_mode,
                "explore_per_target": explore_per_target,
                "allow_pdf_network": allow_pdf_network,
                "experiment_mode": experiment_mode,
            }
            eff_seed = zero_config_seed
            if eff_seed is None and is_zero_config_preset_file(config_path):
                eff_seed = load_zero_config_seed_from_file(config_path)
            if eff_seed is not None:
                load_dotenv(REPO_ROOT / ".env", interpolate=False)
                ledger.init_ephemeral_study(eff_study_id)
                boot_gw_cfg = GatewayConfig.from_env(thinking_by_role={"scholar_compiler": False})
                gateway = LLMGateway(boot_gw_cfg, ledger, study_id=eff_study_id, text_client=gateway_client, cache_only=not eff_allow_net and gateway_client is None)
                contract = await compile_study_contract_with_llm_async(
                    eff_seed,
                    gateway=gateway,
                    allow_network=eff_allow_net,
                    cache_dir=Path(cache_dir),
                )
                ledger.update_study_contract(eff_study_id, contract, run_options=run_opts)
                await gateway.aclose()
                gw_cfg = build_gateway_config(contract)
                gateway = LLMGateway(gw_cfg, ledger, study_id=eff_study_id, text_client=gateway_client, cache_only=not eff_allow_net and gateway_client is None)
            else:
                contract = load_study_input(config_path)
                ledger.init_or_load_study(eff_study_id, contract, run_options=run_opts)
                gw_cfg = build_gateway_config(contract)
                gateway = LLMGateway(gw_cfg, ledger, study_id=eff_study_id, text_client=gateway_client, cache_only=not eff_allow_net and gateway_client is None)

        tools_mode = "shared" if not eff_allow_net or source_mode == "shared" else source_mode
        adapter = ScholarMaterialAdapter(
            mode=tools_mode,
            shared_dir=shared_dir,
            scholar_affiliation=contract.scholar_seed.affiliation,
            candidate_author_ids=contract.disambiguation.candidate_author_ids,
            cache_dir=cache_dir,
        )
        honor_registry = load_honor_registry(contract.notable_scholar_policy.honor_registry_path)
        recognized = set(contract.notable_scholar_policy.recognized_honors)
        if recognized:
            honor_registry = honor_registry.model_copy(
                update={"records": [rec for rec in honor_registry.records if rec.honor in recognized]})
        scholar_names = [contract.disambiguation.primary_name, *contract.disambiguation.english_names]
        sha_cache_idx = index_pdf_cache_by_sha256(cache_dir)
        secrets_to_scrub = [
            s
            for s in (
                gw_cfg.text.api_key,
                gw_cfg.effective_vision.api_key,
                gw_cfg.effective_l4_verifier.api_key,
            )
            if s and s != "EMPTY"
        ]
        l4_review_mode = (
            "disabled"
            if not exp_cfg["enable_l4_verifier"]
            else ("heterogeneous" if gw_cfg.is_heterogeneous_l4 else "homogeneous_fallback")
        )
        if l4_review_mode == "homogeneous_fallback" and eff_allow_net:
            import logging as _logging

            _logging.getLogger(__name__).warning(
                "L4_VERIFIER_* endpoint not separately configured; L4 blind review falling back to homogeneous model %r.",
                gw_cfg.text.model_name,
            )

        works_map: dict[str, Work] = {}
        versions_map: dict[str, WorkVersion] = {}
        pdf_paths_by_work_id: dict[str, Path] = {}
        all_contributions: list[Contribution] = []
        contribs_by_target: dict[str, list[Contribution]] = {}
        target_evs_by_target: dict[str, list[Evidence]] = {}
        target_ranges: dict[str, tuple[DateRange | None, DateRange | None]] = {}
        sampling_plans: dict[str, TargetCitationSamplingPlan] = {}
        upstream_index_totals: dict[str, int] = {}
        raw_citing_by_target: dict[str, dict[str, dict[str, Any]]] = {}
        recorded_upstream_run_ids: list[str] = []
        supplement_already_frozen = False

        frozen_sampling_records = (
            ledger.list_records(eff_study_id, "frozen_sampling_state") if is_resume else {}
        )
        frozen_st = frozen_sampling_records.get("stage1_3")

        def _persist_frozen_sampling_state(*, supplement_decided: bool) -> None:
            target_works_payload = {
                tid: works_map[tid].model_dump(mode="json")
                for tid in selection_plan.selected_work_ids
                if tid in works_map
            }
            target_versions_payload = {
                vid: ver.model_dump(mode="json")
                for vid, ver in versions_map.items()
                if ver.work_id in set(selection_plan.selected_work_ids)
            }
            ranges_payload = {
                tid: [
                    r[0].model_dump(mode="json") if r[0] is not None else None,
                    r[1].model_dump(mode="json") if r[1] is not None else None,
                ]
                for tid, r in target_ranges.items()
            }
            ledger.upsert_record(
                study_id=eff_study_id,
                kind="frozen_sampling_state",
                record_key="stage1_3",
                payload={
                    "selection_plan": selection_plan.model_dump(mode="json"),
                    "target_works": target_works_payload,
                    "target_versions": target_versions_payload,
                    "contribs_by_target": {
                        tid: [c.model_dump(mode="json") for c in clist]
                        for tid, clist in contribs_by_target.items()
                    },
                    "target_evs_by_target": {
                        tid: [ev.model_dump(mode="json") for ev in evlist]
                        for tid, evlist in target_evs_by_target.items()
                    },
                    "target_ranges": ranges_payload,
                    "sampling_plans": {
                        tid: sp.model_dump(mode="json")
                        for tid, sp in sampling_plans.items()
                    },
                    "upstream_index_totals": upstream_index_totals,
                    "raw_citing_by_target": raw_citing_by_target,
                    "upstream_run_ids": recorded_upstream_run_ids,
                    "blind_set_isolation": blind_set_isolation_audit,
                    "supplement_decided": supplement_decided,
                },
            )

        blind_set_isolation_audit: dict[str, Any] | None = None
        if isinstance(frozen_st, dict) and frozen_st.get("selection_plan") and frozen_st.get("sampling_plans"):
            selection_plan = RepresentativeSelectionPlan.model_validate(frozen_st["selection_plan"])
            for tid, w_obj in (frozen_st.get("target_works") or {}).items():
                works_map[str(tid)] = Work.model_validate(w_obj)
            for vid, v_obj in (frozen_st.get("target_versions") or {}).items():
                versions_map[str(vid)] = WorkVersion.model_validate(v_obj)
            for tid, c_list in (frozen_st.get("contribs_by_target") or {}).items():
                parsed_cs = [Contribution.model_validate(c) for c in c_list]
                contribs_by_target[str(tid)] = parsed_cs
                all_contributions.extend(parsed_cs)
            for tid, ev_list in (frozen_st.get("target_evs_by_target") or {}).items():
                parsed_evs = [Evidence.model_validate(ev) for ev in ev_list]
                target_evs_by_target[str(tid)] = parsed_evs
                t_sha = next((ev.content_sha256 for ev in parsed_evs if ev.content_sha256), None)
                if t_sha and t_sha in sha_cache_idx:
                    pdf_paths_by_work_id[str(tid)] = sha_cache_idx[t_sha]
            for tid, pair in (frozen_st.get("target_ranges") or {}).items():
                p0 = DateRange.model_validate(pair[0]) if (isinstance(pair, list) and len(pair) > 0 and pair[0]) else None
                p1 = DateRange.model_validate(pair[1]) if (isinstance(pair, list) and len(pair) > 1 and pair[1]) else None
                target_ranges[str(tid)] = (p0, p1)
            for tid, sp_obj in (frozen_st.get("sampling_plans") or {}).items():
                sampling_plans[str(tid)] = TargetCitationSamplingPlan.model_validate(sp_obj)
            upstream_index_totals = {
                str(k): int(v) for k, v in (frozen_st.get("upstream_index_totals") or {}).items()
            }
            raw_citing_by_target = {
                str(tid): {str(cid): dict(crow) for cid, crow in (cmap or {}).items()}
                for tid, cmap in (frozen_st.get("raw_citing_by_target") or {}).items()
            }
            recorded_upstream_run_ids = [
                str(x) for x in (frozen_st.get("upstream_run_ids") or []) if str(x).strip()
            ]
            blind_set_isolation_audit = (
                dict(frozen_st["blind_set_isolation"])
                if isinstance(frozen_st.get("blind_set_isolation"), dict)
                else None
            )
            supplement_already_frozen = bool(frozen_st.get("supplement_decided"))
        else:
            # ── Stage 1: Author Disambiguation & Representative Work Selection ──
            ap_res = adapter.get_author_papers(contract.scholar_seed.candidate_author_id, limit=50)
            raw_author_works = list(ap_res.get("works") or [])
            raw_by_id = {str(w["id"]): w for w in raw_author_works if w.get("id")}
            audited = audit_author_candidates(raw_author_works, contract)
            selection_plan = select_representative_works(
                audited, contract, index_total=int(ap_res.get("index_total") or len(raw_author_works))
            )

            # ── Stage 2: Target Material Acquisition & 1-Shot Contribution Extraction ──
            if not selection_plan.selected_work_ids:
                raise ValueError("No verified representative work. Cannot publish an empty study.")
            for tid in selection_plan.selected_work_ids:
                t_raw = raw_by_id[tid]
                t_work = paper_dict_to_work(t_raw, role="target")
                works_map[tid] = t_work
                t_acq = acquire_and_register_work_material(
                    t_work,
                    raw_row=t_raw,
                    allow_network=eff_allow_net,
                    ledger=ledger,
                    study_id=eff_study_id,
                    cache_dir=Path(cache_dir),
                    sha_cache_index=sha_cache_idx,
                    source_run_id=eff_study_id,
                )
                if t_acq.version is not None:
                    versions_map[t_acq.version.version_id] = t_acq.version
                if t_acq.local_pdf_path:
                    pdf_paths_by_work_id[tid] = Path(t_acq.local_pdf_path)
                t_pub_range = (
                    t_acq.version.date_range
                    if (t_acq.version and t_acq.version.publication_stage == "published")
                    else (
                        DateRange(date_from=f"{t_work.year:04d}-01-01", date_to=f"{t_work.year:04d}-12-31", date_basis="year_bound")
                        if t_work.year
                        else None
                    )
                )
                seed_meta = adapter.get_seed_metadata(tid)
                seed_arxiv = (
                    t_work.source_ids.get("arxiv")
                    or t_raw.get("arxiv_id")
                    or seed_meta.get("arxiv_id")
                )
                if seed_arxiv and not t_work.source_ids.get("arxiv"):
                    t_work = t_work.model_copy(
                        update={"source_ids": {**t_work.source_ids, "arxiv": str(seed_arxiv)}}
                    )
                    works_map[tid] = t_work
                t_pre_range = (
                    t_acq.version.date_range
                    if (t_acq.version and t_acq.version.publication_stage == "preprint")
                    else _date_range_from_arxiv_id(str(seed_arxiv) if seed_arxiv else None)
                )
                target_ranges[tid] = (t_pub_range, t_pre_range)

                contribs, t_evs = await extract_work_contributions_async(
                    t_work,
                    t_acq.parsed_doc,
                    gateway=gateway,
                    source_url=t_acq.resolved_url or t_raw.get("pdf_url"),
                )
                all_contributions.extend(contribs)
                contribs_by_target[tid] = contribs
                target_evs_by_target[tid] = t_evs

            # ── Stage 3: Stratified Sampling, Material Acquisition & Concurrent Investigation ──
            if exp_spec.formal_report_eligible:
                locked_blind_by_target, blind_set_isolation_audit = load_blind_set_isolation_audit(eff_out_root)
                if explore_per_target and not blind_set_isolation_audit["enabled"]:
                    raise ValueError("Missing blind-set exclusion metadata")
            else:
                locked_blind_by_target = {}
                blind_set_isolation_audit = None
            excluded_by_target: dict[str, int] = {}
            for tid in selection_plan.selected_work_ids:
                c_res = adapter.get_citations(tid, limit=contract.citation_sampling.per_seed_query_limit)
                raw_cits = list(c_res.get("citing") or [])
                upstream_index_totals[tid] = int(c_res.get("index_total") or len(raw_cits))
                # Exclude locked works before enrichment and model prompts too.
                locked_for_t = set().union(*locked_blind_by_target.values())
                locked_keys = set((blind_set_isolation_audit or {}).get("identity_key_hashes", []))
                locked_for_t.update(row["id"] for row in raw_cits if row.get("id") and
                                    identity_keys(row) & locked_keys)
                excluded_by_target[tid] = len({str(r["id"]) for r in raw_cits if r.get("id")} & locked_for_t)
                raw_cits = [row for row in raw_cits if row.get("id") not in locked_for_t]
                shared_snips = adapter.load_shared_snippets_by_citing(tid)
                # Refresh target preprint range if `get_citations` hydrated `seed.arxiv_id` from session/shared bundle
                if target_ranges.get(tid, (None, None))[1] is None:
                    late_seed = adapter.get_seed_metadata(tid)
                    late_pre = _date_range_from_arxiv_id(late_seed.get("arxiv_id"))
                    if late_pre is not None:
                        target_ranges[tid] = (target_ranges[tid][0], late_pre)

                abs_enr = enrich_citing_candidates_abstracts(
                    raw_cits,
                    allow_network=eff_allow_net,
                    cache_dir=Path(cache_dir),
                    ledger=ledger,
                    study_id=eff_study_id,
                )
                raw_citing_by_target[tid] = {str(r["id"]): r for r in raw_cits if r.get("id")}
                sampling_plans[tid] = await sample_citations_for_target_async(
                    target_work=works_map[tid],
                    contributions=contribs_by_target[tid],
                    raw_citing_rows=raw_cits,
                    shared_snippets_by_citing=shared_snips,
                    enriched_abstracts_by_citing=abs_enr.abstracts_by_citing,
                    abstract_enrichment_audit=abs_enr.model_dump(mode="json", exclude={"abstracts_by_citing"}),
                    scholar_names=scholar_names,
                    contract=contract,
                    honor_registry=honor_registry,
                    gateway=gateway if eff_allow_net else None,
                    enable_llm_lead_selection=eff_allow_net,
                    excluded_citing_work_ids=locked_for_t or None,
                )
            if blind_set_isolation_audit is not None:
                blind_set_isolation_audit["excluded_candidates_by_target"] = excluded_by_target
                blind_set_isolation_audit["excluded_candidates_total"] = sum(excluded_by_target.values())
            recorded_upstream_run_ids = adapter.get_recorded_upstream_run_ids()
            _persist_frozen_sampling_state(supplement_decided=False)

        edges_list: list[CitationEdge] = []
        all_evidences: list[Evidence] = []
        all_claims: list[Claim] = []
        all_attributions: list[PersonAttribution] = []
        all_events: list[AgentEvent] = []
        identity_audits: dict[str, EdgeIdentityAuditSummary] = {}
        online_honor_cache: dict[str, dict[str, Any]] = {}

        for t_evs in target_evs_by_target.values():
            all_evidences.extend(t_evs)

        sem_lock = asyncio.Semaphore(contract.budget.concurrency)
        cached_outcomes = ledger.list_records(eff_study_id, "edge_outcome") if is_resume else {}

        async def _process_sampled_row(tid: str, srow: SampledCitationRow) -> EdgeRunOutcome:
            edge_id = f"edge:{tid}<-{srow.citing_work_id}"
            raw_c = raw_citing_by_target[tid].get(srow.citing_work_id) or {
                "id": srow.citing_work_id,
                "title": srow.title,
                "authors": srow.authors,
                "year": srow.year,
                "pdf_url": srow.pdf_url,
                "checked_url": srow.checked_url,
            }
            c_work = paper_dict_to_work(raw_c, role="citing")
            works_map.setdefault(c_work.work_id, c_work)

            if edge_id in cached_outcomes:
                cached = EdgeRunOutcome.model_validate(cached_outcomes[edge_id])
                if cached.citing_version is not None:
                    versions_map[cached.citing_version.version_id] = cached.citing_version
                elif cached.edge.version_ids:
                    for vid in cached.edge.version_ids:
                        if vid in versions_map:
                            continue
                        date_ev = next(
                            (ev for ev in cached.evidence if ev.kind == "date" and ev.version_id == vid),
                            None,
                        )
                        src_url = next(
                            (ev.source_url for ev in cached.evidence if ev.version_id == vid and ev.source_url),
                            None,
                        )
                        md = date_ev.metadata if date_ev is not None else {}
                        dr = DateRange(
                            date_from=str(md.get("date_from")) if md.get("date_from") else None,
                            date_to=str(md.get("date_to")) if md.get("date_to") else None,
                            date_basis=str(md.get("date_basis") or "unknown"),  # type: ignore[arg-type]
                        )
                        versions_map[vid] = WorkVersion(
                            version_id=vid,
                            work_id=c_work.work_id,
                            version_label=vid,
                            date_range=dr,
                            publication_stage=(
                                "preprint"
                                if (vid.lower().startswith("arxiv") or (src_url and "arxiv.org" in src_url.lower()))
                                else "published"
                            ),
                            source_url=src_url,
                        )
                c_sha_cached = next(
                    (ev.content_sha256 for ev in cached.evidence if ev.work_id == c_work.work_id and ev.content_sha256),
                    None,
                )
                if c_sha_cached:
                    p_cached = sha_cache_idx.get(c_sha_cached)
                    if p_cached is not None:
                        pdf_paths_by_work_id[c_work.work_id] = p_cached
                return cached

            t_work = works_map[tid]
            overlap = classify_author_overlap(t_work, c_work, scholar_names)

            async with sem_lock:
                acq = await asyncio.to_thread(
                    acquire_and_register_work_material,
                    c_work,
                    raw_row=raw_c,
                    allow_network=eff_allow_net,
                    ledger=ledger,
                    study_id=eff_study_id,
                    cache_dir=Path(cache_dir),
                    sha_cache_index=sha_cache_idx,
                    source_run_id=eff_study_id,
                )

                # The trace keeps url (candidate URL, or the provider for a query) and detail, so a
                # failed acquisition can be read as host × status × stage without inference.
                ledger.upsert_record(study_id=eff_study_id, kind="acquisition_trace", record_key=edge_id,
                    payload={"attempts": [a.model_dump(include={"stage", "url", "outcome", "detail", "http_status"})
                                          for a in acq.attempts],
                             "access": acq.access_status, "queries": acq.external_queries_used,
                             "fetches": acq.fulltext_fetches_used})
                t_pub_r, t_pre_r = target_ranges[tid]
                c_range = acq.version.date_range if acq.version else (
                    DateRange(date_from=f"{c_work.year:04d}-01-01", date_to=f"{c_work.year:04d}-12-31", date_basis="year_bound")
                    if c_work.year
                    else None
                )
                chron = classify_chronology(
                    target_published_range=t_pub_r,
                    target_preprint_range=t_pre_r,
                    citing_range=c_range,
                )
                edge_obj = CitationEdge(
                    edge_id=edge_id,
                    target_work_id=tid,
                    citing_work_id=c_work.work_id,
                    version_ids=[acq.version.version_id] if acq.version else [],
                    sample_group=srow.sample_group,
                    access=acq.access_status,
                    chronology=chron,
                    overlap=overlap,
                    dev_contact_disclosed=srow.dev_contact_disclosed,
                    blind_test_eligible=srow.blind_test_eligible,
                    dev_contact_note=srow.dev_contact_note,
                )

                if acq.access_status != "ok" or acq.parsed_doc is None or acq.version is None:
                    if acq.version is not None:
                        versions_map[acq.version.version_id] = acq.version
                    edge_obj.review_status = "abstained"
                    edge_obj.stop_reason = acq.stop_reason or acq.access_status
                    out = EdgeRunOutcome(
                        edge=edge_obj,
                        citing_version=acq.version,
                        events=[
                            AgentEvent(
                                event_id=f"evt:{edge_id}:1",
                                sequence=1,
                                edge_id=edge_id,
                                source="rule",
                                action="acquire_unavailable",
                                reason=edge_obj.stop_reason,
                                stop_reason=edge_obj.stop_reason,
                            )
                        ],
                        stop_reason=edge_obj.stop_reason,
                    )
                elif experiment_mode in {"vanilla_single_turn_llm", "bm25_top5_rag_no_biblio"}:
                    out = await investigate_edge_external_baseline(
                        mode=experiment_mode,  # type: ignore[arg-type]
                        study_id=eff_study_id,
                        edge=edge_obj,
                        target_work=t_work,
                        citing_work=c_work,
                        citing_version=acq.version,
                        doc=acq.parsed_doc,
                        contributions=contribs_by_target[tid],
                        target_evidences=target_evs_by_target[tid],
                        gateway=gateway,
                    )
                    versions_map[acq.version.version_id] = acq.version
                    if acq.local_pdf_path:
                        pdf_paths_by_work_id[c_work.work_id] = Path(acq.local_pdf_path)
                else:
                    out = await investigate_edge_clean(
                        study_id=eff_study_id,
                        edge=edge_obj,
                        target_work=t_work,
                        citing_work=c_work,
                        citing_version=acq.version,
                        doc=acq.parsed_doc,
                        contributions=contribs_by_target[tid],
                        target_evidences=target_evs_by_target[tid],
                        gateway=gateway,
                        ledger=ledger,
                        honor_registry=honor_registry,
                        excluded_scholar_names=scholar_names,
                        allow_exploration_tools=bool(exp_cfg["allow_exploration_tools"]),
                        static_window_token_budget=exp_cfg["static_equal_budget_tokens"],
                        enable_l4_verifier=bool(exp_cfg["enable_l4_verifier"]),
                        experiment_unverified=not exp_spec.formal_report_eligible,
                        target_published_range=t_pub_r,
                        target_preprint_range=t_pre_r,
                        raw_citing_row=raw_c,
                        allow_network=eff_allow_net,
                        cache_dir=Path(cache_dir),
                        sha_cache_index=sha_cache_idx,
                        recognized_honors=contract.notable_scholar_policy.recognized_honors,
                        online_honor_cache=online_honor_cache,
                        on_event=on_event,
                        max_turns_tier1=min(4, contract.budget.hard_max_rounds_per_edge),
                        max_turns_tier2=contract.budget.hard_max_rounds_per_edge,
                    )
                    eff_ver = out.citing_version or acq.version
                    versions_map[eff_ver.version_id] = eff_ver
                    out = out.model_copy(update={"citing_version": eff_ver})
                    if acq.local_pdf_path and eff_ver.version_id == acq.version.version_id:
                        pdf_paths_by_work_id[c_work.work_id] = Path(acq.local_pdf_path)
                    else:
                        # Refresh cache index for newly downloaded alternate PDF if needed
                        c_sha = next((ev.content_sha256 for ev in out.evidence if ev.work_id == c_work.work_id and ev.content_sha256), None)
                        if c_sha:
                            p_found = sha_cache_idx.get(c_sha) or index_pdf_cache_by_sha256(cache_dir).get(c_sha)
                            if p_found:
                                pdf_paths_by_work_id[c_work.work_id] = p_found

                ledger.upsert_record(
                    study_id=eff_study_id,
                    kind="edge_outcome",
                    record_key=edge_id,
                    payload=out.model_dump(mode="json"),
                )
                return out

        def _absorb_outcomes(outcomes: Sequence[EdgeRunOutcome]) -> None:
            seen_ev_ids = {e.evidence_id for e in all_evidences}
            for o in outcomes:
                edges_list.append(o.edge)
                for ev in o.evidence:
                    if ev.evidence_id not in seen_ev_ids:
                        seen_ev_ids.add(ev.evidence_id)
                        all_evidences.append(ev)
                all_claims.extend(o.claims)
                all_attributions.extend(o.attributions)
                all_events.extend(o.events)
                if o.identity_audit is not None:
                    identity_audits[o.edge.edge_id] = o.identity_audit

        # Initial 12 pairs/work
        init_tasks = [
            _process_sampled_row(tid, srow)
            for tid in selection_plan.selected_work_ids
            for srow in sampling_plans[tid].initial_sample
        ]
        _absorb_outcomes(await asyncio.gather(*init_tasks))

        # Optional recorded 1-round supplement (<= 3 pairs/work)
        pre_pub = evaluate_publication(
            all_claims,
            all_evidences,
            PublicationPolicy(require_independent_honor_source=True, require_l4_for_strong_claims=bool(exp_cfg["enable_l4_verifier"])),
            attributions=all_attributions,
            edges=edges_list,
            versions=list(versions_map.values()),
        )
        pre_ft = build_study_fact_table(
            study_id=eff_study_id,
            snapshot_id="pre_supplement",
            selected_target_ids=selection_plan.selected_work_ids,
            works=works_map,
            versions=versions_map,
            edges=edges_list,
            evidences=all_evidences,
            publication=pre_pub,
            events=all_events,
        )
        b_snap = ledger.get_budget_snapshot(eff_study_id)
        l4_headroom = max(4, contract.budget.reserved_l4_review_requests // 4) if exp_cfg["enable_l4_verifier"] else 0
        rem_reqs = max(
            0,
            contract.budget.max_llm_requests
            - b_snap.used_requests
            - contract.budget.reserved_report_synthesis_requests
            - l4_headroom,
        )
        rem_fetches = max(0, contract.budget.max_fulltext_fetches - b_snap.used_fulltext_fetches)

        supp_tasks = []
        if supplement_already_frozen:
            for tid in selection_plan.selected_work_ids:
                for srow in sampling_plans[tid].supplement_sample:
                    supp_tasks.append(_process_sampled_row(tid, srow))
        else:
            for tid in selection_plan.selected_work_ids:
                diag = compute_supplement_diagnostic(tid, pre_ft.rows)
                updated_sp = decide_one_round_supplement(
                    sampling_plans[tid],
                    diagnostic=diag,
                    remaining_llm_requests=rem_reqs,
                    remaining_fulltext_fetches=rem_fetches,
                    max_supplement=contract.citation_sampling.max_supplement_pairs_per_work,
                )
                rem_reqs = max(0, rem_reqs - 2 * len(updated_sp.supplement_sample))
                rem_fetches = max(0, rem_fetches - len(updated_sp.supplement_sample))
                sampling_plans[tid] = updated_sp
                for srow in updated_sp.supplement_sample:
                    supp_tasks.append(_process_sampled_row(tid, srow))
            _persist_frozen_sampling_state(supplement_decided=True)
        if supp_tasks:
            _absorb_outcomes(await asyncio.gather(*supp_tasks))

        # ── Stage 4: Final L5 Publication, Synthesis & Atomic 7-File Frozen Snapshot Export ──
        edges_map = {e.edge_id: e for e in edges_list}
        atomic_items = derive_atomic_report_items(all_claims, all_attributions, edges_map)
        final_pub = evaluate_publication(
            all_claims,
            all_evidences,
            PublicationPolicy(
                require_independent_honor_source=True,
                require_l4_for_strong_claims=bool(exp_cfg["enable_l4_verifier"]),
                enforce_semantics_projection_consistency=True,
            ),
            attributions=all_attributions,
            report_items=atomic_items,
            edges=edges_list,
            versions=list(versions_map.values()),
        )

        # Grounded synthesis observation per representative work
        synth_items: list[ReportItem] = []
        for tid in selection_plan.selected_work_ids:
            t_pub_claims = [
                c
                for c in final_pub.claims
                if c.status == "published" and edges_map[c.edge_id].target_work_id == tid
            ]
            obs_text, used_llm = await _synthesize_target_observation(
                target=works_map[tid],
                published_claims=t_pub_claims,
                gateway=gateway if t_pub_claims else None,
            )
            synth_items.append(
                ReportItem(
                    item_id=f"item:synth:{tid}",
                    target_work_id=tid,
                    kind="synthesis_observation",
                    text=obs_text,
                    claim_ids=[c.claim_id for c in t_pub_claims],
                    metric_ids=[f"coverage:{tid}"],
                    status="published" if used_llm else "fallback",
                    reason="llm_grounded_synthesis" if used_llm else "deterministic_fallback",
                )
            )
        final_pub = evaluate_publication(
            all_claims,
            all_evidences,
            PublicationPolicy(
                require_independent_honor_source=True,
                require_l4_for_strong_claims=bool(exp_cfg["enable_l4_verifier"]),
                enforce_semantics_projection_consistency=True,
            ),
            attributions=all_attributions,
            report_items=[*atomic_items, *synth_items],
            edges=edges_list,
            versions=list(versions_map.values()),
        )

        # Lightweight Open-Source Ecosystem Analysis (representative works + Tier-1/2 citing PDFs)
        ecosystem_data: dict[str, Any] | None = None
        if exp_spec.formal_report_eligible:
            ecosystem_data = await analyze_open_source_ecosystem_async(
                study_id=eff_study_id,
                target_works=[works_map[tid] for tid in selection_plan.selected_work_ids if tid in works_map],
                contributions=all_contributions,
                published_claims=[c for c in final_pub.claims if c.status == "published"],
                edges_by_id=edges_map,
                works_by_id=works_map,
                pdf_paths_by_work_id=pdf_paths_by_work_id,
                gateway=gateway if eff_allow_net else None,
                ledger=ledger,
                allow_network=eff_allow_net,
                cache_dir=Path(cache_dir),
            )

        # Freeze main inputs before optional one-hop exploration. Never call
        # _absorb_outcomes on exploratory edges or let them change a denominator.
        formal_works, formal_versions = list(works_map.values()), list(versions_map.values())
        discovery_data = None
        if explore_per_target and exp_spec.formal_report_eligible:
            from .discovery import as_exploration_sample, plan_exploration, trace_leads
            locked, check = load_blind_set_isolation_audit(eff_out_root)
            if not check["enabled"] or not blind_set_isolation_audit or check["lock_manifest_sha256"] != blind_set_isolation_audit["lock_manifest_sha256"]:
                raise ValueError("Blind-set lock changed since sampling")
            excluded = set().union(*locked.values())
            plan = ledger.list_records(eff_study_id, "exploration_plan").get("one_hop")
            if plan is None:
                paths = index_pdf_cache_by_sha256(cache_dir)
                leads = trace_leads(final_pub.claims, edges_map, all_evidences, paths)
                plan = await plan_exploration(
                    plans=sampling_plans, leads=leads, raw=raw_citing_by_target,
                    works=works_map, excluded=excluded, cutoff=contract.scope.citation_cutoff_date,
                    cap=explore_per_target, allow_network=eff_allow_net,
                    blocked_keys=check.get("identity_key_hashes", []),
                    reserve_query=lambda: ledger.record_external_usage(eff_study_id, external_queries=1))
                ledger.upsert_record(study_id=eff_study_id, kind="exploration_plan",
                                     record_key="one_hop", payload=plan)
            results = []
            for item in plan["queue"]:
                tid, row = item["target_id"], item["row"]
                cid = row["id"]
                if cid in excluded or cid in works_map or identity_keys(row).intersection(check.get("identity_key_hashes", [])):
                    raise ValueError("Exploration candidate is locked or duplicated")
                record = dict(target_id=tid, citing_work_id=cid, source=item["source"],
                              parent_evidence_id=item["parent_evidence_id"],
                              parent_marker=item.get("parent_marker"))
                results.append(record)
                budget = ledger.get_budget_snapshot(eff_study_id)
                if (f"edge:{tid}<-{cid}" not in cached_outcomes and
                    (budget.used_requests + 2 > contract.budget.max_llm_requests or
                     budget.used_input_tokens >= contract.budget.max_input_tokens or
                     budget.used_output_tokens >= contract.budget.max_output_tokens)):
                    record["stop"] = "budget_exhausted"
                    continue
                raw_citing_by_target[tid][cid] = row
                out = await _process_sampled_row(tid, as_exploration_sample(item))
                target_refs = {ev.evidence_id for ev in target_evs_by_target[tid]}
                primary_evidence = [ev for ev in out.evidence if ev.evidence_id not in target_refs]
                extra = evaluate_publication(
                    out.claims, [*target_evs_by_target[tid], *primary_evidence],
                    PublicationPolicy(require_independent_honor_source=True, require_l4_for_strong_claims=True,
                                      enforce_semantics_projection_consistency=True),
                    attributions=out.attributions, edges=[out.edge], versions=list(versions_map.values()))
                record.update(work=works_map[cid].model_dump(mode="json"),
                              edge=out.edge.model_dump(mode="json"),
                              version=out.citing_version.model_dump(mode="json") if out.citing_version else None,
                              evidence=[e.model_dump(mode="json") for e in primary_evidence],
                              events=[e.model_dump(mode="json") for e in out.events],
                              claims=[c.model_dump(mode="json") for c in extra.claims if c.status == "published"],
                              attributions=[a.model_dump(mode="json") for a in extra.attributions if a.status == "published"],
                              stop=out.stop_reason or out.edge.stop_reason or "completed")
            discovery_data = dict(schema_version=1, cohort="exploratory", included_in_metrics=False,
                                  cap_per_target=explore_per_target, decisions=plan["decisions"],
                                  leads=plan["leads"], results=results)

        # Normalize global event sequence numbers
        norm_events = [
            ev.model_copy(update={"sequence": idx, "event_id": f"evt:{idx:04d}"})
            for idx, ev in enumerate(all_events, 1)
        ]

        snapshot_id = datetime.now(timezone.utc).strftime("snap_%Y%m%dT%H%M%SZ")
        src_sha, _ = compute_agent_source_sha256()
        actual_llm_usage = ledger.summarize_actual_llm_usage(eff_study_id)
        eff_upstream_ids = recorded_upstream_run_ids or adapter.get_recorded_upstream_run_ids()
        snap_dir = export_frozen_snapshot(
            output_root=eff_out_root,
            study_id=eff_study_id,
            snapshot_id=snapshot_id,
            git_commit=current_git_commit(),
            upstream_run_ids=eff_upstream_ids,
            prompt_sha256=prompt_bundle_sha256(),
            prompt_components_sha256=prompt_components_sha256(),
            contract=contract,
            selection_plan=selection_plan,
            contributions=all_contributions,
            sampling_plans=sampling_plans,
            upstream_index_totals=upstream_index_totals,
            works=formal_works,
            versions=formal_versions,
            discovery_data=discovery_data,
            acquisition_trace=ledger.list_records(eff_study_id, "acquisition_trace"),
            edges=edges_list,
            evidences=all_evidences,
            publication=final_pub,
            events=norm_events,
            budget_used=ledger.get_budget_snapshot(eff_study_id),
            honor_registry=honor_registry,
            forbidden_secrets=secrets_to_scrub,
            identity_audits_by_edge=identity_audits,
            git_dirty=current_git_dirty(),
            agent_source_sha256=src_sha,
            extra_manifest_meta={
                **exp_cfg["extra_manifest_meta"],
                "honor_source_policy": "independent_v1",
                "l4_review_mode": l4_review_mode,
                "vision_tool_enabled": bool(gw_cfg.has_vision_capability),
            },
            ecosystem_data=ecosystem_data,
            effective_model_name=gw_cfg.text.model_name,
            effective_vision_model_name=gw_cfg.effective_vision.model_name,
            actual_model_usage=actual_llm_usage,
            blind_set_isolation=blind_set_isolation_audit,
        )

        academic_report_dir_str: str | None = None
        academic_report_pdf_str: str | None = None
        from .http_clients import is_offline_enforced as _is_offline_enforced

        if (
            generate_academic_report
            and exp_spec.formal_report_eligible
            and source_mode != "offline"
            and allow_pdf_network
            and not _is_offline_enforced()
            and gateway_client is None
        ):
            from .academic import generate_v5_cache
            from .report import _report_context, load_report_view_from_snapshot, rerender_snapshot_report

            acad_dir = (eff_out_root / eff_study_id / "academic" / snapshot_id).resolve()
            acad_dir.mkdir(parents=True, exist_ok=True)
            acad_view, _acad_manifest = load_report_view_from_snapshot(snap_dir)
            acad_ctx = _report_context(acad_view, include_reader_links=True)
            writer_ep = os.getenv("ACADEMIC_WRITER_ENDPOINT", "l4")
            if writer_ep not in {"l4", "text"}:
                writer_ep = "l4"
            cache_obj = await generate_v5_cache(
                acad_ctx,
                acad_view,
                acad_dir,
                writer_endpoint=writer_ep,  # type: ignore[arg-type]
            )
            rerender_snapshot_report(
                snap_dir,
                academic=cache_obj,
                output_html_path=acad_dir / "report.html",
                export_pdf=True,
            )
            academic_report_dir_str = str(acad_dir)
            acad_pdf = acad_dir / "report.pdf"
            if acad_pdf.is_file():
                academic_report_pdf_str = str(acad_pdf)

        return StudyRunSummary(
            study_id=eff_study_id,
            snapshot_id=snapshot_id,
            snapshot_dir=str(snap_dir),
            total_edges=len(edges_list),
            published_claims=len(final_pub.published_claim_ids),
            published_attributions=len(final_pub.published_attribution_ids),
            published_report_items=len(final_pub.published_report_item_ids),
            academic_report_dir=academic_report_dir_str,
            academic_report_pdf=academic_report_pdf_str,
        )
    finally:
        if gateway is not None:
            await gateway.aclose()


def execute(
    config_path: Path | str = DEFAULT_STUDY_CONFIG_PATH,
    **kwargs: Any,
) -> StudyRunSummary:
    return asyncio.run(run_study_async(config_path, **kwargs))


def resume(study_id: str, **kwargs: Any) -> StudyRunSummary:
    return asyncio.run(run_study_async(study_id=study_id, is_resume=True, **kwargs))


def replay(
    study_id: str,
    snapshot_id: str,
    *,
    output_root: Path | str = DEFAULT_OUTPUTS_DIR,
    offline: bool = True,
    verify_pdf_slices: bool = False,
    cache_dir: Path | str = CACHE,
) -> ReplayVerificationResult:
    """Strictly offline snapshot replay recomputing L5 publication & coverage parity.

    A frozen snapshot is validated as it was adjudicated, so the L5 semantic gate stays off.
    """
    snap_dir = Path(output_root) / study_id / "agent" / snapshot_id
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"Snapshot directory not found: {snap_dir}")

    with offline_network_guard(offline, message="Network access is strictly prohibited during offline replay"):
        manifest = validate_snapshot_directory(snap_dir)
        sel_json = json.loads((snap_dir / "selection.json").read_text(encoding="utf-8"))
        ev_bundle = EvidenceBundleExport.model_validate(
            json.loads((snap_dir / "evidence.json").read_text(encoding="utf-8"))
        )
        cov_json = json.loads((snap_dir / "coverage.json").read_text(encoding="utf-8"))
        evts_json = json.loads((snap_dir / "events.json").read_text(encoding="utf-8"))
        events = [AgentEvent.model_validate(e) for e in (evts_json.get("events") or [])]

        archived_pub_claims = [c.claim_id for c in ev_bundle.claims if c.status == "published"]
        archived_pub_attrs = [a.attribution_id for a in ev_bundle.attributions if a.status == "published"]
        archived_pub_items = [r.item_id for r in ev_bundle.report_items if r.status in {"published", "fallback"}]

        # Enforce modern semantics projection strictly on clean_tool_calling snapshots while preserving
        # backward-compatible offline replay for historical pre-refactor snapshots without hardcoded study IDs.
        enforce_modern_proj = manifest.get("architecture") == "clean_tool_calling"
        require_l4 = manifest.get("experiment_mode") != "autonomous_no_verifier"
        # Archival policy: a frozen snapshot is checked as it was adjudicated, semantic gate off.
        recomputed_pub = evaluate_publication(
            ev_bundle.claims,
            ev_bundle.evidence,
            archival_publication_policy(
                require_independent_honor_source=manifest.get("honor_source_policy") == "independent_v1",
                require_l4_for_strong_claims=require_l4,
                enforce_semantics_projection_consistency=enforce_modern_proj,
            ),
            attributions=ev_bundle.attributions,
            report_items=ev_bundle.report_items,
            edges=ev_bundle.edges,
            versions=ev_bundle.versions,
        )

        if recomputed_pub.published_claim_ids != archived_pub_claims:
            raise ValueError(
                f"Replay published claims mismatch: recomputed={recomputed_pub.published_claim_ids} vs archived={archived_pub_claims}"
            )
        if recomputed_pub.published_attribution_ids != archived_pub_attrs:
            raise ValueError(
                f"Replay published attributions mismatch: recomputed={recomputed_pub.published_attribution_ids} vs archived={archived_pub_attrs}"
            )
        if recomputed_pub.published_report_item_ids != archived_pub_items:
            raise ValueError(
                f"Replay report_items mismatch: recomputed={recomputed_pub.published_report_item_ids} vs archived={archived_pub_items}"
            )

        selected_ids = list((sel_json.get("selection_plan") or {}).get("selected_work_ids") or [])
        sampling_plans = {
            tid: TargetCitationSamplingPlan.model_validate(sp)
            for tid, sp in (sel_json.get("sampling_plans") or {}).items()
        }
        upstream_totals = {
            r["target_work_id"]: int((r.get("funnel") or {}).get("upstream_index_total") or 0)
            for r in (cov_json.get("per_representative_work") or [])
        }
        works_map = {w.work_id: w for w in ev_bundle.works}
        raw_snap_ver = str(
            cov_json.get("metrics_schema_version")
            or manifest.get("metrics_schema_version")
            or METRICS_SCHEMA_V1
        )
        snap_metrics_ver: MetricsSchemaVersion = (
            CURRENT_METRICS_SCHEMA_VERSION
            if raw_snap_ver == CURRENT_METRICS_SCHEMA_VERSION
            else METRICS_SCHEMA_V1
        )
        recomputed_cov = compute_coverage_summary(
            study_id=study_id,
            snapshot_id=snapshot_id,
            selected_target_ids=selected_ids,
            works_map=works_map,
            sampling_plans=sampling_plans,
            upstream_index_totals=upstream_totals,
            edges=ev_bundle.edges,
            publication=recomputed_pub,
            versions=ev_bundle.versions,
            evidences=ev_bundle.evidence,
            events=events,
            include_extended_metrics="stratified_fact_summary" in cov_json,
            checked_catalogs_override=(cov_json.get("identity_catalog_audit") or {}).get("checked_catalogs"),
            metrics_schema_version=snap_metrics_ver,
        )
        saved_gs = cov_json.get("global_summary") or {}
        recomp_gs = recomputed_cov.get("global_summary") or {}
        cov_match = recomp_gs == saved_gs

        if snap_metrics_ver != CURRENT_METRICS_SCHEMA_VERSION:
            recomputed_cov_cur = compute_coverage_summary(
                study_id=study_id,
                snapshot_id=snapshot_id,
                selected_target_ids=selected_ids,
                works_map=works_map,
                sampling_plans=sampling_plans,
                upstream_index_totals=upstream_totals,
                edges=ev_bundle.edges,
                publication=recomputed_pub,
                versions=ev_bundle.versions,
                evidences=ev_bundle.evidence,
                events=events,
                include_extended_metrics="stratified_fact_summary" in cov_json,
                checked_catalogs_override=(cov_json.get("identity_catalog_audit") or {}).get("checked_catalogs"),
                metrics_schema_version=CURRENT_METRICS_SCHEMA_VERSION,
            )
            cur_gs = recomputed_cov_cur.get("global_summary") or {}
            cov_match_cur = cur_gs == saved_gs
            diff_fields = {
                k: {"snapshot": saved_gs.get(k), "current_v2": cur_gs.get(k)}
                for k in sorted(set(saved_gs) | set(cur_gs))
                if saved_gs.get(k) != cur_gs.get(k)
            }
        else:
            cov_match_cur = cov_match
            diff_fields = {
                k: {"snapshot": saved_gs.get(k), "recomputed": recomp_gs.get(k)}
                for k in sorted(set(saved_gs) | set(recomp_gs))
                if saved_gs.get(k) != recomp_gs.get(k)
            }

        exploration_links: dict[str, dict[str, Any]] = {}
        if verify_pdf_slices and (snap_dir / "exploration.json").is_file():
            # The PDF audit also re-resolves each reference-sourced exploration result in its parent PDF.
            from .audit import index_pdf_cache_by_sha256
            from .discovery import validate_exploration

            exploration = json.loads((snap_dir / "exploration.json").read_text(encoding="utf-8"))
            exploration_links = validate_exploration(
                exploration, ev_bundle, paths_by_sha=index_pdf_cache_by_sha256(cache_dir)
            )

        pdf_audit: SnapshotPdfAuditResult | None = None
        if verify_pdf_slices:
            pdf_audit = verify_snapshot_pdf_slices(
                study_id,
                snapshot_id,
                output_root=output_root,
                cache_dir=cache_dir,
                strict=True,
                offline=offline,
            )

        return ReplayVerificationResult(
            study_id=study_id,
            snapshot_id=snapshot_id,
            offline_enforced=offline,
            manifest_valid=True,
            snapshot_metrics_schema_version=snap_metrics_ver,
            current_metrics_schema_version=CURRENT_METRICS_SCHEMA_VERSION,
            coverage_matches_snapshot=cov_match,
            coverage_matches_current_metrics=cov_match_cur,
            coverage_diff_fields=diff_fields,
            published_claim_ids=recomputed_pub.published_claim_ids,
            published_attribution_ids=recomputed_pub.published_attribution_ids,
            published_report_item_ids=recomputed_pub.published_report_item_ids,
            pdf_audit=pdf_audit,
            exploration_reference_links=exploration_links,
        )
