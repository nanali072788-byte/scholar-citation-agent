"""Controlled paired A/B/C/D ablation & deterministic evidence-retraction experiments (`agent/experiments.py`).

Keeps strictly the two CLI-wired experimental protocols:
1. `run_deterministic_retraction_experiment` (`python -m agent run-retraction`):
   Zero-network, deterministic single-evidence retraction over any frozen snapshot, reporting
   exact `Claim` / `PersonAttribution` / `ReportItem` status transitions.
2. `run_paired_ablation_experiment` (`python -m agent run-ablation`):
   Locked-PDF, locked-model A/B/C/D comparison over real snapshot edges via the shared
   `investigate_edge_clean` runner:
   - `A` (`fixed_window`): exploration tools off, fixed 3-anchor window (~4k tokens), L4 on.
   - `B` (`equal_budget_window`): exploration tools off, static window matched to Group D's
     explorer prompt token budget, L4 on.
   - `C` (`autonomous_no_verifier`): full exploration tools on, L4 verifier disabled
     (`experiment_unverified=True`, `formal_report_eligible=False`).
   - `D` (`full_agent`): default full clean architecture (Tier-1/Tier-2 + debiased L4).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field
from rank_bm25 import BM25Okapi

from backend.storage import CACHE

from .audit import index_pdf_cache_by_sha256
from .contracts import (
    AgentEvent,
    CitationEdge,
    CitationOperation,
    CitationPurpose,
    CitationSemantics,
    Claim,
    Contribution,
    Evidence,
    EvidenceBundleExport,
    EvidenceLocator,
    ModificationLevel,
    StrictModel,
    StudyInputContract,
    Work,
    WorkVersion,
    project_semantics_to_legacy,
)
from .grounding import ground_quote
from .honors import DEFAULT_HONOR_REGISTRY, HonorAuditRegistry, load_honor_registry
from .investigator import TransientEvaluationInput, TurnTelemetry
from .ledger import BudgetSnapshot, StudyLedger
from .llm import LLMGateway
from .parser import ParsedPaperDocument, parse_pdf_document
from .prompts import (
    BM25_RAG_BASELINE_SYSTEM_PROMPT,
    EXPLORER_SYSTEM_PROMPT,
    VANILLA_BASELINE_SYSTEM_PROMPT,
)
from .publication import PublicationPolicy, evaluate as evaluate_publication
from .run import EdgeRunOutcome, _date_evidence_for_version, build_gateway_config, investigate_edge_clean

ExperimentMode = Literal[
    "fixed_window",
    "equal_budget_window",
    "autonomous_no_verifier",
    "full_agent",
    "vanilla_single_turn_llm",
    "bm25_top5_rag_no_biblio",
]


class ExperimentModeSpec(StrictModel):
    mode: ExperimentMode
    group_code: Literal["A", "B", "C", "D", "E1", "E2"]
    description: str
    allow_exploration_tools: bool
    enable_l4_verifier: bool
    default_equal_budget_tokens: int | None = None
    formal_report_eligible: bool
    changed_variables_vs_full_agent: list[str] = Field(default_factory=list)


EXPERIMENT_MODE_SPECS: dict[ExperimentMode, ExperimentModeSpec] = {
    "fixed_window": ExperimentModeSpec(
        mode="fixed_window",
        group_code="A",
        description="Static fixed initial anchor window (<=3 anchor windows, exploration tools off, L4 on).",
        allow_exploration_tools=False,
        enable_l4_verifier=True,
        default_equal_budget_tokens=4000,
        formal_report_eligible=False,
        changed_variables_vs_full_agent=["allow_exploration_tools=False", "static_window_cap=4000"],
    ),
    "equal_budget_window": ExperimentModeSpec(
        mode="equal_budget_window",
        group_code="B",
        description="Static expanded anchor window matched to Group D explorer prompt token budget (tools off, L4 on).",
        allow_exploration_tools=False,
        enable_l4_verifier=True,
        default_equal_budget_tokens=12000,
        formal_report_eligible=False,
        changed_variables_vs_full_agent=["allow_exploration_tools=False", "static_window_matched_to_D"],
    ),
    "autonomous_no_verifier": ExperimentModeSpec(
        mode="autonomous_no_verifier",
        group_code="C",
        description="Autonomous Tier-1/Tier-2 tool calling with debiased L4 verifier disabled (isolated unverified).",
        allow_exploration_tools=True,
        enable_l4_verifier=False,
        default_equal_budget_tokens=None,
        formal_report_eligible=False,
        changed_variables_vs_full_agent=["enable_l4_verifier=False", "experiment_unverified=True"],
    ),
    "full_agent": ExperimentModeSpec(
        mode="full_agent",
        group_code="D",
        description="Default full clean architecture (Append-Only native Tool Calling + debiased L4 + L5).",
        allow_exploration_tools=True,
        enable_l4_verifier=True,
        default_equal_budget_tokens=None,
        formal_report_eligible=True,
        changed_variables_vs_full_agent=[],
    ),
    "vanilla_single_turn_llm": ExperimentModeSpec(
        mode="vanilla_single_turn_llm",
        group_code="E1",
        description="External Baseline 1: Generic single-turn LLM with metadata/abstract only (no fulltext tools, no biblio binding, no L4/L5).",
        allow_exploration_tools=False,
        enable_l4_verifier=False,
        default_equal_budget_tokens=1200,
        formal_report_eligible=False,
        changed_variables_vs_full_agent=[
            "metadata_and_abstract_only=True",
            "biblio_binding=False",
            "allow_exploration_tools=False",
            "quote_grounder_gate=False",
            "enable_l4_verifier=False",
        ],
    ),
    "bm25_top5_rag_no_biblio": ExperimentModeSpec(
        mode="bm25_top5_rag_no_biblio",
        group_code="E2",
        description="External Baseline 2: Traditional BM25 Top-5 chunk RAG without bibliography anchor binding, tool calling, or debiased L4.",
        allow_exploration_tools=False,
        enable_l4_verifier=False,
        default_equal_budget_tokens=4000,
        formal_report_eligible=False,
        changed_variables_vs_full_agent=[
            "bm25_top5_chunks=True",
            "biblio_binding=False",
            "allow_exploration_tools=False",
            "quote_grounder_gate=False",
            "enable_l4_verifier=False",
        ],
    ),
}


def resolve_experiment_mode_kwargs(
    mode: ExperimentMode = "full_agent",
    *,
    equal_budget_tokens: int | None = None,
) -> dict[str, Any]:
    if mode not in EXPERIMENT_MODE_SPECS:
        raise ValueError(f"Unknown experiment mode: {mode!r}")
    spec = EXPERIMENT_MODE_SPECS[mode]
    eff_equal = equal_budget_tokens if equal_budget_tokens is not None else spec.default_equal_budget_tokens
    return {
        "spec": spec,
        "allow_exploration_tools": spec.allow_exploration_tools,
        "enable_l4_verifier": spec.enable_l4_verifier,
        "static_equal_budget_tokens": eff_equal if not spec.allow_exploration_tools else None,
        "extra_manifest_meta": {
            "experiment_mode": spec.mode,
            "experiment_group_code": spec.group_code,
            "formal_report_eligible": spec.formal_report_eligible,
            "experimental_isolated": not spec.formal_report_eligible,
            "changed_variables_vs_full_agent": list(spec.changed_variables_vs_full_agent),
        },
    }


# ---------------------------------------------------------------------------
# 1. Deterministic Single-Evidence Retraction Experiment (`run-retraction`)
# ---------------------------------------------------------------------------


class RetractionTransitionRecord(StrictModel):
    removed_evidence_id: str
    removed_display_id: str | None = None
    removed_kind: str
    withdrawn_claim_ids: list[str] = Field(default_factory=list)
    withdrawn_attribution_ids: list[str] = Field(default_factory=list)
    withdrawn_report_item_ids: list[str] = Field(default_factory=list)
    published_claims_before: int
    published_claims_after: int
    published_attributions_before: int
    published_attributions_after: int


class DeterministicRetractionReport(StrictModel):
    study_id: str
    snapshot_id: str
    created_at: str
    total_evidences_tested: int
    impactful_retractions_count: int
    transitions: list[RetractionTransitionRecord] = Field(default_factory=list)


def run_deterministic_retraction_experiment(
    snapshot_dir: Path | str,
    *,
    evidence_ids_to_test: Sequence[str] | None = None,
    output_path: Path | str | None = None,
) -> DeterministicRetractionReport:
    """Zero-network deterministic single-evidence retraction audit over a frozen snapshot."""
    sdir = Path(snapshot_dir)
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    bundle = EvidenceBundleExport.model_validate(
        json.loads((sdir / "evidence.json").read_text(encoding="utf-8"))
    )
    policy = PublicationPolicy(
        require_l4_for_strong_claims=manifest.get("experiment_mode") != "autonomous_no_verifier",
        enforce_semantics_projection_consistency=manifest.get("architecture") == "clean_tool_calling",
    )

    baseline = evaluate_publication(
        bundle.claims,
        bundle.evidence,
        policy,
        attributions=bundle.attributions,
        report_items=bundle.report_items,
        edges=bundle.edges,
        versions=bundle.versions,
    )
    base_c = set(baseline.published_claim_ids)
    base_a = set(baseline.published_attribution_ids)
    base_r = set(baseline.published_report_item_ids)

    disp_to_ev = {ev.display_id: ev for ev in bundle.evidence if ev.display_id}
    id_to_ev = {ev.evidence_id: ev for ev in bundle.evidence}
    if evidence_ids_to_test:
        targets: list[Evidence] = []
        for raw_id in evidence_ids_to_test:
            ev = id_to_ev.get(raw_id) or disp_to_ev.get(raw_id) or disp_to_ev.get(f"[{raw_id.strip('[]')}]")
            if ev is not None:
                targets.append(ev)
    else:
        targets = list(bundle.evidence)

    transitions: list[RetractionTransitionRecord] = []
    for ev in targets:
        after = evaluate_publication(
            bundle.claims,
            bundle.evidence,
            policy,
            attributions=bundle.attributions,
            report_items=bundle.report_items,
            edges=bundle.edges,
            versions=bundle.versions,
            removed_evidence_ids=[ev.evidence_id],
        )
        w_claims = sorted(base_c - set(after.published_claim_ids))
        w_attrs = sorted(base_a - set(after.published_attribution_ids))
        w_items = sorted(base_r - set(after.published_report_item_ids))
        transitions.append(
            RetractionTransitionRecord(
                removed_evidence_id=ev.evidence_id,
                removed_display_id=ev.display_id,
                removed_kind=ev.kind,
                withdrawn_claim_ids=w_claims,
                withdrawn_attribution_ids=w_attrs,
                withdrawn_report_item_ids=w_items,
                published_claims_before=len(base_c),
                published_claims_after=len(after.published_claim_ids),
                published_attributions_before=len(base_a),
                published_attributions_after=len(after.published_attribution_ids),
            )
        )

    impactful = sum(1 for t in transitions if t.withdrawn_claim_ids or t.withdrawn_attribution_ids)
    report = DeterministicRetractionReport(
        study_id=bundle.study_id,
        snapshot_id=bundle.snapshot_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        total_evidences_tested=len(transitions),
        impactful_retractions_count=impactful,
        transitions=transitions,
    )
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# 2. Paired Controlled A/B/C/D Ablation Runner (`run-ablation`)
# ---------------------------------------------------------------------------


class PairedEdgeCaseInput(StrictModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    edge: CitationEdge
    target_work: Work
    citing_work: Work
    citing_version: WorkVersion
    parsed_doc: ParsedPaperDocument
    contributions: list[Contribution]
    target_evidences: list[Evidence]


class PairedEdgeModeRecord(StrictModel):
    edge_id: str
    mode: ExperimentMode
    group_code: Literal["A", "B", "C", "D", "E1", "E2"]
    formal_report_eligible: bool
    changed_variables: list[str]
    calibrated_target_budget_tokens: int | None = None
    rounds_executed: int
    stop_reason: str
    published_claims: list[dict[str, Any]] = Field(default_factory=list)
    non_published_claims: list[dict[str, Any]] = Field(default_factory=list)
    grounded_claims_count: int = 0
    ungrounded_claims_count: int = 0
    published_attributions_count: int = 0
    explorer_prompt_tokens: int = 0
    explorer_cached_tokens: int = 0
    explorer_completion_tokens: int = 0
    l4_calls: int = 0
    l4_prompt_tokens: int = 0
    l4_completion_tokens: int = 0
    budget_used: BudgetSnapshot


class PairedAblationReport(StrictModel):
    experiment_id: str
    created_at: str
    model_name: str
    modes_compared: list[ExperimentMode]
    edges_evaluated: list[str]
    per_edge_results: dict[str, dict[str, PairedEdgeModeRecord]]
    aggregate_by_mode: dict[str, dict[str, Any]]


def _edge_ablation_difficulty_score(
    edge: CitationEdge,
    *,
    page_count: int,
    edge_claims: Sequence[Any],
    edge_evidences: Sequence[Evidence],
) -> float:
    """Objective structural complexity score prioritizing long docs, visual regions, and L4-active cases."""
    score = 0.0
    if page_count >= 50:
        score += 65.0
    elif page_count >= 25:
        score += 45.0
    elif page_count >= 15:
        score += 12.0
    if any(ev.kind == "visual_region" for ev in edge_evidences):
        score += 40.0
    has_l4_restrict_or_reject = any(
        r.layer == "L4_semantic" and r.verdict in {"RESTRICT_SCOPE", "CONTRADICTED", "INSUFFICIENT_CONTEXT"}
        for c in edge_claims
        for r in c.review
    )
    if has_l4_restrict_or_reject:
        score += 30.0
    elif any(r.layer == "L4_semantic" for c in edge_claims for r in c.review):
        score += 15.0
    if any(c.action in {"adopt", "extend", "reuse_resource"} or c.sentiment != "neutral" for c in edge_claims):
        score += 20.0
    if len(edge_claims) >= 2:
        score += 10.0 + min(len(edge_claims), 5) * 2.0
    score += min(page_count, 40) * 0.2
    return score


def load_paired_cases_from_snapshot(
    snapshot_dir: Path | str,
    *,
    edge_ids: Sequence[str] | None = None,
    max_cases: int | None = 3,
    cache_dir: Path | str = CACHE,
) -> list[PairedEdgeCaseInput]:
    """Load locked readable edges + cached PDFs (stratified across target directions & complexity)."""
    import pymupdf

    sdir = Path(snapshot_dir)
    bundle = EvidenceBundleExport.model_validate(json.loads((sdir / "evidence.json").read_text(encoding="utf-8")))
    sel_json = json.loads((sdir / "selection.json").read_text(encoding="utf-8"))
    contribs_all = [Contribution.model_validate(c) for c in (sel_json.get("contributions") or [])]
    selected_targets: list[str] = list((sel_json.get("selection_plan") or {}).get("selected_work_ids") or [])

    works_map = {w.work_id: w for w in bundle.works}
    versions_map = {v.version_id: v for v in bundle.versions}
    sha_map = index_pdf_cache_by_sha256(cache_dir)

    claims_by_edge: dict[str, list[Any]] = {}
    for cl in bundle.claims:
        claims_by_edge.setdefault(cl.edge_id, []).append(cl)
    evs_by_work: dict[str, list[Evidence]] = {}
    for ev in bundle.evidence:
        if ev.work_id:
            evs_by_work.setdefault(ev.work_id, []).append(ev)

    wanted = set(edge_ids) if edge_ids else None
    candidates: list[tuple[CitationEdge, Path, str, float]] = []
    for edge in bundle.edges:
        if edge.access != "ok":
            continue
        if wanted is not None and edge.edge_id not in wanted:
            continue
        citing_evs = [
            ev
            for ev in evs_by_work.get(edge.citing_work_id, [])
            if ev.content_sha256 and ev.version_id
        ]
        if not citing_evs:
            continue
        ev0 = citing_evs[0]
        pdf_path = sha_map.get(ev0.content_sha256 or "")
        if pdf_path is None or not pdf_path.is_file():
            continue
        vid = ev0.version_id or (edge.version_ids[-1] if edge.version_ids else f"ver:{edge.citing_work_id}")
        try:
            with pymupdf.open(str(pdf_path)) as pdoc_meta:
                pcount = len(pdoc_meta)
        except Exception:
            pcount = 0
        diff_score = _edge_ablation_difficulty_score(
            edge,
            page_count=pcount,
            edge_claims=claims_by_edge.get(edge.edge_id, []),
            edge_evidences=citing_evs,
        )
        candidates.append((edge, pdf_path, vid, diff_score))

    if wanted is not None:
        order_map = {eid: i for i, eid in enumerate(edge_ids or [])}
        chosen_tuples = sorted(candidates, key=lambda x: order_map.get(x[0].edge_id, 9999))
    else:
        # Round-robin across all target directions, picking highest-complexity cases in each direction first
        by_target: dict[str, list[tuple[CitationEdge, Path, str, float]]] = {}
        for item in candidates:
            by_target.setdefault(item[0].target_work_id, []).append(item)
        for tid_list in by_target.values():
            tid_list.sort(key=lambda x: (-x[3], x[0].edge_id))

        target_order = [t for t in selected_targets if t in by_target] + [
            t for t in sorted(by_target.keys()) if t not in selected_targets
        ]
        chosen_tuples = []
        round_idx = 0
        limit = max_cases if max_cases is not None else len(candidates)
        while len(chosen_tuples) < limit:
            progressed = False
            for tid in target_order:
                bucket = by_target[tid]
                if round_idx < len(bucket):
                    chosen_tuples.append(bucket[round_idx])
                    progressed = True
                    if len(chosen_tuples) >= limit:
                        break
            if not progressed:
                break
            round_idx += 1

    cases: list[PairedEdgeCaseInput] = []
    for edge, pdf_path, vid, _sc in chosen_tuples:
        c_ver = versions_map.get(vid) or WorkVersion(version_id=vid, work_id=edge.citing_work_id)
        doc = parse_pdf_document(pdf_path, work_id=edge.citing_work_id, version_id=vid)
        t_evs = [ev for ev in bundle.evidence if ev.work_id == edge.target_work_id and ev.kind == "work_contribution"]
        t_contribs = [c for c in contribs_all if c.work_id == edge.target_work_id]
        cases.append(
            PairedEdgeCaseInput(
                edge=edge,
                target_work=works_map[edge.target_work_id],
                citing_work=works_map[edge.citing_work_id],
                citing_version=c_ver,
                parsed_doc=doc,
                contributions=t_contribs,
                target_evidences=t_evs,
            )
        )
    return cases


class _ExternalBaselineClaimItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    object: str
    operation: CitationOperation
    purpose: CitationPurpose
    modification: ModificationLevel
    evaluation: TransientEvaluationInput | None
    scope: str
    statement_zh: str
    evidence_quote: str
    page_hint: int | None


class _ExternalBaselineOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claims: list[_ExternalBaselineClaimItem]


async def investigate_edge_external_baseline(
    *,
    mode: Literal["vanilla_single_turn_llm", "bm25_top5_rag_no_biblio"],
    study_id: str,
    edge: CitationEdge,
    target_work: Work,
    citing_work: Work,
    citing_version: WorkVersion,
    doc: ParsedPaperDocument,
    contributions: Sequence[Contribution],
    target_evidences: Sequence[Evidence],
    gateway: LLMGateway,
) -> EdgeRunOutcome:
    """Execute one of the two external comparison baselines (`E1` vanilla single-turn LLM or `E2` BM25 Top-5 RAG)."""
    out_edge = edge.model_copy(deep=True)
    out_edge.version_ids = [citing_version.version_id]
    out_edge.binding = "unverified"
    contrib_id = contributions[0].contribution_id if contributions else None
    contrib_desc = "; ".join(f"{c.name} (aliases={c.aliases})" for c in contributions) or target_work.title
    date_ev = _date_evidence_for_version(out_edge.edge_id, citing_version)
    all_evs: list[Evidence] = [*target_evidences, date_ev]

    if mode == "vanilla_single_turn_llm":
        opening_excerpt = doc.pages[0].markdown[:1200] if doc.pages else ""
        context_block = (
            "Available Citing Paper Metadata & Opening Abstract Only (No Fulltext Tool Access):\n"
            f"Title: {citing_work.title}\n"
            f"Authors: {', '.join((citing_work.authors or [])[:8])}\n"
            f"Year: {citing_work.year or 'unknown'}\n"
            f"Opening Excerpt:\n{opening_excerpt}"
        )
    else:
        # Traditional BM25 Top-5 paragraph retrieval WITHOUT bibliography binding or conflict-marker filtering
        paras = list(doc.paragraphs)
        if paras:
            corpus_tokens = [re.findall(r"[a-z0-9]+", p.text.lower()) or ["empty"] for p in paras]
            bm25 = BM25Okapi(corpus_tokens)
            query_str = " ".join(
                [
                    target_work.title or "",
                    *(target_work.authors or [])[:3],
                    *(c.name for c in contributions),
                    *(a for c in contributions for a in c.aliases),
                ]
            )
            q_tokens = re.findall(r"[a-z0-9]+", query_str.lower()) or ["citation"]
            scores = bm25.get_scores(q_tokens)
            top_indices = sorted(range(len(paras)), key=lambda i: (-float(scores[i]), i))[:5]
            top_indices.sort()
            chunks_txt = "\n\n".join(
                f"--- Chunk (Page {paras[i].page}, Section: {paras[i].section}) ---\n{paras[i].text[:900]}"
                for i in top_indices
            )
        else:
            chunks_txt = doc.pages[0].markdown[:2000] if doc.pages else ""
        context_block = f"BM25 Top-5 Retrieved Chunks (No Bibliography Reference Binding):\n{chunks_txt}"

    baseline_sys_prompt = (
        VANILLA_BASELINE_SYSTEM_PROMPT
        if mode == "vanilla_single_turn_llm"
        else BM25_RAG_BASELINE_SYSTEM_PROMPT
    )
    user_task_line = (
        "Infer how this Citing Paper cites, uses, extends, compares, or contextualizes the Target Paper based on the citation link and provided metadata/abstract in structured JSON `{\"claims\": [...]}`."
        if mode == "vanilla_single_turn_llm"
        else "Identify how the Citing Paper uses, extends, compares, or mentions the Target Paper from the retrieved chunks in structured JSON `{\"claims\": [...]}`. Return `{\"claims\": []}` only if none of the retrieved chunks relate to the Target Paper."
    )
    res = await gateway.chat_structured(
        messages=[
            {"role": "system", "content": baseline_sys_prompt},
            {
                "role": "user",
                "content": (
                    f"Target Paper: {target_work.title} ({target_work.year or 'unknown'})\n"
                    f"Target Authors: {', '.join((target_work.authors or [])[:6])}\n"
                    f"Primary Contribution(s): {contrib_desc}\n\n"
                    f"Citing Paper (known to cite Target Paper in citation index): {citing_work.title} ({citing_work.year or 'unknown'})\n\n"
                    f"{context_block}\n\n"
                    f"{user_task_line}"
                ),
            },
        ],
        response_model=_ExternalBaselineOutput,
        role="explorer",
        edge_id=out_edge.edge_id,
        step_id=f"baseline_{mode}",
        max_tokens=1200,
    )

    telem = [
        TurnTelemetry(
            turn=1,
            request_key=res.request_key or f"req:{mode}:{out_edge.edge_id}",
            tool_names=[mode],
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            cached_tokens=res.cached_tokens,
            elapsed_ms=res.elapsed_ms,
        )
    ]
    events = [
        AgentEvent(
            event_id=f"evt:{out_edge.edge_id}:1",
            sequence=1,
            edge_id=out_edge.edge_id,
            source="model",
            action=mode,
            reason=f"ok={res.ok}",
            cost={
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "cached_tokens": res.cached_tokens,
                "elapsed_ms": res.elapsed_ms,
            },
        )
    ]
    if not res.ok or res.parsed is None:
        out_edge.review_status = "failed"
        out_edge.stop_reason = res.error or "baseline_llm_failed"
        return EdgeRunOutcome(
            edge=out_edge,
            citing_version=citing_version,
            evidence=all_evs,
            claims=[],
            events=events,
            telemetry=telem,
            stop_reason=out_edge.stop_reason,
            rounds_executed=1,
        )

    claims_out: list[Claim] = []
    t_contrib_eids = [ev.evidence_id for ev in target_evidences if ev.kind == "work_contribution"][:1]
    for idx, item in enumerate(res.parsed.claims[:4], 1):
        cid = f"claim:{out_edge.edge_id}:{mode}:{idx}"
        sl = ground_quote(item.evidence_quote, doc.audit_pages, page_hint=item.page_hint) if item.evidence_quote.strip() else None
        ev_id = f"ev:body:{out_edge.edge_id}:{mode}:{idx}"
        if sl is not None:
            all_evs.append(
                Evidence(
                    evidence_id=ev_id,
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
        else:
            # Ungrounded / hallucinated quote preserved as unverified metadata locator so blind evaluation measures hallucination rate accurately
            all_evs.append(
                Evidence(
                    evidence_id=ev_id,
                    kind="body",
                    work_id=citing_work.work_id,
                    version_id=doc.version_id,
                    source_url=citing_version.source_url,
                    locator=EvidenceLocator(kind="metadata_record", note=f"ungrounded_{mode}_quote"),
                    quote=(item.evidence_quote.strip() or citing_work.title)[:300],
                    verified=False,
                )
            )

        dom_eval = item.evaluation.to_domain() if item.evaluation is not None else None
        sem = CitationSemantics(
            object=item.object.strip() or target_work.title[:60],
            operation=item.operation,
            purpose=item.purpose,
            modification=item.modification,
            evaluation=dom_eval,
            scope=item.scope.strip() or "Baseline prediction",
            evidence_ids=[ev_id],
        )
        act, sent, stgt = project_semantics_to_legacy(sem, raw_operation=item.operation)
        claims_out.append(
            Claim(
                claim_id=cid,
                edge_id=out_edge.edge_id,
                contribution_id=contrib_id,
                subject=citing_work.title[:120],
                action=act,
                object=sem.object,
                scope=sem.scope,
                sentiment=sent,
                sentiment_target=stgt,
                text=item.statement_zh.strip() or f"{citing_work.title[:40]} -> {act}",
                support_sets=[[*t_contrib_eids, date_ev.evidence_id, ev_id]],
                status="published",
                experiment_unverified=True,
                semantics=sem,
            )
        )

    out_edge.review_status = "completed" if claims_out else "abstained"
    out_edge.stop_reason = f"{mode}_done" if claims_out else f"{mode}_empty"
    return EdgeRunOutcome(
        edge=out_edge,
        citing_version=citing_version,
        evidence=all_evs,
        claims=claims_out,
        events=events,
        telemetry=telem,
        stop_reason=out_edge.stop_reason,
        rounds_executed=1,
    )


async def run_paired_ablation_experiment(
    *,
    experiment_id: str,
    cases: Sequence[PairedEdgeCaseInput],
    contract: StudyInputContract,
    output_dir: Path | str,
    modes: Sequence[ExperimentMode] = ("full_agent", "fixed_window", "equal_budget_window", "autonomous_no_verifier"),
    honor_registry: HonorAuditRegistry | None = None,
    gateway_client: Any | None = None,
) -> PairedAblationReport:
    """Execute paired A/B/C/D ablation over locked cases (running `full_agent` first to calibrate B)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    active_honors = honor_registry or load_honor_registry(contract.notable_scholar_policy.honor_registry_path)
    scholar_names = [contract.disambiguation.primary_name, *contract.disambiguation.english_names]

    ordered_modes: list[ExperimentMode] = []
    if "full_agent" in modes:
        ordered_modes.append("full_agent")
    for m in modes:
        if m not in ordered_modes:
            ordered_modes.append(m)

    per_edge: dict[str, dict[str, PairedEdgeModeRecord]] = {c.edge.edge_id: {} for c in cases}
    d_prompt_budget_by_edge: dict[str, int] = {}
    gw_cfg = build_gateway_config(contract)

    for mode in ordered_modes:
        cfg = resolve_experiment_mode_kwargs(mode)
        spec: ExperimentModeSpec = cfg["spec"]
        mode_study_id = f"{experiment_id}_{mode}"
        ledger = StudyLedger(out_dir / f"ablation_{mode}.sqlite3")
        ledger.init_or_load_study(mode_study_id, contract, run_options={"experiment_mode": mode})
        gateway = LLMGateway(gw_cfg, ledger, study_id=mode_study_id, text_client=gateway_client)
        try:
            for case in cases:
                eid = case.edge.edge_id
                static_cap = cfg["static_equal_budget_tokens"]
                if mode == "equal_budget_window" and eid in d_prompt_budget_by_edge:
                    static_cap = min(52_000, max(3000, d_prompt_budget_by_edge[eid]))

                if mode in {"vanilla_single_turn_llm", "bm25_top5_rag_no_biblio"}:
                    outcome = await investigate_edge_external_baseline(
                        mode=mode,  # type: ignore[arg-type]
                        study_id=mode_study_id,
                        edge=case.edge,
                        target_work=case.target_work,
                        citing_work=case.citing_work,
                        citing_version=case.citing_version,
                        doc=case.parsed_doc,
                        contributions=case.contributions,
                        target_evidences=case.target_evidences,
                        gateway=gateway,
                    )
                else:
                    outcome = await investigate_edge_clean(
                        study_id=mode_study_id,
                        edge=case.edge,
                        target_work=case.target_work,
                        citing_work=case.citing_work,
                        citing_version=case.citing_version,
                        doc=case.parsed_doc,
                        contributions=case.contributions,
                        target_evidences=case.target_evidences,
                        gateway=gateway,
                        ledger=ledger,
                        honor_registry=active_honors,
                        excluded_scholar_names=scholar_names,
                        allow_exploration_tools=spec.allow_exploration_tools,
                        static_window_token_budget=static_cap,
                        enable_l4_verifier=spec.enable_l4_verifier,
                        experiment_unverified=not spec.formal_report_eligible,
                    )
                exp_pt = sum(t.prompt_tokens for t in outcome.telemetry)
                exp_ca = sum(t.cached_tokens for t in outcome.telemetry)
                exp_ct = sum(t.completion_tokens for t in outcome.telemetry)
                if mode == "full_agent":
                    d_prompt_budget_by_edge[eid] = exp_pt

                ev_by_id = {ev.evidence_id: ev for ev in outcome.evidence}
                pub_claim_dicts: list[dict[str, Any]] = []
                grounded_cnt = 0
                ungrounded_cnt = 0
                for c in outcome.claims:
                    if c.status != "published":
                        continue
                    body_eids = (
                        list(c.semantics.evidence_ids)
                        if (c.semantics is not None and c.semantics.evidence_ids)
                        else [
                            eid
                            for eid in (c.support_sets[0] if c.support_sets else [])
                            if eid in ev_by_id and ev_by_id[eid].kind in {"body", "visual_region"}
                        ]
                    )
                    is_grounded = bool(body_eids) and all(
                        ev_by_id.get(eid) is not None and ev_by_id[eid].verified for eid in body_eids
                    )
                    if is_grounded:
                        grounded_cnt += 1
                    else:
                        ungrounded_cnt += 1
                    pub_claim_dicts.append(
                        {
                            "action": c.action,
                            "sentiment": c.sentiment,
                            "text": c.text,
                            "grounded": is_grounded,
                        }
                    )

                per_edge[eid][mode] = PairedEdgeModeRecord(
                    edge_id=eid,
                    mode=mode,
                    group_code=spec.group_code,
                    formal_report_eligible=spec.formal_report_eligible,
                    changed_variables=list(spec.changed_variables_vs_full_agent),
                    calibrated_target_budget_tokens=static_cap if mode == "equal_budget_window" else None,
                    rounds_executed=outcome.rounds_executed,
                    stop_reason=outcome.stop_reason,
                    published_claims=pub_claim_dicts,
                    non_published_claims=[
                        {"action": c.action, "status": c.status, "reason": c.reason}
                        for c in outcome.claims
                        if c.status != "published"
                    ],
                    grounded_claims_count=grounded_cnt,
                    ungrounded_claims_count=ungrounded_cnt,
                    published_attributions_count=sum(1 for a in outcome.attributions if a.status == "published"),
                    explorer_prompt_tokens=exp_pt,
                    explorer_cached_tokens=exp_ca,
                    explorer_completion_tokens=exp_ct,
                    l4_calls=outcome.l4_calls,
                    l4_prompt_tokens=outcome.l4_prompt_tokens,
                    l4_completion_tokens=outcome.l4_completion_tokens,
                    budget_used=ledger.get_budget_snapshot(mode_study_id),
                )
        finally:
            await gateway.aclose()

    agg: dict[str, dict[str, Any]] = {}
    for mode in ordered_modes:
        recs = [per_edge[c.edge.edge_id][mode] for c in cases if mode in per_edge[c.edge.edge_id]]
        agg[mode] = {
            "group_code": EXPERIMENT_MODE_SPECS[mode].group_code,
            "edges_evaluated": len(recs),
            "published_claims_total": sum(len(r.published_claims) for r in recs),
            "grounded_claims_total": sum(r.grounded_claims_count for r in recs),
            "ungrounded_claims_total": sum(r.ungrounded_claims_count for r in recs),
            "abstained_edges": sum(1 for r in recs if not r.published_claims),
            "explorer_prompt_tokens_total": sum(r.explorer_prompt_tokens for r in recs),
            "explorer_cached_tokens_total": sum(r.explorer_cached_tokens for r in recs),
            "calibrated_target_budget_tokens_total": (
                sum(r.calibrated_target_budget_tokens or 0 for r in recs)
                if mode == "equal_budget_window"
                else None
            ),
            "l4_calls_total": sum(r.l4_calls for r in recs),
            "l4_prompt_tokens_total": sum(r.l4_prompt_tokens for r in recs),
        }

    report = PairedAblationReport(
        experiment_id=experiment_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        model_name=gw_cfg.text.model_name,
        modes_compared=ordered_modes,
        edges_evaluated=[c.edge.edge_id for c in cases],
        per_edge_results=per_edge,
        aggregate_by_mode=agg,
    )
    (out_dir / "paired_ablation_report.json").write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
