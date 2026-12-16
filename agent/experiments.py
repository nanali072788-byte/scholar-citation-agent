"""Controlled ablation modes (A/B/C/D), deterministic retraction, raw-material masking (`E03`), Harness strength ablation, and Layer C blind-evaluation export (`agent/experiments`).

Strict academic & experimental integrity invariants (T7):
1. Four paired experimental modes (`full_agent` is always the default):
   - `A` (`fixed_window`): `allow_exploration_tools=False`, fixed 3-anchor preview window, L4 enabled.
   - `B` (`equal_budget_window`): `allow_exploration_tools=False`, static expanded window matched to
     Group `D`'s serialized Explorer input token budget on the same edge, L4 enabled.
   - `C` (`autonomous_no_verifier`): `allow_exploration_tools=True`, `enable_l4_verifier=False`;
     retains L1 schema/ID checks, PDF slice authenticity, and `undelivered_evidence_guard`, marks
     all claims `experiment_unverified=True`, and isolates outputs (`formal_report_eligible=False`)
     so unverified claims NEVER mix into formal study reports.
   - `D` (`full_agent`): `allow_exploration_tools=True`, `enable_l4_verifier=True` (default).
2. Experiment implementation, actual experiment execution, and Layer C independent human blind
   annotation are explicitly distinguished (`human_labels_populated=False` in exported blank sheets;
   zero fabricated human labels or blind-test accuracy numbers).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Literal, Sequence

from pydantic import Field

from backend.storage import CACHE, ROOT as REPO_ROOT

from .audit import (
    DEFAULT_DEV_ISOLATION_PATH,
    check_blind_test_isolation,
    index_pdf_cache_by_sha256,
    parse_pdf_full_document,
)
from .context import estimate_serialized_tokens
from .gateway import OpenAICompatibleGateway
from .metrics import build_study_fact_table
from .publication import PublicationPolicy, evaluate
from .reading import ParsedDocumentIndex, index_normalized_document, index_raw_pages
from .review import (
    DEFAULT_HONOR_REGISTRY,
    EXPLORER_SYSTEM_PROMPT,
    EdgeInvestigationOutcome,
    HonorAuditRegistry,
    L4_DEBIASED_SYSTEM_PROMPT,
    prepare_edge,
    explore_edge,
    verify_proposals,
    finalize_edge,
    investigate_edge,
    load_honor_registry,
)
from .schemas import (
    AccessRecord,
    AgentEvent,
    CandidateClaimProposal,
    CitationEdge,
    Contribution,
    DateRange,
    DocumentIdentityRecord,
    DocumentSnapshot,
    Evidence,
    EvidenceBundleExport,
    ParseRecord,
    StrictModel,
    StudyInputContract,
    Work,
    WorkVersion,
)
from .selection import RepresentativeSelectionPlan, TargetCitationSamplingPlan
from .store import BudgetSnapshot, EdgeBudgetController, StudyStore
from .verification import (
    AdjudicatedProposal,
    adjudicate_submitted_proposals,
    materialize_non_published_claim,
    verify_and_materialize_approved_proposal,
)

ExperimentMode = Literal[
    "fixed_window",
    "equal_budget_window",
    "autonomous_no_verifier",
    "full_agent",
]

HarnessConstraintTier = Literal[
    "minimal_safety_only",
    "l2_l3_deterministic_only",
    "full_l1_to_l5_harness",
]


class ExperimentModeSpec(StrictModel):
    mode: ExperimentMode
    group_code: Literal["A", "B", "C", "D"]
    description: str
    allow_exploration_tools: bool
    enable_l3_semantic_checks: bool = True
    enable_l4_verifier: bool
    short_doc_char_threshold: int
    max_anchor_previews_override: int | None = None
    default_equal_budget_tokens: int | None = None
    formal_report_eligible: bool
    changed_variables_vs_full_agent: list[str] = Field(default_factory=list)


EXPERIMENT_MODE_SPECS: dict[ExperimentMode, ExperimentModeSpec] = {
    "fixed_window": ExperimentModeSpec(
        mode="fixed_window",
        group_code="A",
        description="Static fixed initial anchor window (3 anchor previews, exploration tools disabled, full_short_document disabled, L4 verifier active).",
        allow_exploration_tools=False,
        enable_l3_semantic_checks=True,
        enable_l4_verifier=True,
        short_doc_char_threshold=0,
        max_anchor_previews_override=3,
        default_equal_budget_tokens=None,
        formal_report_eligible=False,
        changed_variables_vs_full_agent=[
            "allow_exploration_tools=False",
            "short_doc_char_threshold=0",
            "max_anchor_previews=3",
        ],
    ),
    "equal_budget_window": ExperimentModeSpec(
        mode="equal_budget_window",
        group_code="B",
        description="Static expanded window calibrated to full_agent Explorer input token budget (accounting for system/wrapper overhead, exploration tools disabled, L4 verifier active).",
        allow_exploration_tools=False,
        enable_l3_semantic_checks=True,
        enable_l4_verifier=True,
        short_doc_char_threshold=0,
        max_anchor_previews_override=12,
        default_equal_budget_tokens=10000,
        formal_report_eligible=False,
        changed_variables_vs_full_agent=[
            "allow_exploration_tools=False",
            "short_doc_char_threshold=0",
            "static_equal_budget_tokens=calibrated_to_D_or_pre_frozen_cap",
        ],
    ),
    "autonomous_no_verifier": ExperimentModeSpec(
        mode="autonomous_no_verifier",
        group_code="C",
        description="Autonomous multi-round investigation with L4 semantic verifier disabled (retains slice authenticity & L1/L2/L3 safety; isolated as experiment_unverified=True).",
        allow_exploration_tools=True,
        enable_l3_semantic_checks=True,
        enable_l4_verifier=False,
        short_doc_char_threshold=75000,
        max_anchor_previews_override=None,
        default_equal_budget_tokens=None,
        formal_report_eligible=False,
        changed_variables_vs_full_agent=[
            "enable_l4_verifier=False",
            "claims_marked_experiment_unverified=True",
            "formal_report_eligible=False",
        ],
    ),
    "full_agent": ExperimentModeSpec(
        mode="full_agent",
        group_code="D",
        description="Default full autonomous citation investigation agent with L1–L5 domain harness and debiased L4 semantic verification.",
        allow_exploration_tools=True,
        enable_l3_semantic_checks=True,
        enable_l4_verifier=True,
        short_doc_char_threshold=75000,
        max_anchor_previews_override=None,
        default_equal_budget_tokens=None,
        formal_report_eligible=True,
        changed_variables_vs_full_agent=[],
    ),
}


def resolve_experiment_mode_kwargs(
    mode: ExperimentMode = "full_agent",
    *,
    equal_budget_tokens: int | None = None,
) -> dict[str, Any]:
    """Return runtime parameters & manifest isolation metadata for `mode`."""
    if mode not in EXPERIMENT_MODE_SPECS:
        raise ValueError(f"Unknown experiment mode: {mode!r}")
    spec = EXPERIMENT_MODE_SPECS[mode]
    eff_equal_tokens = (
        equal_budget_tokens
        if equal_budget_tokens is not None
        else spec.default_equal_budget_tokens
    )
    return {
        "spec": spec,
        "short_doc_char_threshold": spec.short_doc_char_threshold,
        "max_anchor_previews_override": spec.max_anchor_previews_override,
        "static_equal_budget_tokens": (
            eff_equal_tokens if mode == "equal_budget_window" else None
        ),
        "allow_exploration_tools": spec.allow_exploration_tools,
        "enable_l3_semantic_checks": spec.enable_l3_semantic_checks,
        "enable_l4_verifier": spec.enable_l4_verifier,
        "extra_manifest_meta": {
            "experiment_mode": spec.mode,
            "experiment_group_code": spec.group_code,
            "formal_report_eligible": spec.formal_report_eligible,
            "experimental_isolated": not spec.formal_report_eligible,
            "changed_variables_vs_full_agent": list(
                spec.changed_variables_vs_full_agent
            ),
        },
    }


# ---------------------------------------------------------------------------
# 1. Paired Controlled A/B/C/D Ablation Runner (Locked Target/Version/Model/Budget)
# ---------------------------------------------------------------------------


class PairedEdgeCaseInput(StrictModel):
    edge: CitationEdge
    target_work: Work
    citing_work: Work
    contributions: list[Contribution]
    target_evidences: list[Evidence]
    registered_docs: dict[str, ParsedDocumentIndex]
    registered_versions: dict[str, WorkVersion]


class PairedEdgeModeRecord(StrictModel):
    edge_id: str
    mode: ExperimentMode
    group_code: Literal["A", "B", "C", "D"]
    formal_report_eligible: bool
    changed_variables: list[str]
    static_equal_budget_tokens_applied: int | None = None
    target_explorer_prompt_tokens: int | None = None
    rounds_executed: int
    stop_reason: str
    exploration_actions: list[str] = Field(default_factory=list)
    exploration_tool_calls_count: int = 0
    short_doc_full_delivery_triggered: bool = False
    published_claims: list[dict[str, Any]] = Field(default_factory=list)
    non_published_claims: list[dict[str, Any]] = Field(default_factory=list)
    published_attributions_count: int = 0
    budget_used: BudgetSnapshot
    explorer_requests_count: int = 0
    explorer_prompt_tokens: int = 0
    explorer_completion_tokens: int = 0
    l4_requests_count: int = 0
    l4_prompt_tokens: int = 0
    l4_completion_tokens: int = 0


class PairedBudgetDeviationRecord(StrictModel):
    edge_id: str
    budget_matching_mode: Literal[
        "pre_frozen_uniform_cap",
        "post_hoc_matched_to_group_d_with_tolerance",
    ]
    declared_tolerance_ratio: float
    target_explorer_prompt_tokens: int
    calibrated_context_payload_budget_tokens: int
    actual_b_explorer_prompt_tokens: int
    actual_d_explorer_prompt_tokens: int | None = None
    abs_deviation_tokens: int
    relative_deviation_ratio: float
    within_declared_tolerance: bool
    deviation_reason: str


class PairedAblationReport(StrictModel):
    experiment_id: str
    created_at: str
    experiment_scope: Literal[
        "development_paired_case_experiment",
        "formal_paired_ablation_experiment",
    ] = "development_paired_case_experiment"
    implementation_status: Literal["implemented_and_executed"] = "implemented_and_executed"
    independent_human_eval_status: Literal["awaiting_layer_c_blind_annotation"] = (
        "awaiting_layer_c_blind_annotation"
    )
    supported_conclusion_boundary: str = (
        "Without independent adjudicated human gold, paired case outputs compare context efficiency, "
        "tool-guided evidence discovery, and verification behavior on the tested edges; publication counts "
        "alone do not establish overall semantic accuracy superiority."
    )
    model_name: str
    modes_compared: list[ExperimentMode]
    edges_evaluated: list[str]
    locked_controls: dict[str, Any]
    per_edge_budget_comparison: dict[str, PairedBudgetDeviationRecord] = Field(default_factory=dict)
    per_edge_results: dict[str, dict[str, PairedEdgeModeRecord]]
    aggregate_by_mode: dict[str, dict[str, Any]]


_STATIC_WINDOW_SYS_SUFFIX = (
    "\nSTATIC WINDOW EXPERIMENT MODE: Exploration tools (`search_document`, "
    "`read_passages`, `inspect_outline`, `inspect_reference`, `request_version`, "
    "`inspect_visual_region`) are DISABLED. You MUST output ONLY `submit` or `abstain` "
    "based strictly on the delivered sentences."
)
_USER_WRAPPER_PREFIX = (
    "Review the academic citation context below and output ONLY one valid "
    'ActionSelection JSON object (with required key "call"):\n\n'
)


def _calibrate_group_b_context_budget(
    store: StudyStore,
    study_id: str,
    edge_id: str,
    *,
    pre_frozen_explorer_cap_tokens: int | None = None,
) -> tuple[int, int]:
    """Compute `(target_explorer_prompt_tokens, calibrated_user_context_estimator_tokens)` for Group B (F7.1).

    Subtracts Group B's system-prompt + user-wrapper token overhead and applies the empirical
    BPE-to-estimator scale observed on Group D's Explorer calls for the same edge & model, avoiding
    the systematic +25%..+39% overshoot caused by passing raw total prompt_tokens into `assemble_context`.
    """
    b_overhead_est = estimate_serialized_tokens(
        [
            {"role": "system", "content": EXPLORER_SYSTEM_PROMPT + _STATIC_WINDOW_SYS_SUFFIX},
            {"role": "user", "content": _USER_WRAPPER_PREFIX},
        ]
    )
    reqs = [
        r
        for r in store.list_llm_requests(study_id)
        if r.edge_id == edge_id and r.role == "explorer"
    ]
    if pre_frozen_explorer_cap_tokens is not None and pre_frozen_explorer_cap_tokens > 0:
        target_total = int(pre_frozen_explorer_cap_tokens)
        emp_scale = 1.0
        if reqs:
            p_sum = sum(r.prompt_tokens for r in reqs if r.prompt_tokens > 0)
            e_sum = sum(
                estimate_serialized_tokens(r.redacted_request.get("messages") or [])
                for r in reqs
                if r.prompt_tokens > 0
            )
            if p_sum > 0 and e_sum > 0:
                emp_scale = max(0.5, min(2.2, p_sum / e_sum))
        ctx_target = max(256, int(round((target_total / emp_scale) - b_overhead_est)))
        return target_total, ctx_target

    if not reqs:
        return 6000, max(256, 6000 - b_overhead_est)

    prompt_sum = sum(r.prompt_tokens for r in reqs if r.prompt_tokens > 0)
    est_msgs_sum = sum(
        estimate_serialized_tokens(r.redacted_request.get("messages") or [])
        for r in reqs
    )
    if prompt_sum > 0 and est_msgs_sum > 0 and prompt_sum > int(b_overhead_est * 1.35):
        emp_scale = max(0.5, min(2.2, prompt_sum / est_msgs_sum))
        ctx_target = max(512, int(round((prompt_sum / emp_scale) - b_overhead_est)))
        return prompt_sum, ctx_target
    if prompt_sum > 0:
        if prompt_sum > int(b_overhead_est * 1.35):
            return prompt_sum, max(512, prompt_sum - b_overhead_est)
        return prompt_sum, max(512, prompt_sum)
    fallback_total = max(512, est_msgs_sum)
    return fallback_total, max(512, fallback_total - b_overhead_est if fallback_total > int(b_overhead_est * 1.35) else fallback_total)


async def run_paired_ablation_experiment(
    *,
    experiment_id: str,
    cases: Sequence[PairedEdgeCaseInput],
    contract: StudyInputContract,
    output_dir: Path | str,
    modes: Sequence[ExperimentMode] = (
        "fixed_window",
        "equal_budget_window",
        "autonomous_no_verifier",
        "full_agent",
    ),
    gateway_client_factory: Callable[[ExperimentMode, str], Any] | None = None,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
    pre_frozen_uniform_explorer_cap_tokens: int | None = None,
    budget_match_tolerance_ratio: float = 0.15,
) -> PairedAblationReport:
    """Run controlled paired comparison across modes locking target, citing version, model, & policy.

    Executes `full_agent` (`D`) first whenever both `D` and `equal_budget_window` (`B`) are requested,
    locking Group `B`'s `static_equal_budget_tokens` to Group `D`'s measured Explorer input tokens on
    that exact edge.
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    scholar_names = [
        contract.disambiguation.primary_name,
        *contract.disambiguation.english_names,
    ]

    ordered_modes: list[ExperimentMode] = list(dict.fromkeys(modes))
    execution_order: list[ExperimentMode] = (
        ["full_agent", *[m for m in ordered_modes if m != "full_agent"]]
        if "full_agent" in ordered_modes
        else list(ordered_modes)
    )

    per_edge: dict[str, dict[str, PairedEdgeModeRecord]] = {
        c.edge.edge_id: {} for c in cases
    }
    d_explorer_target_by_edge: dict[str, tuple[int, int]] = {}
    eq_toks_by_edge: dict[str, int] = {}
    budget_comparisons: dict[str, PairedBudgetDeviationRecord] = {}
    matching_mode: Literal[
        "pre_frozen_uniform_cap",
        "post_hoc_matched_to_group_d_with_tolerance",
    ] = (
        "pre_frozen_uniform_cap"
        if (
            pre_frozen_uniform_explorer_cap_tokens is not None
            and pre_frozen_uniform_explorer_cap_tokens > 0
        )
        else "post_hoc_matched_to_group_d_with_tolerance"
    )

    for case in cases:
        eid = case.edge.edge_id
        d_store_for_cal: tuple[StudyStore, str] | None = None
        for mode in execution_order:
            mode_dir = out_root / f"group_{EXPERIMENT_MODE_SPECS[mode].group_code}_{mode}"
            mode_dir.mkdir(parents=True, exist_ok=True)
            safe_eid = re.sub(r"[^A-Za-z0-9_\-]+", "_", eid)
            store = StudyStore(mode_dir / f"{safe_eid}.sqlite3")
            run_sid = f"{experiment_id}:{mode}:{eid}"
            store.init_or_load_study(run_sid, contract)

            target_exp_toks: int | None = None
            eq_toks: int | None = None
            if mode == "equal_budget_window":
                if eid in d_explorer_target_by_edge:
                    target_exp_toks, eq_toks = d_explorer_target_by_edge[eid]
                elif pre_frozen_uniform_explorer_cap_tokens is not None:
                    target_exp_toks, eq_toks = _calibrate_group_b_context_budget(
                        store,
                        run_sid,
                        eid,
                        pre_frozen_explorer_cap_tokens=pre_frozen_uniform_explorer_cap_tokens,
                    )
                if eq_toks is not None:
                    eq_toks_by_edge[eid] = eq_toks
            mkw = resolve_experiment_mode_kwargs(
                mode, equal_budget_tokens=eq_toks
            )
            spec: ExperimentModeSpec = mkw["spec"]

            client_obj = (
                gateway_client_factory(mode, eid)
                if gateway_client_factory is not None
                else None
            )
            gw = OpenAICompatibleGateway(
                contract.model,
                store,
                client=client_obj,
                retry_backoff_seconds=0.0 if client_obj is not None else 1.0,
            )
            try:
                outcome = await investigate_edge(
                    study_id=run_sid,
                    edge=case.edge.model_copy(deep=True),
                    target_work=case.target_work,
                    citing_work=case.citing_work,
                    contributions=case.contributions,
                    target_evidences=case.target_evidences,
                    registered_docs=case.registered_docs,
                    registered_versions=case.registered_versions,
                    gateway=gw,
                    store=store,
                    honor_registry=honor_registry,
                    excluded_scholar_names=scholar_names,
                    soft_rounds=contract.budget.soft_exploration_rounds_per_edge,
                    hard_max_rounds=contract.budget.hard_max_rounds_per_edge,
                    short_doc_char_threshold=mkw["short_doc_char_threshold"],
                    max_anchor_previews_override=mkw["max_anchor_previews_override"],
                    static_equal_budget_tokens=mkw["static_equal_budget_tokens"],
                    allow_exploration_tools=mkw["allow_exploration_tools"],
                    enable_l3_semantic_checks=mkw["enable_l3_semantic_checks"],
                    enable_l4_verifier=mkw["enable_l4_verifier"],
                )
            finally:
                await gw.aclose()

            if mode == "full_agent":
                d_store_for_cal = (store, run_sid)
                d_explorer_target_by_edge[eid] = _calibrate_group_b_context_budget(
                    store,
                    run_sid,
                    eid,
                    pre_frozen_explorer_cap_tokens=pre_frozen_uniform_explorer_cap_tokens,
                )

            evs = store.list_events(run_sid)
            reqs = store.list_llm_requests(run_sid)
            exp_actions = [
                e.action
                for e in evs
                if e.source == "model"
                and not e.action.startswith("l4_falsification")
            ]
            non_terminal_tools = [
                a for a in exp_actions if a not in {"submit", "abstain", "submit_needs_evidence"}
            ]
            exp_reqs = [r for r in reqs if r.role == "explorer"]
            l4_reqs = [r for r in reqs if r.role == "l4_falsifier"]
            explorer_ptoks = sum(r.prompt_tokens for r in exp_reqs)
            explorer_ctoks = sum(r.completion_tokens for r in exp_reqs)
            l4_ptoks = sum(r.prompt_tokens for r in l4_reqs)
            l4_ctoks = sum(r.completion_tokens for r in l4_reqs)
            if explorer_ptoks == 0 and exp_reqs:
                explorer_ptoks = sum(
                    estimate_serialized_tokens(r.redacted_request.get("messages") or [])
                    for r in exp_reqs
                )
            short_doc_triggered = any(
                '"full_text_already_delivered":true'
                in json.dumps(r.redacted_request.get("messages") or [], separators=(",", ":"))
                for r in exp_reqs
            )
            if mode in {"fixed_window", "equal_budget_window"}:
                assert not short_doc_triggered, f"{mode} must never trigger full_short_document!"
                assert len(non_terminal_tools) == 0, f"{mode} must never execute exploration tools!"

            pub_claims = [
                {
                    "claim_id": c.claim_id,
                    "action": c.action,
                    "object": c.object,
                    "scope": c.scope,
                    "sentiment": c.sentiment,
                    "sentiment_target": c.sentiment_target,
                    "text": c.text,
                    "experiment_unverified": c.experiment_unverified,
                }
                for c in outcome.claims
                if c.status == "published"
            ]
            non_pub_claims = [
                {
                    "claim_id": c.claim_id,
                    "action": c.action,
                    "status": c.status,
                    "reason": c.reason,
                    "experiment_unverified": c.experiment_unverified,
                }
                for c in outcome.claims
                if c.status != "published"
            ]

            per_edge[eid][mode] = PairedEdgeModeRecord(
                edge_id=eid,
                mode=mode,
                group_code=spec.group_code,
                formal_report_eligible=spec.formal_report_eligible,
                changed_variables=list(spec.changed_variables_vs_full_agent),
                static_equal_budget_tokens_applied=(
                    target_exp_toks
                    if mode == "equal_budget_window" and target_exp_toks is not None
                    else mkw["static_equal_budget_tokens"]
                ),
                target_explorer_prompt_tokens=target_exp_toks,
                rounds_executed=outcome.rounds_executed,
                stop_reason=outcome.stop_reason,
                exploration_actions=exp_actions,
                exploration_tool_calls_count=len(non_terminal_tools),
                short_doc_full_delivery_triggered=short_doc_triggered,
                published_claims=pub_claims,
                non_published_claims=non_pub_claims,
                published_attributions_count=len(
                    outcome.publication.published_attribution_ids
                ),
                budget_used=store.get_budget_snapshot(run_sid),
                explorer_requests_count=len(exp_reqs),
                explorer_prompt_tokens=explorer_ptoks,
                explorer_completion_tokens=explorer_ctoks,
                l4_requests_count=len(l4_reqs),
                l4_prompt_tokens=l4_ptoks,
                l4_completion_tokens=l4_ctoks,
            )

        if "equal_budget_window" in per_edge[eid]:
            b_rec = per_edge[eid]["equal_budget_window"]
            d_rec = per_edge[eid].get("full_agent")
            tgt_tok = (
                b_rec.target_explorer_prompt_tokens
                or (d_rec.explorer_prompt_tokens if d_rec is not None else b_rec.explorer_prompt_tokens)
                or 1
            )
            cal_ctx_tok = eq_toks_by_edge.get(eid, tgt_tok)
            b_actual = b_rec.explorer_prompt_tokens
            abs_dev = abs(b_actual - tgt_tok)
            rel_dev = round((b_actual - tgt_tok) / max(1, tgt_tok), 4)
            within_tol = abs(rel_dev) <= budget_match_tolerance_ratio
            first_doc = next(iter(case.registered_docs.values()))
            if within_tol:
                dev_reason = "within_declared_tolerance"
            elif b_actual < tgt_tok and len(first_doc.sentences) <= 500:
                dev_reason = "natural_document_ceiling_below_target_without_filler_padding"
            else:
                dev_reason = "sentence_granularity_or_bpe_residual_exceeds_tolerance"
            budget_comparisons[eid] = PairedBudgetDeviationRecord(
                edge_id=eid,
                budget_matching_mode=matching_mode,
                declared_tolerance_ratio=budget_match_tolerance_ratio,
                target_explorer_prompt_tokens=tgt_tok,
                calibrated_context_payload_budget_tokens=cal_ctx_tok,
                actual_b_explorer_prompt_tokens=b_actual,
                actual_d_explorer_prompt_tokens=(d_rec.explorer_prompt_tokens if d_rec else None),
                abs_deviation_tokens=abs_dev,
                relative_deviation_ratio=rel_dev,
                within_declared_tolerance=within_tol,
                deviation_reason=dev_reason,
            )
            _ = d_store_for_cal

    aggregate: dict[str, dict[str, Any]] = {}
    for mode in ordered_modes:
        m_recs = [
            per_edge[c.edge.edge_id][mode]
            for c in cases
            if mode in per_edge[c.edge.edge_id]
        ]
        aggregate[mode] = {
            "group_code": EXPERIMENT_MODE_SPECS[mode].group_code,
            "formal_report_eligible": EXPERIMENT_MODE_SPECS[
                mode
            ].formal_report_eligible,
            "edges_evaluated": len(m_recs),
            "edges_with_published_claims": sum(
                1 for r in m_recs if r.published_claims
            ),
            "published_claims_total": sum(
                len(r.published_claims) for r in m_recs
            ),
            "rejected_or_abstained_claims_total": sum(
                len(r.non_published_claims) for r in m_recs
            ),
            "total_llm_requests": sum(
                r.budget_used.used_requests for r in m_recs
            ),
            "total_explorer_requests": sum(
                r.explorer_requests_count for r in m_recs
            ),
            "total_explorer_prompt_tokens": sum(
                r.explorer_prompt_tokens for r in m_recs
            ),
            "total_explorer_completion_tokens": sum(
                r.explorer_completion_tokens for r in m_recs
            ),
            "total_l4_requests": sum(
                r.l4_requests_count for r in m_recs
            ),
            "total_l4_prompt_tokens": sum(
                r.l4_prompt_tokens for r in m_recs
            ),
            "total_l4_completion_tokens": sum(
                r.l4_completion_tokens for r in m_recs
            ),
            "total_input_tokens": sum(
                r.budget_used.used_input_tokens for r in m_recs
            ),
            "total_output_tokens": sum(
                r.budget_used.used_output_tokens for r in m_recs
            ),
            "total_rounds_executed": sum(r.rounds_executed for r in m_recs),
        }

    exp_scope: Literal[
        "development_paired_case_experiment",
        "formal_paired_ablation_experiment",
    ] = (
        "development_paired_case_experiment"
        if len(cases) <= 5
        else "formal_paired_ablation_experiment"
    )

    report = PairedAblationReport(
        experiment_id=experiment_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        experiment_scope=exp_scope,
        model_name=contract.model.model_name,
        modes_compared=ordered_modes,
        edges_evaluated=[c.edge.edge_id for c in cases],
        locked_controls={
            "same_target_and_citing_sample": True,
            "same_frozen_document_versions": {
                c.edge.edge_id: sorted(c.registered_docs.keys()) for c in cases
            },
            "same_model": contract.model.model_name,
            "same_temperature": contract.model.temperature,
            "same_max_rounds_budget": contract.budget.hard_max_rounds_per_edge,
            "budget_matching_mode": matching_mode,
            "declared_budget_tolerance_ratio": budget_match_tolerance_ratio,
            "no_filler_padding_policy": True,
            "group_a_full_short_doc_disabled": True,
            "group_b_exploration_tools_disabled": True,
            "group_d_forced_tools_disabled": True,
            "unverified_group_c_isolated_from_formal_reports": True,
        },
        per_edge_budget_comparison=budget_comparisons,
        per_edge_results=per_edge,
        aggregate_by_mode=aggregate,
    )
    (out_root / "paired_ablation_report.json").write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return report


# ---------------------------------------------------------------------------
# 2. Harness Constraint Strength Experiment
# ---------------------------------------------------------------------------


async def run_harness_constraint_experiment(
    *,
    experiment_id: str,
    case: PairedEdgeCaseInput,
    contract: StudyInputContract,
    output_dir: Path | str,
    gateway_client_factory: Callable[[HarnessConstraintTier], Any] | None = None,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
) -> dict[str, Any]:
    """Compare `minimal_safety_only`, `l2_l3_deterministic_only`, and `full_l1_to_l5_harness` on one case."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    tiers: list[tuple[HarnessConstraintTier, bool, bool]] = [
        ("minimal_safety_only", False, False),
        ("l2_l3_deterministic_only", True, False),
        ("full_l1_to_l5_harness", True, True),
    ]
    results: dict[str, Any] = {}
    scholar_names = [
        contract.disambiguation.primary_name,
        *contract.disambiguation.english_names,
    ]
    for tier, l3_on, l4_on in tiers:
        store = StudyStore(out_root / f"harness_{tier}.sqlite3")
        sid = f"{experiment_id}:{tier}"
        store.init_or_load_study(sid, contract)
        client_obj = (
            gateway_client_factory(tier)
            if gateway_client_factory is not None
            else None
        )
        gw = OpenAICompatibleGateway(
            contract.model,
            store,
            client=client_obj,
            retry_backoff_seconds=0.0 if client_obj is not None else 1.0,
        )
        try:
            out = await investigate_edge(
                study_id=sid,
                edge=case.edge.model_copy(deep=True),
                target_work=case.target_work,
                citing_work=case.citing_work,
                contributions=case.contributions,
                target_evidences=case.target_evidences,
                registered_docs=case.registered_docs,
                registered_versions=case.registered_versions,
                gateway=gw,
                store=store,
                honor_registry=honor_registry,
                excluded_scholar_names=scholar_names,
                enable_l3_semantic_checks=l3_on,
                enable_l4_verifier=l4_on,
            )
        finally:
            await gw.aclose()
        results[tier] = {
            "enable_l3_semantic_checks": l3_on,
            "enable_l4_verifier": l4_on,
            "formal_report_eligible": (l3_on and l4_on),
            "published_claim_ids": list(out.publication.published_claim_ids),
            "claims": [
                {
                    "claim_id": c.claim_id,
                    "action": c.action,
                    "status": c.status,
                    "reason": c.reason,
                    "experiment_unverified": c.experiment_unverified,
                }
                for c in out.claims
            ],
            "budget_used": store.get_budget_snapshot(sid).model_dump(mode="json"),
        }
    summary = {
        "experiment_id": experiment_id,
        "edge_id": case.edge.edge_id,
        "tiers": results,
    }
    (out_root / "harness_constraint_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


# ---------------------------------------------------------------------------
# 2b. Fixed-Candidate Verifier Independent Value Experiment (`F7.3`)
# ---------------------------------------------------------------------------

VerifierConditionName = Literal[
    "A_minimal_authenticity_only",
    "B_full_verifier_no_followup",
    "C_full_verifier_with_directed_followup",
]


class VerifierConditionOutcome(StrictModel):
    condition: VerifierConditionName
    frozen_raw_candidates_count: int
    published_claims_count: int
    rejected_candidates_count: int
    abstained_candidates_count: int
    scope_restricted_count: int
    followup_recovered_count: int
    followup_explorer_requests_added: int = 0
    followup_explorer_prompt_tokens_added: int = 0
    followup_explorer_completion_tokens_added: int = 0
    l4_requests_used: int = 0
    l4_prompt_tokens_used: int = 0
    l4_completion_tokens_used: int = 0
    published_claims: list[dict[str, Any]] = Field(default_factory=list)
    non_published_claims: list[dict[str, Any]] = Field(default_factory=list)
    gold_comparison: dict[str, Any] = Field(default_factory=dict)


class FixedCandidateVerifierAblationReport(StrictModel):
    experiment_id: str
    created_at: str
    edge_id: str
    version_id: str
    frozen_candidates_sha256: str
    frozen_raw_candidates_count: int
    human_gold_provided: bool
    note: str = (
        "All three Verifier conditions start from the identical frozen raw CandidateClaimProposal batch "
        "and frozen visible/observed material state, eliminating Explorer sampling and trajectory variance. "
        "When independent human gold is absent, L4 verdicts are NOT treated as ground-truth accuracy labels."
    )
    conditions: dict[VerifierConditionName, VerifierConditionOutcome]


async def run_fixed_candidate_verifier_ablation(
    *,
    experiment_id: str,
    case: PairedEdgeCaseInput,
    frozen_proposals: Sequence[CandidateClaimProposal],
    contract: StudyInputContract,
    output_dir: Path | str,
    frozen_visible_material_ids: Sequence[str] | None = None,
    frozen_observed_material_ids: Sequence[str] | None = None,
    adjudicated_gold_actions: Sequence[str] | None = None,
    gateway_client_factory: Callable[[VerifierConditionName], Any] | None = None,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
) -> FixedCandidateVerifierAblationReport:
    """Evaluate Verifier value across Conditions A, B, and C from an IDENTICAL frozen candidate starting point (F7.3)."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    scholar_names = [
        contract.disambiguation.primary_name,
        *contract.disambiguation.english_names,
    ]
    active_vid, active_doc = next(iter(case.registered_docs.items()))
    default_vis = (
        set(frozen_visible_material_ids)
        if frozen_visible_material_ids is not None
        else ({s.sentence_id for s in active_doc.sentences} | {c.caption_id for c in active_doc.captions} | {r.entry_id for r in active_doc.references})
    )
    default_obs = (
        set(frozen_observed_material_ids)
        if frozen_observed_material_ids is not None
        else set(default_vis)
    )

    frozen_dump = [p.model_dump(mode="json") for p in frozen_proposals]
    frozen_sha = hashlib.sha256(
        json.dumps(frozen_dump, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()

    conditions_spec: list[tuple[VerifierConditionName, bool, bool, bool]] = [
        ("A_minimal_authenticity_only", False, False, False),
        ("B_full_verifier_no_followup", True, True, False),
        ("C_full_verifier_with_directed_followup", True, True, True),
    ]
    cond_results: dict[VerifierConditionName, VerifierConditionOutcome] = {}

    for cond_name, l3_on, l4_on, allow_fu in conditions_spec:
        store = StudyStore(out_root / f"fixed_cand_{cond_name}.sqlite3")
        sid = f"{experiment_id}:{cond_name}"
        store.init_or_load_study(sid, contract)
        client_obj = (
            gateway_client_factory(cond_name)
            if gateway_client_factory is not None
            else None
        )
        gw = OpenAICompatibleGateway(
            contract.model,
            store,
            client=client_obj,
            retry_backoff_seconds=0.0 if client_obj is not None else 1.0,
        )
        try:
            state, task, target_aliases, target_generic_mechs, early_out = prepare_edge(
                study_id=sid,
                edge=case.edge.model_copy(deep=True),
                target_work=case.target_work,
                citing_work=case.citing_work,
                contributions=case.contributions,
                target_evidences=case.target_evidences,
                registered_docs=case.registered_docs,
                registered_versions=case.registered_versions,
                store=store,
                soft_rounds=contract.budget.soft_exploration_rounds_per_edge,
                hard_max_rounds=contract.budget.hard_max_rounds_per_edge,
            )
            assert early_out is None
            ledger = state.get_active_ledger()
            assert ledger is not None
            ledger.record_delivered(sorted(default_obs))
            ledger.visible_material_ids = sorted(default_vis)
            state.findings.read_sentence_ids = sorted(
                mid for mid in default_obs if mid in active_doc.sentence_map()
            )
            binding = state.findings.binding
            assert binding is not None

            # Adjudicate the IDENTICAL frozen proposal batch
            props_copy = [p.model_copy(deep=True) for p in frozen_proposals]
            batch_adj = adjudicate_submitted_proposals(
                props_copy,
                doc=active_doc,
                binding=binding,
                delivered_sentence_ids=set(default_vis),
                read_sentence_ids=set(default_obs),
                target_aliases=target_aliases,
                can_request_followup=allow_fu,
                round_index=1,
                id_prefix="frozen_cand",
                enable_l3_semantic_checks=l3_on,
            )
            pre_fu_approved_count = len(batch_adj.ready_for_l4)
            state.banked_approved_by_version[active_vid] = list(batch_adj.ready_for_l4)
            state.terminal_failed_by_version[active_vid] = list(batch_adj.terminal_failed)

            if allow_fu and batch_adj.needs_evidence:
                state.pending_needs_evidence_by_version[active_vid] = list(batch_adj.needs_evidence)
                state.findings.open_gaps = [
                    ne.gap_message or f"{ne.proposal_id}: NEEDS_EVIDENCE"
                    for ne in batch_adj.needs_evidence
                ]
                state.findings.latest_action_result = {
                    "action": "submit_verification_feedback",
                    "verdict": "NEEDS_EVIDENCE",
                    "missing_or_ambiguous_facts": list(state.findings.open_gaps),
                }
                state.phase = "EXPLORE"
                await explore_edge(
                    state=state,
                    task=task,
                    target_work=case.target_work,
                    citing_work=case.citing_work,
                    target_aliases=target_aliases,
                    registered_docs=case.registered_docs,
                    registered_versions=case.registered_versions,
                    gateway=gw,
                    store=store,
                    allow_exploration_tools=True,
                    enable_directed_gap_followup=True,
                    enable_l3_semantic_checks=l3_on,
                )
            else:
                state.terminal_failed_by_version[active_vid].extend(batch_adj.needs_evidence)
                state.phase = "VERIFY"

            if state.phase == "VERIFY":
                await verify_proposals(
                    state=state,
                    task=task,
                    target_evidences=case.target_evidences,
                    target_aliases=target_aliases,
                    target_generic_mechs=target_generic_mechs,
                    registered_docs=case.registered_docs,
                    gateway=gw,
                    store=store,
                    enable_l4_verifier=l4_on,
                    enable_directed_gap_followup=allow_fu,
                    allow_exploration_tools=allow_fu,
                )
                if state.phase == "EXPLORE" and allow_fu:
                    await explore_edge(
                        state=state,
                        task=task,
                        target_work=case.target_work,
                        citing_work=case.citing_work,
                        target_aliases=target_aliases,
                        registered_docs=case.registered_docs,
                        registered_versions=case.registered_versions,
                        gateway=gw,
                        store=store,
                        allow_exploration_tools=True,
                        enable_directed_gap_followup=False,
                        enable_l3_semantic_checks=l3_on,
                    )
                    if state.phase == "VERIFY":
                        await verify_proposals(
                            state=state,
                            task=task,
                            target_evidences=case.target_evidences,
                            target_aliases=target_aliases,
                            target_generic_mechs=target_generic_mechs,
                            registered_docs=case.registered_docs,
                            gateway=gw,
                            store=store,
                            enable_l4_verifier=l4_on,
                            enable_directed_gap_followup=False,
                            allow_exploration_tools=False,
                        )

            if not l3_on or not l4_on:
                for c_obj in state.candidate_claims:
                    c_obj.experiment_unverified = True

            outcome = finalize_edge(
                state=state,
                target_work=case.target_work,
                citing_work=case.citing_work,
                registered_docs=case.registered_docs,
                registered_versions=case.registered_versions,
                store=store,
                honor_registry=honor_registry,
                excluded_scholar_names=scholar_names,
                enable_l4_verifier=l4_on,
            )
        finally:
            await gw.aclose()

        reqs = store.list_llm_requests(sid)
        exp_reqs = [r for r in reqs if r.role == "explorer"]
        l4_reqs = [r for r in reqs if r.role == "l4_falsifier"]

        pub_list = [c for c in outcome.claims if c.status == "published"]
        rej_list = [c for c in outcome.claims if c.status == "rejected"]
        abs_list = [c for c in outcome.claims if c.status == "abstained"]
        restricted_cnt = sum(
            1
            for c in pub_list
            if any(r.verdict == "RESTRICT_SCOPE" for r in c.review)
        )
        recovered_cnt = (
            max(0, len(pub_list) - pre_fu_approved_count) if allow_fu else 0
        )

        if adjudicated_gold_actions is not None:
            gold_multiset = list(adjudicated_gold_actions)
            raw_err = 0
            temp_g = list(gold_multiset)
            for p_raw in frozen_proposals:
                if p_raw.action in temp_g:
                    temp_g.remove(p_raw.action)
                else:
                    raw_err += 1
            temp_g2 = list(gold_multiset)
            tp_pub = 0
            residual_err = 0
            for cp in pub_list:
                if cp.action in temp_g2:
                    temp_g2.remove(cp.action)
                    tp_pub += 1
                else:
                    residual_err += 1
            raw_valid = len(frozen_proposals) - raw_err
            gold_cmp: dict[str, Any] = {
                "status": "evaluated_against_independent_gold",
                "raw_erroneous_candidates": raw_err,
                "correctly_rejected_errors": max(0, raw_err - residual_err),
                "falsely_rejected_valid_candidates": max(0, raw_valid - tp_pub),
                "valid_findings_recovered_by_followup": (
                    recovered_cnt if (allow_fu and tp_pub > 0) else 0
                ),
                "conclusions_validated_via_scope_restriction": restricted_cnt,
                "residual_erroneous_publications": residual_err,
            }
        else:
            gold_cmp = {
                "status": "awaiting_independent_human_gold",
                "note": "L4 verdicts are not substituted for human ground truth.",
            }

        cond_results[cond_name] = VerifierConditionOutcome(
            condition=cond_name,
            frozen_raw_candidates_count=len(frozen_proposals),
            published_claims_count=len(pub_list),
            rejected_candidates_count=len(rej_list),
            abstained_candidates_count=len(abs_list),
            scope_restricted_count=restricted_cnt,
            followup_recovered_count=recovered_cnt,
            followup_explorer_requests_added=len(exp_reqs),
            followup_explorer_prompt_tokens_added=sum(r.prompt_tokens for r in exp_reqs),
            followup_explorer_completion_tokens_added=sum(r.completion_tokens for r in exp_reqs),
            l4_requests_used=len(l4_reqs),
            l4_prompt_tokens_used=sum(r.prompt_tokens for r in l4_reqs),
            l4_completion_tokens_used=sum(r.completion_tokens for r in l4_reqs),
            published_claims=[
                {
                    "claim_id": c.claim_id,
                    "action": c.action,
                    "scope": c.scope,
                    "sentiment": c.sentiment,
                    "text": c.text,
                    "experiment_unverified": c.experiment_unverified,
                }
                for c in pub_list
            ],
            non_published_claims=[
                {
                    "claim_id": c.claim_id,
                    "action": c.action,
                    "status": c.status,
                    "reason": c.reason,
                }
                for c in [*rej_list, *abs_list]
            ],
            gold_comparison=gold_cmp,
        )

    rep = FixedCandidateVerifierAblationReport(
        experiment_id=experiment_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        edge_id=case.edge.edge_id,
        version_id=active_vid,
        frozen_candidates_sha256=frozen_sha,
        frozen_raw_candidates_count=len(frozen_proposals),
        human_gold_provided=(adjudicated_gold_actions is not None),
        conditions=cond_results,
    )
    (out_root / "fixed_candidate_verifier_ablation.json").write_text(
        json.dumps(rep.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return rep


# ---------------------------------------------------------------------------
# 3. Deterministic Evidence Retraction Experiment (Zero LLM Calls)
# ---------------------------------------------------------------------------


class RetractionTransitionRecord(StrictModel):
    removed_evidence_id: str
    removed_display_id: str | None = None
    removed_kind: str
    retraction_effect: Literal["withdrew_published_outputs", "non_withdrawn"] = "non_withdrawn"
    non_withdrawal_reason: Literal[
        "not_applicable_withdrawn",
        "alternative_dnf_support_set_available",
        "limiting_or_auxiliary_material_not_in_support_set",
        "unreferenced_or_non_published_claim_material",
    ] = "unreferenced_or_non_published_claim_material"
    withdrawn_claim_ids: list[str] = Field(default_factory=list)
    withdrawn_attribution_ids: list[str] = Field(default_factory=list)
    withdrawn_report_item_ids: list[str] = Field(default_factory=list)
    published_claims_before: int
    published_claims_after: int
    published_attributions_before: int
    published_attributions_after: int
    substantive_usage_or_reuse_works_before: int
    substantive_usage_or_reuse_works_after: int
    verified_notable_coauthor_edges_before: int
    verified_notable_coauthor_edges_after: int


class DeterministicRetractionReport(StrictModel):
    study_id: str
    snapshot_id: str
    total_evidences_tested: int
    interpretation_note: str = (
        "Deterministic L5 evidence retraction verifies DNF dependency propagation and audit integrity; "
        "claim reduction upon retraction is NOT a measure of semantic accuracy."
    )
    non_withdrawal_breakdown: dict[str, int] = Field(default_factory=dict)
    transitions: list[RetractionTransitionRecord]


def run_deterministic_retraction_experiment(
    snapshot_dir: Path | str,
    *,
    evidence_ids_to_test: Sequence[str] | None = None,
    output_path: Path | str | None = None,
) -> DeterministicRetractionReport:
    """Systematically retract individual evidence items from a frozen snapshot and verify DNF/metric transitions."""
    sdir = Path(snapshot_dir)
    ev_bundle = EvidenceBundleExport.model_validate_json(
        (sdir / "evidence.json").read_text(encoding="utf-8")
    )
    sel_json = json.loads((sdir / "selection.json").read_text(encoding="utf-8"))
    sel_plan = RepresentativeSelectionPlan.model_validate(
        sel_json["selection_plan"]
    )
    events_json = json.loads((sdir / "events.json").read_text(encoding="utf-8"))
    events = [
        AgentEvent.model_validate(e) for e in (events_json.get("events") or [])
    ]

    pol = PublicationPolicy(require_l4_for_strong_claims=True)
    base_pub = evaluate(
        ev_bundle.claims,
        ev_bundle.evidence,
        pol,
        attributions=ev_bundle.attributions,
        report_items=ev_bundle.report_items,
        edges=ev_bundle.edges,
        versions=ev_bundle.versions,
    )
    base_ft = build_study_fact_table(
        study_id=ev_bundle.study_id,
        snapshot_id=ev_bundle.snapshot_id,
        selected_target_ids=sel_plan.selected_work_ids,
        works=ev_bundle.works,
        versions=ev_bundle.versions,
        edges=ev_bundle.edges,
        evidences=ev_bundle.evidence,
        publication=base_pub,
        events=events,
    )

    ev_by_id = {e.evidence_id: e for e in ev_bundle.evidence}
    ev_by_disp = {
        (e.display_id or "").strip("[]"): e.evidence_id
        for e in ev_bundle.evidence
        if e.display_id
    }

    target_eids: list[str] = []
    if evidence_ids_to_test:
        for raw_id in evidence_ids_to_test:
            cleaned = raw_id.strip("[]")
            if raw_id in ev_by_id:
                target_eids.append(raw_id)
            elif cleaned in ev_by_disp:
                target_eids.append(ev_by_disp[cleaned])
    else:
        target_eids = [e.evidence_id for e in ev_bundle.evidence]

    base_claims_set = set(base_pub.published_claim_ids)
    base_attrs_set = set(base_pub.published_attribution_ids)
    base_items_set = set(base_pub.published_report_item_ids)

    pub_claims_by_id = {
        c.claim_id: c for c in base_pub.claims if c.status == "published"
    }
    pub_attrs_by_id = {
        a.attribution_id: a for a in base_pub.attributions if a.status == "published"
    }
    limiting_eids_on_pub_claims = {
        leid for c in pub_claims_by_id.values() for leid in c.limiting_evidence_ids
    }

    non_withdrawn_counts: dict[str, int] = {}
    transitions: list[RetractionTransitionRecord] = []
    for eid in target_eids:
        ev_obj = ev_by_id[eid]
        ret_pub = evaluate(
            ev_bundle.claims,
            ev_bundle.evidence,
            pol,
            attributions=ev_bundle.attributions,
            report_items=ev_bundle.report_items,
            edges=ev_bundle.edges,
            versions=ev_bundle.versions,
            removed_evidence_ids=[eid],
        )
        ret_ft = build_study_fact_table(
            study_id=ev_bundle.study_id,
            snapshot_id=ev_bundle.snapshot_id,
            selected_target_ids=sel_plan.selected_work_ids,
            works=ev_bundle.works,
            versions=ev_bundle.versions,
            edges=ev_bundle.edges,
            evidences=[e for e in ev_bundle.evidence if e.evidence_id != eid],
            publication=ret_pub,
            events=events,
        )
        w_claims = sorted(base_claims_set - set(ret_pub.published_claim_ids))
        w_attrs = sorted(base_attrs_set - set(ret_pub.published_attribution_ids))
        w_items = sorted(base_items_set - set(ret_pub.published_report_item_ids))
        if w_claims or w_attrs or w_items:
            eff_kind: Literal["withdrew_published_outputs", "non_withdrawn"] = "withdrew_published_outputs"
            nw_reason: Literal[
                "not_applicable_withdrawn",
                "alternative_dnf_support_set_available",
                "limiting_or_auxiliary_material_not_in_support_set",
                "unreferenced_or_non_published_claim_material",
            ] = "not_applicable_withdrawn"
        else:
            eff_kind = "non_withdrawn"
            in_any_pub_support = any(
                any(eid in grp for grp in c.support_sets)
                for c in pub_claims_by_id.values()
            ) or any(
                any(eid in grp for grp in a.support_sets)
                for a in pub_attrs_by_id.values()
            )
            if in_any_pub_support:
                nw_reason = "alternative_dnf_support_set_available"
            elif eid in limiting_eids_on_pub_claims:
                nw_reason = "limiting_or_auxiliary_material_not_in_support_set"
            else:
                nw_reason = "unreferenced_or_non_published_claim_material"
            non_withdrawn_counts[nw_reason] = non_withdrawn_counts.get(nw_reason, 0) + 1

        transitions.append(
            RetractionTransitionRecord(
                removed_evidence_id=eid,
                removed_display_id=ev_obj.display_id,
                removed_kind=ev_obj.kind,
                retraction_effect=eff_kind,
                non_withdrawal_reason=nw_reason,
                withdrawn_claim_ids=w_claims,
                withdrawn_attribution_ids=w_attrs,
                withdrawn_report_item_ids=w_items,
                published_claims_before=len(base_pub.published_claim_ids),
                published_claims_after=len(ret_pub.published_claim_ids),
                published_attributions_before=len(
                    base_pub.published_attribution_ids
                ),
                published_attributions_after=len(
                    ret_pub.published_attribution_ids
                ),
                substantive_usage_or_reuse_works_before=(
                    base_ft.global_stratified.substantive_usage_or_reuse_works
                ),
                substantive_usage_or_reuse_works_after=(
                    ret_ft.global_stratified.substantive_usage_or_reuse_works
                ),
                verified_notable_coauthor_edges_before=(
                    base_ft.global_stratified.verified_notable_coauthor_edges
                ),
                verified_notable_coauthor_edges_after=(
                    ret_ft.global_stratified.verified_notable_coauthor_edges
                ),
            )
        )

    rep = DeterministicRetractionReport(
        study_id=ev_bundle.study_id,
        snapshot_id=ev_bundle.snapshot_id,
        total_evidences_tested=len(transitions),
        non_withdrawal_breakdown=non_withdrawn_counts,
        transitions=transitions,
    )
    if output_path is not None:
        p_out = Path(output_path)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(
            json.dumps(rep.model_dump(mode="json"), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
    return rep


# ---------------------------------------------------------------------------
# 4. Raw-Material Masking Experiment (`E03` — Re-Index & Re-Inference, Zero Cache Leak)
# ---------------------------------------------------------------------------


class RawMaterialMaskingSpec(StrictModel):
    mask_label: str
    masked_phrases: list[str] = Field(default_factory=list)
    masked_pages: list[int] = Field(default_factory=list)
    mask_references: bool = False
    mask_page1_byline: bool = False
    mask_honors: bool = False
    mask_version_dates: bool = False
    mask_visual_regions: bool = False
    replacement_placeholder: str = "[MASKED_CLUE]"


class RawMaterialMaskingReport(StrictModel):
    experiment_id: str
    edge_id: str
    mask_label: str
    note: str = (
        "Raw-material masking strips target clues directly from normalized page text, rebuilds a fresh "
        "ParsedDocumentIndex (clearing derived sentence/reference/anchor indices), and re-runs inference "
        "in a clean SQLite store — distinct from fixed-claim deterministic L5 evidence retraction."
    )
    unmasked_published_claims: list[dict[str, Any]]
    masked_published_claims: list[dict[str, Any]]
    unmasked_attributions_count: int
    masked_attributions_count: int
    unmasked_actions: list[str]
    masked_actions: list[str]
    unmasked_text_sha256: str
    masked_text_sha256: str


def build_masked_document_index(
    doc: ParsedDocumentIndex,
    mask: RawMaterialMaskingSpec,
) -> ParsedDocumentIndex:
    """Strip clue phrases/pages from raw pages and rebuild a fresh `ParsedDocumentIndex` from scratch."""
    masked_raw_pages: list[str] = []
    ref_pages = {r.page for r in doc.references} if mask.mask_references else set()
    for p in doc.pages:
        txt = p.normalized_page_text
        if p.page_num in set(mask.masked_pages):
            txt = f"Page {p.page_num} content masked for raw-material masking experiment ({mask.mask_label})."
        elif mask.mask_references and p.page_num in ref_pages:
            for r in doc.references:
                if r.page == p.page_num and r.text:
                    txt = txt.replace(r.text, mask.replacement_placeholder)
        else:
            if mask.mask_page1_byline and p.page_num == 1:
                lines = txt.splitlines()
                if len(lines) >= 2:
                    lines[1] = mask.replacement_placeholder
                    txt = "\n".join(lines)
            for phrase in mask.masked_phrases:
                if phrase:
                    pat = re.compile(re.escape(phrase), re.IGNORECASE)
                    txt = pat.sub(mask.replacement_placeholder, txt)
        masked_raw_pages.append(txt)

    masked_content_sha = hashlib.sha256(
        "\n\f\n".join(masked_raw_pages).encode("utf-8")
    ).hexdigest()
    return index_raw_pages(
        masked_raw_pages,
        version_id=f"{doc.version_id}:masked_{mask.mask_label}",
        work_id=doc.work_id,
        content_sha256=masked_content_sha,
        source_url=doc.source_url,
        excluded_markers=doc.excluded_markers,
    )


async def run_raw_material_masking_experiment(
    *,
    experiment_id: str,
    case: PairedEdgeCaseInput,
    mask: RawMaterialMaskingSpec,
    contract: StudyInputContract,
    output_dir: Path | str,
    unmasked_gateway_client: Any | None = None,
    masked_gateway_client: Any | None = None,
    honor_registry: HonorAuditRegistry = DEFAULT_HONOR_REGISTRY,
) -> RawMaterialMaskingReport:
    """Run unmasked vs raw-material-masked re-indexing and re-inference in isolated SQLite stores (`E03`)."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    scholar_names = [
        contract.disambiguation.primary_name,
        *contract.disambiguation.english_names,
    ]
    orig_vid, orig_doc = next(iter(case.registered_docs.items()))
    orig_ver = case.registered_versions[orig_vid]

    # 1. Unmasked run in isolated store
    store_unmasked = StudyStore(out_root / "unmasked.sqlite3")
    sid_unmasked = f"{experiment_id}:unmasked"
    store_unmasked.init_or_load_study(sid_unmasked, contract)
    gw_u = OpenAICompatibleGateway(
        contract.model,
        store_unmasked,
        client=unmasked_gateway_client,
        retry_backoff_seconds=0.0 if unmasked_gateway_client is not None else 1.0,
    )
    try:
        out_u = await investigate_edge(
            study_id=sid_unmasked,
            edge=case.edge.model_copy(deep=True),
            target_work=case.target_work,
            citing_work=case.citing_work,
            contributions=case.contributions,
            target_evidences=case.target_evidences,
            registered_docs=case.registered_docs,
            registered_versions=case.registered_versions,
            gateway=gw_u,
            store=store_unmasked,
            honor_registry=honor_registry,
            excluded_scholar_names=scholar_names,
        )
    finally:
        await gw_u.aclose()

    # 2. Rebuild masked document & isolated version (clearing all derived indices & cached requests!)
    masked_doc = build_masked_document_index(orig_doc, mask)
    masked_vid = masked_doc.version_id
    ver_updates: dict[str, Any] = {
        "version_id": masked_vid,
        "snapshot_ref": f"masked_snap:{masked_vid}",
    }
    if mask.mask_version_dates:
        ver_updates["date_range"] = DateRange(date_basis="unknown")
    masked_ver = orig_ver.model_copy(update=ver_updates)
    masked_citing_work = (
        case.citing_work.model_copy(update={"year": None, "authors": [] if mask.mask_page1_byline else case.citing_work.authors})
        if (mask.mask_version_dates or mask.mask_page1_byline)
        else case.citing_work
    )
    masked_edge = case.edge.model_copy(
        deep=True,
        update={
            "version_ids": [masked_vid],
            "chronology": "undetermined" if mask.mask_version_dates else case.edge.chronology,
        },
    )
    eff_masked_honors = HonorAuditRegistry() if mask.mask_honors else honor_registry

    store_masked = StudyStore(out_root / "masked.sqlite3")
    sid_masked = f"{experiment_id}:masked:{mask.mask_label}"
    store_masked.init_or_load_study(sid_masked, contract)
    gw_m = OpenAICompatibleGateway(
        contract.model,
        store_masked,
        client=masked_gateway_client,
        retry_backoff_seconds=0.0 if masked_gateway_client is not None else 1.0,
    )
    try:
        out_m = await investigate_edge(
            study_id=sid_masked,
            edge=masked_edge,
            target_work=case.target_work,
            citing_work=masked_citing_work,
            contributions=case.contributions,
            target_evidences=case.target_evidences,
            registered_docs={masked_vid: masked_doc},
            registered_versions={masked_vid: masked_ver},
            gateway=gw_m,
            store=store_masked,
            honor_registry=eff_masked_honors,
            excluded_scholar_names=scholar_names,
            enable_level_c_visual=(not mask.mask_visual_regions),
        )
    finally:
        await gw_m.aclose()

    rep = RawMaterialMaskingReport(
        experiment_id=experiment_id,
        edge_id=case.edge.edge_id,
        mask_label=mask.mask_label,
        unmasked_published_claims=[
            {"claim_id": c.claim_id, "action": c.action, "text": c.text}
            for c in out_u.claims
            if c.status == "published"
        ],
        masked_published_claims=[
            {"claim_id": c.claim_id, "action": c.action, "text": c.text}
            for c in out_m.claims
            if c.status == "published"
        ],
        unmasked_attributions_count=len(
            out_u.publication.published_attribution_ids
        ),
        masked_attributions_count=len(
            out_m.publication.published_attribution_ids
        ),
        unmasked_actions=[
            e.action
            for e in store_unmasked.list_events(sid_unmasked)
            if e.source == "model"
        ],
        masked_actions=[
            e.action
            for e in store_masked.list_events(sid_masked)
            if e.source == "model"
        ],
        unmasked_text_sha256=orig_doc.text_sha256,
        masked_text_sha256=masked_doc.text_sha256,
    )
    (out_root / f"raw_material_masking_{mask.mask_label}.json").write_text(
        json.dumps(rep.model_dump(mode="json"), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return rep


# ---------------------------------------------------------------------------
# 5. Snapshot Case Loader & Layer C Blind-Evaluation Handoff Exporter
# ---------------------------------------------------------------------------


def load_paired_cases_from_snapshot(
    snapshot_dir: Path | str,
    *,
    cache_dir: Path | str = CACHE,
    edge_ids: Sequence[str] | None = None,
    max_cases: int | None = None,
) -> list[PairedEdgeCaseInput]:
    """Reconstruct frozen `PairedEdgeCaseInput` objects from an archived snapshot & local PDF cache."""
    sdir = Path(snapshot_dir)
    ev_bundle = EvidenceBundleExport.model_validate_json(
        (sdir / "evidence.json").read_text(encoding="utf-8")
    )
    sel_json = json.loads((sdir / "selection.json").read_text(encoding="utf-8"))
    contribs_all = [
        Contribution.model_validate(c)
        for c in (sel_json.get("contributions") or [])
    ]
    contribs_by_tid: dict[str, list[Contribution]] = {}
    for c in contribs_all:
        contribs_by_tid.setdefault(c.work_id, []).append(c)

    works_map = {w.work_id: w for w in ev_bundle.works}
    versions_map = {v.version_id: v for v in ev_bundle.versions}
    sha_idx = index_pdf_cache_by_sha256(cache_dir)

    # Map `(work_id, version_id)` -> `content_sha256` from archived evidences
    sha_by_ver: dict[str, str] = {}
    target_evs_by_tid: dict[str, list[Evidence]] = {}
    for ev in ev_bundle.evidence:
        if ev.kind in {"work_contribution", "date"} and ev.work_id in contribs_by_tid:
            target_evs_by_tid.setdefault(ev.work_id, []).append(ev)
        if ev.version_id and ev.content_sha256:
            sha_by_ver.setdefault(ev.version_id, ev.content_sha256)

    wanted_eids = set(edge_ids) if edge_ids else None
    cases: list[PairedEdgeCaseInput] = []

    for edge in ev_bundle.edges:
        if wanted_eids is not None and edge.edge_id not in wanted_eids:
            continue
        if edge.access != "ok" or not edge.version_ids:
            continue
        reg_docs: dict[str, ParsedDocumentIndex] = {}
        reg_vers: dict[str, WorkVersion] = {}
        for vid in edge.version_ids:
            c_sha = sha_by_ver.get(vid)
            if not c_sha or c_sha not in sha_idx:
                continue
            v_obj = versions_map.get(
                vid, WorkVersion(version_id=vid, work_id=edge.citing_work_id)
            )
            reg_docs[vid] = parse_pdf_full_document(
                sha_idx[c_sha],
                expected_content_sha256=c_sha,
                version_id=vid,
                work_id=edge.citing_work_id,
                source_url=v_obj.source_url,
            )
            reg_vers[vid] = v_obj

        if not reg_docs:
            continue
        cases.append(
            PairedEdgeCaseInput(
                edge=edge,
                target_work=works_map[edge.target_work_id],
                citing_work=works_map[edge.citing_work_id],
                contributions=contribs_by_tid.get(edge.target_work_id, []),
                target_evidences=target_evs_by_tid.get(edge.target_work_id, []),
                registered_docs=reg_docs,
                registered_versions=reg_vers,
            )
        )
        if max_cases is not None and len(cases) >= max_cases:
            break
    return cases


class CEvaluationHandoffSummary(StrictModel):
    study_id: str
    snapshot_id: str
    output_dir: str
    random_seed: int
    total_edges: int
    dev_isolated_edges_count: int
    blind_eligible_readable_edges_count: int
    coverage_loss_unreadable_edges_count: int
    human_labels_populated: Literal[False] = False
    exported_files: list[str]


def export_c_evaluation_bundle(
    snapshot_dir: Path | str,
    *,
    output_dir: Path | str,
    dev_isolation_manifest_path: Path | str = DEFAULT_DEV_ISOLATION_PATH,
    strict_exclude_historical_run: bool = False,
) -> CEvaluationHandoffSummary:
    """Export blind-test isolation list, structured predictions/locators/trajectories/costs, & blank Layer C sheets.

    Strictly enforces:
    - Citing-work-level dev/blind isolation across all versions (`check_blind_test_isolation`).
    - Unreadable/missing-fulltext edges are categorized as `coverage_loss_not_semantic_negative`.
    - Blank human annotation template (`human_labels_populated=False`) — NEVER fabricates human labels.
    """
    sdir = Path(snapshot_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inp_json = json.loads((sdir / "input.json").read_text(encoding="utf-8"))
    contract = StudyInputContract.model_validate(inp_json["contract"])
    sel_json = json.loads((sdir / "selection.json").read_text(encoding="utf-8"))
    ev_bundle = EvidenceBundleExport.model_validate_json(
        (sdir / "evidence.json").read_text(encoding="utf-8")
    )
    events_json = json.loads((sdir / "events.json").read_text(encoding="utf-8"))
    manifest_json = json.loads(
        (sdir / "manifest.json").read_text(encoding="utf-8")
    )

    works_map = {w.work_id: w for w in ev_bundle.works}
    ev_map = {e.evidence_id: e for e in ev_bundle.evidence}
    claims_by_edge: dict[str, list[Any]] = {}
    for c in ev_bundle.claims:
        claims_by_edge.setdefault(c.edge_id, []).append(c)
    attrs_by_edge: dict[str, list[Any]] = {}
    for a in ev_bundle.attributions:
        if a.edge_id:
            attrs_by_edge.setdefault(a.edge_id, []).append(a)
    events_by_edge: dict[str, list[dict[str, Any]]] = {}
    for raw_ev in events_json.get("events") or []:
        eid_ev = raw_ev.get("edge_id")
        if eid_ev:
            events_by_edge.setdefault(eid_ev, []).append(raw_ev)

    # Citing-work-level cross-version isolation check
    versions_by_work: dict[str, list[WorkVersion]] = {}
    for v_obj in ev_bundle.versions:
        versions_by_work.setdefault(v_obj.work_id, []).append(v_obj)

    dev_contaminated_citing_wids: dict[str, str] = {}
    for cid_check in sorted({e.citing_work_id for e in ev_bundle.edges}):
        cw = works_map.get(cid_check)
        cw_vers = versions_by_work.get(cid_check, [])
        idents = [
            *((cw.source_ids or {}).values() if cw else ()),
            *(v.version_id for v in cw_vers),
            *(v.source_url for v in cw_vers if v.source_url),
        ]
        eligible, excl_reason = check_blind_test_isolation(
            citing_work_id=cid_check,
            title=cw.title if cw else None,
            doi=(cw.source_ids or {}).get("doi") if cw else None,
            identifiers=idents,
            strict_exclude_historical_run=strict_exclude_historical_run,
            manifest_path=dev_isolation_manifest_path,
        )
        if not eligible:
            dev_contaminated_citing_wids[cid_check] = (
                excl_reason or "citing_work_id_in_dev_isolation_manifest"
            )
    for e in ev_bundle.edges:
        if e.dev_contact_disclosed or not e.blind_test_eligible:
            dev_contaminated_citing_wids.setdefault(
                e.citing_work_id,
                e.dev_contact_note or "edge_flagged_dev_contact_disclosed",
            )

    dev_isolated_edges: list[dict[str, Any]] = []
    blind_readable_edges: list[dict[str, Any]] = []
    coverage_loss_edges: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    blank_annotation_rows: list[dict[str, Any]] = []

    for edge in ev_bundle.edges:
        c_work = works_map.get(edge.citing_work_id)
        t_work = works_map.get(edge.target_work_id)
        is_dev = edge.citing_work_id in dev_contaminated_citing_wids
        is_readable = edge.access == "ok" and len(edge.version_ids) > 0

        partition: Literal[
            "dev_contact_isolated",
            "blind_test_eligible_readable",
            "coverage_loss_not_semantic_negative",
        ]
        if not is_readable:
            partition = "coverage_loss_not_semantic_negative"
            coverage_loss_edges.append(
                {
                    "edge_id": edge.edge_id,
                    "target_work_id": edge.target_work_id,
                    "citing_work_id": edge.citing_work_id,
                    "access": edge.access,
                    "stop_reason": edge.stop_reason,
                    "dev_contaminated": is_dev,
                }
            )
        elif is_dev:
            partition = "dev_contact_isolated"
            dev_isolated_edges.append(
                {
                    "edge_id": edge.edge_id,
                    "target_work_id": edge.target_work_id,
                    "citing_work_id": edge.citing_work_id,
                    "version_ids": edge.version_ids,
                    "reason": edge.dev_contact_note
                    or dev_contaminated_citing_wids.get(
                        edge.citing_work_id,
                        "citing_work_id_in_dev_isolation_manifest",
                    ),
                }
            )
        else:
            partition = "blind_test_eligible_readable"
            blind_readable_edges.append(
                {
                    "edge_id": edge.edge_id,
                    "target_work_id": edge.target_work_id,
                    "citing_work_id": edge.citing_work_id,
                    "citing_title": c_work.title if c_work else edge.citing_work_id,
                    "version_ids": edge.version_ids,
                    "sample_group": edge.sample_group,
                }
            )
            blank_annotation_rows.append(
                {
                    "edge_id": edge.edge_id,
                    "target_work_id": edge.target_work_id,
                    "target_title": t_work.title if t_work else edge.target_work_id,
                    "citing_work_id": edge.citing_work_id,
                    "citing_title": c_work.title if c_work else edge.citing_work_id,
                    "locked_version_ids": list(edge.version_ids),
                    "annotator_1": {
                        "annotator_id": None,
                        "usage_actions": None,
                        "target_object": None,
                        "sentiment_and_target": None,
                        "limitations_or_conditions": None,
                        "evidence_pages_and_quotes": None,
                        "should_abstain": None,
                    },
                    "annotator_2": {
                        "annotator_id": None,
                        "usage_actions": None,
                        "target_object": None,
                        "sentiment_and_target": None,
                        "limitations_or_conditions": None,
                        "evidence_pages_and_quotes": None,
                        "should_abstain": None,
                    },
                    "adjudicated_gold": None,
                }
            )

        e_claims = claims_by_edge.get(edge.edge_id, [])
        e_events = events_by_edge.get(edge.edge_id, [])
        edge_prompt_tokens = sum(
            int((ev.get("cost") or {}).get("prompt_tokens") or 0)
            for ev in e_events
        )
        edge_comp_tokens = sum(
            int((ev.get("cost") or {}).get("completion_tokens") or 0)
            for ev in e_events
        )

        pred_claims: list[dict[str, Any]] = []
        rejected_or_abstained: list[dict[str, Any]] = []
        for c in e_claims:
            locators = []
            for group in c.support_sets:
                for eid_ref in group:
                    if eid_ref in ev_map:
                        ev_item = ev_map[eid_ref]
                        locators.append(
                            {
                                "evidence_id": ev_item.evidence_id,
                                "display_id": ev_item.display_id,
                                "kind": ev_item.kind,
                                "version_id": ev_item.version_id,
                                "locator": ev_item.locator.model_dump(mode="json"),
                                "quote": ev_item.quote,
                            }
                        )
            entry_c = {
                "claim_id": c.claim_id,
                "status": c.status,
                "action": c.action,
                "subject": c.subject,
                "object": c.object,
                "scope": c.scope,
                "sentiment": c.sentiment,
                "sentiment_target": c.sentiment_target,
                "text": c.text,
                "reason": c.reason,
                "experiment_unverified": c.experiment_unverified,
                "evidence_locators": locators,
                "verification_chain": [
                    r.model_dump(mode="json") for r in c.review
                ],
            }
            if c.status == "published":
                pred_claims.append(entry_c)
            else:
                rejected_or_abstained.append(entry_c)

        predictions.append(
            {
                "edge_id": edge.edge_id,
                "partition": partition,
                "target_work_id": edge.target_work_id,
                "citing_work_id": edge.citing_work_id,
                "version_ids": edge.version_ids,
                "access": edge.access,
                "binding": edge.binding,
                "chronology": edge.chronology,
                "overlap": edge.overlap,
                "review_status": edge.review_status,
                "stop_reason": edge.stop_reason,
                "published_predictions": pred_claims,
                "rejected_or_abstained_candidates": rejected_or_abstained,
                "published_person_attributions": [
                    a.model_dump(mode="json")
                    for a in attrs_by_edge.get(edge.edge_id, [])
                    if a.status == "published"
                ],
                "trajectory": e_events,
                "edge_cost": {
                    "model_events_count": sum(
                        1 for ev in e_events if ev.get("source") == "model"
                    ),
                    "prompt_tokens": edge_prompt_tokens,
                    "completion_tokens": edge_comp_tokens,
                },
            }
        )

    # Verify strict cross-version work-level disjointness between dev and blind sets!
    blind_wids = {r["citing_work_id"] for r in blind_readable_edges}
    assert not (
        blind_wids & set(dev_contaminated_citing_wids.keys())
    ), "Dev-contacted citing work leaked into blind set!"

    is_exp_snapshot = bool(
        manifest_json.get("experiment_mode")
        and manifest_json.get("experiment_mode") != "full_agent"
    )
    handoff_partition = (
        "development_predictions" if is_exp_snapshot else "formal_study_predictions"
    )

    blind_manifest = {
        "study_id": ev_bundle.study_id,
        "snapshot_id": ev_bundle.snapshot_id,
        "prediction_partition": handoff_partition,
        "not_paired_with_locked_blind_27": True,
        "partition_warning": (
            "This bundle exports edges sampled inside a formal/development study snapshot. "
            "Do NOT pair these predictions with outputs/p2_semantics/blind_material_lock_27.json; "
            "use `python -m agent predict-locked` and `evaluate-locked` for the independent 27-paper blind pool."
        ),
        "random_seed": contract.citation_sampling.random_seed,
        "isolation_policy": "citing_work_id_level_across_all_versions",
        "coverage_loss_policy": "missing_or_unreadable_fulltext_counted_in_coverage_loss_never_as_semantic_negative",
        "counts": {
            "total_edges": len(ev_bundle.edges),
            "dev_contact_isolated_edges": len(dev_isolated_edges),
            "blind_test_eligible_readable_edges": len(blind_readable_edges),
            "coverage_loss_unreadable_edges": len(coverage_loss_edges),
        },
        "dev_contact_isolated_edges": dev_isolated_edges,
        "blind_test_eligible_readable_edges": blind_readable_edges,
        "coverage_loss_unreadable_edges": coverage_loss_edges,
    }
    (out_dir / "blind_set_manifest.json").write_text(
        json.dumps(blind_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    preds_doc = {
        "study_id": ev_bundle.study_id,
        "snapshot_id": ev_bundle.snapshot_id,
        "prediction_partition": handoff_partition,
        "not_paired_with_locked_blind_27": True,
        "model_name": manifest_json.get("model_name"),
        "study_budget_used": manifest_json.get("budget_used"),
        "edges": predictions,
    }
    (out_dir / "predictions_and_locators.json").write_text(
        json.dumps(preds_doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    blank_sheet = {
        "study_id": ev_bundle.study_id,
        "snapshot_id": ev_bundle.snapshot_id,
        "human_labels_populated": False,
        "instructions_for_layer_c": (
            "Two human annotators must independently inspect the locked PDF version(s) BEFORE viewing "
            "predictions_and_locators.json, record usage_actions, target_object, sentiment_and_target, "
            "limitations_or_conditions, evidence_pages_and_quotes, and should_abstain, then adjudicate disagreements."
        ),
        "items": blank_annotation_rows,
    }
    (out_dir / "c_human_annotation_sheet_blank.json").write_text(
        json.dumps(blank_sheet, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    cmds_sh = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"# Reproducible evaluation & audit commands for {ev_bundle.study_id} / {ev_bundle.snapshot_id}",
            f".venv/bin/python -m agent replay --study {ev_bundle.study_id} --snapshot {ev_bundle.snapshot_id} --offline",
            f".venv/bin/python -m agent audit-snapshot --study {ev_bundle.study_id} --snapshot {ev_bundle.snapshot_id}",
            f".venv/bin/python -m agent run-retraction --study {ev_bundle.study_id} --snapshot {ev_bundle.snapshot_id}",
            f".venv/bin/python -m agent export-eval --study {ev_bundle.study_id} --snapshot {ev_bundle.snapshot_id}",
            f"# Paired A/B/C/D ablation on locked snapshot subset:",
            f".venv/bin/python -m agent run-ablation --study {ev_bundle.study_id} --snapshot {ev_bundle.snapshot_id} --max-cases 3",
            "",
        ]
    )
    (out_dir / "reproducible_commands.sh").write_text(cmds_sh, encoding="utf-8")

    return CEvaluationHandoffSummary(
        study_id=ev_bundle.study_id,
        snapshot_id=ev_bundle.snapshot_id,
        output_dir=str(out_dir),
        random_seed=contract.citation_sampling.random_seed,
        total_edges=len(ev_bundle.edges),
        dev_isolated_edges_count=len(dev_isolated_edges),
        blind_eligible_readable_edges_count=len(blind_readable_edges),
        coverage_loss_unreadable_edges_count=len(coverage_loss_edges),
        exported_files=[
            "blind_set_manifest.json",
            "predictions_and_locators.json",
            "c_human_annotation_sheet_blank.json",
            "reproducible_commands.sh",
        ],
    )
