"""Append-Only native Tool Calling citation investigator (`agent/investigator.py`).

Two-tier adaptive reading over clean Markdown (`pymupdf4llm`):
- Tier 1 (`body_tokens <= 36_000`, ~94% of papers): sends the full coherent body
  Markdown + matched reference(s) + visual bbox catalog in one immutable prefix,
  with `tools = [inspect_visual_region, submit_findings]`. Most papers finish in
  a single call; visual inspections append to the tail with ~98% Prefix KV Cache hit.
- Tier 2 (`body_tokens > 36_000`, ~6% monographs/surveys): sends outline + all
  target anchor ±2 paragraph windows in the immutable prefix, with 4 coarse-grained
  tools `[search_paper, read_pages, inspect_visual_region, submit_findings]`.

Critical Prefix KV Cache & Convergence invariants:
1. `system` prompt, `tools` array, and initial `user` message NEVER mutate across turns.
2. All tool calls, tool returns, and grounding diagnostics append strictly to the tail.
3. On the final budget turn, `tool_choice` forces `submit_findings` WITHOUT modifying
   the `tools` array — guaranteeing convergence with zero `UsageLimitExceeded` loss.
4. Every submitted quote is deterministically pinned to frozen `norm-v2` coordinates
   via `QuoteGrounder`; mismatches trigger a fast cached tail retry.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .bibliography import (
    ParsedReference,
    ReferenceBindingResult,
    find_target_anchor_windows,
)
from .grounding import GroundedSlice, fold_ascii, ground_quote
from .ledger import StudyLedger
from .llm import ChatResult, LLMGateway
from .parser import (
    ParagraphSearchIndex,
    ParsedPaperDocument,
    count_tokens,
    render_visual_region,
)
from .prompts import EXPLORER_SYSTEM_PROMPT
from .contracts import CitationEvaluation, CitationSemantics, EvaluationTarget, EvidenceLocator, Work


class TransientEvaluationInput(BaseModel):
    """Transient model-facing evaluation input accepting `none`/`neutral` and normalizing to `None`."""

    model_config = ConfigDict(extra="ignore")

    polarity: Literal["positive", "negative", "mixed", "none", "neutral"]
    target: EvaluationTarget = "target_work"
    basis: str | None = None

    def to_domain(self) -> CitationEvaluation | None:
        if self.polarity in {"none", "neutral"}:
            return None
        return CitationEvaluation(
            polarity=self.polarity,
            target=self.target,
            basis=self.basis,
        )


class EvidenceQuoteInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    page: int = Field(ge=1)
    quote: str = Field(min_length=4)


class CandidateFindingInput(BaseModel):
    """Natural model-facing finding schema (accepts optional reasoning without format errors)."""

    model_config = ConfigDict(extra="ignore")

    reasoning: str = ""
    object: str = Field(min_length=1)
    operation: Literal["use", "adapt", "extend", "compare", "inspired_by", "discuss", "mention"]
    purpose: Literal[
        "proposed_system_backbone",
        "module_or_inference",
        "experimental_baseline",
        "dataset_generation",
        "evaluation_protocol",
        "resource_or_weights_reuse",
        "conceptual_or_methodological_inspiration",
        "literature_context",
        "other",
    ]
    modification: Literal[
        "none",
        "config_or_hyperparam",
        "partial_component",
        "structural_or_architectural",
        "not_applicable",
        "unknown",
    ] = "not_applicable"
    evaluation: TransientEvaluationInput | None = None
    scope: str = Field(default="cited_context", min_length=1)
    statement_zh: str = Field(min_length=6)
    evidence_quotes: list[EvidenceQuoteInput] = Field(default_factory=list)
    limiting_quotes: list[EvidenceQuoteInput] = Field(default_factory=list)
    visual_region_ids: list[str] = Field(default_factory=list)

    def to_semantics(self, *, evidence_ids: list[str], limiting_ids: list[str]) -> CitationSemantics:
        # Map `extend` smoothly onto CitationSemantics.operation while retaining architectural modification
        sem_op: Literal["use", "adapt", "compare", "inspired_by", "discuss", "mention"] = (
            "adapt" if self.operation == "extend" else self.operation
        )
        sem_mod = self.modification
        if self.operation == "extend" and sem_mod in {"none", "not_applicable", "unknown"}:
            sem_mod = "structural_or_architectural"
        return CitationSemantics(
            object=self.object,
            operation=sem_op,
            purpose=self.purpose,
            modification=sem_mod,
            evaluation=self.evaluation.to_domain() if self.evaluation is not None else None,
            scope=self.scope,
            evidence_ids=evidence_ids or ["pending"],
            limiting_evidence_ids=limiting_ids,
        )


class SubmitFindingsInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claims: list[CandidateFindingInput] = Field(default_factory=list)
    abstain_reason: str = ""


class VisualObservationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region_id: str
    locator: EvidenceLocator
    observation: str
    question: str


class GroundedFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding: CandidateFindingInput
    grounded_body: list[GroundedSlice] = Field(default_factory=list)
    grounded_limiting: list[GroundedSlice] = Field(default_factory=list)
    visual_observations: list[VisualObservationRecord] = Field(default_factory=list)


class TurnTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn: int
    request_key: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    elapsed_ms: int
    tool_names: list[str] = Field(default_factory=list)
    reasoning_chars: int = 0


class InvestigationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    edge_id: str
    version_id: str
    tier: Literal["full_body", "long_doc"]
    status: Literal["submitted", "abstained", "failed"]
    stop_reason: str
    binding: ReferenceBindingResult
    grounded_findings: list[GroundedFinding] = Field(default_factory=list)
    visual_observations: list[VisualObservationRecord] = Field(default_factory=list)
    telemetry: list[TurnTelemetry] = Field(default_factory=list)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(t.prompt_tokens for t in self.telemetry)

    @property
    def total_completion_tokens(self) -> int:
        return sum(t.completion_tokens for t in self.telemetry)

    @property
    def total_cached_tokens(self) -> int:
        return sum(t.cached_tokens for t in self.telemetry)

    @property
    def total_elapsed_ms(self) -> int:
        return sum(t.elapsed_ms for t in self.telemetry)


# ── Static OpenAI Function Tool Schemas (Frozen across turns for Prefix KV Cache) ──

_TOOL_SEARCH_PAPER: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_paper",
        "description": (
            "Search the citing paper using BM25 + exact keyword matching and return "
            "coherent surrounding Markdown paragraph windows with page numbers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "1 to 4 search queries (method names, citation markers, author surnames, or technical phrases).",
                },
                "top_k": {
                    "type": "integer",
                    "default": 6,
                    "description": "Maximum number of paragraph windows to return (1-10).",
                },
            },
            "required": ["queries"],
        },
    },
}

_TOOL_READ_PAGES: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_pages",
        "description": (
            "Read complete, coherent Markdown text of specific 1-based page numbers "
            "(up to 5 pages per call) from the citing paper."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pages": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "1-based page numbers to read (1 to 5 pages).",
                }
            },
            "required": ["pages"],
        },
    },
}

_TOOL_INSPECT_VISUAL_REGION: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "inspect_visual_region",
        "description": (
            "Render a cropped PDF figure/chart/diagram (or visibly garbled table) and inspect it visually. "
            "Use ONLY when Target X appears in a figure/plot or broken table that is NOT already readable in the Markdown text."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "page": {"type": "integer", "description": "1-based PDF page number."},
                "bbox": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "[x0, y0, x1, y1] bounding box from the visual catalog (or full region coordinates).",
                },
                "question": {
                    "type": "string",
                    "description": "Specific factual question to verify in this figure or table.",
                },
            },
            "required": ["page", "bbox", "question"],
        },
    },
}

_TOOL_SUBMIT_FINDINGS: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_findings",
        "description": (
            "Submit all verified citation findings for this citing paper (or abstain with claims=[] "
            "if no verifiable usage/citation exists). Every claim must include exact verbatim quotes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "reasoning": {
                                "type": "string",
                                "description": "Brief analytical reasoning grounded in the observed passages.",
                            },
                            "object": {
                                "type": "string",
                                "description": "Specific method, model, dataset, or contribution of Target X being cited/used.",
                            },
                            "operation": {
                                "type": "string",
                                "enum": ["use", "adapt", "extend", "compare", "inspired_by", "discuss", "mention"],
                            },
                            "purpose": {
                                "type": "string",
                                "enum": [
                                    "proposed_system_backbone",
                                    "module_or_inference",
                                    "experimental_baseline",
                                    "dataset_generation",
                                    "evaluation_protocol",
                                    "resource_or_weights_reuse",
                                    "conceptual_or_methodological_inspiration",
                                    "literature_context",
                                    "other",
                                ],
                            },
                            "modification": {
                                "type": "string",
                                "enum": [
                                    "none",
                                    "config_or_hyperparam",
                                    "partial_component",
                                    "structural_or_architectural",
                                    "not_applicable",
                                    "unknown",
                                ],
                            },
                            "evaluation": {
                                "type": ["object", "null"],
                                "properties": {
                                    "polarity": {"type": "string", "enum": ["positive", "negative", "mixed", "none"]},
                                    "target": {
                                        "type": "string",
                                        "enum": [
                                            "target_work",
                                            "joint_cited_works",
                                            "citing_own_system",
                                            "general_paradigm",
                                            "other",
                                        ],
                                    },
                                    "basis": {"type": "string"},
                                },
                                "required": ["polarity", "target", "basis"],
                            },
                            "scope": {
                                "type": "string",
                                "description": "Section, task, dataset, or experimental condition bounding this claim.",
                            },
                            "statement_zh": {
                                "type": "string",
                                "description": "Concise, restrained Chinese summary preserving English technical terms.",
                            },
                            "evidence_quotes": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "page": {"type": "integer"},
                                        "quote": {"type": "string"},
                                    },
                                    "required": ["page", "quote"],
                                },
                                "description": "1-4 exact verbatim supporting quotes copied from the provided Markdown.",
                            },
                            "limiting_quotes": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "page": {"type": "integer"},
                                        "quote": {"type": "string"},
                                    },
                                    "required": ["page", "quote"],
                                },
                                "description": "Optional verbatim caveat/limitation/contrast quotes.",
                            },
                            "visual_region_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Optional visual region IDs returned by inspect_visual_region.",
                            },
                        },
                        "required": [
                            "object",
                            "operation",
                            "purpose",
                            "modification",
                            "scope",
                            "statement_zh",
                            "evidence_quotes",
                        ],
                    },
                },
                "abstain_reason": {
                    "type": "string",
                    "description": "Required only when claims is empty.",
                },
            },
            "required": ["claims"],
        },
    },
}


def _format_target_header(
    target: Work,
    citing: Work,
    binding: ReferenceBindingResult,
    *,
    aliases: list[str] | None = None,
    generic_mechanisms: list[str] | None = None,
) -> str:
    authors_str = ", ".join((target.authors or [])[:8])
    alias_str = ", ".join(aliases or []) or "(none specified)"
    gen_str = ", ".join(generic_mechanisms or []) or "(none specified)"

    matched_lines = "\n".join(
        f"  - [{r.ref_id}] (page {r.page}, marker={r.ref_number or r.year_label or 'unnumbered'}): {r.raw_text}"
        for r in binding.matched_refs
    ) or "  - (No reference entry bound)"

    conflict_lines = "\n".join(
        f"  - CONFLICT [{r.ref_id}] (page {r.page}, year={r.year_label}): {r.raw_text}"
        for r in binding.conflict_refs
    )

    lines = [
        "## Target Paper (X)",
        f"- Title: {target.title}",
        f"- Authors: {authors_str}",
        f"- Year: {target.year or 'unknown'}",
        f"- Exclusive Aliases: {alias_str}",
        f"- Generic Mechanisms (DO NOT treat as exclusive proof of adopting Target X): {gen_str}",
        "",
        "## Citing Paper (Y)",
        f"- Title: {citing.title}",
        f"- Year: {citing.year or 'unknown'}",
        "",
        "## Bound Target Reference Entry in Paper Y",
        f"- Binding Status: {binding.status} ({binding.diagnostic})",
        f"- Target In-Text Markers: {', '.join(binding.target_markers) or '(none)'}",
        matched_lines,
    ]
    if conflict_lines:
        lines.extend(
            [
                "",
                "## WARNING: Same-Author Same-Year Conflicting Entries (DO NOT confuse with Target X!)",
                f"- Conflicting Markers: {', '.join(binding.conflict_markers)}",
                conflict_lines,
            ]
        )
    return "\n".join(lines)


def _check_conflict_only_quotes(
    quotes: list[str],
    binding: ReferenceBindingResult,
    aliases: list[str],
) -> str | None:
    """Detect if quotes cite ONLY a same-author/same-year conflicting suffix without any target marker/alias."""
    if not binding.conflict_markers:
        return None
    joined = fold_ascii(" ".join(quotes)).lower()
    has_conflict = any(fold_ascii(cm).lower() in joined for cm in binding.conflict_markers)
    if not has_conflict:
        return None
    has_target = any(fold_ascii(tm).lower() in joined for tm in binding.target_markers)
    has_alias = any(
        len(a) >= 4 and fold_ascii(a).lower() in joined
        for a in aliases
    )
    if not has_target and not has_alias:
        return (
            f"Quoted evidence cites only conflicting marker(s) {binding.conflict_markers} "
            f"without target marker(s) {binding.target_markers} or target alias."
        )
    return None


def _validate_and_ground_submission(
    payload: SubmitFindingsInput,
    doc: ParsedPaperDocument,
    binding: ReferenceBindingResult,
    visual_map: dict[str, VisualObservationRecord],
    aliases: list[str],
) -> tuple[list[GroundedFinding], list[str]]:
    """Ground every submitted quote back to `norm-v2` and collect actionable diagnostics on failure."""
    grounded_list: list[GroundedFinding] = []
    errors: list[str] = []

    for idx, item in enumerate(payload.claims, 1):
        g_body: list[GroundedSlice] = []
        g_lim: list[GroundedSlice] = []
        g_vis: list[VisualObservationRecord] = []

        for q_idx, q in enumerate(item.evidence_quotes, 1):
            sl = ground_quote(q.quote, doc.audit_pages, page_hint=q.page)
            if sl is None:
                errors.append(
                    f"Claim #{idx} evidence_quotes[{q_idx}] (page {q.page}) could not be matched verbatim in the PDF: "
                    f"{q.quote[:90]!r}. Copy exact consecutive wording from --- Page {q.page} ---."
                )
            else:
                g_body.append(sl)

        for q_idx, q in enumerate(item.limiting_quotes, 1):
            sl = ground_quote(q.quote, doc.audit_pages, page_hint=q.page)
            if sl is None:
                errors.append(
                    f"Claim #{idx} limiting_quotes[{q_idx}] (page {q.page}) could not be matched verbatim in the PDF."
                )
            else:
                g_lim.append(sl)

        for vid in item.visual_region_ids:
            if vid in visual_map:
                g_vis.append(visual_map[vid])

        if not g_body and not g_vis:
            errors.append(f"Claim #{idx} has no verifiable grounded quote or visual observation.")
            continue

        conflict_err = _check_conflict_only_quotes(
            [s.exact_quote for s in g_body], binding, aliases
        )
        if conflict_err:
            errors.append(f"Claim #{idx}: {conflict_err}")
            continue

        grounded_list.append(
            GroundedFinding(
                finding=item,
                grounded_body=g_body,
                grounded_limiting=g_lim,
                visual_observations=g_vis,
            )
        )

    return grounded_list, errors


def _format_assistant_tool_message(res: ChatResult) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": res.content or None,
    }
    if res.tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments_raw},
            }
            for tc in res.tool_calls
        ]
    return msg


async def investigate_paper(
    *,
    edge_id: str,
    target: Work,
    citing: Work,
    doc: ParsedPaperDocument,
    binding: ReferenceBindingResult,
    gateway: LLMGateway,
    ledger: StudyLedger,
    study_id: str,
    aliases: list[str] | None = None,
    generic_mechanisms: list[str] | None = None,
    full_body_token_limit: int = 36_000,
    max_turns_tier1: int = 4,
    max_turns_tier2: int = 6,
    allow_exploration_tools: bool = True,
    static_window_token_budget: int | None = None,
) -> InvestigationResult:
    """Investigate one citing paper using Append-Only native Tool Calling with Prefix KV Cache."""
    eff_aliases = list(aliases or [])
    if ":" in (target.title or ""):
        prefix = target.title.split(":", 1)[0].strip()
        if 3 <= len(prefix) <= 28 and len(prefix.split()) <= 3 and prefix not in eff_aliases:
            eff_aliases.append(prefix)

    header = _format_target_header(
        target,
        citing,
        binding,
        aliases=eff_aliases,
        generic_mechanisms=generic_mechanisms,
    )
    visual_catalog = doc.render_visual_catalog()

    # Adaptive routing:
    # - Ablation static mode (`allow_exploration_tools=False`): anchor windows only, forced submit.
    # - Tier 1 (`body_tokens <= full_body_token_limit`): full coherent body Markdown + visual tool.
    # - Tier 2 (`body_tokens > full_body_token_limit`): outline + anchor windows + 3 coarse tools.
    if not allow_exploration_tools:
        tier: Literal["full_body", "long_doc"] = "long_doc"
        tools = [_TOOL_SUBMIT_FINDINGS]
        max_turns = 2
        is_equal_budget = static_window_token_budget is not None
        max_wins = 12 if is_equal_budget else 2
        anchors = find_target_anchor_windows(
            doc, binding, target, aliases=eff_aliases, max_windows=max_wins
        )
        overhead_tok = count_tokens(EXPLORER_SYSTEM_PROMPT) + count_tokens(header) + 750
        content_budget = (
            max(2000, static_window_token_budget - overhead_tok)
            if is_equal_budget and static_window_token_budget is not None
            else 3000
        )

        chunks: list[str] = []
        used_tok = 0
        anchor_pages: list[int] = []
        for w in anchors:
            seg = f"### Anchor Window (pages {w['page_start']}–{w['page_end']}, markers={w['anchors']})\n{w['markdown']}"
            seg_tok = count_tokens(seg)
            if chunks and used_tok + seg_tok > content_budget:
                break
            chunks.append(seg)
            used_tok += seg_tok
            for p_num in range(int(w["page_start"]), int(w["page_end"]) + 1):
                if p_num not in anchor_pages:
                    anchor_pages.append(p_num)

        # Group B (`equal_budget_window`): pack additional full body pages (adjacent to anchors first,
        # then sequential opening/method/experiment pages) so static prompt budget genuinely aligns with Group D!
        if is_equal_budget and used_tok < content_budget - 300:
            ref_page_set = set(doc.references_pages)
            candidate_pages: list[int] = []
            seen_cand: set[int] = set()
            for ap in anchor_pages:
                for delta in (0, -1, 1, -2, 2):
                    pn = ap + delta
                    if 1 <= pn <= doc.page_count and pn not in ref_page_set and pn not in seen_cand:
                        seen_cand.add(pn)
                        candidate_pages.append(pn)
            for pg in doc.pages:
                if not pg.is_references_page and pg.page_num not in seen_cand:
                    seen_cand.add(pg.page_num)
                    candidate_pages.append(pg.page_num)

            extra_pages: list[tuple[int, str]] = []
            for pn in candidate_pages:
                rem = content_budget - used_tok
                if rem < 300:
                    break
                pg_md = doc.page_markdown(pn)
                if not pg_md:
                    continue
                seg = f"--- Page {pn} ---\n{pg_md}"
                seg_tok = count_tokens(seg)
                if seg_tok <= rem:
                    extra_pages.append((pn, seg))
                    used_tok += seg_tok
                else:
                    # Cleanly truncate final boundary page to align closely with calibrated token budget
                    approx_chars = max(600, int(rem * 3.4))
                    snippet = pg_md[:approx_chars]
                    nl = snippet.rfind("\n")
                    if nl > approx_chars // 2:
                        snippet = snippet[:nl]
                    extra_pages.append((pn, f"--- Page {pn} (budget-trimmed) ---\n{snippet}"))
                    used_tok += count_tokens(extra_pages[-1][1])
                    break
            if extra_pages:
                extra_pages.sort(key=lambda pair: pair[0])
                chunks.append(
                    "### Additional Static Context Pages (equal-budget static fill)\n\n"
                    + "\n\n".join(txt for _, txt in extra_pages)
                )

        anchor_text = "\n\n".join(chunks) or "(No anchor windows found.)"
        initial_user = (
            f"{header}\n\n"
            f"## Static Context Window (exploration tools disabled for controlled ablation)\n{anchor_text}\n\n"
            "Based strictly on the static window above, call `submit_findings` with grounded verbatim quotes (or abstain)."
        )
    elif doc.body_tokens <= full_body_token_limit:
        tier = "full_body"
        tools = [_TOOL_INSPECT_VISUAL_REGION, _TOOL_SUBMIT_FINDINGS]
        max_turns = max_turns_tier1
        initial_user = (
            f"{header}\n\n"
            f"## Visual Regions Catalog (ONLY call `inspect_visual_region` if a figure/plot depicts Target X or a Target-X table is broken in Markdown)\n"
            f"{visual_catalog}\n\n"
            f"## Full Citing Paper Body (Pages 1–{doc.page_count}, unrelated bibliography omitted)\n\n"
            f"{doc.body_markdown}\n\n"
            "Analyze how Paper Y cites or uses Target X across the entire paper above, then call `submit_findings` directly (use `inspect_visual_region` only if needed for a Target-X figure/chart)."
        )
    else:
        tier = "long_doc"
        tools = [_TOOL_SEARCH_PAPER, _TOOL_READ_PAGES, _TOOL_INSPECT_VISUAL_REGION, _TOOL_SUBMIT_FINDINGS]
        max_turns = max_turns_tier2
        anchors = find_target_anchor_windows(doc, binding, target, aliases=eff_aliases)
        anchor_text = "\n\n".join(
            f"### Anchor Window (pages {w['page_start']}–{w['page_end']}, markers={w['anchors']})\n{w['markdown']}"
            for w in anchors
        ) or "(No explicit anchor windows matched automatically; use `search_paper` to locate Target X.)"
        initial_user = (
            f"{header}\n\n"
            f"## Document Outline ({doc.page_count} pages — long document mode)\n{doc.render_outline()}\n\n"
            f"## Visual Regions Catalog\n{visual_catalog}\n\n"
            f"## Initial Citation Anchor Windows\n{anchor_text}\n\n"
            "Use `search_paper` or `read_pages` if needed to verify full usage/limitations, then call `submit_findings`."
        )

    # STRICTLY APPEND-ONLY message history: msg[0] & msg[1] NEVER mutate!
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": EXPLORER_SYSTEM_PROMPT},
        {"role": "user", "content": initial_user},
    ]

    search_index: ParagraphSearchIndex | None = None
    visual_map: dict[str, VisualObservationRecord] = {}
    visual_counter = 0
    telemetry: list[TurnTelemetry] = []
    grounding_retries = 0

    for turn in range(max_turns):
        is_final_turn = turn == max_turns - 1
        # Keep `tools` array FROZEN; only constrain decoding on the final turn via `tool_choice`
        tool_choice: Any = (
            {"type": "function", "function": {"name": "submit_findings"}}
            if is_final_turn
            else "auto"
        )

        res = await gateway.chat_with_tools(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            role="explorer",
            edge_id=edge_id,
            step_id=f"explore_t{turn + 1}",
            max_tokens=3072,
        )
        telemetry.append(
            TurnTelemetry(
                turn=turn + 1,
                request_key=res.request_key,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                cached_tokens=res.cached_tokens,
                elapsed_ms=res.elapsed_ms,
                tool_names=[tc.name for tc in res.tool_calls],
                reasoning_chars=len(res.reasoning or ""),
            )
        )

        if not res.ok:
            return InvestigationResult(
                edge_id=edge_id,
                version_id=doc.version_id,
                tier=tier,
                status="failed",
                stop_reason=f"gateway_error:{res.error}",
                binding=binding,
                visual_observations=list(visual_map.values()),
                telemetry=telemetry,
            )

        messages.append(_format_assistant_tool_message(res))

        # Handle model replying with plain JSON/text instead of a tool call
        if not res.tool_calls:
            # Opportunistically try parsing content as SubmitFindingsInput
            try:
                m_obj = re.search(r"\{.*\}", res.content or "", re.DOTALL)
                if m_obj:
                    parsed = SubmitFindingsInput.model_validate_json(m_obj.group(0))
                    grounded, errs = _validate_and_ground_submission(
                        parsed, doc, binding, visual_map, eff_aliases
                    )
                    if not errs:
                        return InvestigationResult(
                            edge_id=edge_id,
                            version_id=doc.version_id,
                            tier=tier,
                            status="submitted" if grounded else "abstained",
                            stop_reason="submitted_content_json" if grounded else (parsed.abstain_reason or "no_claims"),
                            binding=binding,
                            grounded_findings=grounded,
                            visual_observations=list(visual_map.values()),
                            telemetry=telemetry,
                        )
            except Exception:
                pass
            messages.append(
                {
                    "role": "user",
                    "content": "Please finalize by calling the `submit_findings` tool with your structured claims and exact verbatim quotes.",
                }
            )
            continue

        # Execute each tool call and append matching `role="tool"` results
        submission_done: InvestigationResult | None = None
        for tc in res.tool_calls:
            if tc.parse_error:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": f"Tool argument JSON error: {tc.parse_error}. Please retry with valid JSON.",
                    }
                )
                continue

            if tc.name == "search_paper":
                if search_index is None:
                    search_index = ParagraphSearchIndex(doc)
                raw_queries = tc.arguments.get("queries") or []
                queries = [str(q) for q in raw_queries[:4] if str(q).strip()]
                top_k = max(1, min(10, int(tc.arguments.get("top_k") or 6)))
                hits = search_index.search(queries, top_k=top_k)
                if hits:
                    out_txt = "\n\n".join(
                        f"### Search Hit (Page {h['page']}, Section: {h['section']}, exact={h['exact_match']})\n{h['markdown']}"
                        for h in hits
                    )
                else:
                    out_txt = f"No hits found for queries={queries!r}. Try alternate author surname, citation number, or section keywords."
                ledger.record_tool_execution(
                    tool_call_id=f"{res.request_key}:{tc.id}",
                    study_id=study_id,
                    edge_id=edge_id,
                    version_id=doc.version_id,
                    source_request_key=res.request_key,
                    tool_name="search_paper",
                    arguments={"queries": queries, "top_k": top_k},
                    result_summary=f"hits={len(hits)}",
                    estimated_tokens=count_tokens(out_txt),
                )
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": out_txt})

            elif tc.name == "read_pages":
                raw_pages = tc.arguments.get("pages") or []
                req_pages = [int(p) for p in raw_pages if isinstance(p, (int, float)) or str(p).isdigit()][:5]
                parts: list[str] = []
                for p_num in req_pages:
                    md = doc.page_markdown(p_num)
                    if md:
                        parts.append(f"--- Page {p_num} ---\n{md}")
                    else:
                        parts.append(f"--- Page {p_num} ---\n(Out of range 1..{doc.page_count})")
                out_txt = "\n\n".join(parts) or "No valid pages requested."
                ledger.record_tool_execution(
                    tool_call_id=f"{res.request_key}:{tc.id}",
                    study_id=study_id,
                    edge_id=edge_id,
                    version_id=doc.version_id,
                    source_request_key=res.request_key,
                    tool_name="read_pages",
                    arguments={"pages": req_pages},
                    result_summary=f"read_pages={req_pages}",
                    estimated_tokens=count_tokens(out_txt),
                )
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": out_txt})

            elif tc.name == "inspect_visual_region":
                p_num = int(tc.arguments.get("page") or 1)
                bbox = [float(v) for v in (tc.arguments.get("bbox") or [])]
                question = str(tc.arguments.get("question") or "Describe the figure or table accurately.")
                if not doc.pdf_path or len(bbox) != 4:
                    out_txt = "Cannot render visual region: missing PDF path or invalid 4-float bbox."
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": out_txt})
                    continue
                try:
                    # Match closest caption from visual catalog if available
                    cap = next(
                        (vr.caption for vr in doc.visual_regions if vr.page == p_num and vr.caption),
                        None,
                    )
                    png_bytes, locator = render_visual_region(
                        doc.pdf_path,
                        page=p_num,
                        bbox=bbox,
                        dpi=150,
                        associated_caption=cap,
                    )
                    vis_res = await gateway.inspect_image(
                        png_bytes=png_bytes,
                        question=(
                            f"You are inspecting a cropped academic PDF figure/table (page {p_num}). "
                            f"Answer strictly from what is visibly shown in the image without guessing.\n"
                            f"Question: {question}"
                        ),
                        edge_id=edge_id,
                        step_id=f"vision_t{turn + 1}_p{p_num}_{visual_counter + 1}",
                    )
                    if vis_res.ok:
                        visual_counter += 1
                        vid = f"VIS_p{p_num}_{visual_counter}"
                        obs = VisualObservationRecord(
                            region_id=vid,
                            locator=locator,
                            observation=vis_res.content.strip(),
                            question=question,
                        )
                        visual_map[vid] = obs
                        out_txt = (
                            f"Visual Inspection Result `{vid}` (page {p_num}, bbox={locator.bbox}, "
                            f"region_sha256={locator.region_sha256[:12]}):\n{obs.observation}"
                        )
                    else:
                        out_txt = f"Visual inspection failed: {vis_res.error}"
                except Exception as exc:
                    out_txt = f"Visual rendering error: {exc}"
                ledger.record_tool_execution(
                    tool_call_id=f"{res.request_key}:{tc.id}",
                    study_id=study_id,
                    edge_id=edge_id,
                    version_id=doc.version_id,
                    source_request_key=res.request_key,
                    tool_name="inspect_visual_region",
                    arguments={"page": p_num, "bbox": bbox, "question": question[:140]},
                    result_summary=out_txt[:240],
                    estimated_tokens=count_tokens(out_txt),
                )
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": out_txt})

            elif tc.name == "submit_findings":
                try:
                    parsed = SubmitFindingsInput.model_validate(tc.arguments)
                except ValidationError as exc:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": f"Schema validation error in submit_findings: {exc.errors()[:4]}. Fix and re-call submit_findings.",
                        }
                    )
                    continue

                grounded, errs = _validate_and_ground_submission(
                    parsed, doc, binding, visual_map, eff_aliases
                )
                if errs and grounding_retries < 2 and not is_final_turn:
                    grounding_retries += 1
                    diag = "\n".join(f"- {e}" for e in errs[:6])
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": (
                                "Some submitted quotes failed exact PDF grounding:\n"
                                f"{diag}\n"
                                "Please re-call `submit_findings` with exact verbatim quotes copied from the page text."
                            ),
                        }
                    )
                    continue

                # Accept grounded findings (or abstain if none grounded)
                status: Literal["submitted", "abstained"] = "submitted" if grounded else "abstained"
                stop_reason = (
                    "submitted_grounded_findings"
                    if grounded
                    else (parsed.abstain_reason or (f"grounding_failed:{errs[0][:100]}" if errs else "model_abstained"))
                )
                submission_done = InvestigationResult(
                    edge_id=edge_id,
                    version_id=doc.version_id,
                    tier=tier,
                    status=status,
                    stop_reason=stop_reason,
                    binding=binding,
                    grounded_findings=grounded,
                    visual_observations=list(visual_map.values()),
                    telemetry=telemetry,
                )
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": "Findings accepted."})
            else:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": f"Unknown tool `{tc.name}`. Use only the declared tools.",
                    }
                )

        if submission_done is not None:
            return submission_done

    return InvestigationResult(
        edge_id=edge_id,
        version_id=doc.version_id,
        tier=tier,
        status="abstained",
        stop_reason="max_turns_reached_without_submission",
        binding=binding,
        visual_observations=list(visual_map.values()),
        telemetry=telemetry,
    )
