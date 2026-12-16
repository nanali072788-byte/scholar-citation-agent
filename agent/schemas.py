"""Core Pydantic v2 data contracts for the scholar citation investigation agent.

Key invariants:
- Strict separation of Claim, PersonAttribution, and ReportItem.
- DNF `support_sets` (`list[list[str]]`) on substantive judgments.
- Versioned `normalized_page_text` + `text_sha256` with half-open `[char_start, char_end)` slices
  and `raw_page` kept alongside for audit.
- Explicit separation of URL cache key vs. file `content_sha256` and upstream vs. self-verified hashes.
"""
from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base model forbidding unexpected fields to catch schema drift early."""

    model_config = ConfigDict(extra="forbid")


class ExtensibleModel(BaseModel):
    """Base model allowing additive optional fields across snapshots."""

    model_config = ConfigDict(extra="allow")


# ---------------------------------------------------------------------------
# 1. Study Input & Configuration Contracts
# ---------------------------------------------------------------------------


class BackendScholarSeedConfig(ExtensibleModel):
    """Mirrors A's `config/scholar.json` without mutating upstream files."""

    name: str = Field(min_length=1)
    english_name: str = Field(min_length=1)
    affiliation: str = Field(min_length=1)
    profile: str = Field(min_length=1)
    seed_doi: str | None = None
    seed_source: str | None = None
    candidate_author_id: str = Field(pattern=r"^A[0-9]+$")
    identity_status: str = "seed_only"


class InstitutionTenure(StrictModel):
    institution: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    year_from: int | None = None
    year_to: int | None = None

    @model_validator(mode="after")
    def _check_years(self) -> "InstitutionTenure":
        if (
            self.year_from is not None
            and self.year_to is not None
            and self.year_from > self.year_to
        ):
            raise ValueError("InstitutionTenure.year_from must be <= year_to")
        return self


class DisambiguationConfig(StrictModel):
    primary_name: str = Field(min_length=1)
    english_names: list[str] = Field(min_length=1)
    candidate_author_ids: list[str] = Field(min_length=1)
    official_homepage: str = Field(min_length=1)
    known_institutions: list[InstitutionTenure] = Field(default_factory=list)
    require_multi_signal_when_affiliation_missing: bool = True


class ScopeConfig(StrictModel):
    year_from: int = Field(ge=1900, le=2100)
    year_to: int = Field(ge=1900, le=2100)
    citation_cutoff_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    discovery_provider: str = "openalex"
    supplemental_sources: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_window(self) -> "ScopeConfig":
        if self.year_from > self.year_to:
            raise ValueError("ScopeConfig.year_from must be <= year_to")
        return self


class DirectionDefinition(StrictModel):
    direction_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    basis: str = Field(min_length=1)


class RepresentativeSelectionConfig(StrictModel):
    per_direction_quota: int = Field(default=1, ge=1, le=5)
    ranking_rule: Literal["same_source_cited_by_desc_then_stable_id"] = (
        "same_source_cited_by_desc_then_stable_id"
    )
    sum_citations_across_versions: bool = False
    directions: list[DirectionDefinition] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique_directions(self) -> "RepresentativeSelectionConfig":
        if self.sum_citations_across_versions:
            raise ValueError("Citations across versions must not be summed")
        ids = [d.direction_id for d in self.directions]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate direction_id in RepresentativeSelectionConfig")
        return self


class StrataQuotas(StrictModel):
    honor_lead: int = Field(default=4, ge=0)
    contribution_lead: int = Field(default=4, ge=0)
    remainder_random: int = Field(default=4, ge=0)


class CitationSamplingConfig(StrictModel):
    per_seed_query_limit: int = Field(default=100, ge=1, le=100)
    initial_pairs_per_work: int = Field(default=12, ge=1, le=100)
    strata_quotas: StrataQuotas = Field(default_factory=StrataQuotas)
    max_supplement_pairs_per_work: int = Field(default=3, ge=0, le=20)
    random_seed: int = 20261215
    replace_failed_rows: bool = False
    dev_contact_identifiers: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_quotas(self) -> "CitationSamplingConfig":
        if self.replace_failed_rows:
            raise ValueError("Failed sampled rows must be retained, not silently replaced")
        quota_sum = (
            self.strata_quotas.honor_lead
            + self.strata_quotas.contribution_lead
            + self.strata_quotas.remainder_random
        )
        if quota_sum != self.initial_pairs_per_work:
            raise ValueError(
                f"Strata quotas sum ({quota_sum}) != initial_pairs_per_work ({self.initial_pairs_per_work})"
            )
        return self


class NotableScholarPolicyConfig(StrictModel):
    recognized_honors: list[str] = Field(min_length=1)
    high_citation_only_for_ranking: bool = True
    require_version_byline_verification: bool = True
    require_authoritative_honor_source: bool = True
    forbid_retroactive_honor_projection: bool = True
    forbid_coauthor_personal_endorsement_inference: bool = True
    honor_registry_path: str = "agent/config/honor_registry.json"


class BudgetConfig(StrictModel):
    concurrency: int = Field(default=2, ge=1, le=16)
    soft_exploration_rounds_per_edge: int = Field(default=3, ge=1, le=15)
    hard_max_rounds_per_edge: int = Field(default=6, ge=1, le=30)
    max_llm_requests: int = Field(default=240, ge=1)
    max_input_tokens: int = Field(default=900000, ge=1000)
    max_output_tokens: int = Field(default=180000, ge=500)
    max_fulltext_fetches: int = Field(default=60, ge=0)
    max_external_queries: int = Field(default=50, ge=0)
    reserved_l4_review_requests: int = Field(default=40, ge=0)
    reserved_report_synthesis_requests: int = Field(default=6, ge=0)

    @model_validator(mode="after")
    def _check_budget(self) -> "BudgetConfig":
        if self.soft_exploration_rounds_per_edge > self.hard_max_rounds_per_edge:
            raise ValueError("soft_exploration_rounds_per_edge cannot exceed hard_max_rounds_per_edge")
        reserved = self.reserved_l4_review_requests + self.reserved_report_synthesis_requests
        if reserved > self.max_llm_requests:
            raise ValueError("Reserved L4 + synthesis requests cannot exceed max_llm_requests")
        return self


class ModelGatewayConfig(StrictModel):
    provider: str = "openai_compatible"
    model_name: str = Field(min_length=1)
    api_key_env: str = "LLM_API_KEY"
    base_url_env: str = "LLM_BASE_URL"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_seconds: int = Field(default=60, ge=5, le=600)
    max_format_repair_attempts: int = Field(default=1, ge=0, le=1)


class StudyConfigFile(StrictModel):
    """Schema of `agent/config/sjtu.json`."""

    schema_version: Literal[1] = 1
    study_label: str = Field(min_length=1)
    scholar_config_path: str = "config/scholar.json"
    disambiguation: DisambiguationConfig
    scope: ScopeConfig
    representative_selection: RepresentativeSelectionConfig
    citation_sampling: CitationSamplingConfig
    notable_scholar_policy: NotableScholarPolicyConfig
    budget: BudgetConfig
    model: ModelGatewayConfig


class StudyInputContract(StrictModel):
    """Resolved, reproducible study input contract exported to `input.json`."""

    schema_version: Literal[1] = 1
    study_label: str
    scholar_seed: BackendScholarSeedConfig
    disambiguation: DisambiguationConfig
    scope: ScopeConfig
    representative_selection: RepresentativeSelectionConfig
    citation_sampling: CitationSamplingConfig
    notable_scholar_policy: NotableScholarPolicyConfig
    budget: BudgetConfig
    model: ModelGatewayConfig

    @model_validator(mode="after")
    def _validate_alignment(self) -> "StudyInputContract":
        if self.scholar_seed.candidate_author_id not in self.disambiguation.candidate_author_ids:
            raise ValueError(
                f"scholar.json candidate_author_id {self.scholar_seed.candidate_author_id!r} "
                "must be included in disambiguation.candidate_author_ids"
            )
        if self.scholar_seed.name != self.disambiguation.primary_name:
            raise ValueError(
                f"scholar.json name {self.scholar_seed.name!r} != "
                f"disambiguation.primary_name {self.disambiguation.primary_name!r}"
            )
        if self.scholar_seed.english_name not in self.disambiguation.english_names:
            raise ValueError(
                f"scholar.json english_name {self.scholar_seed.english_name!r} "
                "not in disambiguation.english_names"
            )
        return self

    def contract_sha256(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 2. A -> B Logical Material Objects (`DocumentSnapshot`)
# ---------------------------------------------------------------------------


class PageSnapshot(StrictModel):
    """1-based PDF page snapshot with deterministic normalized text and raw backup."""

    page_num: int = Field(ge=1)
    normalized_page_text: str
    normalizer_version: str = Field(min_length=1)
    text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_page: str | None = None


class SharedExcerptHint(StrictModel):
    """Location hint from A's shared bundle (`excerpt_only=True`). Never fulltext evidence."""

    context_id: str = Field(min_length=1)
    citing_work_id: str = Field(pattern=r"^W[0-9]+$")
    target_work_id: str = Field(pattern=r"^W[0-9]+$")
    page: int = Field(ge=1)
    marker: str = Field(min_length=1)
    title_pages: list[int] = Field(default_factory=list)
    snippet: str
    excerpt_only: bool = True


class ExcludedMarker(StrictModel):
    """Marker excluded by A's deterministic rules (e.g. 2018a vs 2018b) or B's check."""

    id: str | None = None
    page: int = Field(ge=1)
    marker: str | None = None
    reason: str = Field(min_length=1)
    expected: str | None = None
    excluded_by: Literal["backend_rule", "agent_verification"] = "backend_rule"


AccessStatus = Literal[
    "ok",
    "not_cached",
    "no_link",
    "unsupported_source",
    "outside_budget",
    "download_failed",
    "excerpt_only",
    "missing",
    "unavailable",
]


class AccessRecord(StrictModel):
    status: AccessStatus
    source_url: str | None = None
    checked_url: str | None = None
    local_path: str | None = None
    note: str | None = None


class DocumentIdentityRecord(StrictModel):
    status: Literal[
        "confirmed",
        "upstream_title_checked",
        "seed_only",
        "title_mismatch",
        "unverified",
        "conflict",
    ] = "unverified"
    verification_verdict: Literal[
        "confirmed",
        "ambiguous",
        "mismatch",
        "unverified",
    ] = "unverified"
    matched_title: str | None = None
    byline_authors: list[str] = Field(default_factory=list)
    pdf_byline_excerpt: str | None = None
    affiliations: list[str] = Field(default_factory=list)
    author_id_match: bool | None = None
    affiliation_match: bool | None = None
    signals_matched: list[str] = Field(default_factory=list)
    conflict_signals: list[str] = Field(default_factory=list)
    note: str | None = None

    @model_validator(mode="after")
    def _sync_verdict_and_status(self) -> "DocumentIdentityRecord":
        if self.verification_verdict == "unverified":
            if self.status == "confirmed":
                self.verification_verdict = "confirmed"
            elif self.status in {"title_mismatch", "conflict"}:
                self.verification_verdict = "mismatch"
        if self.verification_verdict in {"ambiguous", "mismatch"} and self.status == "confirmed":
            raise ValueError(
                f"DocumentIdentityRecord with verification_verdict={self.verification_verdict!r} "
                "must never carry status='confirmed'"
            )
        return self


class ParseRecord(StrictModel):
    status: Literal[
        "ok",
        "excerpt_only",
        "parse_failed",
        "no_text",
        "not_attempted",
    ] = "not_attempted"
    readable_fulltext: bool = False
    normalizer_version: str | None = None
    page_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check_parse_consistency(self) -> "ParseRecord":
        if self.readable_fulltext and self.status != "ok":
            raise ValueError("readable_fulltext=True requires parse.status == 'ok'")
        if self.status == "excerpt_only" and self.readable_fulltext:
            raise ValueError("excerpt_only parse record cannot have readable_fulltext=True")
        return self


DateBasis = Literal[
    "exact_day",
    "month_bound",
    "year_bound",
    "submission_history",
    "proceedings_month",
    "unknown",
]


class DocumentSnapshot(StrictModel):
    """Joint logical object between A's materials and B's reading/verification pipeline."""

    snapshot_doc_id: str = Field(min_length=1)
    source_run_id: str = Field(min_length=1)
    source_kind: Literal[
        "backend_run",
        "shared_snapshot",
        "authorized_open",
        "local_import",
    ]
    provider_work_id: str = Field(pattern=r"^W[0-9]+$")
    source_url: str | None = None
    retrieved_at: str | None = None

    version_id: str | None = None
    version_label: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    date_basis: DateBasis = "unknown"

    access: AccessRecord
    identity: DocumentIdentityRecord
    parse: ParseRecord
    error: str | None = None

    content_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    url_cache_key: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    hash_producer: Literal[
        "self_verified",
        "upstream_backend",
        "upstream_shared",
        "none",
    ] = "none"
    hash_independently_verified: bool = False

    parser: str | None = None
    parser_version: str | None = None
    text_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    pages_ref: str | None = None

    pages: list[PageSnapshot] = Field(default_factory=list)
    blocks: list[dict[str, Any]] = Field(default_factory=list)
    shared_excerpts: list[SharedExcerptHint] = Field(default_factory=list)
    excluded_markers: list[ExcludedMarker] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_integrity(self) -> "DocumentSnapshot":
        if (
            self.content_sha256 is not None
            and self.url_cache_key is not None
            and self.content_sha256 == self.url_cache_key
        ):
            raise ValueError("url_cache_key (hash of URL) must never be used as content_sha256")
        if self.hash_independently_verified and self.hash_producer != "self_verified":
            raise ValueError(
                "hash_independently_verified=True requires hash_producer == 'self_verified'"
            )
        if not self.parse.readable_fulltext and self.pages:
            raise ValueError("Unparsed/excerpt-only snapshot must not carry fabricated pages")
        if self.parse.readable_fulltext:
            if not self.pages:
                raise ValueError("readable_fulltext=True requires non-empty pages[]")
            if self.text_sha256 is None or self.parser is None:
                raise ValueError("readable_fulltext=True requires text_sha256 and parser")
        return self

    @property
    def can_support_substantive_claim(self) -> bool:
        return (
            self.access.status == "ok"
            and self.identity.status == "confirmed"
            and self.identity.verification_verdict == "confirmed"
            and self.parse.status == "ok"
            and self.parse.readable_fulltext
            and len(self.pages) > 0
        )


# ---------------------------------------------------------------------------
# 3. Exploration Actions & L4 Debiased Falsification Schemas
# ---------------------------------------------------------------------------


class InspectOutlineAction(StrictModel):
    action: Literal["inspect_outline"] = "inspect_outline"
    version_id: str = Field(min_length=1)


class SearchDocumentAction(StrictModel):
    action: Literal["search_document"] = "search_document"
    version_id: str = Field(min_length=1)
    queries: list[str] = Field(min_length=1, max_length=10)


class ReadPassagesAction(StrictModel):
    action: Literal["read_passages"] = "read_passages"
    version_id: str = Field(min_length=1)
    passage_ids: list[str] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)
    include_adjacent: bool = True


class InspectReferenceAction(StrictModel):
    action: Literal["inspect_reference"] = "inspect_reference"
    version_id: str = Field(min_length=1)
    markers: list[str] = Field(min_length=1, max_length=20)


class RequestVersionAction(StrictModel):
    action: Literal["request_version"] = "request_version"
    version_id: str = Field(min_length=1)


class VerifyPersonAction(StrictModel):
    action: Literal["verify_person"] = "verify_person"
    person_name: str = Field(min_length=1)
    version_id: str = Field(min_length=1)


class InspectVisualRegionAction(StrictModel):
    action: Literal["inspect_visual_region"] = "inspect_visual_region"
    version_id: str = Field(min_length=1)
    page: int = Field(ge=1)
    bbox: list[float] = Field(min_length=4, max_length=4)
    question: str = Field(min_length=1)


ClaimActionKind = Literal[
    "adopt",
    "extend",
    "evaluate",
    "compare",
    "reuse_resource",
    "background",
    "critique",
    "mention",
]

SentimentKind = Literal[
    "positive",
    "neutral",
    "negative",
    "mixed",
    "descriptive",
]


CitationOperation = Literal[
    "use",
    "adapt",
    "extend",
    "compare",
    "inspired_by",
    "discuss",
    "mention",
]

CitationPurpose = Literal[
    "proposed_system_backbone",
    "module_or_inference",
    "experimental_baseline",
    "dataset_generation",
    "resource_or_weights_reuse",
    "evaluation_protocol",
    "conceptual_or_methodological_inspiration",
    "literature_context",
    "other",
]

ModificationLevel = Literal[
    "none",
    "config_or_hyperparam",
    "partial_component",
    "structural_or_architectural",
    "unknown",
    "not_applicable",
]

EvaluationPolarity = Literal[
    "positive",
    "negative",
    "mixed",
]

EvaluationTarget = Literal[
    "target_work",
    "joint_cited_works",
    "citing_own_system",
    "general_paradigm",
    "unspecified",
    "other",
]


class CitationEvaluation(StrictModel):
    """Explicit evaluative stance separated from operational citation usage."""

    polarity: EvaluationPolarity
    target: EvaluationTarget = "target_work"
    basis: str | None = None


class CitationSemantics(StrictModel):
    """Orthogonal scholarly citation semantics independent of any Agent Runtime."""

    object: str = Field(min_length=1)
    operation: CitationOperation
    purpose: CitationPurpose
    modification: ModificationLevel = "unknown"
    evaluation: CitationEvaluation | None = None
    scope: str = "cited_context"
    evidence_ids: list[str] = Field(default_factory=list)
    limiting_evidence_ids: list[str] = Field(default_factory=list)


def project_semantics_to_legacy_action(
    semantics: CitationSemantics,
) -> tuple[ClaimActionKind, SentimentKind, str | None]:
    """Deterministic authoritative projection from orthogonal `CitationSemantics` to legacy B->C fields.

    Preserves backward compatibility with C's 8-class `action` and `sentiment` consumers while
    retaining the full multi-dimensional `CitationSemantics` record as the sole semantic truth.
    """
    action: ClaimActionKind
    if semantics.purpose in {"dataset_generation", "resource_or_weights_reuse"} and semantics.operation in {
        "use",
        "adapt",
    }:
        action = "reuse_resource"
    elif semantics.purpose == "evaluation_protocol" and semantics.operation == "use":
        action = "reuse_resource"
    elif semantics.operation == "extend":
        action = "extend"
    elif semantics.operation in {"use", "adapt"}:
        action = "adopt"
    elif semantics.operation == "compare":
        action = "compare"
    elif semantics.operation in {"discuss", "inspired_by"}:
        if (
            semantics.evaluation is not None
            and semantics.evaluation.target in {"target_work", "unspecified"}
        ):
            if semantics.evaluation.polarity == "negative":
                action = "critique"
            elif semantics.evaluation.polarity == "positive":
                action = "evaluate"
            else:
                action = "background"
        else:
            action = "background"
    else:
        action = "mention"

    if (
        semantics.evaluation is not None
        and semantics.evaluation.target == "target_work"
    ):
        sentiment: SentimentKind = semantics.evaluation.polarity
        sentiment_target: str | None = semantics.object
    elif (
        semantics.evaluation is not None
        and semantics.evaluation.target == "unspecified"
    ):
        sentiment = semantics.evaluation.polarity
        sentiment_target = None
    else:
        sentiment = "neutral"
        sentiment_target = None

    return action, sentiment, sentiment_target


def infer_semantics_from_legacy_fields(
    *,
    action: ClaimActionKind,
    object_text: str,
    scope: str,
    sentiment: SentimentKind,
    sentiment_target: str | None = None,
    evidence_ids: list[str] | None = None,
    limiting_evidence_ids: list[str] | None = None,
) -> CitationSemantics:
    """Reconstruct a conservative `CitationSemantics` view for historical legacy claims."""
    op_purpose_mod: dict[
        ClaimActionKind, tuple[CitationOperation, CitationPurpose, ModificationLevel]
    ] = {
        "adopt": ("use", "proposed_system_backbone", "unknown"),
        "extend": ("extend", "proposed_system_backbone", "structural_or_architectural"),
        "reuse_resource": ("use", "dataset_generation", "none"),
        "compare": ("compare", "experimental_baseline", "not_applicable"),
        "evaluate": ("discuss", "literature_context", "not_applicable"),
        "critique": ("discuss", "literature_context", "not_applicable"),
        "background": ("discuss", "literature_context", "not_applicable"),
        "mention": ("mention", "literature_context", "not_applicable"),
    }
    op, purpose, mod = op_purpose_mod[action]
    eval_obj: CitationEvaluation | None = None
    has_explicit_tgt = bool(sentiment_target and sentiment_target.strip())
    if sentiment == "positive":
        eval_obj = CitationEvaluation(
            polarity="positive",
            target="target_work" if has_explicit_tgt else "unspecified",
            basis=sentiment_target if has_explicit_tgt else None,
        )
    elif sentiment in {"negative", "mixed"}:
        eval_obj = CitationEvaluation(
            polarity=sentiment,  # type: ignore[arg-type]
            target="target_work",
            basis=sentiment_target,
        )
    elif action == "critique":
        eval_obj = CitationEvaluation(
            polarity="negative",
            target="target_work",
            basis=sentiment_target,
        )
    return CitationSemantics(
        object=object_text or "target_work",
        operation=op,
        purpose=purpose,
        modification=mod,
        evaluation=eval_obj,
        scope=scope or "cited_context",
        evidence_ids=list(evidence_ids or []),
        limiting_evidence_ids=list(limiting_evidence_ids or []),
    )


class CandidateClaimProposal(StrictModel):
    contribution_id: str | None = None
    subject: str = Field(min_length=1)
    action: ClaimActionKind
    object: str = Field(min_length=1)
    scope: str = "cited_context"
    sentiment: SentimentKind
    sentiment_target: str | None = None
    text: str = Field(min_length=1)
    sentence_ids: list[str] = Field(min_length=1)
    reference_entry_ids: list[str] = Field(default_factory=list)
    limiting_sentence_ids: list[str] = Field(default_factory=list)
    explanation: str | None = None
    semantics: CitationSemantics | None = None
    legacy_projection_reconciled: bool = False
    legacy_projection_conflict_note: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _backfill_legacy_fields_from_semantics(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "summary_zh" in out:
            sz = out.pop("summary_zh")
            if not out.get("text") and sz:
                out["text"] = sz
        if not out.get("subject"):
            out["subject"] = "cited_context"

        if isinstance(out.get("semantics"), (dict, CitationSemantics)):
            sem_obj = (
                out["semantics"]
                if isinstance(out["semantics"], CitationSemantics)
                else CitationSemantics.model_validate(out["semantics"])
            )
            eff_scope = (
                sem_obj.scope
                if (sem_obj.scope and sem_obj.scope != "cited_context")
                else (str(out.get("scope") or "").strip() or sem_obj.scope or "cited_context")
            )
            if sem_obj.scope != eff_scope:
                sem_obj = sem_obj.model_copy(update={"scope": eff_scope})
            out["semantics"] = sem_obj

            if not out.get("sentence_ids") and sem_obj.evidence_ids:
                out["sentence_ids"] = list(sem_obj.evidence_ids)
            if not out.get("limiting_sentence_ids") and sem_obj.limiting_evidence_ids:
                out["limiting_sentence_ids"] = list(sem_obj.limiting_evidence_ids)

            proj_act, proj_sent, proj_tgt = project_semantics_to_legacy_action(sem_obj)

            raw_act = out.get("action")
            raw_sent = out.get("sentiment")
            raw_tgt = out.get("sentiment_target")
            raw_tgt_clean = str(raw_tgt).strip() if (raw_tgt is not None and str(raw_tgt).strip()) else None
            raw_obj = str(out.get("object") or "").strip() or None

            conflicts: list[str] = []
            if raw_act is not None and raw_act != proj_act:
                conflicts.append(f"action:{raw_act}->{proj_act}")
            if raw_sent is not None and raw_sent != proj_sent:
                if not (raw_sent == "descriptive" and proj_sent == "neutral"):
                    conflicts.append(f"sentiment:{raw_sent}->{proj_sent}")
            if "sentiment_target" in out and raw_tgt_clean != proj_tgt:
                if not (raw_tgt_clean is None and proj_tgt is None):
                    conflicts.append(f"sentiment_target:{raw_tgt_clean!r}->{proj_tgt!r}")
            if raw_obj is not None and raw_obj != sem_obj.object:
                conflicts.append(f"object:{raw_obj!r}->{sem_obj.object!r}")

            if conflicts:
                out["legacy_projection_reconciled"] = True
                prev_note = out.get("legacy_projection_conflict_note")
                new_note = "reconciled_legacy_drift(" + ", ".join(conflicts) + ")"
                out["legacy_projection_conflict_note"] = (
                    f"{prev_note}; {new_note}" if prev_note else new_note
                )

            # Authoritative projection: legacy fields are strictly derived from `semantics`!
            out["action"] = proj_act
            out["sentiment"] = proj_sent
            out["sentiment_target"] = proj_tgt
            out["object"] = sem_obj.object
            out["scope"] = sem_obj.scope
        return out

    @model_validator(mode="after")
    def _normalize_proposal_defaults(self) -> "CandidateClaimProposal":
        if not self.scope or not self.scope.strip():
            self.scope = "cited_context"
        if self.sentiment_target is not None and not self.sentiment_target.strip():
            self.sentiment_target = None
        if self.semantics is None:
            self.semantics = infer_semantics_from_legacy_fields(
                action=self.action,
                object_text=self.object,
                scope=self.scope,
                sentiment=self.sentiment,
                sentiment_target=self.sentiment_target,
                evidence_ids=list(self.sentence_ids),
                limiting_evidence_ids=list(self.limiting_sentence_ids),
            )
        else:
            sem_updates: dict[str, Any] = {}
            if not self.semantics.evidence_ids and self.sentence_ids:
                sem_updates["evidence_ids"] = list(self.sentence_ids)
            if not self.semantics.limiting_evidence_ids and self.limiting_sentence_ids:
                sem_updates["limiting_evidence_ids"] = list(self.limiting_sentence_ids)
            if self.semantics.scope != self.scope:
                sem_updates["scope"] = self.scope
            if self.semantics.object != self.object:
                sem_updates["object"] = self.object
            if sem_updates:
                self.semantics = self.semantics.model_copy(update=sem_updates)

        proj_act, proj_sent, proj_tgt = project_semantics_to_legacy_action(self.semantics)
        self.action = proj_act
        self.sentiment = proj_sent
        self.sentiment_target = proj_tgt
        self.object = self.semantics.object
        self.scope = self.semantics.scope
        return self

    def model_copy(
        self,
        *,
        update: dict[str, Any] | None = None,
        deep: bool = False,
    ) -> "CandidateClaimProposal":
        """Guard against `model_copy(update=...)` bypassing `CitationSemantics` projection invariants."""
        if not update:
            return super().model_copy(deep=deep)
        raw = self.model_dump(mode="python")
        merged = {**raw, **update}
        sem_current = merged.get("semantics")
        if "semantics" not in update and isinstance(sem_current, (dict, CitationSemantics)):
            sem_model = (
                sem_current
                if isinstance(sem_current, CitationSemantics)
                else CitationSemantics.model_validate(sem_current)
            )
            sem_patch: dict[str, Any] = {}
            if "scope" in update and update["scope"]:
                sem_patch["scope"] = update["scope"]
            if "object" in update and update["object"]:
                sem_patch["object"] = update["object"]
            if sem_patch:
                sem_model = sem_model.model_copy(update=sem_patch)
            if any(k in update for k in ("action", "sentiment", "sentiment_target")):
                # If caller patched legacy fields without providing `semantics`, rebuild consistent semantics
                inferred = infer_semantics_from_legacy_fields(
                    action=merged["action"],
                    object_text=sem_model.object,
                    scope=sem_model.scope,
                    sentiment=merged["sentiment"],
                    sentiment_target=merged.get("sentiment_target"),
                    evidence_ids=list(sem_model.evidence_ids or merged.get("sentence_ids") or []),
                    limiting_evidence_ids=list(
                        sem_model.limiting_evidence_ids or merged.get("limiting_sentence_ids") or []
                    ),
                )
                sem_model = inferred
            merged["semantics"] = sem_model
            # Clear stale legacy fields before validation so authoritative projection applies cleanly without false drift flag
            for k in ("action", "sentiment", "sentiment_target", "object", "scope"):
                if k not in update:
                    merged.pop(k, None)
        elif "semantics" in update and isinstance(update["semantics"], (dict, CitationSemantics)):
            for k in ("action", "sentiment", "sentiment_target", "object", "scope"):
                if k not in update:
                    merged.pop(k, None)
        return CandidateClaimProposal.model_validate(merged)


class SubmitAction(StrictModel):
    action: Literal["submit"] = "submit"
    version_id: str = Field(min_length=1)
    proposals: list[CandidateClaimProposal] = Field(min_length=1)


class AbstainAction(StrictModel):
    action: Literal["abstain"] = "abstain"
    unresolved_gap: str = Field(min_length=1)


AgentAction = Annotated[
    Union[
        InspectOutlineAction,
        SearchDocumentAction,
        ReadPassagesAction,
        InspectReferenceAction,
        RequestVersionAction,
        VerifyPersonAction,
        InspectVisualRegionAction,
        SubmitAction,
        AbstainAction,
    ],
    Field(discriminator="action"),
]


class ActionSelection(StrictModel):
    call: AgentAction
    observed_ids: list[str] = Field(default_factory=list)
    gap: str = ""
    reason: str = ""

    @model_validator(mode="before")
    @classmethod
    def _accept_flat_action_payload(cls, data: Any) -> Any:
        if isinstance(data, dict) and "call" not in data and "action" in data:
            outer_keys = {"observed_ids", "gap", "reason"}
            call_dict = {k: v for k, v in data.items() if k not in outer_keys}
            wrapped: dict[str, Any] = {"call": call_dict}
            for k in outer_keys:
                if k in data:
                    wrapped[k] = data[k]
            data = wrapped
        if isinstance(data, dict) and isinstance(data.get("call"), dict):
            c_obj = data["call"]
            if c_obj.get("action") == "submit" and c_obj.get("proposals") == []:
                gap_txt = (
                    str(data.get("gap") or "").strip()
                    or str(data.get("reason") or "").strip()
                    or "No verifiable in-text citation or mention of the target work found in document."
                )
                data = {
                    **data,
                    "call": {"action": "abstain", "unresolved_gap": gap_txt},
                }
        return data

    @model_validator(mode="after")
    def _backfill_reason_when_redundant(self) -> "ActionSelection":
        if self.reason and self.reason.strip():
            return self
        if isinstance(self.call, SubmitAction) and self.call.proposals:
            p0 = self.call.proposals[0]
            self.reason = (
                (p0.explanation or "").strip()
                or f"Submit {len(self.call.proposals)} proposal(s): {p0.text[:80]}"
            )
        elif isinstance(self.call, AbstainAction):
            self.reason = self.call.unresolved_gap
        else:
            self.reason = self.gap.strip() or f"Execute {self.call.action}"
        return self


L4Verdict = Literal[
    "SUPPORTED",
    "CONTRADICTED",
    "AMBIGUOUS",
    "INSUFFICIENT_CONTEXT",
    "NEEDS_EVIDENCE",
    "RESTRICT_SCOPE",
]


class NumberedRawSentence(StrictModel):
    sentence_id: str = Field(min_length=1)
    page: int = Field(ge=1)
    text: str = Field(min_length=1)


class L4DebiasedProposition(StrictModel):
    """Neutral proposition input for L4 review (no initial rationale, no author honors)."""

    proposition_id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    action: ClaimActionKind
    object: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    sentiment: SentimentKind
    sentiment_target: str | None = None
    neutral_statement: str = Field(min_length=1)
    numbered_sentences: list[NumberedRawSentence] = Field(min_length=1)
    target_in_text_markers: list[str] = Field(default_factory=list)
    target_exclusive_aliases: list[str] = Field(default_factory=list)
    non_exclusive_generic_mechanisms: list[str] = Field(default_factory=list)


class L4FalsificationResult(StrictModel):
    verdict: L4Verdict
    counterexample: str | None = None
    strongest_alternative_reading: str | None = None
    reason: str = Field(min_length=1)
    narrowed_operation: CitationOperation | None = None
    narrowed_purpose: CitationPurpose | None = None
    narrowed_clear_evaluation: bool = False
    narrowed_scope_zh: str | None = None
    narrowed_statement_zh: str | None = None


# ---------------------------------------------------------------------------
# 4. Core Business Records & Snapshot Export Contracts
# ---------------------------------------------------------------------------


class DateRange(StrictModel):
    date_from: str | None = None
    date_to: str | None = None
    date_basis: DateBasis = "unknown"


class Work(ExtensibleModel):
    work_id: str = Field(min_length=1)
    source_ids: dict[str, str] = Field(default_factory=dict)
    title: str = Field(min_length=1)
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    role: Literal["target", "citing", "candidate"] = "citing"


class WorkVersion(ExtensibleModel):
    version_id: str = Field(min_length=1)
    work_id: str = Field(min_length=1)
    version_label: str | None = None
    date_range: DateRange = Field(default_factory=DateRange)
    publication_stage: Literal["published", "preprint", "unknown"] = "unknown"
    source_url: str | None = None
    snapshot_ref: str | None = None


class Contribution(ExtensibleModel):
    contribution_id: str = Field(min_length=1)
    work_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    kind: Literal[
        "method",
        "model",
        "dataset",
        "weights",
        "protocol",
        "framework",
        "metric",
        "other",
    ] = "method"
    aliases: list[str] = Field(default_factory=list)
    generic_mechanisms: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


SampleGroup = Literal[
    "honor_lead",
    "contribution_lead",
    "remainder_random",
    "supplement",
    "dev_fixture",
]


class CitationEdge(ExtensibleModel):
    edge_id: str = Field(min_length=1)
    target_work_id: str = Field(min_length=1)
    citing_work_id: str = Field(min_length=1)
    version_ids: list[str] = Field(default_factory=list)
    sample_group: SampleGroup = "remainder_random"
    access: str = "missing"
    binding: Literal[
        "bound",
        "ambiguous",
        "suffix_excluded",
        "unbound",
        "unverified",
    ] = "unverified"
    chronology: Literal[
        "strict_post_publication",
        "post_preprint_only",
        "undetermined",
        "invalid_order",
    ] = "undetermined"
    overlap: Literal[
        "self_citation",
        "coauthor_overlap",
        "no_overlap_found",
        "unknown",
    ] = "unknown"
    review_status: Literal[
        "pending",
        "in_progress",
        "completed",
        "abstained",
        "failed",
    ] = "pending"
    stop_reason: str | None = None
    dev_contact_disclosed: bool = False
    blind_test_eligible: bool = True
    dev_contact_note: str | None = None
    identity_audit: dict[str, Any] | None = None


class EvidenceLocator(ExtensibleModel):
    kind: Literal[
        "pdf_char_range",
        "pdf_visual_region",
        "pdf_page_note",
        "web_snapshot",
        "metadata_record",
    ] = "pdf_char_range"
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    paragraph_id: str | None = None
    sentence_ids: list[str] = Field(default_factory=list)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    normalizer_version: str | None = None
    page_text_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    bbox: list[float] | None = None
    render_dpi: int | None = Field(default=None, ge=72, le=600)
    region_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    associated_caption: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _check_half_open_range(self) -> "EvidenceLocator":
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("char_start and char_end must both be set or both be None")
        if self.char_start is not None and self.char_end is not None:
            if self.char_end <= self.char_start:
                raise ValueError("Half-open slice [char_start, char_end) requires char_end > char_start")
        if self.kind == "pdf_visual_region":
            if self.page is None or not self.bbox or len(self.bbox) != 4:
                raise ValueError("pdf_visual_region requires 1-based page and 4-element bbox [x0, y0, x1, y1]")
        return self


EvidenceKind = Literal[
    "work_contribution",
    "date",
    "reference_entry",
    "body",
    "caption",
    "table",
    "footnote",
    "visual_region",
    "byline",
    "honor",
    "identity_link",
    "shared_excerpt",
]


class Evidence(ExtensibleModel):
    """Atomic evidence record. Failed fetches never construct Evidence rows."""

    evidence_id: str = Field(min_length=1)
    display_id: str | None = None
    kind: EvidenceKind
    work_id: str | None = None
    version_id: str | None = None
    source_url: str | None = None
    retrieved_at: str | None = None
    locator: EvidenceLocator
    quote: str = Field(min_length=1)
    content_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    excerpt_only: bool = False
    verified: bool = True
    excluded_reason: str | None = None
    semantic_target_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_shared_excerpt_flag(self) -> "Evidence":
        if self.kind == "shared_excerpt" and not self.excerpt_only:
            raise ValueError("Evidence with kind='shared_excerpt' must set excerpt_only=True")
        return self


VerificationVerdict = Literal[
    "PASS",
    "NEEDS_EVIDENCE",
    "NEEDS_REVIEW",
    "RESTRICT_SCOPE",
    "ABSTAIN",
    "REJECT",
    "SUPPORTED",
    "CONTRADICTED",
    "AMBIGUOUS",
    "INSUFFICIENT_CONTEXT",
]


class VerificationRecord(ExtensibleModel):
    target_object_id: str = Field(min_length=1)
    layer: Literal[
        "L1_protocol",
        "L2_source",
        "L3_attribution",
        "L4_semantic",
        "L5_publication",
    ]
    check_name: str = Field(min_length=1)
    verdict: VerificationVerdict
    reason: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    counterexample: str | None = None
    round_index: int = Field(default=1, ge=1)


RecordStatus = Literal[
    "candidate",
    "published",
    "abstained",
    "rejected",
    "withdrawn",
]


class Claim(ExtensibleModel):
    """Atomic content claim on a CitationEdge, backed by DNF `support_sets`."""

    claim_id: str = Field(min_length=1)
    edge_id: str = Field(min_length=1)
    contribution_id: str | None = None
    subject: str = Field(min_length=1)
    action: ClaimActionKind
    object: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    sentiment: SentimentKind
    sentiment_target: str | None = None
    text: str = Field(min_length=1)
    support_sets: list[list[str]] = Field(default_factory=list)
    limiting_evidence_ids: list[str] = Field(default_factory=list)
    unresolved_conflict: bool = False
    review: list[VerificationRecord] = Field(default_factory=list)
    status: RecordStatus = "candidate"
    reason: str | None = None
    raw_explanation: str | None = None
    experiment_unverified: bool = False
    semantics: CitationSemantics | None = None

    def model_copy(
        self,
        *,
        update: dict[str, Any] | None = None,
        deep: bool = False,
    ) -> "Claim":
        """Prevent `Claim.model_copy(update=...)` from bypassing `CitationSemantics` projection invariants."""
        if not update:
            return super().model_copy(deep=deep)
        copied = super().model_copy(update=update, deep=deep)
        if copied.semantics is not None and (
            set(update.keys())
            & {"semantics", "action", "sentiment", "sentiment_target", "object", "scope"}
        ):
            sem_obj = copied.semantics
            sem_patch: dict[str, Any] = {}
            if "object" in update and "semantics" not in update and copied.object != sem_obj.object:
                sem_patch["object"] = copied.object
            if "scope" in update and "semantics" not in update and copied.scope != sem_obj.scope:
                sem_patch["scope"] = copied.scope
            if sem_patch:
                sem_obj = sem_obj.model_copy(update=sem_patch)
            proj_act, proj_sent, proj_tgt = project_semantics_to_legacy_action(sem_obj)
            return super().model_copy(
                update={
                    **update,
                    "semantics": sem_obj,
                    "action": proj_act,
                    "sentiment": proj_sent,
                    "sentiment_target": proj_tgt,
                    "object": sem_obj.object,
                    "scope": sem_obj.scope,
                },
                deep=deep,
            )
        return copied


def check_claim_semantics_projection_consistency(claim: Claim) -> str | None:
    """Verify F3.4 projection invariant on `claim` (`None` if consistent, else diagnostic)."""
    if claim.semantics is None:
        return f"claim {claim.claim_id} is missing authoritative CitationSemantics"
    proj = project_semantics_to_legacy_action(claim.semantics)
    actual = (claim.action, claim.sentiment, claim.sentiment_target)
    if proj != actual:
        return (
            f"claim {claim.claim_id} violates semantics projection invariant: "
            f"projected={proj} != actual={actual}"
        )
    if claim.object != claim.semantics.object:
        return (
            f"claim {claim.claim_id} object mismatch: "
            f"claim.object={claim.object!r} != semantics.object={claim.semantics.object!r}"
        )
    if claim.scope != claim.semantics.scope:
        return (
            f"claim {claim.claim_id} scope mismatch: "
            f"claim.scope={claim.scope!r} != semantics.scope={claim.semantics.scope!r}"
        )
    return None


class PersonAttribution(ExtensibleModel):
    """Independent authorship & honor attribution for a specific `version_id`."""

    attribution_id: str = Field(min_length=1)
    edge_id: str | None = None
    person_id: str = Field(min_length=1)
    person_name: str | None = None
    version_id: str = Field(min_length=1)
    role: Literal[
        "first_author",
        "coauthor",
        "corresponding_author",
        "single_author",
        "author",
    ] = "author"
    affiliation_in_version: str | None = None
    honor: str | None = None
    awarded_at: str | None = None
    temporal_relation: Literal[
        "prior_or_concurrent",
        "subsequent_to_version",
        "unknown_award_date",
        "no_honor",
    ] = "unknown_award_date"
    text: str | None = None
    support_sets: list[list[str]] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    implies_personal_endorsement: bool = False
    review: list[VerificationRecord] = Field(default_factory=list)
    status: RecordStatus = "candidate"
    reason: str | None = None

    @model_validator(mode="after")
    def _sync_evidence_ids(self) -> "PersonAttribution":
        if self.support_sets and not self.evidence_ids:
            seen: list[str] = []
            for group in self.support_sets:
                for eid in group:
                    if eid not in seen:
                        seen.append(eid)
            self.evidence_ids = seen
        elif self.evidence_ids and not self.support_sets:
            self.support_sets = [list(self.evidence_ids)]
        return self


class ReportItem(ExtensibleModel):
    """Report statement linking approved claims, attributions, evidence, and metrics."""

    item_id: str = Field(min_length=1)
    edge_id: str | None = None
    target_work_id: str | None = None
    citing_work_id: str | None = None
    kind: Literal[
        "claim_statement",
        "attribution_statement",
        "combined_statement",
        "coverage_metric",
        "synthesis_observation",
        "limitation_notice",
    ] = "claim_statement"
    text: str = Field(min_length=1)
    claim_ids: list[str] = Field(default_factory=list)
    attribution_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    metric_ids: list[str] = Field(default_factory=list)
    support_sets: list[list[str]] = Field(default_factory=list)
    status: Literal["candidate", "published", "withdrawn", "fallback"] = "candidate"
    reason: str | None = None


class AgentEvent(ExtensibleModel):
    """Decision & audit trace record exported in `events.json`."""

    event_id: str = Field(min_length=1)
    sequence: int = Field(ge=1)
    edge_id: str | None = None
    source: Literal["model", "rule", "human"]
    observed_ids: list[str] = Field(default_factory=list)
    gap: str = ""
    action: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    result_ids: list[str] = Field(default_factory=list)
    judgment_delta: str | None = None
    cost: dict[str, Any] = Field(default_factory=dict)
    stop_reason: str | None = None
    raw_output_ref: str | None = None
    source_request_ids: list[str] = Field(default_factory=list)
    dependent_tool_call_ids: list[str] = Field(default_factory=list)


class EvidenceBundleExport(ExtensibleModel):
    """Schema for `evidence.json`."""

    study_id: str = Field(min_length=1)
    snapshot_id: str = Field(min_length=1)
    works: list[Work] = Field(default_factory=list)
    versions: list[WorkVersion] = Field(default_factory=list)
    edges: list[CitationEdge] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    attributions: list[PersonAttribution] = Field(default_factory=list)
    report_items: list[ReportItem] = Field(default_factory=list)
