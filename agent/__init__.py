"""Scholarly Citation Investigation Agent (Layer B) — Clean Native Tool-Calling Architecture."""
from __future__ import annotations

from .audit import (
    PdfSliceVerificationError,
    SnapshotPdfAuditResult,
    check_blind_test_isolation,
    compute_agent_source_sha256,
    verify_snapshot_pdf_slices,
)
from .contracts import (
    AgentEvent,
    CitationEdge,
    CitationEvaluation,
    CitationSemantics,
    Claim,
    Contribution,
    DocumentSnapshot,
    Evidence,
    EvidenceBundleExport,
    EvidenceLocator,
    PersonAttribution,
    ReportItem,
    StudyInputContract,
    Work,
    WorkVersion,
    project_semantics_to_legacy,
)
from .publication import PublicationPolicy, PublicationResult, evaluate
from .report import SnapshotValidationError, export_frozen_snapshot, validate_snapshot_directory
from .run import ReplayVerificationResult, StudyRunSummary, execute, replay, resume
from .sources import load_study_input

__all__ = [
    "AgentEvent",
    "CitationEdge",
    "CitationEvaluation",
    "CitationSemantics",
    "Claim",
    "Contribution",
    "DocumentSnapshot",
    "Evidence",
    "EvidenceBundleExport",
    "EvidenceLocator",
    "PdfSliceVerificationError",
    "PersonAttribution",
    "PublicationPolicy",
    "PublicationResult",
    "ReplayVerificationResult",
    "ReportItem",
    "SnapshotPdfAuditResult",
    "SnapshotValidationError",
    "StudyInputContract",
    "StudyRunSummary",
    "Work",
    "WorkVersion",
    "check_blind_test_isolation",
    "compute_agent_source_sha256",
    "evaluate",
    "execute",
    "export_frozen_snapshot",
    "load_study_input",
    "project_semantics_to_legacy",
    "replay",
    "resume",
    "validate_snapshot_directory",
    "verify_snapshot_pdf_slices",
]
