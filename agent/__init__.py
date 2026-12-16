"""Scholar Citation Investigation Agent (`agent/`)."""
from .audit import (
    PdfSliceFailure,
    PdfSliceVerificationError,
    SnapshotPdfAuditResult,
    check_blind_test_isolation,
    compute_agent_source_sha256,
    verify_snapshot_pdf_slices,
)
from .metrics import (
    EdgeFactRow,
    EventBreakdownSummary,
    StratifiedFactCounts,
    StudyFactTable,
    build_edge_fact_row,
    build_study_fact_table,
    summarize_agent_events,
    summarize_fact_rows,
)
from .publication import PublicationPolicy, PublicationResult, evaluate
from .reading import build_context, read
from .review import investigate_edge, step
from .run import execute, replay, resume
from .selection import plan
from .sources import (
    ObservationBatch,
    ObservationRequest,
    ParameterOrderError,
    ScholarToolsAdapter,
    load_study_input,
    observe,
)

__all__ = [
    "EdgeFactRow",
    "EventBreakdownSummary",
    "ObservationBatch",
    "ObservationRequest",
    "ParameterOrderError",
    "PdfSliceFailure",
    "PdfSliceVerificationError",
    "PublicationPolicy",
    "PublicationResult",
    "ScholarToolsAdapter",
    "SnapshotPdfAuditResult",
    "StratifiedFactCounts",
    "StudyFactTable",
    "build_context",
    "build_edge_fact_row",
    "build_study_fact_table",
    "check_blind_test_isolation",
    "compute_agent_source_sha256",
    "evaluate",
    "execute",
    "investigate_edge",
    "load_study_input",
    "observe",
    "plan",
    "read",
    "replay",
    "resume",
    "step",
    "summarize_agent_events",
    "summarize_fact_rows",
    "verify_snapshot_pdf_slices",
]
