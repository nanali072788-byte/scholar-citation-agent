"""Scholar Citation Investigation Agent (`agent/`)."""
from .audit import (
    PdfSliceFailure,
    PdfSliceVerificationError,
    SnapshotPdfAuditResult,
    check_blind_test_isolation,
    compute_agent_source_sha256,
    verify_snapshot_pdf_slices,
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
    "ObservationBatch",
    "ObservationRequest",
    "ParameterOrderError",
    "PdfSliceFailure",
    "PdfSliceVerificationError",
    "PublicationPolicy",
    "PublicationResult",
    "ScholarToolsAdapter",
    "SnapshotPdfAuditResult",
    "build_context",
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
    "verify_snapshot_pdf_slices",
]
