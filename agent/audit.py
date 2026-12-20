"""Repeatable offline PDF slice verification, source digest, and blind-set isolation (`agent/audit.py`).

Guarantees:
1. Locate cached PDFs strictly by actual file `content_sha256` (with lightweight `(path, size, mtime)` cache).
2. Parse pages `1..N` sequentially with frozen `norm-v2` (`agent.audit_norm`) for `pdf_char_range`
   evidences, skipping `pypdf` parsing on PDFs referenced only by `pdf_visual_region`.
3. Re-render `pdf_visual_region` evidences offline with `agent.parser.render_visual_region` and verify
   exact `region_sha256`.
4. Share a single `offline_network_guard()` socket firewall reused by `audit-snapshot` and `replay`.
5. Enforce citing-work-level development-contact isolation across versions for blind evaluation.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import logging
from pathlib import Path
import re
import socket
from typing import Any, Iterator, Literal, Sequence

from pydantic import Field

logging.getLogger("pypdf").setLevel(logging.ERROR)

from backend.storage import CACHE, ROOT as REPO_ROOT, RUNS as DEFAULT_OUTPUTS_DIR

from .audit_norm import (
    NORMALIZER_VERSION,
    AuditPageIndex,
    parse_pdf_audit_pages,
)
from .contracts import Evidence, EvidenceBundleExport, StrictModel
from .parser import render_visual_region
from .report import validate_snapshot_directory

DEFAULT_DEV_ISOLATION_PATH = REPO_ROOT / "agent" / "config" / "dev_isolation_manifest.json"

PdfSliceErrorKind = Literal[
    "missing_content_sha256",
    "cache_missing",
    "content_sha256_mismatch",
    "pdf_unreadable",
    "page_out_of_range",
    "normalizer_version_mismatch",
    "page_hash_mismatch",
    "slice_bounds_error",
    "quote_slice_mismatch",
    "visual_region_bounds_error",
    "visual_region_hash_mismatch",
]

# Lightweight process-level cache: (resolved_path, size_bytes, mtime_ns) -> sha256
_PDF_SHA_STAT_CACHE: dict[tuple[str, int, int], str] = {}


class PdfSliceFailure(StrictModel):
    evidence_id: str
    display_id: str | None = None
    kind: str
    error_kind: PdfSliceErrorKind
    detail: str


class PdfSliceVerificationError(ValueError):
    """Raised when one or more PDF evidences fail offline slice/visual verification."""

    def __init__(self, message: str, *, failures: Sequence[PdfSliceFailure] = ()) -> None:
        super().__init__(message)
        self.failures: list[PdfSliceFailure] = list(failures)


class SnapshotPdfAuditResult(StrictModel):
    study_id: str
    snapshot_id: str
    offline_enforced: bool = True
    manifest_valid: bool = True
    unique_pdfs_referenced: int = 0
    unique_pdfs_verified: int = 0
    total_pages_parsed: int = 0
    total_pdf_evidences: int = 0
    verified_pdf_evidences: int = 0
    verified_by_kind: dict[str, int] = Field(default_factory=dict)
    failures: list[PdfSliceFailure] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.manifest_valid and len(self.failures) == 0


@contextmanager
def offline_network_guard(enabled: bool = True, *, message: str = "Network access is strictly prohibited offline") -> Iterator[None]:
    """Socket & DNS firewall blocking outbound connections while allowing local UNIX domain fds."""
    if not enabled:
        yield
        return

    orig_sock = socket.socket
    orig_conn = socket.create_connection
    orig_addr = socket.getaddrinfo
    af_unix = getattr(socket, "AF_UNIX", None)

    def _blocked_net(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError(message)

    class _OfflineSocket(orig_sock):  # type: ignore[misc]
        def __init__(
            self,
            family: int = -1,
            type: int = -1,
            proto: int = -1,
            fileno: int | None = None,
        ) -> None:
            eff_family = socket.AF_INET if family == -1 else family
            if af_unix is not None and eff_family == af_unix and fileno is not None:
                super().__init__(family, type, proto, fileno)
                return
            _blocked_net(family, type, proto, fileno)

        def connect(self, address: Any) -> None:
            _blocked_net(address)

        def connect_ex(self, address: Any) -> int:
            _blocked_net(address)
            return 1

    socket.socket = _OfflineSocket  # type: ignore[assignment]
    socket.create_connection = _blocked_net  # type: ignore[assignment]
    socket.getaddrinfo = _blocked_net  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket = orig_sock  # type: ignore[assignment]
        socket.create_connection = orig_conn  # type: ignore[assignment]
        socket.getaddrinfo = orig_addr  # type: ignore[assignment]


def compute_agent_source_sha256(
    repo_root: Path | str = REPO_ROOT,
) -> tuple[str, dict[str, str]]:
    """Compute a deterministic SHA-256 over canonical `agent/*.py`, `agent/config/*.json`, `agent/templates/*.j2`."""
    root = Path(repo_root)
    agent_dir = root / "agent"
    files = sorted(
        [
            *(p for p in agent_dir.glob("*.py") if not p.name.startswith(".")),
            *(p for p in (agent_dir / "config").rglob("*.json") if p.is_file() and not p.name.startswith(".")),
            *(
                p
                for p in (agent_dir / "templates").glob("*.j2")
                if (agent_dir / "templates").is_dir() and not p.name.startswith(".")
            ),
        ],
        key=lambda p: p.relative_to(root).as_posix(),
    )
    per_file: dict[str, str] = {}
    for fpath in files:
        rel = fpath.relative_to(root).as_posix()
        per_file[rel] = hashlib.sha256(fpath.read_bytes()).hexdigest()
    joined = "\n".join(f"{rel}:{sha}" for rel, sha in per_file.items())
    return hashlib.sha256(joined.encode("utf-8")).hexdigest(), per_file


def _sha256_pdf_file(pdf_path: Path) -> str | None:
    st = pdf_path.stat()
    key = (str(pdf_path.resolve()), st.st_size, st.st_mtime_ns)
    cached = _PDF_SHA_STAT_CACHE.get(key)
    if cached is not None:
        return cached
    raw = pdf_path.read_bytes()
    if not raw.startswith(b"%PDF-"):
        return None
    sha = hashlib.sha256(raw).hexdigest()
    _PDF_SHA_STAT_CACHE[key] = sha
    return sha


def index_pdf_cache_by_sha256(cache_dir: Path | str = CACHE) -> dict[str, Path]:
    """Index all readable PDF files in `cache_dir` (and nested subdirs) by actual byte `content_sha256`."""
    cdir = Path(cache_dir)
    if not cdir.is_dir():
        return {}
    by_sha: dict[str, Path] = {}
    for pdf_path in sorted(cdir.rglob("*.pdf")):
        if not pdf_path.is_file():
            continue
        try:
            sha = _sha256_pdf_file(pdf_path)
        except OSError:
            continue
        if sha:
            by_sha.setdefault(sha, pdf_path)
    return by_sha


def _verify_pdf_file_hash(ev: Evidence, pdf_path: Path) -> PdfSliceFailure | None:
    if not ev.content_sha256:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="missing_content_sha256",
            detail=f"{ev.locator.kind} evidence is missing content_sha256",
        )
    if not pdf_path.is_file():
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="cache_missing",
            detail=f"PDF file does not exist: {pdf_path.name}",
        )
    try:
        actual_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    except OSError as exc:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="pdf_unreadable",
            detail=str(exc),
        )
    if actual_sha != ev.content_sha256:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="content_sha256_mismatch",
            detail=f"expected={ev.content_sha256}, actual={actual_sha}",
        )
    return None


def parse_pdf_full_document(
    pdf_path: Path | str,
    *,
    expected_content_sha256: str | None = None,
    normalizer_version: str = NORMALIZER_VERSION,
    version_id: str | None = None,
    work_id: str = "W0000000000",
    source_url: str | None = None,
) -> AuditPageIndex:
    """Read a PDF file, verify byte `content_sha256`, and parse pages `1..N` sequentially (`norm-v2`)."""
    path = Path(pdf_path)
    raw_bytes = path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if expected_content_sha256 is not None and actual_sha != expected_content_sha256:
        raise PdfSliceVerificationError(
            f"PDF content_sha256 mismatch for {path.name}: expected {expected_content_sha256}, got {actual_sha}",
            failures=[
                PdfSliceFailure(
                    evidence_id=f"pdf:{path.name}",
                    kind="pdf_file",
                    error_kind="content_sha256_mismatch",
                    detail=f"expected={expected_content_sha256}, actual={actual_sha}",
                )
            ],
        )
    if not raw_bytes.startswith(b"%PDF-"):
        raise ValueError(f"Not a valid PDF header: {path.name}")
    return parse_pdf_audit_pages(
        path,
        work_id=work_id,
        version_id=version_id or f"audit:{actual_sha[:16]}",
        source_url=source_url,
        normalizer_version=normalizer_version,
    )


def verify_pdf_evidence_against_doc(
    ev: Evidence,
    doc: AuditPageIndex,
) -> PdfSliceFailure | None:
    """Verify a single `pdf_char_range` `Evidence` against a whole-document `AuditPageIndex`."""
    loc = ev.locator
    if loc.kind != "pdf_char_range":
        return None
    if not ev.content_sha256:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="missing_content_sha256",
            detail="pdf_char_range evidence is missing content_sha256",
        )
    if doc.content_sha256 != ev.content_sha256:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="content_sha256_mismatch",
            detail=f"evidence={ev.content_sha256} vs parsed_doc={doc.content_sha256}",
        )
    if loc.normalizer_version is not None and loc.normalizer_version != doc.normalizer_version:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="normalizer_version_mismatch",
            detail=f"evidence={loc.normalizer_version} vs doc={doc.normalizer_version}",
        )
    if loc.page is None or loc.page < 1 or loc.page > len(doc.pages):
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="page_out_of_range",
            detail=f"locator.page={loc.page} outside 1..{len(doc.pages)}",
        )

    page_snap = doc.page_by_num(loc.page)
    if page_snap is None:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="page_out_of_range",
            detail=f"page {loc.page} missing in parsed pages",
        )
    if not loc.page_text_sha256 or page_snap.text_sha256 != loc.page_text_sha256:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="page_hash_mismatch",
            detail=f"page {loc.page} text_sha256 mismatch: expected {loc.page_text_sha256}, got {page_snap.text_sha256}",
        )
    if loc.char_start is None or loc.char_end is None:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="slice_bounds_error",
            detail="char_start or char_end is None on pdf_char_range locator",
        )

    page_len = len(page_snap.normalized_page_text)
    if not (0 <= loc.char_start < loc.char_end <= page_len):
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="slice_bounds_error",
            detail=f"invalid slice [{loc.char_start}, {loc.char_end}) on page {loc.page} of length {page_len}",
        )

    actual_slice = page_snap.normalized_page_text[loc.char_start : loc.char_end]
    if actual_slice != ev.quote:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="quote_slice_mismatch",
            detail=(
                f"page {loc.page} [{loc.char_start}, {loc.char_end}) slice mismatch: "
                f"expected {ev.quote[:80]!r}, got {actual_slice[:80]!r}"
            ),
        )
    return None


def verify_pdf_visual_region_against_file(
    ev: Evidence,
    pdf_path: Path | str,
) -> PdfSliceFailure | None:
    """Re-render a `pdf_visual_region` evidence offline from `pdf_path` and verify `region_sha256`."""
    loc = ev.locator
    if loc.kind != "pdf_visual_region":
        return None
    if not loc.region_sha256:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="visual_region_hash_mismatch",
            detail="pdf_visual_region locator is missing region_sha256",
        )
    if loc.page is None or not loc.bbox or len(loc.bbox) != 4:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="visual_region_bounds_error",
            detail=f"invalid page={loc.page} or bbox={loc.bbox}",
        )
    path = Path(pdf_path)
    hash_fail = _verify_pdf_file_hash(ev, path)
    if hash_fail is not None:
        return hash_fail

    try:
        _png, rerendered_loc = render_visual_region(
            path,
            page=loc.page,
            bbox=loc.bbox,
            dpi=loc.render_dpi or 150,
            associated_caption=loc.associated_caption,
        )
    except ValueError as exc:
        err_kind: PdfSliceErrorKind = (
            "page_out_of_range" if "out of range" in str(exc).lower() else "visual_region_bounds_error"
        )
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind=err_kind,
            detail=str(exc),
        )
    except Exception as exc:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="pdf_unreadable",
            detail=f"{type(exc).__name__}: {exc}",
        )

    if rerendered_loc.region_sha256 != loc.region_sha256:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="visual_region_hash_mismatch",
            detail=(
                f"page {loc.page} bbox={loc.bbox} dpi={loc.render_dpi or 150} region_sha256 mismatch: "
                f"expected={loc.region_sha256}, got={rerendered_loc.region_sha256}"
            ),
        )
    return None


def verify_pdf_evidence_against_file(
    ev: Evidence,
    pdf_path: Path | str,
) -> PdfSliceFailure | None:
    if ev.locator.kind == "pdf_visual_region":
        return verify_pdf_visual_region_against_file(ev, pdf_path)
    if ev.locator.kind != "pdf_char_range":
        return None
    path = Path(pdf_path)
    hash_fail = _verify_pdf_file_hash(ev, path)
    if hash_fail is not None:
        return hash_fail
    try:
        doc = parse_pdf_full_document(path, expected_content_sha256=ev.content_sha256)
    except Exception as exc:
        return PdfSliceFailure(
            evidence_id=ev.evidence_id,
            display_id=ev.display_id,
            kind=ev.kind,
            error_kind="pdf_unreadable",
            detail=f"{type(exc).__name__}: {exc}",
        )
    return verify_pdf_evidence_against_doc(ev, doc)


def verify_snapshot_pdf_slices(
    study_id: str,
    snapshot_id: str,
    *,
    output_root: Path | str = DEFAULT_OUTPUTS_DIR,
    cache_dir: Path | str = CACHE,
    explicit_pdf_by_sha: dict[str, Path] | None = None,
    parsed_doc_cache: dict[str, AuditPageIndex] | None = None,
    strict: bool = True,
    offline: bool = True,
) -> SnapshotPdfAuditResult:
    """Verify every PDF text-slice & visual-region evidence in a frozen snapshot strictly offline."""
    snap_dir = Path(output_root) / study_id / "agent" / snapshot_id
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"Snapshot directory not found: {snap_dir}")

    with offline_network_guard(offline, message="Network access is strictly prohibited during PDF slice audit"):
        manifest = validate_snapshot_directory(snap_dir)
        ev_raw = json.loads((snap_dir / "evidence.json").read_text(encoding="utf-8"))
        bundle = EvidenceBundleExport.model_validate(ev_raw)

        all_evidence = list(bundle.evidence)
        if "exploration.json" in manifest.get("sidecar_files", {}):
            extra = json.loads((snap_dir / "exploration.json").read_text(encoding="utf-8"))
            all_evidence.extend(Evidence.model_validate(ev) for item in extra["results"]
                                for ev in item.get("evidence", []))
        pdf_evidences = [
            ev
            for ev in all_evidence
            if ev.locator.kind in {"pdf_char_range", "pdf_visual_region"}
        ]
        sha_map = (
            dict(explicit_pdf_by_sha)
            if explicit_pdf_by_sha is not None
            else index_pdf_cache_by_sha256(cache_dir)
        )

        # Only parse `pypdf` pages for PDFs that actually have `pdf_char_range` evidences!
        text_shas = {
            ev.content_sha256
            for ev in pdf_evidences
            if ev.content_sha256 and ev.locator.kind == "pdf_char_range"
        }
        unique_shas = sorted({ev.content_sha256 for ev in pdf_evidences if ev.content_sha256})

        failures: list[PdfSliceFailure] = []
        parsed_docs: dict[str, AuditPageIndex] = {}
        verified_pdf_shas: set[str] = set()
        pdf_errors: dict[str, tuple[PdfSliceErrorKind, str]] = {}
        total_pages = 0

        for sha in unique_shas:
            pdf_file = sha_map.get(sha)
            if pdf_file is None or not Path(pdf_file).is_file():
                pdf_errors[sha] = (
                    "cache_missing",
                    f"No cached PDF in {Path(cache_dir).name} with content_sha256={sha}",
                )
                continue
            if sha not in text_shas:
                # Visual-only PDF: verify hash once without parsing all text pages via pypdf
                try:
                    actual_sha = hashlib.sha256(Path(pdf_file).read_bytes()).hexdigest()
                    if actual_sha != sha:
                        pdf_errors[sha] = (
                            "content_sha256_mismatch",
                            f"expected={sha}, actual={actual_sha}",
                        )
                    else:
                        verified_pdf_shas.add(sha)
                except OSError as exc:
                    pdf_errors[sha] = ("pdf_unreadable", str(exc))
                continue

            try:
                if parsed_doc_cache is not None and sha in parsed_doc_cache:
                    actual_sha = hashlib.sha256(Path(pdf_file).read_bytes()).hexdigest()
                    if actual_sha != sha:
                        raise PdfSliceVerificationError(
                            f"PDF content_sha256 mismatch for {Path(pdf_file).name}",
                            failures=[
                                PdfSliceFailure(
                                    evidence_id=f"pdf:{Path(pdf_file).name}",
                                    kind="pdf_file",
                                    error_kind="content_sha256_mismatch",
                                    detail=f"expected={sha}, actual={actual_sha}",
                                )
                            ],
                        )
                    doc = parsed_doc_cache[sha]
                else:
                    doc = parse_pdf_full_document(pdf_file, expected_content_sha256=sha)
                    if parsed_doc_cache is not None:
                        parsed_doc_cache[sha] = doc
                parsed_docs[sha] = doc
                verified_pdf_shas.add(sha)
                total_pages += len(doc.pages)
            except PdfSliceVerificationError as exc:
                ek = exc.failures[0].error_kind if exc.failures else "content_sha256_mismatch"
                pdf_errors[sha] = (ek, str(exc))
            except Exception as exc:
                pdf_errors[sha] = ("pdf_unreadable", f"{type(exc).__name__}: {exc}")

        verified_counts: Counter[str] = Counter()
        for ev in pdf_evidences:
            if not ev.content_sha256:
                failures.append(
                    PdfSliceFailure(
                        evidence_id=ev.evidence_id,
                        display_id=ev.display_id,
                        kind=ev.kind,
                        error_kind="missing_content_sha256",
                        detail=f"{ev.locator.kind} evidence is missing content_sha256",
                    )
                )
                continue
            if ev.content_sha256 in pdf_errors:
                ek, detail = pdf_errors[ev.content_sha256]
                failures.append(
                    PdfSliceFailure(
                        evidence_id=ev.evidence_id,
                        display_id=ev.display_id,
                        kind=ev.kind,
                        error_kind=ek,
                        detail=detail,
                    )
                )
                continue

            if ev.locator.kind == "pdf_visual_region":
                fail = verify_pdf_visual_region_against_file(ev, sha_map[ev.content_sha256])
            else:
                fail = verify_pdf_evidence_against_doc(ev, parsed_docs[ev.content_sha256])
            if fail is not None:
                failures.append(fail)
            else:
                verified_counts[ev.kind] += 1

        result = SnapshotPdfAuditResult(
            study_id=study_id,
            snapshot_id=snapshot_id,
            offline_enforced=offline,
            manifest_valid=True,
            unique_pdfs_referenced=len(unique_shas),
            unique_pdfs_verified=len(verified_pdf_shas),
            total_pages_parsed=total_pages,
            total_pdf_evidences=len(pdf_evidences),
            verified_pdf_evidences=sum(verified_counts.values()),
            verified_by_kind=dict(verified_counts),
            failures=failures,
        )
        if strict and failures:
            summary = "; ".join(f"{f.evidence_id}({f.error_kind}:{f.detail})" for f in failures[:5])
            raise PdfSliceVerificationError(
                f"Snapshot {study_id}/{snapshot_id} failed PDF slice verification "
                f"({len(failures)}/{len(pdf_evidences)} failed): {summary}",
                failures=failures,
            )
        return result


# ---------------------------------------------------------------------------
# Development-Contact & Blind-Test Isolation Helpers
# ---------------------------------------------------------------------------


def _compact_title(title: str | None) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", (title or "").lower())


_ARXIV_BASE_RE = re.compile(r"(?<![0-9a-z])(\d{4}\.\d{4,5})(?:v\d+)?(?![0-9])", re.IGNORECASE)
_STANDALONE_ARXIV_RE = re.compile(r"^(\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)
_OPENALEX_WORK_RE = re.compile(r"^w\d+$", re.IGNORECASE)


def _is_explicit_arxiv_identifier(raw_lower: str, stripped_lower: str) -> bool:
    if "arxiv" in raw_lower:
        return True
    if raw_lower.startswith(("10.", "doi:", "https://doi.org/", "http://doi.org/")):
        return False
    return bool(_STANDALONE_ARXIV_RE.fullmatch(stripped_lower))


def _extract_canonical_work_tokens(
    *,
    work_id: str | None = None,
    doi: str | None = None,
    identifiers: Sequence[str] = (),
) -> set[str]:
    tokens: set[str] = set()
    if work_id and work_id.strip():
        wid = work_id.strip().lower().removeprefix("https://openalex.org/")
        tokens.add(wid)
        if _OPENALEX_WORK_RE.fullmatch(wid):
            tokens.add(f"openalex:{wid}")
    for raw in [*(identifiers or []), *([doi] if doi else [])]:
        if not raw:
            continue
        raw_low = raw.strip().lower()
        low = raw_low
        namespace: str | None = None
        for pfx, ns in (
            ("https://openalex.org/", "openalex"),
            ("https://doi.org/", "doi"),
            ("http://doi.org/", "doi"),
            ("doi:", "doi"),
            ("https://arxiv.org/pdf/", "arxiv"),
            ("http://arxiv.org/pdf/", "arxiv"),
            ("https://arxiv.org/abs/", "arxiv"),
            ("http://arxiv.org/abs/", "arxiv"),
            ("arxiv:", "arxiv"),
            ("https://aclanthology.org/", "acl"),
            ("http://aclanthology.org/", "acl"),
            ("acl:", "acl"),
            ("isca:", "isca"),
        ):
            if low.startswith(pfx):
                low = low[len(pfx) :]
                namespace = ns
                break
        low = low.removesuffix(".pdf").rstrip("/")
        if not low:
            continue
        if namespace is None:
            if low.startswith("10.") and "/" in low:
                namespace = "doi"
            elif _OPENALEX_WORK_RE.fullmatch(low):
                namespace = "openalex"
        tokens.add(low)
        if namespace in {"openalex", "doi", "acl", "isca"}:
            tokens.add(f"{namespace}:{low}")
        if _is_explicit_arxiv_identifier(raw_low, low):
            for am in _ARXIV_BASE_RE.finditer(low if "arxiv" not in raw_low else raw_low):
                tokens.add(f"arxiv_base:{am.group(1)}")
    return tokens


def load_dev_isolation_manifest(path: Path | str = DEFAULT_DEV_ISOLATION_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_blind_test_isolation(
    *,
    citing_work_id: str | None = None,
    title: str | None = None,
    doi: str | None = None,
    identifiers: Sequence[str] = (),
    strict_exclude_historical_run: bool = False,
    manifest_path: Path | str = DEFAULT_DEV_ISOLATION_PATH,
) -> tuple[bool, str | None]:
    """Return `(blind_test_eligible, exclusion_reason)` for a citing work across all its versions."""
    manifest = load_dev_isolation_manifest(manifest_path)
    probe_tokens = _extract_canonical_work_tokens(work_id=citing_work_id, doi=doi, identifiers=identifiers)
    probe_title = _compact_title(title)
    probe_haystack = " ".join([citing_work_id or "", doi or "", *identifiers]).lower()

    for entry in manifest.get("mandatory_blind_exclusions", []):
        entry_tokens = _extract_canonical_work_tokens(
            identifiers=[*(entry.get("citing_work_ids") or []), *(entry.get("identifiers") or [])]
        )
        entry_title = _compact_title(entry.get("title"))
        raw_needles = [str(x).lower() for x in (entry.get("identifiers") or []) if len(str(x).strip()) >= 6]
        if (
            (probe_tokens & entry_tokens)
            or (probe_title and len(probe_title) >= 18 and probe_title == entry_title)
            or any(n in probe_haystack for n in raw_needles)
        ):
            return False, f"mandatory_dev_exclusion:{entry['isolation_id']}:{entry['reason']}"

    if strict_exclude_historical_run:
        for snap_key in ("historical_dev_run_snapshot", "t8_dev_inspected_run_snapshot"):
            hist = manifest.get(snap_key) or {}
            for item in hist.get("citing_works") or []:
                item_tokens = _extract_canonical_work_tokens(
                    work_id=item.get("citing_work_id"),
                    identifiers=item.get("identifiers") or [],
                )
                item_title = _compact_title(item.get("title"))
                if (probe_tokens & item_tokens) or (
                    probe_title and len(probe_title) >= 18 and probe_title == item_title
                ):
                    return False, f"historical_dev_run_exclusion:{hist.get('study_id')}:{item.get('citing_work_id')}"

    return True, None
