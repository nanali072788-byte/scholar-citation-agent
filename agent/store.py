"""SQLite thin transactional store for budget pre-deduction, request ledger, and edge states.

Design invariants:
1. Thin tables storing validated Pydantic JSON payloads + indexed lookup keys.
2. Two-phase short transactions around every external LLM call:
   - Tx 1 (`reserve_llm_request`): check budget (respecting reserved L4 & synthesis pools),
     reuse `completed` responses, halt on `in_flight` / `needs_reconciliation` (never silently
     double-pay after an interrupt), pre-deduct budget, and persist redacted request as `in_flight`.
   - Outside Tx: perform async network call.
   - Tx 2 (`settle_llm_request`): release pre-deduction, commit actual usage, raw response JSON,
     `AgentEvent`, and updated edge state atomically.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Literal

from pydantic import Field

from .schemas import AgentEvent, BudgetConfig, StrictModel, StudyInputContract

_SECRET_PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}"),
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def redact_sensitive_obj(
    obj: Any,
    *,
    extra_secrets: tuple[str, ...] = (),
) -> Any:
    """Recursively scrub API keys, Bearer tokens, and authorization headers."""
    if isinstance(obj, str):
        out = obj
        for secret in extra_secrets:
            if secret and len(secret) >= 6 and secret in out:
                out = out.replace(secret, "[REDACTED_KEY]")
        for pat in _SECRET_PATTERNS:
            out = pat.sub("[REDACTED_TOKEN]", out)
        return out
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if str(k).lower() in {
                "authorization",
                "api_key",
                "x-api-key",
                "openai_api_key",
                "llm_api_key",
            }:
                cleaned[k] = "[REDACTED_HEADER]"
            else:
                cleaned[k] = redact_sensitive_obj(v, extra_secrets=extra_secrets)
        return cleaned
    if isinstance(obj, list):
        return [redact_sensitive_obj(x, extra_secrets=extra_secrets) for x in obj]
    return obj


def make_request_key(
    *,
    study_id: str,
    edge_id: str | None,
    step_id: str,
    role: str,
    model_name: str,
    messages: list[dict[str, Any]],
    attempt_tag: str = "primary",
    isolation_meta: dict[str, Any] | None = None,
) -> str:
    payload = {
        "study_id": study_id,
        "edge_id": edge_id or "__global__",
        "step_id": step_id,
        "role": role,
        "model_name": model_name,
        "attempt_tag": attempt_tag,
        "isolation_meta": isolation_meta or {},
        "messages": messages,
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return f"{study_id}:{edge_id or '__global__'}:{step_id}:{role}:{attempt_tag}:{digest[:24]}"


RequestRole = Literal[
    "explorer",
    "l4_falsifier",
    "person_verifier",
    "visual_verifier",
    "report_synthesizer",
    "gateway_probe",
]

AttemptKind = Literal[
    "academic_step",
    "format_repair",
    "l4_review",
    "person_check",
    "visual_check",
    "report_synthesis",
    "transport_retry",
]

LedgerStatus = Literal[
    "pending",
    "in_flight",
    "response_archived",
    "completed",
    "failed_settled",
    "needs_reconciliation",
]


class BudgetSnapshot(StrictModel):
    reserved_requests: int = 0
    used_requests: int = 0
    reserved_input_tokens: int = 0
    used_input_tokens: int = 0
    reserved_output_tokens: int = 0
    used_output_tokens: int = 0
    used_fulltext_fetches: int = 0
    used_external_queries: int = 0


class StoredLLMRequest(StrictModel):
    request_key: str
    study_id: str
    edge_id: str | None = None
    step_id: str
    role: str
    attempt_kind: str
    status: LedgerStatus
    model_name: str
    params: dict[str, Any] = Field(default_factory=dict)
    redacted_request: dict[str, Any] = Field(default_factory=dict)
    raw_response: dict[str, Any] | None = None
    outcome_kind: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    error_text: str | None = None


class ReservationOutcome(StrictModel):
    action: Literal[
        "proceed",
        "reuse_completed",
        "reuse_failed_settled",
        "halt_unknown_in_flight",
        "budget_exhausted",
    ]
    request_key: str
    reason: str | None = None
    existing_record: StoredLLMRequest | None = None


class StoredToolExecution(StrictModel):
    """Tier-2 persistent tool execution record in `tool_executions` correlated to `llm_requests`."""

    tool_call_id: str
    study_id: str
    edge_id: str | None = None
    version_id: str | None = None
    source_request_key: str | None = None
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    returned_material_ids: list[str] = Field(default_factory=list)
    estimated_tokens: int = 0
    status: Literal["ok", "invalid_arg", "disabled", "error"] = "ok"
    error_text: str | None = None
    created_at: str = ""


class EdgeBudgetExhaustedError(RuntimeError):
    """Raised when an investigation edge exhausts its shared per-edge or study-wide hard budget."""


class EdgeBudgetController:
    """Single shared per-edge hard budget controller across exploration, follow-up, repair, vision, & L4."""

    def __init__(
        self,
        *,
        study_id: str,
        edge_id: str,
        version_id: str,
        max_rounds: int = 6,
        max_explorer_requests: int = 6,
        max_l4_requests: int = 8,
        max_transport_retries_per_edge: int = 12,
    ) -> None:
        self.study_id = study_id
        self.edge_id = edge_id
        self.version_id = version_id
        self.max_rounds = max(1, int(max_rounds))
        self.max_explorer_requests = max(1, int(max_explorer_requests))
        self.max_l4_requests = max(0, int(max_l4_requests))
        self.max_transport_retries_per_edge = max(0, int(max_transport_retries_per_edge))
        self.explorer_requests_used = 0
        self.followup_requests_used = 0
        self.format_repair_requests_used = 0
        self.vision_requests_used = 0
        self.l4_requests_used = 0
        self.transport_retries_used = 0
        self.prompt_tokens_used = 0
        self.completion_tokens_used = 0
        self.tool_seq = 0
        self.round_index = 1
        self.in_followup_round = False
        self.last_request_key: str | None = None
        self.round_request_keys: list[str] = []
        self.round_tool_call_ids: list[str] = []
        self.all_request_keys: list[str] = []
        self.all_tool_call_ids: list[str] = []

    @property
    def remaining_explorer_requests(self) -> int:
        return max(
            0,
            self.max_explorer_requests
            - self.explorer_requests_used
            - self.vision_requests_used,
        )

    @property
    def remaining_l4_requests(self) -> int:
        return max(0, self.max_l4_requests - self.l4_requests_used)

    def switch_version(self, new_version_id: str) -> None:
        """Update active version ID without resetting any already-consumed budget counters."""
        self.version_id = new_version_id

    def advance_round(self, *, is_followup: bool = False) -> None:
        self.round_index += 1
        self.in_followup_round = is_followup
        self.round_request_keys = []
        self.round_tool_call_ids = []

    def check_can_consume(
        self,
        role: RequestRole,
        *,
        attempt_kind: AttemptKind = "academic_step",
    ) -> str | None:
        """Return diagnostic string if per-edge budget is exhausted for `(role, attempt_kind)`, else `None`."""
        if attempt_kind == "transport_retry":
            if self.transport_retries_used >= self.max_transport_retries_per_edge:
                return (
                    f"Edge {self.edge_id} exhausted transport retry cap "
                    f"({self.max_transport_retries_per_edge})"
                )
            return None
        if role == "l4_falsifier":
            if self.remaining_l4_requests <= 0:
                return (
                    f"Edge {self.edge_id} exhausted L4 review budget ({self.max_l4_requests})"
                )
            return None
        if role == "visual_verifier":
            if self.remaining_explorer_requests <= 0:
                return (
                    f"Edge {self.edge_id} exhausted shared explorer+vision budget "
                    f"({self.max_explorer_requests})"
                )
            return None
        if self.remaining_explorer_requests <= 0:
            return (
                f"Edge {self.edge_id} exhausted shared explorer budget "
                f"({self.max_explorer_requests})"
            )
        return None

    def check_and_consume(
        self,
        role: RequestRole,
        *,
        request_key: str,
        attempt_kind: AttemptKind = "academic_step",
    ) -> None:
        err = self.check_can_consume(role, attempt_kind=attempt_kind)
        if err is not None:
            raise EdgeBudgetExhaustedError(err)

        if attempt_kind == "transport_retry":
            self.transport_retries_used += 1
        elif role == "l4_falsifier":
            self.l4_requests_used += 1
            if attempt_kind == "format_repair":
                self.format_repair_requests_used += 1
        elif role == "visual_verifier":
            self.vision_requests_used += 1
        else:
            self.explorer_requests_used += 1
            if attempt_kind == "format_repair":
                self.format_repair_requests_used += 1
            elif self.in_followup_round:
                self.followup_requests_used += 1

        self.last_request_key = request_key
        if request_key not in self.round_request_keys:
            self.round_request_keys.append(request_key)
        if request_key not in self.all_request_keys:
            self.all_request_keys.append(request_key)

    def record_token_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens_used += max(0, int(prompt_tokens))
        self.completion_tokens_used += max(0, int(completion_tokens))

    def next_tool_call_id(self) -> str:
        self.tool_seq += 1
        tc_id = f"{self.study_id}:{self.edge_id}:{self.version_id}:r{self.round_index}:tc{self.tool_seq:03d}"
        self.round_tool_call_ids.append(tc_id)
        self.all_tool_call_ids.append(tc_id)
        return tc_id

    def snapshot_current_round_links(self) -> tuple[list[str], list[str]]:
        reqs = list(self.round_request_keys) or (
            [self.last_request_key] if self.last_request_key else []
        )
        tools = list(self.round_tool_call_ids)
        return reqs, tools

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "study_id": self.study_id,
            "edge_id": self.edge_id,
            "active_version_id": self.version_id,
            "max_rounds": self.max_rounds,
            "rounds_reached": self.round_index,
            "max_explorer_requests": self.max_explorer_requests,
            "explorer_requests_used": self.explorer_requests_used,
            "followup_requests_used": self.followup_requests_used,
            "format_repair_requests_used": self.format_repair_requests_used,
            "vision_requests_used": self.vision_requests_used,
            "remaining_explorer_requests": self.remaining_explorer_requests,
            "max_l4_requests": self.max_l4_requests,
            "l4_requests_used": self.l4_requests_used,
            "remaining_l4_requests": self.remaining_l4_requests,
            "transport_retries_used": self.transport_retries_used,
            "prompt_tokens_used": self.prompt_tokens_used,
            "completion_tokens_used": self.completion_tokens_used,
            "tool_calls_executed": self.tool_seq,
        }


class StudyStore:
    """SQLite persistence & budget ledger for a study directory."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS studies (
                    study_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    input_contract_json TEXT NOT NULL,
                    budget_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS budget_ledger (
                    study_id TEXT PRIMARY KEY,
                    reserved_requests INTEGER NOT NULL DEFAULT 0,
                    used_requests INTEGER NOT NULL DEFAULT 0,
                    reserved_input_tokens INTEGER NOT NULL DEFAULT 0,
                    used_input_tokens INTEGER NOT NULL DEFAULT 0,
                    reserved_output_tokens INTEGER NOT NULL DEFAULT 0,
                    used_output_tokens INTEGER NOT NULL DEFAULT 0,
                    used_fulltext_fetches INTEGER NOT NULL DEFAULT 0,
                    used_external_queries INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS llm_requests (
                    request_key TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL,
                    edge_id TEXT,
                    step_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    attempt_kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    redacted_request_json TEXT NOT NULL,
                    raw_response_json TEXT,
                    outcome_kind TEXT,
                    finish_reason TEXT,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    error_text TEXT,
                    reserved_req_units INTEGER NOT NULL DEFAULT 0,
                    reserved_in_tokens INTEGER NOT NULL DEFAULT 0,
                    reserved_out_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS edge_states (
                    study_id TEXT NOT NULL,
                    edge_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_round INTEGER NOT NULL DEFAULT 0,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (study_id, edge_id)
                );

                CREATE TABLE IF NOT EXISTS events (
                    study_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    event_id TEXT NOT NULL,
                    edge_id TEXT,
                    source TEXT NOT NULL,
                    event_json TEXT NOT NULL,
                    PRIMARY KEY (study_id, sequence)
                );

                CREATE TABLE IF NOT EXISTS records (
                    study_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    record_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (study_id, kind, record_id)
                );

                CREATE TABLE IF NOT EXISTS tool_executions (
                    tool_call_id TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL,
                    edge_id TEXT,
                    version_id TEXT,
                    source_request_key TEXT,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    returned_material_ids_json TEXT NOT NULL,
                    estimated_tokens INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    error_text TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )
        finally:
            conn.close()

    def init_or_load_study(
        self,
        study_id: str,
        contract: StudyInputContract,
    ) -> None:
        now = utc_now_iso()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT study_id FROM studies WHERE study_id = ?", (study_id,)
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO studies (study_id, status, input_contract_json, budget_json, created_at, updated_at)
                    VALUES (?, 'running', ?, ?, ?, ?)
                    """,
                    (
                        study_id,
                        contract.model_dump_json(),
                        contract.budget.model_dump_json(),
                        now,
                        now,
                    ),
                )
                conn.execute(
                    "INSERT INTO budget_ledger (study_id) VALUES (?)",
                    (study_id,),
                )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def get_budget_config(self, study_id: str) -> BudgetConfig:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT budget_json FROM studies WHERE study_id = ?", (study_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown study_id: {study_id}")
            return BudgetConfig.model_validate_json(row["budget_json"])
        finally:
            conn.close()

    def get_budget_snapshot(self, study_id: str) -> BudgetSnapshot:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM budget_ledger WHERE study_id = ?", (study_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown study_id in budget_ledger: {study_id}")
            return BudgetSnapshot(
                reserved_requests=row["reserved_requests"],
                used_requests=row["used_requests"],
                reserved_input_tokens=row["reserved_input_tokens"],
                used_input_tokens=row["used_input_tokens"],
                reserved_output_tokens=row["reserved_output_tokens"],
                used_output_tokens=row["used_output_tokens"],
                used_fulltext_fetches=row["used_fulltext_fetches"],
                used_external_queries=row["used_external_queries"],
            )
        finally:
            conn.close()

    def _row_to_stored_request(self, row: sqlite3.Row) -> StoredLLMRequest:
        return StoredLLMRequest(
            request_key=row["request_key"],
            study_id=row["study_id"],
            edge_id=row["edge_id"],
            step_id=row["step_id"],
            role=row["role"],
            attempt_kind=row["attempt_kind"],
            status=row["status"],
            model_name=row["model_name"],
            params=json.loads(row["params_json"]),
            redacted_request=json.loads(row["redacted_request_json"]),
            raw_response=(
                json.loads(row["raw_response_json"])
                if row["raw_response_json"]
                else None
            ),
            outcome_kind=row["outcome_kind"],
            finish_reason=row["finish_reason"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            total_tokens=row["total_tokens"],
            error_text=row["error_text"],
        )

    def _request_cap_for_role(self, cfg: BudgetConfig, role: str) -> int:
        if role == "report_synthesizer":
            return cfg.max_llm_requests
        if role == "l4_falsifier":
            return max(0, cfg.max_llm_requests - cfg.reserved_report_synthesis_requests)
        return max(
            0,
            cfg.max_llm_requests
            - cfg.reserved_l4_review_requests
            - cfg.reserved_report_synthesis_requests,
        )

    def stage_pending_llm_request(
        self,
        *,
        request_key: str,
        study_id: str,
        edge_id: str | None,
        step_id: str,
        role: RequestRole,
        attempt_kind: AttemptKind,
        model_name: str,
        params: dict[str, Any],
        redacted_request: dict[str, Any],
    ) -> bool:
        """State 1 (`pending` / 尚未发出): stage request record before reservation or network dispatch."""
        now = utc_now_iso()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            existing = conn.execute(
                "SELECT request_key FROM llm_requests WHERE request_key = ?",
                (request_key,),
            ).fetchone()
            if existing is not None:
                conn.execute("COMMIT;")
                return False
            conn.execute(
                """
                INSERT INTO llm_requests (
                    request_key, study_id, edge_id, step_id, role, attempt_kind, status,
                    model_name, params_json, redacted_request_json,
                    reserved_req_units, reserved_in_tokens, reserved_out_tokens,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, 0, 0, 0, ?, ?)
                """,
                (
                    request_key,
                    study_id,
                    edge_id,
                    step_id,
                    role,
                    attempt_kind,
                    model_name,
                    json.dumps(params, ensure_ascii=False),
                    json.dumps(redacted_request, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            conn.execute("COMMIT;")
            return True
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def archive_llm_response(
        self,
        *,
        request_key: str,
        outcome_kind: str,
        finish_reason: str | None = None,
        raw_response: dict[str, Any] | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        error_text: str | None = None,
    ) -> None:
        """State 3 (`response_archived` / 响应已归档但尚未结算): persist raw response prior to budget settlement."""
        now = utc_now_iso()
        total_tokens = prompt_tokens + completion_tokens
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            existing = conn.execute(
                "SELECT status FROM llm_requests WHERE request_key = ?",
                (request_key,),
            ).fetchone()
            if existing is None:
                conn.execute("ROLLBACK;")
                raise KeyError(f"Unknown request_key: {request_key}")
            if existing["status"] in {"completed", "failed_settled"}:
                conn.execute("COMMIT;")
                return
            conn.execute(
                """
                UPDATE llm_requests
                SET status = 'response_archived',
                    raw_response_json = ?,
                    outcome_kind = ?,
                    finish_reason = ?,
                    prompt_tokens = ?,
                    completion_tokens = ?,
                    total_tokens = ?,
                    error_text = ?,
                    updated_at = ?
                WHERE request_key = ?
                """,
                (
                    json.dumps(raw_response, ensure_ascii=False)
                    if raw_response is not None
                    else None,
                    outcome_kind,
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    error_text,
                    now,
                    request_key,
                ),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def reserve_llm_request(
        self,
        *,
        request_key: str,
        study_id: str,
        edge_id: str | None,
        step_id: str,
        role: RequestRole,
        attempt_kind: AttemptKind,
        model_name: str,
        params: dict[str, Any],
        redacted_request: dict[str, Any],
        estimated_input_tokens: int,
        estimated_output_tokens: int = 512,
    ) -> ReservationOutcome:
        """Short Tx 1: settle & reuse `response_archived`, reuse `completed`, isolate unknown `in_flight`, or reserve `pending -> in_flight`."""
        now = utc_now_iso()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            existing = conn.execute(
                "SELECT * FROM llm_requests WHERE request_key = ?", (request_key,)
            ).fetchone()
            if existing is not None:
                stored = self._row_to_stored_request(existing)
                if stored.status == "completed":
                    conn.execute("COMMIT;")
                    return ReservationOutcome(
                        action="reuse_completed",
                        request_key=request_key,
                        existing_record=stored,
                    )
                if stored.status == "response_archived":
                    # Settle archived response atomically ONCE without re-sending or double-billing!
                    succeeded_arch = stored.outcome_kind == "candidate_text"
                    settled_status: LedgerStatus = (
                        "completed" if succeeded_arch else "failed_settled"
                    )
                    conn.execute(
                        """
                        UPDATE budget_ledger
                        SET reserved_requests = MAX(0, reserved_requests - ?),
                            reserved_input_tokens = MAX(0, reserved_input_tokens - ?),
                            reserved_output_tokens = MAX(0, reserved_output_tokens - ?),
                            used_requests = used_requests + 1,
                            used_input_tokens = used_input_tokens + ?,
                            used_output_tokens = used_output_tokens + ?
                        WHERE study_id = ?
                        """,
                        (
                            existing["reserved_req_units"],
                            existing["reserved_in_tokens"],
                            existing["reserved_out_tokens"],
                            stored.prompt_tokens,
                            stored.completion_tokens,
                            study_id,
                        ),
                    )
                    conn.execute(
                        """
                        UPDATE llm_requests
                        SET status = ?,
                            reserved_req_units = 0,
                            reserved_in_tokens = 0,
                            reserved_out_tokens = 0,
                            updated_at = ?
                        WHERE request_key = ?
                        """,
                        (settled_status, now, request_key),
                    )
                    stored.status = settled_status
                    conn.execute("COMMIT;")
                    return ReservationOutcome(
                        action=(
                            "reuse_completed"
                            if succeeded_arch
                            else "reuse_failed_settled"
                        ),
                        request_key=request_key,
                        reason="settled_from_response_archived_on_resume",
                        existing_record=stored,
                    )
                if stored.status in {"in_flight", "needs_reconciliation"}:
                    if stored.status == "in_flight":
                        # Release hanging reservation units while keeping row halted for audit!
                        conn.execute(
                            """
                            UPDATE budget_ledger
                            SET reserved_requests = MAX(0, reserved_requests - ?),
                                reserved_input_tokens = MAX(0, reserved_input_tokens - ?),
                                reserved_output_tokens = MAX(0, reserved_output_tokens - ?)
                            WHERE study_id = ?
                            """,
                            (
                                existing["reserved_req_units"],
                                existing["reserved_in_tokens"],
                                existing["reserved_out_tokens"],
                                study_id,
                            ),
                        )
                        conn.execute(
                            """
                            UPDATE llm_requests
                            SET status = 'needs_reconciliation',
                                reserved_req_units = 0,
                                reserved_in_tokens = 0,
                                reserved_out_tokens = 0,
                                updated_at = ?
                            WHERE request_key = ?
                            """,
                            (now, request_key),
                        )
                        stored.status = "needs_reconciliation"
                    conn.execute("COMMIT;")
                    return ReservationOutcome(
                        action="halt_unknown_in_flight",
                        request_key=request_key,
                        reason="previous_attempt_interrupted_in_flight",
                        existing_record=stored,
                    )

            study_row = conn.execute(
                "SELECT budget_json FROM studies WHERE study_id = ?", (study_id,)
            ).fetchone()
            ledger_row = conn.execute(
                "SELECT * FROM budget_ledger WHERE study_id = ?", (study_id,)
            ).fetchone()
            if study_row is None or ledger_row is None:
                conn.execute("ROLLBACK;")
                raise KeyError(f"Study {study_id!r} not initialized in SQLite store")

            cfg = BudgetConfig.model_validate_json(study_row["budget_json"])
            role_cap = self._request_cap_for_role(cfg, role)

            projected_reqs = (
                ledger_row["used_requests"] + ledger_row["reserved_requests"] + 1
            )
            projected_in = (
                ledger_row["used_input_tokens"]
                + ledger_row["reserved_input_tokens"]
                + estimated_input_tokens
            )
            projected_out = (
                ledger_row["used_output_tokens"]
                + ledger_row["reserved_output_tokens"]
                + estimated_output_tokens
            )

            exhaust_reasons: list[str] = []
            if projected_reqs > role_cap:
                exhaust_reasons.append(
                    f"llm_requests_cap_exceeded(role={role},projected={projected_reqs},cap={role_cap})"
                )
            if projected_in > cfg.max_input_tokens:
                exhaust_reasons.append(
                    f"input_tokens_cap_exceeded(projected={projected_in},cap={cfg.max_input_tokens})"
                )
            if projected_out > cfg.max_output_tokens:
                exhaust_reasons.append(
                    f"output_tokens_cap_exceeded(projected={projected_out},cap={cfg.max_output_tokens})"
                )

            if exhaust_reasons:
                conn.execute("COMMIT;")
                return ReservationOutcome(
                    action="budget_exhausted",
                    request_key=request_key,
                    reason="; ".join(exhaust_reasons),
                )

            conn.execute(
                """
                UPDATE budget_ledger
                SET reserved_requests = reserved_requests + 1,
                    reserved_input_tokens = reserved_input_tokens + ?,
                    reserved_output_tokens = reserved_output_tokens + ?
                WHERE study_id = ?
                """,
                (estimated_input_tokens, estimated_output_tokens, study_id),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_requests (
                    request_key, study_id, edge_id, step_id, role, attempt_kind, status,
                    model_name, params_json, redacted_request_json,
                    reserved_req_units, reserved_in_tokens, reserved_out_tokens,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'in_flight', ?, ?, ?, 1, ?, ?, ?, ?)
                """,
                (
                    request_key,
                    study_id,
                    edge_id,
                    step_id,
                    role,
                    attempt_kind,
                    model_name,
                    json.dumps(params, ensure_ascii=False),
                    json.dumps(redacted_request, ensure_ascii=False),
                    estimated_input_tokens,
                    estimated_output_tokens,
                    now,
                    now,
                ),
            )
            conn.execute("COMMIT;")
            return ReservationOutcome(action="proceed", request_key=request_key)
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def settle_llm_request(
        self,
        *,
        request_key: str,
        study_id: str,
        succeeded: bool,
        outcome_kind: str,
        finish_reason: str | None = None,
        raw_response: dict[str, Any] | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        error_text: str | None = None,
        count_request_unit: bool = True,
    ) -> None:
        """Short Tx 2: release pre-deduction and record actual usage + response atomically."""
        now = utc_now_iso()
        final_status: LedgerStatus = "completed" if succeeded else "failed_settled"
        total_tokens = prompt_tokens + completion_tokens
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            existing = conn.execute(
                "SELECT * FROM llm_requests WHERE request_key = ?", (request_key,)
            ).fetchone()
            if existing is None:
                conn.execute("ROLLBACK;")
                raise KeyError(f"Unknown request_key: {request_key}")
            if existing["status"] in {"completed", "failed_settled"}:
                # Idempotent guard: never double-settle local budget!
                conn.execute("COMMIT;")
                return

            res_req = existing["reserved_req_units"]
            res_in = existing["reserved_in_tokens"]
            res_out = existing["reserved_out_tokens"]

            conn.execute(
                """
                UPDATE budget_ledger
                SET reserved_requests = MAX(0, reserved_requests - ?),
                    reserved_input_tokens = MAX(0, reserved_input_tokens - ?),
                    reserved_output_tokens = MAX(0, reserved_output_tokens - ?),
                    used_requests = used_requests + ?,
                    used_input_tokens = used_input_tokens + ?,
                    used_output_tokens = used_output_tokens + ?
                WHERE study_id = ?
                """,
                (
                    res_req,
                    res_in,
                    res_out,
                    1 if count_request_unit else 0,
                    prompt_tokens,
                    completion_tokens,
                    study_id,
                ),
            )
            conn.execute(
                """
                UPDATE llm_requests
                SET status = ?,
                    raw_response_json = ?,
                    outcome_kind = ?,
                    finish_reason = ?,
                    prompt_tokens = ?,
                    completion_tokens = ?,
                    total_tokens = ?,
                    error_text = ?,
                    reserved_req_units = 0,
                    reserved_in_tokens = 0,
                    reserved_out_tokens = 0,
                    updated_at = ?
                WHERE request_key = ?
                """,
                (
                    final_status,
                    json.dumps(raw_response, ensure_ascii=False)
                    if raw_response is not None
                    else None,
                    outcome_kind,
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    error_text,
                    now,
                    request_key,
                ),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def record_fulltext_or_external_usage(
        self,
        study_id: str,
        *,
        fulltext_delta: int = 0,
        external_query_delta: int = 0,
    ) -> bool:
        """Increment fulltext/external query counters if within budget."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            study_row = conn.execute(
                "SELECT budget_json FROM studies WHERE study_id = ?", (study_id,)
            ).fetchone()
            ledger_row = conn.execute(
                "SELECT * FROM budget_ledger WHERE study_id = ?", (study_id,)
            ).fetchone()
            if study_row is None or ledger_row is None:
                conn.execute("ROLLBACK;")
                raise KeyError(f"Unknown study_id: {study_id}")
            cfg = BudgetConfig.model_validate_json(study_row["budget_json"])
            if (
                ledger_row["used_fulltext_fetches"] + fulltext_delta
                > cfg.max_fulltext_fetches
            ) or (
                ledger_row["used_external_queries"] + external_query_delta
                > cfg.max_external_queries
            ):
                conn.execute("COMMIT;")
                return False

            conn.execute(
                """
                UPDATE budget_ledger
                SET used_fulltext_fetches = used_fulltext_fetches + ?,
                    used_external_queries = used_external_queries + ?
                WHERE study_id = ?
                """,
                (fulltext_delta, external_query_delta, study_id),
            )
            conn.execute("COMMIT;")
            return True
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def append_event_and_edge_state(
        self,
        study_id: str,
        *,
        source: Literal["model", "rule", "human"],
        action: str,
        reason: str,
        edge_id: str | None = None,
        observed_ids: list[str] | None = None,
        gap: str = "",
        result_ids: list[str] | None = None,
        judgment_delta: str | None = None,
        cost: dict[str, Any] | None = None,
        stop_reason: str | None = None,
        raw_output_ref: str | None = None,
        source_request_ids: list[str] | None = None,
        dependent_tool_call_ids: list[str] | None = None,
        edge_status: str | None = None,
        edge_round: int | None = None,
        edge_state_payload: dict[str, Any] | None = None,
    ) -> AgentEvent:
        """Atomically append an `AgentEvent` (auto-numbered sequence) and optional edge state."""
        now = utc_now_iso()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            seq_row = conn.execute(
                "SELECT COALESCE(MAX(sequence), 0) AS max_seq FROM events WHERE study_id = ?",
                (study_id,),
            ).fetchone()
            next_seq = int(seq_row["max_seq"]) + 1
            ev = AgentEvent(
                event_id=f"EV_{next_seq:04d}",
                sequence=next_seq,
                edge_id=edge_id,
                source=source,
                observed_ids=list(observed_ids or []),
                gap=gap,
                action=action,
                reason=reason,
                result_ids=list(result_ids or []),
                judgment_delta=judgment_delta,
                cost=dict(cost or {}),
                stop_reason=stop_reason,
                raw_output_ref=raw_output_ref,
                source_request_ids=list(
                    source_request_ids
                    if source_request_ids is not None
                    else ([raw_output_ref] if raw_output_ref else [])
                ),
                dependent_tool_call_ids=list(dependent_tool_call_ids or []),
            )
            conn.execute(
                """
                INSERT INTO events (study_id, sequence, event_id, edge_id, source, event_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    study_id,
                    ev.sequence,
                    ev.event_id,
                    ev.edge_id,
                    ev.source,
                    ev.model_dump_json(),
                ),
            )
            if (
                edge_id is not None
                and edge_status is not None
                and edge_state_payload is not None
            ):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO edge_states (study_id, edge_id, status, current_round, state_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        study_id,
                        edge_id,
                        edge_status,
                        edge_round or 0,
                        json.dumps(edge_state_payload, ensure_ascii=False),
                        now,
                    ),
                )
            conn.execute("COMMIT;")
            return ev
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def load_edge_state(self, study_id: str, edge_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT status, current_round, state_json FROM edge_states WHERE study_id = ? AND edge_id = ?",
                (study_id, edge_id),
            ).fetchone()
            if row is None:
                return None
            return {
                "status": row["status"],
                "current_round": row["current_round"],
                "state": json.loads(row["state_json"]),
            }
        finally:
            conn.close()

    def list_events(self, study_id: str) -> list[AgentEvent]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT event_json FROM events WHERE study_id = ? ORDER BY sequence ASC",
                (study_id,),
            ).fetchall()
            return [AgentEvent.model_validate_json(r["event_json"]) for r in rows]
        finally:
            conn.close()

    def list_llm_requests(
        self,
        study_id: str,
        *,
        edge_id: str | None = None,
    ) -> list[StoredLLMRequest]:
        conn = self._connect()
        try:
            if edge_id is not None:
                rows = conn.execute(
                    "SELECT * FROM llm_requests WHERE study_id = ? AND edge_id = ? ORDER BY rowid ASC",
                    (study_id, edge_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM llm_requests WHERE study_id = ? ORDER BY rowid ASC",
                    (study_id,),
                ).fetchall()
            return [self._row_to_stored_request(r) for r in rows]
        finally:
            conn.close()

    def upsert_record(
        self,
        study_id: str,
        kind: str,
        record_id: str,
        payload: dict[str, Any],
    ) -> None:
        now = utc_now_iso()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT OR REPLACE INTO records (study_id, kind, record_id, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    study_id,
                    kind,
                    record_id,
                    json.dumps(payload, ensure_ascii=False),
                    now,
                ),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def list_records(self, study_id: str, kind: str) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT payload_json FROM records WHERE study_id = ? AND kind = ? ORDER BY record_id ASC",
                (study_id, kind),
            ).fetchall()
            return [json.loads(r["payload_json"]) for r in rows]
        finally:
            conn.close()

    def record_tool_execution(
        self,
        *,
        tool_call_id: str,
        study_id: str,
        tool_name: str,
        edge_id: str | None = None,
        version_id: str | None = None,
        source_request_key: str | None = None,
        arguments: dict[str, Any] | None = None,
        returned_material_ids: list[str] | None = None,
        estimated_tokens: int = 0,
        status: Literal["ok", "invalid_arg", "disabled", "error"] = "ok",
        error_text: str | None = None,
    ) -> StoredToolExecution:
        """Persist a Tier-2 scholarly tool execution atomically in `tool_executions`."""
        now = utc_now_iso()
        rec = StoredToolExecution(
            tool_call_id=tool_call_id,
            study_id=study_id,
            edge_id=edge_id,
            version_id=version_id,
            source_request_key=source_request_key,
            tool_name=tool_name,
            arguments=dict(arguments or {}),
            returned_material_ids=list(returned_material_ids or []),
            estimated_tokens=max(0, int(estimated_tokens)),
            status=status,
            error_text=error_text,
            created_at=now,
        )
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT OR REPLACE INTO tool_executions (
                    tool_call_id, study_id, edge_id, version_id, source_request_key,
                    tool_name, arguments_json, returned_material_ids_json,
                    estimated_tokens, status, error_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.tool_call_id,
                    rec.study_id,
                    rec.edge_id,
                    rec.version_id,
                    rec.source_request_key,
                    rec.tool_name,
                    json.dumps(rec.arguments, ensure_ascii=False),
                    json.dumps(rec.returned_material_ids, ensure_ascii=False),
                    rec.estimated_tokens,
                    rec.status,
                    rec.error_text,
                    rec.created_at,
                ),
            )
            conn.execute("COMMIT;")
            return rec
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def list_tool_executions(
        self,
        study_id: str,
        *,
        edge_id: str | None = None,
    ) -> list[StoredToolExecution]:
        conn = self._connect()
        try:
            if edge_id is not None:
                rows = conn.execute(
                    "SELECT * FROM tool_executions WHERE study_id = ? AND edge_id = ? ORDER BY created_at ASC, tool_call_id ASC",
                    (study_id, edge_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tool_executions WHERE study_id = ? ORDER BY created_at ASC, tool_call_id ASC",
                    (study_id,),
                ).fetchall()
            return [
                StoredToolExecution(
                    tool_call_id=r["tool_call_id"],
                    study_id=r["study_id"],
                    edge_id=r["edge_id"],
                    version_id=r["version_id"],
                    source_request_key=r["source_request_key"],
                    tool_name=r["tool_name"],
                    arguments=json.loads(r["arguments_json"]),
                    returned_material_ids=json.loads(r["returned_material_ids_json"]),
                    estimated_tokens=r["estimated_tokens"],
                    status=r["status"],
                    error_text=r["error_text"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]
        finally:
            conn.close()
