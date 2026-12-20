"""Clean 2-transaction SQLite audit ledger (`agent/ledger.py`).

Replaces the legacy 4-transaction ceremony (`pending` -> `in_flight` -> `response_archived`
-> `settled`) and dead write-only `edge_states` table with a concise WAL-mode SQLite store:
- Single `@contextmanager def _tx(self)` transaction helper.
- Strict 2-transaction crash-safe LLM accounting:
  1. `reserve_request(...)`: checks cache/budget and writes `in_flight` in one atomic tx.
  2. `settle_request(...)`: atomically writes response/reasoning/cached_tokens and updates
     `budget_ledger` (429 retries pass `bill_request=False` so they never consume quota).
- Records `cached_tokens` and `reasoning_text` for Prefix KV Cache and thinking-mode telemetry.
"""
from __future__ import annotations

from .defaults import DEFAULTS

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterator, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from .contracts import BudgetConfig, StudyInputContract

LedgerStatus = Literal["in_flight", "completed", "failed_settled", "needs_reconciliation"]

_SECRET_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b")
_DATA_URL_PNG_RE = re.compile(r"^data:image/[^;]+;base64,(.+)$", re.DOTALL)
_PUBLIC_KNOWN_LLM_HOSTS: frozenset[str] = frozenset(
    {
        urlsplit(DEFAULTS["base_url"]).hostname or "",
        "api.openai.com",
        "api.deepseek.com",
        "dashscope.aliyuncs.com",
        "openrouter.ai",
        "api.siliconflow.cn",
        "api.together.xyz",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
        "localhost",
        "127.0.0.1",
        "mock",
    }
)


def sanitize_endpoint_url(url: str | None) -> str:
    """Strip credentials/queries and mask non-public internal gateway hostnames before SQLite persistence."""
    if not url or not str(url).strip():
        return ""
    raw = str(url).strip()
    try:
        parts = urlsplit(raw)
    except ValueError:
        return "[REDACTED_CUSTOM_GATEWAY]"
    host = (parts.hostname or "").lower()
    scheme = parts.scheme or "https"
    path = parts.path or ""
    if not host:
        return "[REDACTED_CUSTOM_GATEWAY]"
    if host in _PUBLIC_KNOWN_LLM_HOSTS:
        port_sfx = f":{parts.port}" if parts.port else ""
        return f"{scheme}://{host}{port_sfx}{path}"
    return f"{scheme}://[REDACTED_CUSTOM_GATEWAY]{path}"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def redact_sensitive(obj: Any, *, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Recursively redact API keys and inline base64 PNG payloads (replaced by SHA-256)."""
    if isinstance(obj, str):
        m_png = _DATA_URL_PNG_RE.match(obj)
        if m_png:
            digest = hashlib.sha256(m_png.group(1).encode("ascii", errors="ignore")).hexdigest()
            return f"[REDACTED_IMAGE_BASE64_SHA256:{digest}]"
        out = _SECRET_PATTERN.sub("[REDACTED_SECRET]", obj)
        for sec in extra_secrets:
            if sec and len(sec) >= 6:
                out = out.replace(sec, "[REDACTED_SECRET]")
        return out
    if isinstance(obj, dict):
        return {k: redact_sensitive(v, extra_secrets=extra_secrets) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_sensitive(v, extra_secrets=extra_secrets) for v in obj]
    return obj


def make_request_key(
    *,
    study_id: str,
    edge_id: str | None,
    step_id: str,
    role: str,
    model_name: str,
    payload: Any,
) -> str:
    canonical = json.dumps(
        {
            "study_id": study_id,
            "edge_id": edge_id,
            "step_id": step_id,
            "role": role,
            "model_name": model_name,
            "payload": payload,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:40]


class BudgetSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    used_requests: int = 0
    used_input_tokens: int = 0
    used_output_tokens: int = 0
    used_cached_tokens: int = 0
    used_fulltext_fetches: int = 0
    used_external_queries: int = 0


class StoredLLMRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_key: str
    study_id: str
    edge_id: str | None = None
    step_id: str
    role: str
    status: LedgerStatus
    model_name: str
    endpoint_url: str = ""
    raw_response_json: str | None = None
    reasoning_text: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    elapsed_ms: int = 0
    error_text: str | None = None


class ReservationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["proceed", "reuse_completed", "halt_in_flight", "budget_exhausted"]
    existing: StoredLLMRequest | None = None
    reason: str = ""


class StudyLedger:
    """Thread/async-safe SQLite WAL ledger for a single study run."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _tx(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if write and conn.in_transaction:
                conn.execute("COMMIT")
        except Exception:
            if write and conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._tx(write=True) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS studies (
                    study_id TEXT PRIMARY KEY,
                    contract_json TEXT NOT NULL,
                    run_options_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS budget_ledger (
                    study_id TEXT PRIMARY KEY REFERENCES studies(study_id),
                    used_requests INTEGER NOT NULL DEFAULT 0,
                    used_input_tokens INTEGER NOT NULL DEFAULT 0,
                    used_output_tokens INTEGER NOT NULL DEFAULT 0,
                    used_cached_tokens INTEGER NOT NULL DEFAULT 0,
                    used_fulltext_fetches INTEGER NOT NULL DEFAULT 0,
                    used_external_queries INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS llm_requests (
                    request_key TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL REFERENCES studies(study_id),
                    edge_id TEXT,
                    step_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    status TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    endpoint_url TEXT NOT NULL DEFAULT '',
                    redacted_request_json TEXT NOT NULL,
                    raw_response_json TEXT,
                    reasoning_text TEXT,
                    finish_reason TEXT,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cached_tokens INTEGER NOT NULL DEFAULT 0,
                    elapsed_ms INTEGER NOT NULL DEFAULT 0,
                    error_text TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tool_executions (
                    tool_call_id TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL REFERENCES studies(study_id),
                    edge_id TEXT NOT NULL,
                    version_id TEXT NOT NULL,
                    source_request_key TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    result_summary TEXT NOT NULL,
                    estimated_tokens INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    error_text TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL REFERENCES studies(study_id),
                    sequence INTEGER NOT NULL,
                    edge_id TEXT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS records (
                    study_id TEXT NOT NULL REFERENCES studies(study_id),
                    kind TEXT NOT NULL,
                    record_key TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (study_id, kind, record_key)
                );
                CREATE INDEX IF NOT EXISTS idx_llm_study_edge ON llm_requests(study_id, edge_id);
                CREATE INDEX IF NOT EXISTS idx_events_study_seq ON events(study_id, sequence);
                """
            )

    def init_or_load_study(
        self,
        study_id: str,
        contract: StudyInputContract | None = None,
        *,
        run_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._tx(write=True) as conn:
            row = conn.execute(
                "SELECT contract_json, run_options_json FROM studies WHERE study_id = ?",
                (study_id,),
            ).fetchone()
            if row is not None:
                return {
                    "contract_json": row["contract_json"],
                    "run_options": json.loads(row["run_options_json"]),
                }
            if contract is None:
                raise KeyError(f"Study {study_id!r} not found in ledger {self.db_path}")
            c_json = contract.model_dump_json()
            opt_json = json.dumps(run_options or {}, ensure_ascii=False, sort_keys=True)
            conn.execute(
                "INSERT INTO studies(study_id, contract_json, run_options_json, created_at, updated_at) VALUES(?,?,?,?,?)",
                (study_id, c_json, opt_json, now, now),
            )
            conn.execute(
                "INSERT INTO budget_ledger(study_id, updated_at) VALUES(?,?)",
                (study_id, now),
            )
            return {"contract_json": c_json, "run_options": run_options or {}}

    def init_ephemeral_study(self, study_id: str, budget: BudgetConfig | None = None) -> None:
        """Lightweight initializer for standalone spike runs or unit tests without a full contract."""
        now = utc_now_iso()
        b_cfg = budget or BudgetConfig()
        stub = json.dumps({"budget": b_cfg.model_dump(mode="json")}, ensure_ascii=False)
        with self._tx(write=True) as conn:
            row = conn.execute("SELECT 1 FROM studies WHERE study_id = ?", (study_id,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO studies(study_id, contract_json, run_options_json, created_at, updated_at) VALUES(?,?,?,?,?)",
                    (study_id, stub, "{}", now, now),
                )
                conn.execute("INSERT INTO budget_ledger(study_id, updated_at) VALUES(?,?)", (study_id, now))

    def update_study_contract(
        self,
        study_id: str,
        contract: StudyInputContract,
        *,
        run_options: dict[str, Any] | None = None,
    ) -> None:
        """Persist a compiled `StudyInputContract` onto an initialized study row."""
        now = utc_now_iso()
        c_json = contract.model_dump_json()
        opt_json = json.dumps(run_options or {}, ensure_ascii=False, sort_keys=True)
        with self._tx(write=True) as conn:
            conn.execute(
                "UPDATE studies SET contract_json=?, run_options_json=?, updated_at=? WHERE study_id=?",
                (c_json, opt_json, now, study_id),
            )

    def load_contract(self, study_id: str) -> tuple[StudyInputContract, dict[str, Any]]:
        with self._tx(write=False) as conn:
            row = conn.execute(
                "SELECT contract_json, run_options_json FROM studies WHERE study_id = ?",
                (study_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Study {study_id!r} not found in {self.db_path}")
            return (
                StudyInputContract.model_validate_json(row["contract_json"]),
                json.loads(row["run_options_json"]),
            )

    def get_budget_config(self, study_id: str) -> BudgetConfig:
        with self._tx(write=False) as conn:
            row = conn.execute("SELECT contract_json FROM studies WHERE study_id = ?", (study_id,)).fetchone()
            if row is None:
                return BudgetConfig()
            data = json.loads(row["contract_json"])
            return BudgetConfig.model_validate(data.get("budget") or {})

    def get_budget_snapshot(self, study_id: str) -> BudgetSnapshot:
        with self._tx(write=False) as conn:
            row = conn.execute("SELECT * FROM budget_ledger WHERE study_id = ?", (study_id,)).fetchone()
            if row is None:
                return BudgetSnapshot()
            return BudgetSnapshot(
                used_requests=row["used_requests"],
                used_input_tokens=row["used_input_tokens"],
                used_output_tokens=row["used_output_tokens"],
                used_cached_tokens=row["used_cached_tokens"],
                used_fulltext_fetches=row["used_fulltext_fetches"],
                used_external_queries=row["used_external_queries"],
            )

    @staticmethod
    def _row_to_req(row: sqlite3.Row) -> StoredLLMRequest:
        return StoredLLMRequest(
            request_key=row["request_key"],
            study_id=row["study_id"],
            edge_id=row["edge_id"],
            step_id=row["step_id"],
            role=row["role"],
            status=row["status"],
            model_name=row["model_name"],
            endpoint_url=row["endpoint_url"],
            raw_response_json=row["raw_response_json"],
            reasoning_text=row["reasoning_text"],
            finish_reason=row["finish_reason"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            cached_tokens=row["cached_tokens"],
            elapsed_ms=row["elapsed_ms"],
            error_text=row["error_text"],
        )

    def completed_request(self, key: str) -> bool:
        with self._tx(write=False) as conn:
            return conn.execute(
                "SELECT 1 FROM llm_requests WHERE request_key=? AND status='completed' AND raw_response_json IS NOT NULL",
                (key,),
            ).fetchone() is not None

    def reserve_request(
        self,
        *,
        study_id: str,
        request_key: str,
        edge_id: str | None,
        step_id: str,
        role: str,
        model_name: str,
        endpoint_url: str,
        redacted_request_json: str,
    ) -> ReservationResult:
        """Transaction 1: Idempotently reuse completed request, guard crashed in_flight, or reserve budget."""
        now = utc_now_iso()
        safe_endpoint = sanitize_endpoint_url(endpoint_url)
        with self._tx(write=True) as conn:
            existing = conn.execute(
                "SELECT * FROM llm_requests WHERE request_key = ?", (request_key,)
            ).fetchone()
            if existing is not None:
                st = existing["status"]
                if st == "completed":
                    return ReservationResult(
                        decision="reuse_completed",
                        existing=self._row_to_req(existing),
                        reason="cached_completed_response",
                    )
                if st in {"in_flight", "needs_reconciliation"}:
                    if st == "in_flight":
                        conn.execute(
                            "UPDATE llm_requests SET status='needs_reconciliation', updated_at=? WHERE request_key=?",
                            (now, request_key),
                        )
                    updated = conn.execute(
                        "SELECT * FROM llm_requests WHERE request_key = ?", (request_key,)
                    ).fetchone()
                    return ReservationResult(
                        decision="halt_in_flight",
                        existing=self._row_to_req(updated),
                        reason="interrupted_in_flight_needs_reconciliation",
                    )

            # Check global budget
            c_row = conn.execute("SELECT contract_json FROM studies WHERE study_id = ?", (study_id,)).fetchone()
            b_row = conn.execute("SELECT * FROM budget_ledger WHERE study_id = ?", (study_id,)).fetchone()
            if c_row and b_row:
                b_cfg = BudgetConfig.model_validate(json.loads(c_row["contract_json"]).get("budget") or {})
                cap = b_cfg.max_llm_requests
                if role == "explorer":
                    cap = max(1, cap - b_cfg.reserved_l4_review_requests - b_cfg.reserved_report_synthesis_requests)
                elif role == "l4_verifier":
                    cap = max(1, cap - b_cfg.reserved_report_synthesis_requests)
                if b_row["used_requests"] >= cap:
                    return ReservationResult(
                        decision="budget_exhausted",
                        reason=f"max_llm_requests_reached:{b_row['used_requests']}/{cap}",
                    )
                if b_row["used_input_tokens"] >= b_cfg.max_input_tokens:
                    return ReservationResult(
                        decision="budget_exhausted",
                        reason=f"max_input_tokens_reached:{b_row['used_input_tokens']}/{b_cfg.max_input_tokens}",
                    )

            conn.execute(
                """
                INSERT OR REPLACE INTO llm_requests(
                    request_key, study_id, edge_id, step_id, role, status,
                    model_name, endpoint_url, redacted_request_json, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    request_key, study_id, edge_id, step_id, role, "in_flight",
                    model_name, safe_endpoint, redacted_request_json, now, now,
                ),
            )
            return ReservationResult(decision="proceed")

    def settle_request(
        self,
        *,
        study_id: str,
        request_key: str,
        succeeded: bool,
        raw_response_json: str | None = None,
        reasoning_text: str | None = None,
        finish_reason: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        elapsed_ms: int = 0,
        error_text: str | None = None,
        bill_request: bool = True,
    ) -> None:
        """Transaction 2: Atomically archive response/telemetry and settle budget ledger."""
        now = utc_now_iso()
        status: LedgerStatus = "completed" if succeeded else "failed_settled"
        req_inc = 1 if bill_request else 0
        with self._tx(write=True) as conn:
            conn.execute(
                """
                UPDATE llm_requests
                SET status=?, raw_response_json=?, reasoning_text=?, finish_reason=?,
                    prompt_tokens=?, completion_tokens=?, cached_tokens=?, elapsed_ms=?,
                    error_text=?, updated_at=?
                WHERE request_key=?
                """,
                (
                    status, raw_response_json, reasoning_text, finish_reason,
                    prompt_tokens, completion_tokens, cached_tokens, elapsed_ms,
                    error_text, now, request_key,
                ),
            )
            conn.execute(
                """
                UPDATE budget_ledger
                SET used_requests = used_requests + ?,
                    used_input_tokens = used_input_tokens + ?,
                    used_output_tokens = used_output_tokens + ?,
                    used_cached_tokens = used_cached_tokens + ?,
                    updated_at = ?
                WHERE study_id = ?
                """,
                (req_inc, prompt_tokens, completion_tokens, cached_tokens, now, study_id),
            )

    def record_external_usage(
        self,
        study_id: str,
        *,
        fulltext_fetches: int = 0,
        external_queries: int = 0,
    ) -> bool:
        """Atomically check and charge fulltext/external query budget."""
        now = utc_now_iso()
        with self._tx(write=True) as conn:
            c_row = conn.execute("SELECT contract_json FROM studies WHERE study_id = ?", (study_id,)).fetchone()
            b_row = conn.execute("SELECT * FROM budget_ledger WHERE study_id = ?", (study_id,)).fetchone()
            if not c_row or not b_row:
                return True
            b_cfg = BudgetConfig.model_validate(json.loads(c_row["contract_json"]).get("budget") or {})
            if b_row["used_fulltext_fetches"] + fulltext_fetches > b_cfg.max_fulltext_fetches:
                return False
            if b_row["used_external_queries"] + external_queries > b_cfg.max_external_queries:
                return False
            conn.execute(
                """
                UPDATE budget_ledger
                SET used_fulltext_fetches = used_fulltext_fetches + ?,
                    used_external_queries = used_external_queries + ?,
                    updated_at = ?
                WHERE study_id = ?
                """,
                (fulltext_fetches, external_queries, now, study_id),
            )
            return True

    def record_tool_execution(
        self,
        *,
        tool_call_id: str,
        study_id: str,
        edge_id: str,
        version_id: str,
        source_request_key: str,
        tool_name: str,
        arguments: dict[str, Any],
        result_summary: str,
        estimated_tokens: int = 0,
        status: str = "ok",
        error_text: str | None = None,
    ) -> None:
        now = utc_now_iso()
        with self._tx(write=True) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO tool_executions(
                    tool_call_id, study_id, edge_id, version_id, source_request_key,
                    tool_name, arguments_json, result_summary, estimated_tokens,
                    status, error_text, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    tool_call_id, study_id, edge_id, version_id, source_request_key,
                    tool_name, json.dumps(arguments, ensure_ascii=False, sort_keys=True),
                    result_summary[:1000], estimated_tokens, status, error_text, now,
                ),
            )

    def append_event(self, *, study_id: str, event_id: str, sequence: int, edge_id: str | None, payload: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self._tx(write=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO events(event_id, study_id, sequence, edge_id, payload_json, created_at) VALUES(?,?,?,?,?,?)",
                (event_id, study_id, sequence, edge_id, json.dumps(payload, ensure_ascii=False), now),
            )

    def upsert_record(self, *, study_id: str, kind: str, record_key: str, payload: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self._tx(write=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO records(study_id, kind, record_key, payload_json, updated_at) VALUES(?,?,?,?,?)",
                (study_id, kind, record_key, json.dumps(payload, ensure_ascii=False), now),
            )

    def list_records(self, study_id: str, kind: str) -> dict[str, dict[str, Any]]:
        with self._tx(write=False) as conn:
            rows = conn.execute(
                "SELECT record_key, payload_json FROM records WHERE study_id=? AND kind=?",
                (study_id, kind),
            ).fetchall()
            return {r["record_key"]: json.loads(r["payload_json"]) for r in rows}

    def list_llm_requests(self, study_id: str, *, edge_id: str | None = None) -> list[StoredLLMRequest]:
        with self._tx(write=False) as conn:
            if edge_id is not None:
                rows = conn.execute(
                    "SELECT * FROM llm_requests WHERE study_id=? AND edge_id=? ORDER BY created_at",
                    (study_id, edge_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM llm_requests WHERE study_id=? ORDER BY created_at",
                    (study_id,),
                ).fetchall()
            return [self._row_to_req(r) for r in rows]

    def summarize_actual_llm_usage(self, study_id: str) -> dict[str, Any]:
        """Aggregate actual executed model names, sanitized endpoints, and token totals per role from SQLite."""
        with self._tx(write=False) as conn:
            rows = conn.execute(
                """
                SELECT role, model_name, endpoint_url, status,
                       COUNT(*) AS req_count,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(cached_tokens), 0) AS cached_tokens
                FROM llm_requests
                WHERE study_id = ?
                GROUP BY role, model_name, endpoint_url, status
                ORDER BY req_count DESC, role ASC, model_name ASC
                """,
                (study_id,),
            ).fetchall()

        total_reqs = 0
        model_counts: dict[str, int] = {}
        endpoints: list[str] = []
        by_role: dict[str, dict[str, Any]] = {}
        for r in rows:
            role = str(r["role"] or "unknown")
            mname = str(r["model_name"] or "").strip()
            ep = str(r["endpoint_url"] or "").strip()
            cnt = int(r["req_count"] or 0)
            pt = int(r["prompt_tokens"] or 0)
            ct = int(r["completion_tokens"] or 0)
            ca = int(r["cached_tokens"] or 0)
            total_reqs += cnt
            if mname:
                model_counts[mname] = model_counts.get(mname, 0) + cnt
            if ep and ep not in endpoints:
                endpoints.append(ep)
            slot = by_role.setdefault(
                role,
                {
                    "models": {},
                    "requests": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                },
            )
            if mname:
                slot["models"][mname] = slot["models"].get(mname, 0) + cnt
            slot["requests"] += cnt
            slot["prompt_tokens"] += pt
            slot["completion_tokens"] += ct
            slot["cached_tokens"] += ca

        ordered_models = [
            m for m, _c in sorted(model_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        # Prefer primary analysis role (`explorer` / `l4_verifier`) when picking primary actual model
        primary_model: str | None = None
        for pref_role in ("explorer", "l4_verifier", "lead_selector"):
            role_models = (by_role.get(pref_role) or {}).get("models") or {}
            if role_models:
                primary_model = sorted(role_models.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                break
        if primary_model is None and ordered_models:
            primary_model = ordered_models[0]

        return {
            "total_logged_requests": total_reqs,
            "primary_actual_model": primary_model,
            "distinct_models": ordered_models,
            "model_request_counts": model_counts,
            "endpoints_sanitized": endpoints,
            "by_role": by_role,
        }
