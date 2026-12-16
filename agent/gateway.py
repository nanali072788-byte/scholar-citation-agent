"""AsyncOpenAI model gateway adapter with strict protocol classification, budget ledger, and 1x repair.

Key behaviors:
- Uses `AsyncOpenAI(..., max_retries=0)` so SDK implicit retries are disabled and every network
  attempt is accounted for in `StudyStore`.
- Distinguishes complete JSON, unexpected tool calls, length truncation, refusal/content filter,
  empty response, invalid JSON, L1 schema/ID error, timeout, rate limit (429), and transport errors.
- Supports at most 1 format/schema repair turn (`max_format_repair_attempts=1`) with specific
  diagnostic feedback; a second invalid response yields `rejected_after_repair` (`REJECT`).
- Scrubs all credentials before writing to SQLite or errors.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
from typing import Any, Callable, Generic, Literal, TypeVar

from dotenv import load_dotenv
import httpx
import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

from backend.storage import ROOT as REPO_ROOT

from .retrieval import DEFAULT_TOKEN_ESTIMATOR, CalibratedTokenEstimator
from .schemas import ModelGatewayConfig, StrictModel
from .store import (
    AttemptKind,
    EdgeBudgetController,
    RequestRole,
    StudyStore,
    make_request_key,
    redact_sensitive_obj,
)

TModel = TypeVar("TModel", bound=BaseModel)

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", re.DOTALL)


def extract_json_object_text(raw_content: str) -> str:
    stripped = raw_content.strip()
    fenced = _FENCED_JSON_RE.search(stripped)
    if fenced:
        return fenced.group(1).strip()
    # If model wrapped JSON with brief leading/trailing prose, extract outermost `{...}`
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return stripped[first_brace : last_brace + 1]
    return stripped


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    return max(64, DEFAULT_TOKEN_ESTIMATOR.estimate(messages) + 32)


GatewayOutcomeKind = Literal[
    "complete_json",
    "reused_cached",
    "repaired_json",
    "truncated",
    "empty_response",
    "unexpected_tool_call",
    "refusal",
    "invalid_json",
    "schema_error",
    "rejected_after_repair",
    "timeout",
    "rate_limited",
    "transport_error",
    "budget_exhausted",
    "halted_unknown_in_flight",
]


class GatewayCallResult(StrictModel, Generic[TModel]):
    ok: bool
    outcome_kind: GatewayOutcomeKind
    parsed: Any | None = None
    request_key: str
    repair_request_key: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    attempts_made: int = 0
    reused_from_store: bool = False
    diagnostic: str | None = None


class RawCompletionInspection(StrictModel):
    outcome_kind: Literal[
        "candidate_text",
        "truncated",
        "empty_response",
        "unexpected_tool_call",
        "refusal",
    ]
    finish_reason: str | None = None
    content_text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_dict: dict[str, Any] = Field(default_factory=dict)
    diagnostic: str | None = None


def inspect_chat_completion_payload(raw_resp: Any) -> RawCompletionInspection:
    """Classify an OpenAI-compatible chat completion response beyond `finish_reason == 'stop'`."""
    if hasattr(raw_resp, "model_dump"):
        data = raw_resp.model_dump(mode="json")
    elif isinstance(raw_resp, dict):
        data = dict(raw_resp)
    else:
        data = {"repr": repr(raw_resp)}

    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)

    choices = data.get("choices") or []
    if not choices:
        return RawCompletionInspection(
            outcome_kind="empty_response",
            finish_reason=None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw_dict=data,
            diagnostic="Response contained zero choices.",
        )

    choice0 = choices[0] or {}
    finish_reason = choice0.get("finish_reason")
    message = choice0.get("message") or {}

    refusal = message.get("refusal")
    if refusal or finish_reason == "content_filter":
        return RawCompletionInspection(
            outcome_kind="refusal",
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw_dict=data,
            diagnostic=f"Model refusal / content_filter: {refusal or finish_reason}",
        )

    tool_calls = message.get("tool_calls") or message.get("function_call")
    if tool_calls or finish_reason == "tool_calls":
        return RawCompletionInspection(
            outcome_kind="unexpected_tool_call",
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw_dict=data,
            diagnostic="Unexpected native tool_calls in JSON-protocol response.",
        )

    if finish_reason == "length":
        return RawCompletionInspection(
            outcome_kind="truncated",
            finish_reason=finish_reason,
            content_text=str(message.get("content") or ""),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw_dict=data,
            diagnostic="Completion truncated at max_tokens (finish_reason='length').",
        )

    content = str(message.get("content") or "").strip()
    if not content:
        return RawCompletionInspection(
            outcome_kind="empty_response",
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw_dict=data,
            diagnostic="Empty message.content returned by gateway.",
        )

    return RawCompletionInspection(
        outcome_kind="candidate_text",
        finish_reason=finish_reason,
        content_text=content,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        raw_dict=data,
    )


FORMAT_REPAIR_PROMPT_TEMPLATE = (
    "Your previous output failed L1 JSON protocol validation. "
    "Diagnostic: {diagnostic}\n"
    "Return ONLY a single valid JSON object strictly conforming to the schema "
    "and using ONLY registered IDs from the provided context."
)


class OpenAICompatibleGateway:
    """Bounded, SQLite-accounted async LLM gateway using `AsyncOpenAI(max_retries=0)`."""

    def __init__(
        self,
        config: ModelGatewayConfig,
        store: StudyStore,
        *,
        client: Any | None = None,
        max_transport_retries: int = 1,
        retry_backoff_seconds: float = 1.0,
        max_rate_limit_retries: int | None = None,
        rate_limit_backoff_seconds: float | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self._token_estimator = CalibratedTokenEstimator()
        self.max_transport_retries = max_transport_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.max_rate_limit_retries = (
            max_rate_limit_retries
            if max_rate_limit_retries is not None
            else (4 if client is None else max_transport_retries)
        )
        self.rate_limit_backoff_seconds = (
            rate_limit_backoff_seconds
            if rate_limit_backoff_seconds is not None
            else (10.0 if client is None else retry_backoff_seconds)
        )

        if (
            client is None
            and os.getenv("PYTHON_DOTENV_DISABLED") != "1"
            and os.getenv("AGENT_OFFLINE_ONLY") != "1"
        ):
            load_dotenv(REPO_ROOT / ".env", interpolate=False)
        api_key = os.getenv(config.api_key_env, "") if client is None else ""
        base_url = (os.getenv(config.base_url_env) or None) if client is None else None
        self._secrets: tuple[str, ...] = tuple(s for s in (api_key,) if s)

        if client is not None:
            self.client = client
        else:
            if not api_key:
                raise RuntimeError(
                    f"Missing required API key environment variable {config.api_key_env!r}"
                )
            # Explicit max_retries=0 disables hidden SDK retries so every attempt is recorded in StudyStore.
            self.client = AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=float(config.timeout_seconds),
                max_retries=0,
            )

    async def aclose(self) -> None:
        close_fn = getattr(self.client, "close", None) or getattr(
            self.client, "aclose", None
        )
        if callable(close_fn):
            res = close_fn()
            if asyncio.iscoroutine(res):
                await res

    def _validate_json_and_model(
        self,
        content_text: str,
        response_model: type[TModel],
        semantic_id_validator: Callable[[TModel], str | None] | None,
    ) -> tuple[TModel | None, Literal["ok", "invalid_json", "schema_error"], str | None]:
        extracted = extract_json_object_text(content_text)
        try:
            raw_obj = json.loads(extracted)
        except json.JSONDecodeError as exc:
            return None, "invalid_json", f"JSON syntax error: {exc}"

        try:
            parsed = response_model.model_validate(raw_obj)
        except ValidationError as exc:
            return None, "schema_error", f"Schema validation failed: {exc.errors()}"

        if semantic_id_validator is not None:
            err = semantic_id_validator(parsed)
            if err:
                return None, "schema_error", f"ID/protocol constraint error: {err}"

        return parsed, "ok", None

    async def _dispatch_single_attempt(
        self,
        *,
        study_id: str,
        edge_id: str | None,
        step_id: str,
        role: RequestRole,
        attempt_kind: AttemptKind,
        attempt_tag: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        use_json_object_format: bool,
        isolation_meta: dict[str, Any] | None,
        model_override: str | None = None,
        redacted_messages_override: list[dict[str, Any]] | None = None,
        estimated_input_tokens_override: int | None = None,
        budget_controller: EdgeBudgetController | None = None,
    ) -> tuple[
        str,
        Literal["completed", "reused", "budget_exhausted", "halted_in_flight", "transport_failed"],
        RawCompletionInspection | None,
        GatewayOutcomeKind | None,
        str | None,
    ]:
        eff_model = model_override or self.config.model_name
        key_messages = (
            redacted_messages_override
            if redacted_messages_override is not None
            else messages
        )
        request_key = make_request_key(
            study_id=study_id,
            edge_id=edge_id,
            step_id=step_id,
            role=role,
            model_name=eff_model,
            messages=key_messages,
            attempt_tag=attempt_tag,
            isolation_meta=isolation_meta,
        )
        if budget_controller is not None:
            edge_budget_err = budget_controller.check_can_consume(
                role, attempt_kind=attempt_kind
            )
            if edge_budget_err is not None:
                return (
                    request_key,
                    "budget_exhausted",
                    None,
                    "budget_exhausted",
                    edge_budget_err,
                )

        params: dict[str, Any] = {
            "model": eff_model,
            "temperature": self.config.temperature,
            "max_tokens": max_tokens,
        }
        if use_json_object_format:
            params["response_format"] = {"type": "json_object"}

        redacted_req = redact_sensitive_obj(
            {"params": params, "messages": key_messages},
            extra_secrets=self._secrets,
        )
        est_in = (
            estimated_input_tokens_override
            if estimated_input_tokens_override is not None
            else max(64, self._token_estimator.estimate(key_messages) + 32)
        )

        # Phase 1 (`pending`): stage request record before reservation or network dispatch
        self.store.stage_pending_llm_request(
            request_key=request_key,
            study_id=study_id,
            edge_id=edge_id,
            step_id=step_id,
            role=role,
            attempt_kind=attempt_kind,
            model_name=eff_model,
            params=params,
            redacted_request=redacted_req,
        )

        # Phase 2 (`pending -> in_flight` or reuse `completed` / settle `response_archived`)
        reservation = self.store.reserve_llm_request(
            request_key=request_key,
            study_id=study_id,
            edge_id=edge_id,
            step_id=step_id,
            role=role,
            attempt_kind=attempt_kind,
            model_name=eff_model,
            params=params,
            redacted_request=redacted_req,
            estimated_input_tokens=est_in,
            estimated_output_tokens=min(max_tokens, 1024),
        )

        if reservation.action == "budget_exhausted":
            return (
                request_key,
                "budget_exhausted",
                None,
                "budget_exhausted",
                reservation.reason,
            )

        if reservation.action == "halt_unknown_in_flight":
            return (
                request_key,
                "halted_in_flight",
                None,
                "halted_unknown_in_flight",
                reservation.reason,
            )

        if reservation.action in {"reuse_completed", "reuse_failed_settled"}:
            assert reservation.existing_record is not None
            if budget_controller is not None:
                budget_controller.check_and_consume(
                    role, request_key=request_key, attempt_kind=attempt_kind
                )
            inspected = inspect_chat_completion_payload(
                reservation.existing_record.raw_response or {}
            )
            return request_key, "reused", inspected, None, inspected.diagnostic

        if budget_controller is not None:
            budget_controller.check_and_consume(
                role, request_key=request_key, attempt_kind=attempt_kind
            )

        # Outside SQLite transaction: execute async network request (ZERO DB lock held during HTTP wait!)
        try:
            create_kwargs: dict[str, Any] = {
                "model": eff_model,
                "messages": messages,
                "temperature": self.config.temperature,
                "max_tokens": max_tokens,
            }
            if use_json_object_format:
                create_kwargs["response_format"] = {"type": "json_object"}

            raw_resp = await self.client.chat.completions.create(**create_kwargs)
            inspected = inspect_chat_completion_payload(raw_resp)
            if inspected.prompt_tokens > 0 and role != "visual_verifier":
                self._token_estimator.calibrate_from_usage(
                    est_in, inspected.prompt_tokens
                )
            if budget_controller is not None:
                budget_controller.record_token_usage(
                    inspected.prompt_tokens, inspected.completion_tokens
                )
            redacted_raw = redact_sensitive_obj(
                inspected.raw_dict, extra_secrets=self._secrets
            )
            # Phase 3 (`in_flight -> response_archived`): archive raw response immediately before settlement
            self.store.archive_llm_response(
                request_key=request_key,
                outcome_kind=inspected.outcome_kind,
                finish_reason=inspected.finish_reason,
                raw_response=redacted_raw,
                prompt_tokens=inspected.prompt_tokens,
                completion_tokens=inspected.completion_tokens,
                error_text=inspected.diagnostic,
            )
            # Phase 4 (`response_archived -> completed | failed_settled`): settle local budget atomically
            self.store.settle_llm_request(
                request_key=request_key,
                study_id=study_id,
                succeeded=(inspected.outcome_kind == "candidate_text"),
                outcome_kind=inspected.outcome_kind,
                finish_reason=inspected.finish_reason,
                raw_response=redacted_raw,
                prompt_tokens=inspected.prompt_tokens,
                completion_tokens=inspected.completion_tokens,
                error_text=inspected.diagnostic,
            )
            return request_key, "completed", inspected, None, inspected.diagnostic

        except openai.APITimeoutError as exc:
            err_msg = redact_sensitive_obj(
                f"APITimeoutError:{type(exc).__name__}", extra_secrets=self._secrets
            )
            self.store.settle_llm_request(
                request_key=request_key,
                study_id=study_id,
                succeeded=False,
                outcome_kind="timeout",
                error_text=err_msg,
            )
            return request_key, "transport_failed", None, "timeout", err_msg

        except openai.RateLimitError as exc:
            err_msg = redact_sensitive_obj(
                f"RateLimitError:http_429:{exc}", extra_secrets=self._secrets
            )
            self.store.settle_llm_request(
                request_key=request_key,
                study_id=study_id,
                succeeded=False,
                outcome_kind="rate_limited",
                error_text=err_msg,
            )
            return request_key, "transport_failed", None, "rate_limited", err_msg

        except (openai.APIError, httpx.HTTPError, OSError) as exc:
            err_msg = redact_sensitive_obj(
                f"{type(exc).__name__}:{exc}", extra_secrets=self._secrets
            )
            self.store.settle_llm_request(
                request_key=request_key,
                study_id=study_id,
                succeeded=False,
                outcome_kind="transport_error",
                error_text=err_msg,
            )
            return request_key, "transport_failed", None, "transport_error", err_msg

    async def invoke_json(
        self,
        *,
        study_id: str,
        step_id: str,
        role: RequestRole,
        messages: list[dict[str, Any]],
        response_model: type[TModel],
        edge_id: str | None = None,
        max_tokens: int = 1200,
        use_json_object_format: bool = True,
        semantic_id_validator: Callable[[TModel], str | None] | None = None,
        isolation_meta: dict[str, Any] | None = None,
        budget_controller: EdgeBudgetController | None = None,
    ) -> GatewayCallResult[TModel]:
        """Invoke gateway with bounded transport retry, protocol classification, and <=1 format repair."""
        base_kind: AttemptKind = (
            "l4_review"
            if role == "l4_falsifier"
            else (
                "report_synthesis"
                if role == "report_synthesizer"
                else ("person_check" if role == "person_verifier" else "academic_step")
            )
        )

        total_prompt = 0
        total_comp = 0
        attempts = 0
        last_req_key = ""
        inspected: RawCompletionInspection | None = None

        max_loop = max(self.max_transport_retries, self.max_rate_limit_retries)
        for t_idx in range(max_loop + 1):
            attempt_tag = "primary" if t_idx == 0 else f"retry_{t_idx}"
            attempt_kind: AttemptKind = (
                base_kind if t_idx == 0 else "transport_retry"
            )
            req_key, status, insp, fail_kind, diag = await self._dispatch_single_attempt(
                study_id=study_id,
                edge_id=edge_id,
                step_id=step_id,
                role=role,
                attempt_kind=attempt_kind,
                attempt_tag=attempt_tag,
                messages=messages,
                max_tokens=max_tokens,
                use_json_object_format=use_json_object_format,
                isolation_meta=isolation_meta,
                budget_controller=budget_controller,
            )
            last_req_key = req_key
            if status in {"budget_exhausted", "halted_in_flight"}:
                assert fail_kind is not None
                return GatewayCallResult(
                    ok=False,
                    outcome_kind=fail_kind,
                    request_key=req_key,
                    attempts_made=attempts,
                    diagnostic=diag,
                )
            if status == "reused":
                assert insp is not None
                parsed, v_kind, v_diag = self._validate_json_and_model(
                    insp.content_text, response_model, semantic_id_validator
                )
                if v_kind == "ok" and parsed is not None:
                    return GatewayCallResult(
                        ok=True,
                        outcome_kind="reused_cached",
                        parsed=parsed,
                        request_key=req_key,
                        finish_reason=insp.finish_reason,
                        prompt_tokens=insp.prompt_tokens,
                        completion_tokens=insp.completion_tokens,
                        total_tokens=insp.prompt_tokens + insp.completion_tokens,
                        attempts_made=0,
                        reused_from_store=True,
                    )
                inspected = insp
                break

            attempts += 1
            if insp is not None:
                total_prompt += insp.prompt_tokens
                total_comp += insp.completion_tokens

            if status == "transport_failed":
                if fail_kind == "rate_limited" and t_idx < self.max_rate_limit_retries:
                    if self.rate_limit_backoff_seconds > 0:
                        await asyncio.sleep(
                            min(30.0, self.rate_limit_backoff_seconds * (1.5**t_idx))
                        )
                    continue
                if (
                    fail_kind in {"timeout", "transport_error"}
                    and t_idx < self.max_transport_retries
                ):
                    if self.retry_backoff_seconds > 0:
                        await asyncio.sleep(self.retry_backoff_seconds * (2**t_idx))
                    continue
                assert fail_kind is not None
                return GatewayCallResult(
                    ok=False,
                    outcome_kind=fail_kind,
                    request_key=req_key,
                    prompt_tokens=total_prompt,
                    completion_tokens=total_comp,
                    total_tokens=total_prompt + total_comp,
                    attempts_made=attempts,
                    diagnostic=diag,
                )

            inspected = insp
            break

        assert inspected is not None
        if inspected.outcome_kind != "candidate_text":
            return GatewayCallResult(
                ok=False,
                outcome_kind=inspected.outcome_kind,
                request_key=last_req_key,
                finish_reason=inspected.finish_reason,
                prompt_tokens=total_prompt,
                completion_tokens=total_comp,
                total_tokens=total_prompt + total_comp,
                attempts_made=attempts,
                diagnostic=inspected.diagnostic,
            )

        parsed, v_kind, v_diag = self._validate_json_and_model(
            inspected.content_text, response_model, semantic_id_validator
        )
        if v_kind == "ok" and parsed is not None:
            return GatewayCallResult(
                ok=True,
                outcome_kind="complete_json",
                parsed=parsed,
                request_key=last_req_key,
                finish_reason=inspected.finish_reason,
                prompt_tokens=total_prompt,
                completion_tokens=total_comp,
                total_tokens=total_prompt + total_comp,
                attempts_made=attempts,
            )

        # L1 protocol / format error: allow at most ONE repair turn (`max_format_repair_attempts == 1`)
        if self.config.max_format_repair_attempts < 1:
            return GatewayCallResult(
                ok=False,
                outcome_kind=v_kind,
                request_key=last_req_key,
                finish_reason=inspected.finish_reason,
                prompt_tokens=total_prompt,
                completion_tokens=total_comp,
                total_tokens=total_prompt + total_comp,
                attempts_made=attempts,
                diagnostic=v_diag,
            )

        repair_messages = [
            *messages,
            {"role": "assistant", "content": inspected.content_text},
            {
                "role": "user",
                "content": FORMAT_REPAIR_PROMPT_TEMPLATE.format(diagnostic=v_diag),
            },
        ]
        rep_key, rep_status, rep_insp, rep_fail, rep_diag = (
            await self._dispatch_single_attempt(
                study_id=study_id,
                edge_id=edge_id,
                step_id=f"{step_id}:repair1",
                role=role,
                attempt_kind="format_repair",
                attempt_tag="format_repair_1",
                messages=repair_messages,
                max_tokens=max_tokens,
                use_json_object_format=use_json_object_format,
                isolation_meta=isolation_meta,
                budget_controller=budget_controller,
            )
        )
        if rep_status in {"budget_exhausted", "halted_in_flight", "transport_failed"}:
            assert rep_fail is not None
            return GatewayCallResult(
                ok=False,
                outcome_kind=rep_fail,
                request_key=last_req_key,
                repair_request_key=rep_key,
                prompt_tokens=total_prompt,
                completion_tokens=total_comp,
                total_tokens=total_prompt + total_comp,
                attempts_made=attempts + (1 if rep_status == "transport_failed" else 0),
                diagnostic=rep_diag,
            )

        assert rep_insp is not None
        if rep_status != "reused":
            attempts += 1
            total_prompt += rep_insp.prompt_tokens
            total_comp += rep_insp.completion_tokens

        if rep_insp.outcome_kind == "candidate_text":
            rep_parsed, rep_v_kind, rep_v_diag = self._validate_json_and_model(
                rep_insp.content_text, response_model, semantic_id_validator
            )
            if rep_v_kind == "ok" and rep_parsed is not None:
                return GatewayCallResult(
                    ok=True,
                    outcome_kind="repaired_json",
                    parsed=rep_parsed,
                    request_key=last_req_key,
                    repair_request_key=rep_key,
                    finish_reason=rep_insp.finish_reason,
                    prompt_tokens=total_prompt,
                    completion_tokens=total_comp,
                    total_tokens=total_prompt + total_comp,
                    attempts_made=attempts,
                )
            v_diag = rep_v_diag

        return GatewayCallResult(
            ok=False,
            outcome_kind="rejected_after_repair",
            request_key=last_req_key,
            repair_request_key=rep_key,
            finish_reason=rep_insp.finish_reason,
            prompt_tokens=total_prompt,
            completion_tokens=total_comp,
            total_tokens=total_prompt + total_comp,
            attempts_made=attempts,
            diagnostic=f"L1 REJECT after 1 repair attempt: {v_diag or rep_insp.diagnostic}",
        )

    async def invoke_vision_text(
        self,
        *,
        study_id: str,
        step_id: str,
        question: str,
        png_bytes: bytes,
        edge_id: str | None = None,
        vision_model_name: str = "qwen3.8-27b",
        max_tokens: int = 350,
        isolation_meta: dict[str, Any] | None = None,
        budget_controller: EdgeBudgetController | None = None,
    ) -> GatewayCallResult[Any]:
        """Execute an audited Level C multimodal check in `StudyStore` (`llm_requests` + `budget_ledger`)."""
        png_sha = hashlib.sha256(png_bytes).hexdigest()
        b64 = base64.b64encode(png_bytes).decode("ascii")
        wire_messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            }
        ]
        redacted_messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"[REDACTED_PNG_SHA256:{png_sha}]"},
                    },
                ],
            }
        ]
        est_in = max(512, estimate_messages_tokens(redacted_messages) + 1200)

        total_prompt = 0
        total_comp = 0
        attempts = 0
        last_req_key = ""
        inspected: RawCompletionInspection | None = None
        max_loop = max(self.max_transport_retries, self.max_rate_limit_retries)

        for t_idx in range(max_loop + 1):
            attempt_tag = "primary" if t_idx == 0 else f"retry_{t_idx}"
            attempt_kind: AttemptKind = (
                "visual_check" if t_idx == 0 else "transport_retry"
            )
            req_key, status, insp, fail_kind, diag = await self._dispatch_single_attempt(
                study_id=study_id,
                edge_id=edge_id,
                step_id=step_id,
                role="visual_verifier",
                attempt_kind=attempt_kind,
                attempt_tag=attempt_tag,
                messages=wire_messages,
                max_tokens=max_tokens,
                use_json_object_format=False,
                isolation_meta=isolation_meta,
                model_override=vision_model_name,
                redacted_messages_override=redacted_messages,
                estimated_input_tokens_override=est_in,
                budget_controller=budget_controller,
            )
            last_req_key = req_key
            if status in {"budget_exhausted", "halted_in_flight"}:
                assert fail_kind is not None
                return GatewayCallResult(
                    ok=False,
                    outcome_kind=fail_kind,
                    request_key=req_key,
                    attempts_made=attempts,
                    diagnostic=diag,
                )
            if status == "reused":
                assert insp is not None
                return GatewayCallResult(
                    ok=(insp.outcome_kind == "candidate_text"),
                    outcome_kind=(
                        "reused_cached"
                        if insp.outcome_kind == "candidate_text"
                        else insp.outcome_kind
                    ),
                    parsed=insp.content_text,
                    request_key=req_key,
                    finish_reason=insp.finish_reason,
                    prompt_tokens=insp.prompt_tokens,
                    completion_tokens=insp.completion_tokens,
                    total_tokens=insp.prompt_tokens + insp.completion_tokens,
                    attempts_made=0,
                    reused_from_store=True,
                    diagnostic=insp.diagnostic,
                )

            attempts += 1
            if insp is not None:
                total_prompt += insp.prompt_tokens
                total_comp += insp.completion_tokens

            if status == "transport_failed":
                if fail_kind == "rate_limited" and t_idx < self.max_rate_limit_retries:
                    if self.rate_limit_backoff_seconds > 0:
                        await asyncio.sleep(
                            min(30.0, self.rate_limit_backoff_seconds * (1.5**t_idx))
                        )
                    continue
                if (
                    fail_kind in {"timeout", "transport_error"}
                    and t_idx < self.max_transport_retries
                ):
                    if self.retry_backoff_seconds > 0:
                        await asyncio.sleep(self.retry_backoff_seconds * (2**t_idx))
                    continue
                assert fail_kind is not None
                return GatewayCallResult(
                    ok=False,
                    outcome_kind=fail_kind,
                    request_key=req_key,
                    prompt_tokens=total_prompt,
                    completion_tokens=total_comp,
                    total_tokens=total_prompt + total_comp,
                    attempts_made=attempts,
                    diagnostic=diag,
                )

            inspected = insp
            break

        assert inspected is not None
        return GatewayCallResult(
            ok=(inspected.outcome_kind == "candidate_text"),
            outcome_kind=(
                "complete_json"
                if inspected.outcome_kind == "candidate_text"
                else inspected.outcome_kind
            ),
            parsed=inspected.content_text,
            request_key=last_req_key,
            finish_reason=inspected.finish_reason,
            prompt_tokens=total_prompt,
            completion_tokens=total_comp,
            total_tokens=total_prompt + total_comp,
            attempts_made=attempts,
            diagnostic=inspected.diagnostic,
        )
