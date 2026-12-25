"""Dual-endpoint, Prefix-KV-Cache-friendly OpenAI-compatible gateway (`agent/llm.py`).

Key capabilities:
1. Optional text/vision endpoint separation via environment variables or config:
   - Text/default: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`
   - Vision (optional; inherits text endpoint when unset): `VISION_LLM_BASE_URL`,
     `VISION_LLM_API_KEY`, `VISION_LLM_MODEL`
2. Hard guard enforcing `tools` and `response_format` mutual exclusion (required by
   vLLM endpoints where constrained decoding blocks tool calling).
3. Per-role configurable `extra_body` / `enable_thinking` (`chat_template_kwargs`),
   capturing both `message.reasoning` and `usage.prompt_tokens_details.cached_tokens`.
4. Proactive RPM rate limiting (`aiolimiter`) when configured + `tenacity` exponential
   jitter retry respecting `Retry-After` (429 retries NEVER deduct study request budget).
5. Automatic graceful downgrade from `response_format=json_schema` to `json_object` on
   gateways that do not support strict JSON schema decoding.
"""
from __future__ import annotations

from .defaults import DEFAULTS

import asyncio
import base64
import json
import os
import random
import re
import time
from typing import Any, TypeVar

from aiolimiter import AsyncLimiter
import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field

from .ledger import StudyLedger, make_request_key, redact_sensitive

TModel = TypeVar("TModel", bound=BaseModel)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class EndpointConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str
    api_key: str = "EMPTY"
    model_name: str
    extra_body: dict[str, Any] = Field(default_factory=dict)
    rpm_limit: int | None = None
    timeout_seconds: float = 240.0
    supports_json_schema: bool = True


class GatewayConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: EndpointConfig
    vision: EndpointConfig | None = None
    l4_verifier: EndpointConfig | None = None
    temperature: float = 0.0
    thinking_by_role: dict[str, bool] = Field(default_factory=dict)
    max_retries: int = 4

    @property
    def effective_vision(self) -> EndpointConfig:
        return self.vision if self.vision is not None else self.text

    @property
    def effective_l4_verifier(self) -> EndpointConfig:
        return self.l4_verifier if self.l4_verifier is not None else self.text

    @property
    def is_heterogeneous_l4(self) -> bool:
        eff = self.effective_l4_verifier
        return eff.model_name != self.text.model_name or eff.base_url.rstrip("/") != self.text.base_url.rstrip("/")

    @property
    def has_vision_capability(self) -> bool:
        if self.vision is not None:
            return True
        env_vis = os.getenv("LLM_SUPPORTS_VISION", "").strip().lower()
        if env_vis in {"1", "true", "yes", "on"}:
            return True
        if env_vis in {"0", "false", "no", "off"}:
            return False
        m_low = self.text.model_name.lower()
        return any(
            tok in m_low
            for tok in ("vl", "vision", "multimodal", "omni", "gpt-4o", "gpt-4.1", "gemini", "claude-3", "claude-sonnet", "pixtral")
        )

    @classmethod
    def from_env(
        cls,
        *,
        default_model: str = "deepseek-chat",
        default_base_url: str = DEFAULTS["base_url"],
        thinking_by_role: dict[str, bool] | None = None,
        rpm_limit: int | None = None,
        temperature: float = 0.0,
    ) -> "GatewayConfig":
        base_url = os.getenv("LLM_BASE_URL") or default_base_url
        api_key = os.getenv("LLM_API_KEY") or "EMPTY"
        model_name = os.getenv("LLM_MODEL") or default_model
        env_rpm = os.getenv("LLM_RPM_LIMIT")
        eff_rpm = int(env_rpm) if (env_rpm and env_rpm.isdigit()) else rpm_limit

        text_cfg = EndpointConfig(
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            rpm_limit=eff_rpm,
        )

        v_url = os.getenv("VISION_LLM_BASE_URL")
        v_key = os.getenv("VISION_LLM_API_KEY")
        v_model = os.getenv("VISION_LLM_MODEL")
        vision_cfg: EndpointConfig | None = None
        if v_url or v_key or v_model:
            vision_cfg = EndpointConfig(
                base_url=v_url or base_url,
                api_key=v_key or api_key,
                model_name=v_model or model_name,
                rpm_limit=eff_rpm,
            )

        l4_url = os.getenv("L4_VERIFIER_BASE_URL")
        l4_key = os.getenv("L4_VERIFIER_API_KEY")
        l4_model = os.getenv("L4_VERIFIER_MODEL")
        l4_cfg: EndpointConfig | None = None
        if l4_url or l4_key or l4_model:
            l4_cfg = EndpointConfig(
                base_url=l4_url or base_url,
                api_key=l4_key or api_key,
                model_name=l4_model or model_name,
                rpm_limit=eff_rpm,
            )

        t_map = dict(thinking_by_role or {})
        env_think = os.getenv("LLM_ENABLE_THINKING")
        if env_think is not None and env_think.strip() != "":
            flag = env_think.strip().lower() in {"1", "true", "yes", "on"}
            for r in (
                "explorer",
                "l4_verifier",
                "biblio_resolver",
                "contribution_extractor",
                "report_synthesizer",
                "lead_selector",
                "honor_verifier",
                "scholar_compiler",
                "ecosystem_analyst",
            ):
                t_map.setdefault(r, flag)

        return cls(
            text=text_cfg,
            vision=vision_cfg,
            l4_verifier=l4_cfg,
            temperature=temperature,
            thinking_by_role=t_map,
        )


class ToolCallItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    parse_error: str | None = None


class ChatResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool
    request_key: str
    content: str = ""
    tool_calls: list[ToolCallItem] = Field(default_factory=list)
    reasoning: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    elapsed_ms: int = 0
    reused_from_ledger: bool = False
    error: str | None = None


class StructuredResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool
    request_key: str
    parsed: Any = None
    raw_content: str = ""
    reasoning: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    elapsed_ms: int = 0
    error: str | None = None


def _extract_cached_tokens(usage_dict: dict[str, Any]) -> int:
    if not usage_dict:
        return 0
    details = usage_dict.get("prompt_tokens_details") or {}
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        return int(details["cached_tokens"])
    if usage_dict.get("prompt_cache_hit_tokens") is not None:
        return int(usage_dict["prompt_cache_hit_tokens"])
    return 0


def _extract_reasoning(msg_dict: dict[str, Any]) -> str | None:
    for key in ("reasoning", "reasoning_content"):
        val = msg_dict.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_json_text(raw: str) -> str:
    cleaned = _THINK_TAG_RE.sub("", raw or "").strip()
    if "```" in cleaned:
        m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _parse_retry_after(exc: BaseException) -> float | None:
    resp = getattr(exc, "response", None)
    if resp is None:
        return None
    headers = getattr(resp, "headers", None) or {}
    ra = headers.get("retry-after") or headers.get("Retry-After")
    if ra:
        try:
            return max(0.5, min(60.0, float(ra)))
        except ValueError:
            return None
    return None


def _parse_completion_payload(raw_dict: dict[str, Any]) -> tuple[str, list[ToolCallItem], str | None, str | None, int, int, int]:
    choices = raw_dict.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    finish = choices[0].get("finish_reason") if choices else None
    content = str(msg.get("content") or "")
    reasoning = _extract_reasoning(msg)

    tool_calls: list[ToolCallItem] = []
    for idx, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        args_raw = str(fn.get("arguments") or "{}")
        parsed_args: dict[str, Any] = {}
        p_err: str | None = None
        try:
            obj = json.loads(args_raw)
            if isinstance(obj, dict):
                parsed_args = obj
            else:
                p_err = f"Expected JSON object for tool args, got {type(obj).__name__}"
        except json.JSONDecodeError as exc:
            p_err = f"Invalid JSON tool arguments: {exc}"
        tool_calls.append(
            ToolCallItem(
                id=str(tc.get("id") or f"call_{idx}"),
                name=str(fn.get("name") or ""),
                arguments_raw=args_raw,
                arguments=parsed_args,
                parse_error=p_err,
            )
        )

    usage = raw_dict.get("usage") or {}
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    cached = _extract_cached_tokens(usage)
    return content, tool_calls, reasoning, finish, pt, ct, cached


class LLMGateway:
    """Async OpenAI-compatible gateway with dual endpoints, KV-cache hygiene, and SQLite auditing."""

    def __init__(
        self,
        config: GatewayConfig,
        ledger: StudyLedger,
        *,
        study_id: str,
        text_client: AsyncOpenAI | None = None,
        vision_client: AsyncOpenAI | None = None,
        l4_verifier_client: AsyncOpenAI | None = None,
        cache_only: bool = False,
    ) -> None:
        self.cache_only = cache_only
        self.config = config
        self.ledger = ledger
        self.study_id = study_id
        self._owns_clients = (
            text_client is None and vision_client is None and l4_verifier_client is None
        )

        self.text_client = text_client or AsyncOpenAI(
            api_key=config.text.api_key,
            base_url=config.text.base_url,
            max_retries=0,
            timeout=float(config.text.timeout_seconds),
        )
        v_cfg = config.effective_vision
        if vision_client is not None:
            self.vision_client = vision_client
        elif config.vision is None:
            self.vision_client = self.text_client
        else:
            self.vision_client = AsyncOpenAI(
                api_key=v_cfg.api_key,
                base_url=v_cfg.base_url,
                max_retries=0,
                timeout=float(v_cfg.timeout_seconds),
            )

        l4_cfg = config.effective_l4_verifier
        if l4_verifier_client is not None:
            self.l4_verifier_client = l4_verifier_client
        elif config.l4_verifier is None:
            self.l4_verifier_client = self.text_client
        else:
            self.l4_verifier_client = AsyncOpenAI(
                api_key=l4_cfg.api_key,
                base_url=l4_cfg.base_url,
                max_retries=0,
                timeout=float(l4_cfg.timeout_seconds),
            )

        self._text_limiter = (
            AsyncLimiter(config.text.rpm_limit, 60.0) if config.text.rpm_limit else None
        )
        self._vision_limiter = (
            AsyncLimiter(v_cfg.rpm_limit, 60.0) if v_cfg.rpm_limit else None
        )
        self._l4_limiter = (
            AsyncLimiter(l4_cfg.rpm_limit, 60.0)
            if (config.l4_verifier is not None and l4_cfg.rpm_limit)
            else self._text_limiter
        )
        self._json_schema_supported = config.text.supports_json_schema
        self._l4_json_schema_supported = l4_cfg.supports_json_schema
        self._secrets = tuple(
            s for s in (config.text.api_key, v_cfg.api_key, l4_cfg.api_key) if s and s != "EMPTY"
        )

    async def aclose(self) -> None:
        if self._owns_clients:
            closed_ids: set[int] = set()
            for cl in (self.text_client, self.vision_client, self.l4_verifier_client):
                if id(cl) not in closed_ids:
                    closed_ids.add(id(cl))
                    await cl.close()

    def _build_extra_body(self, endpoint: EndpointConfig, role: str) -> dict[str, Any] | None:
        body = dict(endpoint.extra_body)
        if role.endswith("_nothink_retry"):
            ctk = dict(body.get("chat_template_kwargs") or {})
            ctk["enable_thinking"] = False
            body["chat_template_kwargs"] = ctk
        elif self.config.thinking_by_role:
            ctk = dict(body.get("chat_template_kwargs") or {})
            # Explicitly default unlisted auxiliary roles (e.g. `vision`) to False whenever
            # per-role thinking is configured so they never stall on server-default reasoning.
            ctk["enable_thinking"] = bool(self.config.thinking_by_role.get(role, False))
            body["chat_template_kwargs"] = ctk
        return body or None

    async def _raw_chat(
        self,
        *,
        client: AsyncOpenAI,
        endpoint: EndpointConfig,
        limiter: AsyncLimiter | None,
        role: str,
        edge_id: str | None,
        step_id: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult:
        # HARD INVARIANT: never combine tools and response_format (vLLM blocks tool calling)
        if tools and response_format is not None:
            raise ValueError(
                "Mutual exclusion violated: cannot pass both `tools` and `response_format` in one request."
            )

        extra_body = self._build_extra_body(endpoint, role)
        eff_max_tokens = max_tokens
        if extra_body and (extra_body.get("chat_template_kwargs") or {}).get("enable_thinking") is True:
            eff_max_tokens = max(max_tokens, 3584)
        req_payload: dict[str, Any] = {
            "model": endpoint.model_name,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": eff_max_tokens,
        }
        if tools:
            req_payload["tools"] = tools
            if tool_choice is not None:
                req_payload["tool_choice"] = tool_choice
        if response_format is not None:
            req_payload["response_format"] = response_format
        if extra_body:
            req_payload["extra_body"] = extra_body

        redacted_obj = redact_sensitive(req_payload, extra_secrets=self._secrets)
        redacted_json = json.dumps(redacted_obj, ensure_ascii=False, sort_keys=True)
        request_key = make_request_key(
            study_id=self.study_id,
            edge_id=edge_id,
            step_id=step_id,
            role=role,
            model_name=endpoint.model_name,
            payload=redacted_obj,
        )

        if self.cache_only:
            completed = self.ledger.completed_request(request_key)
            if not completed:
                return ChatResult(ok=False, request_key=request_key, error="offline_cache_miss")

        # Transaction 1: reserve or reuse cached response
        resv = self.ledger.reserve_request(
            study_id=self.study_id,
            request_key=request_key,
            edge_id=edge_id,
            step_id=step_id,
            role=role,
            model_name=endpoint.model_name,
            endpoint_url=endpoint.base_url,
            redacted_request_json=redacted_json,
        )
        if resv.decision == "reuse_completed" and resv.existing and resv.existing.raw_response_json:
            raw_dict = json.loads(resv.existing.raw_response_json)
            content, tcs, reasoning, finish, pt, ct, cached = _parse_completion_payload(raw_dict)
            return ChatResult(
                ok=True,
                request_key=request_key,
                content=content,
                tool_calls=tcs,
                reasoning=reasoning,
                finish_reason=finish,
                prompt_tokens=pt,
                completion_tokens=ct,
                cached_tokens=cached,
                elapsed_ms=resv.existing.elapsed_ms,
                reused_from_ledger=True,
            )
        if resv.decision != "proceed":
            return ChatResult(ok=False, request_key=request_key, error=resv.reason)

        # Network dispatch with proactive RPM limiter + jittered Retry-After backoff
        last_err: str = "unknown_error"
        t0 = time.perf_counter()
        for attempt in range(self.config.max_retries + 1):
            if limiter is not None:
                await limiter.acquire()
            try:
                resp = await client.chat.completions.create(**req_payload)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                raw_dict = resp.model_dump(mode="json")
                content, tcs, reasoning, finish, pt, ct, cached = _parse_completion_payload(raw_dict)
                # Transaction 2: atomic archive + budget settle
                self.ledger.settle_request(
                    study_id=self.study_id,
                    request_key=request_key,
                    succeeded=True,
                    raw_response_json=json.dumps(raw_dict, ensure_ascii=False),
                    reasoning_text=reasoning,
                    finish_reason=finish,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    cached_tokens=cached,
                    elapsed_ms=elapsed_ms,
                    bill_request=True,
                )
                return ChatResult(
                    ok=True,
                    request_key=request_key,
                    content=content,
                    tool_calls=tcs,
                    reasoning=reasoning,
                    finish_reason=finish,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    cached_tokens=cached,
                    elapsed_ms=elapsed_ms,
                )
            except openai.RateLimitError as exc:
                last_err = f"rate_limited:{exc}"
                if attempt < self.config.max_retries:
                    delay = _parse_retry_after(exc) or min(30.0, (2.0 ** attempt) * 2.5)
                    await asyncio.sleep(delay + random.uniform(0.2, 1.2))
                    continue
                # 429 exhaustion NEVER burns study request quota
                self.ledger.settle_request(
                    study_id=self.study_id,
                    request_key=request_key,
                    succeeded=False,
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                    error_text=last_err[:500],
                    bill_request=False,
                )
                return ChatResult(ok=False, request_key=request_key, error=last_err)
            except (openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as exc:
                last_err = f"{type(exc).__name__}:{exc}"
                if attempt < self.config.max_retries:
                    await asyncio.sleep(min(20.0, (2.0 ** attempt) * 1.5) + random.uniform(0.1, 0.8))
                    continue
                self.ledger.settle_request(
                    study_id=self.study_id,
                    request_key=request_key,
                    succeeded=False,
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                    error_text=last_err[:500],
                    bill_request=False,
                )
                return ChatResult(ok=False, request_key=request_key, error=last_err)
            except openai.BadRequestError as exc:
                last_err = f"bad_request:{exc}"
                self.ledger.settle_request(
                    study_id=self.study_id,
                    request_key=request_key,
                    succeeded=False,
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                    error_text=last_err[:500],
                    bill_request=False,
                )
                return ChatResult(ok=False, request_key=request_key, error=last_err)
            except openai.APIError as exc:
                last_err = f"{type(exc).__name__}:{exc}"
                self.ledger.settle_request(
                    study_id=self.study_id,
                    request_key=request_key,
                    succeeded=False,
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                    error_text=last_err[:500],
                    bill_request=False,
                )
                return ChatResult(ok=False, request_key=request_key, error=last_err)

        return ChatResult(ok=False, request_key=request_key, error=last_err)

    async def chat_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: Any = "auto",
        role: str = "explorer",
        edge_id: str | None = None,
        step_id: str,
        max_tokens: int = 3072,
    ) -> ChatResult:
        return await self._raw_chat(
            client=self.text_client,
            endpoint=self.config.text,
            limiter=self._text_limiter,
            role=role,
            edge_id=edge_id,
            step_id=step_id,
            messages=messages,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_format=None,
        )

    async def chat_structured(
        self,
        *,
        messages: list[dict[str, Any]],
        response_model: type[TModel],
        role: str,
        edge_id: str | None = None,
        step_id: str,
        max_tokens: int = 2048,
    ) -> StructuredResult:
        """Single-shot structured call (NO tools) using strict `json_schema` with `json_object` fallback."""
        use_l4_ep = role.startswith("l4_verifier") and self.config.l4_verifier is not None
        active_client = self.l4_verifier_client if use_l4_ep else self.text_client
        active_ep = self.config.effective_l4_verifier if use_l4_ep else self.config.text
        active_limiter = self._l4_limiter if use_l4_ep else self._text_limiter
        schema_ok = self._l4_json_schema_supported if use_l4_ep else self._json_schema_supported

        schema = response_model.model_json_schema()
        if schema_ok:
            rf: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_model.__name__,
                    "strict": False,
                    "schema": schema,
                },
            }
        else:
            rf = {"type": "json_object"}

        res = await self._raw_chat(
            client=active_client,
            endpoint=active_ep,
            limiter=active_limiter,
            role=role,
            edge_id=edge_id,
            step_id=step_id,
            messages=messages,
            max_tokens=max_tokens,
            tools=None,
            response_format=rf,
        )
        # Transparent fallback if endpoint rejects `json_schema` (e.g. DeepSeek)
        if not res.ok and res.error and "bad_request" in res.error and schema_ok:
            if use_l4_ep:
                self._l4_json_schema_supported = False
            else:
                self._json_schema_supported = False
            res = await self._raw_chat(
                client=active_client,
                endpoint=active_ep,
                limiter=active_limiter,
                role=role,
                edge_id=edge_id,
                step_id=f"{step_id}:json_obj",
                messages=messages,
                max_tokens=max_tokens,
                tools=None,
                response_format={"type": "json_object"},
            )

        if not res.ok:
            return StructuredResult(
                ok=False,
                request_key=res.request_key,
                error=res.error,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                cached_tokens=res.cached_tokens,
                elapsed_ms=res.elapsed_ms,
            )

        # If thinking mode (explicit or server-default) exhausted max_tokens before emitting JSON content, retry once non-thinking
        if not res.content.strip() and (
            res.finish_reason == "length"
            or bool(res.reasoning)
            or bool(self.config.thinking_by_role.get(role))
        ):
            res = await self._raw_chat(
                client=active_client,
                endpoint=active_ep,
                limiter=active_limiter,
                role=f"{role}_nothink_retry",
                edge_id=edge_id,
                step_id=f"{step_id}:nothink",
                messages=messages,
                max_tokens=max(max_tokens, 2560),
                tools=None,
                response_format=rf,
            )
            if not res.ok:
                return StructuredResult(
                    ok=False,
                    request_key=res.request_key,
                    error=res.error,
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=res.completion_tokens,
                    cached_tokens=res.cached_tokens,
                    elapsed_ms=res.elapsed_ms,
                )

        try:
            json_str = _extract_json_text(res.content)
            parsed = response_model.model_validate_json(json_str)
            return StructuredResult(
                ok=True,
                request_key=res.request_key,
                parsed=parsed,
                raw_content=res.content,
                reasoning=res.reasoning,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                cached_tokens=res.cached_tokens,
                elapsed_ms=res.elapsed_ms,
            )
        except Exception as exc:
            return StructuredResult(
                ok=False,
                request_key=res.request_key,
                raw_content=res.content,
                reasoning=res.reasoning,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                cached_tokens=res.cached_tokens,
                elapsed_ms=res.elapsed_ms,
                error=f"validation_error:{exc}",
            )

    async def inspect_image(
        self,
        *,
        png_bytes: bytes,
        question: str,
        edge_id: str | None = None,
        step_id: str,
        max_tokens: int = 800,
    ) -> ChatResult:
        """Multimodal region inspection routing to `effective_vision` endpoint."""
        b64 = base64.b64encode(png_bytes).decode("ascii")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ]
        return await self._raw_chat(
            client=self.vision_client,
            endpoint=self.config.effective_vision,
            limiter=self._vision_limiter,
            role="vision",
            edge_id=edge_id,
            step_id=step_id,
            messages=messages,
            max_tokens=max_tokens,
            tools=None,
            response_format=None,
        )
