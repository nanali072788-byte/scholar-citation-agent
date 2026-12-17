"""Domain tests for `agent/llm.py` and `agent/ledger.py`."""
from __future__ import annotations

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from pydantic import BaseModel

from agent.contracts import BudgetConfig
from agent.ledger import StudyLedger, redact_sensitive, sanitize_endpoint_url
from agent.llm import EndpointConfig, GatewayConfig, LLMGateway
from agent.selection import _LLMContributionSchema


class _FakeResp:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def model_dump(self, mode: str = "json") -> dict:
        return self._payload


class _FakeCompletions:
    def __init__(self, responses: list[dict]) -> None:
        self.calls: list[dict] = []
        self._responses = list(responses)

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResp(self._responses.pop(0))


class _FakeClient:
    def __init__(self, responses: list[dict]) -> None:
        self.chat = type("Chat", (), {"completions": _FakeCompletions(responses)})()

    async def close(self) -> None:
        pass


class _SimpleOut(BaseModel):
    label: str


class TestLLMAndLedger(unittest.IsolatedAsyncioTestCase):
    async def test_tools_and_response_format_mutual_exclusion_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = StudyLedger(Path(tmp) / "test.sqlite3")
            ledger.init_ephemeral_study(
                "s1",
                BudgetConfig(
                    max_llm_requests=10,
                    reserved_l4_review_requests=0,
                    reserved_report_synthesis_requests=0,
                ),
            )
            cfg = GatewayConfig(
                text=EndpointConfig(base_url="http://mock/v1", api_key="sk-secret-token-123456", model_name="m1")
            )
            fake = _FakeClient([])
            gw = LLMGateway(cfg, ledger, study_id="s1", text_client=fake)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                await gw._raw_chat(
                    client=fake,  # type: ignore[arg-type]
                    endpoint=cfg.text,
                    limiter=None,
                    role="explorer",
                    edge_id="e1",
                    step_id="t1",
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=100,
                    tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}],
                    response_format={"type": "json_object"},
                )

    async def test_thinking_config_cached_tokens_reasoning_and_ledger_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = StudyLedger(Path(tmp) / "test.sqlite3")
            ledger.init_ephemeral_study(
                "s1",
                BudgetConfig(
                    max_llm_requests=10,
                    reserved_l4_review_requests=0,
                    reserved_report_synthesis_requests=0,
                ),
            )
            cfg = GatewayConfig(
                text=EndpointConfig(base_url="http://mock/v1", api_key="sk-topsecret-999999", model_name="qwen27b"),
                thinking_by_role={"explorer": False, "l4_verifier": True},
            )
            fake = _FakeClient(
                [
                    {
                        "choices": [{"finish_reason": "stop", "message": {"content": '{"label": "ok"}', "reasoning": "step-by-step"}}],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 180}},
                    },
                    {
                        "choices": [{"finish_reason": "stop", "message": {"content": "Figure shows bar chart"}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 15},
                    },
                ]
            )
            gw = LLMGateway(cfg, ledger, study_id="s1", text_client=fake)  # type: ignore[arg-type]

            r1 = await gw.chat_structured(
                messages=[{"role": "user", "content": "classify"}],
                response_model=_SimpleOut,
                role="l4_verifier",
                edge_id="e1",
                step_id="l4_1",
            )
            self.assertTrue(r1.ok)
            self.assertEqual(r1.parsed.label, "ok")
            self.assertEqual(r1.cached_tokens, 180)
            self.assertEqual(r1.reasoning, "step-by-step")
            self.assertEqual(fake.chat.completions.calls[0]["extra_body"], {"chat_template_kwargs": {"enable_thinking": True}})

            # Exact same request key reuses completed ledger row with 0 extra network calls
            r1_dup = await gw.chat_structured(
                messages=[{"role": "user", "content": "classify"}],
                response_model=_SimpleOut,
                role="l4_verifier",
                edge_id="e1",
                step_id="l4_1",
            )
            self.assertTrue(r1_dup.ok)
            self.assertEqual(len(fake.chat.completions.calls), 1)

            # Auxiliary `vision` role defaults enable_thinking=False and redacts base64 PNG in ledger!
            vr = await gw.inspect_image(png_bytes=b"\x89PNG\r\n\x1a\nfakepng", question="read chart", edge_id="e1", step_id="v1")
            self.assertTrue(vr.ok)
            self.assertEqual(fake.chat.completions.calls[1]["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
            rows = ledger.list_llm_requests("s1")
            self.assertEqual(len(rows), 2)
            with closing(sqlite3.connect(ledger.db_path)) as conn:
                req_jsons = [
                    r[0]
                    for r in conn.execute(
                        "SELECT redacted_request_json FROM llm_requests WHERE study_id=? ORDER BY created_at",
                        ("s1",),
                    ).fetchall()
                ]
            self.assertEqual(len(req_jsons), 2)
            self.assertNotIn("sk-topsecret-999999", "\n".join(req_jsons))
            self.assertIn("[REDACTED_IMAGE_BASE64_SHA256:", "\n".join(req_jsons))

    def test_zero_code_env_switching_sjtu_dual_endpoint(self) -> None:
        env = {
            "LLM_BASE_URL": "https://models.sjtu.edu.cn/api/v1",
            "LLM_API_KEY": "sk-sjtu-text-key",
            "LLM_MODEL": "deepseek-chat",
            "VISION_LLM_BASE_URL": "https://models.sjtu.edu.cn/api/v1",
            "VISION_LLM_MODEL": "qwen3.8-27b",
            "LLM_RPM_LIMIT": "18",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = GatewayConfig.from_env()
            self.assertEqual(cfg.text.model_name, "deepseek-chat")
            self.assertEqual(cfg.effective_vision.model_name, "qwen3.8-27b")
            self.assertEqual(cfg.text.rpm_limit, 18)

    def test_redact_sensitive_scrubs_keys_and_data_urls(self) -> None:
        out = redact_sensitive({"auth": "Bearer sk-abcdefghijklmno", "img": "data:image/png;base64,AAAA"})
        self.assertNotIn("sk-abcdefghijklmno", str(out))
        self.assertIn("[REDACTED_IMAGE_BASE64_SHA256:", out["img"])

    async def test_endpoint_sanitization_and_strict_contribution_schema(self) -> None:
        self.assertEqual(
            sanitize_endpoint_url("https://models.sjtu.edu.cn/api/v1"),
            "https://models.sjtu.edu.cn/api/v1",
        )
        self.assertEqual(
            sanitize_endpoint_url("https://internal-gateway.corp.example.org/v1?key=secret"),
            "https://[REDACTED_CUSTOM_GATEWAY]/v1",
        )
        schema_req = set(_LLMContributionSchema.model_json_schema().get("required", []))
        self.assertEqual(schema_req, {"name", "kind", "aliases", "generic_mechanisms"})

        with tempfile.TemporaryDirectory() as tmp:
            ledger = StudyLedger(Path(tmp) / "san.sqlite3")
            ledger.init_ephemeral_study(
                "s_san",
                BudgetConfig(max_llm_requests=5, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0),
            )
            fake = _FakeClient(
                [
                    {
                        "choices": [{"finish_reason": "stop", "message": {"content": '{"label": "ok"}'}}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                    }
                ]
            )
            gw = LLMGateway(
                GatewayConfig(
                    text=EndpointConfig(
                        base_url="https://internal-gateway.corp.example.org/v1",
                        api_key="sk-secret",
                        model_name="m1",
                    )
                ),
                ledger,
                study_id="s_san",
                text_client=fake,  # type: ignore[arg-type]
            )
            r = await gw.chat_structured(
                messages=[{"role": "user", "content": "hi"}],
                response_model=_SimpleOut,
                role="l4_verifier",
                edge_id="e1",
                step_id="s1",
            )
            self.assertTrue(r.ok)
            with closing(sqlite3.connect(ledger.db_path)) as conn:
                ep = conn.execute("SELECT endpoint_url FROM llm_requests WHERE study_id='s_san'").fetchone()[0]
            self.assertEqual(ep, "https://[REDACTED_CUSTOM_GATEWAY]/v1")


if __name__ == "__main__":
    unittest.main()
