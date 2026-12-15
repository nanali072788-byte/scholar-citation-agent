"""B03 unit & live-probe tests: AsyncOpenAI gateway, protocol classification, budget ledger, crash safety."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock

from dotenv import load_dotenv
import httpx
import openai

from backend.storage import ROOT

from agent.gateway import OpenAICompatibleGateway
from agent.schemas import ActionSelection, StrictModel
from agent.sources import load_study_input
from agent.store import StudyStore, make_request_key


class _ProbeAnswer(StrictModel):
    status: str
    answer: int


def _fake_completion(
    content: str | None = '{"status":"ok","answer":42}',
    *,
    finish_reason: str = "stop",
    tool_calls: list | None = None,
    refusal: str | None = None,
    prompt_tokens: int = 25,
    completion_tokens: int = 12,
) -> dict:
    return {
        "id": "chatcmpl-test",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls,
                    "refusal": refusal,
                },
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _mock_client(*side_effects: object) -> tuple[object, AsyncMock]:
    create_mock = AsyncMock(side_effect=list(side_effects))
    completions = type("Completions", (), {"create": create_mock})()
    chat = type("Chat", (), {"completions": completions})()
    client = type("FakeAsyncOpenAI", (), {"chat": chat})()
    return client, create_mock


class B03GatewayAndLedgerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "study.sqlite3"
        self.store = StudyStore(self.db_path)
        self.contract = load_study_input()
        self.study_id = "study_b03_test"
        self.store.init_or_load_study(self.study_id, self.contract)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    async def test_complete_json_cache_reuse_and_secret_redaction(self) -> None:
        secret = "sk-UnitTestSecretToken123456"
        client, create_mock = _mock_client(_fake_completion())
        gw = OpenAICompatibleGateway(
            self.contract.model,
            self.store,
            client=client,
            retry_backoff_seconds=0.0,
        )
        gw._secrets = (secret,)

        msgs = [
            {
                "role": "user",
                "content": f"Compute 6*7 in JSON. Debug token {secret} must be scrubbed.",
            }
        ]
        res1 = await gw.invoke_json(
            study_id=self.study_id,
            step_id="step_1",
            role="explorer",
            messages=msgs,
            response_model=_ProbeAnswer,
        )
        self.assertTrue(res1.ok)
        self.assertEqual(res1.outcome_kind, "complete_json")
        self.assertEqual(res1.parsed.answer, 42)
        self.assertEqual(create_mock.await_count, 1)

        # Verify SQLite ledger recorded tokens and scrubbed secret
        snap = self.store.get_budget_snapshot(self.study_id)
        self.assertEqual(snap.used_requests, 1)
        self.assertEqual(snap.reserved_requests, 0)
        self.assertEqual(snap.used_input_tokens, 25)
        self.assertEqual(snap.used_output_tokens, 12)

        raw_db_bytes = self.db_path.read_text(encoding="utf-8", errors="ignore")
        self.assertNotIn(secret, raw_db_bytes)

        # Second call with identical request key reuses completed SQLite row without calling SDK!
        res2 = await gw.invoke_json(
            study_id=self.study_id,
            step_id="step_1",
            role="explorer",
            messages=msgs,
            response_model=_ProbeAnswer,
        )
        self.assertTrue(res2.ok)
        self.assertEqual(res2.outcome_kind, "reused_cached")
        self.assertTrue(res2.reused_from_store)
        self.assertEqual(create_mock.await_count, 1)

    async def test_truncated_empty_tool_call_and_refusal_classification(self) -> None:
        client, _ = _mock_client(
            _fake_completion('{"status":"ok"', finish_reason="length"),
            _fake_completion("   ", finish_reason="stop"),
            _fake_completion(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"id": "call_1", "type": "function"}],
            ),
            _fake_completion(
                None,
                finish_reason="content_filter",
                refusal="Blocked by policy",
            ),
        )
        gw = OpenAICompatibleGateway(
            self.contract.model,
            self.store,
            client=client,
            retry_backoff_seconds=0.0,
        )
        msgs = [{"role": "user", "content": "Return JSON."}]

        r_trunc = await gw.invoke_json(
            study_id=self.study_id,
            step_id="s_trunc",
            role="explorer",
            messages=msgs,
            response_model=_ProbeAnswer,
        )
        self.assertFalse(r_trunc.ok)
        self.assertEqual(r_trunc.outcome_kind, "truncated")

        r_empty = await gw.invoke_json(
            study_id=self.study_id,
            step_id="s_empty",
            role="explorer",
            messages=msgs,
            response_model=_ProbeAnswer,
        )
        self.assertFalse(r_empty.ok)
        self.assertEqual(r_empty.outcome_kind, "empty_response")

        r_tool = await gw.invoke_json(
            study_id=self.study_id,
            step_id="s_tool",
            role="explorer",
            messages=msgs,
            response_model=_ProbeAnswer,
        )
        self.assertFalse(r_tool.ok)
        self.assertEqual(r_tool.outcome_kind, "unexpected_tool_call")

        r_ref = await gw.invoke_json(
            study_id=self.study_id,
            step_id="s_ref",
            role="explorer",
            messages=msgs,
            response_model=_ProbeAnswer,
        )
        self.assertFalse(r_ref.ok)
        self.assertEqual(r_ref.outcome_kind, "refusal")

    async def test_one_format_repair_and_forged_id_rejection(self) -> None:
        # Case A: malformed JSON repaired in 1 turn -> `repaired_json`
        # Case B: forged sentence ID fails initial check AND fails 1 repair -> `rejected_after_repair`
        client, create_mock = _mock_client(
            _fake_completion("not valid json {"),
            _fake_completion('{"status":"repaired","answer":7}'),
            _fake_completion(
                '{"call":{"action":"read_passages","version_id":"v1","passage_ids":["S_FORGED_999"]},'
                '"observed_ids":[],"gap":"need context","reason":"check"}'
            ),
            _fake_completion(
                '{"call":{"action":"read_passages","version_id":"v1","passage_ids":["S_STILL_FORGED"]},'
                '"observed_ids":[],"gap":"need context","reason":"check"}'
            ),
        )
        gw = OpenAICompatibleGateway(
            self.contract.model,
            self.store,
            client=client,
            retry_backoff_seconds=0.0,
        )

        repaired = await gw.invoke_json(
            study_id=self.study_id,
            step_id="s_repair_ok",
            role="explorer",
            messages=[{"role": "user", "content": "Give JSON."}],
            response_model=_ProbeAnswer,
        )
        self.assertTrue(repaired.ok)
        self.assertEqual(repaired.outcome_kind, "repaired_json")
        self.assertEqual(repaired.parsed.answer, 7)
        self.assertEqual(repaired.attempts_made, 2)

        allowed_ids = {"S_p1_001", "S_p1_002"}

        def _check_ids(sel: ActionSelection) -> str | None:
            if sel.call.action == "read_passages":
                bad = [pid for pid in sel.call.passage_ids if pid not in allowed_ids]
                if bad:
                    return f"Forged passage_ids not in document: {bad}"
            return None

        rejected = await gw.invoke_json(
            study_id=self.study_id,
            step_id="s_forged_id",
            role="explorer",
            messages=[{"role": "user", "content": "Select action."}],
            response_model=ActionSelection,
            semantic_id_validator=_check_ids,
        )
        self.assertFalse(rejected.ok)
        self.assertEqual(rejected.outcome_kind, "rejected_after_repair")
        self.assertIn("Forged passage_ids", rejected.diagnostic or "")
        self.assertEqual(create_mock.await_count, 4)

    async def test_timeout_and_rate_limit_bounded_retry(self) -> None:
        req = httpx.Request("POST", "https://models.sjtu.edu.cn/api/v1/chat/completions")
        resp_429 = httpx.Response(429, request=req)
        timeout_err = openai.APITimeoutError(request=req)
        rate_err = openai.RateLimitError("Too Many Requests", response=resp_429, body=None)

        client, create_mock = _mock_client(
            timeout_err,
            _fake_completion('{"status":"recovered","answer":1}'),
            rate_err,
            rate_err,
        )
        gw = OpenAICompatibleGateway(
            self.contract.model,
            self.store,
            client=client,
            max_transport_retries=1,
            retry_backoff_seconds=0.0,
        )

        rec = await gw.invoke_json(
            study_id=self.study_id,
            step_id="s_timeout_recover",
            role="explorer",
            messages=[{"role": "user", "content": "1"}],
            response_model=_ProbeAnswer,
        )
        self.assertTrue(rec.ok)
        self.assertEqual(rec.attempts_made, 2)

        rl = await gw.invoke_json(
            study_id=self.study_id,
            step_id="s_429_exhaust",
            role="explorer",
            messages=[{"role": "user", "content": "2"}],
            response_model=_ProbeAnswer,
        )
        self.assertFalse(rl.ok)
        self.assertEqual(rl.outcome_kind, "rate_limited")
        self.assertEqual(create_mock.await_count, 4)

    async def test_budget_exhausted_sends_zero_new_requests_and_respects_reserves(
        self,
    ) -> None:
        # Tight budget: total=3, reserved_l4=1, reserved_report=1 => explorer cap = 1!
        tight_contract = self.contract.model_copy(
            deep=True,
            update={
                "budget": self.contract.budget.model_copy(
                    update={
                        "max_llm_requests": 3,
                        "reserved_l4_review_requests": 1,
                        "reserved_report_synthesis_requests": 1,
                    }
                )
            },
        )
        tight_study = "study_tight_budget"
        self.store.init_or_load_study(tight_study, tight_contract)

        client, create_mock = _mock_client(
            _fake_completion('{"status":"ok","answer":1}'),
            _fake_completion('{"status":"l4_ok","answer":2}'),
        )
        gw = OpenAICompatibleGateway(
            tight_contract.model,
            self.store,
            client=client,
            retry_backoff_seconds=0.0,
        )

        # 1st explorer call uses explorer's 1 available slot
        r1 = await gw.invoke_json(
            study_id=tight_study,
            step_id="exp_1",
            role="explorer",
            messages=[{"role": "user", "content": "exp1"}],
            response_model=_ProbeAnswer,
        )
        self.assertTrue(r1.ok)
        self.assertEqual(create_mock.await_count, 1)

        # 2nd explorer call MUST be blocked by budget reserve -> ZERO network calls!
        r2 = await gw.invoke_json(
            study_id=tight_study,
            step_id="exp_2",
            role="explorer",
            messages=[{"role": "user", "content": "exp2"}],
            response_model=_ProbeAnswer,
        )
        self.assertFalse(r2.ok)
        self.assertEqual(r2.outcome_kind, "budget_exhausted")
        self.assertEqual(create_mock.await_count, 1)

        # Reserved L4 falsifier pool is still usable!
        r_l4 = await gw.invoke_json(
            study_id=tight_study,
            step_id="l4_1",
            role="l4_falsifier",
            messages=[{"role": "user", "content": "l4"}],
            response_model=_ProbeAnswer,
        )
        self.assertTrue(r_l4.ok)
        self.assertEqual(create_mock.await_count, 2)

    async def test_interrupted_in_flight_request_never_double_pays(self) -> None:
        msgs = [{"role": "user", "content": "Simulated crash while in-flight"}]
        req_key = make_request_key(
            study_id=self.study_id,
            edge_id="edge:crash",
            step_id="step_crash",
            role="explorer",
            model_name=self.contract.model.model_name,
            messages=msgs,
            attempt_tag="primary",
        )
        # Simulate Tx 1 pre-deduction succeeded, then process exited before Tx 2 settlement
        res = self.store.reserve_llm_request(
            request_key=req_key,
            study_id=self.study_id,
            edge_id="edge:crash",
            step_id="step_crash",
            role="explorer",
            attempt_kind="academic_step",
            model_name=self.contract.model.model_name,
            params={"model": self.contract.model.model_name},
            redacted_request={"messages": msgs},
            estimated_input_tokens=100,
        )
        self.assertEqual(res.action, "proceed")

        # On resume, gateway must NOT call `client.chat.completions.create` for that unknown in-flight key!
        client, create_mock = _mock_client(_fake_completion())
        gw = OpenAICompatibleGateway(
            self.contract.model,
            self.store,
            client=client,
            retry_backoff_seconds=0.0,
        )
        resumed = await gw.invoke_json(
            study_id=self.study_id,
            edge_id="edge:crash",
            step_id="step_crash",
            role="explorer",
            messages=msgs,
            response_model=_ProbeAnswer,
        )
        self.assertFalse(resumed.ok)
        self.assertEqual(resumed.outcome_kind, "halted_unknown_in_flight")
        create_mock.assert_not_awaited()

        # Reservation units were released cleanly and row marked `needs_reconciliation`
        snap = self.store.get_budget_snapshot(self.study_id)
        self.assertEqual(snap.reserved_requests, 0)
        rows = self.store.list_llm_requests(self.study_id)
        self.assertEqual(rows[0].status, "needs_reconciliation")

    async def test_live_sjtu_model_gateway_smoke_probe(self) -> None:
        load_dotenv(ROOT / ".env", interpolate=False)
        api_key = os.getenv(self.contract.model.api_key_env, "")
        if not api_key:
            self.skipTest("LLM_API_KEY not configured in .env")

        gw = OpenAICompatibleGateway(self.contract.model, self.store)
        try:
            res = await gw.invoke_json(
                study_id=self.study_id,
                step_id="live_smoke_probe",
                role="gateway_probe",
                messages=[
                    {
                        "role": "system",
                        "content": "Return ONLY a JSON object with keys `status` ('ok') and `answer` (integer).",
                    },
                    {
                        "role": "user",
                        "content": "What is 19 + 23? Reply in JSON.",
                    },
                ],
                response_model=_ProbeAnswer,
                max_tokens=128,
            )
        finally:
            await gw.aclose()
        self.assertTrue(res.ok, f"Live gateway failed: {res.outcome_kind} {res.diagnostic}")
        self.assertEqual(res.parsed.answer, 42)
        self.assertGreater(res.prompt_tokens, 0)
        self.assertGreater(res.completion_tokens, 0)

        # Ensure live API key never leaked into SQLite database file
        db_text = self.db_path.read_text(encoding="utf-8", errors="ignore")
        self.assertNotIn(api_key, db_text)


if __name__ == "__main__":
    unittest.main()
