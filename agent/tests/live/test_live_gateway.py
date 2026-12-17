"""Opt-in live smoke test for `agent/llm.py` (`RUN_LIVE_GATEWAY_TESTS=1`)."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from dotenv import load_dotenv
from pydantic import BaseModel

from backend.storage import ROOT as REPO_ROOT

from agent.contracts import BudgetConfig
from agent.ledger import StudyLedger
from agent.llm import GatewayConfig, LLMGateway


class _PingOut(BaseModel):
    pong: bool


@unittest.skipUnless(os.getenv("RUN_LIVE_GATEWAY_TESTS") == "1", "Set RUN_LIVE_GATEWAY_TESTS=1 to run live gateway tests")
class TestLiveGateway(unittest.IsolatedAsyncioTestCase):
    async def test_live_structured_and_tools_call(self) -> None:
        load_dotenv(REPO_ROOT / ".env", interpolate=False)
        with tempfile.TemporaryDirectory() as tmp:
            ledger = StudyLedger(Path(tmp) / "live.sqlite3")
            ledger.init_ephemeral_study(
                "live_smoke",
                BudgetConfig(
                    max_llm_requests=5,
                    reserved_l4_review_requests=0,
                    reserved_report_synthesis_requests=0,
                ),
            )
            cfg = GatewayConfig.from_env(thinking_by_role={"explorer": False, "l4_verifier": False})
            gw = LLMGateway(cfg, ledger, study_id="live_smoke")
            try:
                res = await gw.chat_structured(
                    messages=[{"role": "user", "content": 'Return JSON {"pong": true}'}],
                    response_model=_PingOut,
                    role="l4_verifier",
                    step_id="ping",
                    max_tokens=64,
                )
                self.assertTrue(res.ok, res.error)
                self.assertTrue(res.parsed.pong)
            finally:
                await gw.aclose()


if __name__ == "__main__":
    unittest.main()
