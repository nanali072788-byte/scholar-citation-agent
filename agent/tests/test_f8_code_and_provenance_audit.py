"""F8 tests: Independent static code audit, fail-safe Git provenance, prompt/source SHA-256 coverage, and Layer A zero-diff."""
from __future__ import annotations

import ast
import hashlib
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.storage import ROOT

from agent.audit import compute_agent_source_sha256
from agent.blind_eval import _prompt_fingerprints
from agent.report import collect_dependency_versions
from agent.run import (
    _current_git_dirty,
    _prompt_bundle_sha256,
    _prompt_components_sha256,
)
from agent.schemas import (
    CitationSemantics,
    Claim,
    check_claim_semantics_projection_consistency,
)
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


class F8CodeAndProvenanceAuditTests(unittest.TestCase):
    def test_git_dirty_never_fabricates_clean_status_on_subprocess_failure(self) -> None:
        with patch("agent.run.subprocess.run", side_effect=FileNotFoundError("git missing")):
            self.assertTrue(
                _current_git_dirty(),
                "_current_git_dirty() must fail-safe to True (dirty) when git command fails!",
            )
        with patch(
            "agent.run.subprocess.run",
            side_effect=subprocess.CalledProcessError(128, ["git", "status", "--porcelain"]),
        ):
            self.assertTrue(_current_git_dirty())

    def test_source_and_prompt_sha256_cover_all_modules_configs_and_prompts(self) -> None:
        digest, per_file = compute_agent_source_sha256(ROOT)
        self.assertEqual(len(digest), 64)
        expected_py = {
            f"agent/{p.name}"
            for p in (ROOT / "agent").glob("*.py")
            if not p.name.startswith(".")
        }
        expected_cfg = {
            f"agent/config/{p.name}"
            for p in (ROOT / "agent" / "config").glob("*.json")
            if not p.name.startswith(".")
        }
        self.assertEqual(set(per_file.keys()), expected_py | expected_cfg)
        self.assertIn("agent/blind_eval.py", per_file)

        comps = _prompt_components_sha256()
        self.assertEqual(
            set(comps.keys()),
            {"explorer", "l4_falsifier", "report_synthesizer", "format_repair"},
        )
        b_sha, b_comps = _prompt_fingerprints()
        self.assertEqual(b_sha, _prompt_bundle_sha256())
        self.assertEqual(b_comps, comps)

        deps = collect_dependency_versions()
        for pkg in ("python", "pydantic", "openai", "httpx", "pypdf", "pymupdf", "requests", "python-dotenv"):
            self.assertIn(pkg, deps)
            self.assertNotEqual(deps[pkg], "not_installed", f"Required runtime package {pkg} missing!")

    def test_claim_model_copy_update_enforces_semantics_projection_invariant(self) -> None:
        sem = CitationSemantics(
            object="F5-TTS model",
            operation="use",
            purpose="dataset_generation",
            modification="none",
            evaluation=None,
            scope="SpeechEval synthesis",
            evidence_ids=["ev:1"],
        )
        c = Claim(
            claim_id="c:1",
            edge_id="e:1",
            subject="Sec 3",
            action="reuse_resource",
            object="F5-TTS model",
            scope="SpeechEval synthesis",
            sentiment="neutral",
            text="使用F5-TTS合成语音。",
            support_sets=[["ev:1"]],
            semantics=sem,
        )
        # Attempting to mutate `action`/`sentiment` or `scope` via `model_copy(update=...)` keeps projection consistent!
        c_mod = c.model_copy(
            update={
                "action": "extend",
                "sentiment": "positive",
                "scope": "SpeechEval Section 3.3",
            }
        )
        self.assertEqual(c_mod.action, "reuse_resource")
        self.assertEqual(c_mod.sentiment, "neutral")
        self.assertIsNone(c_mod.sentiment_target)
        self.assertEqual(c_mod.scope, "SpeechEval Section 3.3")
        self.assertIsNone(check_claim_semantics_projection_consistency(c_mod))

    def test_static_single_runner_zero_banned_frameworks_and_zero_layer_a_modifications(self) -> None:
        banned = {"pydantic_ai", "langgraph", "agno", "mcp", "langchain"}
        action_sel_sites: list[str] = []
        for p in sorted((ROOT / "agent").glob("*.py")):
            src = p.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for al in node.names:
                        self.assertNotIn(al.name.split(".")[0], banned, f"Banned import in {p.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], banned, f"Banned import in {p.name}")
            if "response_model=ActionSelection" in src:
                action_sel_sites.append(p.name)
        self.assertEqual(action_sel_sites, ["review.py"])

        # Verify Layer A (`backend/` and root `tests/`) has ZERO git diff from pre-F0 baseline `c481b87`
        diff_out = subprocess.check_output(
            ["git", "diff", "c481b87", "--", "backend", "tests"],
            cwd=str(ROOT),
            text=True,
        ).strip()
        self.assertEqual(diff_out, "", f"Layer A files were modified: {diff_out[:200]}")


if __name__ == "__main__":
    unittest.main()
