"""AST static architecture, anti-overfitting, CLI hygiene, and input integrity audit."""
from __future__ import annotations

import ast
import re
from pathlib import Path
import unittest

from backend.storage import ROOT as REPO_ROOT

from agent.__main__ import build_parser

AGENT_DIR = REPO_ROOT / "agent"
BANNED_LEGACY_MODULES = {
    "pydantic_ai",
    "pydantic_graph",
    "runtime",
    "context",
    "review",
    "verification",
    "reading",
    "retrieval",
    "pdf_norm",
    "schemas",
    "biblio",
    "gateway",
    "store",
}
LEAKED_BENCHMARK_TOKENS = ("F5-TTS", "MetaSQL", "CoVoMix2", "LGESQL", "Ren et al., 2018b", "Geely")


class TestStaticArchitectureAudit(unittest.TestCase):
    def test_no_legacy_or_banned_framework_imports_anywhere_in_agent(self) -> None:
        violations: list[str] = []
        for py in sorted(AGENT_DIR.glob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in BANNED_LEGACY_MODULES:
                            violations.append(f"{py.name}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = (node.module or "").split(".")[0]
                    if mod in BANNED_LEGACY_MODULES:
                        violations.append(f"{py.name}: from {node.module} import ...")
        self.assertEqual(violations, [], f"Banned imports detected: {violations}")

    def test_zero_leaked_benchmark_examples_in_prompts_and_selection(self) -> None:
        for fname in ("prompts.py", "selection.py", "investigator.py", "verifier.py", "report.py"):
            txt = (AGENT_DIR / fname).read_text(encoding="utf-8")
            for tok in LEAKED_BENCHMARK_TOKENS:
                self.assertNotIn(tok, txt, f"Leaked benchmark token {tok!r} found in agent/{fname}")

    def test_zero_hardcoded_scholar_strings_in_python_and_templates(self) -> None:
        targets = [*(AGENT_DIR.glob("*.py")), *(AGENT_DIR / "templates").glob("*.j2")]
        forbidden = ("俞凯", "Kai Yu", "A5043098653", "CUED", "上海交通大学", "sjtu", "HIS", *LEAKED_BENCHMARK_TOKENS)
        violations: list[str] = []
        for p in targets:
            txt = p.read_text(encoding="utf-8")
            for tok in forbidden:
                if (re.search(r"\bHIS\b", txt) if tok == "HIS" else tok in txt):
                    violations.append(f"{p.relative_to(REPO_ROOT)} contains {tok!r}")
        self.assertEqual(violations, [], f"Hardcoded scholar strings found: {violations}")

    def test_deprecated_export_eval_removed_from_cli(self) -> None:
        parser = build_parser()
        sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
        cmds = set(sub_actions[0].choices.keys())
        self.assertNotIn("export-eval", cmds)
        self.assertTrue(
            {"run", "resume", "replay", "audit-snapshot", "run-retraction", "run-ablation", "predict-locked", "evaluate-locked"}.issubset(cmds)
        )

    def test_zero_private_endpoint_references_in_agent(self) -> None:
        targets = [
            *(AGENT_DIR.glob("*.py")),
            *(AGENT_DIR.glob("*.md")),
            *(p for p in (AGENT_DIR / "config").rglob("*.json") if p.is_file()),
            *(AGENT_DIR / "templates").glob("*.j2"),
        ]
        # Construct forbidden markers dynamically so literals never appear in tracked source
        forbidden = ("dui" + "open", "dfm." + "beta", "aispeech-" + "qwen")
        violations: list[str] = []
        for p in targets:
            low = p.read_text(encoding="utf-8").lower()
            for tok in forbidden:
                if tok in low:
                    violations.append(f"{p.relative_to(REPO_ROOT)} contains private endpoint marker")
        self.assertEqual(violations, [], f"Private endpoint references found: {violations}")

    def test_loading_study_keeps_input_files_unchanged(self) -> None:
        from agent.sources import load_study_input

        def inputs():
            return {path: path.read_bytes() for folder in ("config", "data/shared", "agent/config")
                    for path in (REPO_ROOT / folder).rglob("*.json")}

        before = inputs()
        self.assertIn(REPO_ROOT / "config/scholar.json", before)
        load_study_input()
        self.assertEqual(inputs(), before)


if __name__ == "__main__":
    unittest.main()
