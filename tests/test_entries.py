import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class StageEntries(unittest.TestCase):
    def test_independent_and_joint(self):
        with tempfile.TemporaryDirectory() as folder:
            result = Path(folder) / "result.json"
            preview = Path(folder) / "preview.md"
            cmd = [sys.executable, "-m"]
            subprocess.run([*cmd, "examples.reference.report", "--output", preview], check=True)
            self.assertIn("#page=2", preview.read_text(encoding="utf8"))
            subprocess.run([*cmd, "examples.reference.agent", "--output", result], check=True)
            data = json.loads(result.read_text(encoding="utf8"))
            self.assertEqual(data["decisions"][0]["action"], "hold_attribution")
            subprocess.run([*cmd, "examples.reference.report", "--input", result,
                            "--output", preview], check=True)
            self.assertIn("hold_attribution", preview.read_text(encoding="utf8"))
