"""Runtime defaults for a minimal scholar seed, independent of any study profile."""

import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parent / "config"
DEFAULTS = json.loads((CONFIG / "defaults.json").read_text(encoding="utf-8"))
DEFAULT_STUDY_CONFIG_PATH = CONFIG / DEFAULTS["default_study_config"]
