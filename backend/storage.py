import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs"
CACHE = ROOT / "data" / "cache"


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return path.read_text(encoding="utf-8-sig")


def load(path):
    return json.loads(read(path))


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temporary.replace(path)


def event(folder, stage, **data):
    with (folder / "trace.jsonl").open("a", encoding="utf8") as stream:
        stream.write(json.dumps(dict(time=now(), stage=stage, **data), ensure_ascii=False) + "\n")


def new_run():
    folder = RUNS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    return folder
