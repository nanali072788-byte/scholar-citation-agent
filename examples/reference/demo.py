import json
from pathlib import Path

from .agent import analyze
from .report import render


def main():
    data = json.loads(Path("examples/input.json").read_text(encoding="utf8"))
    result = analyze(data)
    folder = Path("runs/demo")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    (folder / "preview.md").write_text(render(result), encoding="utf8")
    print(folder)


if __name__ == "__main__":
    main()
