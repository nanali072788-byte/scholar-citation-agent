"""B、C 共用的离线文件入口。"""
import argparse
import json
from pathlib import Path


def run_stage(transform, source, target):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path(source), help=f"默认读取 {source}")
    parser.add_argument("--output", type=Path, default=Path(target), help=f"默认写入 {target}")
    args = parser.parse_args()
    path = args.output.resolve()
    if path == args.input.resolve() or path.is_relative_to(Path("examples").resolve()):
        parser.error("不能覆盖输入文件或共享样例")
    data = json.loads(args.input.read_text(encoding="utf8"))
    result = transform(data)
    if not isinstance(result, str):
        result = json.dumps(result, ensure_ascii=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result + "\n", encoding="utf8")
    print(args.output)
