"""CLI entrypoint for Member B (`python -m agent ...`).

Matches the command contract in `实施计划.md` §3:
- `python -m agent run --config agent/config/sjtu.json`
- `python -m agent resume --study STUDY_ID`
- `python -m agent replay --study STUDY_ID --snapshot SNAPSHOT_ID --offline`
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .sources import load_study_input


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="俞凯教授引用调研智能体（成员 B 核心管线）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="从学者配置与范围启动一次调研运行")
    run_p.add_argument(
        "--config",
        type=Path,
        default=Path("agent/config/sjtu.json"),
        help="调查配置文件路径",
    )
    run_p.add_argument(
        "--validate-input-only",
        action="store_true",
        help="仅校验并输出输入契约摘要（B01 离线自检）",
    )

    resume_p = sub.add_parser("resume", help="从已落盘的 SQLite 状态恢复中断运行")
    resume_p.add_argument("--study", required=True, help="Study ID")

    replay_p = sub.add_parser("replay", help="离线回放归档快照并复算发布结果与统计")
    replay_p.add_argument("--study", required=True, help="Study ID")
    replay_p.add_argument("--snapshot", required=True, help="Snapshot ID")
    replay_p.add_argument(
        "--offline",
        action="store_true",
        default=True,
        help="强制断网离线回放",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        contract = load_study_input(args.config)
        if args.validate_input_only:
            print(
                f"study_label={contract.study_label} "
                f"scholar={contract.scholar_seed.name}({contract.scholar_seed.candidate_author_id}) "
                f"sha256={contract.contract_sha256()}"
            )
            return 0
        raise NotImplementedError(
            "Full `agent run` execution pipeline will be wired in B03–B08 after LLM gateway setup."
        )
    if args.command == "resume":
        raise NotImplementedError(
            "SQLite checkpoint `agent resume` will be wired in B03/B08."
        )
    if args.command == "replay":
        raise NotImplementedError(
            "Snapshot `agent replay --offline` will be wired in B08/B10."
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
