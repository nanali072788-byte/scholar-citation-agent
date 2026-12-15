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

from .run import execute, replay, resume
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
        "--study",
        default=None,
        help="可选自定义 study_id（默认按 UTC 时间戳自动生成）",
    )
    run_p.add_argument(
        "--offline",
        action="store_true",
        help="仅使用本地已缓存/共享材料，不发起在线检索或下载",
    )
    run_p.add_argument(
        "--validate-input-only",
        action="store_true",
        help="仅校验并输出输入契约摘要（B01 离线自检）",
    )

    resume_p = sub.add_parser("resume", help="从已落盘的 SQLite 状态恢复中断运行")
    resume_p.add_argument("--study", required=True, help="Study ID")
    resume_p.add_argument(
        "--offline",
        action="store_true",
        help="仅使用本地缓存材料恢复运行",
    )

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
        summary = execute(
            args.config,
            study_id=args.study,
            source_mode="offline" if args.offline else "auto",
            allow_pdf_network=not args.offline,
        )
        print(
            f"study_id={summary.study_id} snapshot_id={summary.snapshot_id} "
            f"path={summary.snapshot_dir} edges={summary.total_edges} "
            f"published_claims={summary.published_claims} "
            f"published_attributions={summary.published_attributions}"
        )
        return 0

    if args.command == "resume":
        summary = resume(
            args.study,
            source_mode="offline" if args.offline else "auto",
            allow_pdf_network=not args.offline,
        )
        print(
            f"study_id={summary.study_id} snapshot_id={summary.snapshot_id} "
            f"path={summary.snapshot_dir} edges={summary.total_edges} "
            f"published_claims={summary.published_claims}"
        )
        return 0

    if args.command == "replay":
        res = replay(args.study, args.snapshot, offline=bool(args.offline))
        print(
            f"study_id={res.study_id} snapshot_id={res.snapshot_id} "
            f"offline={res.offline_enforced} manifest_valid={res.manifest_valid} "
            f"coverage_match={res.coverage_matches_snapshot} "
            f"published_claims={len(res.published_claim_ids)}"
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
