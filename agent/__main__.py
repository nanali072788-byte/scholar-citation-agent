"""CLI entrypoint for the citation investigation agent (`python -m agent ...`).

Supported commands:
- `python -m agent run --config agent/config/sjtu.json`
- `python -m agent resume --study STUDY_ID`
- `python -m agent replay --study STUDY_ID --snapshot SNAPSHOT_ID --offline`
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from backend.storage import CACHE

from .audit import PdfSliceVerificationError, verify_snapshot_pdf_slices
from .report import SnapshotValidationError
from .run import execute, replay, resume
from .sources import load_study_input


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="学术引用核查智能体（B 部分）",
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
        help="仅校验并输出输入契约摘要（纯离线自检）",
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
    replay_p.add_argument(
        "--verify-pdf-slices",
        action="store_true",
        default=False,
        help="同时从缓存 PDF 按整篇顺序解析复验全部 pdf_char_range 页哈希与字符切片",
    )
    replay_p.add_argument(
        "--cache-dir",
        type=Path,
        default=CACHE,
        help="本地 PDF 缓存目录（默认 data/cache）",
    )

    audit_p = sub.add_parser(
        "audit-snapshot",
        help="离线回放快照并按 content_sha256 整篇解析缓存 PDF 逐条复验全部证据切片",
    )
    audit_p.add_argument("--study", required=True, help="Study ID")
    audit_p.add_argument("--snapshot", required=True, help="Snapshot ID")
    audit_p.add_argument(
        "--cache-dir",
        type=Path,
        default=CACHE,
        help="本地 PDF 缓存目录（默认 data/cache）",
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
        res = replay(
            args.study,
            args.snapshot,
            offline=bool(args.offline),
            verify_pdf_slices=bool(args.verify_pdf_slices),
            cache_dir=args.cache_dir,
        )
        msg = (
            f"study_id={res.study_id} snapshot_id={res.snapshot_id} "
            f"offline={res.offline_enforced} manifest_valid={res.manifest_valid} "
            f"coverage_match={res.coverage_matches_snapshot} "
            f"published_claims={len(res.published_claim_ids)}"
        )
        if res.pdf_audit is not None:
            msg += (
                f" pdf_slices={res.pdf_audit.verified_pdf_evidences}/{res.pdf_audit.total_pdf_evidences} "
                f"pdf_pages={res.pdf_audit.total_pages_parsed}"
            )
        print(msg)
        return 0

    if args.command == "audit-snapshot":
        try:
            rep = replay(
                args.study,
                args.snapshot,
                offline=True,
                verify_pdf_slices=True,
                cache_dir=args.cache_dir,
            )
        except (
            SnapshotValidationError,
            PdfSliceVerificationError,
            FileNotFoundError,
            ValueError,
        ) as exc:
            print(f"AUDIT_FAILED: {exc}", file=sys.stderr)
            return 2
        assert rep.pdf_audit is not None
        pa = rep.pdf_audit
        print(
            f"study_id={rep.study_id} snapshot_id={rep.snapshot_id} "
            f"manifest_valid={rep.manifest_valid} coverage_match={rep.coverage_matches_snapshot} "
            f"published_claims={len(rep.published_claim_ids)} "
            f"unique_pdfs={pa.unique_pdfs_verified}/{pa.unique_pdfs_referenced} "
            f"pages_parsed={pa.total_pages_parsed} "
            f"pdf_slices={pa.verified_pdf_evidences}/{pa.total_pdf_evidences} "
            f"by_kind={pa.verified_by_kind}"
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
