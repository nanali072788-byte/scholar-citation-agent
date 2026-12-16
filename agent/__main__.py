"""CLI entrypoint for the citation investigation agent (`python -m agent ...`).

Supported commands:
- `python -m agent run --config agent/config/sjtu.json`
- `python -m agent resume --study STUDY_ID`
- `python -m agent replay --study STUDY_ID --snapshot SNAPSHOT_ID --offline`
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import sys
from pathlib import Path

from backend.storage import CACHE, ROOT as REPO_ROOT

from .audit import PdfSliceVerificationError, verify_snapshot_pdf_slices
from .blind_eval import evaluate_locked_predictions, predict_locked_blind_set
from .experiments import (
    EXPERIMENT_MODE_SPECS,
    export_c_evaluation_bundle,
    load_paired_cases_from_snapshot,
    run_deterministic_retraction_experiment,
    run_paired_ablation_experiment,
)
from .report import SnapshotValidationError
from .run import DEFAULT_OUTPUTS_DIR, execute, replay, resume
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
    run_p.add_argument(
        "--experiment-mode",
        choices=list(EXPERIMENT_MODE_SPECS.keys()),
        default="full_agent",
        help="对照实验模式（默认 full_agent；实验组自动隔离至 outputs/experiments/）",
    )
    run_p.add_argument(
        "--equal-budget-tokens",
        type=int,
        default=None,
        help="equal_budget_window 模式下的静态扩窗序列化 Token 预算上限",
    )
    run_p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="可选自定义输出根目录（默认 outputs/，非默认实验模式为 outputs/experiments/）",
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

    eval_p = sub.add_parser(
        "export-eval",
        help="导出 C 层独立盲测隔离清单、结构化预测定位、轨迹成本与空白双盲标注表",
    )
    eval_p.add_argument("--study", required=True, help="Study ID")
    eval_p.add_argument("--snapshot", required=True, help="Snapshot ID")
    eval_p.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUTS_DIR,
        help="快照所在根目录（默认 outputs/）",
    )
    eval_p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="评测包输出目录（默认 outputs/eval_handoff/<study>_<snapshot>）",
    )

    ret_p = sub.add_parser(
        "run-retraction",
        help="对冻结快照执行零网络确定性逐条撤证实验并输出状态与统计转移表",
    )
    ret_p.add_argument("--study", required=True, help="Study ID")
    ret_p.add_argument("--snapshot", required=True, help="Snapshot ID")
    ret_p.add_argument(
        "--evidence-ids",
        nargs="*",
        default=None,
        help="可选指定待撤回的 evidence_id 或 [E024] 显示编号（默认全量逐条测试）",
    )
    ret_p.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUTS_DIR,
        help="快照所在根目录（默认 outputs/）",
    )
    ret_p.add_argument(
        "--out-file",
        type=Path,
        default=None,
        help="撤证实验 JSON 输出路径",
    )

    abl_p = sub.add_parser(
        "run-ablation",
        help="在锁定快照文献版本与模型预算条件下执行 A/B/C/D 配对消融实验",
    )
    abl_p.add_argument("--study", required=True, help="Study ID")
    abl_p.add_argument("--snapshot", required=True, help="Snapshot ID")
    abl_p.add_argument(
        "--edges",
        nargs="*",
        default=None,
        help="指定配对测试的 edge_id 列表",
    )
    abl_p.add_argument(
        "--max-cases",
        type=int,
        default=3,
        help="最多选取的可读配对边数量（默认 3）",
    )
    abl_p.add_argument(
        "--modes",
        nargs="+",
        choices=list(EXPERIMENT_MODE_SPECS.keys()),
        default=list(EXPERIMENT_MODE_SPECS.keys()),
        help="待比较的实验组（默认 A/B/C/D 全四组）",
    )
    abl_p.add_argument(
        "--config",
        type=Path,
        default=Path("agent/config/sjtu.json"),
        help="调查配置文件路径",
    )
    abl_p.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUTS_DIR,
        help="快照所在根目录（默认 outputs/）",
    )
    abl_p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="消融实验输出目录（默认 outputs/experiments/ablation_<timestamp>）",
    )

    pred_lock_p = sub.add_parser(
        "predict-locked",
        help="对独立锁定的 27 篇盲测材料清单执行一次性冻结预测（不读取任何人工标注表）",
    )
    pred_lock_p.add_argument(
        "--lock",
        type=Path,
        required=True,
        help="独立盲测物理锁定清单路径（例如 outputs/p2_semantics/blind_material_lock_27.json）",
    )
    pred_lock_p.add_argument(
        "--study",
        required=True,
        help="独立盲测预测运行 study_id",
    )
    pred_lock_p.add_argument(
        "--config",
        type=Path,
        default=Path("agent/config/sjtu.json"),
        help="调查配置文件路径",
    )
    pred_lock_p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="冻结预测输出目录（默认 outputs/blind_predictions/<study>）",
    )
    pred_lock_p.add_argument(
        "--cache-dir",
        type=Path,
        default=CACHE,
        help="本地 PDF 缓存目录（默认 data/cache）",
    )

    eval_lock_p = sub.add_parser(
        "evaluate-locked",
        help="将冻结盲测预测与仲裁完成的独立人工真值按稳定键严格配对并计算指标",
    )
    eval_lock_p.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="predict-locked 产出的 frozen_locked_predictions.json 路径",
    )
    eval_lock_p.add_argument(
        "--gold",
        type=Path,
        required=True,
        help="C 层双盲标注并仲裁完成后的 adjudicated gold JSON 路径",
    )
    eval_lock_p.add_argument(
        "--out-file",
        type=Path,
        default=None,
        help="可选评测报告 JSON 输出路径",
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
            output_root=args.output_root,
            source_mode="offline" if args.offline else "auto",
            allow_pdf_network=not args.offline,
            experiment_mode=args.experiment_mode,
            equal_budget_tokens=args.equal_budget_tokens,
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

    if args.command == "export-eval":
        snap_dir = Path(args.output_root) / args.study / "agent" / args.snapshot
        out_dir = args.out_dir or (
            DEFAULT_OUTPUTS_DIR / "eval_handoff" / f"{args.study}_{args.snapshot}"
        )
        res_ev = export_c_evaluation_bundle(snap_dir, output_dir=out_dir)
        print(
            f"study_id={res_ev.study_id} snapshot_id={res_ev.snapshot_id} "
            f"out_dir={res_ev.output_dir} total_edges={res_ev.total_edges} "
            f"dev_isolated={res_ev.dev_isolated_edges_count} "
            f"blind_readable={res_ev.blind_eligible_readable_edges_count} "
            f"coverage_loss={res_ev.coverage_loss_unreadable_edges_count} "
            f"human_labels_populated={res_ev.human_labels_populated}"
        )
        return 0

    if args.command == "run-retraction":
        snap_dir = Path(args.output_root) / args.study / "agent" / args.snapshot
        out_file = args.out_file or (
            DEFAULT_OUTPUTS_DIR
            / "experiments"
            / f"retraction_{args.study}_{args.snapshot}.json"
        )
        rep_ret = run_deterministic_retraction_experiment(
            snap_dir,
            evidence_ids_to_test=args.evidence_ids,
            output_path=out_file,
        )
        impactful = sum(
            1
            for t in rep_ret.transitions
            if t.withdrawn_claim_ids or t.withdrawn_attribution_ids
        )
        print(
            f"study_id={rep_ret.study_id} snapshot_id={rep_ret.snapshot_id} "
            f"tested={rep_ret.total_evidences_tested} impactful_retractions={impactful} "
            f"out_file={out_file}"
        )
        return 0

    if args.command == "run-ablation":
        snap_dir = Path(args.output_root) / args.study / "agent" / args.snapshot
        cases = load_paired_cases_from_snapshot(
            snap_dir,
            edge_ids=args.edges,
            max_cases=None if args.edges else args.max_cases,
        )
        if not cases:
            print("NO_PAIRED_CASES_FOUND", file=sys.stderr)
            return 2
        contract = load_study_input(args.config)
        exp_id = datetime.now(timezone.utc).strftime("ablation_%Y%m%dT%H%M%SZ")
        out_dir = args.out_dir or (DEFAULT_OUTPUTS_DIR / "experiments" / exp_id)
        rep_abl = asyncio.run(
            run_paired_ablation_experiment(
                experiment_id=exp_id,
                cases=cases,
                contract=contract,
                output_dir=out_dir,
                modes=args.modes,
            )
        )
        print(
            f"experiment_id={rep_abl.experiment_id} edges={len(rep_abl.edges_evaluated)} "
            f"modes={rep_abl.modes_compared} out_dir={out_dir}"
        )
        return 0

    if args.command == "predict-locked":
        try:
            res_pl = predict_locked_blind_set(
                lock_path=args.lock,
                study_id=args.study,
                config_path=args.config,
                output_dir=args.out_dir,
                cache_dir=args.cache_dir,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"PREDICT_LOCKED_FAILED: {exc}", file=sys.stderr)
            return 2
        print(
            f"study_id={res_pl.study_id} partition={res_pl.prediction_partition} "
            f"total={res_pl.total_locked_items} readable={res_pl.readable_evaluated_items} "
            f"coverage_loss={res_pl.coverage_loss_items} published_claims={res_pl.published_claims_total} "
            f"predictions_file={res_pl.predictions_file}"
        )
        return 0

    if args.command == "evaluate-locked":
        try:
            rep_el = evaluate_locked_predictions(
                predictions_path=args.predictions,
                gold_path=args.gold,
                output_path=args.out_file,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"EVALUATE_LOCKED_FAILED: {exc}", file=sys.stderr)
            return 2
        m = rep_el.overall_action_metrics
        print(
            f"study_id={rep_el.study_id} partition={rep_el.prediction_partition} "
            f"readable={rep_el.readable_evaluated_items}/{rep_el.total_locked_items} "
            f"coverage_loss={rep_el.coverage_loss_items} "
            f"precision={m['precision']} recall={m['recall']} f1={m['f1']}"
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
