"""CLI entrypoint for the scholarly citation investigation agent (`python -m agent ...`).

Supported commands:
- `python -m agent run --config STUDY.json`
- `python -m agent resume --study STUDY_ID`
- `python -m agent replay --study STUDY_ID --snapshot SNAPSHOT_ID --offline`
- `python -m agent audit-snapshot --study STUDY_ID --snapshot SNAPSHOT_ID`
- `python -m agent run-retraction --study STUDY_ID --snapshot SNAPSHOT_ID [--exploration]`
- `python -m agent run-ablation --study STUDY_ID --snapshot SNAPSHOT_ID`
- `python -m agent predict-locked --lock LOCK.json --study STUDY_ID`
- `python -m agent evaluate-locked --predictions PREDS.json --gold GOLD.json`
- `python -m agent render-report --study STUDY_ID --snapshot SNAPSHOT_ID`
- `python -m agent handoff-stats --study STUDY_ID --snapshot SNAPSHOT_ID`
"""
from __future__ import annotations

from .defaults import DEFAULT_STUDY_CONFIG_PATH

import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sys

from backend.storage import CACHE

from .audit import PdfSliceVerificationError, write_handoff_stats
from .blind_eval import compare_locked_evaluations, evaluate_locked_predictions, predict_locked_blind_set
from .experiments import (
    EXPERIMENT_MODE_SPECS,
    load_paired_cases_from_snapshot,
    run_deterministic_retraction_experiment,
    run_exploration_retraction_experiment,
    run_paired_ablation_experiment,
)
from .report import SnapshotValidationError, rerender_snapshot_report
from .run import DEFAULT_OUTPUTS_DIR, execute, replay, resume
from .sources import (
    ZeroConfigScholarSeed,
    is_zero_config_preset_file,
    load_study_input,
    load_zero_config_seed_from_file,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="学术引用核查智能体",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="从学者配置、预设或零配置姓名/机构启动一次调研运行")
    run_p.add_argument("--config", type=Path, default=DEFAULT_STUDY_CONFIG_PATH, help="调查配置文件或零配置预设路径")
    run_p.add_argument("--name", default=None, help="零配置模式：目标学者姓名（与 --affiliation 配合触发 LLM 编译）")
    run_p.add_argument("--english-name", default=None, help="零配置模式：可选目标学者英文名")
    run_p.add_argument("--affiliation", default=None, help="零配置模式：目标学者当前或代表性所属机构")
    run_p.add_argument("--homepage", default=None, help="零配置模式：可选学者官方主页 URL")
    run_p.add_argument("--orcid", default=None, help="零配置模式：可选 ORCID 标识")
    run_p.add_argument("--author-id", default=None, help="零配置模式：可选已知 OpenAlex Author ID (A...)")
    run_p.add_argument("--study", default=None, help="可选自定义 study_id（默认按 UTC 时间戳自动生成）")
    run_p.add_argument("--explore-per-target", type=int, choices=range(6), default=0,
                       help="独立探索每篇代表作额外阅读上限，单跳追踪与候补合计，不并入正式样本")
    run_p.add_argument("--offline", action="store_true", help="仅使用本地已缓存/共享材料，不发起在线检索或下载")
    run_p.add_argument("--validate-input-only", action="store_true", help="仅校验并输出输入契约摘要（纯离线自检）")
    run_p.add_argument(
        "--experiment-mode",
        choices=list(EXPERIMENT_MODE_SPECS.keys()),
        default="full_agent",
        help="对照实验模式（默认 full_agent；实验组自动隔离至 outputs/experiments/）",
    )
    run_p.add_argument("--equal-budget-tokens", type=int, default=None, help="equal_budget_window 模式静态 Token 预算上限")
    run_p.add_argument("--no-academic-report", action="store_true", help="跳过冻结快照后的 V5 精简学术版报告生成与渲染")
    run_p.add_argument("--output-root", type=Path, default=None, help="可选自定义输出根目录（默认 outputs/）")

    resume_p = sub.add_parser("resume", help="从已落盘的 SQLite 状态恢复中断运行")
    resume_p.add_argument("--study", required=True, help="Study ID")
    resume_p.add_argument("--offline", action="store_true", help="仅使用本地缓存材料恢复运行")
    resume_p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUTS_DIR, help="输出根目录（默认 outputs/）")

    replay_p = sub.add_parser("replay", help="离线回放归档快照并复算发布结果与统计")
    replay_p.add_argument("--study", required=True, help="Study ID")
    replay_p.add_argument("--snapshot", required=True, help="Snapshot ID")
    replay_p.add_argument("--offline", action="store_true", default=True, help="强制断网离线回放")
    replay_p.add_argument("--verify-pdf-slices", action="store_true", default=False, help="同时复验全部 PDF 页哈希与字符切片")
    replay_p.add_argument("--strict-current-metrics", action="store_true", default=False, help="要求快照也严格匹配当前最新版统计口径（v2）")
    replay_p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUTS_DIR, help="快照所在根目录（默认 outputs/）")
    replay_p.add_argument("--cache-dir", type=Path, default=CACHE, help="本地 PDF 缓存目录（默认 data/cache）")

    audit_p = sub.add_parser("audit-snapshot", help="离线回放快照并按 content_sha256 逐条复验全部 PDF 证据切片")
    audit_p.add_argument("--study", required=True, help="Study ID")
    audit_p.add_argument("--snapshot", required=True, help="Snapshot ID")
    audit_p.add_argument("--strict-current-metrics", action="store_true", default=False, help="要求快照也严格匹配当前最新版统计口径（v2）")
    audit_p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUTS_DIR, help="快照所在根目录（默认 outputs/）")
    audit_p.add_argument("--cache-dir", type=Path, default=CACHE, help="本地 PDF 缓存目录（默认 data/cache）")

    ret_p = sub.add_parser("run-retraction", help="对冻结快照执行零网络确定性逐条撤证实验")
    ret_p.add_argument("--study", required=True, help="Study ID")
    ret_p.add_argument("--snapshot", required=True, help="Snapshot ID")
    ret_p.add_argument("--evidence-ids", nargs="*", default=None, help="可选指定待撤回的 evidence_id 或 [E01] 显示编号")
    ret_p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUTS_DIR, help="快照所在根目录（默认 outputs/）")
    ret_p.add_argument("--out-file", type=Path, default=None, help="撤证实验 JSON 输出路径")
    ret_p.add_argument(
        "--exploration",
        action="store_true",
        default=False,
        help="改对探索队列（exploration.json）做撤证审计，结果写入独立文件，不改动正式撤证输出",
    )

    abl_p = sub.add_parser("run-ablation", help="在锁定快照文献版本与模型预算条件下执行 A/B/C/D 配对消融实验")
    abl_p.add_argument("--study", required=True, help="Study ID")
    abl_p.add_argument("--snapshot", required=True, help="Snapshot ID")
    abl_p.add_argument("--edges", nargs="*", default=None, help="指定配对测试的 edge_id 列表")
    abl_p.add_argument("--max-cases", type=int, default=3, help="最多选取的可读配对边数量（默认 3）")
    abl_p.add_argument(
        "--modes",
        nargs="+",
        choices=list(EXPERIMENT_MODE_SPECS.keys()),
        default=list(EXPERIMENT_MODE_SPECS.keys()),
        help="待比较的实验组（默认 A/B/C/D 全四组）",
    )
    abl_p.add_argument("--config", type=Path, default=DEFAULT_STUDY_CONFIG_PATH, help="调查配置文件路径")
    abl_p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUTS_DIR, help="快照所在根目录（默认 outputs/）")
    abl_p.add_argument("--out-dir", type=Path, default=None, help="消融实验输出目录")

    pred_p = sub.add_parser("predict-locked", help="对独立锁定的盲测材料清单执行一次性冻结预测")
    pred_p.add_argument("--lock", type=Path, required=True, help="物理锁定清单路径（如 outputs/p2_semantics/blind_material_lock_27.json）")
    pred_p.add_argument("--study", required=True, help="独立盲测预测运行 study_id")
    pred_p.add_argument("--config", type=Path, default=DEFAULT_STUDY_CONFIG_PATH, help="调查配置文件路径")
    pred_p.add_argument(
        "--experiment-mode",
        choices=list(EXPERIMENT_MODE_SPECS.keys()),
        default="full_agent",
        help="实验或外部基线模式（默认 full_agent；支持 vanilla_single_turn_llm 与 bm25_top5_rag_no_biblio）",
    )
    pred_p.add_argument("--out-dir", type=Path, default=None, help="冻结预测输出目录（默认 outputs/blind_predictions/<study>）")
    pred_p.add_argument("--cache-dir", type=Path, default=CACHE, help="本地 PDF 缓存目录（默认 data/cache）")

    eval_p = sub.add_parser("evaluate-locked", help="将冻结盲测预测与仲裁完成的独立人工真值配对计算指标")
    eval_p.add_argument("--predictions", type=Path, nargs="+", required=True, help="一个或多个 frozen_locked_predictions.json 路径")
    eval_p.add_argument("--gold", type=Path, required=True, help="仲裁完成后的 adjudicated gold JSON 路径")
    eval_p.add_argument("--out-file", type=Path, default=None, help="可选评测报告 JSON 输出路径")

    rerender_p = sub.add_parser(
        "render-report",
        help="基于已冻结快照离线重新渲染 report.html 与 report.pdf（不改动任何底层核心 JSON 数据）",
    )
    rerender_p.add_argument("--study", required=True, help="Study ID")
    rerender_p.add_argument("--snapshot", required=True, help="Snapshot ID")
    rerender_p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUTS_DIR, help="快照所在根目录（默认 outputs/）")
    rerender_p.add_argument("--no-pdf", action="store_true", default=False, help="仅渲染 report.html，不导出 PDF")
    rerender_p.add_argument("--no-manifest-update", action="store_true", default=False, help="不更新 manifest.json 中的报告文件摘要")
    rerender_p.add_argument("--out-html", type=Path, default=None, help="可选另存 HTML 路径（设置时不修改原快照目录）")
    rerender_p.add_argument("--out-pdf", type=Path, default=None, help="可选另存 PDF 路径")

    preview = sub.add_parser("preview", help="从快照生成独立离线预览、影响路径及候选线索")
    preview.add_argument("--source", type=Path, required=True)
    preview.add_argument("--out", type=Path, required=True)
    preview.add_argument("--cache-dir", type=Path, default=CACHE)
    preview.add_argument("--no-pdf", action="store_true")

    stats_p = sub.add_parser(
        "handoff-stats", help="从冻结快照的 manifest.json、coverage.json、exploration.json 生成 handoff_stats.md，逐项标注来源"
    )
    stats_p.add_argument("--study", required=True, help="Study ID")
    stats_p.add_argument("--snapshot", required=True, help="Snapshot ID")
    stats_p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUTS_DIR, help="快照所在根目录（默认 outputs/）")
    stats_p.add_argument("--out-file", type=Path, default=None, help="输出路径（默认 outputs/handoff/handoff_stats_<study>_<snapshot>.md）")

    ver_p = sub.add_parser(
        "verify-scholar",
        help="独立执行三源学者身份实时核验（OpenAlex + ORCID v3.0 + 官方主页）、自适应研究方向提取与 Top-50 代表作遴选",
    )
    ver_p.add_argument("--config", type=Path, default=None, help="可选零配置学者预设 JSON 路径")
    ver_p.add_argument("--name", default=None, help="目标学者姓名")
    ver_p.add_argument("--english-name", default=None, help="可选目标学者英文名")
    ver_p.add_argument("--affiliation", default=None, help="目标学者所属机构")
    ver_p.add_argument("--homepage", default=None, help="可选官方学者主页 URL（支持 https:// 或 http://，留空则自动受控发现）")
    ver_p.add_argument("--orcid", default=None, help="可选 ORCID 标识")
    ver_p.add_argument("--author-id", default=None, help="可选已知 OpenAlex Author ID (A...)")
    ver_p.add_argument("--field-hint", default=None, help="可选宽泛学科消歧线索（用于重名学者院系区分）")
    ver_p.add_argument("--offline", action="store_true", help="仅使用本地缓存核验，不发起外部网络请求")
    ver_p.add_argument(
        "--frozen-candidates",
        type=Path,
        default=None,
        help="可选传入冻结候选集 JSON（如 data/shared/candidates.json），同口径回归对比实时编译契约在冻结池上的归属与选文",
    )
    ver_p.add_argument("--out-dir", type=Path, default=None, help="核验产物输出目录（默认 outputs/identity_verification/<slug>_<timestamp>）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "preview":
        from .preview import build_preview
        print(build_preview(args.source, args.out, cache_dir=args.cache_dir, pdf=not args.no_pdf))
        return 0

    if args.command == "run":
        zero_seed: ZeroConfigScholarSeed | None = None
        if args.name:
            if not args.affiliation:
                print("RUN_FAILED: --affiliation is required when --name is specified", file=sys.stderr)
                return 2
            zero_seed = ZeroConfigScholarSeed(
                name=args.name,
                english_name=args.english_name,
                affiliation=args.affiliation,
                official_homepage=args.homepage or "https://openalex.org",
                orcid=args.orcid,
                candidate_author_id=args.author_id,
            )
        if args.validate_input_only:
            if zero_seed is not None or is_zero_config_preset_file(args.config):
                seed_obj = zero_seed or load_zero_config_seed_from_file(args.config)
                print(
                    f"preset_kind={seed_obj.preset_kind} scholar={seed_obj.name} "
                    f"affiliation={seed_obj.affiliation}"
                )
                return 0
            contract = load_study_input(args.config)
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
            zero_config_seed=zero_seed,
            explore_per_target=args.explore_per_target,
            generate_academic_report=not args.no_academic_report,
        )
        acad_sfx = f" academic_pdf={summary.academic_report_pdf}" if summary.academic_report_pdf else ""
        print(
            f"study_id={summary.study_id} snapshot_id={summary.snapshot_id} "
            f"path={summary.snapshot_dir} edges={summary.total_edges} "
            f"published_claims={summary.published_claims} "
            f"published_attributions={summary.published_attributions}{acad_sfx}"
        )
        return 0

    if args.command == "resume":
        summary = resume(
            args.study,
            output_root=args.output_root,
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
        try:
            res = replay(
                args.study,
                args.snapshot,
                output_root=args.output_root,
                offline=bool(args.offline),
                verify_pdf_slices=bool(args.verify_pdf_slices),
                cache_dir=args.cache_dir,
            )
        except (SnapshotValidationError, PdfSliceVerificationError, FileNotFoundError, ValueError) as exc:
            print(f"REPLAY_FAILED: {exc}", file=sys.stderr)
            return 2
        msg = (
            f"study_id={res.study_id} snapshot_id={res.snapshot_id} "
            f"offline={res.offline_enforced} manifest_valid={res.manifest_valid} "
            f"metrics_schema={res.snapshot_metrics_schema_version} "
            f"coverage_match={res.coverage_matches_snapshot} "
            f"current_v2_match={res.coverage_matches_current_metrics} "
            f"published_claims={len(res.published_claim_ids)}"
        )
        if res.pdf_audit is not None:
            msg += (
                f" pdf_slices={res.pdf_audit.verified_pdf_evidences}/{res.pdf_audit.total_pdf_evidences} "
                f"pdf_pages={res.pdf_audit.total_pages_parsed}"
            )
        print(msg)
        if res.coverage_diff_fields:
            print(f"coverage_diff_fields={res.coverage_diff_fields}", file=sys.stderr)
        if (
            not res.manifest_valid
            or not res.coverage_matches_snapshot
            or (bool(args.strict_current_metrics) and not res.coverage_matches_current_metrics)
        ):
            print(
                f"REPLAY_MISMATCH: manifest_valid={res.manifest_valid} "
                f"coverage_match={res.coverage_matches_snapshot} "
                f"current_v2_match={res.coverage_matches_current_metrics}",
                file=sys.stderr,
            )
            return 2
        return 0

    if args.command == "audit-snapshot":
        try:
            rep = replay(
                args.study,
                args.snapshot,
                output_root=args.output_root,
                offline=True,
                verify_pdf_slices=True,
                cache_dir=args.cache_dir,
            )
        except (SnapshotValidationError, PdfSliceVerificationError, FileNotFoundError, ValueError) as exc:
            print(f"AUDIT_FAILED: {exc}", file=sys.stderr)
            return 2
        assert rep.pdf_audit is not None
        pa = rep.pdf_audit
        print(
            f"study_id={rep.study_id} snapshot_id={rep.snapshot_id} "
            f"manifest_valid={rep.manifest_valid} "
            f"metrics_schema={rep.snapshot_metrics_schema_version} "
            f"coverage_match={rep.coverage_matches_snapshot} "
            f"current_v2_match={rep.coverage_matches_current_metrics} "
            f"published_claims={len(rep.published_claim_ids)} "
            f"unique_pdfs={pa.unique_pdfs_verified}/{pa.unique_pdfs_referenced} "
            f"pages_parsed={pa.total_pages_parsed} "
            f"pdf_slices={pa.verified_pdf_evidences}/{pa.total_pdf_evidences} "
            f"by_kind={pa.verified_by_kind}"
        )
        links = rep.exploration_reference_links
        unverified_links = {cid: link for cid, link in links.items() if link.get("status") != "verified"}
        if links:
            print(
                f"exploration_reference_links={len(links) - len(unverified_links)}/{len(links)} verified "
                f"unverified={unverified_links}"
            )
        if rep.coverage_diff_fields:
            print(f"coverage_diff_fields={rep.coverage_diff_fields}", file=sys.stderr)
        if (
            not rep.manifest_valid
            or not rep.coverage_matches_snapshot
            or (bool(args.strict_current_metrics) and not rep.coverage_matches_current_metrics)
            or bool(unverified_links)
        ):
            print(
                f"AUDIT_MISMATCH: manifest_valid={rep.manifest_valid} "
                f"coverage_match={rep.coverage_matches_snapshot} "
                f"current_v2_match={rep.coverage_matches_current_metrics} "
                f"exploration_links_unverified={len(unverified_links)}",
                file=sys.stderr,
            )
            return 2
        return 0

    if args.command == "run-retraction":
        snap_dir = Path(args.output_root) / args.study / "agent" / args.snapshot
        if args.exploration:
            if args.evidence_ids:
                print("INVALID_ARGUMENTS: --evidence-ids applies to the formal retraction only, not to --exploration", file=sys.stderr)
                return 2
            out_file = args.out_file or (
                DEFAULT_OUTPUTS_DIR / "experiments" / f"exploration_retraction_{args.study}_{args.snapshot}.json"
            )
            rep_exp = run_exploration_retraction_experiment(snap_dir, output_path=out_file)
            print(
                f"study_id={rep_exp.study_id} snapshot_id={rep_exp.snapshot_id} "
                f"results_tested={rep_exp.results_tested} triggers_fired={rep_exp.triggers_fired} "
                f"out_file={out_file}"
            )
            return 0
        out_file = args.out_file or (
            DEFAULT_OUTPUTS_DIR / "experiments" / f"retraction_{args.study}_{args.snapshot}.json"
        )
        rep_ret = run_deterministic_retraction_experiment(
            snap_dir,
            evidence_ids_to_test=args.evidence_ids,
            output_path=out_file,
        )
        print(
            f"study_id={rep_ret.study_id} snapshot_id={rep_ret.snapshot_id} "
            f"tested={rep_ret.total_evidences_tested} impactful_retractions={rep_ret.impactful_retractions_count} "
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
                experiment_mode=args.experiment_mode,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"PREDICT_LOCKED_FAILED: {exc}", file=sys.stderr)
            return 2
        print(
            f"study_id={res_pl.study_id} mode={args.experiment_mode} partition={res_pl.prediction_partition} "
            f"total={res_pl.total_locked_items} readable={res_pl.readable_evaluated_items} "
            f"coverage_loss={res_pl.coverage_loss_items} published_claims={res_pl.published_claims_total} "
            f"predictions_file={res_pl.predictions_file}"
        )
        return 0

    if args.command == "evaluate-locked":
        pred_list = list(args.predictions)
        try:
            if len(pred_list) > 1:
                comp = compare_locked_evaluations(
                    prediction_paths=pred_list,
                    gold_path=args.gold,
                    output_path=args.out_file,
                )
                for row in comp["comparison_table"]:
                    print(
                        f"study={row['study_id']} mode={row['experiment_mode']}({row['group_code']}) "
                        f"P={row['action_precision']} R={row['action_recall']} F1={row['action_f1']} "
                        f"ev_F1={row['evidence_aligned_f1']} unsupported={row['unsupported_claim_rate']} "
                        f"tokens={row['total_tokens']}"
                    )
                return 0
            rep_el = evaluate_locked_predictions(
                predictions_path=pred_list[0],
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

    if args.command == "render-report":
        snap_dir = Path(args.output_root) / args.study / "agent" / args.snapshot
        try:
            res_rr = rerender_snapshot_report(
                snap_dir,
                export_pdf=not bool(args.no_pdf),
                update_manifest=not bool(args.no_manifest_update),
                output_html_path=args.out_html,
                output_pdf_path=args.out_pdf,
            )
        except (SnapshotValidationError, FileNotFoundError, ValueError) as exc:
            print(f"RENDER_REPORT_FAILED: {exc}", file=sys.stderr)
            return 2
        print(
            f"study_id={res_rr['study_id']} snapshot_id={res_rr['snapshot_id']} "
            f"html={res_rr['html_path']} ({res_rr['html_size_bytes']}B) "
            f"pdf_exported={res_rr['pdf_exported']} "
            f"pdf={res_rr['pdf_path'] or '-'} ({res_rr['pdf_size_bytes']}B) "
            f"core_files_untouched={res_rr['core_files_untouched']}"
        )
        return 0

    if args.command == "handoff-stats":
        snap_dir = Path(args.output_root) / args.study / "agent" / args.snapshot
        out_file = args.out_file or (DEFAULT_OUTPUTS_DIR / "handoff" / f"handoff_stats_{args.study}_{args.snapshot}.md")
        try:
            write_handoff_stats(snap_dir, out_file)
        except (OSError, ValueError, KeyError) as exc:
            print(f"HANDOFF_STATS_FAILED: {exc}", file=sys.stderr)
            return 2
        print(f"study_id={args.study} snapshot_id={args.snapshot} out_file={out_file}")
        return 0

    if args.command == "verify-scholar":
        import json
        import re
        from .scholar_identity import ScholarDisambiguationPendingError, run_standalone_scholar_verification_async

        if args.name:
            if not args.affiliation:
                print("VERIFY_SCHOLAR_FAILED: --affiliation is required when --name is specified", file=sys.stderr)
                return 2
            v_seed = ZeroConfigScholarSeed(
                name=args.name,
                english_name=args.english_name,
                affiliation=args.affiliation,
                official_homepage=args.homepage or "https://openalex.org",
                orcid=args.orcid,
                candidate_author_id=args.author_id,
                research_field_hint=args.field_hint,
            )
        elif args.config is not None and is_zero_config_preset_file(args.config):
            v_seed = load_zero_config_seed_from_file(args.config)
        else:
            print("VERIFY_SCHOLAR_FAILED: provide --name + --affiliation or a zero-config --config preset JSON", file=sys.stderr)
            return 2

        slug = re.sub(r"[^a-z0-9]+", "_", (v_seed.english_name or v_seed.name).lower()).strip("_") or "scholar"
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_dir = args.out_dir or (DEFAULT_OUTPUTS_DIR / "identity_verification" / f"{slug}_{ts}")
        try:
            res_vs = asyncio.run(
                run_standalone_scholar_verification_async(
                    v_seed,
                    output_dir=out_dir,
                    allow_network=not bool(args.offline),
                    frozen_candidates_path=args.frozen_candidates,
                )
            )
        except ScholarDisambiguationPendingError as exc:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "identity_verification.json").write_text(
                json.dumps(exc.report.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(
                f"identity_status=pending_confirmation reason={exc} out_dir={out_dir}",
                file=sys.stderr,
            )
            return 3
        except Exception as exc:
            print(f"VERIFY_SCHOLAR_FAILED: {exc}", file=sys.stderr)
            return 2

        frozen_sfx = ""
        if isinstance(res_vs.get("frozen_regression"), dict):
            fr = res_vs["frozen_regression"]
            frozen_sfx = (
                f" frozen_prefix={fr['evaluated_prefix_count']}"
                f" frozen_confirmed={fr['confirmed_count']}"
                f" frozen_held={fr['held_ambiguous_count']}"
                f" frozen_selected={','.join(fr['selected_work_ids'])}"
            )
        print(
            f"identity_status={res_vs['identity_status']} "
            f"sources={','.join(res_vs['verified_sources'])} "
            f"author_ids={'+'.join(res_vs['chosen_author_ids'])} "
            f"orcid={res_vs['verified_orcid'] or '-'} "
            f"direction_mode={res_vs['direction_source_mode']} "
            f"directions={len(res_vs['directions'])} "
            f"prefix={res_vs['evaluated_prefix_count']} "
            f"confirmed={res_vs['confirmed_count']} "
            f"held_ambiguous={res_vs['held_ambiguous_count']} "
            f"selected={','.join(res_vs['selected_work_ids'])}"
            f"{frozen_sfx} "
            f"out_dir={res_vs['output_dir']}"
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
