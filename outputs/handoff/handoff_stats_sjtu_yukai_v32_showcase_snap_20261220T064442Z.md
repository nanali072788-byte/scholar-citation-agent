# 交接统计 · sjtu_yukai_v32_showcase / snap_20261220T064442Z

由 `python -m agent handoff-stats` 从冻结快照生成；每个数字后的「来源」是快照内的文件与字段。只读 `manifest.json`、`coverage.json`、`exploration.json`，不改动快照。

## 快照（`manifest.json`）

| 项 | 值 | 来源 |
|---|---|---|
| 研究 / 快照 | sjtu_yukai_v32_showcase / snap_20261220T064442Z | `manifest.json: study_id, snapshot_id` |
| 状态 | completed | `manifest.json: status` |
| 创建时间（UTC） | 2026-12-20T06:44:49.998301+00:00 | `manifest.json: created_at` |
| 架构 / 实验模式 | clean_tool_calling / full_agent | `manifest.json: architecture, experiment_mode` |
| 统计口径 | metrics_v2_unified_tier12 | `manifest.json: metrics_schema_version` |
| 正式报告可用 / 隔离实验 | True / False | `manifest.json: formal_report_eligible, experimental_isolated` |
| 源码指纹（前 12 位） | c6b238f4348a | `manifest.json: agent_source_sha256` |
| 提示词指纹（前 12 位） | fec1a2d16163 | `manifest.json: prompt_sha256` |
| Git 提交 / 是否带未提交改动 | 6982730 / False | `manifest.json: git_commit, git_dirty` |
| 核心文件 / 附加文件数 | 6 / 6 | `manifest.json: files, sidecar_files` |

## 正式样本（`coverage.json`）

| 项 | 值 | 来源 |
|---|---|---|
| 代表作数 | 3 | `coverage.json: global_summary.representative_works_count` |
| 抽样引用边 | 45 | `global_summary.total_citation_edges` |
| 去重施引文 | 45 | `global_summary.independent_citing_works_total` |
| 其中初抽 / 增补 | 36 / 9 | `global_summary.independent_initial_citing_works, independent_supplement_citing_works` |
| 全文可读 | 36 | `global_summary.independent_fulltext_accessible_works` |
| 发布主张 | 56 | `global_summary.published_claims_total` |
| 知名学者署名归因 | 16 | `global_summary.published_attributions_total` |
| 报告条目 | 75 | `global_summary.published_report_items_total` |
| 第一、二档去重施引文 | 10 | `global_summary.independent_substantive_positive_citing_works` |
| 当期知名学者正向施引文 | 2 | `global_summary.independent_notable_scholar_positive_citing_works` |
| 获取状态分布 | ok=36, no_link=6, unsupported_source=3 | `global_summary.edge_access_breakdown` |
| 时序分布 | strict_post_publication=42, post_preprint_only=3 | `global_summary.edge_chronology_breakdown` |
| 作者关系分布 | no_overlap_found=36, self_citation=4, coauthor_overlap=5 | `global_summary.edge_overlap_breakdown` |

### 分代表作漏斗（`coverage.json: per_representative_work[]`）

| 代表作 | 上游索引总量 | 召回候选 | 去重池 | 初抽 | 增补 | 全文可读 | 书目绑定 | 形成主张 | 正向 | 知名学者正向 | 获取失败原因 | 文献类型 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| W4412945617 | 742 | 92 | 92 | 12 | 3 | 15 | 15 | 15 | 8 | 2 | — | research=14, survey=1 |
| W2115101920 | 542 | 91 | 87 | 12 | 3 | 9 | 9 | 9 | 0 | 0 | no_authorized_open_pdf_link=4, non_open_or_paywalled_source_url=2 | research=12, monograph=1, survey=2 |
| W3175488485 | 266 | 92 | 92 | 12 | 3 | 12 | 12 | 12 | 2 | 0 | no_authorized_open_pdf_link=2, non_open_or_paywalled_source_url=1 | research=15 |

来源：`per_representative_work[].funnel.*`、`access_failure_reasons`、`literature_type_breakdown`。

## 独立探索（`exploration.json`，不计入正式统计）

| 项 | 值 | 来源 |
|---|---|---|
| 每篇代表作上限 | 3 | `exploration.json: cap_per_target` |
| 是否计入正式指标 | False | `exploration.json: included_in_metrics` |
| 引文线索数 | 0 | `exploration.json: leads` |
| 探索结果数 | 9 | `exploration.json: results` |
| 来源分布 | reserve=9 | `exploration.json: results[].source` |
| 全文可读的探索文献 | 9 | `results[].edge.access == 'ok'` |
| 书目绑定的探索文献 | 9 | `results[].edge.binding == 'bound'` |
| 形成主张的结果 | 9 | `results[].claims（status=published）` |
| 探索主张总数 | 9 | `results[].claims（status=published）` |
| 含第一、二档主张的探索文献 | 2 | `results[].claims，按 agent.impact.tier 计算` |
| 列出的探索证据（X 编号） | 28 | `results[].evidence，仅正式主张的支持或限定证据` |
