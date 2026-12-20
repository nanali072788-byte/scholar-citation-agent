# 学者引用调研智能体

基于学者配置自动完成代表作筛选、多源 PDF 获取与身份核验、原生 Tool Calling 全文精读、PDF 原文坐标回钉（`norm-v2`）、盲审 L4 复核、知名学者署名核源及 L5 确定性发布，输出同源静态 HTML 与 A4 PDF 调研报告与可离线复验的七文件冻结快照。全部代码位于 `agent/`，只读复用 `backend/`。

独立探索与各项统计的来源见[报告与证据索引](../outputs/README.md)。

## 核心流程

1. **代表作与引文抽样**：按 `agent/config/sjtu.json` 筛选 3 方向代表作，在 OpenAlex 候选池中按固定种子分层抽样，强制剔除 `agent/config/blind_set_exclusion_manifest.json` 中的 27 篇盲测样本。
2. **多源 PDF 获取与精读**：通过 `httpx` 获取开放 PDF 并核验版本身份，由 `pymupdf4llm` 转为连贯 Markdown，支持 `search_paper`（全页检索）/ `read_pages` / `inspect_visual_region` / `submit_findings` 自主探索。
3. **证据回钉与去偏复核**：将引文回钉至冻结 `norm-v2` 字符区间 `[char_start, char_end)`；高价值/评价类主张经独立盲审 L4（必填 7 字段）与确定性门禁校验；头衔需独立核源，首页印刷字样仅触发补查。
4. **确定性发布与审计**：L5 DNF 规则决定发布与单证据撤回，导出七文件契约、`report.html`、`evidence_table.csv` 与 `ecosystem.json`。

## 环境配置

```bash
.venv/bin/python -m pip install -r requirements.txt -r agent/requirements.txt
```

在仓库根目录 `.env` 配置 OpenAI 兼容端点（`.env` 不入库）：

- **必填**：`LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`（可选 `LLM_RPM_LIMIT`）
- **可选**：`VISION_LLM_BASE_URL` / `VISION_LLM_API_KEY` / `VISION_LLM_MODEL`（视觉端点）、`L4_VERIFIER_MODEL`（独立 L4 核验模型）

## 从冻结结果重渲染

当前看板使用 [V5 学术版报告](../outputs/v5-final/report.pdf)，[V3.2 原始报告](../outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/report.pdf) 随快照保留。安装依赖后，在仓库根目录执行以下命令即可把任一冻结快照重新渲染到新目录，原快照不变。PDF 需要本地 Chrome 或 Edge，无需在线模型。

```bash
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent render-report --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --out-html outputs/preview-v32/report.html
```

预览会并排生成 PDF。只需 HTML 时加 `--no-pdf`。移除 `--out-html ...` 会就地更新报告与清单中的两个摘要。浏览器版本、字体及打印时间可能改变 PDF 字节，原运行的模型、源码指纹和七份核心文件保持不变。

```bash
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent replay --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --offline --strict-current-metrics
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent audit-snapshot --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --strict-current-metrics
```

冻结快照始终按归档口径校验：回放、审计与撤证关闭 L5 语义门禁。`audit-snapshot` 同时在父 PDF 中重新解析每条引文回查结果的书目条目，并打印 `exploration_reference_links=<已核验>/<总数>`。

## 常用命令

```bash
# 校验配置（纯离线）
.venv/bin/python -m agent run --config agent/config/sjtu.json --validate-input-only

# 正式运行 / 断点续跑
.venv/bin/python -m agent run --config agent/config/sjtu.json --study <STUDY_ID>
.venv/bin/python -m agent resume --study <STUDY_ID>

# 离线回放 / 逐字节 PDF 切片复验 / 零网络撤证实验（失配返回退出码 2）
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent replay --study <STUDY_ID> --snapshot <SNAPSHOT_ID> --offline
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent audit-snapshot --study <STUDY_ID> --snapshot <SNAPSHOT_ID> --strict-current-metrics
.venv/bin/python -m agent run-retraction --study <STUDY_ID> --snapshot <SNAPSHOT_ID>

# 探索队列撤证审计（三种触发，结果写入独立文件，不改动正式撤证输出）与运行统计
.venv/bin/python -B -m agent run-retraction --study <STUDY_ID> --snapshot <SNAPSHOT_ID> --exploration
.venv/bin/python -B -m agent handoff-stats --study <STUDY_ID> --snapshot <SNAPSHOT_ID>

# 盲测预测、离线盲标工作台生成与金标评测
.venv/bin/python scripts/render_blind_annotator.py
.venv/bin/python -m agent predict-locked --lock outputs/p2_semantics/blind_material_lock_27.json --study <BLIND_STUDY_ID>
.venv/bin/python -m agent evaluate-locked \
  --predictions outputs/blind_predictions/<BLIND_STUDY_ID>/frozen_locked_predictions.json \
  --gold outputs/p2_semantics/blind_adjudicated_gold_27.json \
  --out-file outputs/blind_predictions/<BLIND_STUDY_ID>/locked_blind_evaluation_report.json

# 单元测试（基础模块 34 项，智能体 127 项）
.venv/bin/python -m unittest discover -s tests -v
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m unittest discover -s agent/tests -t . -v
```

> 离线冷启动：`tiktoken` 按需惰性加载，`replay` / `audit-snapshot` / `run-retraction` / `evaluate-locked` 不接触网络；完整 PDF 切片复验仍需要本机具备对应的原文缓存。

## 目录结构

| 模块 | 职责 |
| --- | --- |
| `__main__.py` / `run.py` | CLI 入口、四阶段并发编排、断点续跑与离线回放 |
| `contracts.py` / `prompts.py` / `llm.py` / `ledger.py` | 领域契约与语义投影、提示词注册表、双端点网关、SQLite 请求账本 |
| `sources.py` / `http_clients.py` / `acquisition.py` / `selection.py` | 数据层只读适配、PDF 获取与身份核验、代表作筛选与分层抽样 |
| `parser.py` / `audit_norm.py` / `grounding.py` / `bibliography.py` | PDF 解析与全页检索、`norm-v2` 规范化、坐标回钉、参考文献绑定 |
| `investigator.py` / `verifier.py` / `honors.py` / `ecosystem.py` | 全文精读循环、盲审 L4 与确定性门禁、知名学者核源、开源生态分析 |
| `publication.py` / `metrics.py` / `report.py` / `audit.py` | L5 确定性发布与撤证、统计汇总、HTML 报告渲染与快照字节审计 |
| `experiments.py` / `blind_eval.py` | 撤证与对照消融运行器、锁定盲测集冻结预测与评测 |
| `config/` / `templates/` / `tests/` | 学者配置、荣誉名录、盲测隔离清单、Jinja2 报告模板、离线单测 |

## 正式运行与核验

以下数字由 `python -m agent handoff-stats` 与 `audit-snapshot` 读出，逐项来源见该命令生成的 `handoff_stats.md`。

- **当前正式快照 V3.2** [sjtu_yukai_v32_showcase / snap_20261220T064442Z](../outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/) 共 45 篇施引文献，36 篇完成正文核查，发布 56 条主张和 16 条署名归因。第一、二档共 10 篇。详见[覆盖统计](../outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/coverage.json)。
- **锁定评测材料**：[27 篇文献清单](../outputs/p2_semantics/blind_material_lock_27.json)。运行 `python scripts/render_blind_annotator.py` 可生成本地标注工作台。
