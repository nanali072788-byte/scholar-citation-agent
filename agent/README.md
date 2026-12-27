# 学者引用调研模块（`agent/`）

负责从目标学者出发完成同名消歧、代表作筛选、多源开放 PDF 获取、多轮工具辅助阅读、原文字符区间定位、独立复核、知名学者头衔核查与学术调研报告导出（HTML / PDF）。示例输出与数据文件说明见 [outputs/README.md](../outputs/README.md)。

## 工作流程

1. **学者消歧、代表作遴选与分层抽样**：支持直接输入学者姓名与机构（联合 OpenAlex、ORCID 公开档案与学者官方主页完成身份核验，自动归纳 2–5 个研究方向），也支持读取固定配置文件（如 `agent/config/sjtu.json`）复现示例实验；在去重后的施引候选池中按学者线索、技术线索与随机层分层抽样，并排除 `agent/config/blind_set_exclusion_manifest.json` 中的 27 篇独立测试样本。
2. **多源 PDF 获取与按需阅读**：通过 `httpx` 拉取公开 PDF 并核对标题与版本信息，由 `pymupdf4llm` 解析为分页文本；模型按需调用全文检索（`search_paper`）、按页补读（`read_pages`）、图表区域查看（`inspect_visual_region`）与结果提交（`submit_findings`）。
3. **原文定位与交叉复核**：程序将每条摘录定位至原 PDF 的页码与字符区间，无法定位时打回重摘；涉及实质采用或主观评价的记录隐去初判标签后交由复核模型二次核对，客观榜单名次归入基线对比；知名学者头衔须同时核对论文首页署名、公开名录与授予年份。
4. **本地规则裁决与报告生成**：由本地逻辑规则汇总证据、支持单条证据撤回重算，导出结构化快照、`evidence_table.csv`、开源项目分类与学术调研报告。

## 环境配置

```bash
.venv/bin/python -m pip install -r requirements.txt -r agent/requirements.txt
```

联网运行前，在仓库根目录创建 `.env`（不提交至版本库）并配置兼容 OpenAI 接口的模型服务：

- **基础模型（必填）**：`LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`（可选 `LLM_RPM_LIMIT`）
- **视觉与独立复核（可选）**：`VISION_LLM_BASE_URL` / `VISION_LLM_API_KEY` / `VISION_LLM_MODEL`、`L4_VERIFIER_BASE_URL` / `L4_VERIFIER_API_KEY` / `L4_VERIFIER_MODEL`

## 常用命令

```bash
# 核验任意学者身份与研究方向（无需手写配置文件）
.venv/bin/python -m agent verify-scholar --name "俞凯" --affiliation "上海交通大学"

# 发起新调研 / 断点续跑
.venv/bin/python -m agent run --name "俞凯" --affiliation "上海交通大学" --study <STUDY_ID>
.venv/bin/python -m agent run --config agent/config/sjtu.json --study <STUDY_ID>
.venv/bin/python -m agent resume --study <STUDY_ID>

# 离线回放示例快照、字节校验与单条撤证测试（无需联网）
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent replay \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --offline --strict-current-metrics
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent audit-snapshot \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --strict-current-metrics
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent run-retraction \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z \
  --out-file outputs/evaluation/retraction-local.json

# 重新渲染示例报告预览（仅导出 HTML 可加 --no-pdf）
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent render-report \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --out-html outputs/preview/report.html

# 独立测试集预测与评分
.venv/bin/python -m agent predict-locked --lock outputs/p2_semantics/blind_material_lock_27.json --study <BLIND_STUDY_ID>
.venv/bin/python -m agent evaluate-locked \
  --predictions outputs/blind_predictions/<BLIND_STUDY_ID>/frozen_locked_predictions.json \
  --gold outputs/p2_semantics/blind_adjudicated_gold_27.json \
  --out-file outputs/blind_predictions/<BLIND_STUDY_ID>/locked_blind_evaluation_report.json

# 运行离线单元测试（backend 34 项 + agent 133 项）
.venv/bin/python -m unittest discover -s tests -v
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m unittest discover -s agent/tests -t . -v
```

## 主要文件

| 文件 | 说明 |
| --- | --- |
| `__main__.py` / `run.py` | 命令行入口、调研阶段调度、断点续跑与离线回放 |
| `contracts.py` / `prompts.py` / `llm.py` / `ledger.py` | 数据模型、提示词模板、模型调用封装与本地 SQLite 调用记录 |
| `scholar_identity.py` / `sources.py` / `http_clients.py` / `acquisition.py` / `selection.py` | 多源学者消歧与方向提取、数据适配、开放 PDF 获取、代表作筛选与分层抽样 |
| `parser.py` / `audit_norm.py` / `grounding.py` / `bibliography.py` | PDF 分页解析、文本规范化、原文字符定位与参考文献条目绑定 |
| `investigator.py` / `verifier.py` / `honors.py` / `ecosystem.py` | 多轮阅读循环、交叉复核、知名学者名录核查与开源项目分类 |
| `publication.py` / `metrics.py` / `report.py` / `academic.py` / `audit.py` | 证据依赖与撤回重算、统计汇总、报告渲染与快照校验 |
| `discovery.py` / `experiments.py` / `blind_eval.py` | 候补文献探索、对照实验运行与独立测试集评分 |
