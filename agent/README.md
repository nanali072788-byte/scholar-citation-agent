# 学者引用调研智能体（`agent/`）

基于学者配置自动完成代表作筛选、多源开放 PDF 获取与版本身份核验、原生 Tool Calling 全文精读、PDF 原文字符级坐标回钉（`norm-v2`）、隐藏初判的独立盲审复核、知名学者署名核源及无模型析取范式（DNF）裁决，输出学术调研报告（HTML / PDF）与可离线逐字节复验的冻结证据快照。核心实现位于 `agent/`，只读复用 `backend/` 的元数据采集与存储层。

调研成品与证据文件索引见 [输出结果说明](../outputs/README.md)。

## 核心流程

1. **三源学者消歧、代表作遴选与分层抽样**：支持从最小学者线索（姓名 + 机构，可选主页/ORCID）出发，运行期联合 OpenAlex、ORCID Public API v3.0 与官方主页原文回钉完成身份确权与 2–5 个研究方向的自适应编译（`agent/scholar_identity.py`），亦支持直接加载冻结研究契约（如 `agent/config/sjtu.json`）复现正式评测基准；在去重后的 OpenAlex 候选池中按固定随机种子分层抽样（学者线索层、技术线索层、剩余随机层），并物理剔除 `agent/config/blind_set_exclusion_manifest.json` 中的 27 篇锁定盲测样本。
2. **多源 PDF 获取与自主精读**：通过 `httpx` 获取公开 PDF 并完成版本身份核验，由 `pymupdf4llm` 解析为连贯 Markdown；智能体按需调用 `search_paper`（全页检索）、`read_pages`（按页补读）、`inspect_visual_region`（图表视觉核查）与 `submit_findings` 完成自主探索。
3. **原文回钉与去偏盲审复核**：每条引文由确定性程序回钉至锁定 PDF 的规范化字符区间 `[char_start, char_end)`；高价值及含评价主张隐藏初判结果后交由异构复核模型重新判别评价对象，再经客观排名与一致性规则门禁裁决；学者头衔须经独立官方名录与时序核验。
4. **无模型确定性发布与审计**：依据析取范式（DNF）逻辑规则决定主张发布与单条撤证回退，原子导出冻结快照、`evidence_table.csv`、`ecosystem.json` 与 `exploration.json`，并支持基于冻结快照以写审分离流水线渲染最终学术报告。

## 环境配置

```bash
.venv/bin/python -m pip install -r requirements.txt -r agent/requirements.txt
```

如需联网执行新调研，在仓库根目录 `.env` 配置 OpenAI 兼容端点（`.env` 不入库）：

- **必填**：`LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`（可选 `LLM_RPM_LIMIT`）
- **可选**：`VISION_LLM_BASE_URL` / `VISION_LLM_API_KEY` / `VISION_LLM_MODEL`（视觉核查端点）、`L4_VERIFIER_BASE_URL` / `L4_VERIFIER_API_KEY` / `L4_VERIFIER_MODEL`（独立复核模型端点）

## 离线回放与重渲染

最终阅读版学术报告位于 [学术调研报告（PDF）](../outputs/v5-final/report.pdf)，底层冻结快照内同时保留快照原生报告与校验清单。安装依赖后，可在完全断网环境下执行回放、审计、撤证与预览渲染（PDF 导出需本机 Chrome 或 Edge，不调用在线模型）：

```bash
# 离线回放与归档口径审计（校验清单哈希、统计一致性与引文回查链接）
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent replay \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --offline --strict-current-metrics
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent audit-snapshot \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --strict-current-metrics

# 将冻结快照重新渲染为预览 HTML/PDF（不修改原快照，仅导出 HTML 可加 --no-pdf）
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent render-report \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --out-html outputs/preview/report.html
```

## 常用命令

```bash
# 任意学者零配置三源身份消歧与自适应方向核验（支持跨语种机构桥接及冻结候选池同口径回归对照）
.venv/bin/python -m agent verify-scholar --name "俞凯" --affiliation "上海交通大学"
.venv/bin/python -m agent verify-scholar --config agent/config/presets/kai_yu.json \
  --frozen-candidates data/shared/candidates.json --out-dir outputs/identity_verification/kai_yu_check

# 离线校验冻结研究契约 / 发起新调研或断点续跑（支持 --name/--affiliation 零配置或 --config 冻结契约）
.venv/bin/python -m agent run --config agent/config/sjtu.json --validate-input-only
.venv/bin/python -m agent run --name "<SCHOLAR_NAME>" --affiliation "<INSTITUTION>" --study <STUDY_ID>
.venv/bin/python -m agent run --config agent/config/sjtu.json --study <STUDY_ID>
.venv/bin/python -m agent resume --study <STUDY_ID>

# 零网络单证撤回审计（正式样本与独立候补探索队列）
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent run-retraction --study <STUDY_ID> --snapshot <SNAPSHOT_ID>
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent run-retraction --study <STUDY_ID> --snapshot <SNAPSHOT_ID> --exploration

# 锁定盲测集：生成本地标注工作台、冻结预测与金标评分
.venv/bin/python scripts/render_blind_annotator.py
.venv/bin/python -m agent predict-locked --lock outputs/p2_semantics/blind_material_lock_27.json --study <BLIND_STUDY_ID>
.venv/bin/python -m agent evaluate-locked \
  --predictions outputs/blind_predictions/<BLIND_STUDY_ID>/frozen_locked_predictions.json \
  --gold outputs/p2_semantics/blind_adjudicated_gold_27.json \
  --out-file outputs/blind_predictions/<BLIND_STUDY_ID>/locked_blind_evaluation_report.json

# 离线单元测试（基础数据层 34 项 + 智能体核心 133 项）
.venv/bin/python -m unittest discover -s tests -v
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m unittest discover -s agent/tests -t . -v
```

> 离线冷启动说明：`tiktoken` 采用按需惰性加载，`replay` / `audit-snapshot` / `run-retraction` / `evaluate-locked` 均不访问网络；完整的逐字节 PDF 切片复验需本机具备对应哈希的 PDF 缓存。

## 模块结构

| 模块 | 职责说明 |
| --- | --- |
| `__main__.py` / `run.py` | CLI 入口、四阶段并发编排、断点续跑与离线回放 |
| `contracts.py` / `prompts.py` / `llm.py` / `ledger.py` | 领域数据契约、提示词注册与哈希指纹、双端点网关、SQLite 请求账本 |
| `scholar_identity.py` / `sources.py` / `http_clients.py` / `acquisition.py` / `selection.py` | 运行期三源学者消歧与自适应方向编译、数据层适配、多源 PDF 获取、代表作审计与分层抽样 |
| `parser.py` / `audit_norm.py` / `grounding.py` / `bibliography.py` | PDF 解析与全页检索、`norm-v2` 规范化、坐标回钉与参考文献绑定 |
| `investigator.py` / `verifier.py` / `honors.py` / `ecosystem.py` | 多轮自主精读循环、隐藏初判盲审与规则门禁、荣誉核源与开源生态分类 |
| `publication.py` / `metrics.py` / `report.py` / `academic.py` / `audit.py` | 无模型 DNF 发布与撤证、统计汇总、报告渲染、写审分离学术报告与字节审计 |
| `discovery.py` / `experiments.py` / `blind_eval.py` | 独立候补探索调度、消融与撤证实验运行器、锁定盲测评测 |
| `config/` / `templates/` / `tests/` | 学者配置、官方荣誉名录、盲测隔离清单、Jinja2 模板与离线单测 |

## 冻结结果速览

- **正式调研快照**（[sjtu_yukai_v32_showcase / snap_20261220T064442Z](../outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/)）：共抽查 45 篇施引文献，36 篇完成全文核查，发布 56 条主张、16 条署名归因与 233 条原子证据，正向纳入 10 篇（排除自引 9 篇、严格独立 7 篇）。明细见 [覆盖统计](../outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/coverage.json)。
- **锁定盲测清单**：[27 篇评测文献清单](../outputs/p2_semantics/blind_material_lock_27.json)。
