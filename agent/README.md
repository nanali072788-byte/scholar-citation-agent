# Agent 设计与运行说明（B 部分）

B 部分负责目标学者归属审核、三方向代表作筛选、多源材料获取与多信号身份核验、施引文献按版本隔离的有界自主调查、唯一权威正交引用语义建模（`CitationSemantics`）、统一证据束解析（`ResolvedEvidenceBundle`）与五层验证发布/撤证、三层关联 SQLite 轨迹账本、统一事实统计与七文件快照封存，以及校准预算受控对照实验与独立锁定盲测预测/评测链路。全部业务代码位于 `agent/` 目录，A 层 `backend/` 与根目录 `tests/` 保持零改动只读复用。

## 技术选型与唯一收敛调查核心

在交大模型网关（`deepseek-chat` 10 RPM + 授权多模态 `qwen3.8-27b`）7 个代表性流程场景测试（`outputs/p1_runtime_eval/c4_fair_runtime_convergence_report.json`）中，**声明式 `AsyncOpenAI` + 类型化 `ActionSelection` JSON + 按轮重构 `ContextAssembly`** 完成 **7/7** 代表流程（`14` 次请求、`97,204` 输入 Token；246 页专著 `W4399631598` 4 轮峰值 `14,953` Token、无上下文截断），而对比组 `PydanticAI ToolOutput` + 原生多轮消息历史在该测试配置下完成 **3/7** 代表流程（`36` 次请求、`399,590` 输入 Token；52 次工具执行成功后有 4 个场景触发 `usage_limit_exceeded`）。注：`7/7` 指代表流程正常完结率而非学术语义判断正确率，两组对比同时涉及框架、动作协议与消息历史策略等多个变量，结论严格限定在本项目模型、网关与配置范围内，不推论 PydanticAI 在一般场景下必然产生四倍 Token 开销。系统据此保留单一生产技术栈并移除未使用的 `pydantic-ai-slim` 依赖：

- **唯一调查执行核心（`review.investigate_edge`）**：正式运行（`run` / `resume`）、独立锁定盲测预测（`predict-locked`）、配对消融（`run-ablation`）、原始材料遮蔽、真实网关集成测试与兼容包装入口（`runtime.investigate_citation`）全部进入同一个底层调查执行核心：`investigate_edge` → `prepare_edge` → `explore_edge` → `verify_proposals` → `finalize_edge`。实验模式差异仅由显式策略参数、上下文预算与验证开关控制，不维护第二套调查循环。
- **唯一模型网关与共享硬预算控制**：`OpenAICompatibleGateway`（`AsyncOpenAI(max_retries=0)`）统一承接全部文本 JSON 与 `qwen3.8-27b` 视觉调用，集中处理完整 JSON、长度截断、空响应、拒答、超时、10 RPM `HTTP 429` 记账指数退避及最多 1 次 L1 格式修复；`EdgeBudgetController` 在正式运行与实验入口统一追踪单边轮次、Explorer 请求、定向补证请求、L4 复核请求、格式修复请求、视觉请求与传输重试，跨切版、补证或复核均不重置已消耗额度。
- **三层关联 SQLite 账本（`StudyStore`）**：
  1. `llm_requests` 四态账本（`pending` → `in_flight`［进程异常中断后显式隔离为 `needs_reconciliation` 待对账，禁止未知远端计费状态静默重发；本地 SQLite 保证本机无静默重复投递，但不宣称单独保证远端服务端零计费］→ `response_archived`［响应已归档未结算时离线单次结算］→ `completed / failed_settled`）；
  2. `tool_executions` 工具调用轨迹表（记录动作参数、交付材料 ID 与执行状态）；
  3. `events` 学术决策事件表（通过 `source_request_ids` 与 `dependent_tool_call_ids` 稳定关联模型请求与工具调用）。
- **三级文档理解、跨页参考条目恢复与按线交付粒度 `MaterialLedger`**：
  - **Level A（`pdf_norm.py`）**：保持 `norm-v2` 整篇顺序页面文本、页级 `text_sha256` 与半开字符区间 `[char_start, char_end)` 完全兼容；
  - **Level B（`biblio.py` / `reading.py` / `retrieval.py` / `context.py`）**：在不可变 `norm-v2` 页文本之上构建跨页参考文献切分（识别页眉页脚、Preprint 标识、紧字距粘连条目与跨页续行）、DOI/首作者年份冲突优先绑定与零锚点反向核查恢复（`diagnose_and_recover_reference_binding`）；混合精确别名与章节感知 Okapi BM25 检索；`MaterialLedger.sync_from_wire_payload` 严格依据最终发送给模型的序列化 JSON 载荷登记四级交付粒度（`metadata_only / preview / partial / full`），消除单次请求内跨字段正文重复，对 240 字符表格预览强制要求完整补读后方可作为强主张支持证据，并在已读材料被滑窗驱逐后重读时恢复完整原文；
  - **Level C（`retrieval.py` / `review.py` / `audit.py`）**：按需对指定页与 2 位小数规范化 `bbox`、固定 `render_dpi` 渲染区域 PNG（`pdf_visual_region`），完整记录文档摘要、PyMuPDF 渲染器及版本、`region_sha256`、视觉请求 ID、原始观察及与图注/文字证据关系，支持离线重渲染复验与撤证传播。

## 模块结构与数据所有权

```text
agent/
├── schemas.py        # Pydantic v2 领域模型、唯一权威 CitationSemantics（含投影不变量守卫）与七文件契约
├── store.py          # SQLite 三层关联账本（llm_requests / tool_executions / events）与统一 EdgeBudgetController
├── gateway.py        # 唯一模型网关 OpenAICompatibleGateway（429 记账退避、单次格式修复、qwen3.8-27b 视觉调用）
├── sources.py        # A 层 ScholarTools 离线/在线只读适配与输入契约加载
├── acquisition.py    # 统一材料获取（缓存→可信链接→确定性 DOI 映射→受控查询→预印本回退）与五信号三态身份核验
├── pdf_norm.py       # Level A norm-v2 整篇顺序页面规范化与跨页状态机（历史坐标与哈希兼容基石）
├── biblio.py         # 跨页参考文献精细切分、DOI/作者年份冲突优先级绑定、紧字距正文锚点提取与版本工作区隔离
├── selection.py      # 机构履历消歧、三方向代表作筛选、多标签 CandidateFeatures、受预算摘要富化与一轮补样
├── reading.py        # 结构化文档索引（章节/段落/句/图注/表格/脚注/参考条目）、混合 BM25 检索与切片构造
├── retrieval.py      # 校准 Token 估算器、章节感知 BM25 索引、Level B 版面叠加与 Level C 确定性视觉渲染
├── context.py        # 四级交付粒度 MaterialLedger（wire 级同步）、零重复正文组装与滑窗驱逐重读恢复
├── verification.py   # ResolvedEvidenceBundle、12 类 ProofObligation、群引防拔高、证据去重与 L4 独立去偏复核
├── review.py         # 唯一单边调查执行核心（investigate_edge：prepare/explore/反向参考恢复/补证/verify/finalize）
├── runtime.py        # 轻量兼容包装入口（investigate_citation 直接委托 review.investigate_edge）与被动传输层审计观察器
├── publication.py    # L5 离线 DNF 发布判定（含权威语义投影一致性硬门禁、多分支替代支持集与单证据撤证传播）
├── metrics.py        # 单一事实源 EdgeFactRow / StudyFactTable（显式标注历史快照 legacy_compat_inferred 兼容来源）
├── report.py         # StudyReportView 构建、受校验综合观察、中文 HTML 纯渲染、HTML↔JSON/悬空/私有路径校验与原子导出
├── audit.py          # 整篇 PDF 文本切片与视觉区域 SHA-256 自动化复验、全源码/配置确定性摘要与盲测隔离检查
├── blind_eval.py     # 独立锁定 27 篇盲测集一次性冻结预测（predict-locked）与人工仲裁真值确定性配对评测（evaluate-locked）
├── experiments.py    # 校准预算 A/B/C/D 配对消融、固定候选集 Verifier 消融、确定性撤证归因、原始材料遮蔽与评测导出
├── run.py            # 四阶段运行编排（freeze_study_plan / run_edge_batch / run_supplement_pass / synthesize_and_export）
├── config/           # sjtu.json 调查配置、honor_registry.json 权威荣誉名录、dev_isolation_manifest.json 开发接触隔离清单
└── tests/            # 133 项零网络离线确定性测试（含 F0–F8 专项回归）与 tests/live/ 3 项真实交大网关集成测试
```

## 九动作调查协议、唯一权威语义与五层验证发布（L1–L5）

每条引用关系在独立版本工作区内运行，模型每轮从 9 个类型化动作中选择一项：`inspect_outline`、`search_document`、`read_passages`、`inspect_reference`、`inspect_visual_region`、`request_version`、`verify_person`、`submit`、`abstain`。

提交候选主张时，**`CitationSemantics`（`object / operation / purpose / modification / evaluation(polarity, target) / scope / evidence_ids / limiting_evidence_ids`）为唯一权威学术语义真值**；旧契约字段 `(action, sentiment, sentiment_target)` 全生命周期由确定性函数 `project_semantics_to_legacy_action(semantics)` 派生并经 `model_copy` 与 L5 发布门禁双重校验，保证所有新发布主张兼容投影一致率 100%。历史只读快照中无 `semantics` 的记录仅按兼容路径读取并标记 `legacy_compat_inferred`，绝不改写历史快照或伪装成原始模型输出。

| 层级 | 模块 | 核心验证规则 |
| :--- | :--- | :--- |
| **L1 协议与全量存在性** | `gateway.py` / `verification.py` | Pydantic 严格模式与语义投影不变量校验；`ResolvedEvidenceBundle` 对 `sentence_ids`、`limiting_sentence_ids`、`reference_entry_ids` 与 `semantics.evidence_ids` 执行 `all(...)` 存在性校验 |
| **L2 来源、版本与线级交付粒度** | `acquisition.py` / `context.py` / `verification.py` | 校验 `confirmed / ambiguous / mismatch` 身份三态、当前激活 `version_id` 及请求线级 `MaterialLedger`：未交付材料触发 `undelivered_evidence_guard`，滑窗驱逐材料触发 `evicted_from_visible_context_guard`，仅展示 240 字符预览的长表格触发 `preview_only_material_requires_full_read` 自动要求完整补读 |
| **L3 12 类证明义务、群引归因与去重** | `verification.py` | 核查 12 类 `ProofObligation`（区分提及、背景/启发 `inspired_by`、对比、实际采用、修改适应、直接技术扩展、资源复用、正面评价、批评局限、联合共同评价 `joint_cited_works`、知名学者共著与个人独立背书）；阻止无目标专属证据的群引自动升级为单篇 `adopt / extend` 或专属 `positive`；消除物理重复切片与同命题机械重复改写，保留同一原文的不同学术用途与限制句 |
| **L4 全材料独立去偏复核** | `verification.py` / `review.py` | 独立上下文隐藏初审解释与作者声望，完整交付正文、图注、完整表格、限制句与视觉观察，针对因果/继承扩张、后续创新错归、共同属性升级单篇赞扬等八类拔高风险输出 `SUPPORTED / AMBIGUOUS / CONTRADICTED / NEEDS_EVIDENCE / RESTRICT_SCOPE`；`NEEDS_EVIDENCE` 允许最多 1 轮受预算控制的 Explorer 定向补证，验证器绝不自行代挂证据直接发布 |
| **L5 离线 DNF 发布与撤证** | `publication.py` | 零联网确定性校验权威语义投影 100% 一致、最小/多分支替代支持集版本相容性（禁止跨版本混拼，支持正文、图注、完整表格与 `pdf_visual_region`）、L2/L3/L4 核验门禁与荣誉授予时序；撤除任意证据自动级联重算失撑主张、报告项与统计指标，并区分存在替代支持集与实际失撑撤回 |

## 运行、审计、独立盲测与实验命令

安装依赖并在仓库根目录 `.env` 配置 `LLM_BASE_URL` 与 `LLM_API_KEY`（可选 `OPENALEX_API_KEY`、`S2_API_KEY`）：

```bash
.venv/bin/python -m pip install -r agent/requirements.txt
```

### 1. 离线确定性测试与真实网关集成测试

```bash
# A 层后端回归测试（17 项，零改动验证）
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v

# B 层离线确定性测试（133 项，含原有单测与 F0–F8 专项回归，_offline_guard 强制阻断全部网络套接字）
.venv/bin/python -m unittest discover -s agent/tests -p "test_*.py" -v

# B 层真实交大模型网关集成测试（3 项，实际请求交大模型网关与本地真实缓存 PDF）
.venv/bin/python -m unittest discover -s agent/tests/live -p "test_*.py" -v
```

### 2. 端到端调研运行、断点恢复、离线回放与全量 PDF 切片复验

```bash
# 输入契约纯离线自检（sha256=ad58d7268b2edcb8a4b0b8049ebc11321649f3bcfa7c5f4e29c035da11a798c4）
.venv/bin/python -m agent run --config agent/config/sjtu.json --validate-input-only

# 启动全新正式调研运行（历史只读快照 sjtu_yukai_20261215、sjtu_yukai_20261216_t8、sjtu_yukai_20261216_c5 受写保护）
.venv/bin/python -m agent run --config agent/config/sjtu.json --study <NEW_STUDY_ID>

# 从 SQLite 三层账本断点幂等恢复运行
.venv/bin/python -m agent resume --study <STUDY_ID>

# 纯离线回放（校验 manifest SHA-256、外键完整性并重算 L5 发布与覆盖统计）
.venv/bin/python -m agent replay --study <STUDY_ID> --snapshot <SNAPSHOT_ID> --offline

# 整篇 PDF 文本与视觉切片复验（支持新快照及三份历史只读快照 82/82、162/162、169/169 回归复验）
.venv/bin/python -m agent audit-snapshot --study <STUDY_ID> --snapshot <SNAPSHOT_ID>
.venv/bin/python -m agent audit-snapshot --study sjtu_yukai_20261215 --snapshot snap_20261215T160540Z
.venv/bin/python -m agent audit-snapshot --study sjtu_yukai_20261216_t8 --snapshot snap_20261216T060759Z
.venv/bin/python -m agent audit-snapshot --study sjtu_yukai_20261216_c5 --snapshot snap_20261216T092405Z
```

### 3. 独立锁定盲测预测与人工仲裁真值评测（B ↔ C 交接规范）

系统严格区分三类预测分区（`prediction_partition`），**严禁混用**：
- `development_predictions`：开发接触集样本（见 `agent/config/dev_isolation_manifest.json`），仅用于回归调试与开发集案例对照；
- `formal_study_predictions`：由 `export-eval` 从某次正式调查快照导出的候选包（例如 C5 的 42 条正式调查关系），**与独立锁定的 27 篇盲测清单作品交集为零，绝不能与 27 篇盲测人工标注直接配对**；
- `locked_blind_predictions`：由 `predict-locked` 针对物理锁定清单 `outputs/p2_semantics/blind_material_lock_27.json`（27 条独立样本：19 条可读 PDF + 8 条覆盖损失）一次性冻结生成的正式盲测预测。

```bash
# 1) B 侧在代码与提示词冻结后，对锁定 27 篇独立盲测清单执行一次性正式预测（禁止读取人工标签）
.venv/bin/python -m agent predict-locked \
  --lock outputs/p2_semantics/blind_material_lock_27.json \
  --config agent/config/sjtu.json \
  --study <LOCKED_BLIND_STUDY_ID>

# 2) C 侧完成双盲标注与分歧仲裁后，执行严格稳定键配对与正式指标计算
.venv/bin/python -m agent evaluate-locked \
  --predictions outputs/blind_predictions/<LOCKED_BLIND_STUDY_ID>/frozen_locked_predictions.json \
  --gold <ADJUDICATED_GOLD_JSON> \
  --out-file outputs/blind_predictions/<LOCKED_BLIND_STUDY_ID>/locked_blind_evaluation_report.json
```

**致 C 层标注与评测同学的明确作业步骤**：
1. **应阅读的原始 PDF**：按 `outputs/p2_semantics/blind_material_lock_27.json` 中 19 条 `blind_status="readable_locked"` 记录给出的 `content_sha256`（以及 `cache_pdf_filename`），在本地 `data/cache/` 目录打开对应冻结 PDF 原文；其余 8 条 `coverage_loss` 记录保持覆盖损失状态，不标为语义负例。
2. **应填写的空白标注表**：两位标注人分别复制（**切勿直接覆盖原空白模板**）`outputs/p2_semantics/blind_annotator_1_blank.json` 与 `outputs/p2_semantics/blind_annotator_2_blank.json`，独立阅读上述 19 份锁定 PDF 并填写用途（`action` / `semantics`）、评价极性与对象、支持页码/原文定位及是否应拒判。
3. **设盲隔离禁令**：在双人独立标注及分歧仲裁彻底完成并冻结前，**严禁打开或查看** `outputs/blind_predictions/<LOCKED_BLIND_STUDY_ID>/frozen_locked_predictions.json` 以及任何正式运行的 `predictions_and_locators.json`。
4. **分歧仲裁**：两位标注人比对各自标注结果，复制 `outputs/p2_semantics/blind_adjudication_blank.json` 生成仲裁真值文件（例如 `outputs/p2_semantics/blind_adjudicated_gold_27.json`），将顶层 `"human_labels_populated"` 设为 `true`，并填入每条记录的仲裁标签、`annotator_id` 与 `annotated_at`。
5. **配对与指标计算**：运行上方 `python -m agent evaluate-locked` 命令。程序会逐条强校验 `(edge_id, target_work_id, citing_work_id, version_id, content_sha256)` 五元组及非空仲裁状态（版本或哈希不符直接报错拒配），确定性输出总体与分类 Precision / Recall / F1（无有效分母项显式标记 `not_applicable`）、引用归因正确率、Evidence Precision / Recall、Unsupported Claim Rate、False Rejection Rate、覆盖损失统计与每正确发现 Token 成本。

### 4. 受控对照实验与快照评测包导出

```bash
# 按指定实验模式运行（fixed_window / equal_budget_window / autonomous_no_verifier / full_agent）
.venv/bin/python -m agent run --config agent/config/sjtu.json --experiment-mode fixed_window

# 在锁定快照文献版本与模型条件下执行校准预算 A/B/C/D 配对消融实验（记录逐篇 Explorer/L4 Token 与预算偏差）
.venv/bin/python -m agent run-ablation --study <STUDY_ID> --snapshot <SNAPSHOT_ID> --max-cases 3

# 对冻结快照执行零网络逐条确定性撤证实验（含未撤回证据的替代支持集/非必要证据原因归因）
.venv/bin/python -m agent run-retraction --study <STUDY_ID> --snapshot <SNAPSHOT_ID>

# 导出某次正式运行快照的评测与定位包（分区标记为 formal_study_predictions，区别于独立锁定盲测集）
.venv/bin/python -m agent export-eval --study <STUDY_ID> --snapshot <SNAPSHOT_ID>
```
