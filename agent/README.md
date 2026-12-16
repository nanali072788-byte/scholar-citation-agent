# Agent 设计与运行说明（B 部分）

B 部分负责目标学者归属审核、三方向代表作筛选、多源材料获取与多信号身份核验、施引文献按版本隔离的有界自主调查、正交引用语义建模（`CitationSemantics`）、统一证据束解析（`ResolvedEvidenceBundle`）与五层验证发布/撤证、三层关联 SQLite 轨迹账本、统一事实统计与七文件快照封存，以及受控对照实验与 C 层独立设盲评测材料交付。全部业务代码位于 `agent/` 目录，A 层 `backend/` 与根目录 `tests/` 保持零改动只读复用。

## 技术选型与单一收敛运行底座

经交大真实模型网关（`deepseek-chat` 10 RPM + 授权多模态 `qwen3.8-27b`）7 场景同内核对称实证评测（`outputs/p1_runtime_eval/c4_fair_runtime_convergence_report.json`），**精简声明式 `AsyncOpenAI` + 类型化 `ActionSelection` JSON + 按轮重构 `ContextAssembly`** 以 **7/7（100%）** 完成率、`97,204` 输入 Token（246 页长专著 `W4399631598` 4 轮峰值 `14,953` Token、零截断）显著优于原生多轮历史 `PydanticAI ToolOutput` 方案（3/7 完成率、`399,590` 输入 Token、52 次过度工具调用触发额度耗尽）。系统据此收敛至唯一生产运行底座并移除 `pydantic-ai-slim` 依赖：

- **执行控制**：Python `asyncio` 有界并发批处理 + 面向单条引用关系的显式调查核心（`prepare_edge` → `explore_edge` → `verify_proposals` → `finalize_edge`，同时通过 `runtime.investigate_citation` 提供轻量声明式调用入口），零外部 Agent 编排框架冗余状态。
- **模型调用与限流退避**：`AsyncOpenAI` SDK（`max_retries=0` 禁用隐式重试），在 `gateway.py` 统一处理完整 JSON、长度截断、空响应、拒答、超时、10 RPM `HTTP 429` 指数退避（每次 429 均落盘记账）及最多 1 次 L1 结构修复；选择性视觉核查通过 `invoke_vision_text` 调用 `qwen3.8-27b`（自动将 base64 PNG 脱敏为 SHA-256 指纹）。
- **三层关联 SQLite 账本与硬预算控制器**：基于 **Pydantic v2** 与 **SQLite**（`StudyStore`）维护：
  1. `llm_requests` 四态崩溃安全账本（`pending` → `in_flight`［崩溃后隔离为 `needs_reconciliation`，严禁未知计费静默重发］→ `response_archived`［断点零重发单次结算］→ `completed / failed_settled`）；
  2. `tool_executions` 工具调用轨迹表（记录参数、返回材料 ID 与状态）；
  3. `events` 学术决策事件表（通过 `source_request_ids` 与 `dependent_tool_call_ids` 精确反查底层请求与工具调用）；
  4. `EdgeBudgetController` 单边共享硬预算控制器，确保初探、定向补证、L4 语义复核与视觉核查共享硬上限，杜绝补证额度重置漏洞。
- **三级文档理解与精确切片复验**：
  - **Level A（`pdf_norm.py`）**：`norm-v2` 整篇顺序规范化并显式传递跨页 `in_references` 状态，保留页级 `text_sha256` 与半开字符区间 `[char_start, char_end)`；
  - **Level B（`reading.py` / `retrieval.py`）**：章节/段落/编号句/图注/表格/脚注/附录结构化索引 + 精确别名与章节感知 Okapi BM25 混合检索（`DocumentSearchIndex`）+ 按序列化 Token 严格追踪当前请求可见集的三态 `MaterialLedger`（`observed / visible / pinned`）；
  - **Level C（`retrieval.py` / `audit.py`）**：针对流程图/跨列大表困难区域，按 2 位小数规范化 `bbox` 与固定 `render_dpi` 确定性渲染 PNG（`pdf_visual_region`），支持离线按字节 SHA-256 重渲染复验与单证据撤证传播。

## 模块结构与数据所有权

```text
agent/
├── schemas.py        # Pydantic v2 领域模型、正交 CitationSemantics、9 动作判别联合协议与七文件契约
├── store.py          # SQLite 三层关联轨迹（llm_requests / tool_executions / events）、四态账本与 EdgeBudgetController
├── gateway.py        # AsyncOpenAI(max_retries=0) 网关适配、HTTP 429 记账退避、单次格式修复与 qwen3.8-27b 视觉调用
├── sources.py        # A 层 ScholarTools 离线/在线只读适配与输入契约加载
├── acquisition.py    # 统一材料获取（缓存→可信链接→确定性 DOI 映射→受控查询→预印本回退）与五信号三态身份核验
├── pdf_norm.py       # Level A norm-v2 整篇顺序页面规范化与跨页状态机
├── biblio.py         # 参考文献条目切分、多信号确定性绑定、句级归因与跨版本工作区隔离（VersionWorkspaceRegistry）
├── selection.py      # 机构履历消歧、三方向代表作筛选、多标签 CandidateFeatures、受预算摘要富化与一轮补样
├── reading.py        # 结构化文档索引（章节/段落/句/图注/表格/脚注/参考条目）、混合 BM25 检索动作与切片构造
├── retrieval.py      # 校准 Token 估算器、三态 MaterialLedger、章节感知 BM25 索引、Level B 版面与 Level C 确定性渲染
├── context.py        # 基于实际请求序列化 JSON Token 预算的按轮上下文组装与 currently_visible_material_ids 审计
├── verification.py   # ResolvedEvidenceBundle 统一证据解析、ProofObligation 证明义务、定向补证缺口与 L4 全材料去偏复核
├── review.py         # 单边调查主循环（prepare/explore/execute_action/resolve_evidence_gaps/verify/finalize）与 8 维荣誉核查
├── runtime.py        # 单边声明式运行封装（investigate_citation）与 StudyStore 传输层审计桥接
├── publication.py    # L5 纯离线 DNF 支持集判定（含文本切片与 pdf_visual_region）、跨版本混拼阻断与确定性撤证传播
├── metrics.py        # 单一事实源 EdgeFactRow / StudyFactTable、时间×重叠×用途正交分层统计与六类事件分解
├── report.py         # StudyReportView 构建、受校验综合观察、中文 HTML 纯渲染、HTML↔JSON/悬空/私有路径校验与原子导出
├── audit.py          # 整篇 PDF 文本切片与视觉区域 SHA-256 自动化复验、源码确定性摘要与出版商 DOI 安全盲测隔离检查
├── experiments.py    # A/B/C/D 四组配对消融、Harness 三档强度对照、确定性撤证实验、原始材料遮蔽（E03）与 C 层盲测导出
├── run.py            # 四阶段运行编排（freeze_study_plan / run_edge_batch / run_supplement_pass / synthesize_and_export）
├── config/           # sjtu.json 调查配置、honor_registry.json 权威荣誉名录、dev_isolation_manifest.json 开发样本隔离清单
└── tests/            # 94 项零网络确定性测试集（_offline_guard 强制拦截联网）与 tests/live/ 3 项真实网关集成测试集
```

## 九动作调查协议与五层验证发布（L1–L5）

每条引用关系在独立版本工作区内运行，模型每轮从 9 个类型化动作中选择一项：`inspect_outline`、`search_document`（精确别名 + 章节感知 BM25）、`read_passages`、`inspect_reference`、`inspect_visual_region`（Level C PDF 区域多模态核查）、`request_version`（严格切换隔离版本工作区）、`verify_person`、`submit`、`abstain`。

| 层级 | 模块 | 核心验证规则 |
| :--- | :--- | :--- |
| **L1 协议与全量存在性** | `gateway.py` / `verification.py` | Pydantic 严格模式校验；通过 `ResolvedEvidenceBundle` 对 `sentence_ids`、`limiting_sentence_ids`、`reference_entry_ids` 与 `semantics.evidence_ids` 执行 `all(...)` 全量存在性校验（伪造如 `REF_NONEXISTENT` / `CAP_NONEXISTENT` 直接 `REJECT`） |
| **L2 来源、版本与当前请求可见性** | `acquisition.py` / `context.py` / `verification.py` | 校验 `confirmed / ambiguous / mismatch` 身份三态、当前激活 `version_id` 归属及严格请求序列化 `visible_material_ids`（区分从未交付 `undelivered_evidence_guard` 与已被滑动窗口驱逐需重新加载原文的 `evicted_from_visible_context_guard`） |
| **L3 归因、证明义务与防偏差补证** | `verification.py` | 基于已核验 `ResolvedEvidenceBundle` 检查九类 `ProofObligation`、通用机制冒充专属贡献、同年 `a/b` 冲突与结构/中文陈述对齐；若模型已读关键图注却漏挂，仅返回 `NEEDS_EVIDENCE` 候选材料提示与 `add_evidence / restrict_scope / withdraw` 三种对等出口，绝不自动代挂证据 |
| **L4 全材料独立去偏复核** | `verification.py` | 独立上下文隐藏初审解释与作者声望，由 `build_l4_payload_from_bundle` 完整交付正文原句、**图注原文**、**限制句原文**、表格与视觉观察记录，同时复核正交 `CitationSemantics` 与最终中文陈述；歧义最多触发 1 次 `RESTRICT_SCOPE` 重核 |
| **L5 离线 DNF 发布与撤证** | `publication.py` | 零联网确定性校验最小支持集相容性（禁止跨版本混拼，支持文本与 `pdf_visual_region` 证据）、L2/L3/L4 记录门禁与头衔授予时序（禁止未来头衔前推，共同署名绝不等同个人背书）；撤除任意单条证据自动级联撤回失撑主张、报告项与统计指标 |

## 运行、审计与实验命令

安装依赖并在仓库根目录 `.env` 配置 `LLM_BASE_URL` 与 `LLM_API_KEY`（可选 `OPENALEX_API_KEY`、`S2_API_KEY`）：

```bash
.venv/bin/python -m pip install -r agent/requirements.txt
```

### 1. 离线确定性测试与真实网关集成测试

```bash
# A 层后端回归测试（17/17 零改动验证）
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v

# B 层离线确定性测试（94/94，即使存在 .env 亦由 _offline_guard 强制零网络执行）
.venv/bin/python -m unittest agent/tests/test_*.py -v

# B 层真实交大模型网关集成测试（3/3，实际请求交大模型网关与本地真实缓存 PDF）
.venv/bin/python -m unittest discover -s agent/tests/live -p "test_*.py" -v
```

### 2. 端到端调研运行、断点恢复、离线回放与全量 PDF 切片复验

```bash
# 输入契约纯离线自检（sha256=ad58d7268b2edcb8a4b0b8049ebc11321649f3bcfa7c5f4e29c035da11a798c4）
.venv/bin/python -m agent run --config agent/config/sjtu.json --validate-input-only

# 启动全新调研运行（历史快照 sjtu_yukai_20261215 与 sjtu_yukai_20261216_t8 永久只读）
.venv/bin/python -m agent run --config agent/config/sjtu.json --study <NEW_STUDY_ID>

# 从 SQLite 三层账本断点幂等恢复运行
.venv/bin/python -m agent resume --study <STUDY_ID>

# 纯离线回放（校验 manifest SHA-256、外键完整性并重算 L5 发布与覆盖统计）
.venv/bin/python -m agent replay --study sjtu_yukai_20261216_c5 --snapshot snap_20261216T092405Z --offline

# 全量 PDF 文本与视觉切片复验（支持新快照 169/169 及历史快照 82/82、162/162 复验）
.venv/bin/python -m agent audit-snapshot --study sjtu_yukai_20261216_c5 --snapshot snap_20261216T092405Z
.venv/bin/python -m agent audit-snapshot --study sjtu_yukai_20261215 --snapshot snap_20261215T160540Z
.venv/bin/python -m agent audit-snapshot --study sjtu_yukai_20261216_t8 --snapshot snap_20261216T060759Z
```

### 3. 受控对照实验与 C 层独立评测导出

```bash
# 按指定实验模式运行（fixed_window / equal_budget_window / autonomous_no_verifier / full_agent）
.venv/bin/python -m agent run --config agent/config/sjtu.json --experiment-mode fixed_window

# 在锁定快照文献版本与模型条件下执行 A/B/C/D 四组配对消融实验
.venv/bin/python -m agent run-ablation --study sjtu_yukai_20261216_c5 --snapshot snap_20261216T092405Z --max-cases 3

# 对冻结快照执行零网络逐条确定性撤证实验（C5 快照全量 220 条证据测试）
.venv/bin/python -m agent run-retraction --study sjtu_yukai_20261216_c5 --snapshot snap_20261216T092405Z

# 导出 C 层作品级隔离盲测清单、结构化预测定位、轨迹成本与空白双人独立设盲标注表（human_labels_populated=false）
.venv/bin/python -m agent export-eval --study sjtu_yukai_20261216_c5 --snapshot snap_20261216T092405Z
```
