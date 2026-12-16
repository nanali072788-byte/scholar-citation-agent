# Agent 设计与运行说明（B 部分）

B 部分负责目标学者归属审核、三方向代表作筛选、多源材料获取与多信号身份核验、施引文献按版本隔离的有界自主调查、逐项五层验证与离线 DNF 发布/撤证、统一事实统计与七文件快照封存，以及受控对照实验与 C 层独立评测导出。全部代码位于 `agent/` 目录，`backend/` 保持零改动只读复用。

## 技术选型与运行底座

- **执行控制**：Python `asyncio` 有界并发批处理 + 面向单条引用关系的显式调查循环（`prepare_edge` → `explore_edge` → `verify_proposals` → `finalize_edge`），不引入 LangGraph、Agno、MCP、PaperQA2 等外部运行框架。
- **模型调用**：`AsyncOpenAI` SDK（默认对接上海交大模型网关 `deepseek-chat`，显式设置 `max_retries=0` 禁用隐式重试），严格区分完整 JSON、长度截断、空响应、意外工具调用、拒答、限流与超时；L1 协议错误最多执行 1 次结构修复。
- **数据模型与四态请求账本**：基于 **Pydantic v2** 定义领域对象与判别联合动作协议；使用 **SQLite**（`StudyStore`）维护 `pending`（未发出）→ `in_flight`（已发出结果未知，中断后隔离为 `needs_reconciliation` 防止静默重复计费）→ `response_archived`（响应已归档未结算，恢复时零重发单次结算）→ `completed / failed_settled`（幂等提交）四态请求账本，SQLite 事务内零网络等待。
- **PDF 规范化与精确坐标定位**：独立 `pdf_norm.py` 实现 `norm-v2` 整篇顺序规范化并显式传递跨页 `in_references` 状态，保留页级 `text_sha256` 与半开字符区间 `[char_start, char_end)`，支持通过 `audit-snapshot` 按 `content_sha256` 回查缓存 PDF 逐条复验全部切片。

## 模块结构与数据所有权

```text
agent/
├── schemas.py        # Pydantic v2 领域模型、8 动作判别联合协议与 B→C 七文件契约
├── store.py          # SQLite 四态请求账本、预算预扣与幂等结算、事件与记录存储、凭据词边界脱敏
├── gateway.py        # AsyncOpenAI(max_retries=0) 网关适配、响应分类与单次格式修复
├── sources.py        # A 层 ScholarTools 离线/在线只读适配与输入契约加载
├── acquisition.py    # 统一材料获取（缓存→可信链接→确定性 DOI 映射→受控查询→预印本回退）与五信号三态身份核验
├── pdf_norm.py       # norm-v2 整篇顺序页面规范化与跨页状态机
├── biblio.py         # 参考文献条目切分、多信号确定性绑定、句级归因与跨版本工作区隔离（VersionWorkspaceRegistry）
├── selection.py      # 机构履历消歧、三方向代表作筛选、多标签 CandidateFeatures、受预算控制摘要富化与一轮补样
├── reading.py        # 结构化文档索引（章节/段落/编号句/图表标题/脚注/参考条目）与精确切片提取
├── context.py        # 基于实际序列化 JSON Token 预算的上下文组装与每版 delivered_sentence_ids 追踪
├── verification.py   # 候选主张逐项 L2/L3 裁决、同批通过/失败隔离、未交付句拦截、结构与中文陈述语义对齐、L4 七维去偏复核
├── review.py         # 单边调查编排（prepare/explore/execute_action/resolve_evidence_gaps/verify/finalize）与 8 维署名荣誉核查
├── publication.py    # L5 纯离线 DNF 支持集判定、跨版本混拼阻断、单源文本同步与确定性撤证传播
├── metrics.py        # 单一事实源 EdgeFactRow / StudyFactTable、时间×重叠×用途正交分层统计与六类事件分解
├── report.py         # StudyReportView 构建、受校验综合观察、中文 HTML 纯渲染、HTML↔JSON/悬空/私有路径校验与原子导出
├── audit.py          # 整篇 PDF 坐标切片自动化复验、源码确定性摘要与开发接触样本盲测隔离检查
├── experiments.py    # A/B/C/D 四组配对消融、Harness 三档强度对照、确定性撤证实验、原始材料遮蔽（E03）与 C 层盲测导出
├── run.py            # 四阶段运行编排（freeze_study_plan / run_edge_batch / run_supplement_pass / synthesize_and_export）与并发取文去重
├── config/           # sjtu.json 调查配置、honor_registry.json 权威荣誉名录、dev_isolation_manifest.json 开发样本隔离清单
└── tests/            # 零网络确定性测试集（_offline_guard 强制拦截联网）与 tests/live/ 真实网关集成测试集
```

## 单边动作空间与五层验证发布（L1–L5）

每条引用关系在独立版本工作区内运行，模型每轮从 8 个类型化动作中选择一项：`inspect_outline`、`search_document`（支持文内动态别名发现）、`read_passages`、`inspect_reference`、`request_version`（严格切换隔离版本工作区）、`verify_person`、`submit`、`abstain`。

| 层级 | 模块 | 核心验证规则 |
| :--- | :--- | :--- |
| **L1 协议与存在性** | `gateway.py` / `review.py` | Pydantic 严格模式与当前版本注册 ID 校验；格式错误最多 1 次修复，伪造 ID 直接拒绝 |
| **L2 来源、版本与已交付材料** | `acquisition.py` / `biblio.py` / `verification.py` | 校验 `confirmed / ambiguous / mismatch` 身份三态与 `undelivered_evidence_guard`（句号须实际交付给模型上下文）；显式错误参考条目绝不静默回退；未填条目仅在唯一无冲突绑定时确定性补全并留痕 |
| **L3 归因、多提案隔离与语义对齐** | `verification.py` | 逐条隔离裁决同批多提案；拦截通用机制（DiT/POMDP/GNN）冒充专属贡献、同年同姓 `a/b` 冲突、未读锚点下全篇判背景，以及弱结构字段在中文 `text` 中的语义扩张；停滞重提与补证耗尽转入非发布 `abstained / rejected` |
| **L4 七维独立去偏复核** | `verification.py` | 独立上下文隐藏初审解释与作者声望，同时对结构化命题与最终中文陈述核查对象、行为（严格区分采用/扩展/资源复用/基线比较/评价/批评）、条件、时间、评价对象、范围与限制反例；歧义最多触发 1 次 `RESTRICT_SCOPE` 重核 |
| **L5 离线 DNF 发布与撤证** | `publication.py` | 零联网确定性校验最小支持集相容性（禁止甲版参考条目与乙版正文混拼）、L2/L3/L4 记录门禁与头衔授予时序（禁止未来头衔前推，共同署名绝不等同个人背书）；撤除任意证据自动级联更新主张、报告项与覆盖统计 |

## 运行、审计与实验命令

安装依赖并在仓库根目录 `.env` 配置 `LLM_BASE_URL` 与 `LLM_API_KEY`（可选 `OPENALEX_API_KEY`、`S2_API_KEY`）：

```bash
.venv/bin/python -m pip install -r agent/requirements.txt
```

### 1. 离线确定性测试与真实网关集成测试

```bash
# A 层后端回归测试（零改动验证）
.venv/bin/python -m unittest discover -s tests -v

# B 层离线确定性测试（即使存在 .env 亦由 _offline_guard 强制零网络执行）
.venv/bin/python -m unittest discover -s agent/tests -p "test_*.py" -v

# B 层真实模型网关集成测试（实际请求交大模型网关与本地真实缓存 PDF）
.venv/bin/python -m unittest discover -s agent/tests/live -p "test_*.py" -v
```

### 2. 端到端调研运行、断点恢复、离线回放与全量 PDF 切片复验

```bash
# 输入契约纯离线自检
.venv/bin/python -m agent run --config agent/config/sjtu.json --validate-input-only

# 启动全新调研运行（生成新 study_id 与七文件冻结快照，历史快照 sjtu_yukai_20261215 永久只读）
.venv/bin/python -m agent run --config agent/config/sjtu.json --study <NEW_STUDY_ID>

# 从 SQLite 账本断点恢复运行
.venv/bin/python -m agent resume --study <STUDY_ID>

# 纯离线回放（校验 manifest SHA-256、外键完整性并重算 L5 发布与覆盖统计）
.venv/bin/python -m agent replay --study <STUDY_ID> --snapshot <SNAPSHOT_ID> --offline

# 全量 PDF 坐标切片复验（按 content_sha256 从缓存整篇顺序解析 PDF，逐条核对页哈希与 [char_start, char_end) 原文切片）
.venv/bin/python -m agent audit-snapshot --study <STUDY_ID> --snapshot <SNAPSHOT_ID>
```

### 3. 受控对照实验与 C 层独立评测导出

```bash
# 按指定实验模式运行（fixed_window / equal_budget_window / autonomous_no_verifier / full_agent；非默认模式自动隔离至 outputs/experiments/）
.venv/bin/python -m agent run --config agent/config/sjtu.json --experiment-mode fixed_window

# 在锁定快照文献版本与模型条件下执行 A/B/C/D 四组配对消融实验（B 组自动匹配 D 组同边实测输入 Token 预算）
.venv/bin/python -m agent run-ablation --study <STUDY_ID> --snapshot <SNAPSHOT_ID> --max-cases 3

# 对冻结快照执行零网络逐条确定性撤证实验
.venv/bin/python -m agent run-retraction --study <STUDY_ID> --snapshot <SNAPSHOT_ID>

# 导出 C 层独立盲测隔离清单、结构化预测定位、轨迹成本与空白双盲标注表（human_labels_populated=false）
.venv/bin/python -m agent export-eval --study <STUDY_ID> --snapshot <SNAPSHOT_ID>
```
