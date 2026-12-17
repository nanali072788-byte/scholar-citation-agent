# 学者引用调研智能体（B 层）

B 层接收目标学者配置与调查范围（默认配置位于 `agent/config/sjtu.json`），自动完成代表作筛选、多源 PDF 获取与身份核验、基于原生 Tool Calling 的学术全文精读与去偏语义复核，并输出可离线回放、可按字节复验 PDF 切片的中文调研报告与七文件冻结快照。全部业务代码位于 `agent/`，只读复用 A 层 `backend/`。

## 核心能力

- **配置驱动的代表作筛选与分层抽样**：按学者配置中的机构履历与方向权重在三个研究方向各选出 1 篇代表作，一次调用提取核心贡献别名与通用机制，采用固定种子执行 `4 + 4 + 4 = 12` 分层抽样并支持一轮补样。
- **多源 PDF 获取与五信号身份核验**：统一通过 `httpx` 从本地缓存或授权开放站点（arXiv / ACL Anthology / NeurIPS / PMLR / ISCA 等）获取 `%PDF-` 实文，结合 RapidFuzz 标题/作者/年份/DOI/arXiv 五信号校验版本身份；缺失可读全文的样本保留在总分母中记为覆盖损失。
- **自然语篇精读与原生 Tool Calling 循环**：
  - 使用 `pymupdf4llm` 提取连贯的整页 Markdown 供模型阅读（保留章节层级、表格结构与图注），彻底摆脱碎句编号与高膨胀 JSON 包装；
  - 对 40k Token 以内的常见论文整篇直接送读（一次直出，零多余翻页），超长专著自动按目录与锚点窗口按需调用 `search_paper` / `read_pages` / `inspect_visual_region` / `submit_findings`；
  - 采用 **Append-Only 对话历史** 保持前缀完全不变，最大化 OpenAI 兼容网关的 Prefix KV Cache 复用率。
- **离线原文坐标回钉与去偏语义核验**：
  - 模型仅需引用自然原文片段，由 `grounding.py`（借鉴 LangExtract 对齐级联 + RapidFuzz）自动回钉到冻结的 `norm-v2` 页哈希与精确字符半开区间 `[char_start, char_end)`；
  - `verifier.py` 在独立无初判上下文中执行去偏 L4 语义复核，防范群引拔高、联合系统夸赞误归因与基线对比误判为采用；
  - `honors.py` 独立核查论文首页署名与 ACL / ISCA / IEEE / ACM Fellow 等头衔名录，严格遵守荣誉授予年份与论文版本年份的时序边界，绝不倒推荣誉或由共著推断个人背书。
- **原子快照导出、离线复验与盲测评测**：基于 Jinja2 自动转义模板渲染无硬编码中文 HTML 报告，原子封存 B → C 七文件契约；支持零网络 `replay`、`audit-snapshot`（逐页逐切片复验）、`run-retraction`（逐条撤证传播）、`run-ablation`（A/B/C/D 配对消融）以及独立锁定盲测集的 `predict-locked` / `evaluate-locked`。

## 架构与模块地图（24 个职责单一模块 + 1 个 Jinja2 模板）

```text
学者与范围 → 归属审核与代表作筛选 → 目标贡献提取 → 分层引文抽样
                                                   ↓
                       每对作品有界并发审阅（Append-Only 原生 Tool Calling）
       PDF 双轨解析(Markdown + norm-v2) → 书目绑定 → 全文/按需精读 & 视觉区域核查 → 提交自然引文
                                                                                ↓
       独立页首荣誉核查 ←────────── QuoteGrounder 坐标回钉 + 独立去偏 L4 语义复核
                                                   ↓
       可选一轮补样 → L5 离线 DNF 发布/撤证 → Jinja2 报告渲染 → 七文件冻结快照导出
```

```text
agent/
├── __init__.py / __main__.py  # 包导出与统一 CLI 入口
├── run.py                     # 四阶段有界并发编排、断点续跑（resume）与离线回放（replay）
├── contracts.py               # Pydantic 领域契约、正交 CitationSemantics 单一投影与七文件导出结构
├── prompts.py                 # 零泄漏集中式提示词注册表与分组件 SHA-256 指纹
├── llm.py                     # AsyncOpenAI 双端点（文本/视觉）网关、限流退避与分角色思考开关
├── ledger.py                  # 2 事务 WAL 模式 SQLite 账本（预算控制、前缀缓存与推理链审计）
├── audit_norm.py              # 冻结 norm-v2 整篇顺序文本规范化与页哈希引擎
├── parser.py                  # pymupdf4llm Markdown 解析、段落 BM25 索引、页首版本日期提取与视觉裁剪
├── grounding.py               # 确定性四级级联 QuoteGrounder（Markdown 原文 -> norm-v2 字符区间）
├── bibliography.py            # 参考文献解析、RapidFuzz 绑定、同作者同年份冲突检测与锚点定位
├── investigator.py            # Append-Only 原生 Tool Calling 精读循环与前缀缓存遥测
├── verifier.py                # 独立无初判上下文去偏 L4 语义复核与 RESTRICT_SCOPE 自动补全
├── honors.py                  # 独立页首署名与知名学者头衔核查（含印刷 Fellow 识别与时序校验）
├── publication.py             # 零网络 L5 确定性 DNF 发布裁决与单证据撤回传播引擎
├── metrics.py                 # 单一逐边事实表与覆盖率统计汇总
├── report.py                  # Jinja2 中文报告渲染、HTML↔JSON 双向一致性校验与原子封存
├── templates/report.html.j2   # 自动转义动态中文报告模板（零学者/机构硬编码）
├── audit.py                   # 共享断网守卫、逐字节 PDF 切片复验与盲测隔离校验
├── http_clients.py            # 统一 httpx 开放检索/下载客户端、唯一 DOI 规范化与魔数安全校验
├── sources.py                 # A 层 ScholarTools 只读适配器与参数顺序守卫
├── acquisition.py             # 多源全文获取与五信号三态文档身份核验
├── selection.py               # 配置驱动的代表作筛选、一次贡献提取、分层抽样与补样决策
├── experiments.py             # 零网络撤证实验与 A/B/C/D 配对消融实验
├── blind_eval.py              # 独立物理锁定盲测集并发冻结预测与二分图配对评测
└── config/ · tests/           # 学者研究配置（sjtu.json）、11 个领域离线测试集与独立联网冒烟测试
```

## 环境配置与零代码模型切换

所有命令在仓库根目录执行。网关层默认读取根目录 `.env` 中的 OpenAI 兼容端点配置（`.env` 不入库），支持**零代码切换**交大网关或其他 OpenAI 兼容多模态端点（文本/视觉可独立配置）：

```bash
# 安装依赖（Python 3.13）
.venv/bin/python -m pip install -r agent/requirements.txt
```

- **默认交大网关配置（文本 + 视觉双端点）**：
  - 在 `.env` 设置 `LLM_BASE_URL=https://models.sjtu.edu.cn/api/v1`、`LLM_API_KEY=<key>`、`LLM_MODEL=deepseek-chat`、`VISION_LLM_MODEL=qwen3.8-27b`、`LLM_RPM_LIMIT=18`。
- **切换至其他 OpenAI 兼容多模态端点**：
  - 在 `.env` 覆盖 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`（单端点支持视觉时无需额外配置 `VISION_LLM_*`）；若目标模型支持思考模式，可通过 `LLM_ENABLE_THINKING=false` 或 `thinking_by_role` 分角色控制。

## 常用 CLI 命令

```bash
# 1. 仅校验输入契约（纯离线）
.venv/bin/python -m agent run --config agent/config/sjtu.json --validate-input-only

# 2. 启动一次完整调研 / 断点续跑
.venv/bin/python -m agent run --config agent/config/sjtu.json --study <STUDY_ID>
.venv/bin/python -m agent resume --study <STUDY_ID>

# 3. 离线回放快照 / 逐字节 PDF 切片复验 / 零网络撤证实验
.venv/bin/python -m agent replay --study sjtu_yukai_20261217_verified --snapshot snap_20261217T044610Z --offline
.venv/bin/python -m agent audit-snapshot --study sjtu_yukai_20261217_verified --snapshot snap_20261217T044610Z
.venv/bin/python -m agent run-retraction --study sjtu_yukai_20261217_verified --snapshot snap_20261217T044610Z

# 4. 跨方向配对 A/B/C/D 消融实验（按方向轮转并优先覆盖长专著、视觉区域与 L4 复核边）
.venv/bin/python -m agent run-ablation --study sjtu_yukai_20261217_verified --snapshot snap_20261217T044610Z --max-cases 6

# 5. 独立盲测集冻结预测与人工真值配对评测
.venv/bin/python -m agent predict-locked \
  --lock outputs/p2_semantics/blind_material_lock_27.json \
  --study <BLIND_STUDY_ID>
.venv/bin/python -m agent evaluate-locked \
  --predictions outputs/blind_predictions/sjtu_yukai_blind27_clean_arch_20261217/frozen_locked_predictions.json \
  --gold outputs/p2_semantics/blind_adjudicated_gold_27.json \
  --out-file outputs/blind_predictions/sjtu_yukai_blind27_clean_arch_20261217/locked_blind_evaluation_report.json

# 6. 运行全量测试（A 层 17 项 / B 层严格断网离线 39 项 / 联网冒烟 1 项）
.venv/bin/python -m unittest discover -s tests -v
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m unittest discover -s agent/tests -t . -v
RUN_LIVE_GATEWAY_TESTS=1 .venv/bin/python -m unittest discover -s agent/tests/live -v
```

## C 层对接与产出品说明

### 1. 前端展示、课程报告与答辩：最新正式快照

快照目录：`outputs/sjtu_yukai_20261217_verified/agent/snap_20261217T044610Z/`（洁净提交 `d9f78e6`，`git_dirty=false`，`architecture="clean_tool_calling"`）

- **七文件契约 100% 兼容**：`manifest.json`、`input.json`、`selection.json`、`evidence.json`、`events.json`、`coverage.json`、`report.html`。
- **实测质量与复验结果**：42 条抽样关系、32/42 可读全文（32/32 精确绑定）、**41/41 条获准发布主张（0 条误弃权）**（`extend: 2 / adopt: 3 / reuse_resource: 2 / compare: 8 / background: 17 / mention: 9`；情感严格收敛至 `neutral: 38 / positive: 2 / mixed: 1`，榜单排名客观陈述不再误判为正面赞许，`RESTRICT_SCOPE` 修订闭环 100% 落地发布）、**18 条知名学者归因**（零倒推），整篇 `audit-snapshot` 通过 **35/35 唯一 PDF（含全部 3 篇代表作原文，HIS 精确定位至第 3 页摘要并自动提取 `HIS / HIS model / HIS system` 别名）· 826 页 · 151/151 `norm-v2` 原文切片** 逐字节复验；净未缓存输入 Token `688,627`（较 `f9_final` 降低 **17.8%**，前缀缓存命中 `121,520`）；`run-retraction` 201/201 条证据全部具备有效撤证传播。
- **跨方向 6 边配对消融**：`outputs/experiments/ablation_20261217T042245Z/paired_ablation_report.json` 覆盖全部 3 个方向各 2 篇高难度文献（含 246 页专著 `W4399631598`、80 页综述 `W3161207330`、视觉图表 `SpeechEval` 与多角色 L4 边），B 组（`equal_budget_window`）实耗 `215,884` Token 真实对齐 D 组预算（目标 `203,190` / D 组 `248,612`），清晰验证 D 组完整智能体在 0 弃权、多角色召回与去偏核验上优于 A/B/C 三组。
- 历史只读基线 `outputs/sjtu_yukai_20261216_f9_final/agent/snap_20261216T131851Z/` 与此前过程快照保持完整只读，继续通过离线 `replay` 与 `audit-snapshot` 回归校验。

### 2. 人工盲标与准确率评测：27 篇物理锁定盲测集

物理锁定清单：`outputs/p2_semantics/blind_material_lock_27.json`（与正式样本严格零重叠，含 19 篇可读 PDF 与 8 条覆盖损失记录）

- 最新冻结预测：`outputs/blind_predictions/sjtu_yukai_blind27_clean_arch_20261217/frozen_locked_predictions.json`（洁净提交 `16ef991`，`git_dirty=false`，`dev_overlap_count=0`，`human_labels_read=false`）。
- 19 篇可读盲测文献中完成有效裁决 **17/19**（仅 2 篇未决，较旧框架 5 篇未决减少 60%），产出 **23 条获准主张**，总提示 Token 由 `743,712` 降至 `317,311`（**-57.3%**）。
- 历史盲测预测目录 `outputs/blind_predictions/sjtu_yukai_blind27_locked_20261216/` 保持只读留档，便于双方案独立盲评对照。
