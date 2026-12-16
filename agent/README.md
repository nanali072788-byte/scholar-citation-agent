# 学者引用调研 Agent（B 部分）

B 部分接收目标学者信息（当前配置为俞凯教授），自动筛选代表作、精读施引论文 PDF 并核查引用用途，输出中文调研报告与结构化数据快照。代码位于 `agent/`，只读复用 A 部分的 `backend/`。

## 核心功能

- **代表作筛选与施引抽样**：核对学者机构履历，在语音处理、口语对话系统、自然语言理解与评测三个方向各选出 1 篇代表作，分层抽取施引样本并支持一轮补样。
- **PDF 获取与论文身份核对**：从本地缓存或开放链接获取全文，结合标题、作者、年份和 DOI 校验版本；缺少可用全文的样本记为覆盖损失。
- **多轮阅读与引用分类**：定位参考文献条目和正文引用处，按需检索并选读相关章节、表格或图像区域，判断具体用途（采用、修改基线、数据/资源复用、实验对比、方法启发、背景提及）和评价态度。
- **知名学者署名核查**：比对论文首页署名与 ACL / ISCA / IEEE / ACM Fellow 等名录，区分头衔取得时间与论文发表时间的先后关系。
- **快照导出与实验评测**：导出七文件数据快照，提供证据撤回测试、消融实验以及盲测预测与指标计算工具。

## 技术框架与实现架构

### 1. 使用的框架与组件

- **模型调用**：`openai` 官方 Python SDK（`AsyncOpenAI`），对接交大模型网关 `deepseek-chat`（文本推理）与 `qwen3.8-27b`（局部页面视觉核查）。未引入 LangGraph、PydanticAI 等外部编排框架，直接用 Python `asyncio` 控制调查循环与并发。
- **数据结构与校验**：`Pydantic v2`，约束模型每轮输出的 JSON 动作参数、结构化引用语义（`CitationSemantics`）以及导出的七文件格式。
- **文档解析与渲染**：`pypdf`（整篇顺序提取文本并保留页内字符区间）+ `PyMuPDF`（表格区域提取与局部页面 PNG 渲染）+ 自研章节感知 BM25 检索。
- **状态存储与恢复**：`SQLite`（`StudyStore`），统一记录每次模型请求、工具执行、决策事件和 Token 消耗，支持限流退避（`HTTP 429`）和断点续跑。

### 2. 单篇论文调查流程

正式运行、盲测预测和对照实验共用 `agent/review.py` 中的 `investigate_edge` 主流程：

1. **绑定与准备**：解析 PDF 页面文本，切分跨页参考文献并匹配目标代表作（若正文未命中或作者年份冲突，自动回查修正绑定）。
2. **按轮组装上下文与选读**：每轮按 Token 预算组装上下文，模型从 9 个动作中选择一步（查目录、全文检索、读段落/表格、查参考文献、看局部图像、切版本、查作者、提交结论、暂缓判断），系统记录模型实际读到的完整内容。
3. **验证与离线发布**：候选结论先由程序核对原文坐标、版本归属和材料可见性，再开启独立上下文由模型复核表述是否超出原文范围，通过后离线发布。撤除任意单条证据时，无需联网即可自动重算受影响的结论和统计数字。

```text
agent/
├── run.py / __main__.py     # CLI 命令入口与四阶段运行编排
├── review.py / runtime.py   # 单条引用调查主循环（核心执行器）与单篇调用封装
├── gateway.py / store.py    # AsyncOpenAI 网关封装、预算控制与 SQLite 账本
├── schemas.py               # Pydantic 数据模型、引用语义结构与导出文件契约
├── sources.py / selection.py# A 部分数据适配、代表作筛选与抽样
├── acquisition.py           # PDF 获取与论文身份核对
├── pdf_norm.py / biblio.py  # PDF 文本规范化、参考文献切分与目标绑定
├── reading.py / retrieval.py# 句段索引、BM25 检索、表格提取与图像渲染
├── context.py               # 每轮上下文组装与已读材料追踪
├── verification.py          # 原文坐标校验、去重与独立上下文语义复核
├── publication.py / audit.py# 离线发布、证据撤回传播与 PDF 切片复验
├── metrics.py / report.py   # 统计汇总与中文 HTML 报告导出
├── blind_eval.py            # 独立盲测集预测与人工标注配对评测
├── experiments.py           # 配对消融、验证器消融与材料遮蔽实验
└── config/ · tests/         # 调查配置（sjtu.json）与离线/联网测试集
```

## 环境配置与运行方式

在仓库根目录执行。运行联网命令前，先在根目录 `.env` 中配置交大网关地址与密钥（`LLM_BASE_URL`、`LLM_API_KEY`）：

```bash
# 安装依赖
.venv/bin/python -m pip install -r agent/requirements.txt

# 1. 启动一次完整调研 / 中断后继续运行
.venv/bin/python -m agent run --config agent/config/sjtu.json --study <STUDY_ID>
.venv/bin/python -m agent resume --study <STUDY_ID>

# 2. 离线回放快照 / 复验 PDF 原文切片 / 单证据撤回测试（均无需联网）
.venv/bin/python -m agent replay --study sjtu_yukai_20261216_f9_final --snapshot snap_20261216T131851Z --offline
.venv/bin/python -m agent audit-snapshot --study sjtu_yukai_20261216_f9_final --snapshot snap_20261216T131851Z
.venv/bin/python -m agent run-retraction --study sjtu_yukai_20261216_f9_final --snapshot snap_20261216T131851Z

# 3. 运行配对消融实验
.venv/bin/python -m agent run-ablation --study sjtu_yukai_20261216_f9_final --snapshot snap_20261216T131851Z --max-cases 3

# 4. 运行测试（A 层 17 项 / B 层离线 133 项 / B 层真实网关 3 项）
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
.venv/bin/python -m unittest discover -s agent/tests -p "test_*.py" -v
.venv/bin/python -m unittest discover -s agent/tests/live -p "test_*.py" -v
```

## C 部分对接建议

B 部分产出了两套用途不同的数据，建议按场景分别选用：

### 1. 前端展示、课程报告与答辩：建议使用正式运行快照

快照目录：`outputs/sjtu_yukai_20261216_f9_final/agent/snap_20261216T131851Z/`

- **核心展示数据（`evidence.json`）**：包含论文信息、引用关系、原文摘录与 PDF 页码坐标（`locator`）、已发布结论（`claims`，同时提供简明分类 `action/sentiment` 与细粒度 `semantics`）以及知名学者署名（`attributions`），可直接用于看板渲染和点击跳回原文。
- **过程与统计（`events.json` / `coverage.json` / `report.html`）**：`events.json` 记录了每篇论文的选读步骤，适合答辩案例展示；`coverage.json` 已汇总好各维度统计数字，前端可直接读取；`report.html` 为系统生成的中文报告。
- **配置与校验（`manifest.json` / `input.json` / `selection.json`）**：加载快照时可先读 `manifest.json` 核对文件哈希，`selection.json` 可用于展示代表作入选理由。

### 2. 人工盲标与准确率评测：建议使用独立盲测集

盲测样本清单位于 `outputs/p2_semantics/blind_material_lock_27.json`（与正式运行样本无交集，含 19 篇可读 PDF 和 8 条无全文记录），推荐按以下流程配合评测：

1. **查看原文与填写标注**：根据清单中 19 条可读样本的 `content_sha256` 在 `data/cache/` 中找到对应 PDF；两位标注同学可分别复制 `outputs/p2_semantics/blind_annotator_1_blank.json` 和 `blind_annotator_2_blank.json` 独立标注（建议保留原空白模板备份）。
2. **汇总仲裁结果**：为保证设盲效果，建议在完成双人标注和分歧仲裁后再查看模型预测文件。仲裁结果可基于 `outputs/p2_semantics/blind_adjudication_blank.json` 填写（如存为 `blind_adjudicated_gold_27.json`，并将 `"human_labels_populated"` 设为 `true`）。
3. **计算评测指标**：B 部分已冻结好对应的预测结果 `outputs/blind_predictions/sjtu_yukai_blind27_locked_20261216/frozen_locked_predictions.json`，运行下面命令即可自动配对并生成 Precision / Recall / F1 与误差分析报告：

```bash
.venv/bin/python -m agent evaluate-locked \
  --predictions outputs/blind_predictions/sjtu_yukai_blind27_locked_20261216/frozen_locked_predictions.json \
  --gold outputs/p2_semantics/blind_adjudicated_gold_27.json \
  --out-file outputs/blind_predictions/sjtu_yukai_blind27_locked_20261216/locked_blind_evaluation_report.json
```
