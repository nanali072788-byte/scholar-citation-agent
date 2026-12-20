<div align="center">
  <h1>CiteAtlas · 学者引用调研与证据审计智能体</h1>
  <p>从目标学者出发，精读后续施引论文全文，将每条学术影响结论回钉至原文页码与字符区间，输出可逐条撤证复验的调研报告与离线交互看板。</p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.9%2B%20%2F%203.12-3776AB?logo=python&logoColor=white" alt="Python">
  </p>
  <p>
    <a href="#一篇论文被引用之后发生了什么">核心案例</a> ·
    <a href="#核心特性">核心特性</a> ·
    <a href="#系统架构">系统架构</a> ·
    <a href="#实测结果与盲测对照">实测与评测</a> ·
    <a href="#快速开始">快速开始</a> ·
    <a href="#交付物与文档导航">交付物与文档</a> ·
    <a href="#团队成员">团队与致谢</a>
  </p>
</div>

---

## 一篇论文被引用之后，发生了什么？

高被引数字本身无法说明后续研究究竟如何使用了一项工作。某篇论文引用了 `F5-TTS` 或 `LGESQL`，它可能是直接采用了核心架构，可能只是复用了评测脚本，也可能只是在相关工作或对比表格里顺带提及。

CiteAtlas 沿着代表作的后续施引文献获取公开全文，在精读正文并核对参考文献条目后，将每条判断绑定到锁定 PDF 版本的具体页码与字符位置，再交由独立复核模型和确定性逻辑规则完成裁决。读者可以从调研报告或交互看板中的任意一条结论，直接追溯到原文句子、书目条目与学者名录来源。

- **正向采用与撤证联动**：在 [上海交大俞凯调研报告](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/report.pdf) 中，施引论文 *CapSpeech* 第 7 页（`E113`）明确采用并扩展了 `F5-TTS` 架构，参考文献条目 `E231` 核验了引文指向，首页署名 `E132` 与官方名录 `E187` 分别支持知名学者身份归因。在看板或离线脚本中单独撤除其中任意一条证据，对应的主张或署名归因都会确定性回退。
- **独立复核抑制误判**：施引论文 *S2SQL* 第 4 页（`E020`）提及 `LGESQL + ELECTRA` 在隐藏测试集上的既往最优成绩。经隐藏初判结果的异构复核模型核查后，系统将其判定为既往榜单性能陈述而非独立正面评价，最终仅归入中性基线对比，避免虚增正向结论。

完整数据见冻结快照中的 [证据索引表](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/evidence_table.csv) 与 [静态 HTML 报告](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/report.html)。

---

## 核心特性

- **多源采集与书目消歧**：联合 OpenAlex、Semantic Scholar、DBLP 与公开预印本/会议库获取代表作及施引文献，通过同姓年份竞争检测与参考文献条目绑定排除误配引文；无法取得公开全文的样本保留在统计分母中，不静默丢弃或私下替换。
- **全文精读与原文坐标回钉**：智能体按需调用全文检索、翻页阅读与视觉区域查看工具阅读 PDF，所有引文摘录回钉至锁定文件的精确字符区间 `[s, e)` 并写入 SHA-256 校验清单，支持断网逐字节复验。
- **异构盲审复核与无模型裁决**：由探索模型（`aispeech-qwen3.8-27b`）与异构独立复核模型（`deepseek-chat`）分离初读与复核职责，复核阶段隐藏初判结论；最终发布交由合取范式（DNF）逻辑规则与跨主张一致性门禁执行，不依赖模型临场打分。
- **学者荣誉核源与开源生态过滤**：仅依据同期或更早的官方名录（如 ACL / ISCA / IEEE Fellow 公开名单）与论文首页署名完成身份归因，且明确区分“作者署名”与“个人背书”；从正文中提取的代码仓库经实时元数据核验，自动区分官方成果、社区衍生与通用框架上游依赖。
- **离线单文件看板与本机工作台**：内置 CiteAtlas 交互审计看板，仅需 Python 标准库即可离线构建并查看，支持原地模拟撤证、敏感度口径切换、本机 PDF 原页高亮以及历史快照对比与新建调研。

---

## 系统架构

<p align="center">
  <img src="docs/assets/fig1_architecture.png" alt="CiteAtlas 系统架构图" width="880">
</p>
<p align="center">
  <sub>CiteAtlas 双层架构：上层大模型负责线索初筛、多轮自主精读与隐藏初判的盲审复核；下层确定性代码负责消歧抽样、原文字符级定位、身份与规则校验以及无模型 DNF 裁决。</sub>
</p>

系统将数据采集、智能体调研、离线评测与可视化审计解耦为独立目录，各模块通过冻结 JSON / CSV 快照与 SHA-256 清单衔接：

| 目录 | 解决的问题 | 关键入口与文档 |
| --- | --- | --- |
| [backend/](backend/) | 如何查询学者候选作品、采集施引元数据，并在存在同名同年份干扰时完成正文引文与参考文献消歧？ | `backend.discover` / `backend.collect` / `backend.audit` · [数据核查记录](docs/audit.md) |
| [agent/](agent/) | 如何在预算与盲测隔离约束下获取公开全文、自主精读、执行异构盲审复核与确定性发布，并导出可离线审计的快照？ | `python -m agent` · [调研智能体文档](agent/README.md) |
| [evaluation/](evaluation/) | 如何在无密钥环境下复算覆盖率、分层敏感度与单证据撤回依赖，并保证样本口径不混淆？ | `evaluation/analyze.py` · [离线评测文档](evaluation/README.md) |
| [frontend/](frontend/) | 如何把冻结快照与对照评测组装为单文件交互看板，支持原地撤证推演、本机 PDF 原页高亮与多轮结果对比？ | `frontend/build.py` / `frontend/serve.py` · [CiteAtlas 看板文档](frontend/README.md) |
| [config/](config/) · [data/shared/](data/shared/) · `outputs/` | 存放目标学者配置、共享样本数据以及按时间戳冻结的调研快照、报告成品与离线实验记录。 | [共享数据说明](docs/shared.md) · [数据接口说明](docs/api.md) |

---

## 实测结果与盲测对照

### 1. 上海交通大学俞凯教授跨方向正式调研

当前冻结快照（`outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z`）围绕俞凯教授跨语音合成、口语对话系统与语义解析三个方向的代表作展开：在 271 篇去重候选施引论文中，按固定随机种子分层初抽 36 篇并动态补查 9 篇，共形成 **45 篇**正式样本（其中研究论文 41 篇、综述 3 篇、专著 1 篇；36 篇取得可读全文并完成书目绑定，9 篇缺公开全文保留在分母中）。

| 代表作（方向） | 去重候选池 | 正式抽样（初抽+补查） | 全文可读并绑定 | 一二档正向施引 | 知名学者正向施引 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **F5-TTS**（语音合成，ACL 2025） | 92 | 15（12+3） | 15 | 8 | 2 |
| **HIS**（口语对话状态跟踪，CSL 2010） | 87 | 15（12+3） | 9 | 0 | 0 |
| **LGESQL**（文本到 SQL 语义解析，ACL 2021） | 92 | 15（12+3） | 12 | 2 | 0 |
| **合计** | **271** | **45（36+9）** | **36** | **10** | **2** |

关键核验与敏感度统计（均由离线脚本从冻结快照复算）：

- **分层正向口径**：按施引论文去重，实质方法采用或资源复用共 **9 篇**（方法采用/扩展 6 篇、资源复用 3 篇），计入独立明确正面评价后的一二档正向并集为 **10 篇**；进一步限定为发表后且未发现作者重合的严格独立子集为 **7 篇**。
- **知名学者参与**：核实 6 位 Fellow 参与 10 篇非自引施引论文（其中 2 篇进入一二档正向，共形成 16 条署名归因）。系统仅记录公开名录与首页署名，不推断合著者个人态度。
- **逐条撤证实验**：正式样本共发布 **56 条主张**、绑定 **233 条原子证据**；离线逐条移除单条证据时，**233 / 233** 全部触发预期主张或署名回撤，不存在游离证据。
- **独立候补探索与开源生态**：独立探索队列（[exploration.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/exploration.json)）另核查 9 篇全文可读文献，发现 2 篇一二档线索并记录 `X001–X028` 共 28 条隔离证据，撤证 9/9 通过，**严格不计入正式统计**；开源生态（[ecosystem.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/ecosystem.json)）从 22 个提取链接中确认 2 项官方仓库与 1 项社区衍生项目，自动剔除 19 项通用上游依赖。

### 2. 27 篇锁定盲测集三组对照评测

为检验多轮精读与原文回钉机制的实际收益，我们在独立锁定、与正式 45 篇完全零重叠的 **27 篇盲测样本**（19 篇公开全文可读，经小组独立标注与裁决形成 **37 条共识主张**）上进行了三组对照实验，使用同一核验模型（`deepseek-chat`，`temperature = 0.0`），冻结聚合指标保存在 [frontend/assets/benchmark.json](frontend/assets/benchmark.json)：

| 对照系统 | 用途 Precision | 用途 Recall | 用途 F1 | 证据对齐 F1 | 原页回放复验 F1 | 正文可定位 | 模型调用数 | Token 消耗 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **完整智能体**（全文工具精读 + 坐标回钉 + 盲审复核） | **0.9000** | **0.7297** | **0.8060** | **0.7463** | **0.7463** | **30 / 30** | 68 | 1,350,500 |
| **BM25 检索 + 大模型**（片段检索后单次判读） | 0.6250 | 0.4054 | 0.4918 | 0.3934 | 0.3606 | 23 / 24 | 19 | 26,153 |
| **单轮大模型**（单轮直接判读，无正文检索） | 0.3684 | 0.1892 | 0.2500 | 0.0000 | 0.0000 | 19 / 19 | 19 | 15,895 |

> [!NOTE]
> **口径与隔离说明**
> 1. 仓库内四套样本——正式抽样（45 篇）、独立候补探索（9 篇）、锁定盲测（27 篇）与共享候选核查（75 篇）——彼此独立统计，不得相加混算。
> 2. 正式抽样包含学者/技术线索层与动态补查，用于高效发现高价值证据，不可将正向篇数直接外推为全量被引的正向比例。
> 3. 三组对照使用同一模型，但阅读范围、工具权限、复核流程与预算不同：单轮大模型不检索施引正文，因而证据对齐与原页回放复验 F1 均为 `0.0000`；完整智能体在显著提升用途与证据 F1 的同时，也带来了更高的 Token 与调用开销。共识标签为组内裁决结果，盲测原始标注稿与逐条预测不随仓库公开。

---

## 快速开始

### 1. 零依赖离线查看报告与看板（推荐）

无需安装第三方依赖，也无需配置模型密钥或联网：

- **直接阅读学术报告**：打开仓库内置的 [PDF 调研报告](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/report.pdf) 或 [静态 HTML 报告](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/report.html)。
- **启动 CiteAtlas 交互看板**：在仓库根目录使用 Python 3.9+ 标准库运行以下两条命令：

```bash
python3 frontend/build.py
python3 frontend/serve.py
```

Windows PowerShell 将 `python3` 替换为 `python` 即可。启动后浏览器打开 `http://127.0.0.1:8765/`（也可直接双击生成的 `outputs/CiteAtlas.html` 离线浏览）：

- **调研总览**（`#formal`）：查看 45 篇正式样本、敏感度口径切换、独立探索入口与开源生态。
- **证据阅读与原地撤证**（`#reader/E113`）：对比 CapSpeech 的正文、参考文献、署名与荣誉证据，点击“模拟撤证”观察主张与归因实时变化。
- **智能体决策过程**（`#agent/W4221161254`）：回溯 S2SQL 的检索、阅读与异构盲审复核全过程。
- **实验评测**（`#lab`）：查看三组盲测对照、逐篇误差分析、233 条正式撤证与 9 篇探索撤证验证。

### 2. 本机 PDF 原页高亮与调研工作台

如需在看板中直接查看 **293 处本机 PDF 原页高亮**，或通过 `/studio` 页面对比多次历史调研与发起新任务，请准备 Python 3.12 环境并安装项目依赖：

```bash
# macOS / Linux（Windows 请将 .venv/bin/python 替换为 .\.venv\Scripts\python.exe）
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r agent/requirements.txt

# 可选：按冻结清单拉取校验通过的公开 PDF 缓存（需 curl）
.venv/bin/python frontend/cache_sources.py --candidates

# 构建带 PDF 原页高亮的看板并启动本地服务
.venv/bin/python frontend/build.py --pages
.venv/bin/python frontend/serve.py
```

默认服务只开放离线浏览与历史快照对比（访问 `http://127.0.0.1:8765/studio`）。如需从工作台发起联网新调研，请先复制 [.env.example](.env.example) 为根目录本机 `.env` 并填写 OpenAI 兼容模型配置（`LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`，可选配置独立复核模型），切勿将 `.env` 提交到版本库，随后显式开启联网模式启动：

```bash
.venv/bin/python frontend/serve.py --allow-live
```

更多参数（如本机答辩对比模式与自定义学者配置）见 [CiteAtlas 看板文档](frontend/README.md)。

### 3. 离线复验与全仓回归测试

以下全部命令均支持严格断网执行，不消耗模型额度：

```bash
# 无密钥复算覆盖率、分层口径与撤证依赖（Python 3.9+ 标准库）
python3 evaluation/analyze.py

# 冻结快照离线回放、逐条撤证复算与报告重渲染（需 Python 3.12 依赖；PDF 打印需本机 Chrome/Edge）
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent replay \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --offline
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent run-retraction \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z \
  --out-file outputs/evaluation/retraction-local.json
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent render-report \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z \
  --out-html outputs/preview/report.html

# 全仓 190 项离线单元测试（evaluation 8 + frontend 23 + agent 125 + backend 34）
python3 -m unittest evaluation.test_analyze -v
python3 -m unittest discover -s frontend -v
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m unittest discover -s agent/tests -t . -v
.venv/bin/python -m unittest discover -s tests -v
```

> Windows PowerShell 设置离线环境变量请先执行 `$env:AGENT_OFFLINE_ONLY = "1"`。若本机已备齐对应版本的 PDF 缓存，还可运行 `python -m agent audit-snapshot --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --strict-current-metrics` 完成逐字节原文切片复验。

---

## 交付物与文档导航

### 正式调研交付物（当前冻结快照）

| 交付文件 | 内容说明 |
| --- | --- |
| [report.pdf](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/report.pdf) · [report.html](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/report.html) | 俞凯教授跨方向学术影响调研正式报告（同源 A4 PDF 与离线 HTML） |
| [精简学术版 PDF](outputs/v5-final/report.pdf) · [HTML](outputs/v5-final/report.html) · [统计核验](outputs/handoff/handoff_stats_sjtu_yukai_v32_showcase_snap_20261220T064442Z.md) | 基于同一冻结快照排版的学术报告与逐项来源统计汇总 |
| [evidence_table.csv](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/evidence_table.csv) · [evidence.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/evidence.json) | 56 条已发布主张、16 条署名归因与 233 条原子证据明细 |
| [impact.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/impact.json) · [coverage.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/coverage.json) | 四档敏感度去重统计、漏斗覆盖率、文献类型与失败原因汇总 |
| [exploration.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/exploration.json) · [ecosystem.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/ecosystem.json) · [acquisition.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/acquisition.json) | 独立候补探索隔离结果、开源仓库归属分类与逐篇全文获取日志 |
| [manifest.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/manifest.json) | 源码指纹、模型用量、提示词哈希与全部文件 SHA-256 校验清单 |

### 模块与专题文档

- **子模块文档**：[调研智能体使用与复现](agent/README.md) · [离线评测与扩样配置](evaluation/README.md) · [CiteAtlas 看板与工作台](frontend/README.md)
- **专题记录**：[书目消歧与数据核查](docs/audit.md) · [共享数据与调用方式](docs/shared.md) · [数据接口规范](docs/api.md) · [协作与开发约定](docs/team.md) · [早期报告与案例说明](docs/report-handoff.md)

<details>
<summary>数据采集服务、最小开发样例与历史冻结快照入口（点击展开）</summary>

#### 1. 独立数据采集命令与本机查询接口

采集工具可独立运行并输出 `outputs/<运行编号>/` 目录；本机 FastAPI 服务只读取本地快照：

```bash
# 安装基础采集依赖并启动本机查询服务（接口文档：http://127.0.0.1:8000/docs）
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 发现候选作品与采集单篇代表作施引元数据/PDF（可选在 .env 中配置 OPENALEX_API_KEY / S2_API_KEY）
.venv/bin/python -m backend.discover --limit 20
.venv/bin/python -m backend.collect --limit 10 --pdf-limit 6
.venv/bin/python -m backend.collect --work W2243491634 --limit 10 --pdf-limit 0

# 对单篇本地合法 PDF 手动核查引文上下文
.venv/bin/python -m backend.extract outputs/<运行编号>/metadata.json P17-1163.pdf W2432549722 "Sun et al., 2016" https://aclanthology.org/P17-1163.pdf
```

#### 2. 最小离线样例与共享数据

- 共享候选数据：[50 条候选作品](data/shared/candidates.json) · [三篇代表作与两组开发样例](data/shared/)
- 最小零依赖样例：[20 条候选作品](examples/candidates.json) · [单条可回查引用样例](examples/input.json) · [早期离线演示](examples/reference/)（`python -m examples.reference.demo`）

#### 3. 历史冻结快照（仅作过程追溯）

- 早期基线快照：[outputs/sjtu_yukai_20261219_final_complete/agent/snap_20261219T025416Z/](outputs/sjtu_yukai_20261219_final_complete/agent/snap_20261219T025416Z/)（45 篇抽样 / 36 篇可读 / 52 条主张 / 234 条证据）

</details>

---

## 团队成员

| 成员 | 负责模块与分工 |
| --- | --- |
| `[农雯心]` | 数据采集与工程基础：学者作品发现、施引文献采集、正文引文与参考文献书目消歧及本机数据接口（`backend/`） |
| `[曾晓谦]` | 调研智能体与证据核验：多源全文获取、多轮精读与原文坐标回钉、异构盲审复核、无模型逻辑裁决与学术报告渲染（`agent/`） |
| `[韩采奕]` | 离线评测与交互审计：覆盖与撤证依赖复算、盲测对照基准整理、CiteAtlas 交互看板与本机调研工作台（`evaluation/`、`frontend/`） |

---

## 致谢

- **开放学术数据源**：感谢 [OpenAlex](https://openalex.org/)、[Semantic Scholar](https://www.semanticscholar.org/)、[arXiv](https://arxiv.org/)、[ACL Anthology](https://aclanthology.org/)、[DBLP](https://dblp.org/)、[Crossref](https://www.crossref.org/)、[ORCID](https://orcid.org/) 以及 [ACL Fellows](https://www.aclweb.org/aclwiki/ACL_Fellows)、[ISCA Fellows](https://isca-speech.org/ISCA-Fellow-Program) 等公开学术名录提供元数据与核源支持。
- **开源工具与字体**：感谢 [PyMuPDF](https://pymupdf.readthedocs.io/) / `pymupdf4llm`、[pypdf](https://pypdf.readthedocs.io/)、[FastAPI](https://fastapi.tiangolo.com/)、[Jinja2](https://jinja.palletsprojects.com/) 等开源项目；看板英文字体 Instrument Sans 随附 [SIL Open Font License](frontend/assets/OFL.txt)。
