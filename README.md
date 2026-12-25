<div align="center">
  <h1>CiteAtlas · 学者引用调研与证据审计智能体</h1>
  <p>从目标学者出发，精读后续施引论文全文，将每条学术影响结论回钉至锁定 PDF 的页码与字符区间，输出可逐条撤证复验的学术调研报告与离线交互看板。</p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.9%2B%20%2F%203.12-3776AB?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/License-MIT-2ea44f" alt="License: MIT">
    <img src="https://img.shields.io/badge/Offline%20Replay-SHA--256%20Verified-1b365d" alt="Offline Replay Verified">
  </p>
  <p>
    <a href="#项目概览">项目概览</a> ·
    <a href="#系统架构">系统架构</a> ·
    <a href="#实验结果与可靠性验证">实验与验证</a> ·
    <a href="#快速开始">快速开始</a> ·
    <a href="#交付物与目录结构">交付物</a> ·
    <a href="#团队成员与致谢">团队与致谢</a>
  </p>
</div>

---

## 项目概览

单纯的被引次数难以区分泛泛的背景提及、实验基线对比与实质性的方法采用或架构扩展。CiteAtlas 面向学者学术影响力调研任务，将**大模型多轮精读推理**与**确定性程序核验外壳**结合：先通过多源学术数据完成作者消歧与跨方向代表作遴选，再通过分层线索抽样与动态补查定位高价值施引论文，进入全文逐句核查引用语境，经隐藏初判的异构盲审与无模型逻辑规则裁决后，输出结构化证据表、学术调研报告与离线交互看板。

可直接打开本仓库内置的调研成品与审计看板：

- **最终学术调研报告**（俞凯教授案例，含内联 `[E###]` 证据徽章与核心证据速查附录）：[PDF 版](outputs/v5-final/report.pdf) · [HTML 版](outputs/v5-final/report.html)
- **底层冻结证据与审计包**（全部 233 条原子证据、过程事件流与 SHA-256 清单）：[证据索引 CSV](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/evidence_table.csv) · [完整快照目录](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/)
- **交互审计看板**：零第三方依赖，在仓库根目录运行 `python3 frontend/build.py && python3 frontend/serve.py` 即可在浏览器体验原文溯源、运行轨迹回放与单项模拟撤证。

### 两个端到端真实案例

- **实质改造与多维撤证（*CapSpeech* → `F5-TTS`）**：*CapSpeech* 在候选池中按施引被引量仅排第 51 位且技术线索为空，经学者线索层进入精读。系统绑定参考文献 `[8]`（`E231`）后，在第 7 页回钉到精确字符区间（`E113`），确认其移除原有音频提示掩码、改用交叉注意力引入风格条件；再独立核验首页署名（`E132`）、ISCA Fellow 官方名录（`E187`，2016 年）与版本日期（`E171`，2025 年），完成时序一致性确认。单独撤回任意一条证据，对应技术主张或学者归因都会确定性回退。
- **盲审纠偏抑制误判（*S2SQL* → `LGESQL`）**：*S2SQL* 第 4 页（`E020`）称 `LGESQL + ELECTRA` 为 `"SOTA model"` 并列出其历史准确率 `72.0% / 75.1%`。系统隐藏初判标签后交由异构复核模型重新辨认评价对象，并触发确定性排名规则门禁，将其收束为中性基线对比而非主观正面评价，避免虚增正向结论。

---

## 系统架构

<p align="center">
  <img src="docs/assets/fig1_architecture.png" alt="CiteAtlas 系统架构图" width="880">
</p>
<p align="center">
  <sub>CiteAtlas 双层协同架构：上层大模型负责线索初筛、多轮自主精读与隐藏初判的独立盲审；下层确定性代码负责作者消歧与分层抽样、PDF 字符级坐标回钉、荣誉时序核验以及无模型析取范式（DNF）裁决。</sub>
</p>

### 核心设计原则

1. **多源消歧与分层线索抽样**：联合 OpenAlex、Semantic Scholar、DBLP 与公开预印本/会议库完成学者身份确权与跨方向代表作遴选；施引候选经去重与盲测隔离后，按**学者线索层、技术线索层、剩余随机层**分层抽样，再依据中间证据缺口执行一轮动态补查，无法取得全文的论文保留在覆盖率分母中。
2. **自主全文精读与原文坐标回钉**：智能体按需调用全文检索（`search_paper`）、翻页阅读（`read_pages`）与视觉区域核查（`inspect_visual_region`）阅读 PDF；每次提交的原句由程序回钉至规范化页文本（`norm-v2`）的精确字符区间 `[s, e)` 并锁定文件 SHA-256，无法定位时由程序打回重摘。
3. **异构盲审与无模型 DNF 裁决**：主分析模型（`qwen3.8-27b`）与独立复核模型（`deepseek-chat`）分离初读与复核职责，复核阶段隐藏初判标签与中文总结；最终发布由确定性析取范式（DNF）规则与排名/一致性门禁执行，支持断网撤证重算，无需再次调用模型。
4. **独立学者荣誉核源与时序防前推**：学者身份独立于引用语义判定，必须同时满足**论文首页署名、独立权威名录原句、授予年份不晚于施引版本日期**三项条件；论文发表后获授的荣誉严格单列披露、不向前追溯，且明确区分“共同署名”与“个人背书”。
5. **写审分离的学术报告渲染与离线看板**：最终报告基于冻结快照由写审分离流水线生成（`deepseek-chat` 撰写、`qwen3.8-27b` 逐节审计），每条判断绑定合法 `[E###]` 编号；离线单文件看板与本机工作台支持交互式证据核查、原地模拟撤证与开源生态去噪分析。

---

## 实验结果与可靠性验证

### 1. 跨方向正式调研与筛选机制成效（俞凯教授案例）

以公开索引 484 条记录为起点，核查被引量前 50 篇并经任职时间窗与高频合作者消歧确认 47 篇（暂存待核 3 篇）。按官方主页的三个研究方向各选被引最高的一篇代表作，相较“直接取全局被引前三”（累计被引 1,712，仅覆盖 2 个方向），累计被引仅下降 5.8%（1,612），实现了全部 3 个方向的完整覆盖。

围绕 3 篇代表作从去重后的 **271 篇**候选施引文献中初抽 36 篇、动态补查 9 篇，共形成 **45 篇**正式样本（研究论文 41 篇、综述 3 篇、专著 1 篇；36 篇取得全文并绑定书目，9 篇缺公开全文保留在分母中）：

| 代表作（研究方向，年份） | 同源被引 | 去重候选 | 正式抽样（初抽+补查） | 全文可读 | 正向纳入（排除自引） | 知名学者正向（非自引） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **F5-TTS**（语音处理，2025） | 768 | 92 | 15（12+3） | 15 | 8（7） | 2 |
| **HIS**（口语对话系统，2009） | 567 | 87 | 15（12+3） | 9 | 0（0） | 0 |
| **LGESQL**（自然语言理解，2021） | 277 | 92 | 15（12+3） | 12 | 2（2） | 0 |
| **合计** | **1,612** | **271** | **45（36+9）** | **36** | **10（9）** | **2** |

<sub>注：“正向纳入”指存在方法采用/扩展（6 篇）、资源复用（3 篇）或明确正面评价（3 篇）的去重施引论文并集（9 + 3 − 2 = 10 篇）；HIS 在 OpenAlex 索引中在线发表年份为 2009，期刊正式卷期为 *Computer Speech & Language* 2010。</sub>

#### 筛选分层产出与多口径稳健性

| 抽样途径 | 抽样篇数 | 可读全文 | 正向纳入 | 未见署名重合正向 | 筛选价值观察 |
| --- | ---: | ---: | ---: | ---: | --- |
| 学者线索层 | 10 | 9 | 2 | 2 | 发现全部 2 篇当期 Fellow 非自引正向（*CapSpeech* #51、*SpeechLLM-as-Judges* #38），二者技术线索均为空 |
| 技术线索层 | 12 | 9 | **6** | **6** | 可读全文正向命中率达 **66.7%**（6/9），集中捕获方法改造与资源复用 |
| 剩余随机层 | 14 | 11 | 0 | 0 | 保留弱信号论文的探索机会，降低定向选择偏差 |
| 动态补查 | 9 | 7 | 2 | 1 | 从高价值双线索队列捞回施引被引排第 89 位的 *JoyVoice*（采用 DiT 架构） |
| **合计** | **45** | **36** | **10** | **9** | **全部 10 篇正向论文在各自 92 篇候选池中施引被引均位于第 16–89 位（无一篇在纯被引 Top-15 内）** |

- **四档口径敏感度**：全体抽样正向 **10 篇** → 排除团队自引 **9 篇** → 未见作者重合 **9 篇** → 未见作者重合且严格晚于代表作正式发表 **7 篇**。
- **统计隔离的独立候补探索与开源生态**：正式样本之外，系统按“公开全文优先 → 原始研究优先 → 方法信号 → 年份缺口”独立探索 9 篇候补论文（9/9 可读绑定，发现 2 篇额外正向线索并记录 28 条隔离证据 `X001–X028`，撤证 9/9 通过），严格不混入正式统计；另从 22 个开源链接中核实 2 项官方仓库与 1 项社区衍生项目（`frontierlabs/F5R`），自动剔除 19 项通用框架上游依赖。

### 2. 27 篇锁定盲测集评测（零泄漏共识验证）

在独立锁定、与正式样本零重叠的 **27 篇盲测论文**（19 篇公开全文可读，人工双人独立标注并仲裁形成 **37 条共识主张**）上，统一使用 `deepseek-chat`（`temperature = 0.0`）评测完整智能体，并列出传统单轮与静态检索配置作为参考下界（聚合指标见 [frontend/assets/benchmark.json](frontend/assets/benchmark.json)）：

| 系统配置 | 阅读条件与机制 | 仅用途 P | 仅用途 R | 仅用途 F1 | 联合精确率 | 联合召回率 | 用途与证据 F1 | 连续原文复验 F1 | 原文可定位 | 请求 / Token |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **完整智能体（D）** | 书目绑定 + 多轮全文工具 + 坐标回钉 + 独立复核 | **90.00%** | **72.97%** | **80.60%** | **83.33%** | **67.57%** | **74.63%** | **74.63%** | **30 / 30** | 68 / 1,350,500 |
| **BM25 固定检索（E2）** | BM25 前 5 片段（每段 ≤ 900 字符），单轮判读 | 62.50% | 40.54% | 49.18% | 50.00% | 32.43% | 39.34% | 36.06% | 23 / 24 | 19 / 26,153 |
| **单轮首页直判（E1）** | 元数据与首页开头（≤ 1,200 字符），单轮判读 | 36.84% | 18.92% | 25.00% | 0.00% | 0.00% | 0.00% | 0.00% | 19 / 19 | 19 / 15,895 |

- **高价值用途零漏检 & 严格拒答**：完整智能体在用途判定上达到 **90.00% 精确率**；在实质使用三类（`方法采用`、`方法扩展`、`资源复用`，共 3 条个案）上实现 **3/3 全部命中、0 误报**（BM25 漏掉了全部方法采用与扩展）；全部 10 条漏报均位于背景介绍（5）、基线对比（3）与一般提及（2），其中包括因 PDF 缺少参考文献表而主动停止判读的 *DIN-SQL*。
- **连续原文回放无衰减**：完整智能体 **30 / 30** 条预测均可在锁定 PDF 连续字符区间精确复验（连续原文复验 F1 保持 **74.63%**）；固定检索 `E2` 存在以省略号拼接非连续片段的现象（复验 F1 由 `39.34%` 降至 `36.06%`）；仅读首页的 `E1` 与正文证据对齐率为 `0.00%`。
- **下界对照定位与成本权衡**：`E1` 与 `E2` 仅用于刻画传统首页单轮与静态片段检索的下界表现，三组配置同时改变了上下文范围、工具权限与核验流程；完整智能体在将用途与证据联合 F1 提升至 `74.63%` 的同时带来更高的 Token 消耗。代码层亦内置等预算静态窗口与去复核控制组消融协议（见 [agent/experiments.py](agent/experiments.py)）。

### 3. 全量确定性撤证审计与独立盲审防误判

- **全量无模型析取范式（DNF）单项撤证**：离线撤证程序在不调用任何大模型的前提下，逐条移除冻结快照中的单条原子证据并重新计算结论依赖（[正式样本撤证日志](outputs/experiments/retraction_sjtu_yukai_v32_showcase_snap_20261220T064442Z.json) · [独立探索撤证日志](outputs/experiments/exploration_retraction_sjtu_yukai_v32_showcase_snap_20261220T064442Z.json)）：正式样本 **233 / 233** 条原子证据与独立候补探索 **9 / 9** 篇记录均触发预期回撤，无游离证据。
- **正式调研中的去偏盲审纠偏**：在 45 篇正式调研全流程中，系统对全部 **16 条**高风险关键主张触发了隐藏初判标签的异构盲审与排名规则门禁，共校正 **6 条**（典型如将 *S2SQL* 对 `LGESQL` 历史榜单准确率的描述由正面评价降级为中性对比），有效抑制夸大正向影响。

以 *CapSpeech* 为例的单证据撤回依赖验证：

| 移除的单项证据 | 全局剩余主张数 | 全局剩余署名归因数 | 对 *CapSpeech* 结论的影响 |
| --- | ---: | ---: | --- |
| 无（完整冻结快照） | 56 | 16 | 保留架构扩展判断与当期 Fellow 参与归因 |
| 移除改造原文 `[E113]` | 55 | 16 | 撤销架构扩展主张，仍保留学者署名归因 |
| 移除首页署名 `[E132]` 或荣誉名录 `[E187]` | 56 | 15 | 撤销当期 Fellow 参与归因，仍保留架构扩展主张 |
| 移除施引版本日期 `[E171]` | 55 | 15 | 两项判断均失去时序依据，同步撤销 |

> [!NOTE]
> **统计口径与边界说明**
> 1. 本仓库中的四套样本——正式抽样（45 篇）、独立候补探索（9 篇）、锁定盲测（27 篇）与共享候选核查（75 篇）——彼此独立建档与统计，不得跨口径相加。
> 2. 正式抽样包含学者与技术线索层，旨在有限预算下高效发现高价值证据，不可将正向纳入篇数直接外推为全量被引的正向比例；筛选分层产出统计为本轮运行的事后描述分析，不等同于同预算随机对照消融。
> 3. 开发阶段的局部诊断对照（如截断页自主检索与冻结高风险回归记录）归档于 [outputs/experiments/](outputs/experiments/)，详见 [输出结果索引](outputs/README.md)。

---

## 快速开始

### 1. 零依赖离线浏览报告与看板（推荐）

只需 Python 3.9+ 标准库，无需安装依赖、配置密钥或联网：

- **直接阅读调研报告**：打开 [学术调研报告（PDF）](outputs/v5-final/report.pdf) 或 [学术调研报告（HTML）](outputs/v5-final/report.html)。
- **启动 CiteAtlas 交互看板**：

```bash
python3 frontend/build.py
python3 frontend/serve.py
```

Windows PowerShell 将 `python3` 替换为 `python`。打开 `http://127.0.0.1:8765/`（或直接双击生成的 `outputs/CiteAtlas.html`）即可浏览：
- **俞凯案例演示（`#formal`）**：查看代表作筛选、Agent 调研流回放、四档敏感度切换、独立候补探索与开源生态；
- **证据阅读器与模拟撤证（`#reader/E113`）**：对照 *CapSpeech* 原文、参考文献、署名与荣誉证据，原地模拟撤证；
- **单篇决策轨迹（`#agent/W4221161254`）**：追踪 *S2SQL* 从多轮阅读到异构盲审降级的完整事件链；
- **实验与基准评测（`#lab`）**：查看三组盲测对照、逐篇误差分析、模块消融与撤证审计。

### 2. 安装完整依赖（本机 PDF 原页高亮与新学者调研）

如需在看板中查看**本机 PDF 原页高亮**、运行冻结快照字节级审计，或通过工作台发起联网新调研，请准备 Python 3.12 环境：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r agent/requirements.txt

# 可选：按冻结清单拉取校验通过的公开 PDF 缓存（需 curl）
.venv/bin/python frontend/cache_sources.py --candidates

# 构建带 PDF 原页高亮的交互看板并启动本地服务
.venv/bin/python frontend/build.py --pages
.venv/bin/python frontend/serve.py
```

默认服务仅开放离线浏览与历史快照对比（`/studio`）。如需联网运行新调研，请先复制 [.env.example](.env.example) 为根目录本机 `.env` 并填写 OpenAI 兼容模型配置（切勿提交 `.env`），再以联网模式启动：

```bash
.venv/bin/python frontend/serve.py --allow-live

# 或通过命令行对任意学者执行三源身份消歧与自适应方向核验（无需手写配置；跨学科通用）
.venv/bin/python -m agent verify-scholar --name "俞凯" --affiliation "上海交通大学"
```

> 仓库内置的 `agent/config/sjtu.json` 为锁定 `outputs/` 正式报告与双人盲测基准的**冻结研究契约**；新发起任意学者调研时，系统在运行期自动联合 OpenAlex、ORCID 公开记录与官方主页完成身份确权与 2–5 个研究方向的自适应编译。

### 3. 断网离线复验与全仓单元测试

以下命令均支持完全断网运行，不消耗模型额度：

```bash
# 无密钥复算覆盖率、分层敏感度与撤证依赖（Python 3.9+ 标准库）
python3 evaluation/analyze.py

# 冻结快照离线回放、逐条撤证复算与报告重渲染（需 Python 3.12 依赖）
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent replay \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --offline
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent run-retraction \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z \
  --out-file outputs/evaluation/retraction-local.json

# 全仓 201 项离线单元测试（evaluation 11 + frontend 23 + agent 133 + backend 34）
.venv/bin/python -m unittest discover -s evaluation -v
.venv/bin/python -m unittest discover -s frontend -v
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m unittest discover -s agent/tests -t . -v
.venv/bin/python -m unittest discover -s tests -v
```

> Windows PowerShell 离线变量写法为 `$env:AGENT_OFFLINE_ONLY = "1"`。若本机已缓存对应版本的 PDF，还可运行 `python -m agent audit-snapshot --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --strict-current-metrics` 逐字节核验全部原文字符区间。

---

## 交付物与目录结构

### 调研成品与审计数据

| 类别 | 文件入口 | 说明 |
| --- | --- | --- |
| **最终调研报告** | [report.pdf](outputs/v5-final/report.pdf) · [report.html](outputs/v5-final/report.html) | 面向读者的最终学术报告（与看板阅读入口及课程报告附录一致），附可点击 `[E###]` 徽章与核心证据速查附录 |
| **结构化证据表** | [evidence_table.csv](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/evidence_table.csv) · [evidence.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/evidence.json) | 56 条已发布主张、16 条署名归因与 233 条原子证据明细（含页码、字符区间与文件哈希） |
| **抽样与覆盖统计** | [selection.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/selection.json) · [coverage.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/coverage.json) · [impact.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/impact.json) | 代表作消歧依据、271 篇候选池分层抽样计划、全文覆盖率与四档敏感度统计 |
| **过程轨迹与隔离拓展** | [events.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/events.json) · [exploration.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/exploration.json) · [ecosystem.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/ecosystem.json) | 156 条智能体执行事件、9 篇独立候补探索记录与开源仓库去噪分类 |
| **离线审计与实验记录** | [manifest.json](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/manifest.json) · [experiments/](outputs/experiments/) · [benchmark.json](frontend/assets/benchmark.json) | 源码/提示词/文件 SHA-256 清单、撤证日志、模块消融记录与 27 篇锁定盲测聚合指标 |

### 工程目录导航

| 目录 | 职责说明 | 详细文档 |
| --- | --- | --- |
| [agent/](agent/) | 核心调研智能体：代表作筛选、多源 PDF 获取、多轮工具精读、原文回钉、异构盲审、荣誉核源、DNF 裁决与学术报告生成 | [调研智能体文档](agent/README.md) |
| [backend/](backend/) | 数据采集与书目核查：学者作品发现、施引元数据采集、正文引文与参考文献消歧及本机查询服务 | [书目核查](backend/audit.py) · [接口入口](backend/main.py) |
| [evaluation/](evaluation/) | 零依赖离线评测：覆盖率、四档敏感度与单条撤证依赖复算，以及扩样参考配置 | [离线评测文档](evaluation/README.md) |
| [frontend/](frontend/) | CiteAtlas 离线单文件看板与本机调研工作台：运行流回放、原文高亮、模拟撤证与实验误差分析 | [交互看板文档](frontend/README.md) |
| [outputs/](outputs/) · [config/](config/) · [data/shared/](data/shared/) | 最终报告、冻结证据快照、实验记录、目标学者配置与共享样本数据 | [输出结果索引](outputs/README.md) |

<details>
<summary>更多开发入口：独立采集服务、最小零依赖样例与快照原生报告（点击展开）</summary>

- **独立采集与本机查询接口**：
  ```bash
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
  .venv/bin/python -m backend.discover --limit 20
  .venv/bin/python -m backend.collect --limit 10 --pdf-limit 6
  ```
- **最小离线样例与共享数据**：[共享候选作品](data/shared/candidates.json) · [最小单条样例](examples/input.json) · [零依赖演示入口](examples/reference/)（`python -m examples.reference.demo`）。
- **冻结快照附带原生报告**（仅用于离线回放对照）：[快照原生 HTML](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/report.html) · [快照原生 PDF](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/report.pdf)。

</details>

---

## 团队成员与致谢

| 成员 | 分工模块 |
| --- | --- |
| 农雯心 | 数据采集、作者消歧、书目定位与数据接口（`backend/`），课堂汇报幻灯片 |
| 曾晓谦 | 智能体全文精读、异构盲审复核、规则裁决与学术调研报告生成（`agent/`） |
| 韩采奕 | 交互式可视化审计看板、离线评测、实验对照与误差分析（`frontend/`、`evaluation/`），课程设计报告 |

### 致谢

- **开放学术数据源**：[OpenAlex](https://openalex.org/)、[Semantic Scholar](https://www.semanticscholar.org/)、[arXiv](https://arxiv.org/)、[ACL Anthology](https://aclanthology.org/)、[DBLP](https://dblp.org/)、[Crossref](https://www.crossref.org/)、[ORCID](https://orcid.org/)，以及 [ACL Fellows](https://www.aclweb.org/aclwiki/ACL_Fellows)、[ISCA Fellows](https://isca-speech.org/ISCA-Fellow-Program) 等公开官方名录。
- **开源软件与字体**：[PyMuPDF](https://pymupdf.readthedocs.io/) / `pymupdf4llm`、[pypdf](https://pypdf.readthedocs.io/)、[FastAPI](https://fastapi.tiangolo.com/)、[Jinja2](https://jinja.palletsprojects.com/)；英文字体 Instrument Sans 遵循 [SIL Open Font License](frontend/assets/OFL.txt)。
