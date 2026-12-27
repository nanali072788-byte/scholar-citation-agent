<div align="center">
  <p>
    <img src="docs/assets/citeatlas-logo.png" alt="CiteAtlas Logo" width="380">
  </p>
  <p>
    <b>CiteAtlas · 面向原文证据的学者引用调研与核验系统</b>
  </p>
  <p>
    <a href="outputs/v5-final/report.pdf"><img src="https://img.shields.io/badge/📄-示例调研报告-1b365d" alt="示例调研报告"></a>
    <a href="#快速开始"><img src="https://img.shields.io/badge/📦-快速开始-4C78D0" alt="快速开始"></a>
    <img src="https://img.shields.io/badge/-Python%203.9%2B%20%7C%203.12-3776AB?logo=python&logoColor=white&labelColor=555555" alt="Python 3.9+ | 3.12">
    <img src="https://img.shields.io/badge/License-MIT-2ea44f" alt="License: MIT">
  </p>
</div>

---

## 核心特性

- **多源检索与同名消歧**：联合 OpenAlex、Semantic Scholar、arXiv 与 ACL Anthology 获取论文与施引记录，结合 ORCID 公开档案、学者官方主页、机构履历与合作者网络完成同名消歧及跨方向代表作遴选。
- **全文按需阅读与原文定位**：解析施引论文公开 PDF 并绑定文末参考文献条目，支持全文检索、翻页补读与图表区域查看；每条引用摘录均定位到原 PDF 页码与字符区间，并校验文件 SHA-256。
- **双模型交叉复核与学者身份核查**：初读与复核由不同模型分工，复核阶段隐去初判标签与中文小结以减少确认偏见，客观榜单排名统一归入基线对比；对照论文首页署名、公开学会名录与发表时间核实知名学者参与情况。
- **单条证据撤回重算与离线看板**：结论发布与证据依赖由本地规则维护，无需重新调用模型即可逐条验证撤回任意证据后的结论变化，并可打包为单文件离线交互看板，同步整理 GitHub 与 Hugging Face 相关开源项目。

## 系统架构

<p align="center">
  <img src="docs/assets/fig1_architecture.png" alt="CiteAtlas 系统架构图" width="860">
</p>
<p align="center">
  <sub>CiteAtlas 系统架构与引文核查流程。</sub>
</p>

## 快速开始

### 1. 浏览内置示例报告与交互看板

仅需 Python 3.9+ 标准库，无需安装第三方依赖或配置模型密钥：

- 直接阅读示例学术调研报告（俞凯教授）：[PDF 版](outputs/v5-final/report.pdf) · [HTML 版](outputs/v5-final/report.html) · [证据明细 CSV](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/evidence_table.csv)
- 构建并启动本地交互看板：

```bash
python3 frontend/build.py
python3 frontend/serve.py
```

在浏览器打开 `http://127.0.0.1:8765/`（或直接双击生成的 `outputs/CiteAtlas.html`），即可查看代表作筛选、原文高亮溯源、单篇核查轨迹与模拟撤证。

### 2. 运行新学者调研

准备 Python 3.12 环境，复制 [.env.example](.env.example) 为 `.env` 并填写兼容 OpenAI 接口的模型参数（切勿提交 `.env`）：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r agent/requirements.txt
cp .env.example .env
```

可通过命令行核验任意学者身份与研究方向、直接发起调研，或启动带在线工作台的本地服务：

```bash
# 核验学者身份并自动提取研究方向与代表作
.venv/bin/python -m agent verify-scholar --name "俞凯" --affiliation "上海交通大学"

# 运行完整引用调研并生成报告
.venv/bin/python -m agent run --name "俞凯" --affiliation "上海交通大学" --study kai_yu_run

# 或启动带在线调研工作台的本地服务
.venv/bin/python frontend/serve.py --allow-live
```

### 3. 离线复验与单元测试

以下命令均可断网运行，不消耗模型额度：

```bash
# 复算覆盖率、统计口径与撤证依赖
python3 evaluation/analyze.py

# 离线回放示例快照并验证单条证据撤回
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent replay \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z --offline
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent run-retraction \
  --study sjtu_yukai_v32_showcase --snapshot snap_20261220T064442Z \
  --out-file outputs/evaluation/retraction-local.json

# 运行全仓 201 项单元测试
PYTHONPATH=. .venv/bin/python -m unittest discover -s evaluation -v
PYTHONPATH=. .venv/bin/python -m unittest discover -s frontend -v
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m unittest discover -s agent/tests -t . -v
.venv/bin/python -m unittest discover -s tests -v
```

## 评测结果概览

**示例调研（上海交通大学俞凯教授）**：从公开索引 484 条记录中核查被引前 50 篇作品，按语音处理、口语对话系统、自然语言理解三个方向各选被引最高的代表作；在去重后的 271 篇施引文献中分层抽取 45 篇（36 篇取得公开全文，共定位 233 条原文证据）：

| 代表作 | 研究方向 | 被引数 | 去重候选 | 抽样 / 可读全文 | 实质采用或明确好评（非自引） |
| --- | --- | ---: | ---: | ---: | ---: |
| F5-TTS (2025) | 语音处理 | 768 | 92 | 15 / 15 | 7 |
| HIS (2009) | 口语对话系统 | 567 | 87 | 15 / 9 | 0 |
| LGESQL (2021) | 自然语言理解 | 277 | 92 | 15 / 12 | 2 |
| **合计** | — | **1,612** | **271** | **45 / 36** | **9**（含自引共 10 篇） |

**独立测试集对比**：在未参与开发调优的 27 篇施引论文（19 篇公开全文可读，人工双人独立标注并仲裁出 37 条共识记录）上，统一使用 `deepseek-chat`（`temperature = 0.0`）对比三种阅读方式（聚合数据见 [frontend/assets/benchmark.json](frontend/assets/benchmark.json)）：

| 对比方法 | 阅读范围与核验方式 | 用途精确率 | 用途召回率 | 用途 F1 | 用途+证据联合 F1 | 原文连续定位 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **CiteAtlas 完整流程** | 参考文献绑定 + 按需全文阅读 + 独立复核 | **90.00%** | **72.97%** | **80.60%** | **74.63%** | **30 / 30** |
| BM25 片段检索 | Top-5 文本片段（≤ 900 字）单轮判读 | 62.50% | 40.54% | 49.18% | 39.34% | 23 / 24 |
| 首页摘要单轮判读 | 元数据与首页前 1,200 字单轮判读 | 36.84% | 18.92% | 25.00% | 0.00% | 19 / 19 |

完整流程在方法采用、方法扩展与资源复用三类实质引用上均命中且无误报，30 条预测摘录均可在原 PDF 连续字符区间定位；离线逐条撤回全部 233 条正式证据均按依赖关系正常回退。完整数据索引与评测说明见 [outputs/README.md](outputs/README.md) 与 [evaluation/README.md](evaluation/README.md)。

## 目录结构

| 目录 | 说明 | 文档 |
| --- | --- | --- |
| [agent/](agent/) | 学者消歧、多源 PDF 获取、多轮全文阅读、原文定位、交叉复核、撤证计算与报告生成 | [agent/README.md](agent/README.md) |
| [backend/](backend/) | 学者作品发现、施引元数据采集、书目核查与本地查询接口 | [backend/main.py](backend/main.py) |
| [frontend/](frontend/) | 单文件离线审计看板与本地调研工作台 | [frontend/README.md](frontend/README.md) |
| [evaluation/](evaluation/) | 零依赖统计复算、撤证依赖验证与扩样配置 | [evaluation/README.md](evaluation/README.md) |
| [outputs/](outputs/) | 示例调研报告、证据快照与离线实验记录 | [outputs/README.md](outputs/README.md) |

## 团队成员

- **农雯心**：数据采集、作者消歧、书目定位与数据接口（`backend/`），课堂汇报幻灯片
- **曾晓谦**：智能体全文阅读、交叉复核、规则裁决与学术调研报告生成（`agent/`）
- **韩采奕**：交互式可视化看板、离线评测、实验对照与误差分析（`frontend/`、`evaluation/`），课程设计报告

## 致谢

- **开放学术数据源**：感谢 [OpenAlex](https://openalex.org/)、[Semantic Scholar](https://www.semanticscholar.org/)、[arXiv](https://arxiv.org/)、[ACL Anthology](https://aclanthology.org/)、[DBLP](https://dblp.org/)、[Crossref](https://www.crossref.org/)、[ORCID](https://orcid.org/)，以及 [ACL Fellows](https://www.aclweb.org/aclwiki/ACL_Fellows)、[ISCA Fellows](https://isca-speech.org/ISCA-Fellow-Program) 等公开名录提供的元数据支持。
- **开源工具与字体**：感谢 [PyMuPDF](https://pymupdf.readthedocs.io/)（`pymupdf4llm`）、[pypdf](https://pypdf.readthedocs.io/)、[FastAPI](https://fastapi.tiangolo.com/) 与 [Jinja2](https://jinja.palletsprojects.com/)；英文字体 Instrument Sans 遵循 [SIL Open Font License](frontend/assets/OFL.txt)。
