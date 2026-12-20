# CiteAtlas · 俞凯学术引用图谱

## 离线查看

在仓库根目录使用 Python 3.9+ 运行，不需要安装前端依赖或配置模型密钥。

```sh
python3 frontend/build.py
python3 frontend/serve.py
```

打开 [调研总览](http://127.0.0.1:8765/) 或直接双击 `outputs/CiteAtlas.html`。服务只监听本机，按 Ctrl+C 退出。拉取更新后重新构建 HTML，再刷新浏览器。原先使用了 `--pages` 或 `--review` 时，重建也要保留相应参数。新增原页图片后，重启服务以更新允许访问的文件列表。基础版可查看原文摘录、引用关系和调查过程。外部论文链接需要网络。

首页三组线分别对应三篇代表作。每条线代表一篇抽样论文，实心端点表示已核实引用，空心端点表示未核实。点击代表作名称打开原文，点击“探索引用”进入图表。页面跟随系统的减少动态效果设置。

“阅读报告”和“导出报告”直接使用 [V3.2 冻结快照](../outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/) 中的正式交付物。构建程序校验快照中的全部核心文件与侧车文件（含 `impact.json`、`exploration.json`、`acquisition.json`、`ecosystem.json`、`report.html`、`report.pdf`），保留原文件。顶部“更多工具”里的“导出数据”按所在页面及筛选条件导出。

## 演示与核验

| 入口 | 交互与数据范围 |
| --- | --- |
| [代表作探索](http://127.0.0.1:8765/outputs/CiteAtlas.html#works) | 对照按研究方向选文与被引量前三两种规则。展示各代表作核实正文、实质使用/复用（9 篇）与一、二档正向（10 篇），点击统计数字可下钻筛选。 |
| [调研总览](http://127.0.0.1:8765/outputs/CiteAtlas.html#formal) | 基于 V3.2 冻结快照（`metrics_v2_unified_tier12`）：45 篇抽样、36 篇核实、56 条主张、233 条证据；实质使用/复用 9 篇、一、二档正向并集 10 篇（严格独立 7 篇）。另设独立探索入口（9 篇，`included_in_metrics=false`，不计入正式统计）。 |
| [学者关系](http://127.0.0.1:8765/outputs/CiteAtlas.html#formal/network) | 6 位 Fellow 参与 10 篇非自引施引论文，其中 2 篇进入一、二档正向。排除自引与论文版本发表后获授的荣誉。点击学者可查署名、版本日期及荣誉来源。 |
| [证据阅读](http://127.0.0.1:8765/outputs/CiteAtlas.html#reader/E113) | 查 CapSpeech 第 7 页 E113，切换 E231 查参考文献、E132 查署名、E187 查荣誉。用“模拟撤证”分别移除正文与荣誉，比较各自影响。 |
| [Agent 过程](http://127.0.0.1:8765/outputs/CiteAtlas.html#agent/W4221161254) | 查看 S2SQL 第 4 页 E020 的既往榜单 SOTA 表述，追踪异构 L4 独立复核将其降为中性对比的完整过程。 |
| [实验评测](http://127.0.0.1:8765/outputs/CiteAtlas.html#lab) | 分别查看原文检索对照、评价归属、撤证检查（含正式 233 条与探索 9 篇撤证）、人工审计及开源线索（2 官方 + 1 社区）。各项实验使用各自的样本。 |

[抽样与候选池](http://127.0.0.1:8765/outputs/CiteAtlas.html#pool) 展示 271 篇候选中的 45 篇正式样本（含 36 初选 + 9 补查，文献类型分布 `research=41 / survey=3 / monograph=1`）和 226 篇未抽取论文。后者有 [41 篇补充材料](http://127.0.0.1:8765/outputs/CiteAtlas.html#pool/preview) 可查 91 段原文，均不计入正式结论。

顶部“更多工具”里的“数据来源与口径”可打开候选图谱、文库和书目核查。它们读取 [共享样本](../data/shared/) 中的 75 篇论文，64 篇定位到 149 处正文，另排除 53 处标记。该样本与正式调查分开统计。详见 [数据核查说明](../docs/audit.md)。

## 交互式核查

在调研总览点击“探索引用”，选择 [Agent 运行流](http://127.0.0.1:8765/outputs/CiteAtlas.html#formal/stream)，可在图内切换 3 篇代表作及 45 篇施引论文。点选流程节点可查看该篇的核查结果。每格是一篇施引论文，虚框表示未获全文。流动方块表示本篇涉及的步骤，虚线表示未触发的分支。动效可以暂停。图中连线表示流程关系，实际操作顺序可在“完整决策”中查看。本机工作台有联网任务时，会单独显示实时进度。

点击“完整决策”或从主导航进入 Agent 过程。先选代表作和施引论文，再点选核对文献、阅读原文或查看判断。可切换同一篇论文中的不同段落，打开对应原页，或查看缺少某条证据会影响哪些结论。全文不可得的样本单独展示获取情况与停止原因。

原始操作记录中的 `#155` 表示整个调查的第 155 次操作，`E020` 表示正式证据表中的一条记录，`X001–X028` 表示独立探索批次的隔离证据。三套编号分别计数。

工作台结果页的施引论文列表按论文和引用用途合并展示。展开同篇说明可查各自的原文，共用材料集中在“论文信息与来源”。浏览历史结果不会调用模型。新建调研确认联网启动后，进度面板展示该次任务的实时记录。

## 调研工作台

从本机看板顶部进入 [调研记录](http://127.0.0.1:8765/studio) 或 [新建调研](http://127.0.0.1:8765/studio#new)。双击 HTML 仍可使用原有离线展示。工作台使用本机服务，执行 Agent 命令需要下方 Python 3.12 环境和 Agent 依赖。

- 记录从 `outputs/<study>/agent/snap_*/` 读取，列出文件校验通过、状态为 `completed` 的完整 Agent 调研。重新进入记录页可发现命令行产生的新结果。至少两次运行时可对比各次覆盖量、采用、复用、评价和署名统计。
- 选择记录可逐篇查阅施引论文、正文摘录、署名证据和决策日志。导出简报生成独立 HTML，点击证据编号查看摘录与来源。统计和陈述沿用该次系统结果，未合并人工审计结论。简报不替代原始报告。
- 离线复验调用 `python -m agent replay --offline` 核对清单与覆盖统计，不产生新研究记录。单篇 PDF 的字符区间核验仍在原图谱的 Agent 页。
- 俞凯预设支持调整年份、引用截止日期、初抽数、补查上限与模型请求上限。初抽按学者线索、贡献线索、随机抽样三层均分，余数依次分配。自定义学者使用 Agent 的最小身份输入，在线生成范围与研究方向，抽样和预算沿用项目配置。离线校验只核对输入格式与约束。

联网运行需按 [Agent 配置](../agent/README.md) 设置 `LLM_BASE_URL`、`LLM_MODEL` 和 `LLM_API_KEY`，可写入仓库根目录的本机 `.env` 或在启动服务的同一终端设置。确认 `AGENT_OFFLINE_ONLY` 未设为 `1`，再用下方命令启动服务。默认模式只开放离线任务。

```sh
.venv/bin/python frontend/serve.py --allow-live
```

启动后在网页确认联网和额度消耗。服务同时执行一个任务，每次创建独立的 `outputs/atlas_*/`，原始快照保持不变。进度来自本次 `study.sqlite3` 已提交的预算、抽样与单篇核查记录，补样后总数可能增加。成功后自动切换到新结果。关闭网页不会取消正在运行的任务，服务进程须保持运行。可用 `--port` 修改端口，默认仅监听 `127.0.0.1:8765`。

## 本地 PDF 原页高亮

使用 Python 3.12 与 [Agent 依赖](../agent/README.md)。已有相符 PDF 缓存时跳过下载步骤。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r agent/requirements.txt
# 可选，联网请求快照和共享样本记录的公开 PDF，需要 curl
.venv/bin/python frontend/cache_sources.py --candidates
.venv/bin/python frontend/build.py --pages
.venv/bin/python frontend/serve.py
```

[缓存脚本](cache_sources.py) 仅接受文件哈希与记录一致的 PDF。去掉 `--candidates` 可仅下载正式样本。正式证据会校验文件、页文本及字符区间，候选文库只做文件匹配。黄色定位在表格和分栏处可能有偏差。离线演示时保留 `outputs/CiteAtlas-pages/`、`data/cache/` 和正式快照的相对路径，勿提交本机缓存。

## 可选功能

- 在 Agent 环境执行 `python -m evaluation.retry_fulltext` 只复查缓存。加 `--download` 只重试正式清单中下载失败且符合项目规则的原链接。日志另存为 `outputs/evaluation/retry-*.json`，重建看板后显示，不改写正式结论。
- 如需核对本地审计稿，可执行 `python frontend/build.py --pages --review "/path/to/review.html"`。脚本读取项目格式的审计稿和锁定 PDF，只嵌入文件、页码、摘录匹配与判断分布的汇总。审计稿留在仓库外，匹配率不作为独立语义准确率。

## 维护

[build.py](build.py) 按 `STYLES` 和 `SCRIPTS` 的顺序将各模块嵌入 [template.html](template.html)。[journal.css](journal.css) 控制首页、导航与滚动动效。[pipeline.js](pipeline.js) 和 [pipeline.css](pipeline.css) 负责运行流。工作台的 `studio.html`、`studio.css` 和 `studio.js` 由本机服务单独提供。修改源文件后重新构建。运行 `python3 -m unittest discover -s frontend` 验证看板，统计与依赖检查见 [离线评测](../evaluation/README.md)。

英文字体 Instrument Sans 随附 [SIL Open Font License](assets/OFL.txt)，中文采用系统字体。代表作图案为 SVG 插图。页面布局与动效参考 [Elicit](https://elicit.com/)，设计工具包括 [Taste Skill](https://github.com/Leonxlnx/taste-skill) 和 UI/UX Pro Max。
