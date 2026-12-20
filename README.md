# 著名学者引用智能体 · 上海交大俞凯

[12 月 17 日复核、复现命令与答辩案例](docs/audit.md)

[分工与并行开发](docs/team.md) · [数据接口](docs/api.md) · [首批运行与误判记录](docs/first-run.md)

## V3.2 正式调研成果

[中文调研报告 PDF](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/report.pdf) · [静态 HTML](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/report.html) · [证据与运行记录](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/) · [案例与撤证说明](docs/report-handoff.md) · [B 层复现说明](agent/README.md)

本次运行围绕三篇代表作抽样 45 篇施引文献，取得 36 篇可读全文。报告汇总 56 条已发布主张、16 条学者署名归因和 233 条原子证据。按论文去重，9 篇涉及方法采用、扩展或资源复用，合并明确正面评价后共纳入 10 篇。独立探索的 9 篇与锁定评测的 27 篇分别统计。报告由冻结快照离线生成，打开成品无需模型密钥。下文保留采集服务与开发样例说明。

[交接统计](outputs/handoff/handoff_stats_sjtu_yukai_v32_showcase_snap_20261220T064442Z.md) · [原始证据表](outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/evidence_table.csv) · [另行生成的 V5 学术报告](outputs/v5-final/report.pdf)

## 打开交互看板

在仓库根目录使用 Python 3.9 或更高版本运行以下命令。基础版读取随仓库提供的正式快照和共享样本，无需模型密钥、额外依赖或联网。

```sh
python3 frontend/build.py
python3 frontend/serve.py
```

打开 [CiteAtlas 调研总览](http://127.0.0.1:8765/)，点击“探索引用”查看分布。选择 [Agent 运行流](http://127.0.0.1:8765/outputs/CiteAtlas.html#formal/stream)，切换论文或点击流程节点，可核对当次调查的证据与决策。以 CapSpeech 为例，点击 [E113](http://127.0.0.1:8765/outputs/CiteAtlas.html#reader/E113) 可读第 7 页的原文摘录。

- **离线展示**可直接双击生成的 `outputs/CiteAtlas.html`。拉取前端更新后请重新运行构建命令。PDF 原页高亮需另备版本匹配的缓存，详见[看板构建与演示](frontend/README.md)。
- **调研工作台**通过[本机服务](http://127.0.0.1:8765/studio)查看运行记录。默认关闭联网调研，启动新任务前请按[工作台说明](frontend/README.md#调研工作台)配置模型和启动参数。
- **离线评测**可运行 `python3 evaluation/analyze.py` 复算覆盖统计与证据依赖，详见[评测说明](evaluation/README.md)。

## 直接取样例

**第二版联调入口** · [共享数据和 Python 调用方法](docs/shared.md) · [50 条候选作品](data/shared/candidates.json) · [三篇正式代表作与两组开发样例引用数据](data/shared/)

以下旧样例仍可用于最小复现。

无需安装依赖即可打开 [20 条候选作品](examples/candidates.json) 与 [一条可回查的引用样例](examples/input.json)。按 `contexts[].citing_id` 查找 `citing[].id`，用论文的 `checked_url` 和片段的 `page` 回到 PDF。

| 目录 | 用途 |
| --- | --- |
| [backend/](backend/) | A 的采集命令、PDF 工具、数据校验与本机查询接口 |
| [agent/](agent/) | B 的调查、证据核验、报告渲染与离线复验 |
| [frontend/](frontend/) 和 [evaluation/](evaluation/) | C 的交互看板、原文定位、抽样统计和离线评测 |
| [config/](config/) · [examples/](examples/) · [docs/](docs/) | 研究对象、共享样例和交接说明 |
| data/cache/ · outputs/ | 本机缓存和按 UTC 编号保存的快照，正式交付文件单独跟踪 |

## 运行 A 的服务

以下示例在仓库根目录用 PowerShell 和 Python 3.12 执行。已配置环境时跳过前两行。安装失败时可在 pip 命令后加 `--index-url https://pypi.org/simple`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

服务启动后打开 [接口文档](http://127.0.0.1:8000/docs) 或 [样例 JSON](http://127.0.0.1:8000/api/v1/runs/example/bundle)。服务只读取本地快照。在线采集命令独立运行，不要求启动服务。

## 从作品列表到引用正文

可先用匿名请求。若有 [OpenAlex 密钥](https://help.openalex.org/api/authentication/)，在本地复制 .env.example 为 .env 并填写 OPENALEX_API_KEY。增加 --s2 参数时使用 S2_API_KEY 交叉核对。不要把密钥放进组内共享文件。

```powershell
# 查询候选作者名下的作品，生成 candidates.json
.\.venv\Scripts\python.exe -m backend.discover --limit 20

# 重现首批案例。默认 DOI 来自 config/scholar.json
.\.venv\Scripts\python.exe -m backend.collect --limit 10 --pdf-limit 6

# 按小组给定的作品 ID 采集。下面用同一篇论文演示只抓元数据
.\.venv\Scripts\python.exe -m backend.collect --work W2243491634 --limit 10 --pdf-limit 0
```

每次运行会打印独立的 `outputs/<运行编号>/` 路径。采集后先看 coverage.json 和 trace.jsonl，再用 bundle.json 交接。命令允许指定 `--marker "Sun et al., 2016a"` 进行字面匹配，手动模式不会自动判断同年后缀。

当自动来源不支持、需手动获取合法可读 PDF 时，也可以对单篇文件核查。将路径换成自己的运行目录和本地 PDF，确保该 ID 在 metadata.json 中。此命令将结果写到同目录的 W2432549722.json。

```powershell
.\.venv\Scripts\python.exe -m backend.extract outputs/<运行编号>/metadata.json P17-1163.pdf W2432549722 "Sun et al., 2016" https://aclanthology.org/P17-1163.pdf
```

旧版 pipeline 入口已迁移。原始 runs/ 仍保留在本地。早期离线演示移至 [examples/reference/](examples/reference/)，可执行 `python -m examples.reference.demo` 复查。正式开发以本页和分工指南为准。
