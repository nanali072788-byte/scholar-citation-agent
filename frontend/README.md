# CiteAtlas 交互式审计看板与工作台（`frontend/`）

## 离线快速启动

在仓库根目录使用 Python 3.9+ 标准库运行，无需前端构建工具、第三方依赖或模型密钥：

```bash
python3 frontend/build.py
python3 frontend/serve.py
```

打开 [调研总览](http://127.0.0.1:8765/) 或直接双击生成的 `outputs/CiteAtlas.html` 即可离线浏览。本地服务仅监听 `127.0.0.1`，按 `Ctrl+C` 退出。

看板中的报告阅读与导出默认链接至最终学术报告（[HTML](../outputs/v5-final/report.html) / [PDF](../outputs/v5-final/report.pdf)），底层证据、事件流与撤证依赖均严格读取自 [冻结证据快照](../outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/) 并在构建时执行 SHA-256 校验。

## 主要功能视图

| 入口 | 交互与数据范围 |
| --- | --- |
| [调研工作台](http://127.0.0.1:8765/outputs/CiteAtlas.html#workspace) | 发起自定义或预设学者调研、浏览历史运行记录并支持跨次结果对比。 |
| [俞凯案例演示](http://127.0.0.1:8765/outputs/CiteAtlas.html#formal) | 45 篇正式抽样、36 篇全文核实、56 条主张、233 条原子证据；正向纳入 10 篇（实质使用/复用 9 篇、排除自引 9 篇、严格独立 7 篇），另设 9 篇统计隔离的独立候补探索入口。 |
| [代表作探索](http://127.0.0.1:8765/outputs/CiteAtlas.html#works) | 对照“按研究方向选文”与“全局被引前三”两种选文规则，支持点击各指标下钻筛选。 |
| [抽样与候选池](http://127.0.0.1:8765/outputs/CiteAtlas.html#pool) | 展示 271 篇候选池、45 篇正式抽样（36 初抽 + 9 补查，研究 41 / 综述 3 / 专著 1）与未抽取候补文献。 |
| [学者关系](http://127.0.0.1:8765/outputs/CiteAtlas.html#formal/network) | 展示 6 位 Fellow 参与的 10 篇非自引施引论文（其中 2 篇进入正向纳入），排除自引与后获荣誉，支持溯源署名、版本日期及官方名录。 |
| [证据阅读器](http://127.0.0.1:8765/outputs/CiteAtlas.html#reader/E113) | 查看 *CapSpeech* 第 7 页 `E113`、参考文献 `E231`、署名 `E132` 与荣誉 `E187`，支持原地点击“模拟撤证”实时观察依赖变化。 |
| [单篇核查过程](http://127.0.0.1:8765/outputs/CiteAtlas.html#agent/W4221161254) | 追踪 *S2SQL* 第 4 页 `E020` 经异构盲审与排名规则门禁降为中性对比的完整步骤日志。 |
| [实验与基准评测](http://127.0.0.1:8765/outputs/CiteAtlas.html#lab) | 汇总 27 篇锁定盲测三组对照、逐篇误差分析（如 `#lab/errors/20` *DIN-SQL* 漏报）、233 条正式与 9 篇探索撤证审计、以及自主检索与盲审模块实验。 |
| [开源生态](http://127.0.0.1:8765/outputs/CiteAtlas.html#formal/ecosystem) | 展示自动筛选出的 2 个官方项目与 1 个社区衍生项目（自动排除 19 项通用上游依赖）。 |

> 顶部工具菜单中的历史共享样本入口（75 篇候选图谱、文库与书目核查，读取自 `data/shared/`）与正式调研样本严格分开统计。

## 本机 PDF 原页高亮与联网工作台

如需在看板中直接渲染经哈希校验的**本机 PDF 原页高亮**，或在 `/studio` 工作台发起联网新调研，请准备 Python 3.12 环境与智能体依赖：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r agent/requirements.txt

# 可选：按冻结清单拉取校验通过的公开 PDF 缓存（需 curl）
.venv/bin/python frontend/cache_sources.py --candidates

# 构建带 PDF 原页高亮的看板并启动本地离线服务
.venv/bin/python frontend/build.py --pages
.venv/bin/python frontend/serve.py
```

如需开启联网调研（在仓库根目录 `.env` 配置好模型参数并确保未设置 `AGENT_OFFLINE_ONLY=1`）：

```bash
.venv/bin/python frontend/serve.py --allow-live
```

- 每次联网任务输出至独立的 `outputs/atlas_*/`，不会改动已有冻结快照；
- 支持通过 `frontend/build.py --pages --review <审计稿路径> --comparison <本地对照目录>` 在本机加载离线盲测明细用于内部复核（明细文件与原始 PDF 缓存不纳入版本库）；
- 执行 `python -m evaluation.retry_fulltext` 可离线复查缓存，附加 `--download` 仅针对下载失败记录重试合法原链接，日志单独保存、不改写正式结论。

## 构建与测试

[build.py](build.py) 按 `STYLES` 与 `SCRIPTS` 顺序将前端源码打包为单文件 [template.html](template.html)（`studio.html` / `studio.js` / `studio.css` 由本机服务单独提供）。修改前端文件后重新构建并运行单元测试：

```bash
python3 frontend/build.py
python3 -m unittest discover -s frontend -v
```

英文字体 Instrument Sans 随附 [SIL Open Font License](assets/OFL.txt)，中文采用系统字体。
