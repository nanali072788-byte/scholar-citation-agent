# CiteAtlas · 俞凯学术引用图谱

## 本地运行

在仓库根目录使用 Python 3.9 或更高版本，不需要安装依赖。

```sh
python3 frontend/build.py
```

生成后双击 [outputs/CiteAtlas.html](../outputs/CiteAtlas.html)，用 Chrome、Edge 或 Safari 打开。默认输出目录由 Git 忽略，组员同步代码后需自行生成。可加 `--out 其他路径.html` 指定文件。数据、样式、脚本和字体均嵌入同一个 HTML 文件，可离线查看。打开外部论文、教师主页或 DOI 需要网络。使用新版共享数据时需重新生成。

## 演示步骤

1. 在调研总览中点击外围节点查看某篇论文的摘录，点击中心附近的彩色代表作进入该作品的文献列表。大图可缩放，放大后可拖动空白区域。切换到时间轴后，点柱子查看该年论文。
2. 在文献库搜索 Qwen2.5-Omni，打开论文，比较第 13 页保留的两处 2024c 和第 7、9 页排除的七处标记。点击页码回查相应 PDF。浏览器的 PDF 插件可能忽略页码，在线论文版本可能变化。
3. 核查记录页汇总按书目规则保留、待核或排除的标记。导出按钮在该页导出含排除记录的文献，在总览和文献库导出所有匹配筛选的记录（不限于当前分页）。CSV 用于统计，JSON 保留原文、页码与排除记录。

## 数据口径与边界

[构建程序](build.py) 仅读取 [共享数据](../data/shared) 中对应 F5-TTS、HIS、LGESQL 的三个 JSON，按 `contexts[].citing_id` 与 `citing[].id` 关联。图谱位置用于排版，颜色对应被引代表作，外围节点大小对应可关联片段数。未定位包括无公开链接、未支持来源、引用关系存疑等。按被引作品统计，当前三份文件的施引论文 ID 没有交叉。

2026-12-18 复核样本有 75 篇候选文献，其中 64 篇定位到 149 处正文。共排除 53 处标记，待核 0 处。书目匹配不能直接判定正向影响、个人背书或方法采用。该实例展示数据层规则，正式 Agent 决策需另取 B 的运行快照。禁止把 B 的分层抽样统计与本页样本合并。详见 [A 的核查说明](../docs/audit.md)。

## 维护

- [template.html](template.html)、[style.css](style.css) 和 [app.js](app.js) 为可编辑源文件。无需修改生成的 HTML。
- 核对当前数据版本用 `python3 -m unittest discover -s frontend -p 'test_*.py'`。更新样本后先人工确认指标，再更新测试基准。
- 英文字体 Instrument Sans 随附 [SIL Open Font License](assets/OFL.txt)，中文用系统字体。三张代表作图案为生成的 SVG 插图，不是论文原版封面。设计参考 [Taste Skill](https://github.com/Leonxlnx/taste-skill) 的工作台布局和交互检查流程。
