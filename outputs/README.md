# CiteAtlas 调研结果

阅读俞凯教授的调研结果，可直接打开 [V5 报告 PDF](v5-final/report.pdf)，或下载仓库后在浏览器中打开 [HTML 报告](v5-final/report.html)。看板的阅读与下载入口使用这两个文件。

## 核查原始记录

[正式运行快照](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/) 保留生成时的原始报告和清单，供离线回放。V5 是同一次调查的阅读版，两个版本共用证据。

| 要核查的问题 | 文件 |
| --- | --- |
| 输入和选文依据 | [调查配置](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/input.json) · [候选与抽样](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/selection.json) |
| 判断对应哪段原文 | [证据表 CSV](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/evidence_table.csv) · [完整证据 JSON](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/evidence.json) |
| 智能体为何补读或停止 | [决策记录](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/events.json) · [全文获取](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/acquisition.json) |
| 哪些论文计入统计 | [覆盖率](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/coverage.json) · [分层结果](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/impact.json) |
| 额外线索 | [独立探索](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/exploration.json) · [开源生态](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/ecosystem.json) |
| 输出是否完整 | [文件清单](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/manifest.json) |

## 复现实验

- [experiments](experiments/) 保存看板与统计脚本读取的正式撤证、候补撤证、工具使用、评价复核和引用归属实验。
- [锁定评测清单](p2_semantics/blind_material_lock_27.json) 记录 27 篇评测文献及版本信息。三组系统的[汇总结果](../frontend/assets/benchmark.json)可离线查看。
- [构建命令](../README.md#快速开始)在本地生成 `CiteAtlas.html`。个人配置、PDF 缓存、预测明细和新建调研不会随仓库发布。
