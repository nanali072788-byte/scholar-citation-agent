# CiteAtlas 调研输出与审计索引

阅读俞凯教授学术影响力调研的最终成品，可直接打开 [学术调研报告（PDF）](v5-final/report.pdf) 或在浏览器中打开 [学术调研报告（HTML）](v5-final/report.html)。交互看板的阅读与下载入口均指向这两份最终报告。

## 底层冻结证据快照

[冻结证据快照](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/) 完整保存了单次正式调研的全部结构化证据、过程事件与 SHA-256 校验清单，供离线逐字节回放与单证撤回复验。最终阅读报告基于该冻结快照经写审分离生成，两者严格共用同一套底层证据编号（`[E###]`）。

| 要核查的问题 | 对应文件 |
| --- | --- |
| 调查输入与代表作/施引筛选依据 | [调查配置](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/input.json) · [候选与分层抽样](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/selection.json) |
| 每条主张对应哪段原文与坐标 | [证据表 CSV](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/evidence_table.csv) · [完整证据 JSON](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/evidence.json) |
| 智能体为何补读、复核或停止 | [事件日志](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/events.json) · [全文获取记录](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/acquisition.json) |
| 覆盖率与四档敏感度统计 | [覆盖统计](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/coverage.json) · [敏感度分层](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/impact.json) |
| 统计隔离的候补探索与开源生态 | [独立候补探索](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/exploration.json) · [开源仓库分类](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/ecosystem.json) |
| 完整性与源码/提示词校验 | [SHA-256 清单](sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/manifest.json) |

## 实验记录与离线复验

- [experiments/](experiments/) 保存看板与离线评测脚本读取的正式撤证、候补撤证、自主阅读消融、盲审门禁消融与定向回归记录。
- [锁定盲测清单](p2_semantics/blind_material_lock_27.json) 记录 27 篇独立评测文献与锁定版本信息，三组对照聚合结果保存在 [frontend/assets/benchmark.json](../frontend/assets/benchmark.json)。
- 在根目录执行 [快速开始](../README.md#快速开始) 中的构建命令即可离线生成 `outputs/CiteAtlas.html`；本地密钥、PDF 缓存、盲测明细与新建调研均不纳入版本库。
