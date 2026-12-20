# CiteAtlas 离线评测

当前版本针对 V3.2 冻结展示运行 `sjtu_yukai_v32_showcase` 与快照 `snap_20261220T064442Z`（同时完整保留历史 V1 / V3.1 冻结快照不动）。

## 无密钥复算

在仓库根目录运行以下命令。统计、看板及其测试只需 Python 3.9+ 标准库。

```sh
python3 evaluation/analyze.py
python3 frontend/build.py
python3 -m unittest evaluation.test_analyze
python3 -m unittest discover -s frontend
```

- outputs/evaluation/metrics.json 保存覆盖、主张、时间、署名、实验与待补原件统计。outputs/evaluation/claim_index.csv 逐条关联主张、支持组、正文页码和来源。两者是派生数据，保留原始 evidence_table.csv。
- [离线看板](../frontend/README.md) 的调研结果来自正式样本，候选图谱另读 data/shared。两套样本不能相加。
- 构建会核对 manifest 中可用文件的 SHA-256。若本地缺少 report.html 或 report.pdf，会在 absent 中列出。若二者存在但内容不符则报错。数据文件缺失或哈希不符也会终止。
- [评测脚本](analyze.py) 核对每个主张的同版本正文与参考条目，并独立计算逐条撤证后应撤回的主张、署名和报告条目。支持组内取交集，组间允许替代，限定证据也纳入依赖。纸面可追溯性无法替代对原始 PDF 的切片核验。
- 统计口径严格遵循 `metrics_v2_unified_tier12`：按施引作品去重，**实质方法采用/资源复用**（`adopt` / `extend` / `reuse_resource`）共 9 篇；**一、二档正向施引文并集**（实质使用/复用 ∪ 独立明确正面评价）共 10 篇；其中正式发表后且未发现作者重合的严格独立子集共 7 篇（同步核对 `impact.json` 分层统计）。知名学者参与排除自引，荣誉须同期或更早（10 篇非自引论文，其中 2 篇进入一、二档正向）。署名不表示个人评价。
- V3.2 新增的 `exploration.json`（9 篇独立探索，含 2 篇一、二档发现与 28 条 `X` 编号证据）严格标记 `included_in_metrics=false`，与正式 45 篇统计隔离披露；`acquisition.json` 与 `coverage.json` 中的失败原因及文献类型分布（`research=41 / survey=3 / monograph=1`）单独汇总。
- 工具对照从四个案例重新统计找回、错误、轮数和三个普通样本的检索调用。token 使用量直接读取实验内的账本汇总。独立复核实验按已批准且评价对象为目标作品的明确正面评价计数。定向回归展示两条容易混淆的动作归属。没有重新在线跑模型或计算人工金标得分。

## 原始报告与完整回放

使用 Python 3.12 安装项目和智能体依赖。首次运行前按 [智能体文档](../agent/README.md) 准备环境与词表缓存。原始运行的配置和模型使用记录见 input.json、manifest.json，提示词在 agent/prompts.py。在线新运行请另用研究编号。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r agent/requirements.txt
export AGENT_OFFLINE_ONLY=1
study=sjtu_yukai_v32_showcase
snap=snap_20261220T064442Z
.venv/bin/python -m agent run-retraction --study "$study" --snapshot "$snap" --out-file outputs/evaluation/retraction-local.json
.venv/bin/python -m agent run-retraction --study "$study" --snapshot "$snap" --exploration --out-file outputs/evaluation/exploration-retraction-local.json
```

正式 HTML 与 PDF 使用 [B 层 v2](../docs/report-handoff.md)，随冻结快照提交。PDF 切片复核另需对应版本的论文缓存。材料齐全时执行以下命令。

```sh
.venv/bin/python -m agent replay --study "$study" --snapshot "$snap" --offline
.venv/bin/python -m agent audit-snapshot --study "$study" --snapshot "$snap" --strict-current-metrics
```

## 盲测隔离

评测程序只使用锁定清单核对正式样本 ID 和可读数量，不加载预测或填写标注。盲测材料的可读状态来自清单，不代表本机已有 PDF。候选图谱与盲测有交集，标注前不要让评阅者浏览看板。只分发隔离工作台与对应 PDF，登记已接触情况，完成独立标注和裁决后再由评分者使用冻结预测。后续评分入口见 [B 的运行说明](../agent/README.md)。不要提交密钥、缓存、盲测预测或未定稿标注。

## 扩样配置与原始快照分离

[sjtu_expanded.json](sjtu_expanded.json) 是可选的新运行配置，保留三个方向、盲测隔离、随机种子和失败不替换规则。每篇代表作首轮抽学者线索 6 篇、技术线索 7 篇、随机层 7 篇，补查最多 5 篇。三组共 60 至 75 篇（候选和预算足够时）。全文请求上限从 60 调整到 90，模型请求与 token 上限未提高。重抽结果可能与原样本不同，不能把两轮数量直接相加。

```sh
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent run --config evaluation/sjtu_expanded.json --validate-input-only
```

若进行新调查，按 Agent 文档在本机配置模型，使用独立的研究 ID。此命令会联网并消耗模型额度。当前展示和复核程序仍绑定原始研究。

```sh
.venv/bin/python -m agent run --config evaluation/sjtu_expanded.json --study sjtu_yukai_expanded_20_5
```
