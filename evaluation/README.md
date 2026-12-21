# CiteAtlas 离线评测与复算（`evaluation/`）

本模块针对冻结展示快照 `sjtu_yukai_v32_showcase / snap_20261220T064442Z`，提供零密钥、零第三方依赖的统计复算与撤证依赖验证。

## 零依赖复算

在仓库根目录使用 Python 3.9+ 标准库即可执行：

```bash
python3 evaluation/analyze.py
python3 frontend/build.py
python3 -m unittest evaluation.test_analyze
python3 -m unittest discover -s frontend
```

- `outputs/evaluation/metrics.json` 保存覆盖率、主张分布、时序、署名、实验与待补原件统计；`outputs/evaluation/claim_index.csv` 逐条关联主张、支持证据组、页码与来源。二者为派生审计数据，不改动原始 `evidence_table.csv`。
- 构建与评测脚本会核验 `manifest.json` 中全部可用文件的 SHA-256，任意核心数据文件缺失或哈希失配即中止执行。
- [analyze.py](analyze.py) 核查每条主张的同版本正文与参考文献绑定，并独立重算逐条撤证后应撤回的主张、署名与报告条目（支持组内取交集、组间允许替代，限定证据同样纳入依赖）。
- **统计口径**：按施引作品去重，实质方法采用或资源复用共 **9 篇**；合并独立明确正面评价后，正向纳入共 **10 篇**（排除自引 **9 篇**；正式发表后且未发现作者重合的严格独立子集 **7 篇**）。知名学者参与排除自引且要求荣誉同期或更早（共 10 篇非自引论文，其中 2 篇进入正向纳入；共同署名不代表个人背书）。
- **隔离边界**：`exploration.json`（9 篇独立候补探索，含 2 篇额外正向线索与 28 条 `X` 编号证据）标记 `included_in_metrics=false`，与正式 45 篇统计严格分离；候选图谱读取的 `data/shared/` 样本亦单独统计，不与正式结果相加。
- **模块实验汇总**：自主检索工具对照、盲审评价门禁消融与定向回归均直接读取 `outputs/experiments/` 下的冻结实验与账本记录，不重新调用在线模型。

## 冻结快照离线回放与字节复验

安装 Python 3.12 环境与智能体依赖后，可执行完整回放与撤证实验复算：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r agent/requirements.txt
export AGENT_OFFLINE_ONLY=1
study=sjtu_yukai_v32_showcase
snap=snap_20261220T064442Z

.venv/bin/python -m agent run-retraction --study "$study" --snapshot "$snap" --out-file outputs/evaluation/retraction-local.json
.venv/bin/python -m agent run-retraction --study "$study" --snapshot "$snap" --exploration --out-file outputs/evaluation/exploration-retraction-local.json
.venv/bin/python -m agent replay --study "$study" --snapshot "$snap" --offline
.venv/bin/python -m agent audit-snapshot --study "$study" --snapshot "$snap" --strict-current-metrics
```

完整原文字符区间复验需本机具备对应哈希的 PDF 缓存；最终学术报告与底层快照的对应关系见 [输出结果索引](../outputs/README.md)。

## 盲测隔离规范

评测程序仅读取锁定清单校验样本 ID 与可读状态，不提前加载预测或标注明细。进行独立标注时请仅分发隔离工作台与对应 PDF，待完成独立标注与共识裁决后再与冻结预测配对评分；切勿将 API 密钥、PDF 缓存、盲测预测明细或未定稿标注提交至版本库。

## 可选扩样配置（与冻结快照分离）

[sjtu_expanded.json](sjtu_expanded.json) 提供一份可选的扩样运行配置（保留三个方向、盲测隔离、固定随机种子与失败不替换规则，每篇代表作首抽 20 篇、补查上限 5 篇，合计 60–75 篇）。离线校验与新建独立运行命令如下（新运行须使用独立 `--study`，不覆写冻结快照）：

```bash
AGENT_OFFLINE_ONLY=1 .venv/bin/python -m agent run --config evaluation/sjtu_expanded.json --validate-input-only
.venv/bin/python -m agent run --config evaluation/sjtu_expanded.json --study sjtu_yukai_expanded_20_5
```
