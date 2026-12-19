# 成员 C 工作计划｜俞凯教授代表作引用调研

依据 2026-12-17 的 `main@448d184`。本页记录检查结果、待办和验收办法。课程截止为第 14 周周日 24:00，汇报 5 分钟，问答 1 分钟。下面的顺序和时间分配是组内建议。

## 1. 现有成果和证据边界

**A 已完成采集和定位。** [采集记录](../docs/formal-run.md)与 [共享数据](../data/shared/)提供了俞凯的身份核验线索、50 条候选作品、三篇正式代表作的引用样本以及两组早期开发样例。可直接读 JSON。需要补查时再用 [ScholarTools 或本机 API](../docs/shared.md)。

| 正式代表作 | 取回引用关系 | PDF 尝试 | 首页核对通过 | 有候选片段的论文 | 候选片段 |
|---|---:|---:|---:|---:|---:|
| [F5-TTS](../data/shared/W4412945617.json) | 25 | 12 | 12 | 11 | 34 |
| [HIS](../data/shared/W2115101920.json) | 25 | 12 | 11 | 11 | 14 |
| [LGESQL](../data/shared/W3175488485.json) | 25 | 12 | 12 | 12 | 26 |
| 合计 | 75 | 36 | 35 | 34 | 74 |

其余 41 条中，29 条超预算、8 条无链接、2 条来源暂不支持、1 条解析失败、1 条引用关系存疑。保留原因。这里的 74 段是检索线索，不能直接计算正向影响。另两组开发样例不进入正式统计。

**可马上验证的误判风险。** 在 [F5-TTS 数据](../data/shared/W4412945617.json) 中筛选 `citing_id=W4409051416`。Qwen2.5-Omni 的第 7 页片段 `W4409051416-p7-3472` 将 Chen 等人的 2024b 与 VoiceBench 连在一起，第 13 页片段 `W4409051416-p13-337` 才出现 F5-TTS 和 2024c。检查同年后缀、参考文献和表格上下文。即使第 13 页确为目标论文，列出基线分数也不足以证明采用。此例仅用于开发和人工复核，不能据此断言 B 已误判或已纠正。若与盲测重叠，标明已接触并交未接触者评阅，单列披露。

**B 已实现调研与实验程序。** [筛选](../agent/selection.py)按三个方向各选一篇，初始每篇抽 12 条，符合条件时再补至多 3 条。[运行程序](../agent/run.py)串联全文获取、书目绑定、工具阅读、独立语义复核、荣誉核验、结论发布和报告。已有[盲测评分](../agent/blind_eval.py)、[消融和撤证](../agent/experiments.py)、[快照检查](../agent/report.py)。开源生态或产业落地的独立调查结果在当前仓库中未见，按选做项与 B 确认。

[B 的交接文档](../agent/README.md)记录正式运行抽样 42 对、32 对可读、41 条已发布主张、18 条学者归因，另有 27 条盲测和 6 对消融。现有仓库未附这些原始结果。41 条中包含 17 条背景和 9 条提及，18 条归因不能直接当成 18 次个人称赞。A 和 B 的抽样范围不同，禁止将 75 和 42 串成同一漏斗。

**本机复核。** Python 3.12 临时环境中，根目录测试 24 项通过。B 层 40 项中 38 项通过，缺少旧 f9_final 快照的回放与撤证测试跳过。输入校验及三篇代表作筛选测试通过。未调用在线模型或读取正式结果。首次导入 agent 需要提前缓存 tiktoken 的 cl100k_base 词表，断网演示前务必在演示机试跑。

## 2. 先完成交接

- [ ] **向 B 要正式原始快照**，按原目录放回 `outputs/sjtu_yukai_20261217_verified/agent/snap_20261217T044610Z/`。要齐 manifest.json、input.json、selection.json、evidence.json、events.json、coverage.json、report.html。确认最新编号及可复现的代码版本，README 所列 d9f78e6、16ef991 在当前克隆中无法解析。保留原件及哈希。
- [ ] **向 B 要一条可回放的真实自主决策**，包括 edge_id、触发证据、模型动作、补查或复核依据、修正前后表述。优先找与高价值采用或扩展相关的例子。若 events 只列工具名和轮次，结合 claims[].review 和脱敏的原始请求结果核查，缺失时请 B 补导出。不要自行编写模型理由。
- [ ] **向 B 单独要盲测材料**，包括 blind_material_lock_27.json、对应版本的可读材料或合法来源及哈希、空白标注模板。确认是否已有独立人工标注、谁看过预测。由未参与标注的人保管 frozen_locked_predictions.json，完成真值冻结后再交给评分者。
- [ ] **向 B 要实验报告** paired_ablation_report.json 和撤证输出。七文件齐全时也可以自己离线运行 run-retraction。需要重新复验 PDF 切片时，再找 A、B 对齐对应版本的本地 PDF 缓存。完整 PDF、密钥、原始模型日志均不提交 Git。
- [ ] **请 A 协助核对**答辩论文链接、版本、页码、参考条目和候选误命中，补一份对应的采集运行号与脱敏 trace。确认三人各自提交报告章节、AI 使用记录及复现说明。

从仓库根目录执行以下离线检查，先安装根目录与 agent 两份依赖并准备词表。编号变化时以交接的 manifest 为准。

```bash
python -m agent run --config agent/config/sjtu.json --validate-input-only
study=sjtu_yukai_20261217_verified
snap=snap_20261217T044610Z
python -m agent replay --study "$study" --snapshot "$snap" --offline
python -m agent run-retraction --study "$study" --snapshot "$snap"
# 以下一步另需与哈希匹配的 PDF 缓存
python -m agent audit-snapshot --study "$study" --snapshot "$snap"
```

## 3. 实施顺序和验收条件

### 第一轮｜在 frontend/ 做一条能回查的案例

1. 等待交接期间直接读 A 的三份 JSON，做候选浏览。用 `contexts[].citing_id → citing[].id` 关联标题、页码和 checked_url。以 Qwen 案例验收，能区分同一论文的多处引用和无正文状态。
2. 收到 B 的七文件后，优先做只读离线看板。建议用 Streamlit，依赖写入 frontend/。以 study_id、snapshot_id 隔离每次运行。先验文件完整性，失败时显示具体缺项。保留原始 HTML 入口。
3. 总览从 coverage.global_summary 和 per_representative_work 读取。明确区分引用关系、去重论文、主张和证据条数。分别展示采用、扩展、资源复用、明确正面评价、对比、背景及未知。保留自引、作者重叠、预印本时间等限制信息。
4. 详情从 evidence.json 串联 report_items → claim_ids → claims → support_sets → evidence_id → quote、locator.page、version_id、source_url。保留不同证据组合及 limiting_evidence_ids。仅将 published 主张当成报告结论。学者署名和头衔从 attributions 独立展示。
5. 以 edge_id 关联 events.events，按 sequence 排序，区分模型和规则。展示触发材料、动作、复核结果、结论变化。用撤证结果展示移除某条证据后哪些主张、归因或报告句子失去支持。将事后撤证实验和原始自主决策分开标注。

**验收**：一条主张能点回原文和决策，页面与报告数字一致。拔网后能展示缓存片段和对应页，未缓存全文时说明原因。关系图谱、动画和额外筛选放在这一步之后。

### 第二轮｜在 evaluation/ 做独立评测

1. 先在开发样例上统一标注原则，再锁定规则。按 edge_id、target_work_id、citing_work_id、locked_version_id、content_sha256 对齐材料。校验 ID 唯一，按 DOI、arXiv 号、标题检查跨版本重叠。B 的 27 条中据记录有 19 条可读、8 条覆盖损失，收到文件后重算。8 条记入覆盖，不能当成非正向样本。可读但系统未决的样本仍参与评价。
2. 在未知预测的条件下逐篇核对正文和参考条目。一篇可有多种用途。记录 action、评价对象、情感、页码、原文短引、判断理由与标注人。建议另一位未看过预测的人复核争议项，保留原标注、分歧和裁决。已接触模型答案的复核如实称为人工复核。
3. 生成与 [评分器](../agent/blind_eval.py) 兼容的 Gold。顶层含 schema_version、sheet_kind、human_labels_populated 和 items。每项保留配对键和 adjudicated_gold，可读项含 adjudicator_id 及 gold_claim_units。每个单元至少填 action、evidence_pages、evidence_quotes。冻结真值后再打开预测，运行下方命令。
4. 复用逐主张的动作 Precision、Recall、F1 和证据匹配结果。另做人工忠实度核查，逐条判断原文能否支撑主张的对象、范围和褒贬。现有评分器主要按动作配对，证据允许部分重叠，不能据此声称语义完全正确。对采用、扩展、明确正面评价分别列出 TP、FP、FN 和样本量；分母为零标为不适用。
5. 对四组消融，比较固定窗口、接近等预算的窗口、自主阅读但关闭复核、完整系统。逐对看误判、遗漏、弃权和实际 token。6 对高难样本只做案例对照，有独立人工判断才比较正确性。若要比较旧版与新版，先确认锁定材料、版本、哈希一致。现有固定窗口仍有复核，不称为单轮 LLM。

```bash
python -m agent evaluate-locked \
  --predictions outputs/blind_predictions/sjtu_yukai_blind27_clean_arch_20261217/frozen_locked_predictions.json \
  --gold outputs/p2_semantics/blind_adjudicated_gold_27.json \
  --out-file outputs/c_evaluation/locked_blind_evaluation_report.json
```

**验收**：可从冻结预测和人工真值复算结果。表中保留各指标分母。选一条正确案例、一条失败或证据不足案例，写明原始判断、原文依据、修正理由与影响。原始结果和人工修订分开存放。

### 第三轮｜报告和上台演示

- [ ] 正文建议 6–8 页。A 写数据与覆盖，B 写方法、筛选与决策，C 写评测、错误分析和局限并统稿，附分工与 AI 使用。系统原始报告、输入、证据表、覆盖和过程记录另附。
- [ ] 汇报按 5 分钟排练。前 40 秒讲目标老师与代表作筛选，接着 40 秒讲数据与系统。用 100 秒展示同一篇后续论文的高价值发现和原文，60 秒演示补查决策及缺证影响，最后 60 秒讲评测结果、失败案例和局限。准备 1 分钟问答。
- [ ] 检查环境依赖、运行命令、提示词和代码版本。清除提交包里的凭据。准备同一次运行的离线缓存与备用录像。

时间有限时，先保真实证据、一次实际决策和可复现交付，再做独立评测和交互展示。额外关系图、重新跑模型或另设基线都可后置。
