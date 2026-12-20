# B 层升级与正式实验交接

## 当前交付状态（2026 年 12 月 20 日更新）

- V1 保持冻结：[V1 原快照](../outputs/sjtu_yukai_20261219_final_complete/agent/snap_20261219T025416Z/)的 7 份核心文件、原报告和清单全部保留。
- 当前正式快照为 [V3.2](../outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z/)，45 篇正式样本、36 篇核实、56 条主张、16 条署名归因、233 条证据。独立探索的 9 篇另计。详见[交接统计](../outputs/handoff/handoff_stats_sjtu_yukai_v32_showcase_snap_20261220T064442Z.md)。
- 历史回归基线 V3.1：[study_20261219T172348Z / snap_20261219T174420Z](../outputs/study_20261219T172348Z/agent/snap_20261219T174420Z/)。3 篇代表作，45 条引用边，34 篇全文可读，50 条发布主张，13 条署名归因。独立探索核查 9 篇、形成 14 条主张，其中 3 篇含第一、二档主张；探索结果不计入正式统计。
- 逐项数字及其来源文件由 `python -m agent handoff-stats` 生成（见下文「正式运行前」），交接时以生成结果为准，不手工转抄。
- V3.2 质量收束在分支 `fix/v3.2-quality` 完成，源码基线为标签 `v3.1-as-run`，正式实验已归档。V1 与 V3.1 在新代码下的回放、审计与撤证结果与归档一致：冻结快照按归档口径校验，L5 语义门禁关闭。
- [V1 只读预览目录](../outputs/B-v3-offline-preview/)由 `preview` 生成，对应 V1（A4 共 33 页，正文 12 页，52 条发布主张、234 个证据锚点，`leads.json` 提供 224 条候补 ID）。预览不代替新实验，人工查到的论文、网址、年份均未拼接进数据。
- 标题、荣誉和全文规则只对新调查生效。旧报告仍按归档口径复算。

## 结果解释（V3.1，读自 `impact.json`）

| 施引论文去重范围 | 采用或扩展 | 资源复用 | 明确正评 | 第一、二档并集 |
|---|---:|---:|---:|---:|
| 全部 | 4 | 2 | 2 | 6 |
| 排除团队自引 | 3 | 2 | 1 | 5 |
| 未见作者重合 | 3 | 2 | 1 | 5 |
| 未见作者重合且严格晚于正式发表 | 2 | 1 | 1 | 3 |

- 同篇可有多个角色。以每条边最高档互斥归类：第一档 4 篇、仅第二档 2 篇、仅第三档 28 篇、第四档 11 篇（无全文或书目未绑定）。50 条主张中第一档 5 条、第二档 2 条、第三档 43 条。
- 10 篇共 12 条主张带限定证据；语义评价含负向判断的 3 篇。限定、负向评价与针对目标的负评应分别阅读。
- 仓库保留 3 项：官方 2 项、下游 1 项。仓库热度不证明采用。推断不清的方向保留待核。
- V3.1 的 13 条署名归因均有外部名录记录（`impact.json: attributions[].source_status`）。未获得公开全文只表示本轮检索未成功。
- 已知语义误判，均在 V3.1 的独立探索队列中：3 条归类错误（示例性提及记为采用、领域通用指标记为资源复用、共同引述的通用技术记为启发来源），另有 1 条同边评价对象不一致（Ar-Spider 的 `state-of-the-art` 一句同时记为面向目标与面向共同引述）。V3.2 把前三类交给提示词与 L4 复核，只能在下一次模型运行中检验；第四类由 L5 的跨主张一致性门禁在发布时修正，正式样本在两种口径下结果相同。

## 数据接口

原 7 文件无新增必填字段。新运行的附加文件写入 manifest.sidecar_files，并纳入哈希与泄密检查。先验证 study_id、snapshot_id 与主快照一致，再按 ID 连接。没有附加文件时可保留旧版界面。

| 文件或字段 | 连接键 | 展示建议 |
|---|---|---|
| impact.json → edges | edge_id | exclusive_tier 表示互斥档位。paths 为多值，不能直接求和。overlap 与 chronology 分开筛选 |
| impact.json → claims | claim_id | 取完整 semantics、label、attribution_note、body_evidence_ids 和 limiting_evidence_ids。raw 主张仍在 evidence.json。使用 explicit_target_positive 判断正评 |
| impact.json → attributions | attribution_id | 只显示 award_year 所提供的可用年份。independent_source_required 表示仍需核源。用 version_id 连接 versions 的版本与日期，目录年另取 works |
| impact.json → repositories | repo_key | 按 official、downstream、upstream、uncertain 分开，范围为保留项目 |
| impact.json → counts | all、non_self、no_overlap、strict | 显示去重结果，不用引文总量作为比例分母 |
| acquisition.json | attempts_by_edge[edge_id] | 各阶段状态、HTTP 状态及账本查询和抓取数。按正式边 ID 过滤，可单列探索组 |
| exploration.json | results[].parent_evidence_id | 引文回查连接正式证据。候补探索无父证据。仅显示独立组，主张的目标贡献证据从主快照读取，施引证据在各条记录内 |

`preview.json` 仅用于离线预览，列出原文件和预览文件的 SHA-256。预览不伪造获取日志或新实验结果。

## 检索和决策边界

1. 从姓名与机构等原始线索编译研究契约，按核实的作者、方向和时间窗选取代表作。预设仅提供线索，不强制指定作品。若自动选择发生变化，保留新实验结果，按共同的目标 ID 比较。
2. 先排除锁定样本，再丰富摘要和抽样。按固定种子初抽每篇 12 条，按诊断增补最多 3 条。缺文献不置换。按工作 ID 和可用的标题、DOI、预印本标识排重。仅有 Git 排除清单时，无法保证覆盖无标识的异名版本。
3. 全文依次尝试缓存、已授权地址、DOI 映射、OpenAlex、Semantic Scholar 与 DBLP 题名补救。候选仍需授权来源、PDF 身份核验及书目绑定。系统不猜测个人主页路径，也不绕过付费墙。单文件上限 48 MiB，可在 `config/defaults.json` 的 `acquisition` 中调整。DBLP 返回验证页时如实记为 `challenge_page`，不重试也不绕过；每个失败的获取原因写入 `coverage.json` 的 `access_failure_reasons`。
4. 单独探索按目标轮转。已发布主张的原文中，若引用编号或作者年份是使用、扩展、对比、质疑等动作的主体，则回查同一文件中的唯一书目条目。按题名查候补或检索 OpenAlex，通过唯一性、时窗和隔离检查后，调用同一套精读、L4 与 L5 检查。其余名额按方法线索、年份缺口和来源可得性分配。队列和决定存入账本，恢复时复用。仅追踪一跳，解析不清、预算不足、未绑定均不可凭转述升档。
5. 当前规则仍可能漏掉复杂作者年份格式、跨句指代、无引号书目和异写题名。单跳探索用于发现实例，不能估算总体召回率。需在独立留出样本上评估。
6. 首页印刷荣誉只触发补查。优先核验名录记录、可定位的原始网页与署名身份。网上搜索摘要、知识库拼接句及论文自身不能作为独立核源。年级时间比较不推断同年月份先后。

## 正式运行前

离线命令在仓库根目录执行，输出目录必须是新目录。

```bash
.venv/bin/python -B -m agent run --config agent/config/presets/kai_yu.json --validate-input-only
.venv/bin/python -m unittest discover -s tests
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m unittest discover -s agent/tests -t .
```

V3.1 快照是回归基线。前两条命令在新代码下的结果与归档一致：退出码 0，46/46 PDF 与 213/213 切片复验，引文回查链路 1/1 核验。`run-retraction` 的正式结果应与 `outputs/experiments/` 中已有文件逐项相同；`--exploration` 对探索队列做三种触发的撤证审计并写入独立文件；`handoff-stats` 生成逐项带来源的交接统计。

```bash
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent replay --study study_20261219T172348Z --snapshot snap_20261219T174420Z --offline --strict-current-metrics
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent audit-snapshot --study study_20261219T172348Z --snapshot snap_20261219T174420Z --strict-current-metrics
.venv/bin/python -B -m agent run-retraction --study study_20261219T172348Z --snapshot snap_20261219T174420Z --exploration
.venv/bin/python -B -m agent handoff-stats --study study_20261219T172348Z --snapshot snap_20261219T174420Z
```

**V3.2 正式实验已归档。以下命令用于另开一次联网运行。** 每篇代表作最多额外探索 3 篇；省略该开关时不启动探索。自动生成新的 study ID，避免复用旧目录。获取层现在对同一主机限速（arXiv 1 秒、Semantic Scholar 1.1 秒、DBLP 1.5 秒），遇到 Retry-After 会等待或避让，所以比 V3.1 慢。

```bash
.venv/bin/python -B -m agent run --config agent/config/presets/kai_yu.json --explore-per-target 3
```

完成后按命令输出填入新研究和快照标识，确认存在 PDF，检查来源、分母、补查状态与回放结果。中断后使用 resume 对应新研究，避免重复启动。

```bash
.venv/bin/python -B -m agent replay --study STUDY_ID --snapshot SNAPSHOT_ID --offline --strict-current-metrics
.venv/bin/python -B -m agent audit-snapshot --study STUDY_ID --snapshot SNAPSHOT_ID --strict-current-metrics
```

## 消耗估算

V3.1 账本（`manifest.json: budget_used`）：133 次模型请求、2,290,551 输入 token（含缓存 592,704）、53,995 输出 token、4 次全文抓取、67 次外部查询。V1 为 113 次模型请求、2,037,958 输入 token（含缓存 552,720）、43,773 输出 token。V3.2 重跑的样本与探索规模相同，可按 V3.1 的量级预留；主机限流和多次修复会增加时间。

零配置的账本阈值为 300 次模型请求、600 万输入、30 万输出、84 次全文抓取、100 次外部查询。外部查询按工具调用记账，单个工具内部可能执行多次 HTTP。并发请求完成时 token 总量可能越过阈值，阈值不等于精确费用上限。项目使用自定义网关，本地没有可核实的单位价格、余额或缓存计费约定。若输入和输出每百万 token 分别为 I、O，忽略缓存折扣时模型费用约为 2.5I + 0.05O 至 3.5I + 0.09O，外部服务费用另计。

## 需队友协作

- A 层可补齐精确出版日期、作者标识、备用开放地址和合法机构仓储标识。B 层不会直接修改共享包。
- C 层可按上述接口接入，避免依赖单个证据编号做显示改写。先区分统计组，再展示引用角色和归因对象。
- 评测组需冻结新一轮候选与盲集排除标识，隔离已被开发触及的目标论文及其别名。新旧结果应分开报告样本获取率、正文绑定率、身份核源率和相同样本的误判变化。
