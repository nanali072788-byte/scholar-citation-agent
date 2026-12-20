# B 层升级与正式实验交接

## 当前交付状态

V1 保持冻结。新版报告和影响路径来自对原始 45 条引用边的只读投影，尚未运行新一轮正式实验。本文记录 2026 年 12 月 19 日的离线检查。

- [V1 原快照](../outputs/sjtu_yukai_20261219_final_complete/agent/snap_20261219T025416Z/)的 7 份核心文件、原报告和清单全部保留。
- 本机 [预览目录](../outputs/B-v3-offline-preview/) 由 `preview` 生成。目录位于 Git 忽略的 outputs 下，交接时可使用独立压缩包。报告为 A4 共 33 页，正文 12 页，附录甲逐条列出引用语境，附录乙保留原始证据。正文和附录保留 52 条发布主张及 234 个证据锚点。
- 预览中的 `leads.json` 提供 224 条候补 ID 及自动识别的跨论文线索。离线可从正文编号追到书目，尚未在线匹配或核查这篇原始论文。人工查到的论文、网址、年份均未拼接进数据。
- 新版本的标题、荣誉和全文规则只对新调查生效。旧报告仍按归档口径复算。预览对存在争议的荣誉说明来源，未用后来的人工发现替换原值。

## 结果解释

| 施引论文去重范围 | 采用或扩展 | 资源复用 | 明确正评 | 第一、二档并集 |
|---|---:|---:|---:|---:|
| 全部 | 4 | 2 | 3 | 6 |
| 排除团队自引 | 3 | 2 | 2 | 5 |
| 未见作者重合 | 3 | 2 | 2 | 5 |
| 未见作者重合且严格晚于正式发表 | 2 | 1 | 1 | 3 |

- 同篇可有多个角色。第三档主张涉及 34 篇，其中 4 篇也有更高档主张。以每条边最高档归类，第三档仍为 30 篇。
- 10 篇具有限定或批评标记，实际涉及 11 条带限定证据的主张。深层语义负向评价为 3 条、2 篇，涉及共同引述的工作。限定、负向评价与针对目标的负评应分别阅读。
- 仓库保留项目中，官方 2 项、下游 1 项、上游评测 1 项。仓库热度不证明采用。推断不清的方向保留待核。
- 现有快照中 1 条当期荣誉仅有首页依据。独立检查缓存时，新规则将其转为待核线索，并通过名录别名和机构证据解析了另两处缩写。检查没有改变正式计数。未获得公开全文只表示本轮检索未成功。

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
3. 全文依次尝试缓存、已授权地址、DOI 映射、OpenAlex、Semantic Scholar 与 DBLP 题名补救。候选仍需授权来源、PDF 身份核验及书目绑定。系统不猜测个人主页路径，也不绕过付费墙。
4. 单独探索按目标轮转。已发布主张的原文中，若引用编号或作者年份是使用、扩展、对比、质疑等动作的主体，则回查同一文件中的唯一书目条目。按题名查候补或检索 OpenAlex，通过唯一性、时窗和隔离检查后，调用同一套精读、L4 与 L5 检查。其余名额按方法线索、年份缺口和来源可得性分配。队列和决定存入账本，恢复时复用。仅追踪一跳，解析不清、预算不足、未绑定均不可凭转述升档。
5. 当前规则仍可能漏掉复杂作者年份格式、跨句指代、无引号书目和异写题名。单跳探索用于发现实例，不能估算总体召回率。需在独立留出样本上评估。
6. 首页印刷荣誉只触发补查。优先核验名录记录、可定位的原始网页与署名身份。网上搜索摘要、知识库拼接句及论文自身不能作为独立核源。年级时间比较不推断同年月份先后。

## 正式运行前

离线命令在仓库根目录执行，预览目录必须为新目录。

```bash
.venv/bin/python -B -m agent run --config agent/config/presets/kai_yu.json --validate-input-only
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m unittest discover -s agent/tests -t .
AGENT_OFFLINE_ONLY=1 .venv/bin/python -B -m agent preview --source outputs/sjtu_yukai_20261219_final_complete/agent/snap_20261219T025416Z --out outputs/B-preview-new
```

**以下正式命令尚未执行，等待项目负责人确认。** 每篇代表作最多额外探索 3 篇。省略该开关时不启动探索。自动生成新的 study ID，避免使用 V1 的目录。预设预算来自 config/defaults.json，完整自定义研究仍服从其自身契约。

```bash
.venv/bin/python -B -m agent run --config agent/config/presets/kai_yu.json --explore-per-target 3
```

完成后按命令输出填入新研究和快照标识，确认存在 PDF，检查来源、分母、补查状态与回放结果。中断后使用 resume 对应新研究，避免重复启动。

```bash
.venv/bin/python -B -m agent replay --study STUDY_ID --snapshot SNAPSHOT_ID --offline --strict-current-metrics
.venv/bin/python -B -m agent audit-snapshot --study STUDY_ID --snapshot SNAPSHOT_ID --strict-current-metrics
```

## 消耗估算

V1 账本从首次请求到最后一次完成约 16 分 11 秒，共 113 次模型请求、2,037,958 输入 token（含缓存 552,720）、43,773 输出 token。探索精读占 92 次。新一轮若仍有三篇代表作并额外核查至多九篇，按新增可读论文的平均精读开销与编译、身份核验、重试余量，预留约 140–190 次模型请求、250–350 万输入和 5–9 万输出 token。同等服务、热缓存情景下预留约 25–55 分钟。冷缓存、外站限流和多次修复会增加时间。上述为容量规划，未实测新运行。

零配置的账本阈值为 300 次模型请求、600 万输入、30 万输出、84 次全文抓取、100 次外部查询。外部查询按工具调用记账，单个工具内部可能执行多次 HTTP。并发请求完成时 token 总量可能越过阈值，阈值不等于精确费用上限。项目使用自定义网关，本地没有可核实的单位价格、余额或缓存计费约定。若输入和输出每百万 token 分别为 I、O，忽略缓存折扣时模型费用约为 2.5I + 0.05O 至 3.5I + 0.09O，外部服务费用另计。

## 需队友协作

- A 层可补齐精确出版日期、作者标识、备用开放地址和合法机构仓储标识。B 层不会直接修改共享包。
- C 层可按上述接口接入，避免依赖单个证据编号做显示改写。先区分统计组，再展示引用角色和归因对象。
- 评测组需冻结新一轮候选与盲集排除标识，隔离已被开发触及的目标论文及其别名。新旧结果应分开报告样本获取率、正文绑定率、身份核源率和相同样本的误判变化。

