# 成员 B · 智能体核心、文献阅读与归因、验证发布与报告导出

本目录由成员 B 独立维护，严格遵循组内《架构设计》与《实施计划》，不改动 `backend/` 代码与共享数据文件。

## 模块职责与入口

| 模块 | 核心入口 | 职责说明 |
|---|---|---|
| `agent/config/sjtu.json` | 配置基线 | 上海交大俞凯教授消歧线索、官方主页先验三方向（语音处理 ASR/TTS、口语对话系统、自然语言理解与评测）、`4+4+4=12` 分层抽样（最多补样 3 对）、知名学者核验策略与预算 |
| `agent/schemas.py` | Pydantic v2 模型 | `StudyInputContract`、`DocumentSnapshot`、`Claim`、`PersonAttribution`、`ReportItem` 分离建模，DNF `support_sets` 与 `[char_start, char_end)` 半开切片定位 |
| `agent/sources.py` | `observe(request)` | 输入契约加载与离线优先 `ScholarToolsAdapter`（前缀扩容去重、`(citing_id, target_id)` 参数顺序守卫、URL 缓存键与文件 `content_sha256` 隔离、`excerpt_only` 零强结论约束） |
| `agent/selection.py` | `plan(scope, observations)` | 机构履历时间窗与合作者网络归属审核（零硬编码论文名）、三方向代表作筛选、原论文贡献提取、时序与重叠分类、确定性分层抽样与一轮补样决策 |
| `agent/reading.py` | `read(action, doc)`、`build_context(...)` | 版本化确定性 `normalized_page_text`（附 `text_sha256`，旁存 `raw_page`）、章节/段落/句子/表注/脚注/参考文献索引、范围号与群引展开、精确半开区间切片 |
| `agent/gateway.py` & `store.py` | `OpenAICompatibleGateway`、`StudyStore` | `AsyncOpenAI(max_retries=0)` 协议分类器（区分完整 JSON、截断、空响应、意外 tool_call、拒绝、限流、超时与至多 1 次格式修复）+ SQLite 两阶段短事务预算预扣与防重复计费 |
| `agent/review.py` | `step(...)`、`investigate_edge(...)` | 单条引用关系显式有界状态机（8 类注册动作）、L2 来源与后缀冲突核验、L3 群引/全篇背景风险拦截、L4 去偏命题证伪复读、隔离式作者头衔与授予年份核验 |
| `agent/publication.py` | `evaluate(claims, evidence, policy)` | 纯确定性离线裁定与撤证引擎（零 LLM / 零网络导入，DNF 完整支持集校验、严禁跨版本拼凑、荣誉防前推与撤证传导） |
| `agent/report.py` & `run.py` | `execute(config)`、`resume`、`replay` | 批量并发执行、中断恢复、覆盖漏斗（关系数 vs 独立施引文献数分离统计）、受校验综合观察及确定性回退、临时目录原子校验导出与 `--offline` 断网回放 |

## 环境变量配置

在仓库根目录 `.env`（已被 `.gitignore` 忽略，切勿提交）中配置模型网关密钥：

```dotenv
LLM_BASE_URL=https://models.sjtu.edu.cn/api/v1
LLM_API_KEY=<YOUR_API_KEY>
```

## 标准测试与运行命令

在仓库根目录执行：

```bash
# 1. 验证 A 的后端测试基线
.venv/bin/python -m unittest discover -s tests -v

# 2. 运行 B 的全部单元测试与回归测试
.venv/bin/python -m unittest discover -s agent/tests -v

# 3. 启动完整引用调研运行（输出 study_id 与 snapshot_id）
.venv/bin/python -m agent run --config agent/config/sjtu.json

# 4. 从已落盘 SQLite 状态恢复运行（不重复计费已完成步骤）
.venv/bin/python -m agent resume --study STUDY_ID

# 5. 纯离线断网回放快照（核验 manifest 摘要、支持集与统计一致性）
.venv/bin/python -m agent replay --study STUDY_ID --snapshot SNAPSHOT_ID --offline
```
