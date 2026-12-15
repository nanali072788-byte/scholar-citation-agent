# Agent 设计说明（B 部分）

B 部分负责代表作筛选、施引论文全文核查、证据校验发布与报告导出。代码位于 `agent/` 目录，数据读取复用 `backend/tools` 的本地接口。

## 技术选型

- **执行控制**：Python `asyncio` 异步批处理 + 面向单条引用关系的**有界状态机**，由代码显式控制并发、步数上限与状态流转。
- **模型调用**：`AsyncOpenAI` SDK（接入 `deepseek-chat` 长上下文接口），关闭 SDK 自动重试（`max_retries=0`），在调用层区分正常 JSON、输出截断、空响应、限流与超时；遇到格式错误最多执行 1 次结构修复。
- **数据模型与状态存储**：使用 **Pydantic v2** 定义数据结构与状态机动作协议；使用 **SQLite** 记录每次调用的 Token 预算与执行状态，支持中断后从断点恢复运行，已完成步骤不重复调用模型。
- **文本定位**：对 PDF 每页生成带版本号与 `text_sha256` 校验值的规范化文本（`normalized_page_text`，同时保留原始页文本 `raw_page`），统一使用页内半开字符区间 `[char_start, char_end)` 精确对应原文片段。

## 系统架构

整体设计把**确定性的程序控制**（文本索引、状态流转、证据校验、报告渲染）与**大模型的语义判断**分开，核心由三部分组成：

1. **代表作筛选与分层抽样（`selection.py`）**
   - **同名作者消歧**：结合机构经历时间段与合作者关系核验候选论文归属，不写死论文名单。
   - **三方向代表作选取**：对照交大教师主页列出的三个研究方向——**语音处理（ASR/TTS）、口语对话系统、自然语言理解与评测**——筛选代表作并整理核心贡献。
   - **分层抽样与补充抽样**：区分同组自引与外部团队独立引用，兼顾不同发表年份与高引论文；当某篇代表作可获取的全文过少时，自动补充抽样一轮（每篇最多补 3 条）。

2. **全文结构化索引与有界状态机（`reading.py`、`review.py`）**
   - **按篇幅选择阅读方式**：PDF 统一解析为章节、段落、编号句、图表标题、脚注和参考文献条目索引。常规长度的单篇论文（`≤ 75,000` 字符）直接输入完整结构化正文；数十页的长综述则按“目录 + 引用位置预览 + 按需读取”的方式分步阅读。
   - **固定动作空间**：每对引用关系 `(target_work, citing_work)` 独立运行状态机，模型每一步只能从 8 个预定义动作中选择：`inspect_anchor`、`read_section`、`read_paragraphs`、`inspect_figure_or_table`、`inspect_footnote`、`rebind_reference`、`submit`、`abstain`。

3. **引用结论、作者头衔与报告条目分离建模（`schemas.py`）**
   - 将**学术引用主张（`Claim`）**、**施引作者头衔信息（`PersonAttribution`）**和**报告条目（`ReportItem`）**拆分为独立对象存储。
   - 若某位施引作者的头衔信息未能通过核验，仅取消其头衔展示，不影响该篇论文客观引用结论的保留与发布。

## 分层验证与形式化发布（L1–L5）

模型提交的候选结论不会直接写入报告，需依次经过五层检查，最后由纯离线模块判定是否满足发布条件：

| 层级 | 检查内容 | 具体规则 |
| :--- | :--- | :--- |
| **L1 结构与定位核对** | Pydantic 类型校验与编号存在性检查 | 结论引用的所有 `sentence_id`、`reference_id` 必须真实存在于当前文档索引中，防止模型编造引用位置 |
| **L2 来源版本与引用样式** | 文件哈希校验与同年同姓区分 | 核对 PDF `content_sha256`；区分数字编号引用与作者年份引用中的 `2018a/2018b` 后缀冲突；仅获取检索短摘录（`excerpt_only`）时不输出确定性评价 |
| **L3 并列引用风险检查** | 多篇文献并列引用与泛泛提及检查 | 多篇文献并列引用且句内未出现目标论文名称或别名时，若还有未读引用位置则要求继续补读，全部读完后标记风险并交由 L4 复核 |
| **L4 独立语义证伪与年份核对** | 隐藏初审信息的二次复核 | 不向复核模型提供初审理由与作者头衔，仅输入**中性命题 + 原文编号句**，在 `SUPPORTED / CONTRADICTED / AMBIGUOUS / INSUFFICIENT_CONTEXT` 中给出判断；作者头衔单独检查 `awarded_year <= citing_year` |
| **L5 离线支持集判定** | DNF 完整支持集检查与撤回重算 | 纯离线确定性执行（不调用模型、不联网），只有满足完整证据支持集并通过 L4 的结论才进入正式发布状态 |

### 基于 DNF 支持集的离线发布与自动撤回（`publication.py`）

- **析取范式（DNF）证据表示**：每条 `Claim` 的支撑证据表示为 `support_sets: List[List[evidence_id]]`，即一组最小完整支持集的逻辑“或”（任意一组完整成立即可支撑该结论）。
- **单一支持集的有效条件**：同一个最小支持集内的所有证据必须均处于有效状态、来自**同一份文档快照（`snapshot_id` 相同，不允许跨不同 PDF 版本拼凑证据）**，且同时包含至少一条正文句子证据（`body`）和一条参考文献条目证据（`reference_entry`）。
- **证据失效时的离线撤回**：当某条底层证据（如页码解析有误或版本不符）被标记为失效时，无需重新调用大模型，直接离线重新计算 `support_sets` 的可满足性，即可确定性地撤回失去支撑的 `Claim` 及对应的 `ReportItem`。
- **报告渲染与离线回放（`report.py`）**：报告中的逐篇引用事实全部由代码模板直接生成；模型撰写的综合小结必须逐句关联已发布的 `claim_id`（校验不通过则自动退回代码生成的统计摘要）。导出的快照包含 `manifest.json` 文件哈希清单，支持 `--offline` 离线回放核对。

## 代码结构

- `agent/config/sjtu.json`：学者消歧线索、三个研究方向、分层抽样配额与调用预算配置
- `agent/schemas.py`：Pydantic v2 数据结构、状态机动作协议与快照导出格式定义
- `agent/sources.py`：`ScholarTools` 本地数据适配与 PDF 文件哈希校验
- `agent/selection.py`：同名作者消歧、代表作筛选、核心贡献整理与分层抽样
- `agent/reading.py`：PDF 页文本规范化、文档结构与引用位置索引、页内字符区间提取
- `agent/gateway.py` & `store.py`：`AsyncOpenAI` 调用封装、异常响应分类与 SQLite 状态记录
- `agent/review.py`：单条引用关系状态机、L1–L3 规则检查、L4 独立证伪复核与作者头衔年份检查
- `agent/publication.py`：L5 纯离线 DNF 支持集判定与证据失效撤回
- `agent/report.py` & `run.py`：覆盖率统计、HTML 报告渲染、异步批量运行、断点恢复与离线回放
- `agent/tests/`：各模块的单元测试与真实 PDF 回归测试

## 运行方式

安装依赖并在仓库根目录 `.env` 配置 `LLM_BASE_URL` 与 `LLM_API_KEY`：

```bash
.venv/bin/python -m pip install -r agent/requirements.txt
```

在仓库根目录执行：

```bash
# 运行测试
.venv/bin/python -m unittest discover -s agent/tests -v

# 执行完整核查并导出快照与 report.html
.venv/bin/python -m agent run --config agent/config/sjtu.json

# 断点恢复运行 / 纯离线回放校验
.venv/bin/python -m agent resume --study <STUDY_ID>
.venv/bin/python -m agent replay --study <STUDY_ID> --snapshot <SNAPSHOT_ID> --offline
```
