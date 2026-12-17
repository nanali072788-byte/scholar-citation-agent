# 2026-12-16 正式代表作采集记录

本文保留首批运行的历史统计。当前共享数据以 [12 月 17 日复核](audit.md) 为准。

[数据接口](api.md) · [共享数据说明](shared.md) · [首批开发样例核查](first-run.md)

正式代表作由 B 的 `agent/selection.py` 在共享 50 条候选池上按交大主页三个研究方向各取 1 篇选出，A 负责对每篇采集后续引用、公开全文与可回查片段。快照已导出至 `data/shared/<作品ID>.json`。

## 对象身份核验

`config/scholar.json` 的 `identity_status` 已由 `seed_only` 更新为 `confirmed`，证据写入 `identity_evidence` 字段：

- OpenAlex 作者 `A5043098653`：Kai Yu，别名含「俞凯」，ORCID `0000-0002-7102-9826`，机构时间线剑桥大学 2004–2012 → 上海交通大学 2012–2026。
- ORCID 公开记录：Kai Yu，Shanghai Jiao Tong University，Professor，至今在职。
- 交大教师主页：俞凯，特聘教授、博导，剑桥大学工程系博士（2006），2012 年回国创立交大智能语音实验室，ISCA Fellow、IEEE Fellow，研究方向与 OpenAlex 一致。

## 正式代表作与采集命令

| 方向 | 作品 ID | 标题 | 年份 |
| --- | --- | --- | --- |
| 语音处理（ASR/TTS） | W4412945617 | F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching | 2025（arXiv 2024） |
| 口语对话系统 | W2115101920 | The Hidden Information State model: A practical framework for POMDP-based spoken dialogue management | 2009（期刊卷期 2010） |
| 自然语言理解与评测 | W3175488485 | LGESQL: Line Graph Enhanced Text-to-SQL Model with Mixed Local and Non-Local Relations | 2021 |

```powershell
.\.venv\Scripts\python.exe -m backend.collect --work W4412945617 --limit 25 --pdf-limit 12 --s2
.\.venv\Scripts\python.exe -m backend.collect --work W2115101920 --limit 25 --pdf-limit 12 --s2
.\.venv\Scripts\python.exe -m backend.collect --work W3175488485 --limit 25 --pdf-limit 12 --s2
```

## 覆盖统计

| 作品 ID | 运行编号 | 索引总数 / 本批取回 | S2 交叉核对（按 DOI 或 arXiv ID） | PDF 尝试 / 首页核对通过 | 命中论文 / 片段数（作者年份 + 数字编号） |
| --- | --- | --- | --- | --- | --- |
| W4412945617 | 20261216T154318831648Z | 729 / 25 | 经 arXiv 查询，返回 743，完整（has_more=false），匹配 22 / 25，带引用语境 17 | 12 / 12 | 11 / 34（25 + 9） |
| W2115101920 | 20261216T154217860076Z | 540 / 25 | 经 DOI 查询，返回 551，完整，匹配 21 / 25，带引用语境 13 | 12 / 11 | 11 / 14（13 + 1） |
| W3175488485 | 20261216T154234520169Z | 265 / 25 | 经 DOI 查询，返回 254，完整，匹配 25 / 25，带引用语境 21 | 12 / 12 | 12 / 26（21 + 5） |

状态分布（每篇样本 25 条）：

| 状态 | W4412945617 | W2115101920 | W3175488485 | 含义 |
| --- | ---: | ---: | ---: | --- |
| matched | 11 | 11 | 12 | PDF 首页标题核对通过且定位到作者年份或数字编号引用 |
| no_marker | 0 | 0 | 0 | 全文出现目标标题但未定位到引用标记 |
| unverified_edge | 1 | 0 | 0 | OpenAlex 标为施引，但全文既无引用标记也无目标标题，引用边存疑 |
| outside_budget | 13 | 5 | 11 | 超出本次 PDF 尝试预算，链接与元数据已保留 |
| no_link | 0 | 7 | 1 | OpenAlex 无公开 PDF 链接 |
| unsupported_source | 0 | 1 | 1 | 链接来源不在自动下载白名单且无 arXiv/ACL 备选链接 |
| parse_failed | 0 | 1 | 0 | W2884001105，标题含「[Review Article]」后缀，严格首页标题核对未通过 |

第一轮仅按作者年份匹配时三篇命中为 7/10/8 篇、25/13/21 条片段；第二轮增加数字编号解析后 `no_marker` 全部转为可定位片段或明确标记为 `unverified_edge`。

原始文件保存在本机 `outputs/<运行编号>/`：`raw/` 是 OpenAlex/S2 原始响应，`parsed/` 是逐页文本，`metadata.json` 含全部 25 条引用元数据，`trace.jsonl` 是逐事件过程记录，`bundle.json` 与 `coverage.json` 是交接数据与覆盖统计。按约定这些目录不进 Git；共享快照 `data/shared/*.json` 保留覆盖统计与缩短后的片段。PDF 缓存在 `data/cache/`，按来源 URL 的 SHA-256 命名，同样不随 Git 分发。

## 第一轮采集前的三处修正

1. **预印本年份与正式年份不一致**：F5-TTS 在 OpenAlex 的年份是 ACL 2025，但后续论文普遍引用 arXiv 版写作「Chen et al., 2024」；HIS 期刊论文在 OpenAlex 记为 2009，S2 与后续论文均用 2010。现在 `seed.alternate_years` 汇总 arXiv 编号年份与 S2 目标元数据年份，作者年份标记与同年后缀消歧同时匹配这些年份。
2. **公开 PDF 链接选择**：OpenAlex 的 `best_oa_location` 常指向 ICLR/PMLR 等不在下载白名单的链接，而 `locations` 里另有 arXiv 或 ACL Anthology 版本。现在优先选可直接下载的公开链接作为 `pdf_url`，原索引链接记入 `index_pdf_url`，其余候选记入 `alternate_pdf_urls`。这一项把「找不到全文」的论文大量转为可自动核对（如 MaskGCT、DIN-SQL、RESDSQL）。
3. **S2 交叉核对**：目标 DOI 在 S2 未收录（如 F5-TTS 的 ACL DOI）时回退到 arXiv 编号查询；单次取回上限从 100 提高到 S2 允许的 1000，并按 DOI 与 arXiv 编号两类标识匹配施引论文。

## 第二轮的调优：数字编号引用与 S2 引用语境

1. **数字编号引用解析**：CosyVoice、Qwen、BIRD、CodeS 等论文用 `F5-TTS [32]`、`LGESQL [5]` 这类方括号编号引用。现在作者年份标记未命中时，会在 PDF 文本的参考文献条目（行首 `[n] 作者...`）中按目标标题、arXiv 编号或 DOI 找到对应编号，再在正文匹配 `[n]`、`[n, m]`、`[n-m]` 等写法并截取句子片段；片段带 `style: numeric` 与 `reference_numbers` 字段，`marker` 为命中的方括号文本。参考文献条目自身的编号不会被当成正文引用。
2. **引用边核验状态 `unverified_edge`**：首页标题和引用定位都通过、但全文文本里既无引用标记也无目标标题时，不再笼统记为 `no_marker`，而是标记该引用边存疑、待人工复核。本轮 W4402954014（MaskGCT）属于此类：OpenAlex 列为施引，但 21 页、78k 字符的解析文本中没有出现 F5-TTS。
3. **S2 引用语境辅助线索**：S2 施引列表中的 `contexts`（及 `intents`、`isInfluential`）匹配到样本论文后，写入该行的 `s2_contexts` 等字段，并在 `coverage.s2.with_contexts` 统计数量。S2 语境没有页码、可能较泛或指代不清，只是辅助线索，不能替代 PDF 回查。

## 仍未解决的事项

- `unverified_edge` 的 1 条（W4402954014 MaskGCT）需人工确认 OpenAlex 引用边是否成立。
- 29 条 `outside_budget` 仅因单次运行预算未下载；需要时可用更大 `--pdf-limit` 或交由 `ScholarTools.get_fulltext` 在线补取。
- 8 条 `no_link`（HIS 模型为主，多为早期期刊论文与专著章节）在 OpenAlex 中没有公开 PDF 链接，需要人工寻找合法公开版本后用 `backend.extract` 对单篇核查。
- 数字编号解析覆盖方括号编号 + 行首 `[n]` 参考文献条目；圆括号、无括号或上标编号不在覆盖范围，遇到时会停留在 `no_marker` 或 `unverified_edge`。
- S2 语境只在 S2 施引列表中匹配到的论文上提供（三篇分别 17/13/21 条），且同一条 S2 语境可能对应多篇并列引用的文献，须结合 PDF 片段使用。
- 标题匹配保持严格：带「[Review Article]」等后缀的索引标题会被 `title_mismatch` 拒绝，保留原页面供人工复核，不自动放宽。
