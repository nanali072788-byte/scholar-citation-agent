# A 的数据接口 v1

[项目启动说明](../README.md) · [三人并行入口](team.md)

## 两种读取方式

[第二版共享数据](shared.md) 沿用下方接口。作品列表编号为 shared，正文数据编号为对应的 OpenAlex 作品 ID。

无需服务即可读 UTF-8 JSON。候选作品见 [candidates.json](../examples/candidates.json)，引用数据见 [input.json](../examples/input.json)。在线采集时，实际交接的引用文件叫 bundle.json。注意 outputs 下的 input.json 只记录命令参数。

也可在项目根目录运行 `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`，访问 [交互文档](http://127.0.0.1:8000/docs)。仅开放本机只读查询。跨端口调用时，启动前设置 PowerShell 环境变量 `$env:LOCAL_UI_ORIGIN='http://localhost:5173'`，按实际页面地址替换。采集命令另行执行。

| GET 路径 | 返回值 |
| --- | --- |
| /api/v1/scholar | 目标学者与演示 DOI |
| /api/v1/runs | 运行编号及可用文件类型 |
| /api/v1/runs/{id}/candidates | 作品候选列表 |
| /api/v1/runs/{id}/bundle | 一篇种子论文的引用样本及覆盖统计 |
| /api/v1/runs/{id}/trace | 该次运行按时间排列的数据处理事件 |

将 {id} 替换为运行编号。固定编号 `example` 提供 candidates 和 bundle。实际检索与采集分开编号，按 runs 返回的 artifacts 选择。不存在的产物返回 404。

## A 输出的字段

12 月 17 日更新见 [核查说明](audit.md)。12 月 18 日起，带 bindings 的共享快照仅在 contexts 中发布 title_year 和 reference_number，其他候选放在顶层 pending。marker_hits 统计两者之和。原始采集和旧版文件仍可能在 contexts 内含待核记录。Python 工具兼容两种存放方式。排除记录保存在 citing[].excluded。start 和 end 是规范化页内字符的左闭右开区间，snippet_offset 是标记在摘录中的起点。

- `works[]` 是待筛选作品。identity.author_id_match 和 affiliation_match 分别表示索引作者 ID、该作者署名机构是否匹配。机构缺失不等于同名误收。
- `seed` 是本次实际查询的被引论文。以 seed.id 为准。scholar.seed_doi 只是配置中的默认示例。`seed.arxiv_id` 是 OpenAlex 记录的 arXiv 编号；预印本年份、S2 元数据年份与正式发表年份不同时记入 `seed.alternate_years`（如 F5-TTS 正式版 2025、预印本 2024），正文作者年份标记与同年后缀消歧会同时匹配这些年份。
- `citing[]` 是引用论文。pdf_url 优先取 OpenAlex locations 中可直接下载的公开链接（ACL Anthology、arXiv），否则为索引链接；原索引链接记入 `index_pdf_url`，其余公开候选记入 `alternate_pdf_urls`，有 arXiv 编号时记入 `arxiv_id`。checked_url 是通过首页标题核对的链接。自动下载只支持部分 ACL Anthology 和 arXiv 链接。重复 ID 或相同 DOI 去重，不自动合并不同 DOI 的版本。按 DOI 或 arXiv 编号在 S2 的施引列表中匹配到的论文另附 `s2_contexts`（S2 抽取的引用语境片段，最多 5 条、每条截断 600 字符，仅供线索、无页码，不能替代 PDF 核对）、`s2_intents`（若有）和 `s2_is_influential`（仅当 S2 标记为 True 时出现）。`citation_check` 记录首页核对后实际使用的定位方式 `style`（author-year 或 numeric，未命中为 null）以及 `title_in_text`（目标标题是否出现在全文文本中）。
- `contexts[]` 的 citing_id 指向 citing[].id。page 从 PDF 第 1 页算起。snippet 合并了换行与断词，marker 是定位标记；`style` 为 author-year（作者年份标记）或 numeric（方括号编号）。数字编号先通过参考文献条目匹配目标标题、arXiv 编号或 DOI 确定编号，再在正文中匹配 `[n]`、`[n, m]`、`[n-m]` 等写法，此时 marker 为命中的方括号文本，`reference_numbers` 给出目标对应的参考文献编号。title_pages 给出目标标题出现页。建议用 seed.id 和上下文 id 一起定位。片段是核验线索，仍需回查来源。
- `coverage` 中 index_total 是索引总量，fetched 是本批去重数，pdf_links 是有链接数，pdf_attempted 包含缓存命中，pdf_checked 是首页通过数，papers_with_hits 是命中论文数，marker_hits 是片段数。`coverage.s2` 记录交叉核对：lookup 是命中的标识类型（doi/arxiv，DOI 在 S2 未收录时回退 arXiv），target_year 是 S2 记录的目标论文年份，fetched 是 S2 返回的施引论文数（上限 1000），unique_dois 是其中带 DOI 的去重数，matched 是本批样本中按 DOI 或 arXiv 编号对上的数量，with_contexts 是其中带 S2 引用语境的论文数，has_more 表示 S2 还有下一页。样例可能省略部分新字段。
- `status` 区分 matched、no_marker、unverified_edge、no_link、unsupported_source、outside_budget、download_failed 和 parse_failed。matched 表示定位到作者年份或数字编号引用；no_marker 表示全文出现了目标标题但未找到可定位的引用标记；unverified_edge 表示 OpenAlex 标为施引，但全文文本中既无引用标记也无目标标题，该引用边存疑，需人工复核，不应视为已核实引用。error 保存失败原因，excluded 保存被过滤的冲突标记。未命中不代表不存在引用。
- `evidence` 和 `decisions` 在 A 的输出中为空。具体条目由 B、C 协商。结构校验见 [schemas.py](../backend/schemas.py)。

每次采集保存 raw/ 原始响应、metadata.json、parsed/ 逐页文本、trace.jsonl、coverage.json 和 bundle.json。PDF 在 data/cache/ 中按来源 URL 的 SHA-256 缓存。文件内容摘要见 sha256 字段。
