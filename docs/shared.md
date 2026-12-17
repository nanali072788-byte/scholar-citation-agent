# 第二版 · 本地数据与补查接口

不需要公共服务器。组员同步仓库后可以直接读 [data/shared](../data/shared/)。使用 Python 工具或 HTTP 接口时，在仓库根目录按 [README](../README.md) 安装依赖。

## 组内数据

候选作品来自 OpenAlex 作者 A5043098653 名下按被引量排序的前 50 条，其中 30 条在其作者记录中匹配到上海交大机构信息。学者身份已通过 OpenAlex、ORCID 与交大教师主页三方核验（见 [config/scholar.json](../config/scholar.json)）。下表前 3 篇是 B 按交大主页三个研究方向选出的正式代表作，采集日期 2026-12-16，完整记录见 [formal-run.md](formal-run.md)；后 2 篇是早期开发样例，保留用于回归测试。

| 被引作品 ID | OpenAlex 总数 / 采样 | S2 返回 / DOI 或 arXiv 匹配数 | PDF 首页通过 / 尝试 | 有片段的论文 / 片段（作者年份 + 数字编号） |
| --- | --- | --- | --- | --- |
| [W4412945617](../data/shared/W4412945617.json) | 729 / 25 | 743 / 22（经 arXiv 编号查询） | 25 / 25 | 24 / 76（46 + 30，含 9 条待核） |
| [W2115101920](../data/shared/W2115101920.json) | 540 / 25 | 551 / 21 | 17 / 17 | 17 / 23（20 + 3） |
| [W3175488485](../data/shared/W3175488485.json) | 265 / 25 | 254 / 25 | 23 / 23 | 23 / 59（42 + 17） |
| [W2243491634](../data/shared/W2243491634.json) | 34 / 25 | 37 / 24 | 6 / 7 | 3 / 3 |
| [W2963641152](../data/shared/W2963641152.json) | 159 / 25 | 100 / 14 | 6 / 6 | 5 / 5 |

W4205671217 的 PDF 第 87 页将目标论文列为 Ren 等人的 2018b。第一次提取未识别带括号的年份，误收另一个 Ren 团队的 2018a。修正后使用本地缓存重跑，排除 3 处冲突，记录保存在该论文的 excluded 字段。

2026-12-15 / 12-16 运行快照。S2 只核对第一页，第二组还有下一页。匹配指两个样本中出现相同 DOI 或 arXiv 编号，缺少匹配不说明引用关系错误。各组独立统计，未做跨组去重。片段为短摘录，正式评价须回查 PDF。完整响应、PDF、逐页解析和过程记录仅在采集端保存。

12 月 17 日复核后，前三篇共 158 个候选，9 条待核，默认交给 B 的为 149 条。见[复核记录](audit.md)。

## B 可以直接调用

```python
from backend.tools import ScholarTools

tools = ScholarTools(mode="offline")
papers = tools.get_author_papers("A5043098653", limit=50)
first = tools.get_citations("W2243491634", limit=5)
more = tools.get_citations("W2243491634", limit=20)
hit = tools.get_citation_contexts("W2432549722", "W2243491634")
print(hit["url"], hit["contexts"][0]["page"])
```

- limit 是从头取的总条数，范围 1 到 100。5 改到 20 时前 5 条仍在其中。需要何时扩查由调用方决定。当前只支持配置中的目标作者。
- offline 默认，只读本地。missing 表示本地缺数据，partial 表示未满足所请求的数量且索引还有记录。ok 仅指本次查询满足请求范围。上下文状态沿用 [数据说明](api.md)：matched 命中作者年份或数字编号引用，no_marker 全文出现目标标题但未定位到引用标记，unverified_edge 全文既无标记也无目标标题、引用边存疑需复核。第二个参数是被引论文 ID。
- auto 优先读本次会话和共享样本。查询数量不足时尝试在线补查，失败时可返回本地数据及 warning。online 主动请求元数据，PDF 仍复用缓存。两者可能产生 API 用量，PDF 尝试数默认 3，可在构造时指定 pdf_limit。上下文优先复用上次查询，建议先明确调用 get_citations。
- get_fulltext("W2432549722") 根据引用样本中的受支持链接返回本机 PDF 路径或缺失状态。offline 缺少缓存时返回 not_cached，其他模式可下载。完整 PDF 不随 Git 分发。链接、标题和页码仍需人工核查。
- 只有显式开启在线能力才可能调用外部服务。未配置 S2 密钥可只用 OpenAlex。原始运行记录在本机 outputs 目录。

## C 可以直接读取

启动后端后访问 [运行列表](http://127.0.0.1:8000/api/v1/runs)、[候选作品](http://127.0.0.1:8000/api/v1/runs/shared/candidates) 和 [引用样本](http://127.0.0.1:8000/api/v1/runs/W2243491634/bundle)。也可直接读同名 JSON。共享数据不含真实运行日志，切勿把截断片段当成完整分析结论。

## A 更新共享快照

```powershell
python -m backend.discover --limit 50
python -m backend.collect --work W4412945617 --limit 25 --pdf-limit 12 --s2
python -m backend.collect --work W2115101920 --limit 25 --pdf-limit 12 --s2
python -m backend.collect --work W3175488485 --limit 25 --pdf-limit 12 --s2
```

按各命令打印的路径执行 `python -m backend.share 具体路径/candidates.json 具体路径/bundle.json`，可一次传多个文件。该命令会替换同一作品 ID 的共享快照。仅输入本项目生成且已检查的原始采集文件。导出时保留覆盖统计、来源链接和短摘录，去掉逐条 S2 ID 和缓存标记。检查 Git 差异并同步上表，运行测试后再共享。
