# 2026-12-15 首批数据核查

[复现命令](../README.md) · [字段说明](api.md)

以[上海交大俞凯](https://www.cs.sjtu.edu.cn/jiaoshiml/yukai.html)为对象，候选作者 ID 为 A5043098653。按被引量降序查询的 [20 篇作品](../examples/candidates.json) 中，15 篇在其作者记录中出现上海交大机构信息。其余 5 篇留待核对。这里只检查一页，排序偏向高被引论文。

使用 [Sun、Xie 和 Yu 的 2016 年论文](https://aclanthology.org/2016.dnd-7.2.pdf) 验证检索链路。该文是开发样例，尚未确定为正式代表作。

| 步骤 | 数量 |
| --- | ---: |
| OpenAlex 返回的引用总数 | 34 |
| 本批取回 | 10 |
| 有公开链接并尝试读取 | 6 |
| PDF 首页标题核对通过 | 5 |
| 命中作者年份标记的论文 | 3 |
| 同年后缀核查后保留的片段 | 3 |

## 一次可以复查的过滤

[Towards Universal Dialogue State Tracking 第 1 页](https://aclanthology.org/D18-1299.pdf#page=1) 同时出现 Sun et al., 2016a 和 2016b。[第 6 页参考文献](https://aclanthology.org/D18-1299.pdf#page=6) 显示前者对应目标标题，后者对应另一篇工作。初版共命中 4 处。现在仅在目标完整标题前找到唯一明确的同年后缀时，才会排除冲突标记。该事件保存在 trace.jsonl 的 excluded 记录。规则已加入回归测试。

## 仍需核查

- [Neural Belief Tracker 第 2 页](https://aclanthology.org/P17-1163.pdf#page=2) 属于并列引用，单凭出现作者和年份无法判断采纳或正面评价。
- [W18-5007 首页](https://aclanthology.org/W18-5007.pdf#page=1) 的标题用 for，索引对应位置用 of。程序按严格匹配记录 title_mismatch，保留原始页面供复核。
- 另外两篇通过首页核对但未命中作者年份标记，存在数字编号和早期预印本的线索。当前未自动合并这些版本，也未完成数字编号映射。

这些结果只描述数据采集与定位。正式研究还需筛选代表作、核验学者身份、分析引用语境并记录智能体的实际决策。
