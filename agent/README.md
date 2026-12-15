# 成员 B · 智能体核心、文献阅读与归因、验证发布与报告导出

本目录由成员 B 维护，严格遵循组内《架构设计》与《实施计划》，不修改 `backend/` 既有代码与共享数据文件。

## 目录结构

- `config/sjtu.json`：上海交通大学俞凯教授调研配置（消歧线索、官方主页先验三方向、抽样规则、知名学者核验规则与预算）。
- `schemas.py`：核心 Pydantic v2 数据模型（`StudyInputContract`、`DocumentSnapshot`、`Claim`、`PersonAttribution`、`ReportItem` 分离建模，DNF `support_sets` 与半开区间定位切片）。
- `sources.py`：输入契约加载与离线优先 `ScholarToolsAdapter`（前缀扩容去重、`(citing_id, target_id)` 参数顺序守卫、URL 缓存键与文件 `content_sha256` 分离、`excerpt_only` 零强结论约束）。
- `publication.py`：纯确定性离线裁定与撤证引擎（零 LLM / 零网络依赖、DNF 完整支持集校验、严禁跨版本混拼、荣誉时序防前推与撤证传导）。
- `tests/`：B 模块单元测试集（含 `B01` 数据适配测试与 StateNet 6 组撤证 + 跨版本防混拼回归测试）。

## 环境与测试命令

在仓库根目录执行：

```bash
# 1. 验证 A 的后端基线测试不破坏
.venv/bin/python -m unittest discover -s tests -v

# 2. 运行 B 的全部单元测试
.venv/bin/python -m unittest discover -s agent/tests -v

# 3. 校验输入契约与配置摘要
.venv/bin/python -m agent run --config agent/config/sjtu.json --validate-input-only
```
