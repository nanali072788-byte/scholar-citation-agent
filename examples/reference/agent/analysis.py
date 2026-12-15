"""B: 示例规则仅用于触发复核。保留人工判断空间。"""
from copy import deepcopy


def analyze(bundle):
    result = deepcopy(bundle)
    if result["schema_version"] != 1 or result["decisions"] or result["evidence"]:
        raise ValueError("需要 v1 未分析数据")
    for item in result["contexts"]:
        snippet = item["snippet"]
        marker = item["marker"]
        if marker not in snippet:
            raise ValueError("引文标记不在原文片段中")
        left, _, right = snippet.partition(marker)
        if not item["title_pages"]:
            action = "verify_reference"
            reason = "未匹配到种子论文标题，需要核验参考文献"
        elif left.rstrip().endswith(";") or right.lstrip().startswith(";"):
            action = "hold_attribution"
            reason = "疑似多篇并列引用，暂不归因于单篇论文"
        else:
            action = "review_context"
            reason = "命中引用标记和标题，仍需核验语境"
        result["decisions"].append(dict(context_id=item["id"], reason=reason,
                                        action=action, trigger=marker))
    return result
