"""C: 联调预览，后续可接入评测与可视化。"""


def render(data):
    contexts = {c["id"]: c for c in data["contexts"]}
    papers = {p["id"]: p for p in data["citing"]}
    lines = ["# 引用核查联调预览", "", data["seed"]["title"], "",
             f"索引返回总数 {data['coverage']['index_total']}，本批获取 {len(papers)} 篇，"
             f"已核对 PDF 首页 {data['coverage'].get('pdf_checked', 0)} 篇。", ""]
    for d in data["decisions"]:
        c = contexts[d["context_id"]]
        p = papers[c["citing_id"]]
        lines.extend([f"## {p['title']}", "",
                      f"[PDF 第 {c['page']} 页]({p['checked_url']}#page={c['page']})",
                      "", "> " + c["snippet"], "", d["action"] + " · " + d["reason"], ""])
    lines.append(f"已确认的证据条数为 {len(data['evidence'])}。未核查的论文不参与判断。")
    return "\n".join(lines)
