"""Build a local evidence ledger from replay folders, without network requests."""
import argparse
import hashlib
import html
import os
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from .storage import CACHE, RUNS, load
from .tools.pdf import normalize


def pdf_link(folder, row, page):
    url = row["checked_url"]
    path = CACHE / (hashlib.sha256(url.encode()).hexdigest() + ".pdf")
    if path.is_file():
        url = quote(Path(os.path.relpath(path, folder)).as_posix())
    return f'<a href="{html.escape(url, quote=True)}#page={page}" target="_blank">第 {page} 页 ↗</a>'


def build(folders, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    rows = []
    for folder in folders:
        data = load(folder / "bundle.json")
        seed = data["seed"]
        for paper in data["citing"]:
            wid = paper["id"]
            hits = [h for h in data["contexts"] if h["citing_id"] == wid]
            excluded = paper.get("excluded", [])
            if not hits and not excluded:
                continue
            doc = load(folder / "parsed" / (wid + ".json"))
            if doc["sha256"] != paper["sha256"]:
                raise ValueError("页面与 PDF 版本不一致")
            cached = CACHE / (hashlib.sha256(paper["checked_url"].encode()).hexdigest() + ".pdf")
            if cached.is_file() and hashlib.sha256(cached.read_bytes()).hexdigest() != doc["sha256"]:
                raise ValueError("缓存已替换，请重新核对页码")
            for hit in hits + excluded:
                status = ("排除" if "reason" in hit else
                          "待核" if hit["binding"] == "needs_review" else "关联")
                counts[status] += 1
                page = hit["page"]
                start = int(hit["id"].rsplit("-", 1)[1])
                text = normalize(doc["pages"][page - 1])
                marker = hit["marker"]
                if not text.startswith(marker, start):
                    raise ValueError(hit["id"])
                end = start + len(marker)
                excerpt = (html.escape(text[max(start-74, 0):start]) + "<mark>" +
                           html.escape(marker) + "</mark>" + html.escape(text[end:end+62]))
                refs = hit.get("title_pages") or []
                if hit.get("reference_page"):
                    refs = [hit["reference_page"]]
                reason = {"reference_suffix_conflict": "同年后缀冲突", "bibliography_entry": "文末条目",
                          "competing_reference": "邻近名称对应其他条目", "title_year": "标题与年份",
                          "needs_review": "年份或条目待复核", "reference_number": "参考文献编号"}
                label = hit.get("expected") or hit.get("reference_label") or str(hit.get("reference_numbers", ""))
                rule = reason[hit.get("reason") or hit["binding"]]
                case = wid == "W4409051416" and seed["id"] == "W4412945617"
                rows.append((not case, wid, page, start,
                    f'<tr data-case="{int(case)}" data-state="{status}"><td><b>{status}</b><br>{rule}<br>'
                    f'{html.escape(label)}</td><td>{html.escape(paper["title"])}<br><small>引用目标 · '
                    f'{html.escape(seed["title"].split(":")[0])}</small></td><td>{excerpt}</td>'
                    f'<td>{pdf_link(target.parent, paper, page)}</td><td>'
                    + " ".join(pdf_link(target.parent, paper, p) for p in refs) + "</td></tr>"))
    body = "".join(row[-1] for row in sorted(rows))
    options = "".join(f'<option value="{k}">{k} · {counts[k]}</option>' for k in ("关联", "待核", "排除"))
    target.write_text(HTML.replace("@OPTIONS@", options).replace("@BODY@", body), encoding="utf8")
    print(target, dict(counts))


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>从正文标记到参考文献 · 引用核查</title>
<style>
body{margin:4vw auto;width:92%;max-width:1450px;color:#152f3c;background:#faf9f5;font:16px/1.65 'Microsoft YaHei',sans-serif}
h1{font-size:clamp(26px,3.2vw,48px);letter-spacing:-1px;margin:10px 0}header{border-top:5px solid #147466;padding-top:20px}
small,header>span{color:#526971}header>span{letter-spacing:2px;font-weight:bold}p{max-width:880px}
nav{display:flex;gap:16px;align-items:center;margin:24px 0;flex-wrap:wrap}select,input{padding:10px;background:white;border:1px solid #bccac7;border-radius:5px;font:inherit}
table{width:100%;border-collapse:collapse;text-align:left;font-size:15px}th{background:#153b42;color:white;position:sticky;top:0}
td,th{padding:14px;vertical-align:top}td{border-bottom:1px solid #ccd7d5}td:first-child{width:14%}td:nth-child(2){width:24%}
td:nth-child(3){font:17px/1.5 Georgia,serif;overflow-wrap:anywhere}td:nth-child(n+4){white-space:nowrap}
b,a{color:#006857}mark{background:#c6eddf}tr[data-state=排除] b{color:#9b391e}tr[data-state=排除] mark{background:#f5d9ca}
tr[data-state=待核] mark{background:#ffebb1}a{text-underline-offset:4px}tr:hover{background:#fff}
</style><header><span>上海交通大学 · 俞凯 / 正文引用核查</span>
<h1>9 处 Chen et al.，哪两处指向 F5-TTS？</h1>
<p>Qwen2.5-Omni 的参考文献第 15 页将目标工作列为 2024c。第 7 页的两个后缀分别指向其他工作，第 9 页的五处引用对应 MinMo。第 13 页的两处表格标记与目标条目吻合。引用用途和评价仍需结合全文判断。</p></header>
<nav><select id="scope" aria-label="筛选范围"><option value="case">核查案例 · Qwen2.5-Omni</option>
<option value="all">所有标记</option>@OPTIONS@</select>
<input id="query" aria-label="搜索" placeholder="搜索论文、标记或片段"><strong id="count"></strong></nav>
<table><thead><tr><th>处理依据</th><th>施引论文</th><th>正文附近的原文</th><th>原文</th><th>文献表</th></tr></thead>
<tbody>@BODY@</tbody></table>
<p>页码从 PDF 第 1 页起算。片段已合并换行和断词。优先打开本机缓存，保留本页和 data/cache 的相对路径。筛选“所有标记”含已排除项。</p>
<script>
const scope=document.querySelector('#scope'),query=document.querySelector('#query');
function filterRows(){
 let n=0;
 for(const r of document.querySelectorAll('tbody tr')){
  r.hidden=!(scope.value==='all'||scope.value===r.dataset.state||(scope.value==='case'&&r.dataset.case==='1'))
          || !r.textContent.toLowerCase().includes(query.value.trim().toLowerCase());
  if(!r.hidden)n++;
 }
 document.querySelector('#count').textContent='显示 '+n+' 处';
}
scope.onchange=query.oninput=filterRows;filterRows();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=RUNS / "citation-audit.html")
    args = parser.parse_args()
    build(args.folders, args.out)
