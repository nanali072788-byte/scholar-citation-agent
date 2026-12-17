"""采集一篇种子论文的后续引用，按预算核对公开全文。"""
import argparse
from collections import Counter

from dotenv import load_dotenv

from .schemas import Bundle
from .storage import ROOT, event, load, new_run, now, save
from .tools.http import Client, FetchError
from .tools.openalex import OpenAlex
from .tools.semantic_scholar import crosscheck
from .tools.pdf import citation_status, download, inspect_pdf, public_url


def scan(bundle, folder, client, budget, marker=None):
    attempted = 0
    for row in bundle["citing"]:
        url = public_url(row["pdf_url"])
        if not row["pdf_url"]:
            row["status"] = "no_link"
        elif not url:
            row["status"] = "unsupported_source"
        elif attempted >= budget:
            row["status"] = "outside_budget"
        else:
            attempted += 1
            row["attempted_url"] = url
            try:
                path, cached = download(client, url)
                row["cached"] = cached
                hits = inspect_pdf(row, bundle["seed"], path, url, marker,
                                   folder / "parsed" / (row["id"] + ".json"))
                bundle["contexts"].extend(hits)
                row["status"] = citation_status(row, hits)
            except FetchError as exc:
                row.update(status="download_failed", error=str(exc))
            except Exception as exc:
                # Malformed PDFs may raise different library errors. Isolate each paper.
                message = str(exc) if str(exc) in {"title_mismatch", "no_text", "missing_seed_metadata"} else type(exc).__name__
                row.update(status="parse_failed", error=message)
        for conflict in row.get("excluded", []):
            event(folder, "excluded", citing_id=row["id"], **conflict)
        event(folder, "pdf", citing_id=row["id"], status=row["status"],
              error=row.get("error"), cached=row.get("cached"))
    summarize(bundle, attempted)


def summarize(bundle, attempted):
    counts = Counter(row["status"] for row in bundle["citing"])
    bundle["coverage"]["bindings"] = dict(Counter(
        ctx.get("binding", "needs_review") for ctx in bundle["contexts"]))
    bundle["coverage"]["excluded_markers"] = sum(len(p.get("excluded", [])) for p in bundle["citing"])
    ready = [c for c in bundle["contexts"] if c.get("binding") in {"reference_number", "title_year"}]
    bundle["coverage"]["linked_markers"] = len(ready)
    bundle["coverage"]["papers_with_links"] = len({c["citing_id"] for c in ready})
    bundle["coverage"].update(pdf_attempted=attempted,
                              pdf_checked=sum(1 for row in bundle["citing"] if row.get("checked_url")),
                              papers_with_hits=counts["matched"], marker_hits=len(bundle["contexts"]),
                              statuses=dict(counts))


def collect(folder, scholar, work, limit, budget, marker=None, *, s2=False):
    save(folder / "input.json", dict(scholar=scholar, work=work, limit=limit, pdf_limit=budget,
                                     marker=marker, s2=s2, sort="cited_by_count:desc"))
    client = Client()
    seed, total, citing = OpenAlex(client, folder).citations(scholar, work, limit)
    data = dict(schema_version=1, retrieved_at=now(), scholar=scholar, seed=seed, citing=citing,
                coverage=dict(index_total=total, fetched=len(citing),
                              pdf_links=sum(bool(p["pdf_url"]) for p in citing)),
                contexts=[], evidence=[], decisions=[])
    if s2:
        crosscheck(client, folder, data)
    save(folder / "metadata.json", data)
    scan(data, folder, client, budget, marker)
    Bundle.model_validate(data)
    save(folder / "coverage.json", data["coverage"])
    save(folder / "bundle.json", data)
    event(folder, "finished", **data["coverage"])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s2", action="store_true", help="用 Semantic Scholar 交叉核对 DOI")
    parser.add_argument("--work", help="OpenAlex 作品 ID，默认使用配置中的示例 DOI")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--pdf-limit", type=int, default=3, help="最多尝试的 PDF 数量，0 表示只抓元数据")
    parser.add_argument("--marker", help="指定正文标记，默认根据首作者与年份生成")
    args = parser.parse_args()
    if args.work and not (args.work.startswith("W") and args.work[1:].isdigit()):
        parser.error("作品 ID 形如 W2243491634")
    if not (1 <= args.limit <= 100 and 0 <= args.pdf_limit <= 100):
        parser.error("limit 范围 1 到 100，pdf-limit 范围 0 到 100")
    if args.marker is not None and not args.marker.strip():
        parser.error("引用标记不能为空")
    load_dotenv(ROOT / ".env", interpolate=False)
    folder = new_run()
    print(folder, flush=True)
    try:
        result = collect(folder, load(ROOT / "config/scholar.json"), args.work,
                         args.limit, args.pdf_limit, args.marker, s2=args.s2)
    except (FetchError, ValueError) as exc:
        event(folder, "failed", error=str(exc))
        raise SystemExit(str(exc)) from None
    print(result["coverage"])


if __name__ == "__main__":
    main()
