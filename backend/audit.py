"""Offline replay of the same citation pool, with page checks and a before/after ledger."""
import argparse
import csv
import hashlib
import logging
from pathlib import Path

from pypdf import PdfReader

from .collect import summarize
from .schemas import Bundle
from .storage import CACHE, event, load, new_run, now, save
from .tools.pdf import citation_status, inspect_pages, normalize, public_url


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(hit, pages):
    """Offsets in the original v1 exports were embedded in the context ID."""
    page = hit["page"]
    if not 1 <= page <= len(pages):
        return False
    text = normalize(pages[page-1])
    pos = int(hit["id"].rsplit("-", 1)[1])
    if hit["id"] != f"{hit['citing_id']}-p{page}-{pos}":
        return False
    if not text.startswith(hit["marker"], pos):
        return False
    offset = hit.get("snippet_offset")
    if offset is None:
        left = max(0, pos-350)
        expected = text[left:pos+len(hit["marker"])+200].strip()
        return hit["snippet"] == expected
    return (0 <= offset <= pos and hit["snippet"].startswith(hit["marker"], offset)
            and text.startswith(hit["snippet"], pos-offset))


def replay(source, parsed=None):
    old = load(source / "bundle.json")
    data = load(source / "metadata.json")
    Bundle.model_validate(old)
    baseline = {p["id"]: p for p in old["citing"]}
    if data["seed"]["id"] != old["seed"]["id"] or set(baseline) != {p["id"] for p in data["citing"]}:
        raise ValueError("采集输入与基准不一致")
    out = new_run()
    print(out, flush=True)
    meta = dict(source=source.name, replayed_at=now(), seed=data["seed"]["id"],
                source_hashes={f: digest(source / f) for f in ("metadata.json", "bundle.json")})
    save(out / "input.json", meta)
    data["replay"] = meta
    save(out / "metadata.json", data)
    ledger = []
    attempted = 0
    for row in data["citing"]:
        wid = row["id"]
        prior = baseline[wid]
        url = public_url(row["pdf_url"])
        if not url:
            row["status"] = "unsupported_source" if row["pdf_url"] else "no_link"
        else:
            pdf = CACHE / (hashlib.sha256(url.encode()).hexdigest() + ".pdf")
            if not pdf.is_file():
                raise FileNotFoundError(f"缺少缓存 {wid}: {pdf}")
            attempted += 1
            checksum = digest(pdf)
            if prior.get("sha256", checksum) != checksum:
                raise ValueError(f"基准 PDF 版本不同 {wid}")
            if parsed:
                record = load(parsed / (wid + ".json"))
                if checksum != record["sha256"]:
                    raise ValueError(f"解析缓存版本不同 {wid}")
                pages = record["pages"]
            else:
                pages = [p.extract_text() or "" for p in PdfReader(pdf).pages]
            save(out / "parsed" / (wid + ".json"), dict(sha256=checksum, url=url, pages=pages))
            row.update(attempted_url=url, cached=True)
            try:
                hits = inspect_pages(row, data["seed"], pages, checksum, url)
                row["status"] = citation_status(row, hits)
            except ValueError as exc:
                if str(exc) not in ("title_mismatch", "no_text"):
                    raise
                row.update(status="parse_failed", error=str(exc))
                hits = []
            previous = {h["id"]: h for h in old["contexts"] if h["citing_id"] == wid}
            current = {h["id"]: h for h in hits}
            conflicts = {h["id"]: h for h in row.get("excluded", [])}
            for h in [*previous.values(), *hits]:
                if not verify(h, pages):
                    raise ValueError(f"页码、原文或坐标未通过复核 {h['id']}")
            for key in sorted(previous.keys() | current.keys()):
                hit = current.get(key) or previous[key]
                detail = conflicts.get(key, hit)
                ledger.append(dict(seed=data["seed"]["id"], citing=wid, context_id=key,
                                   prior_status=prior["status"], original=key in previous,
                                   retained=key in current, page=hit["page"], marker=hit["marker"],
                                   reason=detail.get("reason", detail.get("binding", "review")),
                                   reference=detail.get("expected", detail.get("reference_label", "")),
                                   ref_pages=detail.get("reference_page") or hit.get("title_pages"),
                                   url=url, sha256=checksum))
            data["contexts"].extend(hits)
            for item in conflicts.values():
                event(out, "excluded", citing_id=wid, **item)
        event(out, "pdf", citing_id=wid, previous=prior["status"], status=row["status"])
    summarize(data, attempted)
    Bundle.model_validate(data)
    if ledger:
        with (out / "audit.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(ledger[0]))
            writer.writeheader()
            writer.writerows(ledger)
    coverage = data["coverage"]
    if sum(x["original"] for x in ledger) != len(old["contexts"]):
        raise ValueError("部分原始片段未进入核验清单")
    coverage.update(original_verified=sum(x["original"] for x in ledger),
                    original_retained=sum(x["original"] and x["retained"] for x in ledger))
    save(out / "coverage.json", coverage)
    save(out / "bundle.json", data)
    event(out, "finished", **coverage)
    print(coverage)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--parsed", type=Path, help="可选，复用本地按论文 ID 索引的解析缓存")
    args = parser.parse_args()
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    for folder in args.sources:
        replay(folder, args.parsed)
