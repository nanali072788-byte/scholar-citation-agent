"""Adapt the frozen Agent run and (optionally) render verified PDF pages for CiteAtlas."""
from collections import defaultdict
from urllib.parse import quote
import os
import unicodedata

from evaluation.analyze import SNAP, TARGETS, OUT, read, pick, selection_disclosure
from frontend.cache_sources import index


SHOWCASE_REPORTS = {name: OUT / "v5-final" / name for name in ("report.html", "report.pdf")}


def relative(path, output):
    return quote(os.path.relpath(path, output.parent), safe="/.-_")


def enrich(result, output):
    raw = read(SNAP / "evidence.json")
    inputs = read(SNAP / "input.json")["contract"]
    manifest = read(SNAP / "manifest.json")
    selection = read(SNAP / "selection.json")["selection_plan"]
    events = read(SNAP / "events.json")["events"]
    sel_meta = pick(selection, "exploratory_disclosure", "index_total", "evaluated_prefix_count",
                    "confirmed_count", "held_ambiguous_count", "direction_selections")
    sel_meta["exploratory_disclosure"] = selection_disclosure(selection)
    result["run"] = {
        "model": manifest["effective_model_name"], "used": manifest["budget_used"],
        "scope": inputs["scope"], "budget": inputs["budget"],
        "scholar": pick(inputs["scholar_seed"], "candidate_author_id", "profile", "affiliation"),
        "selection": sel_meta,
        "events": [pick(e, "sequence", "edge_id", "source", "action", "reason", "cost",
                        "result_ids", "stop_reason", "gap", "judgment_delta") for e in events],
        "authors": {TARGETS[w["work_id"]]: w["authors"] for w in raw["works"] if w["work_id"] in TARGETS},
        "files": {name: relative(SNAP / name, output) for name in (
            "input.json", "events.json", "selection.json", "coverage.json",
            "impact.json", "exploration.json", "acquisition.json", "ecosystem.json",
            "evidence_table.csv", "evidence.json", "manifest.json") if (SNAP / name).is_file()},
    }
    for name, path in SHOWCASE_REPORTS.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        result["run"]["files"][name] = relative(path, output)
    for e in raw["evidence"]:
        result["evidence"][e["evidence_id"]].update(pick(e, "work_id", "locator", "content_sha256"))
    for row in result["rows"]:
        row["dates"] = [k for k, e in result["evidence"].items()
                        if e["work_id"] == row["wid"] and e["kind"] == "date"]
    # Isolate follow-up acquisition logs from the frozen evidence and claim counts.
    pending = {row["wid"]: row for row in result["rows"] if row["access"] != "ok"}
    for path in sorted((OUT / "evaluation").glob("retry-*.json")):
        log = read(path)
        if log.get("snapshot") != SNAP.name or log.get("mode") != "direct_retry":
            continue
        for entry in log["rows"]:
            row = pending.get(entry["work_id"])
            if not row or entry["original"] != row["access"] or entry["status"] == "skipped":
                continue
            row.setdefault("retries", []).append({
                "date": log["checked_at"][:10], "status": entry["status"],
                "http": entry.get("attempt", {}).get("http_status"),
                "identity": entry.get("identity"), "binding": entry.get("binding"),
                "limit": entry.get("limit_mib", 25),
            })
    return raw["evidence"]


def compact(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def page_map(page):
    # Retain the position of each character in a punctuation-free search index.
    chars, boxes = [], []
    for block in page.get_text("rawdict", flags=0)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                for ch in span["chars"]:
                    for c in compact(ch["c"]):
                        chars.append(c)
                        boxes.append(ch["bbox"])
    return "".join(chars), boxes, page.rect.width, page.rect.height


def rectangles(mapping, excerpt):
    text, boxes, width, height = mapping
    needle = compact(excerpt)
    if not needle:
        return []
    # Highlight only unique consecutive text. Tables/columns can change reading order.
    hits = set()
    for start in range(0, len(needle), 10):
        part = needle[start:start + 24]
        if len(part) < min(14, len(needle)):
            continue
        pos = text.find(part)
        if pos >= 0 and text.find(part, pos + 1) < 0:
            hits.update(range(pos, pos + len(part)))
    rects = []
    for idx in sorted(hits):
        x, y, r, b = boxes[idx]
        if rects and abs(rects[-1][1] - y) < 3 and -3 < x - rects[-1][2] < 14:
            rects[-1][2] = max(rects[-1][2], r)
            rects[-1][3] = max(rects[-1][3], b)
        else:
            rects.append([x, y, r, b])
    return [[round(z * 100, 3) for z in (x/width, y/height, (r-x)/width, (b-y)/height)]
            for x, y, r, b in rects]


def add_pages(output, raw, result, groups):
    import pymupdf
    from agent.audit import parse_pdf_full_document, verify_pdf_evidence_against_doc
    from agent.contracts import Evidence

    directory = output.parent / (output.stem + "-pages")
    directory.mkdir(exist_ok=True, parents=True)
    cache = index()
    wanted = defaultdict(list)
    for item in raw:
        if item["content_sha256"] and item["locator"]["page"]:
            rec = result["evidence"][item["evidence_id"]]
            wanted[item["content_sha256"]].append((rec, item))
    for group in groups:
        for paper in group["papers"]:
            for snippet in paper["snippets"]:
                wanted[paper["sha256"]].append((snippet, None))
    for sha, entries in wanted.items():
        if sha not in cache:
            continue
        path = cache[sha]
        doc = None
        if any(item and item["locator"]["kind"] == "pdf_char_range" for _, item in entries):
            doc = parse_pdf_full_document(path, expected_content_sha256=sha)
        mapped = {}
        with pymupdf.open(path) as pdf:
            for rec, item in entries:
                page = rec["page"]
                if not 1 <= page <= len(pdf):
                    continue
                info = {"pdf": relative(path, output), "page": page}
                if item and item["locator"]["kind"] == "pdf_char_range":
                    failure = verify_pdf_evidence_against_doc(Evidence.model_validate(item), doc)
                    if failure:
                        raise ValueError(str(failure))
                    loc = item["locator"]
                    text = doc.page_by_num(page).normalized_page_text
                    start, end = loc["char_start"], loc["char_end"]
                    info.update(verified=True, before=text[max(0, start-225):start], after=text[end:end+225])
                image = directory / f"{sha}-{page}.jpg"
                if page not in mapped:
                    src = pdf[page-1]
                    if not image.exists():
                        src.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(image, jpg_quality=84)
                    mapped[page] = page_map(src)
                info["image"] = relative(image, output)
                info["rects"] = rectangles(mapped[page], rec["quote"] if item else rec["snippet"])
                rec["view"] = info
    print("Local previews", sum("view" in r for entries in wanted.values() for r, _ in entries))
