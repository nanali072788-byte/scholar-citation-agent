"""Compute aggregate, non-gold checks for the local, reviewed HTML audit.

No predictions, claims or extracted text are copied to the public dashboard.
"""
import hashlib
import html
import re
import unicodedata
from collections import Counter
from pathlib import Path


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r'[\s\u00ad\u2010\u2011|\-]', '', text.replace("“", '"').replace("”", '"'))


def summarize(path, lock, repo):
    import pymupdf
    source = Path(path).read_text(encoding="utf8")
    items = {item["item_index"]: item["locked_material"] for item in lock["items"]}
    readable = {i for i, m in items.items() if m["readable_for_annotation"] and m["access_status"] == "ok"}
    pages, seen = set(), set()
    counts = Counter()
    actions = Counter()
    papers = source.split('<details class="paper"')[1:]
    for part in papers:
        index = int(re.search(r'id="p(\d+)"', part)[1])
        if index not in readable or index in seen:
            raise ValueError("Duplicate or unavailable review item")
        seen.add(index)
        m = items[index]
        filename = m["cache_filename"]
        pdf = Path(repo) / filename
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if digest != m["content_sha256"] or digest not in part or filename not in part:
            raise ValueError(f"Locked PDF mismatch at {index}")
        pending = 'class="stamp">待仲裁' in part
        zero = 'class="stamp">未绑定' in part
        counts["pending"] += pending
        counts["unbound"] += zero
        with pymupdf.open(pdf) as doc:
            if len(doc) != m["page_count"]:
                raise ValueError("Locked page count mismatch")
            for segment in part.split('<section>')[1:]:
                segment = segment.split('</section>')[0]
                counts["segments"] += 1
                quotes = re.findall(r'<blockquote><a [^>]*href="([^"]+)#page=(\d+)">[^<]*</a>(.*?)</blockquote>', segment, re.S)
                if not quotes or len(quotes) != segment.count('<blockquote>'):
                    raise ValueError(f"Invalid excerpt in {index}")
                for href, number, text in quotes:
                    n = int(number)
                    if not href.endswith('/'+filename) or not 1 <= n <= len(doc):
                        raise ValueError(f"Invalid page link in {index}")
                    pages.add((index, n))
                    counts["excerpts"] += 1
                    needle = normalize(html.unescape(text))
                    if needle and needle in normalize(doc[n-1].get_text()):
                        counts["matched"] += 1
                if '<dl>' in segment:
                    fields = dict(re.findall(r'<dt>(.*?)</dt><dd><code>(.*?)</code></dd>', segment))
                    if len(fields) != 6 or zero:
                        raise ValueError(f"Invalid review fields at {index}")
                    counts["judgments"] += 1
                    if not pending:
                        actions[fields['action / sentiment'].split(' / ')[0]] += 1
    if seen != readable:
        raise ValueError("Audit does not cover all readable locked materials")
    return dict(counts, total=len(items), readable=len(seen), pages=len(pages), actions=actions)
