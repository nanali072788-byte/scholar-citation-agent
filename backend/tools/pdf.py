"""提取首页匹配的 PDF，并定位作者年份式引用候选。"""
import hashlib
import re
from pathlib import Path
from urllib.parse import urlsplit

from pypdf import PdfReader

from ..storage import CACHE, save


def public_url(url):
    """仅自动下载可识别的公开论文链接，不跟随重定向。"""
    if not url:
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme != "https":
        return None
    if parts.netloc in {"www.aclweb.org", "aclweb.org", "aclanthology.org"}:
        match = re.fullmatch(r"/(?:anthology/)?([A-Za-z0-9._-]+)\.pdf", parts.path)
        if match:
            return f"https://aclanthology.org/{match[1]}.pdf"
    if parts.netloc == "arxiv.org" and re.fullmatch(r"/pdf/\d{4}\.\d{4,5}(v\d+)?(\.pdf)?", parts.path):
        return "https://arxiv.org" + parts.path
    return None


def download(client, url, cache=CACHE):
    if not url or public_url(url) != url:
        raise ValueError("unsupported_pdf_url")
    path = cache / (hashlib.sha256(url.encode()).hexdigest() + ".pdf")
    if path.is_file() and path.read_bytes().startswith(b"%PDF-"):
        return path, True
    content = client.get(url, pdf=True)
    cache.mkdir(exist_ok=True, parents=True)
    path.write_bytes(content)
    return path, False


def normalize(text):
    return " ".join(re.sub(r"(?<=\w)-\s*\n(?=\w)", "", text).split())


def seed_years(seed):
    """Years a citing paper may use for the seed, e.g. venue year and preprint year."""
    years = [seed["year"]] if seed.get("year") else []
    for extra in seed.get("alternate_years") or []:
        if isinstance(extra, int) and extra not in years:
            years.append(extra)
    return years


def marker_pattern(seed):
    names = seed["authors"]
    years = seed_years(seed)
    if not names or not all(name.strip() for name in names[:2]) or not years:
        raise ValueError("missing_seed_metadata")
    author = re.escape(names[0].split()[-1])
    if len(names) >= 3:
        author += r"\s+et\s+al\.?"
    elif len(names) == 2:
        author += r"\s+(?:and|&)\s+" + re.escape(names[1].split()[-1])
    year = "(?:" + "|".join(str(y) for y in years) + ")"
    return re.compile(r"\b" + author + r",?\s*\(?" + year + r"[a-z]?\b")


def locate(pages, marker, title, citing_id):
    texts = [normalize(page) for page in pages]
    # Avoid treating a longer paper title with the same prefix as the target.
    exact = re.compile(re.escape(title) + r"(?=[.,;”\"：。]|$)", re.IGNORECASE)
    refs = [n for n, text in enumerate(texts, 1) if title and exact.search(text)]
    pattern = re.compile(re.escape(marker)) if isinstance(marker, str) else marker
    if not pattern.pattern:
        raise ValueError("empty_marker")
    matches = []
    for n, text in enumerate(texts, 1):
        for hit in pattern.finditer(text):
            matches.append(dict(id=f"{citing_id}-p{n}-{hit.start()}", citing_id=citing_id,
                                page=n, marker=hit.group(), title_pages=refs,
                                snippet=text[max(0, hit.start()-350):hit.end()+200].strip()))
    return matches


def resolve_suffixes(pages, seed, matches):
    """Only filter when one unambiguous year label directly precedes the full title."""
    year = "(?:" + "|".join(str(y) for y in seed_years(seed)) + ")"
    reference = re.compile(r"\b(" + year + r"[a-z])\)?\.\s+" + re.escape(seed["title"])
                           + r"(?=[.,;”\"]|$)", re.IGNORECASE)
    labels = {label.lower() for page in pages for label in reference.findall(normalize(page))}
    kept, excluded = [], []
    for hit in matches:
        label = re.search(year + r"[a-z]$", hit["marker"])
        if label and len(labels) == 1 and label.group() not in labels:
            excluded.append(dict(page=hit["page"], marker=hit["marker"], id=hit["id"],
                                 reason="reference_suffix_conflict", expected=next(iter(labels))))
        else:
            kept.append(hit)
    return kept, excluded


def inspect_pdf(row, seed, pdf: Path, url, marker=None, archive=None):
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    reader = PdfReader(pdf)
    pages = [page.extract_text() or "" for page in reader.pages]
    if not pages or not any(p.strip() for p in pages):
        raise ValueError("no_text")
    if archive:
        save(archive, dict(sha256=digest, url=url, pages=pages))
    words = re.findall(r"\w+", row["title"].lower())
    first = "".join(re.findall(r"\w+", normalize(pages[0]).lower()))
    if not words or "".join(words) not in first:
        raise ValueError("title_mismatch")
    pattern = marker if marker is not None else marker_pattern(seed)
    matches = locate(pages, pattern, seed["title"], row["id"])
    if marker is None:
        matches, excluded = resolve_suffixes(pages, seed, matches)
        if excluded:
            row["excluded"] = excluded
    row.update(checked_url=url, sha256=digest)
    return matches
