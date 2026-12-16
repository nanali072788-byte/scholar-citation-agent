"""提取首页匹配的 PDF，并定位作者年份式与数字编号式引用候选。"""
import bisect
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


def compact(text):
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


ENTRY_LINE = re.compile(r"(?:^|\n)\[(\d{1,3})\] ")
ANCHOR = re.compile(r"\[(\d{1,3}(?:\s*[-,;–—]\s*\d{1,3})*)\]")


def expand_numbers(spec):
    """Expand '31, 32-34' style citation labels into a set of integers."""
    numbers = set()
    for token in re.split(r"[,;]", spec):
        bounds = [part for part in re.split(r"\s*[-–—]\s*", token.strip()) if part]
        if not all(bound.isdigit() for bound in bounds) or not bounds:
            continue
        if len(bounds) == 1:
            numbers.add(int(bounds[0]))
        elif len(bounds) == 2:
            low, high = int(bounds[0]), int(bounds[1])
            if 0 < low <= high and high - low <= 100:
                numbers.update(range(low, high + 1))
    return numbers


def locate_numeric(pages, seed, citing_id):
    """Resolve bracket-number citations [n] through the reference entry citing the target."""
    line_pages = []
    for page in pages:
        page = re.sub(r"(?<=\w)-\s*\n(?=\w)", "", page)
        line_pages.append("\n".join(" ".join(line.split()) for line in page.splitlines() if line.strip()))
    offsets, position = [], 0
    for text in line_pages:
        offsets.append(position)
        position += len(text) + 1
    doc = "\n".join(line_pages)

    title_key = compact(seed.get("title"))
    arxiv = (seed.get("arxiv_id") or "").lower()
    target_doi = (seed.get("doi") or "").lower().removeprefix("https://doi.org/")
    numbers, entry_spans = [], []
    entries = list(ENTRY_LINE.finditer(doc))
    for index, match in enumerate(entries):
        start = match.end()
        end = entries[index + 1].start() if index + 1 < len(entries) else len(doc)
        entry = doc[start:end]
        entry_key = compact(entry)
        if not entry_key:
            continue
        matched = ((len(title_key) >= 16 and title_key in entry_key)
                   or (arxiv and arxiv in entry.lower())
                   or (target_doi and target_doi in entry.lower()))
        if matched:
            number = int(match.group(1))
            if number not in numbers:
                numbers.append(number)
            entry_spans.append((match.start(), end))
    if not numbers:
        return []

    targets = set(numbers)
    texts = [normalize(page) for page in pages]
    exact = re.compile(re.escape(seed["title"]) + r"(?=[.,;”\"：。]|$)", re.IGNORECASE)
    refs = [n for n, text in enumerate(texts, 1) if seed.get("title") and exact.search(text)]
    hits = []
    for match in ANCHOR.finditer(doc):
        if any(start <= match.start() < end for start, end in entry_spans):
            continue
        if not expand_numbers(match.group(1)) & targets:
            continue
        index = bisect.bisect_right(offsets, match.start()) - 1
        local = match.start() - offsets[index]
        flat = line_pages[index].replace("\n", " ")
        hits.append(dict(id=f"{citing_id}-p{index + 1}-{local}", citing_id=citing_id,
                         page=index + 1, marker=match.group(), title_pages=refs,
                         snippet=flat[max(0, local - 350):local + len(match.group()) + 200].strip(),
                         style="numeric", reference_numbers=numbers))
    return hits


def citation_status(row, hits):
    """Distinguish located citations, unmatched mentions, and unsupported citation edges."""
    if hits:
        return "matched"
    check = row.get("citation_check") or {}
    if check.get("title_in_text") is False:
        return "unverified_edge"
    return "no_marker"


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
        style = "author-year" if matches else None
        if not matches:
            matches = locate_numeric(pages, seed, row["id"])
            if matches:
                style = "numeric"
        check = dict(style=style, title_in_text=True)
        if not matches:
            title_key = compact(seed.get("title"))
            text_key = compact(" ".join(normalize(page) for page in pages))
            check["title_in_text"] = len(title_key) >= 16 and title_key in text_key
        row["citation_check"] = check
    row.update(checked_url=url, sha256=digest)
    return matches
