"""提取首页匹配的 PDF，并定位作者年份式与数字编号式引用候选。"""
import bisect
import hashlib
import re
from tempfile import NamedTemporaryFile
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
    if path.is_file():
        with path.open("rb") as stream:
            if stream.read(5) == b"%PDF-":
                return path, True
    content = client.get(url, pdf=True)
    cache.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=cache, delete=False) as temp:
        temp.write(content)
    Path(temp.name).replace(path)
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
    refs = [n for n, text in enumerate(texts, 1) if title_span(text, title)]
    pattern = re.compile(re.escape(marker)) if isinstance(marker, str) else marker
    if not pattern.pattern:
        raise ValueError("empty_marker")
    matches = []
    for n, text in enumerate(texts, 1):
        for hit in pattern.finditer(text):
            begin = max(0, hit.start() - 350)
            if text[begin].isspace():
                begin += 1
            matches.append(dict(id=f"{citing_id}-p{n}-{hit.start()}", citing_id=citing_id,
                                page=n, marker=hit.group(), title_pages=refs, start=hit.start(),
                                end=hit.end(), snippet_offset=hit.start()-begin,
                                snippet=text[begin:hit.end()+200].rstrip()))
    return matches


def title_span(text, title):
    """Map a compact title back to the source while rejecting longer title prefixes."""
    key = compact(title)
    if not key or not text:
        return None
    if key not in compact(text):
        return None
    positions = [i for i, ch in enumerate(text) if ch.isascii() and ch.isalnum()]
    flat = "".join(text[i].lower() for i in positions)
    at = flat.find(key)
    while at >= 0:
        start, end = positions[at], positions[at + len(key) - 1] + 1
        if (not start or not text[start - 1].isalnum()) and re.match(r'\s*(?:[.,;”"：。]|$)', text[end:]):
            return start, end
        at = flat.find(key, at + 1)
    return None


def reference_labels(texts, seed):
    """Support both '2024c. Title' and 'Title. arXiv:..., 2024c.'."""
    years = "|".join(str(y) for y in seed_years(seed))
    labels = {}
    if not years:
        return labels
    for page, text in enumerate(texts, 1):
        span = title_span(text, seed.get("title"))
        if not span:
            continue
        start, end = span
        before = re.search(r"\b((?:" + years + r")[a-z]?)(?:\)\.?|\.)\s*$", text[:start])
        after = re.match(r"[.,]\s*(?:(?:arxiv preprint\s+)?arxiv:\s*(\d{4}\.\d{4,5})"
                         r"(?:v\d+)?\s*,\s*)?((?:" + years + r")[a-z]?)\b",
                         text[end:], re.I)
        if before:
            labels[before[1]] = page
        if after and (not after[1] or not seed.get("arxiv_id") or after[1] == seed["arxiv_id"]):
            labels[after[2].lower()] = page
        venue = re.match(r"\.\s*(?:CoRR|In\s*Proceedings\b[^.]{1,180}(?:pp\.\s*[\d–-]+)?),\s*("
                         + years + r")([a-z]?)\.", text[end:], re.I)
        if venue:
            labels[(venue[1] + venue[2]).lower()] = page
    return labels


def competing_entry(page, seed, label):
    """Require one distinct first-author entry on the target bibliography page."""
    surname = re.escape(seed["authors"][0].split()[-1])
    # Full names or inverted initials. Anchor to a line and a second author.
    start = re.compile(r"(?m)^[ \t]*(?:[A-Z][\w-]+ +" + surname + r", +[A-Z]|"
                       + surname + r", +[A-Z] *\.; +[A-Z])")
    starts = [m.start() for m in start.finditer(page)]
    bounds = starts + [len(page)]
    titles = []
    for i, pos in enumerate(starts):
        entry = normalize(page[pos:bounds[i+1]])
        # Do not consume another entry across a publication year.
        authors = r"^(?:(?!\b(?:19|20)\d{2}[a-z]?\b|\. [A-Z][\w-]+, [A-Z]\.).){5,380}?\."
        year = re.escape(label)
        before = re.match(authors + r" " + year + r"\. ([^.]{10,200})\.", entry)
        after = re.match(authors + r" ([^.]{10,200})\.\s*(?:arXiv preprint arXiv:\d{4}\.\d{4,5}"
                         r"|IEEE Transactions on [^.]{5,120}), " + year + r"\.", entry)
        if before or after:
            title = (before or after)[1]
            if compact(seed["title"]) in compact(title) or compact(title) in compact(seed["title"]):
                return None
            titles.append(title)
    return titles[0] if len(titles) == 1 else None


def resolve_suffixes(pages, seed, matches):
    texts = [normalize(page) for page in pages]
    labels = reference_labels(texts, seed)
    kept, excluded = [], []
    for original in matches:
        hit = original.copy()
        label = re.search(r"\d{4}[a-z]?$", hit["marker"])
        reason = None
        evidence = {}
        text = texts[hit["page"] - 1]
        tail = text[hit["end"]:hit["end"]+450]
        if (hit["start"] > 0 and text[hit["start"]-1] == "[" and tail.startswith("]")
                and title_span(tail, seed["title"])
                and re.search(r"\b" + re.escape(seed["authors"][0].split()[-1]) + r"\b", tail[:90], re.I)):
            excluded.append(dict(page=hit["page"], marker=hit["marker"], id=hit["id"],
                                 reason="bibliography_entry"))
            continue
        if label and len(labels) == 1:
            expected = next(iter(labels))
            hit["reference_label"] = expected
            hit["reference_page"] = labels[expected]
            if label.group() == expected:
                hit["binding"] = "title_year"
            elif len(label.group()) == len(expected) == 5 and label.group()[:4] == expected[:4]:
                reason = "reference_suffix_conflict"
            else:
                # A different publication year alone is insufficient for exclusion.
                # Require the adjacent named system to have its own entry in the bibliography.
                left = texts[hit["page"]-1][:hit["start"]]
                name = re.search(r"\b([A-Z][\w-]{3,})\s*\($", left)
                if name and compact(name[1]) not in compact(seed["title"]):
                    alt = re.compile(r"\b" + re.escape(name[1]) + r":\s+[^.]{5,180},\s*"
                                     + label.group() + r"\.", re.I)
                    if any(alt.search(texts[p-1]) for p in hit["title_pages"]):
                        reason = "competing_reference"
                if label.group()[:4] != expected[:4] and not reason:
                    ref_page = labels[expected]
                    other = competing_entry(pages[ref_page-1], seed, label.group())
                    if other and not (name and compact(name[1]) in compact(seed["title"])):
                        reason = "competing_author_year"
                        evidence = dict(competing_title=other, competing_label=label.group())
                hit["binding"] = "needs_review"
        if reason:
            excluded.append(dict(page=hit["page"], marker=hit["marker"], id=hit["id"],
                                 reason=reason, expected=expected, reference_page=labels[expected], **evidence))
        else:
            hit.setdefault("binding", "needs_review")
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
        matched = ((len(title_key) >= 16 and title_span(entry, seed["title"]))
                   or (arxiv and re.search(r"(?<!\d)" + re.escape(arxiv) + r"(?!\d)", entry.lower()))
                   or (target_doi and re.search(re.escape(target_doi) + r"(?![\w/-])", entry.lower())))
        if matched:
            number = int(match.group(1))
            if number not in numbers:
                numbers.append(number)
            entry_spans.append((match.start(), end))
    if not numbers:
        return []

    targets = set(numbers)
    texts = [normalize(page) for page in pages]
    refs = [n for n, text in enumerate(texts, 1) if title_span(text, seed.get("title"))]
    hits = []
    for match in ANCHOR.finditer(doc):
        if any(start <= match.start() < end for start, end in entry_spans):
            continue
        if not expand_numbers(match.group(1)) & targets:
            continue
        index = bisect.bisect_right(offsets, match.start()) - 1
        local = match.start() - offsets[index]
        flat = texts[index]
        anchor = normalize(match.group())
        if not flat.startswith(anchor, local):
            continue
        begin = max(0, local - 350)
        if flat[begin].isspace():
            begin += 1
        hits.append(dict(id=f"{citing_id}-p{index + 1}-{local}", citing_id=citing_id,
                         page=index + 1, marker=anchor, title_pages=refs,
                         snippet=flat[begin:local + len(match.group()) + 200].rstrip(),
                         snippet_offset=local-begin,
                         start=local, end=local+len(match.group()), binding="reference_number",
                         style="numeric", reference_numbers=sorted(expand_numbers(match.group(1)) & targets)))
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
    return inspect_pages(row, seed, pages, digest, url, marker)


def inspect_pages(row, seed, pages, digest, url, marker=None):
    if not pages or not any(p.strip() for p in pages):
        raise ValueError("no_text")
    title = re.sub(r"\s*\[Review Article\]\s*$", "", row["title"], flags=re.I)
    words = re.findall(r"\w+", title.lower())
    first = "".join(re.findall(r"\w+", normalize(pages[0]).lower()))
    if not words or "".join(words) not in first:
        raise ValueError("title_mismatch")
    if title != row["title"]:
        authors = row.get("authors", [])
        if not authors or not authors[0].strip() or not re.search(
                r"\b" + re.escape(authors[0].split()[-1]) + r"\b", pages[0][:1200], re.I):
            raise ValueError("title_mismatch")
        row["title_check"] = "review_suffix_and_author"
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
        check = dict(style=style, title_in_text=any(title_span(normalize(p), seed["title"]) for p in pages))
        row["citation_check"] = check
    row.update(checked_url=url, sha256=digest)
    return matches
