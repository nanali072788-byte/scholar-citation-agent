"""Compare one OpenAlex sample against S2 citing works and metadata."""
import os
from urllib.parse import quote

from ..storage import event, save
from .http import FetchError

API = "https://api.semanticscholar.org/graph/v1/paper/"


def doi(value):
    return (value or "").strip().lower().removeprefix("https://doi.org/")


def lookups(bundle):
    """Ordered S2 paper identifiers: DOI first, arXiv fallback for unindexed DOIs."""
    seed = bundle["seed"]
    ids = []
    target = doi(seed.get("doi"))
    if target:
        ids.append("DOI:" + quote(target, safe="/"))
    if seed.get("arxiv_id"):
        ids.append("ARXIV:" + seed["arxiv_id"])
    return ids


def find_paper(client, ids, key):
    """Return (paper_id, metadata) for the first identifier S2 knows."""
    for paper_id in ids:
        try:
            meta = client.get(API + paper_id, {"fields": "title,year,publicationDate"},
                              headers={"x-api-key": key})
            return paper_id, meta
        except FetchError as error:
            if str(error) != "http_404" or paper_id == ids[-1]:
                raise
    raise FetchError("missing_identifier")


def add_target_year(bundle, year):
    """Keep S2's publication year as an alternate citation year when it differs."""
    seed = bundle["seed"]
    if isinstance(year, int) and year and year != seed.get("year"):
        alternate = seed.setdefault("alternate_years", [])
        if year not in alternate:
            alternate.append(year)


def crosscheck(client, folder, bundle):
    key = os.getenv("S2_API_KEY")
    summary = bundle["coverage"]["s2"] = {}
    ids = lookups(bundle)
    if not key:
        summary["status"] = "missing_key"
    elif not ids:
        summary["status"] = "missing_doi"
    else:
        try:
            paper_id, meta = find_paper(client, ids, key)
            summary["lookup"] = paper_id.split(":", 1)[0].lower()
            if isinstance(meta, dict):
                save(folder / "raw/s2_paper.json", meta)
                summary["target_year"] = meta.get("year")
                add_target_year(bundle, meta.get("year"))
            try:
                response = client.get(API + paper_id + "/citations",
                                      {"limit": 1000, "fields": "externalIds,title,contexts,intents,isInfluential"},
                                      headers={"x-api-key": key})
            except FetchError as error:
                if str(error) != "http_404":
                    raise
                summary.update(status="ok", fetched=0, unique_dois=0, matched=0, has_more=False)
                event(folder, "s2_check", **summary)
                return
            if not isinstance(response.get("data"), list):
                raise FetchError("invalid_response")
            save(folder / "raw/s2_citations.json", response)
            authors = {}
            dois = set()
            for entry in response["data"]:
                paper = entry.get("citingPaper") or {}
                if not paper.get("paperId"):
                    continue
                hint = dict(
                    paperId=paper["paperId"],
                    contexts=[text.strip()[:600] for text in (entry.get("contexts") or [])
                              if isinstance(text, str) and text.strip()][:5],
                    intents=list(entry.get("intents") or []),
                    isInfluential=bool(entry.get("isInfluential")),
                )
                external = paper.get("externalIds") or {}
                identifier = doi(external.get("DOI"))
                if identifier:
                    authors["doi:" + identifier] = hint
                    dois.add(identifier)
                arxiv = (external.get("ArXiv") or "").strip().lower()
                if arxiv:
                    authors["arxiv:" + arxiv] = hint
            matched = 0
            with_contexts = 0
            for row in bundle["citing"]:
                keys = []
                identifier = doi(row.get("doi"))
                if identifier:
                    keys.append("doi:" + identifier)
                    if identifier.startswith("10.48550/arxiv."):
                        keys.append("arxiv:" + identifier.removeprefix("10.48550/arxiv."))
                if row.get("arxiv_id"):
                    keys.append("arxiv:" + row["arxiv_id"].lower())
                hint = next((authors[key] for key in keys if key in authors), None)
                if hint:
                    row["s2_paper_id"] = hint["paperId"]
                    matched += 1
                    if hint["contexts"]:
                        row["s2_contexts"] = hint["contexts"]
                        with_contexts += 1
                    if hint["intents"]:
                        row["s2_intents"] = hint["intents"]
                    if hint["isInfluential"]:
                        row["s2_is_influential"] = True
            summary.update(status="ok", fetched=len(response["data"]), unique_dois=len(dois),
                           matched=matched, with_contexts=with_contexts,
                           has_more=response.get("next") is not None)
        except FetchError as error:
            summary.update(status="unavailable", error=str(error))
    event(folder, "s2_check", **summary)
