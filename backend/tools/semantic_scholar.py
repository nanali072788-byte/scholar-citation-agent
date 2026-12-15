"""Compare one OpenAlex sample against the first page of S2 citing works."""
import os
from urllib.parse import quote

from ..storage import event, save
from .http import FetchError


def doi(value):
    return (value or "").strip().lower().removeprefix("https://doi.org/")


def crosscheck(client, folder, bundle):
    target = doi(bundle["seed"].get("doi"))
    key = os.getenv("S2_API_KEY")
    summary = bundle["coverage"]["s2"] = {}
    if not target or not key:
        summary["status"] = "missing_doi" if not target else "missing_key"
    else:
        url = "https://api.semanticscholar.org/graph/v1/paper/DOI:" + quote(target, safe="/") + "/citations"
        try:
            response = client.get(url, {"limit": 100, "fields": "externalIds,title"},
                                  headers={"x-api-key": key})
            if not isinstance(response.get("data"), list):
                raise FetchError("invalid_response")
            save(folder / "raw/s2_citations.json", response)
            ids = {}
            for entry in response["data"]:
                paper = entry.get("citingPaper") or {}
                identifier = doi((paper.get("externalIds") or {}).get("DOI"))
                if identifier and paper.get("paperId"):
                    ids[identifier] = paper["paperId"]
            matched = 0
            for row in bundle["citing"]:
                identifier = doi(row.get("doi"))
                if identifier in ids:
                    row["s2_paper_id"] = ids[identifier]
                    matched += 1
            summary.update(status="ok", fetched=len(response["data"]), unique_dois=len(ids),
                           matched=matched, has_more=response.get("next") is not None)
        except FetchError as error:
            summary.update(status="unavailable", error=str(error))
    event(folder, "s2_check", **summary)
