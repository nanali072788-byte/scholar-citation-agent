"""OpenAlex 元数据和作者归属线索。"""
import os
import re

from ..storage import event, save


def paper(row):
    oa = row.get("best_oa_location") or {}
    work = row["id"].split("/")[-1]
    if not re.fullmatch(r"W[0-9]+", work):
        raise ValueError("OpenAlex 作品 ID 格式异常")
    return dict(id=work, doi=row.get("doi"), title=row.get("title") or "",
                year=row.get("publication_year"),
                authors=[a["author"].get("display_name") or "" for a in row["authorships"]],
                cited_by_count=row.get("cited_by_count"), pdf_url=oa.get("pdf_url"),
                source=row["id"])


def identity(row, scholar):
    matches = [a for a in row["authorships"]
               if (a["author"].get("id") or "").split("/")[-1] == scholar["candidate_author_id"]]
    affiliations = sorted({s for a in matches for s in
                           [*(a.get("raw_affiliation_strings") or []),
                            *[i.get("display_name") for i in a.get("institutions", [])]] if s})
    target = scholar["affiliation"].casefold()
    return dict(author_id_match=bool(matches), affiliations=affiliations,
                affiliation_match=any(target in s.casefold() for s in affiliations))


def unique(rows):
    seen = set()
    for row in rows:
        doi = (row.get("doi") or "").lower().removeprefix("https://doi.org/")
        if row["id"] in seen or (doi and doi in seen):
            continue
        seen.update((row["id"], doi))
        yield row


class OpenAlex:
    def __init__(self, client, folder):
        self.client = client
        self.folder = folder

    def request(self, label, suffix="", **params):
        key = os.getenv("OPENALEX_API_KEY")
        if key:
            params["api_key"] = key
        event(self.folder, "openalex_request", resource=label)
        data = self.client.get("https://api.openalex.org/works" + suffix, params)
        save(self.folder / "raw" / (label + ".json"), data)
        return data

    def works(self, label, query, limit):
        result = self.request(label, filter=query, sort="cited_by_count:desc", per_page=limit)
        return result["meta"]["count"], list(unique(result["results"]))

    def discover(self, scholar, limit):
        total, rows = self.works("author_works", "author.id:" + scholar["candidate_author_id"], limit)
        return dict(schema_version=1, scholar=scholar, index_total=total,
                    works=[dict(**paper(row), identity=identity(row, scholar)) for row in rows])

    def citations(self, scholar, work, limit):
        target = work or "https://doi.org/" + scholar["seed_doi"]
        raw = self.request("seed", "/" + target)
        checks = identity(raw, scholar)
        if not checks["author_id_match"]:
            raise ValueError("目标论文未命中候选作者 ID")
        seed = dict(**paper(raw), identity=checks)
        total, rows = self.works("citations", "cites:" + seed["id"], limit)
        return seed, total, [paper(row) for row in rows]
