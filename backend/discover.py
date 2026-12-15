"""导出作者名下的作品候选池。"""
import argparse

from dotenv import load_dotenv

from .schemas import CandidateList
from .storage import ROOT, event, load, new_run, save
from .tools.http import Client, FetchError
from .tools.openalex import OpenAlex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.limit <= 100:
        parser.error("limit 范围为 1 到 100")
    load_dotenv(ROOT / ".env", interpolate=False)
    scholar = load(ROOT / "config/scholar.json")
    folder = new_run()
    print(folder, flush=True)
    save(folder / "input.json", dict(scholar=scholar, limit=args.limit))
    try:
        result = OpenAlex(Client(), folder).discover(scholar, args.limit)
    except FetchError as exc:
        event(folder, "failed", error=str(exc))
        raise SystemExit(str(exc)) from None
    CandidateList.model_validate(result)
    save(folder / "candidates.json", result)
    matched = sum(row["identity"]["affiliation_match"] for row in result["works"])
    event(folder, "discovered", fetched=len(result["works"]), affiliation_matches=matched)
    print(len(result["works"]), "works,", matched, "affiliation matches")


if __name__ == "__main__":
    main()
