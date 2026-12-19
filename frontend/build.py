"""Build a portable, offline citation browser from the shared sample (Python 3.9+)."""
from pathlib import Path
import argparse
import json

HERE = Path(__file__).resolve().parent
WORKS = [
    ("W4412945617", "F5-TTS", "语音合成"),
    ("W2115101920", "HIS", "口语对话系统"),
    ("W3175488485", "LGESQL", "自然语言理解"),
]


def read_bundle(folder):
    groups = []
    for wid, name, direction in WORKS:
        data = json.loads((folder / f"{wid}.json").read_text(encoding="utf-8"))
        seed = data["seed"]
        if seed["id"] != wid:
            raise ValueError(f"Wrong target in {wid}")
        papers = {p["id"]: {**p, "snippets": [], "pending": []} for p in data["citing"]}
        if len(papers) != len(data["citing"]):
            raise ValueError(f"Duplicate citing ID in {wid}")
        for c in data["contexts"]:
            bound = c.get("binding") in ("title_year", "reference_number")
            papers[c["citing_id"]]["snippets" if bound else "pending"].append(c)
        for c in data.get("pending", []):
            papers[c["citing_id"]]["pending"].append(c)
        groups.append(dict(seed=seed, name=name, direction=direction,
                           date=data["replay"]["replayed_at"][:10], papers=list(papers.values()),
                           scholar=data["scholar"]))
    return groups


def build(output):
    data = read_bundle(HERE.parent / "data/shared")
    page = (HERE / "template.html").read_text(encoding="utf-8")
    for marker, file in (("/*FONT*/", "assets/font.css"), ("/*STYLE*/", "style.css"),
                         ("/*APP*/", "app.js")):
        page = page.replace(marker, (HERE / file).read_text(encoding="utf-8"))
    page = page.replace("<!--LICENSE-->", "<!--\n" + (HERE / "assets/OFL.txt").read_text(encoding="utf-8") + "\n-->")
    page = page.replace("<!--DATA-->", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE.parent / "outputs/CiteAtlas.html")
    build(cli.parse_args().out)
