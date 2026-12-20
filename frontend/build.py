"""Build CiteAtlas from the formal snapshot and shared samples (Python 3.9+)."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluation.analyze import OUT, ROOT, TARGETS, audit, read
from evaluation.scope import selection_summary
from frontend.benchmark import attach as attach_benchmark
from frontend.reader import add_pages, enrich

# Preserve the cascade and the order of the dashboard's shared JavaScript bindings.
STYLES = (
    "assets/font.css", "style.css", "desk.css", "atlas.css",
    "scope.css", "explore.css", "pipeline.css", "journal.css", "lab.css", "editorial.css",
)
SCRIPTS = (
    "app.js", "formal.js", "desk.js", "atlas.js", "scope.js",
    "explore.js", "pipeline.js", "lab.js", "story.js", "workbench.js",
)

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


def bundle(files):
    return "\n".join((HERE / name).read_text(encoding="utf-8") for name in files)


def build(output, pages=False, review=None, comparison=None):
    data = read_bundle(HERE.parent / "data/shared")
    results = audit()
    results["exploration"] = selection_summary(results["rows"])
    if review:
        from evaluation.review_summary import summarize
        lock = read(OUT / "p2_semantics/blind_material_lock_27.json")
        # Review HTML predates adjudication. Use its excerpt checks, never its provisional labels.
        audit_checks = summarize(review, lock, ROOT)
        results["stats"]["review"] = {k: audit_checks[k] for k in
                                     ("total", "readable", "pages", "excerpts", "matched")}
    attach_benchmark(results, comparison, pages)
    raw = enrich(results, output)
    if pages:
        add_pages(output, raw, results, data)
    page = (HERE / "template.html").read_text(encoding="utf-8")
    page = page.replace("/*STYLES*/", bundle(STYLES))
    page = page.replace("/*SCRIPTS*/", bundle(SCRIPTS))
    page = page.replace("<!--LICENSE-->", "<!--\n" + (HERE / "assets/OFL.txt").read_text(encoding="utf-8") + "\n-->")
    page = page.replace("<!--DATA-->", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c"))
    if list(TARGETS) != [w[0] for w in WORKS]:
        raise ValueError("Dashboard works must match the formal snapshot order")
    page = page.replace("<!--RESULTS-->", json.dumps(results, ensure_ascii=False).replace("<", r"\u003c"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE.parent / "outputs/CiteAtlas.html")
    cli.add_argument("--pages", action="store_true", help="Verify PDF slices and create local page images")
    cli.add_argument("--review", type=Path, help="Local review HTML. Embed aggregate checks only.")
    cli.add_argument("--comparison", type=Path, help="Local scored directory. Include post-review details only in the demo.")
    args = cli.parse_args()
    build(args.out, args.pages, args.review, args.comparison)
