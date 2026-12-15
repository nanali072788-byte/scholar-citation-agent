"""独立核查单篇本地 PDF。"""
import argparse
from pathlib import Path

from .storage import load, save
from .tools.pdf import inspect_pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("citing_id")
    parser.add_argument("marker")
    parser.add_argument("url")
    args = parser.parse_args()
    data = load(args.bundle)
    if data["contexts"] or data["evidence"] or data["decisions"] or data["coverage"].get("pdf_checked"):
        parser.error("请提供未经分析的原始元数据 bundle.json")
    row = next((p for p in data["citing"] if p["id"] == args.citing_id), None)
    if not row:
        parser.error("引用论文 ID 不在输入中")
    matches = inspect_pdf(row, data["seed"], args.pdf, args.url, args.marker)
    row["status"] = "matched" if matches else "no_marker"
    data["contexts"] = matches
    data["coverage"].update(pdf_checked=1, marker_hits=len(matches), papers_with_hits=int(bool(matches)))
    save(args.bundle.with_name(row["id"] + ".json"), data)
    print(data["coverage"])


if __name__ == "__main__":
    main()
