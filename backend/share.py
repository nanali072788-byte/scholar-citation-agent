"""Export short, validated development samples without raw provider responses."""
import argparse
import re
from pathlib import Path

from .schemas import Bundle, CandidateList
from .storage import ROOT, load, save

SHARED = ROOT / "data/shared"


def export(path, dest=SHARED):
    obj = load(path)
    if "works" in obj:
        CandidateList.model_validate(obj)
        target = dest / "candidates.json"
    else:
        Bundle.model_validate(obj)
        if obj["decisions"] or obj["evidence"]:
            raise ValueError("只导出采集阶段的数据")
        for row in obj["citing"]:
            row.pop("cached", None)
            row.pop("s2_paper_id", None)
        for hit in obj["contexts"] + obj.get("pending", []):
            snippet, marker = hit["snippet"], hit["marker"]
            positions = [m.start() for m in re.finditer(re.escape(marker), snippet)]
            if not positions:
                raise ValueError("原文未命中指定标记")
            offset = hit.get("snippet_offset", min(positions, key=lambda i: abs(i - 350)))
            if offset not in positions:
                raise ValueError("snippet_offset 与原文不一致")
            end = offset + len(marker)
            left = list(re.finditer(r"\S+", snippet[:offset]))[-8:]
            right = list(re.finditer(r"\S+", snippet[end:]))[:8]
            start = left[0].start() if left else offset
            stop = end + right[-1].end() if right else end
            hit["snippet"] = snippet[start:stop]
            hit["snippet_offset"] = offset - start
            hit["excerpt_only"] = True
        if "bindings" in obj["coverage"]:
            ready = {"title_year", "reference_number"}
            hits = obj["contexts"] + obj.get("pending", [])
            obj["contexts"] = [h for h in hits if h.get("binding") in ready]
            obj["pending"] = [h for h in hits if h.get("binding") not in ready]
        Bundle.model_validate(obj)
        target = dest / (obj["seed"]["id"] + ".json")
    save(target, obj)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        print(export(path))
