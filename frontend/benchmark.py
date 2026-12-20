"""Build a portable score summary. Keep reviewed text and predictions in the local HTML only."""
import base64
import csv
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "frontend/assets/benchmark.json"
LOCK = ROOT / "outputs/p2_semantics/blind_material_lock_27.json"
GOLD = "小组共识标注/group_consensus_27.json"
MODES = {"D": "full_agent", "E1": "vanilla_single_turn_llm", "E2": "bm25_top5_rag_no_biblio"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(valid, message):
    if not valid:
        raise ValueError("Benchmark mismatch: " + message)


def summary(folder):
    report = json.loads((folder / "comparison.json").read_bytes())
    gold = folder.parent / GOLD
    ref = json.loads(gold.read_bytes())
    lock = json.loads(LOCK.read_bytes())["items"]
    lock_sha = digest(LOCK)
    require(ref["lock_manifest_sha256"] == lock_sha and ref["human_labels_populated"], "consensus")
    require(len(ref["items"]) == len(lock) == 27, "material count")
    actions = Counter()
    for item, source in zip(ref["items"], lock):
        require(item["edge_id"] == source["edge_id"], "paper order")
        ag = item["adjudicated_gold"]
        require(ag["reviewed"] == source["locked_material"]["readable_for_annotation"], "review status")
        actions.update(unit["action"] for unit in ag["gold_claim_units"])
    strict = {r["组别"]: r for r in rows(folder / "回放复验.csv")}
    checks = {r["组别"]: r for r in rows(folder / "三组指标.csv")}
    data = dict(lock=lock_sha, gold=digest(gold), actions=dict(actions), groups={},
                details_hash=digest(folder / "原文与误差.csv"))
    for row in report["comparison_table"]:
        code, study = row["group_code"], row["study_id"]
        require(MODES[code] == row["experiment_mode"] and Path(study).name == study, "group")
        result = report["reports_by_study"][study]
        path = ROOT / "outputs/blind_predictions" / study / "frozen_locked_predictions.json"
        require(result["gold_sha256"] == data["gold"] and digest(path) == result["predictions_sha256"], study)
        frozen = json.loads(path.read_bytes())
        prov = frozen["provenance"]
        require(prov["lock_manifest_sha256"] == lock_sha and frozen["human_labels_read"] is False
                and frozen["dev_overlap_count"] == 0 and frozen["experiment_group_code"] == code, "isolation")
        for k in ("model_name", "temperature", "git_commit", "prompt_bundle_sha256"):
            require(data.setdefault(k, prov[k]) == prov[k], k)
        pairs = {p["edge_id"]: p for p in result["per_item_pairing_and_matches"]}
        counts = []
        for item in lock:
            p = pairs[item["edge_id"]]
            if item["locked_material"]["readable_for_annotation"]:
                counts.append([p[k] for k in ("gold_claim_units_count", "predicted_claims_count",
                                               "semantic_tp", "semantic_and_evidence_tp")])
            else:
                require(p["disposition"].startswith("coverage_loss"), "unavailable")
                counts.append(None)
        a, e = result["overall_action_metrics"], result["evidence_alignment_metrics"]
        require(sum(actions.values()) == a["tp"] + a["fn"] == e["tp"] + e["fn"], "denominator")
        require(float(strict[code]["原证据F1"]) == e["f1"] and int(checks[code]["用途TP"]) == a["tp"], "CSV")
        keys = ("tp", "fp", "fn", "precision", "recall", "f1")
        data["groups"][code] = dict(
            study=study, frozen=result["predictions_sha256"], counts=counts,
            action={k:a[k] for k in keys}, evidence={k:e[k] for k in keys},
            strict=dict(zip(keys, [int(strict[code][k]) for k in ("复验TP", "复验FP", "复验FN")] +
                            [float(strict[code][k]) for k in ("复验精确率", "复验召回率", "复验F1")])),
            by_action={k:v["f1"] for k,v in result["per_action_metrics"].items() if k in actions},
            located=int(checks[code]["有可回查正文的主张数"]), calls=row["llm_requests_total"],
            tokens=row["total_tokens"], missed=result["false_rejection_rate"]["numerator"])
    require(data["groups"].keys() == MODES.keys(), "groups")
    return data


def attach(result, folder=None, pages=False):
    """Default builds need only the aggregate snapshot and existing paper metadata."""
    scores = json.loads(SUMMARY.read_bytes())
    require(digest(LOCK) == scores["lock"], "material version")
    items = json.loads(LOCK.read_bytes())["items"]
    result["stats"]["benchmark"] = scores
    result["labPapers"] = [
        dict(index=x["item_index"], title=x["title"], work=x["target_work_id"],
             status=x["locked_material"]["access_status"]) for x in items]
    if folder is None:
        return
    require(summary(folder) == scores, "rebuild benchmark summary before publishing a different run")
    gold = json.loads((folder.parent / GOLD).read_bytes())
    details = defaultdict(list)
    for row in rows(folder / "原文与误差.csv"):
        if row["预测ID"]:
            details[row["引用ID"], row["组别"]].append(row)
    for i, paper in enumerate(result["labPapers"]):
        if paper["status"] != "ok":
            continue
        item = gold["items"][i]
        ag = item["adjudicated_gold"]
        paper.update(reason=ag["adjudication_rationale"], units=[], predictions={})
        for u in ag["gold_claim_units"]:
            paper["units"].append(dict(id=u["unit_id"], action=u["action"], obj=u["object"],
                                       why=u["rationale"], quotes=u["page_quote_pairs"]))
        for code in MODES:
            predictions = []
            for row in details[item["edge_id"], code]:
                quotes = []
                for part in re.split(r"\n(?=p\.(?:\d+|\?) \[)", row["预测原句"]):
                    match = re.match(r"p\.(\d+|\?) \[([^]]+)\] (.*)", part, re.S)
                    if match:
                        page, status, quote = match.groups()
                        quotes.append(dict(page=None if page == "?" else int(page), quote=quote, status=status))
                predictions.append(dict(action=row["预测用途"], text=row["预测内容"],
                                        match=row["共识ID"], quotes=quotes))
            expected = scores["groups"][code]["counts"][i]
            require([len(paper["units"]), len(predictions), sum(bool(p["match"]) for p in predictions)]
                    == [expected[0], expected[1], expected[3]], "paper " + str(i + 1))
            paper["predictions"][code] = predictions
        if pages:
            preview(paper, items[i]["locked_material"])


def preview(paper, material):
    """Embed only cited pages. The offline demo needs no extra web server permissions."""
    import pymupdf
    from frontend.reader import page_map, rectangles
    path = ROOT / material["cache_filename"]
    if not path.is_file():
        return
    require(digest(path) == material["content_sha256"], "locked PDF")
    refs = defaultdict(list)
    for unit in paper["units"] + sum(paper["predictions"].values(), []):
        for q in unit["quotes"]:
            if q["page"]:
                refs[q["page"]].append(q)
    paper["pages"] = {}
    with pymupdf.open(path) as doc:
        for n, quotes in refs.items():
            page = doc[n-1]
            pix = page.get_pixmap(matrix=pymupdf.Matrix(1.7, 1.7), alpha=False, annots=False)
            jpg = pix.tobytes("jpg", jpg_quality=70)
            paper["pages"][n] = base64.b64encode(jpg).decode("ascii")
            mapping = page_map(page)
            for q in quotes:
                q["rects"] = rectangles(mapping, q["quote"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("comparison", type=Path)
    SUMMARY.write_text(json.dumps(summary(parser.parse_args().comparison), indent=2) + "\n", encoding="utf-8")
