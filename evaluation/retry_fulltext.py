"""Retry frozen download failures only, then verify locally. No metadata discovery or LLM."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.acquisition import acquire_and_register_work_material, generate_candidate_sources
from agent.audit import offline_network_guard
from agent.bibliography import bind_target_reference
from agent.contracts import Work
from agent.http_clients import download_authorized_open_pdf
from agent.parser import ParagraphSearchIndex
from evaluation.analyze import SNAP, OUT, ROOT, integrity, read


def retry(download=False):
    integrity(SNAP)
    bundle = read(SNAP / "evidence.json")
    plans = read(SNAP / "selection.json")["sampling_plans"]
    works = {w["work_id"]: Work.model_validate(w) for w in bundle["works"]}
    results = []
    for edge in bundle["edges"]:
        if edge["access"] == "ok":
            continue
        wid, target = edge["citing_work_id"], edge["target_work_id"]
        plan = plans[target]
        row = next(s for s in plan["initial_sample"] + plan["supplement_sample"]
                   if s["citing_work_id"] == wid)
        item = dict(work_id=wid, title=works[wid].title, original=edge["access"],
                    reason=edge["stop_reason"], status="skipped")
        results.append(item)
        if edge["access"] != "download_failed":
            continue
        choices, _ = generate_candidate_sources(works[wid], raw_row=row)
        # No automatic discovery, alternate hosts, guessed URLs or changes to the source policy.
        direct = next((c for c in choices if c.stage == "trusted_open_url"
                       and c.url == row.get("pdf_url")), None)
        if not direct:
            continue
        if download and not any(c.local_path for c in choices):
            path, meta = download_authorized_open_pdf(direct.url, allow_network=True)
            item["attempt"] = meta
            if not path:
                item["status"] = meta["outcome"]
                continue
        with offline_network_guard(True):
            acq = acquire_and_register_work_material(
                works[wid], raw_row=row, allow_network=False, enable_open_version_discovery=False,
                source_run_id="retry_" + SNAP.name)
            item.update(status=acq.access_status, source=acq.resolved_url,
                        identity=acq.identity_result.verdict if acq.identity_result else None,
                        stop_reason=acq.stop_reason)
            if acq.access_status != "ok" or item["identity"] != "confirmed" or acq.parsed_doc is None:
                continue
            doc = acq.parsed_doc
            ref = bind_target_reference(doc, works[target])
            item.update(sha256=doc.content_sha256, version=doc.version_id, pages=doc.page_count,
                        cache=Path(acq.local_pdf_path).relative_to(ROOT).as_posix(),
                        binding=ref.status, diagnostic=ref.diagnostic,
                        references=[dict(page=r.page, text=r.raw_text) for r in ref.matched_refs])
            if ref.status == "bound":
                aliases = next(c["aliases"] for c in read(SNAP / "selection.json")["contributions"]
                               if c["work_id"] == target)
                hits = ParagraphSearchIndex(doc).search(ref.target_markers + aliases, window_neighbors=0)
                item["body_candidates"] = [dict(page=h["page"], text=h["markdown"]) for h in hits
                                           if h["exact_match"] and h["source"] == "body"]
    return dict(snapshot=SNAP.name, checked_at=datetime.now(timezone.utc).isoformat(),
                mode="direct_retry" if download else "cache_only", new_claims=0, rows=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true", help="Retry only the failed URL recorded in selection.json")
    output = retry(cli.parse_args().download)
    folder = OUT / "evaluation"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / ("retry-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
    with path.open("x", encoding="utf8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(path)
    for row in output["rows"]:
        print(row["work_id"], row["original"], row["status"], row.get("identity"), row.get("binding"))
