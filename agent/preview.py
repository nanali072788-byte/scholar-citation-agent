"""Read-only report/impact/lead preview. No model, network lookup or study ledger."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.storage import CACHE
from .audit import index_pdf_cache_by_sha256
from .contracts import EvidenceBundleExport
from .discovery import reserve_queue, trace_leads
from .impact import project
from .report import rerender_snapshot_report, validate_snapshot_directory
from .selection import TargetCitationSamplingPlan


def build_preview(source: Path, output: Path, *, cache_dir=CACHE, pdf=True):
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents or output.exists():
        raise ValueError("Choose a new preview directory outside the source snapshot")
    manifest = validate_snapshot_directory(source)

    def read(name):
        return json.loads((source / name).read_text(encoding="utf-8"))

    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    original = {f.name: digest(f) for f in source.iterdir() if f.is_file()}
    bundle = EvidenceBundleExport.model_validate(read("evidence.json"))
    impact = project(bundle, read("ecosystem.json") if "ecosystem.json" in original else None)
    edges = {e.edge_id: e for e in bundle.edges}
    selection = read("selection.json")
    plans = {
        tid: TargetCitationSamplingPlan.model_validate(p)
        for tid, p in selection.get("sampling_plans", {}).items()
    }
    leads = trace_leads(bundle.claims, edges, bundle.evidence, index_pdf_cache_by_sha256(cache_dir))
    queue = dict(
        schema_version=1,
        study_id=bundle.study_id,
        snapshot_id=bundle.snapshot_id,
        mode="offline_preview",
        included_in_metrics=False,
        leads=leads,
        reserves={t: [r.citing_work_id for r in reserve_queue(p)] for t, p in plans.items()},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "preview"
        folder.mkdir()
        rerender_snapshot_report(
            source, output_html_path=folder / "report.html", update_manifest=False, export_pdf=pdf
        )

        def write(name, data):
            (folder / name).write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        write("impact.json", impact)
        write("leads.json", queue)
        check = dict(
            mode="offline_preview",
            source_files=original,
            study_id=manifest["study_id"],
            snapshot_id=manifest["snapshot_id"],
            files={f.name: digest(f) for f in sorted(folder.iterdir())},
        )
        if original != {f.name: digest(f) for f in source.iterdir() if f.is_file()}:
            raise RuntimeError("Source changed while building preview")
        write("preview.json", check)
        folder.rename(output)
    return output
