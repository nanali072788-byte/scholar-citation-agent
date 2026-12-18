"""本项目目标学者的本地优先查询接口。"""
import hashlib
import os
import re
from pathlib import Path

from dotenv import load_dotenv

from ..share import SHARED
from ..storage import CACHE, ROOT, event, load, new_run, save
from .http import Client, FetchError
from .openalex import OpenAlex
from .pdf import download, public_url


def check_limit(limit):
    if not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("limit must be 1..100")


class ScholarTools:
    def __init__(self, mode="offline", *, shared=SHARED, pdf_limit=3):
        if mode not in {"offline", "auto", "online"}:
            raise ValueError("invalid mode")
        if not isinstance(pdf_limit, int) or not 0 <= pdf_limit <= 100:
            raise ValueError("pdf_limit must be 0..100")
        self.mode = mode
        self.shared = Path(shared)
        self.pdf_limit = pdf_limit
        self.scholar = load(ROOT / "config/scholar.json")
        self.recent = {}
        if mode != "offline":
            load_dotenv(ROOT / ".env", interpolate=False)

    def get_author_papers(self, author_id, limit=20):
        check_limit(limit)
        if author_id != self.scholar["candidate_author_id"]:
            return {"status": "unsupported_author", "works": []}
        path = self.shared / "candidates.json"
        local = load(path) if path.is_file() else None
        if self.mode == "online" or (self.mode == "auto" and
                                     (not local or len(local["works"]) < min(limit, local["index_total"]))):
            folder = new_run()
            try:
                data = OpenAlex(Client(), folder).discover(self.scholar, limit)
                save(folder / "candidates.json", data)
                return dict(data, source="online", status="ok")
            except FetchError as exc:
                event(folder, "failed", error=str(exc))
                if self.mode == "online" or not local:
                    return dict(status="unavailable", error=str(exc), works=[])
                local["warning"] = str(exc)
        if not local:
            return dict(status="missing", works=[])
        status = "partial" if len(local["works"]) < min(limit, local["index_total"]) else "ok"
        return dict(local, works=local["works"][:limit], source="shared", status=status)

    def get_citations(self, paper_id, limit=20):
        from ..collect import collect

        check_limit(limit)
        if not re.fullmatch(r"W[0-9]+", paper_id):
            raise ValueError("expected OpenAlex work ID")
        path = self.shared / (paper_id + ".json")
        local = self.recent.get(paper_id)
        source = "session" if local else "shared"
        if not local and path.is_file():
            local = load(path)
        warning = None
        if self.mode == "online" or (self.mode == "auto" and
                                     (not local or len(local["citing"]) < min(limit, local["coverage"]["index_total"]))):
            folder = new_run()
            try:
                local = collect(folder, self.scholar, paper_id, limit, self.pdf_limit,
                                s2=bool(os.getenv("S2_API_KEY")))
                source = "online"
            except (FetchError, ValueError) as exc:
                warning = str(exc)
                event(folder, "failed", error=warning)
                if self.mode == "online" or not local:
                    return dict(status="unavailable", error=warning, citing=[])
        if not local:
            return dict(status="missing", citing=[])
        self.recent[paper_id] = local
        total = local["coverage"]["index_total"]
        return dict(source=source, status="partial" if len(local["citing"]) < min(limit, total) else "ok",
                    warning=warning, index_total=total, citing=local["citing"][:limit])

    def get_citation_contexts(self, paper_id, target_id):
        if target_id not in self.recent:
            result = self.get_citations(target_id)
            if target_id not in self.recent:
                return dict(status=result["status"], contexts=[])
        bundle = self.recent[target_id]
        row = next((p for p in bundle["citing"] if p["id"] == paper_id), None)
        if not row:
            return dict(status="missing", contexts=[])
        source = "session"
        # B requests 100 records with pdf_limit=0. An enlarged metadata pool
        # must not hide locally checked texts for the same citation edge.
        path = self.shared / (target_id + ".json")
        if (self.mode == "auto" and row.get("status") in {"outside_budget", "no_link", "unsupported_source"}
                and path.is_file()):
            shared = load(path)
            prior = next((p for p in shared["citing"] if p["id"] == paper_id), None)
            if (shared["seed"]["id"] == target_id and prior and prior.get("checked_url")
                    and all(not a.get("doi") or not b.get("doi") or a["doi"].lower() == b["doi"].lower()
                            for a, b in [(bundle["seed"], shared["seed"]), (row, prior)])):
                row, bundle, source = prior, shared, "shared_fallback"
        contexts = [c for c in bundle["contexts"] + bundle.get("pending", []) if c["citing_id"] == paper_id]
        return dict(status=row["status"], url=row.get("checked_url"), source=source,
                    contexts=[c for c in contexts if c.get("binding") != "needs_review"],
                    pending=[c for c in contexts if c.get("binding") == "needs_review"])

    def get_fulltext(self, paper_id):
        """Return the PDF path, never include a PDF in the shared export."""
        if not re.fullmatch(r"W[0-9]+", paper_id):
            raise ValueError("expected OpenAlex work ID")
        rows = [p for b in self.recent.values() for p in b["citing"]]
        for path in self.shared.glob("W*.json"):
            rows.extend(load(path)["citing"])
        url = next((public_url(p["pdf_url"]) for p in rows
                    if p["id"] == paper_id and public_url(p["pdf_url"])), None)
        if not url:
            return dict(status="missing")
        path = CACHE / (hashlib.sha256(url.encode()).hexdigest() + ".pdf")
        if self.mode == "offline" and not path.is_file():
            return dict(status="not_cached", url=url)
        if self.mode != "offline":
            try:
                path, _ = download(Client(), url)
            except FetchError as exc:
                return dict(status="unavailable", error=str(exc))
        expected = {p["sha256"] for p in rows if p["id"] == paper_id
                    and p.get("checked_url") == url and p.get("sha256")}
        with path.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                return dict(status="unavailable", url=url, error="invalid_pdf")
            stream.seek(0)
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected and checksum not in expected:
            return dict(status="unavailable", url=url, error="snapshot_hash_mismatch")
        return dict(status="ok", url=url, path=str(path), sha256=checksum)
