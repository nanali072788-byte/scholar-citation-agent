"""Explicit opt-in download of public PDFs. Never substitute another revision."""
import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.analyze import SNAP, ROOT, read

CACHE = ROOT / "data/cache"
HOSTS = ("arxiv.org", "aclanthology.org", "proceedings.mlr.press", "hal.science",
         "api.repository.cam.ac.uk", "proceedings.neurips.cc")


def index():
    return {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in CACHE.rglob("*.pdf") if not p.is_symlink()}


def sources(candidates=False, exploration=False):
    queue = {}
    evidence = read(SNAP / "evidence.json")["evidence"]
    if exploration:
        for result in read(SNAP / "exploration.json")["results"]:
            evidence.extend(result["evidence"])
    for item in evidence:
        sha = item["content_sha256"]
        if not sha:
            continue
        urls = queue.setdefault(sha, [item["source_url"]])
        version = item["version_id"] or ""
        if re.fullmatch(r"arXiv:\d+\.\d+v\d+", version) and len(urls) == 1:
            urls.append("https://arxiv.org/pdf/" + version[6:])
    if candidates:
        for path in (ROOT / "data/shared").glob("W*.json"):
            for item in read(path)["citing"]:
                if item.get("sha256") and item.get("checked_url"):
                    queue.setdefault(item["sha256"], [item["checked_url"]])
    return queue


def collect(host, pending):
    dest = CACHE / "atlas"
    dest.mkdir(parents=True, exist_ok=True)
    if dest.resolve() != dest:
        raise ValueError("Cache must be a local directory")
    for sha, urls in pending.items():
        if urlsplit(urls[0]).netloc != host:
            continue
        if not re.fullmatch("[a-f0-9]{64}", sha):
            raise ValueError("Invalid digest")
        path = dest / (sha + ".pdf")
        for url in urls:
            if urlsplit(url).scheme != "https" or urlsplit(url).netloc != host:
                continue
            time.sleep(3.2 if host == "arxiv.org" else 0.6)
            with tempfile.TemporaryDirectory() as temp:
                file = Path(temp) / "source.pdf"
                response = subprocess.run(["curl", "--disable", "-sfL", "--proto", "=https",
                                           "--proto-redir", "=https", "--max-redirs", "4",
                                           "--max-time", "55", "--connect-timeout", "12",
                                           "--max-filesize", "70000000", "-o", str(file), url])
                if response.returncode:
                    print("unavailable", response.returncode, url, flush=True)
                    continue
                raw = file.read_bytes()
                if not raw.startswith(b"%PDF-") or hashlib.sha256(raw).hexdigest() != sha:
                    print("different bytes", url, flush=True)
                    continue
                with path.open("xb") as output:
                    output.write(raw)
                print("verified", url, flush=True)
                break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidates", action="store_true", help="Also fetch the shared candidate PDFs")
    cli.add_argument("--exploration", action="store_true", help="Include the separate exploration PDFs for audit")
    args = cli.parse_args()
    queue = sources(args.candidates, args.exploration)
    available = index()
    pending = {sha: urls for sha, urls in queue.items() if sha not in available}
    with ThreadPoolExecutor(len(HOSTS)) as pool:
        list(pool.map(lambda host: collect(host, pending), HOSTS))
    print("Matched", len(queue.keys() & index().keys()), "of", len(queue))
