"""Optional local Agent bridge. Bind only to loopback and expose fixed actions."""
import argparse
import json
import mimetypes
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.analyze import SNAP, OUT, read, integrity
from frontend.cache_sources import index

HOME = OUT / "CiteAtlas.html"
CONFIG = "agent/config/sjtu.json"
LOCK = threading.Lock()
STATE = dict(atlas=True, live=False, busy=False, message="", report=None)


def verify(wid):
    from agent.audit import parse_pdf_full_document, verify_pdf_evidence_against_doc
    from agent.contracts import Evidence
    integrity(SNAP)
    items = [Evidence.model_validate(r) for r in read(SNAP / "evidence.json")["evidence"]
             if r["work_id"] == wid and r["locator"]["kind"] == "pdf_char_range"]
    if not items:
        return f"{wid} 没有可逐字复验的 PDF 区间，未计为通过。"
    cache = index()
    docs = {}
    for e in items:
        sha = e.content_sha256
        if sha not in cache:
            return f"{wid} 缺少与冻结版本匹配的 PDF。"
        if sha not in docs:
            docs[sha] = parse_pdf_full_document(cache[sha], expected_content_sha256=sha)
        failure = verify_pdf_evidence_against_doc(e, docs[sha])
        if failure:
            return f"{wid} {e.display_id} 未通过核验 · {failure.error_kind}"
    return f"{wid} 文件及文字区间校验通过，共 {len(items)} 处。仅检查 PDF 字符定位，不评估语义。"


def execute_job(action, wid):
    report = None
    try:
        if action == "verify":
            msg = verify(wid)
        else:
            new = "atlas_" + secrets.token_hex(8)
            args = [sys.executable, "-m", "agent", "run", "--config", CONFIG]
            env = os.environ.copy()
            if action == "validate":
                args.append("--validate-input-only")
                env["AGENT_OFFLINE_ONLY"] = "1"
            elif action == "live":
                args.extend(["--study", new, "--output-root", str(OUT)])
            else:
                raise ValueError("Unsupported action")
            proc = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, timeout=5400)
            if proc.returncode:
                msg = "运行失败。请在终端检查 Agent 依赖、模型配置或本机网络。"
            elif action == "validate":
                msg = "Agent 已通过本机 sjtu.json 输入配置校验。此步骤没有调用模型。"
            else:
                path = next((OUT / new / "agent").glob("*/report.html"))
                report = "/" + path.relative_to(ROOT).as_posix()
                msg = f"调研完成，研究编号 {new}。历史看板保持原快照。"
    except Exception as exc:
        msg = "核查未完成，请检查运行环境或快照文件。错误类型 " + type(exc).__name__
    with LOCK:
        STATE.update(message=msg, report=report, busy=False)


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        host = "127.0.0.1:" + str(self.server.server_port)
        return self.headers.get("Host") == host and self.headers.get("Origin", "http://" + host) == "http://" + host

    def status(self):
        with LOCK:
            body = json.dumps(STATE).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if not self.allowed() or self.headers.get("X-Atlas-Request") != "1" or self.headers.get_content_type() != "application/json":
            return self.send_error(403)
        if self.path not in ("/api/validate", "/api/verify", "/api/live"):
            return self.send_error(404)
        action = self.path[5:]
        if action == "live" and not STATE["live"]:
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 128:
                raise ValueError
            wid = json.loads(self.rfile.read(size))["wid"]
            if wid not in self.server.papers:
                raise ValueError
        except (TypeError, KeyError, ValueError):
            return self.send_error(400)
        with LOCK:
            if STATE["busy"]:
                return self.send_error(409)
            STATE.update(busy=True, message="Agent 正在执行任务 · " + wid, report=None)
        threading.Thread(target=execute_job, args=(action, wid), daemon=False).start()
        self.status()

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        url = unquote(urlsplit(self.path).path)
        if url == "/api/status":
            return self.status()
        if url == "/":
            self.send_response(302)
            self.send_header("Location", "/outputs/CiteAtlas.html#formal")
            self.end_headers()
            return
        if url not in self.server.allowed_files and url != STATE["report"]:
            return self.send_error(404)
        path = ROOT / url[1:]
        if path.resolve() != path or not path.is_file():
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if path.suffix == ".html" and path != HOME:
            self.send_header("Content-Security-Policy", "sandbox allow-popups; default-src 'none'; style-src 'unsafe-inline'; img-src data:")
        self.end_headers()
        with path.open("rb") as src:
            shutil.copyfileobj(src, self.wfile)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--allow-live", action="store_true", help="Offer a fresh online Agent run with explicit confirmation")
    args = cli.parse_args()
    if not HOME.exists():
        cli.error("Build outputs/CiteAtlas.html first")
    integrity(SNAP)
    STATE["live"] = args.allow_live
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    server.papers = {e["citing_work_id"] for e in read(SNAP / "evidence.json")["edges"]}
    files = [HOME, *[SNAP / name for name in ("report.html", "report.pdf", "input.json", "evidence.json", "selection.json",
             "coverage.json", "events.json", "manifest.json", "evidence_table.csv")],
             *(OUT / "CiteAtlas-pages").glob("*.jpg")]
    # Only serve PDFs linked from the generated dashboard, never arbitrary cache files.
    import re
    for rel in re.findall(r'"pdf":\s*"\.\./(data/cache/[a-zA-Z0-9/_-]+\.pdf)"', HOME.read_text(encoding="utf8")):
        files.append(ROOT / rel)
    server.allowed_files = {"/" + p.relative_to(ROOT).as_posix() for p in files}
    print("http://127.0.0.1:8765/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
