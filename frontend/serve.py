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
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.analyze import SNAP, OUT, read, integrity
from frontend.cache_sources import index
from frontend import studio
from frontend.reader import SHOWCASE_REPORTS

HOME = OUT / "CiteAtlas.html"
ASSETS = {"/studio": "studio.html", "/studio.css": "studio.css", "/studio.js": "studio.js"}
LOCK = threading.Lock()
STATE = dict(atlas=True, studio=True, live=False, busy=False, message="", report=None)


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



def run_cli(args, offline):
    env = os.environ.copy()
    if offline:
        env["AGENT_OFFLINE_ONLY"] = "1"
    proc = subprocess.run([sys.executable, "-m", "agent", *args], cwd=ROOT, env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5400)
    if proc.returncode:
        raise RuntimeError("Agent failed")


def execute_job(action, payload, study):
    result = None
    try:
        if action == "verify":
            msg = verify(payload)
        elif action == "replay":
            folder = dict(studio.catalog())[payload]
            studio.summary(payload, folder)
            run_cli(["replay", "--study", folder.parent.parent.name, "--snapshot", folder.name,
                     "--output-root", str(OUT), "--offline"], True)
            result = payload
            msg = "离线复验通过。文件清单与覆盖统计均匹配原记录。"
        else:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "config.json"
                path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf8")
                base = ["run", "--config", str(path)]
                run_cli([*base, "--validate-input-only"], True)
                msg = ("学者线索格式已通过校验，身份核验将在联网调研时进行。" if "preset_kind" in payload
                       else "调研配置通过 Agent 校验。未调用模型。")
                if action == "live":
                    with LOCK:
                        STATE["message"] = "Agent 正在调研"
                    run_cli([*base, "--study", study, "--output-root", str(OUT)], False)
                    key, folder = next((k, p) for k, p in studio.catalog() if p.parent.parent.name == study)
                    studio.detail(key, folder)
                    result = key
                    msg = "调研完成，结果已加入历史记录。"
        ok = True
    except Exception as exc:
        ok = False
        msg = {"replay": "复验未通过，请核对快照文件和 Agent 依赖。",
               "live": f"调研未完成，请检查模型配置、网络和本机记录 {study}。",
               "validate": "配置校验失败，请检查参数和 Agent 依赖。",
               "verify": "复验失败，请检查原文缓存和 Agent 依赖。"}[action]
        print(action, type(exc).__name__, flush=True)
    with LOCK:
        STATE.update(message=msg, result=result, busy=False, ok=ok)


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        host = "127.0.0.1:" + str(self.server.server_port)
        return self.headers.get("Host") == host and self.headers.get("Origin", "http://" + host) == "http://" + host

    def respond(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def status(self):
        with LOCK:
            state = STATE.copy()
        if state.get("study") and state["busy"]:
            state["progress"] = studio.progress(state["study"])
        self.respond(state)

    def do_POST(self):
        if (not self.allowed() or self.headers.get("X-Atlas-Request") != "1"
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        if self.path not in ("/api/validate", "/api/verify", "/api/live", "/api/replay"):
            return self.send_error(404)
        action = self.path[5:]
        study = None
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError
            if action == "verify":
                payload = data["wid"]
                if payload not in self.server.papers:
                    raise ValueError
            elif action == "replay":
                payload = data["id"]
                if payload not in dict(studio.catalog()):
                    raise ValueError
            else:
                if action == "live":
                    if not STATE["live"] or data.get("confirmed") is not True:
                        return self.send_error(403)
                    study = "atlas_" + secrets.token_hex(8)
                if action == "validate" and data.get("wid") in self.server.papers:
                    payload = studio.configuration(studio.defaults())
                else:
                    payload = studio.configuration(data["config"])
        except studio.INVALID:
            return self.respond({"error": "请检查调研范围、学者信息和请求参数。"}, 400)
        with LOCK:
            if STATE["busy"]:
                return self.respond({"error": "已有任务运行中，请稍后重试。"}, 409)
            STATE.update(busy=True, ok=None, action=action, study=study, result=None,
                         message={"verify": "正在复验本篇 PDF", "replay": "正在离线复验原始记录",
                                  "live": "正在校验调研输入", "validate": "正在校验调研输入"}[action])
        threading.Thread(target=execute_job, args=(action, payload, study), daemon=False).start()
        self.status()

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        url = unquote(urlsplit(self.path).path)
        if url == "/api/status":
            return self.status()
        if url == "/api/runs":
            return self.respond(studio.history())
        if url == "/":
            self.send_response(302)
            self.send_header("Location", "/outputs/CiteAtlas.html#workspace")
            self.end_headers()
            return
        if url.startswith("/api/runs/"):
            key, _, fname = url[10:].partition("/")
            folder = dict(studio.catalog()).get(key)
            if not folder:
                return self.send_error(404)
            try:
                if not fname:
                    return self.respond(studio.detail(key, folder))
                if fname not in studio.summary(key, folder)["files"]:
                    return self.send_error(404)
                path = folder / fname
            except studio.INVALID:
                return self.respond({"error": "记录校验失败或版本不兼容。"}, 422)
        elif url in ASSETS:
            path = ROOT / "frontend" / ASSETS[url]
        elif url in self.server.allowed_files:
            path = ROOT / url[1:]
        else:
            return self.send_error(404)
        if path.resolve() != path or not path.is_file():
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        if url == "/studio":
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; style-src 'self' 'unsafe-inline'")
        elif path.suffix == ".html" and path != HOME:
            self.send_header("Content-Security-Policy", "sandbox allow-popups; default-src 'none'; style-src 'unsafe-inline'; img-src data:")
        self.end_headers()
        with path.open("rb") as src:
            shutil.copyfileobj(src, self.wfile)


def live_ready():
    from dotenv import dotenv_values
    env = {**dotenv_values(ROOT / ".env", interpolate=False), **os.environ}
    return env.get("AGENT_OFFLINE_ONLY") != "1" and all(
        bool((env.get(k) or "").strip()) for k in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--allow-live", action="store_true", help="Offer a fresh online Agent run with explicit confirmation")
    cli.add_argument("--port", type=int, default=8765)
    args = cli.parse_args()
    if not HOME.exists():
        cli.error("Build outputs/CiteAtlas.html first")
    integrity(SNAP)
    STATE["live"] = args.allow_live and live_ready()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.papers = {e["citing_work_id"] for e in read(SNAP / "evidence.json")["edges"]}
    files = [HOME, *SHOWCASE_REPORTS.values(), *[SNAP / name for name in ("report.html", "report.pdf", "input.json", "evidence.json", "selection.json",
             "coverage.json", "events.json", "manifest.json", "evidence_table.csv",
             "impact.json", "exploration.json", "acquisition.json", "ecosystem.json") if (SNAP / name).is_file()],
             *(OUT / "CiteAtlas-pages").glob("*.jpg")]
    # Only serve PDFs linked from the generated dashboard, never arbitrary cache files.
    import re
    for rel in re.findall(r'"pdf":\s*"\.\./(data/cache/[a-zA-Z0-9/_-]+\.pdf)"', HOME.read_text(encoding="utf8")):
        files.append(ROOT / rel)
    server.allowed_files = {"/" + p.relative_to(ROOT).as_posix() for p in files}
    print(f"http://127.0.0.1:{server.server_port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
