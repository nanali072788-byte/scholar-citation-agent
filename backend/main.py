"""本机只读数据接口。仅开放已知产物，不接收任意路径或下载地址。"""
import json
import os
import re

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import Bundle, CandidateList
from .share import SHARED
from .storage import ROOT, RUNS, load, read

app = FastAPI(title="俞凯学术引用调研 · 数据服务", version="1.0")
if origin := os.getenv("LOCAL_UI_ORIGIN"):
    if not re.fullmatch(r"http://(?:localhost|127\.0\.0\.1):[0-9]{1,5}", origin):
        raise ValueError("LOCAL_UI_ORIGIN 需要本机 HTTP 地址和端口")
    app.add_middleware(CORSMiddleware, allow_origins=[origin], allow_methods=["GET"])
PREFIX = "/api/v1"
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{12}Z")


def artifact(run_id, name):
    if run_id == "shared" and name == "candidates.json":
        path = SHARED / name
    elif re.fullmatch(r"W[0-9]+", run_id) and name == "bundle.json":
        path = SHARED / (run_id + ".json")
    elif run_id == "example":
        name = "input.json" if name == "bundle.json" else name
        path = ROOT / "examples" / name
    elif RUN_ID.fullmatch(run_id):
        path = RUNS / run_id / name
    else:
        raise HTTPException(404, "未知运行编号")
    if not path.is_file():
        raise HTTPException(404, "本次运行无此产物")
    return path


@app.get(PREFIX + "/scholar")
def scholar():
    return load(ROOT / "config/scholar.json")


@app.get(PREFIX + "/runs")
def runs():
    entries = [dict(id="example", artifacts=["bundle", "candidates"])]
    if (SHARED / "candidates.json").is_file():
        entries.append(dict(id="shared", artifacts=["candidates"]))
    entries.extend(dict(id=p.stem, artifacts=["bundle"]) for p in sorted(SHARED.glob("W*.json"))
                   if re.fullmatch(r"W[0-9]+", p.stem))
    for folder in sorted(RUNS.glob("*"), reverse=True):
        if RUN_ID.fullmatch(folder.name) and folder.is_dir():
            files = [name for name in ("bundle.json", "candidates.json", "trace.jsonl")
                     if (folder / name).is_file()]
            entries.append(dict(id=folder.name, artifacts=[f.split(".")[0] for f in files]))
    return entries


@app.get(PREFIX + "/runs/{run_id}/candidates", response_model_exclude_unset=True)
def candidates(run_id: str) -> CandidateList:
    return CandidateList.model_validate(load(artifact(run_id, "candidates.json")))


@app.get(PREFIX + "/runs/{run_id}/bundle", response_model_exclude_unset=True)
def bundle(run_id: str) -> Bundle:
    return Bundle.model_validate(load(artifact(run_id, "bundle.json")))


@app.get(PREFIX + "/runs/{run_id}/trace")
def trace(run_id: str):
    content = read(artifact(run_id, "trace.jsonl"))
    return [json.loads(line) for line in content.splitlines() if line.strip()]
