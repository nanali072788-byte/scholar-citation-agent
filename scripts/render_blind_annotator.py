#!/usr/bin/env python3
"""Zero-dependency offline human blind-annotation HTML workbench generator.

Reads `outputs/p2_semantics/blind_material_lock_27.json` (plus optional guideline text
from `outputs/p2_semantics/blind_adjudication_blank.json` and target work titles from
`data/shared/candidates.json`) and generates a self-contained offline HTML page that
lets human annotators / adjudicators inspect locked PDFs and export a valid
`blind_adjudicated_gold_27.json` compatible with `python -m agent evaluate-locked`.

Isolation guarantee: NEVER reads model predictions, NEVER imports `agent.*` prompts,
and NEVER writes into `agent/` or `backend/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = REPO_ROOT / "outputs" / "p2_semantics" / "blind_material_lock_27.json"
DEFAULT_BLANK = REPO_ROOT / "outputs" / "p2_semantics" / "blind_adjudication_blank.json"
DEFAULT_CANDIDATES = REPO_ROOT / "data" / "shared" / "candidates.json"
DEFAULT_OUT = REPO_ROOT / "outputs" / "p2_semantics" / "blind_annotator_workbench.html"

_FORBIDDEN_PREDICTION_KEYS = {
    "published_predictions",
    "rejected_or_abstained_candidates",
    "prediction_partition",
}


def _assert_zero_prediction_leakage(obj: Any) -> None:
    if isinstance(obj, dict):
        bad = _FORBIDDEN_PREDICTION_KEYS & set(obj.keys())
        if bad or obj.get("predictions_included") is True:
            raise ValueError(f"Refusing to load file containing model prediction fields: {sorted(bad)}")
        for v in obj.values():
            _assert_zero_prediction_leakage(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_zero_prediction_leakage(item)


def _load_target_titles(candidates_path: Path) -> dict[str, dict[str, Any]]:
    if not candidates_path.is_file():
        return {}
    data = json.loads(candidates_path.read_text(encoding="utf-8"))
    works = data.get("works") if isinstance(data, dict) else data
    if not isinstance(works, list):
        return {}
    return {
        str(w["id"]): {
            "title": str(w.get("title") or w["id"]),
            "year": w.get("year"),
            "authors": list(w.get("authors") or []),
        }
        for w in works
        if isinstance(w, dict) and w.get("id")
    }


def build_html(
    lock_doc: dict[str, Any],
    *,
    lock_sha256: str,
    guidelines: dict[str, Any],
    target_meta: dict[str, dict[str, Any]],
    repo_root: Path,
) -> str:
    payload = {
        "lock_sha256": lock_sha256,
        "schema_version": lock_doc.get("schema_version", 2),
        "random_seed": lock_doc.get("random_seed", 20261216),
        "protocol_rule": lock_doc.get("protocol_rule", ""),
        "guidelines": guidelines,
        "targets": target_meta,
        "repo_root": repo_root.as_posix(),
        "items": lock_doc.get("items") or [],
    }
    embedded_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>27 篇物理锁定盲测集 · 离线人工金标与仲裁工作台</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --border: #cbd5e1; --accent: #1d4ed8; --ok: #15803d; --warn: #b45309;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px 16px 60px; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 14px; line-height: 1.55;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  .topbar {{
    position: sticky; top: 0; z-index: 20; background: #0f172a; color: #f8fafc;
    padding: 14px 20px; border-radius: 12px; margin-bottom: 16px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.16);
  }}
  .topbar h1 {{ margin: 0; font-size: 17px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  input, select, textarea, button {{ font: inherit; }}
  input[type="text"], input[type="number"], select, textarea {{
    border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; background: #fff; color: var(--ink);
  }}
  button {{
    border: 1px solid transparent; border-radius: 6px; padding: 6px 12px; cursor: pointer; font-weight: 600;
  }}
  .btn-primary {{ background: #2563eb; color: #fff; }}
  .btn-ok {{ background: #16a34a; color: #fff; }}
  .btn-ghost {{ background: #e2e8f0; color: #0f172a; }}
  .btn-danger {{ background: #fee2e2; color: #991b1b; border-color: #fecaca; }}
  .card {{
    background: var(--card); border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 16px 18px; margin-bottom: 14px;
  }}
  .card.loss {{ background: #f8fafc; opacity: 0.88; border-style: dashed; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: #e2e8f0; color: #1e293b; margin-right: 6px;
  }}
  .badge-ok {{ background: #dcfce7; color: #166534; }}
  .badge-loss {{ background: #fef3c7; color: #92400e; }}
  .claim-box {{
    border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; margin-top: 10px; background: #f8fafc;
  }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; margin-bottom: 8px; }}
  label {{ display: block; font-size: 12px; color: var(--muted); font-weight: 600; margin-bottom: 3px; }}
  label input, label select, label textarea {{ width: 100%; font-weight: 400; margin-top: 2px; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; word-break: break-all; }}
  details summary {{ cursor: pointer; font-weight: 600; color: var(--accent); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>27 篇锁定盲测集 · 离线人工标注与仲裁工作台（零模型预测泄漏）</h1>
      <div class="mono" style="color:#cbd5e1;font-size:11.5px;" id="progressText">加载中...</div>
    </div>
    <div class="controls">
      <input type="text" id="adjudicatorId" placeholder="标注/仲裁人 ID (必填，如 adj_human_1)" value="" style="width:220px;" />
      <label style="margin:0;color:#fff;cursor:pointer;" class="btn-ghost">
        导入已有 JSON <input type="file" id="importFile" accept=".json" style="display:none;" />
      </label>
      <button type="button" class="btn-ok" id="exportBtn">导出 blind_adjudicated_gold_27.json</button>
    </div>
  </div>

  <div class="card">
    <details open>
      <summary>标注协议与七条边界准则（点击折叠/展开）</summary>
      <p id="protocolRule" style="margin:8px 0;color:#334155;"></p>
      <ul id="guidelinesList" style="margin:6px 0 0;padding-left:20px;color:#334155;font-size:13px;"></ul>
    </details>
  </div>

  <div id="itemsContainer"></div>
</div>

<script id="lockPayload" type="application/json">{embedded_json}</script>
<script>
(() => {{
  const DATA = JSON.parse(document.getElementById("lockPayload").textContent);
  const STORAGE_KEY = "scholar_blind_gold_v2_" + DATA.lock_sha256.slice(0, 16);

  function projectSemantics(u) {{
    const op = u.operation || "mention";
    const purpose = u.purpose || "literature_context";
    const mod = u.modification || "not_applicable";
    let action = "background";
    if (purpose === "experimental_baseline" || op === "compare") action = "compare";
    else if (op === "inspired_by" || purpose === "conceptual_or_methodological_inspiration") action = "background";
    else if (["dataset_generation", "evaluation_protocol", "resource_or_weights_reuse"].includes(purpose)) action = "reuse_resource";
    else if (["extend", "adapt"].includes(op) && ["partial_component", "structural_or_architectural"].includes(mod)) action = "extend";
    else if (["use", "adapt", "extend"].includes(op) && ["proposed_system_backbone", "module_or_inference"].includes(purpose)) action = op === "extend" ? "extend" : "adopt";
    else if (op === "use") action = "adopt";
    else if (op === "mention") action = "mention";

    let sentiment = "neutral";
    if (u.eval_polarity && u.eval_polarity !== "none" && (u.eval_target || "target_work") === "target_work") {{
      sentiment = u.eval_polarity;
    }}
    return {{ action, sentiment }};
  }}

  let state = {{ adjudicator_id: "", items: {{}} }};
  try {{
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) state = JSON.parse(saved);
  }} catch (_e) {{}}

  for (const it of DATA.items) {{
    const lm = it.locked_material || {{}};
    const readable = Boolean(lm.readable_for_annotation) && lm.access_status === "ok";
    if (!state.items[it.edge_id]) {{
      state.items[it.edge_id] = {{
        reviewed: !readable,
        rationale: readable ? "" : ("coverage_loss:" + (lm.access_status || "unavailable")),
        claims: []
      }};
    }}
  }}

  const adjInput = document.getElementById("adjudicatorId");
  adjInput.value = state.adjudicator_id || "";
  adjInput.addEventListener("input", () => {{ state.adjudicator_id = adjInput.value.trim(); saveState(); }});

  document.getElementById("protocolRule").textContent = DATA.protocol_rule || "";
  const gl = document.getElementById("guidelinesList");
  const rules = (DATA.guidelines && DATA.guidelines.seven_boundary_rules) || {{}};
  for (const [k, v] of Object.entries(rules)) {{
    const li = document.createElement("li");
    li.textContent = k + ": " + v;
    gl.appendChild(li);
  }}

  function saveState() {{
    try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); }} catch (_e) {{}}
    updateProgress();
  }}

  function updateProgress() {{
    let readableTotal = 0, readableDone = 0, claimsTotal = 0;
    for (const it of DATA.items) {{
      const lm = it.locked_material || {{}};
      const readable = Boolean(lm.readable_for_annotation) && lm.access_status === "ok";
      const st = state.items[it.edge_id];
      if (readable) {{
        readableTotal++;
        if (st && st.reviewed) readableDone++;
      }}
      if (st && st.claims) claimsTotal += st.claims.length;
    }}
    document.getElementById("progressText").textContent =
      `Lock SHA-256: ${{DATA.lock_sha256.slice(0, 16)}}… ｜ 可读已核对: ${{readableDone}} / ${{readableTotal}}（另有 ${{DATA.items.length - readableTotal}} 篇覆盖损失自动保留）｜ 已录主张单元: ${{claimsTotal}}`;
  }}

  function render() {{
    const container = document.getElementById("itemsContainer");
    container.innerHTML = "";
    for (const it of DATA.items) {{
      const lm = it.locked_material || {{}};
      const readable = Boolean(lm.readable_for_annotation) && lm.access_status === "ok";
      const st = state.items[it.edge_id];
      const tgt = DATA.targets[it.target_work_id] || {{ title: it.target_work_id }};
      const card = document.createElement("div");
      card.className = "card" + (readable ? "" : " loss");

      const pdfAbs = lm.cache_filename ? ("file://" + DATA.repo_root + "/" + lm.cache_filename) : "";
      const pdfLinkHtml = (readable && lm.cache_filename)
        ? `<a href="${{pdfAbs}}" target="_blank" rel="noopener" class="mono">${{lm.cache_filename}}</a>`
        : `<span class="mono">${{lm.access_status || "unavailable"}}</span>`;

      card.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;">
          <div>
            <span class="badge">#${{it.item_index}}</span>
            <span class="badge ${{readable ? 'badge-ok' : 'badge-loss'}}">${{readable ? ('可读全文 ' + (lm.page_count || '?') + ' 页') : ('覆盖损失: ' + (lm.access_status || 'unavailable'))}}</span>
            <span class="badge">${{it.blind_stratum || ''}}</span>
            <strong>${{it.title || it.citing_work_id}}</strong> (${{it.year || '—'}})
            <div class="mono" style="color:#475569;margin-top:4px;">
              edge=${{it.edge_id}} ｜ version=${{lm.locked_version_id || '—'}} ｜ sha256=${{(lm.content_sha256 || 'none').slice(0, 16)}}
            </div>
            <div style="font-size:12.5px;color:#334155;margin-top:3px;">
              <strong>目标代表作</strong>：${{tgt.title}} (${{it.target_work_id}}) ｜ <strong>锁定 PDF</strong>：${{pdfLinkHtml}}
              ${{lm.source_url ? ` ｜ <a href="${{lm.source_url}}" target="_blank" rel="noopener">原始来源参考</a>` : ''}}
            </div>
          </div>
          ${{readable ? `
          <div style="display:flex;gap:8px;align-items:center;">
            <label style="display:flex;align-items:center;gap:5px;margin:0;cursor:pointer;font-size:13px;color:#0f172a;">
              <input type="checkbox" class="rev-chk" ${{st.reviewed ? 'checked' : ''}} style="width:auto;" /> 已完成本篇核查
            </label>
            <button type="button" class="btn-primary add-claim-btn">+ 添加主张单元</button>
          </div>` : ''}}
        </div>
        <div style="margin-top:8px;">
          <input type="text" class="rat-inp" placeholder="本篇仲裁说明 / 无实质引用或未绑定原因（如：全文仅在 Related Work 泛泛提及，或 NeurIPS 主文缺参考文献页）" value="${{(st.rationale || '').replace(/"/g, '&quot;')}}" style="width:100%;" ${{readable ? '' : 'readonly'}} />
        </div>
        <div class="claims-list"></div>
      `;

      const ratInp = card.querySelector(".rat-inp");
      ratInp.addEventListener("input", () => {{ st.rationale = ratInp.value; saveState(); }});

      if (readable) {{
        const revChk = card.querySelector(".rev-chk");
        revChk.addEventListener("change", () => {{ st.reviewed = revChk.checked; saveState(); }});
        card.querySelector(".add-claim-btn").addEventListener("click", () => {{
          st.claims.push({{
            object: tgt.title.split(":")[0].trim(),
            operation: "discuss",
            purpose: "literature_context",
            modification: "not_applicable",
            eval_polarity: "none",
            eval_target: "target_work",
            eval_basis: "",
            scope: "Related Work",
            pages_csv: "",
            quote: ""
          }});
          st.reviewed = true;
          saveState();
          render();
        }});
      }}

      const claimsList = card.querySelector(".claims-list");
      (st.claims || []).forEach((cl, cIdx) => {{
        const proj = projectSemantics(cl);
        const box = document.createElement("div");
        box.className = "claim-box";
        box.innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <strong>主张 #${{cIdx + 1}} <span class="badge badge-ok">自动投影: action=${{proj.action}} / sentiment=${{proj.sentiment}}</span></strong>
            <button type="button" class="btn-danger del-btn">删除</button>
          </div>
          <div class="grid">
            <label>对象 (object)<input type="text" data-k="object" value="${{(cl.object || '').replace(/"/g, '&quot;')}}" /></label>
            <label>操作 (operation)
              <select data-k="operation">
                ${{["use","adapt","extend","compare","inspired_by","discuss","mention"].map(v => `<option value="${{v}}" ${{cl.operation===v?'selected':''}}>${{v}}</option>`).join("")}}
              </select>
            </label>
            <label>用途 (purpose)
              <select data-k="purpose">
                ${{["proposed_system_backbone","module_or_inference","experimental_baseline","dataset_generation","resource_or_weights_reuse","evaluation_protocol","conceptual_or_methodological_inspiration","literature_context","other"].map(v => `<option value="${{v}}" ${{cl.purpose===v?'selected':''}}>${{v}}</option>`).join("")}}
              </select>
            </label>
            <label>改动程度 (modification)
              <select data-k="modification">
                ${{["none","config_or_hyperparam","partial_component","structural_or_architectural","not_applicable","unknown"].map(v => `<option value="${{v}}" ${{cl.modification===v?'selected':''}}>${{v}}</option>`).join("")}}
              </select>
            </label>
            <label>主观评价极性 (evaluation)
              <select data-k="eval_polarity">
                ${{["none","positive","negative","mixed"].map(v => `<option value="${{v}}" ${{(cl.eval_polarity||'none')===v?'selected':''}}>${{v}}</option>`).join("")}}
              </select>
            </label>
            <label>评价指向 (eval target)
              <select data-k="eval_target">
                ${{["target_work","joint_cited_works","citing_own_system","general_paradigm","other"].map(v => `<option value="${{v}}" ${{(cl.eval_target||'target_work')===v?'selected':''}}>${{v}}</option>`).join("")}}
              </select>
            </label>
            <label>语境范围 (scope)<input type="text" data-k="scope" value="${{(cl.scope || '').replace(/"/g, '&quot;')}}" /></label>
            <label>证据页码 (逗号分隔, 1-based)<input type="text" data-k="pages_csv" placeholder="如 3, 5" value="${{(cl.pages_csv || '').replace(/"/g, '&quot;')}}" /></label>
          </div>
          <div class="grid">
            <label>评价原词依据 (evaluation.basis，无主观评价留空)<input type="text" data-k="eval_basis" value="${{(cl.eval_basis || '').replace(/"/g, '&quot;')}}" /></label>
            <label>原文逐字短引 (verbatim quote)<textarea rows="2" data-k="quote" placeholder="直接从锁定 PDF 复制支撑原句">${{cl.quote || ''}}</textarea></label>
          </div>
        `;
        box.querySelector(".del-btn").addEventListener("click", () => {{
          st.claims.splice(cIdx, 1);
          saveState();
          render();
        }});
        box.querySelectorAll("[data-k]").forEach(el => {{
          el.addEventListener("change", () => {{
            cl[el.dataset.k] = el.value;
            saveState();
            if (["operation","purpose","modification","eval_polarity","eval_target"].includes(el.dataset.k)) render();
          }});
          if (el.tagName === "INPUT" || el.tagName === "TEXTAREA") {{
            el.addEventListener("input", () => {{ cl[el.dataset.k] = el.value; saveState(); }});
          }}
        }});
        claimsList.appendChild(box);
      }});
      container.appendChild(card);
    }}
    updateProgress();
  }}

  document.getElementById("exportBtn").addEventListener("click", () => {{
    const adjId = (state.adjudicator_id || "").trim();
    if (!adjId) {{ alert("请先填写标注/仲裁人 ID（不可留空）！"); return; }}

    const unreviewed = [];
    const missingZeroRationale = [];
    const missingEvidenceLoc = [];
    const pageOnlyClaims = [];
    for (const it of DATA.items) {{
      const lm = it.locked_material || {{}};
      const readable = Boolean(lm.readable_for_annotation) && lm.access_status === "ok";
      if (!readable) continue;
      const st = state.items[it.edge_id] || {{ reviewed: false, claims: [], rationale: "" }};
      if (!st.reviewed) {{
        unreviewed.push("#" + it.item_index + " " + it.citing_work_id);
        continue;
      }}
      const claims = st.claims || [];
      if (claims.length === 0 && (st.rationale || "").trim().length < 5) {{
        missingZeroRationale.push("#" + it.item_index + " " + it.citing_work_id);
      }}
      claims.forEach((cl, idx) => {{
        const pages = (cl.pages_csv || "").split(/[,\\s]+/).map(s => parseInt(s, 10)).filter(n => Number.isInteger(n) && n >= 1);
        const q = (cl.quote || "").trim();
        if (pages.length === 0 && !q) {{
          missingEvidenceLoc.push("#" + it.item_index + " 主张#" + (idx + 1));
        }} else if (pages.length > 0 && !q) {{
          pageOnlyClaims.push("#" + it.item_index + " 主张#" + (idx + 1));
        }}
      }});
    }}
    if (unreviewed.length > 0) {{
      alert("拒绝导出：仍有 " + unreviewed.length + " 篇可读论文未勾选「已完成本篇核查」：\\n" + unreviewed.slice(0, 8).join("、"));
      return;
    }}
    if (missingZeroRationale.length > 0) {{
      alert("拒绝导出：以下可读论文无主张单元，请填写不少于 5 字的仲裁说明（如未检出正文引用原因）：\\n" + missingZeroRationale.slice(0, 8).join("、"));
      return;
    }}
    if (missingEvidenceLoc.length > 0) {{
      alert("拒绝导出：以下主张单元缺少证据页码与原文短引（至少填一项）：\\n" + missingEvidenceLoc.slice(0, 8).join("、"));
      return;
    }}
    if (pageOnlyClaims.length > 0) {{
      const proceed = confirm(
        "提示：有 " + pageOnlyClaims.length + " 条主张仅填写了页码、未填写原文逐字短引（" +
        pageOnlyClaims.slice(0, 6).join("、") +
        "）。评测报告会将这些条目单独归入 page_only 粒度（不计入 span_or_quote 精确对齐）。\\n\\n点击「取消」返回补充逐字短引，或点击「确定」继续导出。"
      );
      if (!proceed) return;
    }}

    const outItems = DATA.items.map(it => {{
      const lm = it.locked_material || {{}};
      const readable = Boolean(lm.readable_for_annotation) && lm.access_status === "ok";
      const st = state.items[it.edge_id] || {{ reviewed: !readable, claims: [], rationale: "" }};
      const units = readable ? (st.claims || []).map(cl => {{
        const proj = projectSemantics(cl);
        const pages = (cl.pages_csv || "").split(/[,\\s]+/).map(s => parseInt(s, 10)).filter(n => Number.isInteger(n) && n >= 1);
        const evalObj = (cl.eval_polarity && cl.eval_polarity !== "none")
          ? {{ polarity: cl.eval_polarity, target: cl.eval_target || "target_work", basis: cl.eval_basis || null }}
          : null;
        return {{
          action: proj.action,
          sentiment: proj.sentiment,
          object: cl.object || "target_work",
          operation: cl.operation === "extend" ? "adapt" : cl.operation,
          purpose: cl.purpose,
          modification: cl.operation === "extend" && ["none","not_applicable","unknown"].includes(cl.modification) ? "structural_or_architectural" : cl.modification,
          evaluation: evalObj,
          scope: cl.scope || "cited_context",
          evidence_pages: pages,
          evidence_quotes: cl.quote && cl.quote.trim() ? [cl.quote.trim()] : []
        }};
      }}) : [];
      return {{
        item_index: it.item_index,
        edge_id: it.edge_id,
        target_work_id: it.target_work_id,
        citing_work_id: it.citing_work_id,
        title: it.title,
        year: it.year,
        doi: it.doi,
        blind_stratum: it.blind_stratum,
        locked_version_id: lm.locked_version_id || ("ver:" + it.citing_work_id + ":locked"),
        content_sha256: lm.content_sha256 || null,
        locked_material: lm,
        adjudicated_gold: {{
          adjudicator_id: adjId,
          reviewed: Boolean(st.reviewed),
          readable: readable,
          coverage_loss: !readable,
          gold_claim_units: units,
          adjudication_rationale: st.rationale || ""
        }}
      }};
    }});
    const doc = {{
      schema_version: 2,
      sheet_kind: "adjudicated_blind_gold_27",
      lock_manifest_sha256: DATA.lock_sha256,
      random_seed: DATA.random_seed,
      human_labels_populated: true,
      predictions_included: false,
      exported_at_utc: new Date().toISOString(),
      items: outItems
    }};
    const blob = new Blob([JSON.stringify(doc, null, 2) + "\\n"], {{ type: "application/json;charset=utf-8" }});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "blind_adjudicated_gold_27.json";
    a.click();
  }});

  document.getElementById("importFile").addEventListener("change", ev => {{
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {{
      try {{
        const imp = JSON.parse(String(reader.result));
        if (!Array.isArray(imp.items)) throw new Error("JSON 缺少 items 数组");
        for (const row of imp.items) {{
          const ag = row.adjudicated_gold || {{}};
          if (ag.adjudicator_id) state.adjudicator_id = ag.adjudicator_id;
          const units = (ag.gold_claim_units || []).map(u => ({{
            object: u.object || "target_work",
            operation: u.operation || "discuss",
            purpose: u.purpose || "literature_context",
            modification: u.modification || "not_applicable",
            eval_polarity: (u.evaluation && u.evaluation.polarity) ? u.evaluation.polarity : "none",
            eval_target: (u.evaluation && u.evaluation.target) ? u.evaluation.target : "target_work",
            eval_basis: (u.evaluation && u.evaluation.basis) ? u.evaluation.basis : "",
            scope: u.scope || "cited_context",
            pages_csv: (u.evidence_pages || []).join(", "),
            quote: ((u.evidence_quotes || [])[0]) || u.quote || ""
          }}));
          state.items[row.edge_id] = {{
            reviewed: Boolean(ag.reviewed),
            rationale: ag.adjudication_rationale || "",
            claims: units
          }};
        }}
        adjInput.value = state.adjudicator_id;
        saveState();
        render();
      }} catch (err) {{
        alert("导入失败: " + err);
      }}
    }};
    reader.readAsText(file, "utf-8");
  }});

  render();
}})();
</script>
</body>
</html>
"""


def render_blind_annotator(
    *,
    lock_path: Path = DEFAULT_LOCK,
    blank_sheet_path: Path = DEFAULT_BLANK,
    candidates_path: Path = DEFAULT_CANDIDATES,
    out_html_path: Path = DEFAULT_OUT,
) -> Path:
    raw_bytes = lock_path.read_bytes()
    lock_sha = hashlib.sha256(raw_bytes).hexdigest()
    lock_doc = json.loads(raw_bytes.decode("utf-8"))
    _assert_zero_prediction_leakage(lock_doc)

    guidelines: dict[str, Any] = {}
    if blank_sheet_path.is_file():
        blank_doc = json.loads(blank_sheet_path.read_text(encoding="utf-8"))
        _assert_zero_prediction_leakage(blank_doc)
        guidelines = dict(blank_doc.get("guidelines") or {})

    target_meta = _load_target_titles(candidates_path)
    html = build_html(
        lock_doc,
        lock_sha256=lock_sha,
        guidelines=guidelines,
        target_meta=target_meta,
        repo_root=REPO_ROOT,
    )
    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    out_html_path.write_text(html, encoding="utf-8")
    return out_html_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK, help="Path to blind_material_lock_27.json")
    parser.add_argument("--blank", type=Path, default=DEFAULT_BLANK, help="Optional blank adjudication guidelines JSON")
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES, help="Path to data/shared/candidates.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output offline HTML path")
    args = parser.parse_args()
    out = render_blind_annotator(
        lock_path=args.lock,
        blank_sheet_path=args.blank,
        candidates_path=args.candidates,
        out_html_path=args.out,
    )
    print(f"Rendered offline blind annotator workbench -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
