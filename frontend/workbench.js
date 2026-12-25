// Workbench Homepage (#workspace), Run Detail (#run/<id>), and Comparison (#compare).
// Cleanly integrates with local serve.py APIs when online, while staying 100% usable offline.
const wb = {
  online: false,
  live: false,
  runs: [],
  defaults: null,
  status: {},
  mode: 'preset', // 'preset' | 'custom'
  waiting: false,
  timer: null,
};

const wbRoles = {
  scholar_compiler: '核验学者身份与调研范围',
  contribution_extractor: '提取代表作核心贡献',
  lead_selector: '筛选施引候选线索',
  explorer: '检索并阅读施引全文',
  l4_verifier: '独立交叉复核评价归属',
  report_synthesizer: '撰写正式调研报告',
};

async function wbApi(path, body) {
  const res = await fetch(
    '/api/' + path,
    body
      ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Atlas-Request': '1' },
          body: JSON.stringify(body),
        }
      : { cache: 'no-store' },
  );
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw Error(data.error || '本机服务请求失败，请检查服务状态。');
  return data;
}

async function initWorkbench() {
  if (location.protocol !== 'http:' || location.hostname !== '127.0.0.1') return;
  try {
    const [status, history] = await Promise.all([wbApi('status'), wbApi('runs')]);
    if (!status.atlas) return;
    wb.online = true;
    wb.live = !!status.live;
    wb.status = status;
    wb.runs = history.runs || [];
    wb.defaults = history.defaults;
    if (['workspace', 'run', 'compare'].includes(tab)) render();
  } catch {
    wb.online = false;
  }
}

function wbStatusBanner() {
  const s = wb.status;
  if (!s?.message) return '';
  const p = s.progress || {};
  const live = s.busy && s.action === 'live';
  const title = live && p.last?.role ? wbRoles[p.last.role] || '正在调研' : s.message;
  return `<div class="ca-inline-note ${s.ok === false ? 'is-error' : ''}" role="status">
    <div class="pair">
      <strong>${esc(title)}</strong>
      ${s.result ? `<a href="#run/${esc(s.result)}" style="font-weight:600">查看本次结果 →</a>` : ''}
    </div>
    ${
      live && p.total
        ? `<div class="pair" style="margin-top:4px;font-size:12px">
            <span>${p.decided ? '正式核查进度' : '首轮核查进度'}：${p.done} / ${p.total} 篇</span>
            <span class="mono">已用请求 ${p.used_requests ?? 0} 次</span>
          </div>
          <div class="ca-replay-track" style="margin-top:5px"><div class="ca-replay-fill" style="width:${Math.min(100, Math.round((100 * p.done) / p.total))}%"></div></div>`
        : ''
    }
  </div>`;
}

async function wbPoll() {
  clearTimeout(wb.timer);
  try {
    const wasBusy = wb.status.busy;
    wb.status = await wbApi('status');
    const host = $('#wb-status-host');
    if (host) host.innerHTML = wbStatusBanner();
    if (wb.status.busy) {
      wb.timer = setTimeout(wbPoll, 1400);
    } else if (wasBusy || wb.waiting) {
      wb.waiting = false;
      const history = await wbApi('runs');
      wb.runs = history.runs || [];
      if (wb.status.result && wb.status.action === 'live') {
        location.hash = 'run/' + wb.status.result;
      } else if (tab === 'workspace') {
        workspacePage();
      }
    }
  } catch {
    wb.timer = setTimeout(wbPoll, 4000);
  }
}

async function wbSubmit(actionName, payload) {
  if (wb.waiting || wb.status.busy) return;
  wb.waiting = true;
  try {
    wb.status = await wbApi(actionName, payload);
    const host = $('#wb-status-host');
    if (host) host.innerHTML = wbStatusBanner();
    if (wb.status.busy) wbPoll();
    else wb.waiting = false;
  } catch (err) {
    wb.waiting = false;
    wb.status = { ok: false, message: err.message };
    const host = $('#wb-status-host');
    if (host) host.innerHTML = wbStatusBanner();
  }
}

function workspaceHistoryHtml() {
  if (!wb.online) {
    const bound = studies.filter((r) => r.binding === 'bound').length;
    return `<div class="ca-history-list">
      <div class="ca-run-row is-head"><span>学者与范围</span><span>代表作</span><span>全文可读</span><span>实质正向</span><span style="text-align:right">操作</span></div>
      <div class="ca-run-row">
        <div class="ca-run-name"><b>俞凯 · 上海交通大学（内置核验样本）</b><small>代表作窗口 ${run.scope.year_from}–${run.scope.year_to} · 截止 ${esc(run.scope.citation_cutoff_date)}</small></div>
        <span class="mono">3 篇</span>
        <span class="mono">${bound} / ${studies.length}</span>
        <span class="mono" style="color:var(--accent);font-weight:600">${stats.tier12_works} 篇</span>
        <div class="ca-run-actions"><a href="#formal">打开演示 →</a><a href="#reader">证据阅读</a></div>
      </div>
    </div>`;
  }
  if (!wb.runs.length) {
    return '<div class="ca-panel"><p style="color:var(--muted)">本机尚未生成已完成的历史调研记录，可直接在上方发起调研或进入俞凯完整案例演示。</p></div>';
  }
  return `<div class="ca-history-list">
    <div class="ca-run-row is-head"><span>学者与时间</span><span>代表作</span><span>全文可读</span><span>实质正向</span><span style="text-align:right">操作</span></div>
    ${wb.runs
      .map((r) => {
        const dt = new Date(r.time).toLocaleString('zh-CN', { hour12: false });
        const tier = r.tier12 ?? r.stats.substantive_usage_or_reuse_works;
        return `<div class="ca-run-row">
          <div class="ca-run-name">
            <b>${esc(r.name)} <span style="font-weight:400;color:var(--muted)">(${r.scope.year_from}–${r.scope.year_to})</span></b>
            <small>${esc(dt)}</small>
          </div>
          <span class="mono">${r.works} 篇</span>
          <span class="mono">${r.stats.readable_fulltext_works} / ${r.stats.deduplicated_citing_works}</span>
          <span class="mono" style="color:var(--accent);font-weight:600">${tier} 篇</span>
          <div class="ca-run-actions">
            <a href="#run/${esc(r.id)}">查看结果</a>
            <button data-wb-replay="${esc(r.id)}">离线复验</button>
          </div>
        </div>`;
      })
      .join('')}
  </div>`;
}

function workspacePage() {
  const bound = studies.filter((r) => r.binding === 'bound').length;
  const d = wb.defaults || {
    start: run.scope.year_from,
    end: run.scope.year_to,
    initial: discovery.sampling.initial_pairs_per_work,
    extra: discovery.sampling.max_supplement_pairs_per_work,
    cutoff: run.scope.citation_cutoff_date,
    requests: run.budget.max_llm_requests,
  };
  const numInput = (label, name, min, max) =>
    `<label>${label}<input type="number" name="${name}" required min="${min}" max="${max}" value="${d[name]}"></label>`;

  $('#main').innerHTML = `
    <div class="ca-wb-head">
      <h1>学者学术引用调研工作台</h1>
      <p>输入学者信息发起基于全文证据的引用核查，或直接进入俞凯完整案例演示，同屏核对原文短引、PDF 原页高亮与撤证影响。</p>
    </div>

    <div class="ca-wb-grid">
      <section class="ca-panel" aria-label="发起新的学者调研">
        <div class="ca-panel-head">
          <h2>发起学者调研</h2>
          <div class="ca-seg" role="group" aria-label="调研模式">
            <button type="button" data-wb-mode="preset" aria-pressed="${wb.mode === 'preset'}">俞凯预设</button>
            <button type="button" data-wb-mode="custom" aria-pressed="${wb.mode === 'custom'}">自定义学者</button>
          </div>
        </div>
        <div id="wb-status-host">${wbStatusBanner()}</div>
        <form id="wb-form" style="display:grid;gap:14px">
          <div class="ca-fields" id="wb-preset-box" ${wb.mode === 'preset' ? '' : 'hidden'}>
            ${numInput('代表作起始年', 'start', 1900, 2100)}
            ${numInput('代表作结束年', 'end', 1900, 2100)}
            ${numInput('每篇初抽论文数', 'initial', 1, 100)}
            ${numInput('每篇最多补查数', 'extra', 0, 20)}
            <label>引用检索截止日期<input type="date" name="cutoff" required value="${esc(d.cutoff)}"></label>
            ${numInput('请求次数上限', 'requests', 47, d.requests)}
          </div>
          <div class="ca-fields" id="wb-custom-box" ${wb.mode === 'custom' ? '' : 'hidden'}>
            <label>学者姓名<input name="name" required maxlength="80" placeholder="例如：俞凯"></label>
            <label>英文名（选填）<input name="english" maxlength="100" placeholder="例如：Kai Yu"></label>
            <label class="wide">所属机构<input name="affiliation" required maxlength="180" placeholder="例如：上海交通大学"></label>
            <label class="wide">官方学者主页（选填）<input type="url" name="homepage" pattern="https?://.+" maxlength="250" placeholder="https:// 或 http:// 高校主页（留空可自动发现）"></label>
            <label>ORCID（选填）<input name="orcid" maxlength="60" placeholder="例如：0000-0002-7102-9826"></label>
            <label>OpenAlex ID（选填）<input name="author_id" maxlength="30" placeholder="例如：A5043098653"></label>
            <label class="wide">研究领域提示（选填）<input name="focus" maxlength="200" placeholder="重名学者院系/学科消歧线索（选填）"></label>
          </div>
          ${
            wb.online
              ? `<div class="links">
                  <button type="submit" data-wb-action="validate" class="outline">离线校验配置</button>
                  <button type="submit" data-wb-action="live" class="primary" ${wb.live ? '' : 'disabled'}>启动联网调研 →</button>
                </div>
                ${wb.live ? '' : '<div class="ca-inline-note">当前本机服务为离线安全模式（支持配置校验、历史对比与完整性复验）。如需联网启动新调研，请运行 <code>python frontend/serve.py --allow-live</code>。</div>'}`
              : `<div class="ca-inline-note">当前为离线单文件模式。在项目根目录运行 <code>python frontend/serve.py --allow-live</code> 即可在本机开启配置校验与任意学者联网调研；右侧可直接浏览完整案例演示。</div>`
          }
        </form>
      </section>

      <aside class="ca-demo-card" aria-label="俞凯完整案例演示">
        <span class="ca-pill-accent">完整案例演示 · 可离线核验</span>
        <h2>俞凯（Kai Yu）代表作引用核验</h2>
        <div class="ca-demo-stats">
          <div><strong>${studies.length}</strong><span>正式抽样</span></div>
          <div><strong>${bound}</strong><span>核实全文</span></div>
          <div><strong>${stats.tier12_works}</strong><span>实质正向</span></div>
        </div>
        <ul class="ca-demo-bullets">
          <li><strong>${stats.used_works} 篇</strong>方法采用或资源复用、<strong>${stats.strict_tier12} 篇</strong>严格独立正向、<strong>${stats.claims} 条</strong>绑定页码主张</li>
          <li>单屏对照英文原句、本机 PDF 原页黄色定位与单条撤证检验</li>
          <li>完整披露独立交叉复核案例、开源生态与独立候补探索</li>
        </ul>
        <div class="ca-demo-cta">
          <a href="#formal" class="primary">▶ 进入俞凯完整案例演示 →</a>
          <div class="ca-demo-sublinks">
            ${run.files['report.html'] ? `<a href="${esc(run.files['report.html'])}" target="_blank" rel="noopener">阅读正式报告 ↗</a>` : ''}
            <a href="#reader">全文证据阅读器</a>
            <a href="#lab">实验与基准评测</a>
          </div>
        </div>
      </aside>
    </div>

    <section class="ca-history-sec" aria-label="历史调研记录">
      <div class="ca-panel-head">
        <div>
          <h2>历史调研记录</h2>
          <p style="font-size:13px;color:var(--muted);margin-top:2px">${wb.online ? `共检测到本机 ${wb.runs.length} 份已完成且通过校验的调研记录，支持单次查阅与双次横向对比。` : '离线模式展示内置冻结核验样本；启动本机服务后自动汇总全部历史运行记录。'}</p>
        </div>
        <div class="links">
          ${wb.online && wb.runs.length >= 2 ? '<a href="#compare" class="outline">横向对比记录</a>' : ''}
          <a href="#reader" class="outline">打开全量证据阅读器</a>
        </div>
      </div>
      ${workspaceHistoryHtml()}
    </section>`;

  const form = $('#wb-form');
  if (form) {
    const syncDisabled = () => {
      $('#wb-preset-box').querySelectorAll('input').forEach((i) => (i.disabled = wb.mode !== 'preset'));
      $('#wb-custom-box').querySelectorAll('input').forEach((i) => (i.disabled = wb.mode !== 'custom'));
    };
    syncDisabled();
    form.onsubmit = (e) => {
      e.preventDefault();
      if (!wb.online) return;
      const cfg = { mode: wb.mode, ...Object.fromEntries(new FormData(form)) };
      for (const inp of form.querySelectorAll('input[type=number]:enabled')) cfg[inp.name] = +inp.value;
      const act = e.submitter?.dataset.wbAction || 'validate';
      if (act === 'live' && !confirm('即将联网检索文献并执行调研，确认开始？')) return;
      wbSubmit(act, { config: cfg, confirmed: act === 'live' });
    };
  }
  if (wb.status.busy) wbPoll();
}

async function runDetailPage(runId) {
  if (!wb.online) {
    location.hash = 'workspace';
    return;
  }
  $('#main').innerHTML = '<p style="color:var(--muted);padding:24px 0">正在读取历史调研记录…</p>';
  try {
    const r = await wbApi('runs/' + encodeURIComponent(runId));
    const s = r.stats;
    const tier = r.tier12 ?? s.substantive_usage_or_reuse_works;
    const strict = r.impact?.counts?.strict?.tier12;
    const dt = new Date(r.time).toLocaleString('zh-CN', { hour12: false });
    const fileLink = (fname, label) =>
      r.files.includes(fname)
        ? `<a class="outline" target="_blank" rel="noopener" href="/api/runs/${esc(r.id)}/${fname}" ${fname.startsWith('report') ? '' : 'download'}>${label}</a>`
        : '';

    const rowsHtml = r.edges
      .map((edge) => {
        const items = r.items.filter((i) => i.edge === edge.edge_id);
        const title = r.titles[edge.citing_work_id] || edge.citing_work_id;
        const claims = items.filter((i) => !i.person_name);
        const tag = !claims.length
          ? missing[edge.access] || '未获全文'
          : [...new Set(claims.map((c) => purpose[c.action] || c.action))].join(' / ');
        return `<details style="padding:13px 18px;border-top:1px solid var(--line)">
          <summary style="display:flex;justify-content:space-between;gap:12px;font-weight:550">
            <span>${esc(title)}</span>
            <span style="font-size:12.5px;color:var(--muted);flex:none">${esc(tag)}</span>
          </summary>
          <div style="margin-top:10px;display:grid;gap:8px">
            ${
              items.length
                ? items
                    .map(
                      (i) =>
                        `<div style="font-size:13.5px;line-height:1.6"><strong>${esc(i.person_name ? '共同署名 · ' + i.person_name : purpose[i.action] || i.action)}</strong>　${esc(i.text)}</div>`,
                    )
                    .join('')
                : '<p style="font-size:13px;color:var(--muted)">该篇未取得可核查全文，保留在统计分母中。</p>'
            }
          </div>
        </details>`;
      })
      .join('');

    $('#main').innerHTML = `
      <div class="ca-panel-head" style="margin-bottom:18px">
        <div>
          <a href="#workspace" style="font-size:13px;font-weight:550">← 返回工作台</a>
          <h1 style="font-size:26px;font-weight:650;margin-top:6px">${esc(r.name)} · 历史调研记录</h1>
          <p style="font-size:13px;color:var(--muted);margin-top:2px">${esc(dt)} · 代表作窗口 ${r.scope.year_from}–${r.scope.year_to} · 截止 ${esc(r.scope.citation_cutoff_date)}</p>
        </div>
        <div class="links">
          <button class="outline" data-wb-replay="${esc(r.id)}">离线完整性复验</button>
          ${fileLink('report.html', '阅读原始报告')}
          ${fileLink('report.pdf', '下载 PDF')}
        </div>
      </div>
      <div id="wb-status-host" style="margin-bottom:14px">${wbStatusBanner()}</div>
      <div class="ca-panel" style="margin-bottom:18px">
        <div class="ca-causal" style="margin-top:0">
          <div class="ca-causal-item"><strong>${s.deduplicated_citing_works}</strong><span>篇正式抽样</span></div>
          <span class="ca-causal-sep">→</span>
          <div class="ca-causal-item"><strong>${s.readable_fulltext_works}</strong><span>篇核实全文</span></div>
          <span class="ca-causal-sep">→</span>
          <div class="ca-causal-item is-accent"><strong>${tier}</strong><span>篇实质正向引用</span></div>
        </div>
        <p style="font-size:13.5px;color:var(--muted)">
          包含 <strong>${s.substantive_usage_or_reuse_works} 篇</strong>方法采用或资源复用、<strong>${s.explicit_positive_evaluation_works} 篇</strong>明确正面评价${strict != null ? `、<strong>${strict} 篇</strong>严格独立正向` : ''}；另有 <strong>${s.verified_notable_coauthor_works} 篇</strong>含著名学者共同署名（排除自引）。
        </p>
      </div>
      <div class="ca-history-list">${rowsHtml}</div>
      ${
        r.one_hop
          ? `<details class="ca-drawer" style="margin-top:16px"><summary>独立候补探索（${r.one_hop.summary.works} 篇 · ${r.one_hop.summary.tier12} 篇实质正向，不计入正式统计）</summary>
              <div class="ca-x-list">${r.one_hop.results
                .map((x) => `<div class="ca-x-row"><strong>${esc(x.title)}</strong><div style="color:var(--muted)">${esc(x.findings?.[0]?.text || '')}</div></div>`)
                .join('')}</div></details>`
          : ''
      }`;
  } catch (err) {
    $('#main').innerHTML = `<div class="ca-panel"><p style="color:var(--rust)">${esc(err.message)}</p><a href="#workspace">返回工作台</a></div>`;
  }
}

function compareRunsPage() {
  if (!wb.online || wb.runs.length < 2) {
    location.hash = 'workspace';
    return;
  }
  const fields = [
    ['deduplicated_citing_works', '去重施引论文'],
    ['readable_fulltext_works', '可读全文篇数'],
    ['substantive_usage_works', '方法采用或扩展'],
    ['resource_reuse_works', '资源或协议复用'],
    ['explicit_positive_evaluation_works', '明确正面评价'],
    ['notable_coauthor_with_substantive_positive_works', '著名学者共同署名的实质正向引用'],
  ];
  $('#main').innerHTML = `
    <div class="ca-panel-head" style="margin-bottom:20px">
      <div>
        <a href="#workspace" style="font-size:13px;font-weight:550">← 返回工作台</a>
        <h1 style="font-size:26px;font-weight:650;margin-top:6px">历史调研横向对比</h1>
        <p style="font-size:13.5px;color:var(--muted);margin-top:2px">各次调研独立抽样与去重；范围或时间不同，计数差异不直接衡量准确率。</p>
      </div>
    </div>
    <div class="ca-two-col">
      ${[0, 1]
        .map(
          (slot) => `<div class="ca-panel">
            <select data-wb-cmp="${slot}" aria-label="选择调研记录 ${slot + 1}" style="width:100%">
              ${wb.runs
                .map(
                  (r, i) =>
                    `<option value="${i}" ${i === slot ? 'selected' : ''}>${esc(r.name)} · ${esc(new Date(r.time).toLocaleString('zh-CN', { hour12: false }))}</option>`,
                )
                .join('')}
            </select>
            <div id="wb-cmp-${slot}"></div>
          </div>`,
        )
        .join('')}
    </div>`;
  function paint(slot, idx) {
    const r = wb.runs[idx];
    const tier = r.tier12 ?? r.stats.substantive_usage_or_reuse_works;
    $('#wb-cmp-' + slot).innerHTML = `
      <div style="display:grid;gap:8px;margin-top:4px">
        <div class="pair"><span>实质正向引用（总计）</span><strong class="mono" style="color:var(--accent)">${tier} 篇</strong></div>
        ${fields
          .map(
            ([k, lbl]) =>
              `<div class="pair" style="border-top:1px solid var(--line);padding-top:7px"><span>${lbl}</span><strong class="mono">${r.stats[k] ?? '—'}</strong></div>`,
          )
          .join('')}
        <div style="padding-top:8px"><a href="#run/${esc(r.id)}" style="font-weight:600">打开该次完整记录 →</a></div>
      </div>`;
  }
  document.querySelectorAll('[data-wb-cmp]').forEach((sel) => {
    const slot = Number(sel.dataset.wbCmp);
    sel.onchange = () => paint(slot, Number(sel.value));
    paint(slot, slot);
  });
}

document.addEventListener('click', (e) => {
  const btnEl = e.target.closest('button');
  if (!btnEl) return;
  const d = btnEl.dataset;
  if (d.wbMode) {
    wb.mode = d.wbMode;
    workspacePage();
    return;
  }
  if (d.wbReplay) {
    wbSubmit('replay', { id: d.wbReplay });
  }
});
