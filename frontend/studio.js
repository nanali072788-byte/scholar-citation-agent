'use strict';
const $ = (s) => document.querySelector(s),
  main = $('main'),
  notice = $('#notice');
const esc = (v) =>
  String(v ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
const date = (v) => new Date(v).toLocaleString('zh-CN', { hour12: false });
const metrics = {
  deduplicated_citing_works: '去重施引论文',
  readable_fulltext_works: '可读全文',
  substantive_usage_works: '采用或扩展',
  resource_reuse_works: '资源复用',
  explicit_positive_evaluation_works: '正面评价',
  notable_coauthor_with_substantive_positive_works: '知名学者共同署名的实质正向引用',
};
const action = {
  adopt: '方法采用',
  extend: '方法扩展',
  reuse_resource: '资源复用',
  mention: '提及',
  background: '背景',
  compare: '实验对比',
  evaluate: '评价',
  critique: '局限性',
};
const eventNames = {
  online_honor_verification: '核实荣誉',
  acquire_unavailable: '原文不可得',
  model_turn: '分析材料',
  bind_target_reference: '核对参考文献',
  search_paper: '检索正文',
  read_pages: '扩读原页',
  submit_findings: '提交判断',
  l4_falsification: '证据复核',
};
const access = {
  no_link: '缺少原文链接',
  download_failed: '下载失败',
  unsupported_source: '来源暂不支持',
  ok: '已获取',
};
const timing = {
  strict_post_publication: '正式发表后',
  post_preprint_only: '仅确认晚于预印本',
  undetermined: '先后待核实',
  invalid_order: '时间顺序异常',
};
const kind = {
  body: '正文',
  work_contribution: '代表作贡献',
  byline: '作者署名',
  honor: '荣誉来源',
  date: '版本日期',
  reference_entry: '参考文献',
};
const apiPath = (r) => '/api/runs/' + r.id;
let library,
  status = {},
  timer,
  view = 0,
  waiting = false;
async function api(path, data) {
  const res = await fetch(
    '/api/' + path,
    data
      ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Atlas-Request': '1' },
          body: JSON.stringify(data),
        }
      : {},
  );
  const v = await res.json().catch(() => ({}));
  if (!res.ok) throw Error(v.error || '读取失败，请检查服务和所选记录。');
  return v;
}
function warn(msg) {
  notice.hidden = false;
  notice.className = 'error';
  notice.textContent = msg;
  notice.scrollIntoView({ block: 'nearest' });
}
function sync() {
  document
    .querySelectorAll('[data-task]')
    .forEach(
      (b) => (b.disabled = waiting || status.busy || (b.dataset.task === 'live' && !status.live)),
    );
}
// Real requests are counted only after settlement. Keep pending work visible before sampling.
const roles = {
  scholar_compiler: '学者消歧与方案生成',
  contribution_extractor: '提取论文贡献',
  lead_selector: '筛选引用线索',
  explorer: '检索施引正文',
  l4_verifier: '复核证据',
  report_synthesizer: '撰写调研报告',
};
const requestState = {
  in_flight: '等待响应',
  completed: '已返回',
  failed_settled: '调用失败',
  needs_reconciliation: '待核对',
};
function streamTrack(titles, index) {
  return `<div class="stream-track">${titles.map((t, i) => `<span class="${i === index ? 'here' : i < index ? 'past' : ''}" ${i === index ? 'aria-current="step"' : ''}>${esc(t)}</span>`).join('')}</div>`;
}
function livePanel(s) {
  const p = s.progress || {},
    last = p.last,
    role = last?.role || '';
  const settled =
    p.used_requests != null
      ? `计入预算 ${p.used_requests} 次　·　全文请求 ${p.used_fulltext_fetches} 次`
      : '';
  const phase =
    role === 'report_synthesizer' ? 3 : p.total ? 2 : role && role !== 'scholar_compiler' ? 1 : 0;
  const current = last
    ? `${roles[role] || esc(role)} · ${requestState[last.status] || esc(last.status)}`
    : esc(s.message);
  return `<div class="row"><strong>${current}</strong><small>${settled}</small></div>
 ${streamTrack(['确认输入', '选文与抽样', '核查引用', '生成报告'], phase)}
 ${p.total ? `<div class="tools"><span>${p.decided ? '核查进度' : '初查进度'}　${p.done} / ${p.total}</span><progress aria-label="已处理引用" max="${p.total}" value="${p.done}"></progress></div>` : '<div class="sub">施引论文清单确定后显示逐篇进度。</div>'}
 ${p.targets?.length ? `<div class="sub">${p.targets.map(esc).join(' · ')}</div>` : ''}
 ${(p.recent || []).map((e) => `<div class="stream-entry"><b>${esc(e.citing_work_id)}</b> · ${esc(access[e.access] || e.access)}　${e.actions.map((a) => esc(eventNames[a] || a)).join(' → ')}　${e.review_status === 'completed' ? '核查完成' : '保留记录'}</div>`).join('')}`;
}

function feedback(s) {
  const changed =
    JSON.stringify(s) !== JSON.stringify(status) || notice.classList.contains('error') || notice.hidden;
  status = s;
  sync();
  if (changed) {
    const live = s.busy && s.action === 'live';
    notice.hidden = !s.message;
    notice.className = s.ok === false ? 'error' : live ? 'stream-live' : '';
    notice.innerHTML = live
      ? livePanel(s)
      : `<div class="row"><strong>${esc(s.message)}</strong>${s.result ? `<a href="#run/${s.result}">查看结果 →</a>` : ''}</div>`;
  }
  clearTimeout(timer);
  if (s.busy) timer = setTimeout(poll, 1200);
}

async function poll() {
  try {
    const wasBusy = status.busy;
    const s = await api('status');
    feedback(s);
    if ((waiting || wasBusy) && !s.busy) {
      waiting = false;
      sync();
      if (s.result && s.action === 'live') location.hash = 'run/' + s.result;
    }
  } catch {
    warn('与本机服务的连接中断，正在重试。');
    timer = setTimeout(poll, 4000);
  }
}
async function task(name, data) {
  if (status.busy || waiting) return;
  waiting = true;
  sync();
  try {
    const s = await api(name, data);
    feedback(s);
    if (!s.busy) {
      waiting = false;
      sync();
      if (s.result && name === 'live') location.hash = 'run/' + s.result;
    }
    notice.scrollIntoView({ block: 'nearest' });
  } catch (e) {
    waiting = false;
    sync();
    warn(e.message);
  }
}
function numbers(r) {
  const s = r.stats;
  const used = s.substantive_usage_or_reuse_works ?? (s.substantive_usage_works + s.resource_reuse_works);
  const tier12 = r.tier12 ?? used;
  const strict = r.impact?.counts?.strict?.tier12;
  return `<div class="numbers">${[
    ['代表作', r.works.length ?? r.works],
    ['可读全文 / 施引论文', `${s.readable_fulltext_works} <em>/ ${s.deduplicated_citing_works}</em>`],
    ['实质使用/复用', used],
    ['一、二档正向', strict != null ? `${tier12} <em>(严格 ${strict})</em>` : tier12],
  ]
    .map(([k, v]) => `<div><small>${k}</small><b>${v}</b></div>`)
    .join('')}</div>`;
}
function headline(r) {
  return `<p class="sub">${esc(date(r.time))}　·　${esc(r.model)}　·　${esc(r.study)}</p>`;
}
function historyView() {
  const { runs, skipped } = library;
  main.innerHTML = `<div class="row"><h1>调研记录</h1><div class="tools">${runs.length > 1 ? '<button id="compare">对比记录</button>' : ''}<a class="btn primary" href="#new">＋ 新建调研</a></div></div>
 <div id="comparison"></div>
 ${skipped ? `<p>${skipped} 份记录未通过校验。</p>` : ''}
 ${
   runs
     .map(
       (
         r,
       ) => `<section class="panel"><div class="row"><div><h2>${esc(r.name)} <small>　${r.scope.year_from} – ${r.scope.year_to}</small></h2>${headline(r)}</div>
 <a class="btn" href="#run/${r.id}">查看结果 →</a></div>${numbers(r)}
 <div class="row"><small>共 ${r.stats.total_citation_edges} 条引用关系 · ${r.stats.explicit_positive_evaluation_works} 篇含正面评价</small>
 <button data-task="replay" data-id="${r.id}">离线复验</button></div></section>`,
     )
     .join('') || '<p>可从新建调研开始。</p>'
 }`;
  if ($('#compare'))
    $('#compare').onclick = () => {
      const box = $('#comparison');
      if (box.innerHTML) {
        box.replaceChildren();
        return;
      }
      box.innerHTML = `<div class="compare">${[0, 1].map((i) => `<section class="panel"><select aria-label="记录 ${i + 1}">${runs.map((r, j) => `<option value="${j}" ${i === j ? 'selected' : ''}>${esc(r.name)} · ${esc(date(r.time))}</option>`).join('')}</select><div></div></section>`).join('')}</div><p class="sub">各次调查独立去重。样本、时间范围或模型不同，计数差异不能衡量准确率。</p>`;
      box.querySelectorAll('select').forEach((sel) => {
        sel.onchange = () => {
          const r = runs[sel.value];
          sel.nextElementSibling.innerHTML =
            headline(r) +
            Object.entries(metrics)
              .map(([k, n]) => `<div class="line"><strong>${n}</strong>${r.stats[k] ?? '—'}</div>`)
              .join('');
        };
        sel.onchange();
      });
    };
}
function formView() {
  const d = library.defaults;
  const number = (label, key, min, max) =>
    `<label>${label}<input type="number" name="${key}" required min="${min}" max="${max}" value="${d[key]}"></label>`;
  main.innerHTML = `<h1>新建调研</h1><form id="create" class="grid">
 <section class="panel"><label>调研对象<select name="mode"><option value="preset">俞凯 · 上海交通大学</option><option value="custom">其他学者</option></select></label>
 <div class="fields" id="preset">${number('代表作起始年', 'start', 1900, 2100)}${number('代表作结束年', 'end', 1900, 2100)}
 ${number('每篇初抽', 'initial', 1, 100)}${number('每篇最多补查', 'extra', 0, 20)}
 <label>引用截止日期<input name="cutoff" type="date" required value="${d.cutoff}"></label>
 ${number('模型调用上限（次）', 'requests', 47, d.requests)}</div>
 <div class="fields" id="custom" hidden><label>姓名<input name="name" required maxlength="80"></label><label>英文名（选填）<input name="english" maxlength="100"></label>
 <label class="wide">所属机构<input name="affiliation" required maxlength="180"></label><label class="wide">学者主页（选填）<input type="url" name="homepage" pattern="https?://.+" placeholder="https:// 或 http://（留空自动发现）" maxlength="250"></label><label>ORCID（选填）<input name="orcid" maxlength="60" placeholder="0000-0000-0000-0000"></label><label>OpenAlex ID（选填）<input name="author_id" maxlength="30" placeholder="A..."></label><label class="wide">研究领域（选填）<input name="focus" maxlength="200"></label></div>
 <div class="tools"><button type="submit" data-task="validate">校验输入</button><button type="submit" data-task="live" class="primary">启动调研 →</button></div></section>
 <aside class="panel"><h2>调研方案</h2><div id="plan"></div>
 <p class="sub">校验输入和离线复验均不调用模型。${status.live ? '启动后将联网并消耗模型额度。' : '联网调研未启用。配置模型后，用以下命令启动本机服务。'}</p>
 ${status.live ? '' : '<code>python frontend/serve.py --allow-live</code>'}
 <details><summary>已有调查</summary><a href="#history">打开调研记录，离线复验 →</a></details></aside></form>`;
  const f = $('#create'),
    els = f.elements;
  function preview() {
    if (!status.busy && (status.action !== 'live' || status.ok !== false)) notice.hidden = true;
    const custom = els.mode.value === 'custom';
    for (const id of ['preset', 'custom']) {
      const node = $('#' + id);
      node.hidden = (id === 'custom') !== custom;
      node.querySelectorAll('input').forEach((i) => (i.disabled = node.hidden));
    }
    const n = +els.initial.value,
      m = +els.extra.value;
    els.end.min = els.start.value || 1900;
    els.cutoff.min = els.end.value + '-01-01';
    $('#plan').innerHTML = custom
      ? `<p>Agent 根据学者线索核验身份，生成时间范围和研究方向。每篇初抽 ${d.initial} 篇，最多补查 ${d.extra} 篇，调用上限沿用项目配置。</p>`
      : `<p>按语音处理、口语对话和语言理解三个方向筛选代表作。</p><div class="line"><strong>每篇最多核查</strong>${n + m} 篇</div>${['学者线索', '贡献线索', '随机抽样'].map((t, i) => `<div class="line"><strong>${t}</strong>${Math.floor((n + 2 - i) / 3)} 篇</div>`).join('')}<p class="sub">保留获取失败的记录。是否补查由初查证据决定。</p>`;
  }
  f.oninput = preview;
  preview();
  f.onsubmit = (e) => {
    e.preventDefault();
    const config = Object.fromEntries(new FormData(f));
    for (const i of f.querySelectorAll('input[type=number]:enabled')) config[i.name] = +i.value;
    const name = e.submitter?.dataset.task || 'validate';
    if (
      name === 'live' &&
      !confirm('将联网检索论文并调用模型，消耗所配置账户的额度。确认开始本次调研？')
    )
      return;
    task(name, { config, confirmed: name === 'live' });
  };
}

function source(e, label) {
  if (!e) return '';
  let url = e.source_url || '';
  if (!/^https?:\/\/[^/]/i.test(url)) return '';
  if (/^arXiv:\d+\.\d+v\d+$/.test(e.version_id) && url.startsWith('https://arxiv.org/pdf/'))
    url = 'https://arxiv.org/pdf/' + e.version_id.slice(6);
  if (e.page) url = url.split('#')[0] + '#page=' + e.page;
  return `<a target="_blank" rel="noopener noreferrer" href="${esc(url)}">${esc(label || (e.page ? '第 ' + e.page + ' 页' : '原始来源'))} ↗</a>`;
}
function cite(r, k) {
  const e = r.evidence[k];
  return `<button class="ref" data-key="${esc(k)}">${esc(kind[e.kind] || e.kind)}${e.page ? ' · 第 ' + esc(e.page) + ' 页' : ''} ${esc(e.display_id)}</button>`;
}
function openSource(r, key) {
  const e = r.evidence[key];
  $('#excerpt').innerHTML = `<h2 id="source">${esc(e.display_id)} · ${esc(kind[e.kind] || e.kind)}</h2>
 <p class="sub">${esc(r.titles[e.work_id])}</p><blockquote><mark>${esc(e.quote)}</mark></blockquote>
 <div class="row"><small>${esc(e.version_id)}</small>${source(e)}</div>`;
  $('dialog').showModal();
}
function label(i) {
  if (i.person_name)
    return '共同署名 · ' + i.person_name + ' · ' + i.honor + (i.awarded_at ? ' ' + i.awarded_at : '');
  return (
    (action[i.action] || i.action) +
    (i.sentiment === 'positive' ? ' · 正面评价' : i.sentiment === 'negative' ? ' · 负面评价' : '') +
    (i.basis ? ' “' + i.basis + '”' : '')
  );
}
function context(e) {
  const overlap = { self_citation: '自引', coauthor_overlap: '作者重叠', unknown: '作者重叠待核实' };
  return [timing[e.chronology] || e.chronology, overlap[e.overlap]].filter(Boolean).join(' · ');
}
function group(r, w) {
  const id = w.target_work_id;
  const dir = r.directions.find((d) => d.selected_work_id === id);
  const parts = r.contributions.filter((c) => c.work_id === id);
  const pdf = Object.values(r.evidence).find((e) => e.work_id === id && e.kind === 'work_contribution');
  const rows = r.edges
    .filter((e) => e.target_work_id === id)
    .map((e) => {
      const items = r.items.filter((i) => i.edge === e.edge_id);
      const claims = items.filter((i) => !i.person_name);
      const used = claims.some(
        (i) => ['extend', 'adopt', 'reuse_resource'].includes(i.action) || i.sentiment === 'positive',
      );
      const people = items.some((i) => i.person_name);
      const pending = !claims.length;
      return {
        e,
        items,
        used,
        people,
        pending,
        title: r.titles[e.citing_work_id] || e.citing_work_id,
        desc: pending
          ? e.access === 'ok'
            ? '用途待定'
            : (access[e.access] || e.access) + ' · 用途未知'
          : [
              ...new Set(claims.map((i) => action[i.action] || i.action)),
              claims.some((i) => i.sentiment === 'positive') ? '正面评价' : '',
              claims.some((i) => i.sentiment === 'negative') ? '负面评价' : '',
            ]
              .filter(Boolean)
              .join(' / '),
      };
    })
    .sort((a, b) => Number(b.used) - Number(a.used) || Number(b.people) - Number(a.people));
  return {
    w,
    dir,
    parts,
    pdf,
    rows,
    name: parts.map((c) => c.name).join('、') || dir?.direction_name || w.target_title,
  };
}
function sample(w) {
  const f = w.funnel;
  return `候选去重 ${f.deduplicated_pool} 篇，初抽 ${f.selected_initial} 篇，补查 ${f.selected_supplement} 篇。入样 ${f.selected_total_denominator} 篇，可读 ${f.parsed_readable} 篇，形成判断 ${f.adjudicable_with_claims} 篇。`;
}
// Group observations within one citing work. Shared metadata belongs to the paper,
// while body excerpts and limiting evidence stay attached to their own finding.
function findings(r, items) {
  if (!items.length) return '';
  const shared = new Set(
    items[0].refs.filter(
      (k) =>
        ['work_contribution', 'date', 'reference_entry'].includes(r.evidence[k].kind) &&
        items.every((i) => i.refs.includes(k)),
    ),
  );
  const buckets = new Map();
  for (const item of items) {
    const title = label(item);
    if (!buckets.has(title)) buckets.set(title, new Map());
    const notes = buckets.get(title);
    if (!notes.has(item.text)) notes.set(item.text, new Set());
    for (const k of item.refs) if (!shared.has(k)) notes.get(item.text).add(k);
  }
  const buttons = (keys) => [...keys].map((k) => cite(r, k)).join('');
  const note = ([text, keys]) => `<div class="observation"><p>${esc(text)}</p>${buttons(keys)}</div>`;
  const sections = [...buckets].map(([title, notes]) => {
    const [first, ...rest] = notes;
    return `<article><b>${esc(title)}</b>${note(first)}
      ${rest.length ? `<details><summary>同篇另有 ${rest.length} 条说明</summary>${rest.map(note).join('')}</details>` : ''}</article>`;
  });
  return (
    sections.join('') +
    (shared.size ? `<details><summary>论文信息与来源</summary>${buttons(shared)}</details>` : '')
  );
}

function card(r, row) {
  const { e, items, title, desc, pending } = row;
  const events = r.events.filter((v) => v.edge_id === e.edge_id);
  return `<details class="paper"><summary>${esc(title)}<span class="muted">${esc(desc)}　${esc(context(e))}</span></summary>
 ${pending ? `<p>${esc(e.stop_reason)}</p>` : ''}
 ${findings(r, items)}
 ${
   events.length
     ? `<details><summary>Agent 核查过程</summary><p>${events.map((v) => esc(eventNames[v.action] || '核查材料')).join(' → ')}</p>
 <details><summary>逐步核查记录</summary><small># 表示本次调研中操作的先后顺序。E 开头的编号对应证据表中的原文。</small>
 ${events.map((v) => `<p><b>操作 #${v.sequence}　${esc(eventNames[v.action] || '核查材料')}</b> · ${v.source === 'model' ? '模型' : '规则'}</p>`).join('')}</details></details>`
     : ''
 }
 </details>`;
}
function oneHopSection(oh) {
  if (!oh) return '';
  const s = oh.summary;
  const rows = (oh.results || [])
    .map(
      (item) => `<details class="paper"><summary>${esc(item.title)}<span class="muted">${esc(item.target)} · ${item.tier12 ? '一、二档发现' : '三档参考'}</span></summary>
 ${(item.findings || [])
   .map(
     (f) =>
       `<article><b>${esc(action[f.action] || f.action)}${f.sentiment === 'positive' ? ' · 正面评价' : ''}</b><p>${esc(f.text)}</p><small>${[...(f.anchors || []), ...(f.limiting_anchors || [])].map((a) => '[' + esc(a) + ']').join(' ')}</small></article>`,
   )
   .join('')}</details>`,
    )
    .join('');
  return `<section class="panel"><details><summary>独立探索发现（${s.works} 篇 / ${s.tier12} 篇一、二档，不计入正式统计）</summary>
 <p class="sub">本批次来自候补池独立探索，可读 ${s.readable} 篇、绑定 ${s.bound} 篇、主张 ${s.claims} 条、证据 ${s.evidence_count} 条（X 编号），严格隔离于上方正式 45 篇统计。</p>
 ${rows}</details></section>`;
}

function resultView(r) {
  const groups = r.works.map((w) => group(r, w));
  const file = (name, title) =>
    r.files.includes(name)
      ? `<a class="btn" target="_blank" rel="noopener" href="${apiPath(r)}/${name}" ${name.startsWith('report') ? '' : 'download'}>${title}</a>`
      : '';
  const acq = r.acquisition;
  const litSummary = acq?.literature_types
    ? Object.entries(acq.literature_types)
        .map(([k, n]) => `${({ research: '研究论文', survey: '综述', monograph: '专著' }[k] || k)} ${n}`)
        .join(' · ')
    : '';
  main.innerHTML = `<div class="row"><div><h1>${esc(r.name)} · 引用调研</h1>${headline(r)}</div><div class="tools">${file('report.html', '原始报告')}<button class="primary" id="brief">导出简报</button></div></div>
 <section class="panel"><div class="row"><h2>影响力总览</h2><span class="muted">${r.scope.year_from} – ${r.scope.year_to}　·　引用截至 ${esc(r.scope.citation_cutoff_date)}</span></div>
 ${numbers(r)}
 ${groups
   .map(
     (
       { name, w },
       i,
     ) => `<div class="line"><strong><a href="#run/${r.id}/${i}">${esc(name)} ↓</a></strong>
 <progress aria-label="${esc(name)} 全文覆盖" value="${w.funnel.parsed_readable}" max="${w.funnel.selected_total_denominator || 1}"></progress>
 <span>可读 ${w.funnel.parsed_readable} / ${w.funnel.selected_total_denominator}</span><span class="pill">一、二档 ${w.funnel.substantive_positive_citing_works} · 使用/复用 ${w.stratified_summary.substantive_usage_or_reuse_works}</span></div>`,
   )
   .join('')}
 <details><summary>筛选依据与原始文件</summary><p>${esc(r.rule)}每个方向按同源被引数排序，版本不累加。每篇计划初抽 ${r.sampling.initial_pairs_per_work} 篇，最多补查 ${r.sampling.max_supplement_pairs_per_work} 篇。模型调用上限 ${r.budget} 次。${litSummary ? ` 文献类型：${litSummary}。` : ''}</p><div class="tools">
 ${[
   ['input.json', '输入'],
   ['selection.json', '选文'],
   ['evidence_table.csv', '证据表'],
   ['evidence.json', '证据 JSON'],
   ['coverage.json', '覆盖统计'],
   ['impact.json', '分层统计'],
   ['exploration.json', '独立探索'],
   ['acquisition.json', '获取记录'],
   ['ecosystem.json', '开源生态'],
   ['events.json', '过程记录'],
   ['exploration.json', '独立探索'],
   ['acquisition.json', '全文获取'],
   ['impact.json', '引用影响'],
   ['ecosystem.json', '开源生态'],
   ['manifest.json', '清单'],
   ['report.pdf', '原始 PDF'],
 ]
   .map((pair) => file(...pair))
   .join('')}</div></details></section>
 ${oneHopSection(r.one_hop)}
 <section id="papers" class="panel"></section>`;

  $('#brief').onclick = () => brief(r, groups);
  main.onclick = (ev) => {
    const key = ev.target.closest('[data-key]')?.dataset.key;
    if (key) openSource(r, key);
  };
  const idx = Number(location.hash.split('/')[2] || 0);
  const g = groups[idx] || groups[0];
  if (!g) {
    $('#papers').textContent = '本次未选出代表作。';
    return;
  }
  $('#papers').innerHTML =
    `<div class="row"><h2>施引论文</h2><select id="work" aria-label="选择代表作">${groups.map((v, i) => `<option value="${i}" ${g === v ? 'selected' : ''}>${esc(v.name)}</option>`).join('')}</select></div>
 <h3 style="margin-top:18px">${esc(g.w.target_title)}　${source(g.pdf, '代表作原文')}</h3>
 <p class="sub">${esc(g.dir?.direction_name)}　${sample(g.w)}</p><div class="tab"></div><div id="rows"></div>`;
  $('#work').onchange = (e) => (location.hash = 'run/' + r.id + '/' + e.target.value);
  const filters = [
    ['全部', () => true],
    ['采用、复用或好评', (v) => v.used],
    ['知名学者署名', (v) => v.people],
    ['用途待定', (v) => v.pending],
  ];
  $('.tab').innerHTML = filters
    .map(
      ([title, test], i) => `<button data-index="${i}">${title} ${g.rows.filter(test).length}</button>`,
    )
    .join('');
  function filter(i) {
    document
      .querySelectorAll('[data-index]')
      .forEach((b) => b.setAttribute('aria-pressed', Number(b.dataset.index) === i));
    const rows = g.rows.filter(filters[i][1]);
    $('#rows').innerHTML =
      rows.map((row) => card(r, row)).join('') || '<p class="sub">筛选结果为 0 篇。</p>';
    if (rows.length) $('#rows details').open = true;
  }
  $('.tab').onclick = (e) => {
    if (e.target.dataset.index) filter(+e.target.dataset.index);
  };
  filter(0);
  if (location.hash.split('/').length === 3) $('#papers').scrollIntoView();
}

function conciseItems(row) {
  // Keep the full evidence for featured findings. Use just one example for comparison-only works.
  const example = row.items.find((i) => i.action === 'compare') || row.items.find((i) => i.action);
  return row.items.filter(
    (i) =>
      i.person_name ||
      ['negative', 'positive'].includes(i.sentiment) ||
      (row.used ? ['extend', 'adopt', 'reuse_resource'].includes(i.action) : i === example),
  );
}
function brief(r, groups) {
  const s = r.stats,
    refs = new Map();
  function ref(key) {
    const e = r.evidence[key];
    if (!refs.has(key)) refs.set(key, refs.size + 1);
    return `<a href="#ev${refs.get(key)}">${esc(e.display_id)}</a>`;
  }
  const sections = groups
    .map((g) => {
      const z = g.w.stratified_summary;
      const primary = g.rows.filter((v) => v.used);
      const example =
        g.rows.find((v) => !v.used && !v.pending && v.items.some((i) => i.action === 'compare')) ||
        g.rows.find((v) => !v.pending && !v.used);
      const selected = primary.length ? primary : example ? [example] : [];
      const stats = `采用或扩展 ${z.substantive_usage_works} 篇，资源复用 ${z.resource_reuse_works} 篇，正面评价 ${z.explicit_positive_evaluation_works} 篇。另有 ${g.rows.filter((v) => v.pending).length} 条引用用途待定。`;
      return `<section><h2>${esc(g.name)}　${source(g.pdf, '原文')}</h2><p><b>${esc(g.w.target_title)}</b></p>
 <p>${esc(g.dir?.direction_name)} · ${g.dir?.candidate_count ?? '—'} 篇候选，入选论文被引 ${g.dir?.selected_cited_by_count ?? '—'} 次。${sample(g.w)}</p>
 <p>${esc(stats)}${g.parts
   .flatMap((c) => c.evidence_ids || [])
   .filter((k) => r.evidence[k])
   .map(ref)
   .join(' ')}</p>
 ${selected
   .map(
     (v) => `<article><b>${esc(v.title)}</b><small>　${esc(context(v.e))}</small>
 ${conciseItems(v)
   .map(
     (i) =>
       `<p><strong>${esc(label(i))}</strong>　${esc(i.text)} ${i.refs
         .filter((k) => r.evidence[k].kind !== 'work_contribution')
         .map(ref)
         .join(' ')}</p>`,
   )
   .join('')}</article>`,
   )
   .join('')}</section>`;
    })
    .join('');
  const html = `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${esc(r.name)} · 学术引用调研简报</title>
 <style>body{max-width:800px;margin:4% auto;padding:0 5%;font:16px/1.75 system-ui,sans-serif;color:#172c36;overflow-wrap:anywhere}a,strong{color:#006d5e}small{color:#516674}h2{border-top:1px solid #bfd7d0;padding-top:16px}h2 a{font-size:14px}article{margin:18px 0;padding-left:16px;border-left:3px solid #abd6cb}p{margin:6px 0}details{margin:10px 0}summary{cursor:pointer}section a{white-space:nowrap}.evidence{display:none;border:1px solid #97cfc4;padding:18px;margin:14px 0;scroll-margin-top:20px}.evidence:target{display:block}.index{display:flex;flex-wrap:wrap;gap:5px 10px}h2,h3{break-after:avoid}article,details{break-inside:avoid}.index,.evidence:target{display:none}@page{size:A4;margin:16mm}@media print{body{font-size:10pt;padding:0;margin:0}}</style>
 <h1 id="top">${esc(r.name)} · 学术引用调研简报</h1><small>${esc(date(r.time))}　${esc(r.study)} / ${esc(r.snap)}</small>
 <p>${r.scope.year_from} 至 ${r.scope.year_to} 年的 ${groups.length} 篇代表作，共抽查 ${s.deduplicated_citing_works} 篇去重施引论文，${s.readable_fulltext_works} 篇全文可读。${s.substantive_usage_works} 篇采用或扩展方法，${s.resource_reuse_works} 篇复用资源，${s.explicit_positive_evaluation_works} 篇含正面评价。上述类别可重叠。</p>
 <p>${esc(r.rule)}按研究方向选取同源被引数排名靠前的论文，不累加不同版本。引用截止日期为 ${esc(r.scope.citation_cutoff_date)}，分层初抽后根据未核查线索决定是否补样。下文优先列举采用、扩展、资源复用与正面评价，其他方向选取一例说明引用用途。</p>
 ${sections}
 <h2>调查边界</h2><p>结论限于本次核查材料。仅背景提及、一般基线对比和局限性讨论不计入正向影响。未获可读全文的 ${s.deduplicated_citing_works - s.readable_fulltext_works} 篇保留在分母中，用途未知。共同署名只表明参与论文。正面评价按系统原判统计，需结合措辞与评价对象核对。</p>
 <div class="index"><b>证据索引</b>${[...refs].map(([k]) => ref(k)).join(' ')}</div>${[...refs]
   .map(([key, id]) => {
     const e = r.evidence[key];
     return `<div class="evidence" id="ev${id}"><b>${esc(e.display_id)}　${esc(kind[e.kind] || e.kind)} · ${esc(r.titles[e.work_id] || e.work_id)}　${source(e)}</b><br><small>${esc(e.version_id)}</small><p>${esc(e.quote)}</p><a href="#top">返回摘要</a></div>`;
   })
   .join('')}</html>`;
  const a = document.createElement('a');
  a.download = 'CiteAtlas-' + r.study + '-' + r.snap + '.html';
  a.href = URL.createObjectURL(new Blob([html], { type: 'text/html;charset=utf-8' }));
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
async function route() {
  const token = ++view;
  const [key, id] = location.hash.slice(1).split('/');
  $('dialog').close();
  main.onclick = null;
  document
    .querySelectorAll('nav a')
    .forEach((a) => a.setAttribute('aria-current', a.hash === (key === 'new' ? '#new' : '#history')));
  main.textContent = '正在读取本机记录…';
  try {
    const [data, state] = await Promise.all([
      key === 'run' ? api('runs/' + encodeURIComponent(id)) : api('runs'),
      api('status'),
    ]);
    if (token !== view) return;
    window.scrollTo(0, 0);
    feedback(state);
    if (!state.busy && !waiting && !(state.action === 'live' && state.ok === false && key === 'new'))
      notice.hidden = true;
    if (key === 'run') resultView(data);
    else {
      library = data;
      if (key === 'new') formView();
      else historyView();
    }
    sync();
  } catch (e) {
    if (token === view) main.textContent = e.message;
  }
}
document.addEventListener('click', (e) => {
  const b = e.target.closest('[data-task="replay"]');
  if (b) task('replay', { id: b.dataset.id });
});
window.addEventListener('hashchange', route);
route();
