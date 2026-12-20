// Stable links refer to the frozen run. Candidate snippets never enter this index.
const { run } = result;
const codeOf = (k) => records[k].display_id.slice(1, -1);
const allKeys = Object.keys(records).sort((a, b) => codeOf(a).localeCompare(codeOf(b)));
const keysByCode = new Map(allKeys.map((k) => [codeOf(k), k]));
const verifiedCount = allKeys.filter((k) => records[k].view?.verified).length;
const bodyKeys = (r) => idsOf(r).filter((k) => records[k].kind === 'body');
const byEvidence = new Map(allKeys.map((k) => [k, studies.filter((r) => idsOf(r).includes(k))]));
const rowFor = (k) => (records[k].kind === 'work_contribution' ? null : byEvidence.get(k)[0]);
const workName = (k) => rowFor(k)?.target || groups.find((g) => g.seed.id === records[k].work_id)?.name;
const readLink = (k, text = '对照原文', cl = 'quiet') =>
  `<a class="${cl}" href="#reader/${codeOf(k)}">${text} ${icon('arrow', 16)}</a>`;
const localLink = (url, label, cls = '') =>
  url && !/^(?:[a-z]+:|\/\/)/i.test(url)
    ? `<a href="${esc(url)}" class="${cls}" target="_blank" rel="noopener">${esc(label)} ${icon('ext', 14)}</a>`
    : '';
const runFile = (name, label) => localLink(run.files[name], label);
// Short, manually selected excerpts from V3.2 frozen snapshot. The claim label always comes from the run.
const highlights = [
  {
    code: 'E113',
    name: 'CapSpeech',
    quote:
      'In our adaptation, we remove the audio-prompt masking component and instead use cross-attention to incorporate caption-based style conditioning.',
    why: 'CapSpeech-NAR 移除音频提示掩码，改用交叉注意力引入风格条件，同时给出针对 F5-TTS 的明确正面评价。',
    focus: 'cross-attention',
  },
  {
    code: 'E112',
    name: 'VoxCPM2',
    quote:
      'We apply sway sampling (Chen et al., 2025b) to allocate more solver steps to high-noise regimes',
    why: '这里直接沿用了 Sway Sampling。证据能支持采样策略的使用，不能扩大为采用完整的 F5-TTS 系统。',
    focus: 'sway sampling',
  },
  {
    code: 'E020',
    name: 'S2SQL',
    quote:
      'the accuracy of the SOTA model LGESQL + ELECTRA is 72.0% on the hidden test set, and 75.1% on the development set, while S 2SQL + ELECTRA can reach 72.1% test and 76.4 development accuracy.',
    why: '原句在实验对比中称 LGESQL + ELECTRA 为既往排行榜上的 SOTA 基线模型。独立交叉复核判定这属于客观榜单地位陈述而非主观赞扬，将其降为中性对比。',
    focus: 'the SOTA model LGESQL + ELECTRA',
  },
  {
    code: 'E043',
    name: 'STAR',
    quote:
      'In the experiments, we choose LGESQL (Cao et al., 2021) as our base model given its superior performance.',
    why: '作者明确因 LGESQL 表现优异而将其选作实验基座模型，并扩展至多轮语境，同时计入方法采用与正面评价。',
    focus: 'given its superior performance',
  },
  {
    code: 'E001',
    name: 'GP-POMDP Dialogue Manager',
    quote:
      'These include the Hidden Information State (HIS) system [6] and the Bayesian Update of Dialogue State (BUDS) system [5].',
    why: '引文在引言中将 HIS 与 BUDS 并列为早期基于 POMDP 的对话管理代表系统，属于背景介绍，不计为实质采用。',
    focus: 'Hidden Information State (HIS) system',
  },
  {
    code: 'E116',
    name: 'SpeechLLM-as-Judges',
    quote: 'along with synthetic speech generated using open-source speech generation systems',
    why: 'E116 说明数据构造方式，E117 列出 F5-TTS。合看两处可以确认资源复用，不能推断研究系统采用了其网络结构。',
    focus: 'synthetic speech',
  },
];
const reader = { kind: 'body', target: '', q: '', key: keysByCode.get('E113') };
function selectCode(id) {
  reader.key = keysByCode.get(id);
  reader.kind = records[reader.key].kind;
  reader.target = '';
  reader.q = '';
}
function sourceURL(e) {
  let url = e.source_url || '';
  if (/^arXiv:\d+\.\d+v\d+$/.test(e.version_id) && url.startsWith('https://arxiv.org/pdf/'))
    url = 'https://arxiv.org/pdf/' + e.version_id.slice(6);
  return e.page ? url.split('#')[0] + '#page=' + e.page : url;
}
// Fit the highlighted text column. A first line may contain only the end of a sentence.
function centerCitation(box) {
  const marks = [...box.querySelectorAll('.sheet i')];
  if (!marks.length) return;
  const start = Math.min(...marks.map(m => parseFloat(m.style.left)));
  const end = Math.max(...marks.map(m => parseFloat(m.style.left) + parseFloat(m.style.width)));
  box.style.setProperty('--citation-scale', Math.min(232, 9250 / (end - start)) + '%');
  const left = Math.min(...marks.map(m => m.offsetLeft));
  const right = Math.max(...marks.map(m => m.offsetLeft + m.offsetWidth));
  const top = marks[0].offsetTop;
  const bottom = marks.at(-1).offsetTop + marks.at(-1).offsetHeight;
  box.scrollLeft = Math.max(0, (left + right - box.clientWidth) / 2);
  box.scrollTop = Math.max(0, top - Math.max(24, (box.clientHeight - (bottom - top)) / 2));
}
window.addEventListener('resize', () => {
  const box = $('.ca-proof .focused-page');
  if (box) centerCitation(box);
});

function pagePreview(v, loading = 'lazy', focus = false) {
  const overlay = v.rects
    .map(([x, y, w, h]) => `<i style="left:${x}%;top:${y}%;width:${w}%;height:${h}%"></i>`)
    .join('');
  return `<div class="pair paper-tools"><b>PDF 第 ${v.page} 页</b>${v.pdf ? localLink(v.pdf + '#page=' + v.page, '本机 PDF') : ''}<button class="quiet" data-magnify aria-pressed="${focus}">${focus ? '查看整页' : icon('plus', 15) + '放大'}</button></div>
 <div class="page-window${focus ? ' focused-page' : ''}"><div class="sheet"><img src="${esc(v.image)}" loading="${loading}" alt="引用原页 · 第 ${v.page} 页">${overlay}</div></div>
`;
}
document.addEventListener(
  'load',
  (e) => {
    const img = e.target;
    if (!img.matches?.('.sheet img')) return;
    const box = img.closest('.page-window'),
      first = img.parentElement.querySelector('i');
    if (box.closest('.ca-proof')) {
      box.style.setProperty('--page-ratio', img.naturalWidth / img.naturalHeight);
      if (box.classList.contains('focused-page')) centerCitation(box);
      return;
    }
    if (first && box.clientHeight)
      box.scrollTop = Math.max(0, first.offsetTop - box.clientHeight * 0.28);
  },
  true,
);
document.addEventListener(
  'error',
  (e) => {
    if (e.target.matches?.('.sheet img'))
      e.target.closest('.sheet').innerHTML = '<p>本机原页图片不可用，请打开 PDF 或核对快照摘录。</p>';
  },
  true,
);
function readerRows() {
  const q = reader.q.trim().toLowerCase();
  return allKeys.filter((k) => {
    const e = records[k],
      r = rowFor(k);
    return (
      (!reader.kind || reader.kind === e.kind) &&
      (!reader.target || reader.target === workName(k)) &&
      (!q ||
        [
          codeOf(k),
          e.quote,
          r?.title,
          r?.wid,
          r?.authors.join(' '),
          r?.claims.map((c) => c.text).join(' '),
          workName(k),
        ]
          .join(' ')
          .toLowerCase()
          .includes(q))
    );
  });
}
function readerPage() {
  $('#main').innerHTML =
    `<div class="desk-head"><h1>证据阅读</h1><p>${stats.claims} 条主张　·　${allKeys.length} 条证据</p></div>
 <section class="card reader"><div class="reader-controls">
 <label class="search">${icon('search', 17)}<input id="rd-search" value="${esc(reader.q)}" name="evidence" autocomplete="off" placeholder="搜索 E 编号、论文或原文…" type="search" aria-label="搜索证据"></label>
 <select id="rd-work" aria-label="选择代表作"><option value="">全部代表作</option>${groups.map((g) => `<option>${g.name}</option>`).join('')}</select>
 <select id="rd-kind" aria-label="证据类型"><option value="">全部类型</option>${Object.entries(types)
   .map(([k, t]) => `<option value="${k}">${t} · ${stats.evidence[k]}</option>`)
   .join('')}</select>
 <button class="quiet" data-rdreset>重置</button></div><div id="reader-content"></div></section>`;
  for (const [id, k] of [
    ['#rd-work', 'target'],
    ['#rd-kind', 'kind'],
    ['#rd-search', 'q'],
  ]) {
    $(id).value = reader[k];
    $(id).oninput = (e) => {
      reader[k] = e.target.value;
      if (k === 'q' && /^\[?e\d/i.test(reader.q.trim())) {
        reader.kind = '';
        $('#rd-kind').value = '';
      }
      reader.key = null;
      renderEvidence();
      history.replaceState(null, '', reader.key ? '#reader/' + codeOf(reader.key) : '#reader');
    };
  }
  renderEvidence();
}
function renderEvidence() {
  const rows = readerRows(),
    box = $('#reader-content');
  if (!rows.length) {
    box.innerHTML = '<p class="f-pad">没有符合筛选条件的证据。请换个关键词或重置。</p>';
    return;
  }
  const key = rows.includes(reader.key) ? reader.key : rows[0];
  reader.key = key;
  const idx = rows.indexOf(key),
    e = records[key],
    r = rowFor(key),
    v = e.view;
  const linked = r?.claims.filter((c) => supports(c).includes(key)) || [];
  const co = r?.people.filter((p) => p.evidence_ids.includes(key)) || [];
  const role = linked.some((c) => c.limiting_evidence_ids.includes(key)) ? '限定证据' : types[e.kind];
  const related = r
    ? idsOf(r).sort((a, b) => Number(records[b].kind === 'body') - Number(records[a].kind === 'body'))
    : [];
  const shared = e.kind === 'work_contribution' ? byEvidence.get(key) : [];
  const relatedWork = shared.length
    ? `<article><b>代表作的贡献说明</b><p>原文来自 ${esc(workName(key))}。下列 ${shared.length} 篇施引论文的主张共用这一来源。贡献说明本身无法证明后续采用。</p>
 <details><summary>查看相关论文</summary>${shared.map((x) => btn(esc(x.title), 'study', x.wid, 'yearItem')).join('')}</details></article>`
    : '';
  const title = r?.title || groups.find((g) => g.name === workName(key))?.seed.title;
  const chosen = related
    .map((z) =>
      btn(
        codeOf(z) + ' ' + types[records[z].kind] + (records[z].page ? ' · p' + records[z].page : ''),
        'record',
        codeOf(z),
        z === key ? 'selected' : '',
      ),
    )
    .join('');
  const bound = e.locator.kind === 'pdf_char_range';
  box.innerHTML = `<div class="rd-nav"><button data-rstep="-1" aria-label="上一条证据" ${idx === 0 ? 'disabled' : ''}>${icon('left')}</button>
 <select id="rd-jump" aria-label="跳至证据">${rows.map((k) => `<option value="${codeOf(k)}" ${key === k ? 'selected' : ''}>${codeOf(k)}　${workName(k)}　${esc((rowFor(k)?.title || types[records[k].kind]).slice(0, 63))}</option>`).join('')}</select>
 <span aria-live="polite">${idx + 1} / ${rows.length}</span><button data-rstep="1" aria-label="下一条证据" ${idx === rows.length - 1 ? 'disabled' : ''}>${icon('right')}</button></div>
 <div class="reading"><div class="read-text"><div class="pair">${label(groups.findIndex((g) => g.name === workName(key)))}<strong>${codeOf(key)} · ${role} ${e.page ? ' · 第 ' + e.page + ' 页' : ''}</strong></div>
 <h2>${esc(title)}</h2>
 ${related.length ? `<div class="sibling">${chosen}</div>` : ''}
 ${v ? '<button class="jump-pdf quiet" data-toimage>跳到 PDF 对应位置 ↓</button>' : ''}
 <div class="excerpt" lang="en">${v?.before ? '…' + esc(v.before) : ''}<mark>${esc(e.quote)}</mark>${v?.after ? esc(v.after) + '…' : ''}</div>
 <div class="links">${link(sourceURL(e), e.page ? '在线原页' : '原始来源')}${r ? `<a href="#agent/${r.wid}">查看决策</a>${btn('论文详情', 'study', r.wid, 'quiet')}` : ''}
 ${r ? btn('模拟撤证', 'withdraw', codeOf(key), 'quiet') : ''}</div>
 ${relatedWork}${linked.map((c) => `<article><b>${purpose[c.action]} · ${c.sentiment === 'positive' ? '系统判为正面评价' : '中性'}</b><p>${esc(readingText(c))}</p>${reviewNote(c)}</article>`).join('')}
 ${co.map((p) => `<article><b>${esc(p.person_name)} · ${esc(p.honor)}</b><p>${p.temporal_relation === 'prior_or_concurrent' ? '荣誉时间不晚于论文版本。' : '荣誉晚于该版本，不回溯。'}</p></article>`).join('')}
 <details class="coords"><summary>${v?.verified ? '原页文字已逐字核验 ⓘ' : v ? '原页文件一致 · 页级定位 ⓘ' : bound ? '已记录原页字符定位 ⓘ' : '查看来源信息 ⓘ'}</summary>
 <p>${esc(e.version_id || '来源记录')} ${bound ? ' · 偏移 [' + e.locator.char_start + ', ' + e.locator.char_end + ')' : ''}</p><small>${e.content_sha256 ? '文件指纹　' + esc(e.content_sha256) : esc(e.source_url)}</small></details>
 </div><div class="read-image">${v ? pagePreview(v, 'eager') : `<h3>来源记录</h3>${link(sourceURL(e), e.page ? '打开原论文 · 第 ' + e.page + ' 页' : '查看来源')}`}</div></div>`;
  const active = $('.sibling .selected');
  if (active) active.parentElement.scrollLeft = active.offsetLeft - active.parentElement.offsetLeft;
  $('#rd-jump').onchange = (event) => goRecord(event.target.value, true);
}
function goRecord(code, keep = false) {
  if (keep) reader.key = keysByCode.get(code);
  else selectCode(code);
  if (!keep) readerPage();
  else renderEvidence();
  if (!keep) $('#rd-jump').focus({ preventScroll: true });
  history.replaceState(null, '', '#reader/' + code);
}
function deskExport() {
  const readerOpen = tab === 'reader',
    list = readerOpen ? readerRows() : run.events;
  const payload = readerOpen
    ? list.map((k) => ({ id: k, target: workName(k), ...records[k], view: undefined }))
    : list;
  const url = URL.createObjectURL(
    new Blob([JSON.stringify({ snapshot: stats.snapshot, items: payload }, null, 2)], {
      type: 'application/json',
    }),
  );
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = readerOpen ? 'CiteAtlas-evidence.json' : 'CiteAtlas-events.json';
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
let agentWid = 'W4221161254';
const acts = {
  bind_target_reference: ['核对书目', '核对文中引用与目标代表作的对应关系。'],
  search_paper: ['检索全文', '在论文内部查找相关语境。'],
  read_pages: ['扩读页面', '在初次材料以外继续读取指定页面。'],
  submit_findings: ['提交发现', '提交候选判断，后续按证据规则决定能否发布。'],
  l4_falsification: ['独立复核', '核对评价的主语与范围，检查能否归到目标论文。'],
  acquire_unavailable: ['获取受阻', '缺少可核验的全文，保留用途未知。'],
  online_honor_verification: ['核实荣誉', '查找学术身份依据。署名与评价分别判断。'],
};
function agentPage() {
  const r = studies.find((z) => z.wid === agentWid),
    events = run.events.filter((e) => e.edge_id === r.edge_id);
  const { scope, budget, used, selection: s } = run;
  const nonCharPaper = allKeys.filter(
    (k) => ['body', 'reference_entry', 'byline'].includes(records[k].kind) && records[k].locator.kind !== 'pdf_char_range',
  );
  $('#main').innerHTML =
    `<div class="desk-head"><h1>Agent 过程</h1><p>俞凯 · 上海交通大学　/　${studies.length} 篇施引论文</p></div>
 ${investigation(r,events)}
 <details class="card agent-input"><summary>调研范围与原始文件</summary><div class="pair"><h2>俞凯 · 上海交通大学</h2>${runFile('input.json', '查看输入')}</div>
 <div class="process">${[
   [s.index_total, '索引作品'],
   [s.evaluated_prefix_count, '审查候选'],
   [s.confirmed_count, '确认归属'],
   [stats.works.length, '代表作'],
   [studies.length, '抽样施引论文'],
   [stats.claims, '发布主张'],
 ]
   .map(([n, t]) => `<span><b>${n}</b>${t}</span>`)
   .join('')}</div>
 <p>${scope.year_from}–${scope.year_to} 年　·　检索截至 ${esc(scope.citation_cutoff_date)}　·　OpenAlex ${esc(run.scholar.candidate_author_id)}　·　模型请求 ${used.used_requests} / ${budget.max_llm_requests} 次</p>
 <div class="links">${btn('代表作为什么入选', 'selectplan', '', 'quiet')}${btn('9 篇补查依据', 'plan', '', 'quiet')}${runFile('events.json', '原始事件')}${runFile('coverage.json', '覆盖统计')}${runFile('impact.json', '分层统计')}${runFile('exploration.json', '独立探索')}${runFile('acquisition.json', '获取记录')}${runFile('report.html', '中文调研报告')}</div>
 <details class="coords"><summary>证据与文件完整性</summary>
 <p>正文或限定证据 ${allKeys.filter((k) => records[k].kind === 'body' && records[k].view?.verified).length} / ${stats.evidence.body} 处已在本机复验。所有证据中有 ${verifiedCount} / ${allKeys.filter((k) => records[k].locator.kind === 'pdf_char_range').length} 处字符区间通过核验。</p>
 <p>${allKeys
   .filter((k) => records[k].locator.kind === 'pdf_char_range' && !records[k].view?.verified)
   .slice(0, 8)
   .map((k) => readLink(k, codeOf(k) + ' · 未在本机核验'))
   .join(' ')}${nonCharPaper.length ? nonCharPaper.map((k) => readLink(k, codeOf(k) + ' · 仅页级定位')).join(' ') : '全部正文、署名与书目证据均具备精确字符区间定位。'}</p>
 <p>清单中缺失文件　${esc(stats.absent.join('、') || '无')}。</p>
 <div class="links">${runFile('manifest.json', '快照清单')} ${runFile('evidence.json', '原始证据 JSON')} ${runFile('evidence_table.csv', '原始证据 CSV')}</div></details></details>
 <details class="card agent-input"><summary>本机 Agent</summary><div id="execution"></div></details>
`;
  bindInvestigation(r);
  executionPanel();
}
function selectPlan() {
  const s = run.selection;
  modal(
    '代表作筛选与署名',
    `<p>${esc(s.exploratory_disclosure)}其中 ${s.held_ambiguous_count} 篇归属未决。每个方向选一篇。</p>
 ${s.direction_selections
   .map((x) => {
     const k = allKeys.find((k) => records[k].work_id === x.selected_work_id);
     const name = workName(k);
     return `<article><b>${esc(name)} · ${esc(x.direction_name)}</b><p>${esc(x.selection_reason)}</p>
 <p>署名顺序　${run.authors[name].map((a) => (a === 'Kai Yu' ? '<mark>Kai Yu</mark>' : esc(a))).join(' · ')}</p>
 ${readLink(k, '查看贡献原文 ' + codeOf(k))}</article>`;
   })
   .join('')}${runFile('selection.json', '完整筛选记录')}`,
  );
}
let taskBusy = false;
async function executionPanel() {
  const node = $('#execution');
  node.innerHTML =
    '<p>双击 HTML 可离线阅读。要直接运行 Python 核验，在仓库根目录使用已安装 Agent 依赖的 Python 环境执行下方命令，再打开本机地址。</p><code>python frontend/serve.py</code><p><a href="http://127.0.0.1:8765/" target="_blank" rel="noopener">打开本机 Agent ↗</a></p>';
  if (location.protocol !== 'http:' || location.hostname !== '127.0.0.1') return;
  try {
    const status = await (await fetch('/api/status')).json();
    if (!status.atlas) return;
    node.innerHTML = `<p>${esc(studies.find((r) => r.wid === agentWid).title)}</p><p>已连接本机 Python。配置检查和原文复验不调用模型。运行结果单独展示，不改动正式快照。</p>
 <div class="f-buttons">${btn('检查输入配置', 'task', 'validate', 'outline')}${btn('复验本篇 PDF', 'task', 'verify', 'primary')}
 <a class="outline" href="/studio#new">新建调研</a></div><div id="task-result" role="status"></div>`;
    if (status.busy) showStatus(status);
  } catch {}
}
function showStatus(status) {
  const node = $('#task-result');
  if (!node) return;
  taskBusy = status.busy;
  document.querySelectorAll('[data-task]').forEach((b) => (b.disabled = taskBusy));
  node.innerHTML = `<p>${esc(status.message)}</p>${status.report ? localLink(status.report, '打开本次新报告') : ''}`;
  if (status.busy)
    setTimeout(async () => {
      if (!node.isConnected) return;
      try {
        showStatus(await (await fetch('/api/status')).json());
      } catch {
        node.textContent = '本机服务连接中断，请检查终端。';
      }
    }, 1300);
}
async function requestTask(task) {
  if (taskBusy) return;
  try {
    const response = await fetch('/api/' + task, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Atlas-Request': '1' },
      body: JSON.stringify({ wid: agentWid }),
    });
    if (!response.ok) throw Error();
    showStatus(await response.json());
  } catch {
    $('#task-result').textContent = '启动失败，请检查本机服务和任务状态。';
  }
}
document.addEventListener('click', (e) => {
  const t = e.target.closest('button');
  if (!t) return;
  const d = t.dataset;
  if ('toimage' in d) $('.read-image').scrollIntoView({ block: 'start' });
  if ('withdraw' in d) {
    const k = keysByCode.get(d.withdraw);
    activeStudy = rowFor(k);
    simulate(k);
  }
  if ('selectplan' in d) selectPlan();
  if ('task' in d) requestTask(d.task);
  if ('record' in d) goRecord(d.record);
  if ('rdreset' in d) {
    Object.assign(reader, { kind: '', target: '', q: '', key: null });
    readerPage();
    history.replaceState(null, '', '#reader');
  }
  if ('rstep' in d) {
    const rows = readerRows(),
      next = rows[rows.indexOf(reader.key) + Number(d.rstep)];
    if (next) {
      goRecord(codeOf(next), true);
      const b = $('[data-rstep="' + d.rstep + '"]');
      (b.disabled ? $('#rd-jump') : b).focus({ preventScroll: true });
    }
  }
  if ('magnify' in d) {
    const box = t.parentElement.nextElementSibling;
    if (box.closest('.ca-proof')) {
      const focused = box.classList.toggle('focused-page');
      t.textContent = focused ? '查看整页' : '定位原句';
      t.setAttribute('aria-pressed', String(focused));
      if (focused) centerCitation(box);
      else box.scrollTo(0, 0);
      return;
    }
    const zoomed = box.classList.toggle('enlarged');
    t.innerHTML = icon(zoomed ? 'minus' : 'plus', 15) + (zoomed ? '缩小' : '放大');
    t.setAttribute('aria-pressed', String(zoomed));
    const mark = box.querySelector('i');
    if (mark) {
      box.scrollTop = Math.max(0, mark.offsetTop - box.clientHeight * 0.2);
      box.scrollLeft = Math.max(0, mark.offsetLeft - 45);
    }
  }
});

if (location.protocol === 'http:' && location.hostname === '127.0.0.1') {
  fetch('/api/status').then(r => r.json()).then(s => {
    const el = document.querySelector('.studio-link');
    if (el && s.atlas && s.studio) el.hidden = false;
  }).catch(() => {});
}
