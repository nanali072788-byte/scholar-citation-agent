'use strict';
const $ = (s) => document.querySelector(s);
const esc = (value) =>
  String(value ?? '').replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  );
const paths = {
  overview: 'M3 4h7v7H3zM14 4h7v4h-7zM3 15h7v5H3zM14 12h7v8h-7z',
  library: 'M4 4v16M8 4v16M12 4v16M16 5l4 14',
  audit: 'M4 12a8 8 0 1 1 2.4 5.7M4 6v6h5M12 7v5l3 2',
  down: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  ext: 'M6 18 18 6M6 6h12v12',
  right: 'M9 6l6 6-6 6',
  left: 'M15 6l-6 6 6 6',
  close: 'M6 6l12 12M6 18 18 6',
  moon: 'M21 13a9 9 0 1 1-10-10 8 8 0 0 0 10 10Z',
  sun: 'M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.4 1.4M17.6 17.6 19 19M5 19l1.4-1.4M17.6 6.4 19 5M17 12a5 5 0 1 0-10 0 5 5 0 1 0 10 0',
  school: 'm2 9 10-6 10 6H2Zm3 3v6m5-6v6m4-6v6m5-6v6M2 21h20',
  calendar: 'M3 5h18v16H3zM7 3v4m10-4v4M3 10h18',
  info: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5m0-9v.3',
  search: 'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6',
  fit: 'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5',
  plus: 'M12 5v14M5 12h14',
  minus: 'M5 12h14',
  graph:
    'M5 13a3 3 0 1 1 0 6 3 3 0 1 1 0-6ZM12 3a3 3 0 1 1 0 6 3 3 0 1 1 0-6ZM19 13a3 3 0 1 1 0 6 3 3 0 1 1 0-6ZM7 13l3-4m4 0 3 4M8 16h8',
  time: 'M4 19V9m5 10V5m6 14v-7m5 7V3',
  file: 'M5 3h9l5 5v13H5zM14 3v6h5M9 13h6m-6 4h4',
  chevron: 'M6 9l6 6 6-6',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
};
function icon(name, n = 18) {
  return `<svg width="${n}" height="${n}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
}
const btn = (text, key, value, cl = '') =>
  `<button class="${cl}" data-${key}="${esc(value)}">${text}</button>`;
function link(url, text, cls = '') {
  return /^https?:\/\//i.test(url || '')
    ? `<a class="${cls}" href="${esc(url)}" target="_blank" rel="noopener noreferrer">${text} ${icon('ext', 15)}</a>`
    : '';
}
const groups = JSON.parse($('#dataset').textContent);
const colors = ['#079C86', '#5987D7', '#EC9949'];

const statusName = {
  matched: '已定位',
  no_link: '无全文链接',
  unverified_edge: '引用存疑',
  unsupported_source: '来源暂不支持',
  parse_failed: '解析失败',
  outside_budget: '超出预算',
};
const reasons = {
  reference_suffix_conflict: '同年文献的后缀不符',
  competing_author_year: '作者与年份对应其他文献',
  competing_reference: '引用指向其他文献',
  bibliography_entry: '仅出现在参考文献表',
};
const papers = groups
  .flatMap((g, k) => g.papers.map((p) => ({ ...p, k, excluded: p.excluded || [] })))
  .map((p, i) => ({ ...p, i }));
const total = (list, key) => list.reduce((n, p) => n + p[key].length, 0);
const scholar = groups[0].scholar;
const date = groups
  .map((g) => g.date)
  .sort()
  .at(-1);
paths.formal = paths.file;
paths.lab = paths.time;
paths.overview = paths.graph;
paths.reader = paths.library;
paths.agent = paths.graph;
const tabs = {
  workspace: '工作台',
  formal: '俞凯案例演示',
  lab: '实验与基准评测',
  run: '历史调研记录',
  compare: '历史记录对比',
  works: '代表作探索',
  pool: '抽样与候选池',
  reader: '全文证据阅读器',
  scholars: '著名学者署名',
  agent: '单篇核查过程',
  overview: '候选图谱',
  library: '候选文库',
  audit: '书目核查',
};
const modes = ['关系图', '时间轴'];
let tab = 'overview',
  view = 0,
  zoom = 1,
  offset = [0, 0],
  page = 0;
let filters = { k: '', q: '', status: '', order: '' };
const pageSize = 10;
const label = (k) => `<span class="tag c${k}">${groups[k].name}</span>`;
const field = (label, key, items) =>
  `<label class="select"><select aria-label="${label}" id="${key}">${Object.entries(items)
    .map(([v, l]) => `<option value="${v}" ${filters[key] === v ? 'selected' : ''}>${l}</option>`)
    .join('')}</select>${icon('chevron', 15)}</label>`;
function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? 'night' : 'day';
  $('meta[name=theme-color]').content = dark ? '#0F1215' : '#FAFAFB';
  const name = dark ? '切换浅色模式' : '切换深色模式';
  $('#theme').innerHTML = icon(dark ? 'sun' : 'moon', 19);
  $('#theme').title = name;
  $('#theme').setAttribute('aria-label', name);
  try {
    localStorage.setItem('atlas-theme', dark ? 'night' : 'day');
  } catch {}
}
let night = false;
try {
  night = localStorage.getItem('atlas-theme') === 'night';
} catch {}
setTheme(night);
$('#theme').onclick = () => setTheme(document.documentElement.dataset.theme === 'day');

// Original miniatures for the three research areas. These are illustrations, not publication covers.
function cover(k) {
  const pair = [
    ['#053f46', '#3ac4a1'],
    ['#2856a4', '#86b2fb'],
    ['#a84321', '#ffbc69'],
  ][k];
  let lines = '';
  for (let j = 0; j < 28; j++) {
    const y = 13 + j * 2.4;
    const path = [
      `M-5 ${y + 15} C15 ${y - 34},35 ${y + 29 - j * 1.6},80 ${y - 12}`,
      `M-6 ${y + 10} L${32 + j * 0.8} ${y - 14} l50 26`,
      `M-8 ${y} Q${20 + j * 1.6} ${y + 48} 79 ${y - 24}`,
    ][k];
    lines += `<path d="${path}" stroke="#fff" stroke-width=".75" opacity="${0.44 + j * 0.011}" fill="none"/>`;
  }
  return `<svg class="cover" viewBox="0 0 70 88" aria-hidden="true"><defs><linearGradient id="grad${k}" x1="0" y1="0" x2=".75" y2="1"><stop stop-color="${pair[1]}"/><stop offset="1" stop-color="${pair[0]}"/></linearGradient></defs><rect width="70" height="88" fill="url(#grad${k})"/>${lines}<rect width="5" height="88" fill="#000" opacity=".1"/><path d="M5 0v88" stroke="#fff" opacity=".28"/></svg>`;
}
function overview() {
  const matched = papers.filter((p) => p.snippets.length).length;
  return `<section class="summary"><div>
 <h1>${esc(scholar.name)} <span>${esc(scholar.english_name)}</span>${link(scholar.profile, '<span class="sr">学者主页</span>', 'profile')}</h1>
 <div class="meta">${icon('school', 16)}上海交通大学 <i></i>${icon('calendar', 15)}${date.replaceAll('-', '.')} 复核</div></div>
 <div class="metrics">${[
   [groups.length, '代表作'],
   [papers.length, '候选施引论文'],
   [matched, '已定位论文'],
   [total(papers, 'snippets'), '正文片段'],
 ]
   .map(([n, title]) => `<div><strong>${n}</strong><span>${title}</span></div>`)
   .join('')}</div></section>
 <div class="visual"><section class="card graph"><div class="bar"><h2>引用图谱<button data-help="" aria-label="图谱说明">${icon('info', 16)}</button></h2><div class="segment"></div></div><div class="plot"></div></section>
 <section class="card works"><div class="bar"><h2>代表作</h2><span class="hint">已定位 / 候选论文</span></div>
 ${groups
   .map(
     (g, k) => `<button class="work c${k}" data-seed="${k}">${cover(k)}
 <span class="book"><b>${g.name}</b><span>${g.direction} · ${g.seed.year}</span><small><em></em>${total(g.papers, 'snippets')} 处片段</small></span>
 <span class="ratio">${g.papers.filter((p) => p.snippets.length).length}<small> / ${g.papers.length}</small></span>${icon('right', 16)}</button>`,
   )
   .join('')}</section></div>`;
}
function tools() {
  return `<div class="tools"><label class="search">${icon('search', 17)}<input id="q" type="search" aria-label="搜索论文标题、作者或原文" name="candidate" autocomplete="off" placeholder="搜索论文、作者或原文…" value="${esc(filters.q)}"></label>
 ${field('代表作', 'k', { '': '全部代表作', ...Object.fromEntries(groups.map((g, k) => [k, g.name])) })}
 ${field('核查状态', 'status', { '': '全部状态', hit: '已定位', miss: '未定位', excluded: '含排除记录' })}
 ${field('排序', 'order', { '': '默认排序', year: '年份从新到旧', count: '片段数从多到少' })}</div>`;
}
function selected() {
  const q = filters.q.trim().toLowerCase();
  const list = papers.filter(
    (p) =>
      (filters.k === '' || p.k === +filters.k) &&
      (!q ||
        [p.title, p.authors.join(' '), p.id, ...p.snippets.map((s) => s.snippet)]
          .join(' ')
          .toLowerCase()
          .includes(q)) &&
      (!filters.status ||
        { hit: p.snippets.length, miss: !p.snippets.length, excluded: p.excluded.length }[
          filters.status
        ]),
  );
  if (filters.order === 'year') list.sort((a, b) => b.year - a.year);
  if (filters.order === 'count') list.sort((a, b) => b.snippets.length - a.snippets.length);
  return list;
}
function library() {
  return `<section class="card library" id="papers"><div class="bar"><h2>施引文献 <span id="count" aria-live="polite"></span></h2>${tools()}</div><div id="rows"></div></section>`;
}
function renderRows() {
  const rows = selected(),
    n = rows.length;
  page = Math.min(page, Math.max(0, Math.ceil(n / pageSize) - 1));
  $('#count').textContent = n;
  const from = page * pageSize;
  $('#rows').innerHTML =
    `<div class="row head"><span>论文标题</span><span>年份</span><span>被引代表作</span><span>核查状态</span><span>片段数</span></div>
 ${rows
   .slice(from, from + pageSize)
   .map((p) =>
     btn(
       `<span class="title">${icon('file', 18)}<b>${esc(p.title)}</b></span>
 <span class="year">${p.year}</span>${label(p.k)}
 <span class="status ${p.snippets.length ? 'hit' : ''}">${p.snippets.length ? '已定位' : esc(statusName[p.status] || '未定位')}</span>
 <span class="amount">${p.snippets.length}</span>${icon('right', 16)}`,
       'paper',
       p.i,
       'row',
     ),
   )
   .join('')}
 ${
   !n
     ? '<div class="empty">没有找到匹配的论文 <button data-clear="">重置筛选</button></div>'
     : `<div class="pages"><span>第 ${from + 1}–${Math.min(from + pageSize, n)} 篇，共 ${n} 篇 · ${total(rows, 'snippets')} 处片段</span><button aria-label="上一页" data-page="-1" ${page ? '' : 'disabled'}>${icon('left')}</button><button aria-label="下一页" data-page="1" ${from + pageSize < n ? '' : 'disabled'}>${icon('right')}</button></div>`
 }`;
}

// One satellite per citing paper. Spacing is deterministic and encodes no similarity score.
function graph(small) {
  const layout = small
    ? [
        [96, 105, 84, 73],
        [280, 160, 84, 80],
        [145, 345, 109, 82],
      ]
    : [
        [206, 164, 169, 136],
        [594, 92, 154, 81],
        [565, 281, 161, 76],
      ];
  const [x0, y0] = small ? [176, 218] : [393, 185];
  let edges = '',
    dots = '',
    cores = '';
  groups.forEach((g, k) => {
    const [x, y, rx, ry] = layout[k],
      color = colors[k];
    const list = papers.filter((p) => p.k === k);
    const arc = `M ${x} ${y} Q${(x + x0) / 2} ${y0 + (k === 0 ? -16 : 2)} ${x0} ${y0}`;
    edges += `<path d="${arc}" fill="none" stroke="${color}" stroke-width="2.4" opacity=".65"/>`;
    const names = [
      { 0: 'Qwen2.5-Omni', 2: 'CosyVoice 2', 7: 'Spark-TTS', 22: 'ZipVoice' },
      { 1: 'Diversity-Promoting', 7: 'Neural Belief Tracker', 20: 'TripPy' },
      { 1: 'DIN-SQL', 2: 'PICARD', 3: 'RESDSQL', 11: 'Graphix-T5' },
    ][k];
    const special = [
      [
        [-0.54, -0.77],
        [0.49, -0.76],
        [-0.65, 0.76],
        [0.32, 0.87],
      ],
      [
        [-0.53, -0.65],
        [0.46, -0.5],
        [0.24, 0.96],
      ],
      [
        [-0.64, 0.56],
        [0.24, -0.87],
        [0.15, 0.7],
        [0.77, 0.05],
      ],
    ][k];
    let points = [],
      si = 0;
    list.forEach((p, j) => {
      const pos = names[j] ? special[si++] : null;
      if (pos) points.push({ p, dx: pos[0] * rx, dy: pos[1] * ry, title: names[j] });
    });
    list.forEach((p, j) => {
      if (names[j]) return;
      let best = -Infinity,
        winner;
      for (let i = 0; i < 68; i++) {
        const angle = i * 2.39996 + j * 0.57 + k * 0.29,
          r = 0.32 + ((17 * i + 13 * j) % 71) / 99;
        const dx = Math.cos(angle) * r * rx,
          dy = Math.sin(angle) * r * ry;
        const distance = Math.min(
          Math.hypot(dx, dy) - 21,
          ...points.map((a) => Math.hypot(a.dx - dx, a.dy - dy) - (a.title ? 7 : 0)),
        );
        const blocksLabel =
          !small &&
          points.some(
            (a) =>
              a.title &&
              Math.abs(dy - a.dy) < 16 &&
              (dx - a.dx) * Math.sign(a.dx) > 0 &&
              Math.abs(dx - a.dx) < a.title.length * 7.5 + 20,
          );
        if (Math.hypot(x + dx - x0, y + dy - y0) < 49 || blocksLabel) continue;
        const score =
          distance - (((k === 0 && dx > 0) || (k !== 0 && dx < 0)) && Math.abs(dy) < 24 ? 36 : 0);
        if (score > best) {
          winner = { p, dx, dy };
          best = score;
        }
      }
      points.push(winner);
    });
    points.forEach(({ p, dx, dy, title }, j) => {
      const xx = x + dx,
        yy = y + dy,
        count = p.snippets.length,
        radius = (small ? 0.78 : 1) * (count ? 3.1 + 2.35 * Math.sqrt(count) : 4.5);
      const curve = (j % 2 ? -1 : 1) * 0.135;
      edges += `<path d="M${xx} ${yy} Q${x + dx * 0.57 + dy * curve} ${y + dy * 0.57 - dx * curve} ${x} ${y}" fill="none" stroke="${color}" opacity="${count ? 0.43 : 0.28}" stroke-width="${count ? 1.25 : 1}" ${count ? '' : 'stroke-dasharray="3 4"'}/>`;
      dots += `<g class="node" data-paper="${p.i}" tabindex="0" role="button" aria-label="${esc(p.title)}，${count} 处片段" transform="translate(${xx} ${yy})">
     <circle r="${Math.max(12.5, radius + 4)}" fill="transparent"/>
     <circle class="orb" r="${radius}" fill="${count ? color : 'var(--surface)'}" stroke="${color}" stroke-width="${count ? 0 : 1.5}" opacity="${title ? 1 : 0.77}"/>
     ${title && !small ? `<text x="${dx < 0 ? -radius - 6 : radius + 6}" y="4" text-anchor="${dx < 0 ? 'end' : 'start'}">${title}</text>` : ''}</g>`;
    });
    cores += `<g class="node" role="button" tabindex="0" data-seed="${k}" aria-label="代表作 ${g.name}" transform="translate(${x} ${y})">
    <circle r="35" fill="${color}" opacity=".12"/><circle r="29" class="orb" fill="${color}" stroke="var(--surface)" stroke-width="2"/>
    <text text-anchor="middle" y="4" class="inside" style="font-size:${k === 2 ? 12 : 14}px">${g.name}</text></g>`;
  });
  return `<svg id="network" aria-label="俞凯的三篇代表作与候选施引论文" viewBox="${small ? '0 0 374 446' : '0 0 830 374'}">
 <g id="plane">${edges}${dots}${cores}<g transform="translate(${x0} ${y0})">
 <circle r="39" fill="var(--ink)" opacity=".08"/><circle r="33" fill="var(--ink)" stroke="var(--surface)" stroke-width="2"/>
 <text text-anchor="middle" font-size="17" font-weight="600" y="6" fill="var(--surface)">俞凯</text></g></g></svg>
 <div class="zoom">${[
   ['plus', '放大'],
   ['minus', '缩小'],
   ['fit', '重置视图'],
 ]
   .map(
     ([id, name]) =>
       `<button aria-label="${name}" title="${name}" data-zoom="${id}">${icon(id, 16)}</button>`,
   )
   .join('')}</div>
 <div class="legend"><span><i></i>已定位</span><span><i></i>未定位</span><span>节点越大，片段越多</span></div>`;
}
function timeline() {
  const years = papers.map((p) => p.year),
    first = Math.min(...years),
    last = Math.max(...years);
  const counts = Array.from({ length: last - first + 1 }, (_, i) =>
    groups.map((_, k) => papers.filter((p) => p.year === i + first && p.k === k).length),
  );
  const max = Math.max(...counts.map((row) => row.reduce((a, b) => a + b)));
  return `<div class="timeline"><div class="key">${groups.map((g, k) => label(k)).join('')}<small>候选论文数 · 按发表年份</small></div><div class="bars">
 ${counts.map((row, i) => `<div><strong>${row.reduce((a, b) => a + b) || ''}</strong>${row.map((count, k) => (count ? `<button data-year="${first + i}" data-k="${k}" title="${groups[k].name} · ${first + i} 年 · ${count} 篇" aria-label="${groups[k].name} · ${first + i} 年 · ${count} 篇" style="height:${(count / max) * 77}%;background:${colors[k]}"></button>` : '')).join('')}<small>${first + i}</small></div>`).join('')}</div></div>`;
}
const phone = matchMedia('(max-width:600px)');
function renderGraph() {
  zoom = 1;
  offset = [0, 0];
  $('.segment').innerHTML = modes
    .map(
      (m, i) =>
        `<button data-view="${i}" aria-pressed="${i === view}">${icon(i ? 'time' : 'graph', 15)}${m}</button>`,
    )
    .join('');
  $('.plot').innerHTML = view ? timeline() : graph(phone.matches);
  if (!view) setupPan();
}
phone.addEventListener('change', () => {
  if (tab === 'overview') renderGraph();
});
function applyZoom() {
  const box = $('#network').viewBox.baseVal;
  const [x, y] = [box.width, box.height].map((v, i) => {
    const bound = ((zoom - 1) * v) / 2;
    return (offset[i] = Math.max(-bound, Math.min(bound, offset[i])));
  });
  $('#plane').setAttribute(
    'transform',
    `translate(${x + box.width / 2} ${y + box.height / 2}) scale(${zoom}) translate(${-box.width / 2} ${-box.height / 2})`,
  );
  $('#network').classList.toggle('panning', zoom > 1);
}
function setupPan() {
  const svg = $('#network');
  let drag;
  svg.onpointerdown = (e) => {
    if (zoom === 1 || e.target.closest('.node')) return;
    drag = [e.clientX, e.clientY, ...offset];
    svg.setPointerCapture(e.pointerId);
  };
  svg.onpointermove = (e) => {
    if (!drag) return;
    const scale = svg.getScreenCTM().a;
    offset = [drag[2] + (e.clientX - drag[0]) / scale, drag[3] + (e.clientY - drag[1]) / scale];
    applyZoom();
  };
  svg.onpointercancel = svg.onpointerup = () => (drag = null);
  svg.onfocusin = (e) => {
    if (zoom > 1 && e.target.matches(':focus-visible')) {
      zoom = 1;
      applyZoom();
    }
    showTip(e);
  };
  svg.onpointerover = showTip;
  svg.onpointerout = svg.onfocusout = () => ($('#tip').hidden = true);
}
function showTip(e) {
  const target = e.target.closest('.node');
  const tip = $('#tip');
  if (!target) {
    tip.hidden = true;
    return;
  }
  const p = papers[target.dataset.paper],
    r = target.querySelector('.orb').getBoundingClientRect();
  tip.innerHTML = p
    ? `${esc(p.title)}<br><small>${p.year} · ${p.snippets.length} 处片段</small>`
    : esc(groups[target.dataset.seed].seed.title);
  tip.hidden = false;
  tip.style.left =
    Math.max(
      10,
      Math.min(innerWidth - tip.offsetWidth - 10, r.left + r.width / 2 - tip.offsetWidth / 2),
    ) + 'px';
  tip.style.top = (r.top > tip.offsetHeight + 15 ? r.top - tip.offsetHeight - 9 : r.bottom + 9) + 'px';
}

const detail = $('#detail');
const excluded = papers.filter((p) => p.excluded.length);
function audit() {
  const retained = total(papers, 'snippets'),
    rejected = total(papers, 'excluded'),
    pending = total(papers, 'pending');
  return `<h1 class="sectionTitle">引用核查记录</h1><section class="card audit"><h2>正文标记核查</h2>
 <p>在 ${papers.length} 篇候选论文中共检出 ${retained + rejected + pending} 个标记。通过标题、年份或参考文献编号核对目标论文。</p>
 <div class="track"><i style="width:${(100 * retained) / (retained + rejected + pending)}%"></i></div>
 <div class="pair"><b>保留 ${retained} 处</b><b>待核 ${pending} 处 · 排除 ${rejected} 处</b></div></section>
 <section class="card audit"><h2>含排除记录的文献 <span>${excluded.length}</span></h2><p>点击论文查看保留的原文片段和逐条排除理由。这里记录的是书目匹配规则，不能据此判断引用态度。</p>
 ${excluded.map((p) => btn(`${label(p.k)}<b>${esc(p.title)}</b><span>保留 ${p.snippets.length} 处</span><span>排除 ${p.excluded.length} 处</span>${icon('right')}`, 'paper', p.i, 'auditRow')).join('')}</section>`;
}
function render() {
  shell();
  if (tab === 'workspace' && typeof workspacePage === 'function') return workspacePage();
  if (tab === 'run' && typeof runDetailPage === 'function')
    return runDetailPage(location.hash.split('/')[1] || '');
  if (tab === 'compare' && typeof compareRunsPage === 'function') return compareRunsPage();
  if (tab === 'works') return worksPage();
  if (tab === 'pool') return poolPage();
  if (tab === 'scholars') return peoplePage(location.hash.split('/')[1]);
  if (tab === 'reader') return readerPage();
  if (tab === 'agent') return agentPage();
  if (tab === 'formal' || tab === 'lab') return showFormal();
  $('#main').innerHTML =
    tab === 'audit'
      ? audit()
      : (tab === 'overview' ? overview() : '<h1 class="sectionTitle">文献库</h1>') + library();
  if (tab === 'overview') renderGraph();
  if (tab !== 'audit') {
    renderRows();
    for (const k of Object.keys(filters)) {
      $('#' + k).oninput = (e) => {
        filters[k] = e.target.value;
        page = 0;
        renderRows();
      };
    }
  }
}
function route() {
  if (detail.open) detail.close();
  if (location.hash === '#lab/ecosystem') history.replaceState(null, '', '#formal/ecosystem');
  const [to, focus, drill] = location.hash.slice(1).split('/');
  tab = Object.hasOwn(tabs, to) ? to : 'workspace';
  if (to === 'pool')
    Object.assign(journal, { stage: focus === 'preview' ? 'preview' : '', seed: '', search: '' });
  if (to === 'formal' && !discovery.actual.ids.includes(focus))
    Object.assign(state, { target: '', kind: '', query: '' });
  if (to === 'formal' && ['claims', 'papers', 'network', 'stream'].includes(focus)) flowMode = focus;
  if (to === 'formal' && discovery.actual.ids.includes(focus)) {
    const k = groups.findIndex((g) => g.seed.id === focus);
    const kind = ['used', 'tier12', 'strictUse', 'positive', 'notable'].includes(drill) ? drill : 'bound';
    Object.assign(state, { target: groups[k].name, kind, query: '' });
    activeKey = paperKey(papersMatching()[0] || portfolios[k][0]);
  }
  if (to === 'reader' && keysByCode.has(focus)) selectCode(focus);
  if (to === 'agent' && studies.some((r) => r.wid === focus)) agentWid = focus;
  render();
  window.scrollTo(0, 0);
  if (tab === 'formal' && ['claims', 'papers', 'network', 'stream'].includes(focus)) {
    if (focus === 'stream' && $('#pipe-collapse')) $('#pipe-collapse').open = true;
    if ((focus === 'claims' || focus === 'network') && $('#macro-drawer')) {
      storyState.macroMode = focus === 'network' ? 'network' : 'claims';
      $('#macro-drawer').open = true;
      const host = $('#ca-macro-host');
      if (host) host.innerHTML = renderMacroInner();
    }
    const target =
      focus === 'stream'
        ? $('#pipe-collapse') || $('#demo-mechanism')
        : focus === 'papers'
          ? $('#demo-audit')
          : $('#macro-drawer') || $('#demo-mechanism');
    target?.scrollIntoView({ block: 'start' });
  }
  $('#main').focus({ preventScroll: true });
  if (tab === 'formal' && drill && discovery.actual.ids.includes(focus))
    $('#demo-audit')?.scrollIntoView({ block: 'start' });
  if (tab === 'pool' && focus === 'preview') $('.catalog')?.scrollIntoView({ block: 'start' });
  if (tab === 'scholars' && focus) $('.credit.chosen')?.scrollIntoView({ block: 'center' });
}
window.onhashchange = route;
function modal(title, html) {
  $('#tip').hidden = true;
  detail.innerHTML = `<div class="modalHead"><h2 id="detailTitle">${title}</h2><button data-close="" class="iconBtn" aria-label="关闭" autofocus>${icon('close', 21)}</button></div><div class="body">${html}</div>`;
  if (!detail.open) detail.showModal();
  detail.scrollTop = 0;
  detail.querySelector('[data-close]').focus();
}
function showSources() {
  const s = run.selection;
  const totalRecall = stats.works.reduce((n, w) => n + w.recalled_candidates, 0);
  const oh = result.one_hop;
  modal(
    '数据来源与统计口径',
    `<h3>俞凯 · 代表作被引调研</h3><p>按施引作品去重统计：<b>方法采用、扩展或资源复用</b>共 ${stats.used_works} 篇；<b>实质正向引用</b>（方法采用/扩展/资源复用与独立明确正面评价之并集）共 ${stats.tier12_works} 篇，其中正式发表后且未发现作者重合的<b>严格独立</b>子集为 ${stats.strict_tier12} 篇。每篇可有多条主张（共 ${stats.claims} 条）。统计著名学者共同署名时排除自引，仅承认同期或更早的荣誉。</p><h4>正式抽样、独立探索与补充文库</h4><p>正式选文取自审查的前 ${s.evaluated_prefix_count} 条记录，其中 ${s.confirmed_count} 篇已确认归属。三篇代表作共召回 ${totalRecall} 条施引记录，去重并排除盲测锁定集后剩 ${discovery.pool.length} 篇，抽取 ${studies.length} 篇。${oh ? `另从候补池开展独立探索 ${oh.summary.works} 篇（发现 ${oh.summary.tier12} 篇实质正向引用，独立编号 X001–X${String(oh.summary.evidence_count).padStart(3, '0')}），严格独立于正式 45 篇统计。` : ''}另有 ${withSnippets.length} 篇未抽取论文在补充文库中有原文片段。</p>
 <div class="links"><a href="#overview">候选图谱</a><a href="#library">候选文库</a><a href="#audit">书目核查</a></div>
 <h4>证据边界</h4><p>候选图谱、候选文库、书目核查共用 75 篇共享样本。正式调研使用固定分母中的 ${studies.length} 篇（另含 ${oh ? oh.summary.works : 0} 篇独立候补探索，不计入正式统计）。系统对照另有 ${stats.blind_total} 篇锁定材料（${stats.blind_readable} 篇可读），模块实验各自计数。不同样本均严格分口径统计，不得合并相加。</p>
 ${link(scholar.profile, '上海交通大学教师主页')}`,
  );
}
if ($('#sources')) $('#sources').onclick = showSources;
function highlight(s) {
  const t = s.snippet,
    m = s.marker;
  let idx = s.snippet_offset;
  if (!Number.isInteger(idx) || t.slice(idx, idx + m.length) !== m) idx = t.indexOf(m);
  return idx < 0
    ? esc(t)
    : esc(t.slice(0, idx)) + '<mark>' + esc(m) + '</mark>' + esc(t.slice(idx + m.length));
}
function openPaper(p) {
  const g = groups[p.k];
  const pdf = (page) =>
    link(p.checked_url && p.checked_url.split('#')[0] + '#page=' + page, '第 ' + page + ' 页');
  const snippets = p.snippets
    .map(
      (
        s,
      ) => `<article><div class="pair"><b>${s.binding === 'title_year' ? '作者与年份' : '参考文献编号'}</b>${pdf(s.page)}</div>
 <blockquote lang="en">${highlight(s)}</blockquote>
 <small>${esc(s.id)}</small>
 ${s.view ? '<details class="inline-preview"><summary>查看本机原页与定位</summary>' + pagePreview(s.view) + '</details>' : ''}
 <div class="ref">参考文献 ${esc(s.reference_label || s.reference_numbers?.map((n) => '[' + n + ']').join('、'))} ${(s.reference_page ? [s.reference_page] : s.title_pages || []).map(pdf).join(' ')}</div></article>`,
    )
    .join('');
  modal(
    '补充文库 · 文献详情',
    `<div class="meta">${label(p.k)}${p.year} 年 · ${esc(p.id)}</div>
 <h3>${esc(p.title)}</h3><p>${esc(p.authors.join(', '))}</p>
 <div class="links">${link(p.checked_url || p.pdf_url, '论文 PDF', 'primary')}${link(p.source, 'OpenAlex')}${link(p.doi, 'DOI')}</div>
 <h4>正文片段 · ${p.snippets.length}</h4>
 ${snippets || `<p>${esc(statusName[p.status] || '未定位')}。暂无可关联片段，引用用途未知。</p>`}
 ${p.excluded.length ? `<h4>排除记录 · ${p.excluded.length}</h4>${p.excluded.map((s) => `<div class="exclude"><div class="pair"><b>${esc(s.marker)}</b>${pdf(s.page)}</div>${esc(reasons[s.reason] || s.reason)}${s.expected ? '，目标标签为 ' + esc(s.expected) : ''}${s.competing_title ? ' · ' + esc(s.competing_title) : ''}</div>`).join('')}` : ''}
 ${p.pending.length ? '<p>另有 ' + p.pending.length + ' 个标记待核。</p>' : ''}
 <p>以上为对 ${g.name} 的书目核查结果。请结合论文全文判断具体用途。</p>
 <details><summary>文献版本与核验指纹 ⓘ</summary><p>复核日期 ${g.date}<br>被引论文 ${esc(g.seed.title)}<br>文件指纹 · ${esc(p.sha256 || '未获取')}</p></details>`,
  );
}
function openSeed(k) {
  const g = groups[k],
    s = g.seed;
  modal(
    '代表作详情',
    `<div class="meta">${label(k)}${g.direction} · ${s.year}</div><h3>${esc(s.title)}</h3>
 <p>${esc(s.authors.join(', '))}</p><div class="links">${link(s.pdf_url, '论文 PDF', 'primary')}${link(s.doi, 'DOI')}${link(s.source, 'OpenAlex')}</div>
 <h4>候选施引论文</h4><p>共 ${g.papers.length} 篇，其中 ${g.papers.filter((p) => p.snippets.length).length} 篇定位到正文，保留 ${total(g.papers, 'snippets')} 处片段。</p>
 ${btn('在文献库中查看' + icon('arrow'), 'filter', k, 'primary')}`,
  );
}
function openYear(y, k) {
  modal(
    y + ' 年 · ' + groups[k].name,
    papers
      .filter((p) => p.year === y && p.k === k)
      .map((p) => btn(esc(p.title) + icon('right'), 'paper', p.i, 'yearItem'))
      .join(''),
  );
}
function showExport() {
  if (tab === 'works' || tab === 'pool') return exportScope();
  if (tab === 'scholars') return downloadPeople();
  if (tab === 'reader' || tab === 'agent') return deskExport();
  if (['formal', 'lab'].includes(tab)) return exportFormal();
  const list = tab === 'audit' ? excluded : selected();
  modal(
    '导出数据',
    `<h3>${tab === 'audit' ? '含排除记录的文献' : '当前筛选结果'}</h3><p>${list.length} 篇论文 · ${total(list, 'snippets')} 处正文片段 · ${total(list, 'excluded')} 条排除记录</p>${list.length ? '<button class="primary" data-save="json">下载含片段的 JSON</button> <button class="outline" data-save="csv">下载文献表 CSV</button>' : '<p>当前没有可导出的数据，请调整筛选条件。</p>'}`,
  );
}

function save(type) {
  const list = tab === 'audit' ? excluded : selected();
  const csvCell = (v) =>
    '"' +
    String(v ?? '')
      .replace(/^([=+@-])/, "'$1")
      .replaceAll('"', '""') +
    '"';
  const content =
    type === 'json'
      ? JSON.stringify(
          {
            reviewed: date,
            source: 'data/shared',
            papers: list.map(({ k, i, ...p }) => ({ target: groups[k].seed, ...p })),
          },
          null,
          2,
        )
      : '\uFEFF' +
        [
          ['被引论文', '施引论文 ID', '标题', '作者', '年份', '状态', '片段数', '排除数', '来源'],
          ...list.map((p) => [
            groups[p.k].name,
            p.id,
            p.title,
            p.authors.join(', '),
            p.year,
            statusName[p.status],
            p.snippets.length,
            p.excluded.length,
            p.checked_url || p.source,
          ]),
        ]
          .map((row) => row.map(csvCell).join(','))
          .join('\r\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(
    new Blob([content], { type: type === 'json' ? 'application/json' : 'text/csv;charset=utf-8' }),
  );
  a.download = 'CiteAtlas-' + date + '.' + type;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  detail.close();
}
detail.addEventListener('click', (e) => {
  const r = detail.getBoundingClientRect();
  if (
    e.target === detail &&
    (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
  )
    detail.close();
});
document.addEventListener('keydown', (e) => {
  if (e.target.closest('.node') && ['Enter', ' '].includes(e.key)) {
    e.preventDefault();
    e.target.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  }
});
document.addEventListener('click', (e) => {
  const same = e.target.closest('dialog a[href^="#"]');
  if (same && same.hash === location.hash) detail.close();
  const t = e.target.closest('button,.node');
  if (!t) return;
  const d = t.dataset;
  if ('paper' in d) openPaper(papers[d.paper]);
  if ('seed' in d) openSeed(+d.seed);
  if ('close' in d) detail.close();
  if ('help' in d) showSources();
  if ('view' in d) {
    view = +d.view;
    renderGraph();
    $('[data-view="' + view + '"]').focus({ preventScroll: true });
  }
  if ('zoom' in d) {
    zoom = d.zoom === 'fit' ? 1 : Math.max(1, Math.min(3, zoom + (d.zoom === 'plus' ? 0.35 : -0.35)));
    applyZoom();
  }
  if ('year' in d) openYear(+d.year, +d.k);
  if ('filter' in d || 'clear' in d) {
    detail.close();
    filters = { k: d.filter || '', q: '', status: '', order: '' };
    page = 0;
    if ('filter' in d && tab !== 'library') location.hash = 'library';
    else render();
  }
  if ('page' in d) {
    page += +d.page;
    renderRows();
    $('#papers').scrollIntoView();
    $('.row[data-paper]').focus({ preventScroll: true });
  }
  if ('save' in d) save(d.save);
});
