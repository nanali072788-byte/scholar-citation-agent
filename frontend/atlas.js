// Navigation shared by the file build and the optional loopback service.
Object.assign(paths, {
  scholars:
    'M15 21v-2a6 6 0 0 0-12 0v2M13 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0M17 4a4 4 0 0 1 0 7m0 3a6 6 0 0 1 4 6',
  formal: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  reader: 'M12 6C9 4 6 4 2 5v14c4-1 7-1 10 1 3-2 6-2 10-1V5c-4-1-7-1-10 1Zm0 0v14',
  agent: 'M4 3h6v6H4zM14 15h6v6h-6zM7 9v6a3 3 0 0 0 3 3h4M15 6h6m-3-3v6',
  lab: 'M9 3h6M10 3v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3M8 14h8',
  audit: 'M14 3H5v18h14V8Zm0 0v5h5M8 14l3 3 5-6',
  menu: 'M3 6h18M3 12h18M3 18h18',
  matrix: 'M3 4h18v16H3zM3 9h18M3 14h18M10 4v16',
  flow: 'M3 4v16M21 3v6m0 6v6M3 7c8 0 9-1 18-1M3 11c9 0 10 6 18 6M3 17c9 0 10 2 18 2',
  book: 'M6 3h13v18H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Zm13 14H6a2 2 0 0 0-2 2M9 3v8l3-2 3 2V3',
});
const mobileRail = matchMedia('(max-width: 960px)');
const menu = $('#menuToggle');
menu.innerHTML = icon('menu', 22);
function railOpen(open) {
  document.body.classList.toggle('nav-open', open);
  if ($('#rail')) $('#rail').inert = mobileRail.matches && !open;
  if ($('.ca-topbar .brand')) $('.ca-topbar .brand').inert = open;
  if (menu) menu.inert = open;
  if ($('#dimmer')) $('#dimmer').hidden = !open;
  menu?.setAttribute('aria-expanded', String(open));
  if ($('#main')) $('#main').inert = open;
  if (open) ($('#navigation a[aria-current]') || $('#navigation a'))?.focus();
}
menu.onclick = () => railOpen(true);
$('#closeNav').innerHTML = icon('close', 20);
$('#closeNav').onclick = () => $('#dimmer').click();
const toolbox = $('.toolbox');
document.addEventListener('click', (e) => {
  if (toolbox && !e.target.closest('.toolbox summary')) toolbox.open = false;
  const home = e.target.closest('.site-header a[href^="#"]');
  if (home && home.hash === location.hash && !e.metaKey && !e.ctrlKey) {
    window.scrollTo({
      top: 0,
      behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
    });
  }
  if (e.target.closest('[data-explore]')) {
    const target = $('#stage-01') || $('#flow');
    target?.scrollIntoView({
      behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
    });
    target?.focus({ preventScroll: true });
  }
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && toolbox?.open) {
    toolbox.open = false;
    toolbox.querySelector('summary')?.focus();
  }
});
if (toolbox) {
  toolbox.addEventListener('focusout', (e) => {
    if (e.relatedTarget && !toolbox.contains(e.relatedTarget)) toolbox.open = false;
  });
}
$('#dimmer').onclick = () => {
  railOpen(false);
  menu.focus();
};
mobileRail.addEventListener('change', () => railOpen(false));
$('#skip').onclick = (e) => {
  e.preventDefault();
  $('#main').focus();
};
$('#rail').addEventListener('click', (e) => {
  if (e.target.closest('a,button') && mobileRail.matches) {
    railOpen(false);
    menu.focus();
  }
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && document.body.classList.contains('nav-open')) $('#dimmer').click();
});
if ($('#sources')) $('#sources').innerHTML = icon('info', 18) + '数据来源与口径';
if ($('#resources')) {
  $('#resources').innerHTML = '<button id="exportData">' + icon('down', 17) + '导出数据</button>';
  $('#exportData').onclick = showExport;
}
if ($('#openReport')) $('#openReport').innerHTML = runFile('report.html', '阅读报告');
$('#export').innerHTML = icon('down', 15) + '报告与导出';
function openReportModal() {
  const download = (key, label, cls = '') =>
    run.files[key]
      ? `<a download href="${esc(run.files[key])}" class="${cls}">${icon('down', 15)}${label}</a>`
      : '';
  modal(
    '导出报告与数据',
    `<div class="report-menu">
    <h3>俞凯（Kai Yu）代表作学术引用调研报告</h3>
    <p>正式核验样本 · 引用检索截至 ${esc(run.scope.citation_cutoff_date)}</p>
    <div class="links">${runFile('report.html', '阅读 HTML 报告')}${download('report.pdf', '下载 PDF 报告', 'primary')}${download('report.html', '下载 HTML', 'outline')}${btn('导出当前视图 JSON / CSV', 'openexport', '', 'outline')}</div>
    <h4>原始数据与核验文件包</h4>
    <div class="links">${download('evidence_table.csv', '证据表 CSV')}${download('evidence.json', '完整证据包')}${download('coverage.json', '覆盖统计')}${download('impact.json', '敏感度分层')}${download('exploration.json', '独立候补探索')}${download('acquisition.json', '原文获取记录')}${download('ecosystem.json', '开源生态线索')}${download('events.json', '核查步骤日志')}${download('input.json', '调研输入配置')}</div></div>`,
  );
}
$('#export').onclick = openReportModal;
// A strand per sampled paper. Hollow endpoints mark papers without a verified citation.
function originalLinks(interactive = false) {
  const bundles = groups.map((g, k) => {
    const rows = studies.filter((r) => r.k === k);
    const start = 58 + k * 112;
    const wires = rows
      .map((r, i) => {
        const n = (i + 0.5) / rows.length - 0.5;
        const end = start + 92 * n;
        const bend = [203, -187, -153][k] + n * 158;
        const d = `M 10 ${start} C 172 ${start} 166 ${start + bend} 291 ${start + bend * 0.53} S 376 ${end} 464 ${end}`;
        const control = interactive ? `role="button" tabindex="0" data-demo-paper="${r.wid}" aria-label="${esc(r.title)}"` : '';
        return `<path class="strand" ${control} d="${d}"><title>${esc(r.title)} · ${r.binding === 'bound' ? '已核实引用' : '未核实引用'}</title></path>
        ${i % 3 === 1 ? `<path class="pulse" pathLength="100" style="--delay:-${(i * 0.32 + k).toFixed(2)}s" d="${d}"/>` : ''}
        <rect class="${r.binding === 'bound' ? 'solid' : ''}" x="462" y="${end - 2}" width="4" height="4"/>`;
      })
      .join('');
    return `<g class="c${k}">${wires}<circle cx="10" cy="${start}" r="6"/></g>`;
  });
  return `<div class="originals" aria-label="代表作原文">
    <div class="work-links">${groups.map((g) => link(g.seed.pdf_url, g.name, 'original-link')).join('')}</div>
    <svg viewBox="0 0 474 340" role="${interactive ? 'group' : 'img'}" aria-label="每条线代表一篇抽样论文，实心方块表示已核实引用，空心方块表示未核实">
      ${bundles.join('')}
    </svg>
  </div>`;
}
function shell() {
  document.body.dataset.tab = tab;
  const primaryActive =
    tab === 'lab'
      ? 'lab'
      : ['workspace', 'run', 'compare'].includes(tab)
        ? 'workspace'
        : 'formal';
  const navItems = [
    ['workspace', '工作台'],
    ['formal', '俞凯案例演示'],
    ['lab', '实验与基准评测'],
  ];
  $('#navigation').innerHTML = navItems
    .map(
      ([id, text]) =>
        `<a href="#${id}" ${id === primaryActive ? 'aria-current="page"' : ''}>${text}</a>`,
    )
    .join('');
  document.title = 'CiteAtlas · ' + (tabs[tab] || '调研工作台');
  railOpen(false);
}

// Each ribbon belongs to one target work. Switch between claims and distinct papers.
let flowMode = 'claims',
  asTable = false;
const flowLabels = {
  claims: {
    extend: '方法扩展',
    adopt: '方法采用',
    reuse_resource: '资源复用',
    compare: '实验对比',
    background: '背景介绍',
    mention: '一般提及',
  },
  papers: { tier12: '实质正向', otherBound: '其他已核实', unknown: '未获全文' },
};
function distribution(mode) {
  const labels = flowLabels[mode],
    keys = Object.keys(labels);
  const grid = groups.map((g) => Object.fromEntries(keys.map((k) => [k, 0])));
  for (const r of studies) {
    if (mode === 'claims') for (const c of r.claims) grid[r.k][c.action]++;
    else grid[r.k][r.tier12 ? 'tier12' : r.binding === 'bound' ? 'otherBound' : 'unknown']++;
  }
  const left = grid.map((x) => Object.values(x).reduce((a, b) => a + b, 0));
  const right = keys.map((k) => grid.reduce((n, row) => n + row[k], 0));
  const total = left.reduce((a, b) => a + b, 0);
  return { labels, keys, grid, left, right, total, unit: mode === 'claims' ? '条' : '篇' };
}
function network() {
  const mid = (list) => list.reduce((sum, i) => sum + i + 0.5, 0) / list.length;
  const nodes = (key) => {
    const map = new Map();
    creditRows.forEach((edge, i) => {
      const id = key(edge);
      if (!map.has(id)) map.set(id, []);
      map.get(id).push(i);
    });
    return map;
  };
  const works = nodes((e) => e.r.k),
    authors = nodes((e) => e.person.person_name);
  const n = creditRows.length;
  const pos = (indices) => `style="top:${(100 * mid(indices)) / n}%" data-edges="${indices.join(' ')}"`;
  const edges = creditRows
    .map(({ r, person }, i) => {
      const y = mid([i]),
        left = mid(works.get(r.k)),
        right = mid(authors.get(person.person_name));
      return `<path class="c${r.k}" data-edges="${i}" d="M14 ${left} C19 ${left} 18 ${y} 23 ${y} M56 ${y} C60 ${y} 60 ${right} 64 ${right}"/>`;
    })
    .join('');
  const origins = [...works]
    .map(([k, ids]) => {
      const key = allKeys.find(
        (i) => records[i].kind === 'work_contribution' && records[i].work_id === groups[k].seed.id,
      );
      return `<a ${pos(ids)} class="net-work c${k}" href="#reader/${codeOf(key)}">${groups[k].name}<small>${ids.length} 篇</small></a>`;
    })
    .join('');
  const articles = creditRows
    .map(({ r }, i) => {
      const key = paperKey(r);
      const short = r.title
        .split(':')[0]
        .replace('Evaluating NL2SQL via SQL2NL', 'NL2SQL via SQL2NL')
        .replace('A Survey of Text-to-SQL in the Era of LLMs', 'Text-to-SQL 综述');
      return `<a ${pos([i])} class="net-paper c${r.k}" href="#reader/${codeOf(key)}" title="${esc(r.title)}" aria-label="${esc(r.title)} · ${codeOf(key)}"><b>${esc(short)}</b><small>${flowLabels.claims[r.claims.find((c) => supports(c).includes(key)).action]}</small></a>`;
    })
    .join('');
  const people = [...authors]
    .map(([name, ids]) => {
      const p = creditRows[ids[0]].person;
      const initials = name
        .split(' ')
        .map((part) => part[0])
        .join('')
        .slice(0, 2);
      return `<button ${pos(ids)} class="net-person c${creditRows[ids[0]].r.k}" data-person="${ids[0]}"><span aria-hidden="true">${esc(initials)}</span><span><b>${esc(name)}</b><small>${esc(p.honor)}</small></span></button>`;
    })
    .join('');
  return `<div class="relations"><div class="net-labels"><span>代表作</span><span>施引论文</span><span>共同作者</span></div>
  <div class="net"><svg aria-hidden="true" viewBox="0 0 100 ${n}" preserveAspectRatio="none">${edges}</svg>${origins}${articles}${people}</div></div>
  <div class="flow-foot"><span>${authors.size} 位 Fellow · ${qualifiedPapers.length} 篇论文 · ${qualifiedPapers.filter((r) => r.tier12).length} 篇实质正向</span><button data-stat="notable">查看论文 ${icon('right', 14)}</button></div>`;
}
function personEvidence(index) {
  const name = creditRows[index].person.person_name;
  const entries = creditRows.filter((e) => e.person.person_name === name);
  modal(
    esc(name),
    entries
      .map(({ r, person: p }) => {
        const refs = p.evidence_ids
          .map((k) => readLink(k, types[records[k].kind] + ' ' + codeOf(k)))
          .join('');
        return `<article><div class="meta">${esc(p.honor)} · ${esc(p.awarded_at)}</div><h3>${esc(r.title)}</h3><p>引用 ${r.target}　·　${flowLabels.claims[r.claims[0].action]}</p>
    <div class="links">${readLink(paperKey(r), '施引原文 ' + codeOf(paperKey(r)), 'primary')}${refs}</div></article>`;
      })
      .join(''),
  );
}
function traceNetwork(e) {
  const node = e.target.closest('.net a, .net button');
  if (!node) return;
  const ids = node.dataset.edges.split(' ');
  const reset = ['pointerout', 'focusout'].includes(e.type);
  for (const item of node.parentElement.querySelectorAll('[data-edges]'))
    item.classList.toggle(
      'dim-edge',
      !reset && !item.dataset.edges.split(' ').some((id) => ids.includes(id)),
    );
}
for (const event of ['pointerover', 'pointerout', 'focusin', 'focusout'])
  document.addEventListener(event, traceNetwork);
function chartHeader() {
  const options = {
    stream: 'Agent 运行流',
    claims: '引用用途',
    papers: '全文覆盖',
    network: '学者关系',
  };
  return `<div class="pair flow-head"><h2>${flowMode === 'network' ? '引用关系' : flowMode === 'stream' ? 'Agent 调研路径' : '引用分布'}</h2><div class="flow-controls">${Object.entries(
    options,
  )
    .map(
      ([key, title]) =>
        `<button data-distribution="${key}" aria-pressed="${key === flowMode}">${title}</button>`,
    )
    .join(
      '',
    )}${!flowLabels[flowMode] ? '' : `<button data-matrix aria-label="切换${asTable ? '流向图' : '表格'}" title="切换${asTable ? '流向图' : '表格'}">${icon(asTable ? 'flow' : 'matrix', 17)}</button>`}</div></div>`;
}

function flowChart() {
  if (flowMode === 'network') return chartHeader() + network();
  if (flowMode === 'stream') return chartHeader() + eventStream();
  const d = distribution(flowMode),
    { labels, keys, grid, left, right, total, unit } = d;
  const height = 280,
    step = (height - (keys.length - 1) * 24 - 12) / total;
  const stack = (counts) => {
    let y = 6;
    return counts.map((n) => {
      const top = y,
        h = n * step;
      y += h + (height - 12 - step * total) / (counts.length - 1);
      return { top, h, center: ((top + h / 2) / height) * 100 };
    });
  };
  const a = stack(left),
    z = stack(right),
    ends = z.map((v) => v.top);
  const targetButtons = a
    .map(
      (v, k) =>
        `<button class="from c${k}" data-from="${k}" style="top:${v.center}%">${cover(k)}<span><b>${groups[k].name}</b><small>${left[k]} ${unit}</small></span></button>`,
    )
    .join('');
  const endButtons = z
    .map(
      (v, i) =>
        `<button class="to" data-to="${keys[i]}" style="top:${v.center}%"><span>${labels[keys[i]]}</span><b>${right[i]}</b></button>`,
    )
    .join('');
  const strips = a
    .map((start, k) => {
      let y = start.top;
      return keys
        .map((key, i) => {
          const count = grid[k][key];
          if (!count) return '';
          const h = count * step,
            top = ends[i],
            from = y;
          y += h;
          ends[i] += h;
          const name = `${groups[k].name} · ${labels[key]} ${count} ${unit}`;
          return `<path class="ribbon c${k}" role="button" tabindex="0" aria-label="${name}" data-from="${k}" data-to="${key}" d="M0 ${from} C140 ${from} 140 ${top} 280 ${top} v${h} C140 ${top + h} 140 ${from + h} 0 ${from + h}Z"><title>${name}</title></path><path class="ribbon-current" pathLength="100" d="M0 ${from + h / 2} C140 ${from + h / 2} 140 ${top + h / 2} 280 ${top + h / 2}" aria-hidden="true" style="--lag:${(i + k) * 0.16}s"/>`;
        })
        .join('');
    })
    .join('');
  const chart = `<div class="bands"><div class="origins">${targetButtons}</div>
 <div class="loom"><svg viewBox="0 0 280 ${height}" preserveAspectRatio="none" aria-label="${total} ${unit}引用分布">${strips}</svg>
 ${a.map((v, k) => `<i class="c${k}" style="top:${(v.top / height) * 100}%;height:${(v.h / height) * 100}%"></i>`).join('')}
 ${z.map((v) => `<i class="terminal" style="top:${(v.top / height) * 100}%;height:${(v.h / height) * 100}%"></i>`).join('')}</div>
 <div class="destinations">${endButtons}</div></div>`;
  const matrix = `<table class="flow-table"><caption class="sr">按代表作统计，共 ${total} ${unit}</caption><thead><tr><th>${unit === '篇' ? '覆盖' : '用途'}</th>${groups.map((g) => `<th>${g.name}</th>`).join('')}<th>合计</th></tr></thead><tbody>
 ${keys.map((key, i) => `<tr><th scope="row">${labels[key]}</th>${grid.map((counts, k) => `<td>${counts[key] ? `<button data-from="${k}" data-to="${key}" aria-label="${groups[k].name} ${labels[key]} ${counts[key]} ${unit}">${counts[key]}</button>` : '0'}</td>`).join('')}<td>${right[i]}</td></tr>`).join('')}</tbody></table>`;
  return `${chartHeader()}
 ${asTable ? matrix : chart}
 <div class="flow-foot"><span id="flow-hint" aria-live="polite">${flowMode === 'claims' ? '按主张统计，同一论文可有多种用途。' : `按论文去重。实质正向 ${stats.tier12_works} 篇（含实质使用/复用 ${stats.used_works} 篇，严格独立 ${stats.strict_tier12} 篇）。`}</span>
 <button data-plan>抽样过程 ${icon('right', 14)}</button></div>`;
}
function setFlowFocus(node) {
  const el = $('#flow');
  if (!el || !flowLabels[flowMode]) return;
  const from =
    node?.dataset.from ??
    (!node && state.target ? String(groups.findIndex((g) => g.name === state.target)) : '');
  const to =
    node?.dataset.to ?? (!node && Object.hasOwn(flowLabels[flowMode], state.kind) ? state.kind : '');
  el.querySelectorAll('[data-from],[data-to]').forEach((x) => {
    const faded =
      (from !== '' && x.dataset.from !== undefined && x.dataset.from !== from) ||
      (to && x.dataset.to !== undefined && x.dataset.to !== to);
    x.classList.toggle('muted', !!faded);
    x.classList.toggle('hot', !faded && !!(from !== '' || to));
  });
  const hint = $('#flow-hint');
  if (!hint.dataset.original) hint.dataset.original = hint.textContent;
  const d = distribution(flowMode);
  if (from === '' && !to) {
    hint.textContent = hint.dataset.original;
    return;
  }
  const value = from !== '' ? (to ? d.grid[from][to] : d.left[from]) : d.right[d.keys.indexOf(to)];
  hint.textContent =
    [groups[from]?.name, d.labels[to], value + ' ' + d.unit].filter(Boolean).join(' · ') +
    (node ? '，点击筛选' : '');
}
function filterPapers(target, kind) {
  Object.assign(state, { target, kind, query: '' });
  if ($('#demo-audit') && typeof syncStoryFilter === 'function') {
    syncStoryFilter(target, kind);
    return;
  }
  for (const key of Object.keys(state)) if ($('#f-' + key)) $('#f-' + key).value = state[key];
  if ($('#f-results')) showList();
  setFlowFocus();
  const example = papersMatching().find((r) => r.claims.length);
  if (example)
    displayExample(
      paperKey(
        example,
        example.claims.find((c) => c.action === kind),
      ),
    );
  $('#formal-list')?.scrollIntoView({
    block: 'start',
    behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
  });
  $('#formal-list')?.focus({ preventScroll: true });
}
// One paper per position. The selected claim determines the excerpt and its page.
const portfolios = groups.map((g, k) => {
  const list = studies.filter((r) => r.k === k && r.binding === 'bound' && bodyKeys(r).length);
  const rank = (r) => {
    const i = highlights.findIndex((item) => rowFor(keysByCode.get(item.code)) === r);
    return i < 0 ? highlights.length : i;
  };
  return list.sort((a, b) => rank(a) - rank(b));
});
function paperKey(r, claim) {
  const keys = claim ? supports(claim).filter((k) => records[k].kind === 'body') : bodyKeys(r);
  return highlights.map((item) => keysByCode.get(item.code)).find((k) => keys.includes(k)) || keys[0];
}
let activeKey = paperKey(portfolios[0][0]);
function quoteText(k) {
  const e = records[k],
    note = highlights.find((item) => item.code === codeOf(k));
  if (note && e.quote.includes(note.quote))
    return esc(note.quote).replace(note.focus, '<mark>' + note.focus + '</mark>');
  const snippet = e.quote.length <= 210 ? e.quote : e.quote.slice(0, 205).replace(/\s+\S*$/, '') + '…';
  return esc(snippet);
}
function feature() {
  const k = activeKey,
    r = rowFor(k),
    e = records[k],
    list = portfolios[r.k],
    idx = list.indexOf(r);
  const note = highlights.find((item) => item.code === codeOf(k));
  const current = r.claims.find((c) => supports(c).includes(k)) || r.claims[0];
  const name = note?.name || r.title.split(':')[0];
  const people = r.people.filter((p) => isEligible(r, p));
  const title = `<button class="feature-title" data-study="${r.wid}" title="${esc(r.title)}" aria-label="查看论文详情 ${esc(r.title)}">${esc(name)} ${icon('right', 16)}</button>`;
  const claimPicker =
    r.claims.length === 1
      ? `<strong>${flowLabels.claims[current.action]}</strong>`
      : `<select id="pickClaim" aria-label="切换本篇引用主张">${r.claims.map((c, i) => `<option value="${i}" ${c === current ? 'selected' : ''}>${flowLabels.claims[c.action]} · ${i + 1}/${r.claims.length}</option>`).join('')}</select>`;
  return `<div class="pair"><h2>引用实例 <small>共 ${portfolios.flat().length} 篇</small></h2><div class="switcher"><button data-turn="-1" aria-label="上一篇施引论文">${icon('left', 16)}</button><span>${idx + 1} / ${list.length}</span><button data-turn="1" aria-label="下一篇施引论文">${icon('right', 16)}</button></div></div>
 <div class="work-choices" role="group" aria-label="按代表作查看引用">${groups.map((g, i) => `<button class="c${i}" data-work-choice="${i}" aria-pressed="${i === r.k}">${g.name} <small>${portfolios[i].length}</small></button>`).join('')}</div>
 <div class="case-copy"><div class="case-label">${claimPicker}<span>${esc(r.year)}</span>
 <label class="pickPaper">切换论文 ${icon('chevron', 14)}<select aria-label="选择施引论文" id="pickPaper">${list.map((x, i) => `<option value="${i}" ${i === idx ? 'selected' : ''}>${esc(x.title)}</option>`).join('')}</select></label></div>
 ${title}<blockquote lang="en">“${quoteText(k)}”</blockquote>
 ${!note && readingText(current).length > 104 ? `<details class="long-claim"><summary>查看完整判断</summary><p class="rationale">${esc(readingText(current))}</p></details>` : `<p class="rationale">${esc(note?.why || readingText(current))}</p>`}
 ${people
   .map(
     (
       p,
     ) => `<div class="featured-author">${icon('scholars', 16)}<span>${esc(p.person_name)} · ${esc(p.honor)}</span>
 ${p.evidence_ids
   .filter((k) => ['byline', 'honor'].includes(records[k].kind))
   .map((k) => readLink(k, records[k].kind === 'byline' ? '署名' : '荣誉', 'person-ref'))
   .join('')}</div>`,
   )
   .join('')}
 </div>
 <div class="case-actions">${readLink(k, icon('reader', 17) + '施引原文 ' + codeOf(k) + ' · 第 ' + e.page + ' 页', 'primary')}<a href="#agent/${r.wid}">决策过程</a>${btn('模拟撤证', 'withdraw', codeOf(k), 'quiet')}</div>`;
}
function displayExample(key, focus) {
  unavailablePaper = null;
  activeKey = key;
  if ($('#case')) $('#case').innerHTML = feature();
  if (flowMode === 'stream' && $('#flow')) $('#flow').innerHTML = flowChart();
  if (focus) $('#case ' + focus)?.focus({ preventScroll: true });
}
document.addEventListener('change', (e) => {
  if (!['pickPaper', 'pickClaim'].includes(e.target.id)) return;
  const r = rowFor(activeKey),
    i = Number(e.target.value);
  displayExample(
    e.target.id === 'pickPaper' ? paperKey(portfolios[r.k][i]) : paperKey(r, r.claims[i]),
    '#' + e.target.id,
  );
});
document.addEventListener('click', (e) => {
  const control = e.target.closest('#case [data-work-choice],#case [data-turn]');
  if (!control) return;
  const { workChoice, turn } = control.dataset;
  if (workChoice !== undefined) {
    displayExample(paperKey(portfolios[+workChoice][0]), `[data-work-choice="${workChoice}"]`);
  } else {
    const r = rowFor(activeKey),
      list = portfolios[r.k];
    displayExample(
      paperKey(list[(list.indexOf(r) + Number(turn) + list.length) % list.length]),
      `[data-turn="${turn}"]`,
    );
  }
});

// Filter at author level before counting papers, so a coauthor cannot inherit someone else's status.
const isEligible = (r, p) =>
  r.overlap !== 'self_citation' && p.temporal_relation === 'prior_or_concurrent';
const peopleRows = studies.flatMap((r) =>
  r.people.map((person) => ({ r, person, eligible: isEligible(r, person) })),
);
const qualified = peopleRows.filter((x) => x.eligible);
// Each edge is an eligible byline on a verified citing paper. A shared author
// has one node and separate byline records for each paper.
const creditRows = [...qualified].sort(
  (a, b) =>
    a.r.k - b.r.k ||
    a.person.person_name.localeCompare(b.person.person_name) ||
    Number(b.r.used) - Number(a.r.used),
);
const qualifiedPapers = [...new Set(qualified.map((x) => x.r))];
const isPositive = (r) => r.claims.some((c) => c.sentiment === 'positive');
const distinctPeople = new Set(qualified.map((x) => x.person.person_name)).size;
const notablePositive = qualifiedPapers.filter(isPositive).length;
function peoplePage(wid) {
  const order = [...qualified].sort(
    (a, b) => Number(b.r.used) - Number(a.r.used) || Number(isPositive(b.r)) - Number(isPositive(a.r)),
  );
  const rejected = peopleRows.filter((x) => !x.eligible);
  function entry({ r, person: p, eligible }) {
    const ref = (type, text) => {
      const key = p.evidence_ids.find((k) => records[k].kind === type);
      return key ? readLink(key, text + ' ' + codeOf(key), 'person-ref') : '';
    };
    const claim = r.claims.find((c) => c.sentiment === 'positive') || r.claims[0];
    const body = paperKey(r, claim);
    const actions = [...new Set(r.claims.map((c) => flowLabels.claims[c.action]))].join('、');
    const reason = r.overlap === 'self_citation' ? '自引' : '荣誉晚于论文版本';
    return `<article class="credit ${wid === r.wid ? 'chosen' : ''}" data-credit="${r.wid}">
   <div><h3>${esc(p.person_name)}</h3><p>${esc(p.honor)}</p>
   <small>${eligible ? '荣誉记录年份 ' + esc(p.awarded_at) : reason + ' · 未计入'}</small></div>
   <div><div class="credit-meta">${label(r.k)}<span>${actions}</span>${isPositive(r) ? '<strong>论文明确正面评价</strong>' : ''}</div>
   ${btn(esc(r.title), 'study', r.wid, 'credit-title')}
   <div class="credit-links">${ref('byline', '署名')}${ref('honor', '荣誉')}${ref('date', '版本')}${body ? readLink(body, '正文 ' + codeOf(body), 'person-ref') : ''}</div></div></article>`;
  }
  $('#main').innerHTML =
    `<div class="desk-head"><h1>知名学者署名</h1><p>${distinctPeople} 位学者　·　${qualifiedPapers.length} 篇施引论文</p></div>
 <section class="card credit-panel"><h2>署名与引用依据</h2>
 <p>仅计入非自引论文，且学者在该论文版本发表时已具备相应荣誉。${qualifiedPapers.filter((r) => r.used).length} 篇涉及实质使用/复用，${qualifiedPapers.filter((r) => r.tier12).length} 篇进入实质正向，${notablePositive} 篇有明确正面评价，各项可重叠。引用和评价归于论文，不能据此认定某位合著者本人的态度。</p>
 ${order.map(entry).join('')}</section>
 <details class="card credit-panel excluded-credits"><summary>未计入的 ${rejected.length} 条署名记录</summary>${rejected.map(entry).join('')}</details>`;
}
function downloadPeople() {
  const a = document.createElement('a');
  const data = peopleRows.map(({ r, person, eligible }) => ({
    wid: r.wid,
    title: r.title,
    target: r.target,
    overlap: r.overlap,
    eligible,
    person,
    actions: r.claims.map((c) => c.action),
    paper_positive: isPositive(r),
    evidence: person.evidence_ids.map((k) => records[k].display_id),
    body: bodyKeys(r).map(codeOf),
  }));
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify({ snapshot: stats.snapshot, records: data }, null, 2)], {
      type: 'application/json',
    }),
  );
  a.download = 'CiteAtlas-scholars.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}

// Claims have their own denominator. Keep each linked to its source paper and exact excerpts.
function claimIndex() {
  const claims = studies.flatMap((r) => r.claims.map((c) => ({ r, c })));
  modal(
    '引用主张 · ' + claims.length + ' 条',
    `<p>按代表作和施引论文排列。点证据编号核对正文，点论文标题查看完整依据和限定条件。</p>
 <div class="claim-index">${claims
   .map(({ r, c }, i) => {
     const links = supports(c)
       .filter((k) => records[k].kind === 'body')
       .map((k) => readLink(k, codeOf(k) + (c.limiting_evidence_ids.includes(k) ? ' · 限定' : '')))
       .join('');
     return `<article><div class="pair"><span>${i + 1}　${label(r.k)}</span><strong>${flowLabels.claims[c.action]}</strong></div>
   ${btn(esc(r.title), 'study', r.wid, 'claim-source')}<p>${esc(readingText(c))}</p>
   <div class="links">${links}<a href="#agent/${r.wid}">决策过程 ${icon('right', 14)}</a></div></article>`;
   })
   .join('')}</div>`,
  );
}

function showOneHop() {
  const oh = result.one_hop;
  if (!oh) return;
  const s = oh.summary;
  const evMap = new Map((oh.evidence || []).map((e) => [e.anchor, e]));
  const ret = oh.retraction
    ? ` · 撤证复核 ${oh.retraction.triggers_fired} / ${oh.retraction.results_tested} 触发`
    : '';
  const items = (oh.results || [])
    .map((r) => {
      const cls = r.tier12 ? '一、二档发现' : '三档参考';
      const claims = (r.findings || [])
        .map((f) => {
          const refs = [...(f.anchors || []), ...(f.limiting_anchors || [])]
            .map((a) => {
              const ev = evMap.get(a);
              const quote = ev ? ` p.${ev.page ?? '—'}: ${ev.quote}` : '';
              return `<span title="${esc(quote)}">[${esc(a)}]${ev?.page ? ' p.' + ev.page : ''}</span>`;
            })
            .join(' ');
          return `<p><b>${esc(purpose[f.action] || f.action)}${f.sentiment === 'positive' ? ' · 正面评价' : ''}</b>　${esc(f.text)}<br><small>${refs}</small></p>`;
        })
        .join('');
      return `<article><div class="meta">${esc(r.target)} · ${esc(r.citing_work_id)} · ${r.year || '—'} · ${cls}</div><h4>${esc(r.title)}</h4><p>${esc((r.authors || []).slice(0, 6).join(', '))}${r.authors?.length > 6 ? ' 等' : ''} · ${esc(overlap[r.overlap] || r.overlap || '')}</p>${claims || '<p>未发布主张。</p>'}</article>`;
    })
    .join('');
  const evList = (oh.evidence || [])
    .map(
      (e) =>
        `<article><div class="pair"><b>${esc(e.display_id)} · ${esc(types[e.kind] || e.kind)}${e.page ? ' · 第 ' + e.page + ' 页' : ''}</b>${link(e.source_url, '原文来源')}</div><small>${esc(e.target)} · ${esc(e.citing_title)}</small><blockquote>${esc(e.quote)}</blockquote></article>`,
    )
    .join('');
  modal(
    '独立候补探索（不计入正式统计）',
    `<p><strong>统计隔离声明</strong>：本批次来自候补池的独立探索（每代表作上限 ${oh.cap_per_target ?? 3} 篇），严格独立于正式 45 篇抽样统计，不得相加。</p>
 <p>共探索 ${s.works} 篇，可读 ${s.readable} 篇，绑定 ${s.bound} 篇，产出 ${s.claims} 条主张，其中 <b>${s.tier12} 篇实质正向发现</b>（<code>X001–X${String(s.evidence_count).padStart(3, '0')}</code> 共 ${s.evidence_count} 条证据${ret}）。</p>
 ${items}
 <details><summary>查看独立探索 X 编号证据表（${s.evidence_count} 条）</summary>${evList}</details>`,
  );
}

function opening() {
  const bound = studies.filter((r) => r.binding === 'bound').length;
  const oh = result.one_hop;
  return `<section class="subject">
   <div class="identity">
    <h1>俞凯 <span lang="en">Kai Yu</span>${link(scholar.profile, '<span class="sr">查看学者主页</span>', 'profile')}<br>学术引用图谱</h1>
    <div class="byline">上海交通大学 <span>检索截至 ${esc(run.scope.citation_cutoff_date.replaceAll('-', '.'))}</span></div>
    <div class="entry-actions">
      <button class="primary" data-explore>探索引用 ${icon('arrow', 21)}</button>
      <a href="#reader">阅读原文证据</a>
    </div>
   </div>
   ${originalLinks()}
  </section>
 <div class="facts">${[
   [studies.length, '抽样论文', ''],
   [bound, '核实引用', 'bound'],
   [stats.used_works, '实质使用/复用', 'used'],
   [stats.tier12_works, '实质正向', 'tier12'],
 ]
   .map(
     ([value, name, filter]) =>
       `<button data-stat="${filter}"><b>${value}</b><span>${name}</span></button>`,
   )
   .join('')}</div>
 <div class="spread"><section class="card" id="flow" tabindex="-1">${flowChart()}</section><section class="card" id="case" aria-live="polite">${feature()}</section></div>
 <div class="underchart"><button data-stat="claims">引用主张 · ${stats.claims} 条 ${icon('right', 15)}</button>
 <button data-stat="strictUse">严格独立一二档 · ${stats.strict_tier12} 篇 ${icon('right', 15)}</button>
 ${oh ? `<button data-onehop>独立探索 · ${oh.summary.works} 篇（另计） ${icon('right', 15)}</button>` : ''}
 <a class="people-link" href="#pool">抽样与候选池 · ${discovery.pool.length} 篇 ${icon('right', 15)}</a>
 <a class="people-link" href="#pool/preview">补充原文 · ${withSnippets.length} 篇 ${icon('right', 15)}</a>
 <a class="people-link" href="#formal/ecosystem">开源生态 · ${result.repos.length} 条线索 ${icon('right', 15)}</a>
 <button data-gaps>未获全文 ${studies.length - bound} 篇 ${icon('right', 15)}</button></div>`;
}
function paperLine(r) {
  const ids = bodyKeys(r),
    match =
      ids.find((k) => codeOf(k) === state.query.trim().toUpperCase()) ||
      ids.find((k) => r.claims.some((c) => c.action === state.kind && supports(c).includes(k))) ||
      ids[0];
  const categories = [...new Set(r.claims.map((c) => purpose[c.action]))];
  return `<div class="index-grid paper-line">
 <button data-study="${r.wid}" class="paper-title">${icon('file', 18)}<span><b>${esc(r.title)}</b><small>${esc(r.year)}　${r.extra ? '补查' : '初选'}　${overlap[r.overlap]}</small>${r.people
   .filter((p) => isEligible(r, p))
   .map(
     (p) => `<small class="inline-credit"><span>${esc(p.person_name)} · ${esc(p.honor)}</span></small>`,
   )
   .join('')}</span></button>
 ${label(r.k)}<span class="roles ${r.used ? 'f-used' : ''}">${missing[r.access] || categories.join(' / ')}</span>
 ${match ? readLink(match, codeOf(match) + (ids.length > 1 ? ' +' + (ids.length - 1) : ''), 'direct') : btn('查看原因', 'study', r.wid, 'quiet')}</div>`;
}
function pointToFlow(e) {
  const node = e.target.closest('#flow [data-from],#flow [data-to]');
  if (node) setFlowFocus(node);
}
document.addEventListener('pointerover', pointToFlow);
document.addEventListener('focusin', pointToFlow);
for (const event of ['pointerout', 'focusout'])
  document.addEventListener(event, (e) => {
    if (e.target.closest('#flow [data-from],#flow [data-to]')) setFlowFocus();
  });
document.addEventListener('keydown', (e) => {
  if (e.target.matches('.ribbon') && ['Enter', ' '].includes(e.key)) {
    e.preventDefault();
    e.target.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  }
});
document.addEventListener('click', (e) => {
  const node = e.target.closest('button,.ribbon');
  if (!node) return;
  const d = node.dataset;
  if (d.person !== undefined) personEvidence(Number(d.person));
  if (d.distribution || 'matrix' in d) {
    if ('matrix' in d) asTable = !asTable;
    else {
      if (!$('#demo-stage') && flowMode !== d.distribution) unavailablePaper = null;
      flowMode = d.distribution;
      history.replaceState(null, '', '#formal/' + flowMode);
    }
    $('#flow').innerHTML = flowChart();
    if ($('#demo-stage')) resetStoryReplay();
    setFlowFocus();
    $('matrix' in d ? '[data-matrix]' : '[data-distribution="' + flowMode + '"]').focus({
      preventScroll: true,
    });
  }
  if ('to' in d || 'from' in d)
    filterPapers(groups[d.from]?.name || '', d.to || (flowMode === 'claims' ? 'bound' : ''));
  if ('openexport' in d) {
    showExport();
    return;
  }
  if ('onehop' in d) showOneHop();
  if ('stat' in d) {
    if (d.stat === 'claims') claimIndex();
    else filterPapers('', d.stat);
  }
});
