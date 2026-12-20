// Discovery, sampling and evaluation use distinct denominators.
const discovery = result.exploration;
Object.assign(paths, {
  works: 'M5 3h15v14H5a2 2 0 0 0 0 4h15M3 19V5a2 2 0 0 1 2-2M8 7h8M8 11h5M18 17v4',
  pool: 'M3 4h18l-7 9v6l-4 2v-8z',
});
const workShort = {
  W2515753980: 'Very Deep CNN',
  W2998228050: 'Schema-Guided DST',
  W7131776479: 'Is LLM a Reliable Reviewer?',
};
const workIdMap = new Map([...discovery.confirmed, ...discovery.held].map((x) => [x.work_id, x]));
const workNames = (id) =>
  groups.find((g) => g.seed.id === id)?.name || workShort[id] || workIdMap.get(id).title;
const workYear = +run.scope.citation_cutoff_date.slice(0, 4);
const rate = (w) => w.cited_by_count / Math.max(1, workYear - w.year + 1);
const journal = { q: '', sort: 'count', dir: '', stage: '', seed: '', search: '' };
function scopeHead(title, sub) {
  return `<div class="desk-head"><h1>${title}</h1><p>${sub}</p></div>`;
}
function workDetail(id) {
  const w = workIdMap.get(id),
    g = groups.findIndex((g) => g.seed.id === id);
  const status =
    w.audit_status !== 'confirmed'
      ? '作者归属存疑，未进入排序。'
      : !w.rank
        ? '作者归属已确认，未归入预设的三个方向。'
        : g >= 0
          ? '本方向被引量排名第一，已完成正式抽样调查。'
          : `本方向被引量排名第 ${w.rank}，每个方向仅选第一篇。本作未开展施引正文调查。`;
  modal(
    '选文依据',
    `<div class="meta">${esc(w.assigned_direction_name || '未分类')} · ${w.year} · 被引 ${w.cited_by_count} 次</div><h3>${esc(w.title)}</h3>
 <p>${esc(w.authors.join('、'))}</p><p>俞凯署名 ${w.position || '待核'} / ${w.authors.length}。</p>
 <h4>筛选结果</h4><p>${status}</p>
 <details class="coords"><summary>原始判定记录</summary><p>${esc(w.audit_basis)}</p><p>${esc(w.direction_rationale || '')}</p></details>
 <div class="links">${g >= 0 ? `${link(groups[g].seed.pdf_url, groups[g].name + ' 原论文', 'primary')}<a href="#formal/${id}">查看 ${portfolios[g].length} 篇正文实例</a>` : ''}${link('https://openalex.org/' + id, 'OpenAlex 记录')}</div>`,
  );
}
function methodComparison() {
  const { actual, baseline } = discovery;
  const row = (
    m,
    title,
  ) => `<div class="policy-line"><b>${title}</b><div>${m.ids.map((id) => `<button data-work-id="${id}" class="${actual.ids.includes(id) && baseline.ids.includes(id) ? '' : 'changed'}">${esc(workNames(id))} <small>${workIdMap.get(id).cited_by_count}</small></button>`).join('')}</div>
 <strong>${m.citations.toLocaleString('en-US')} 次</strong><span>${m.directions} / ${discovery.directions.length} 个方向</span></div>`;
  return `<details class="card research-panel"><summary>选文依据与被引量排序对照</summary>
 ${row(actual, '按方向各选一篇')}${row(baseline, '按被引量取前三')}
 <p>选择 LGESQL 后，研究范围增加了自然语言理解与评测，被引量合计少 ${baseline.citations - actual.citations} 次（${((1 - actual.citations / baseline.citations) * 100).toFixed(1)}%）。Very Deep CNN 只有选文资料，尚无法比较两者的实际使用情况。</p></details>`;
}
const optionList = (obj, value) =>
  Object.entries(obj)
    .map(([k, v]) => `<option value="${esc(k)}" ${value === k ? 'selected' : ''}>${esc(v)}</option>`)
    .join('');
function impactOverview() {
  const metrics = [
    ['bound', '核实正文', (r) => r.binding === 'bound'],
    ['used', '实质使用', (r) => r.used],
    ['tier12', '一、二档正向', (r) => r.tier12],
    ['notable', 'Fellow 署名', (r) => r.notable],
  ];
  const rows = groups.map(({ seed, name }, i) => {
    const papers = studies.filter((r) => r.k === i);
    const values = metrics.map(([kind, label, match]) => {
      const n = papers.filter(match).length;
      const value = kind === 'bound' ? n + ' / ' + papers.length : String(n);
      return `<div><small>${label}</small>${n ? `<a aria-label="${name} ${label} ${n} 篇" href="#formal/${seed.id}/${kind}">${value}</a>` : '<span>0</span>'}</div>`;
    });
    return `<div class="impact-row"><div>${link(seed.pdf_url, name, 'original-link')}<small>${groups[i].direction}</small></div>${values.join('')}</div>`;
  });
  return `<section class="card research-panel impact"><div class="pair"><h2>代表作引用概览</h2><a href="#formal/network">学者关系图 ${icon('right', 14)}</a></div>
 <div class="impact-row impact-labels"><div>代表作原文</div>${metrics.map((m) => '<div>' + m[1] + '</div>').join('')}</div>
 ${rows.join('')}<small>按施引论文去重（metrics_v2_unified_tier12）：实质使用/复用 ${stats.used_works} 篇，一、二档正向并集 ${stats.tier12_works} 篇（其中严格独立 ${stats.strict_tier12} 篇）。</small></section>`;
}

function worksPage() {
  const { selection: s } = run;
  $('#main').innerHTML =
    scopeHead(
      '代表作探索',
      `索引 ${s.index_total} 条　·　审查前 ${s.evaluated_prefix_count} 条　·　确认归属 ${s.confirmed_count} 篇`,
    ) +
    impactOverview() +
    methodComparison() +
    `<section class="card catalog"><div class="catalog-controls"><h2>学者作品 <small id="found" aria-live="polite"></small></h2>
 <input data-scope="q" type="search" aria-label="搜索作品" value="${esc(journal.q)}" placeholder="搜索题名或作者">
 <select data-scope="dir" aria-label="研究方向">${optionList({ '': '全部方向', ...Object.fromEntries(discovery.directions.map((d) => [d, d])), 其他: '未分类' }, journal.dir)}</select>
 <select data-scope="sort" aria-label="作品排序">${optionList({ count: '被引量优先', annual: '年均被引量优先', author: '署名靠前优先', recent: '新发表优先', pair: '各方向前两篇' }, journal.sort)}</select></div>
 <p id="rank-note"></p><div id="rank-list"></div></section>
 <details class="card research-panel"><summary>另有 ${discovery.held.length} 篇作者归属待核</summary>${discovery.held.map((w) => btn(esc(w.title), 'work-id', w.work_id, 'yearItem')).join('')}</details>`;
  scopeRows();
}
function filteredWorks() {
  const sorter =
    { annual: rate, author: (w) => -(w.position || 999), recent: (w) => w.year, pair: (w) => -w.rank }[
      journal.sort
    ] || ((w) => w.cited_by_count);
  return discovery.confirmed
    .filter(
      (w) =>
        (!journal.dir || (w.assigned_direction_name || '其他') === journal.dir) &&
        (journal.sort !== 'pair' || w.rank <= 2) &&
        [w.title, ...w.authors].join(' ').toLowerCase().includes(journal.q.trim().toLowerCase()),
    )
    .sort(
      (a, b) =>
        sorter(b) - sorter(a) ||
        b.cited_by_count - a.cited_by_count ||
        a.work_id.localeCompare(b.work_id),
    );
}
// Only join within the same target work. A shared snippet is not a formal claim.
const supplementMap = new Map(papers.filter((p) => p.snippets.length).map((p) => [p.k + '-' + p.id, p]));
const previewFor = (r) => (r.stage === 'reserve' ? supplementMap.get(r.k + '-' + r.wid) : null);
const withSnippets = discovery.pool.filter(previewFor);
const snippetCount = withSnippets.reduce((n, r) => n + previewFor(r).snippets.length, 0);
const stageName = { initial: '首轮', extra: '补查', reserve: '未抽取' };
const sourceNames = {
  no_link: '无链接',
  trusted_pdf_url: '有 PDF 线索',
  unsupported_or_paywalled_url: '来源受限',
  doi_mappable_open_url: '有 DOI 线索',
};
const groupNames = {
  honor_lead: '学者线索',
  contribution_lead: '技术线索',
  remainder_random: '随机层',
  supplement: '补查',
};
function samplingPanel() {
  const { profile, expanded } = discovery;
  const totalAdded = profile.reduce((n, x) => n + x.added, 0);
  const totalExtraBound = profile.reduce((n, x) => n + x.extra_bound, 0);
  const litDesc = Object.entries(stats.literature_types || {})
    .map(([k, n]) => `${litTypeLabels[k] || k} ${n} 篇`)
    .join('、');
  return `<section class="card research-panel"><h2>每篇代表作初选 12 篇，最多补查 3 篇</h2>
 <p>每组检索上限为 100 篇。排除盲测材料、去重后形成候选池。点击代表作可筛选下方列表。${litDesc ? `正式样本类型分布：${litDesc}。` : ''}</p>
 <div class="pool-summary">${profile.map((x, i) => `<button data-pool-target="${i}">${label(i)}<span>${x.pool} 篇候选　·　抽取 ${x.total} 篇</span><b>${x.bound} / ${x.total} 篇核实</b><i><em class="c${i}" style="width:${(100 * x.bound) / x.total}%"></em></i></button>`).join('')}</div>
 <details><summary>抽样依据与补查结果</summary>
 ${table(
   ['代表作', '召回', '候选', '学者线索', '技术线索', '随机', '补查', '补查后核实的新增论文'],
   profile.map((x, i) => [
     groups[i].name,
     x.raw,
     x.pool,
     x.initial.honor_lead,
     x.initial.contribution_lead,
     x.initial.remainder_random,
     x.added,
     x.extra_bound,
   ]),
 )}
 <p>LGESQL 仅有 2 条学者线索，空余名额转入随机层。三组初查后均有尚未核实的线索，规则结合剩余预算共补查 ${totalAdded} 篇，其中 ${totalExtraBound} 篇成功取得全文并绑定引用（F5-TTS ${profile[0].extra_bound} 篇、HIS ${profile[1].extra_bound} 篇、LGESQL ${profile[2].extra_bound} 篇）。获取失败的论文仍计入分母。</p></details>
 <details><summary>备选抽样方案</summary><p>每组首轮 ${expanded.initial_pairs_per_work} 篇（学者线索 6、技术线索 7、随机 7），另可补查 0–${expanded.max_supplement_pairs_per_work} 篇。三组最多 75 篇，重新抽取可能改变入选名单。配置已单独保存，本页只统计原始运行。</p></details></section>`;
}
function poolPage() {
  $('#main').innerHTML =
    scopeHead(
      '抽样与候选池',
      `${discovery.pool.length} 篇候选　·　${studies.length} 篇已抽取　·　${discovery.pool.length - studies.length} 篇未抽取`,
    ) +
    samplingPanel() +
    `<section class="card catalog">
 <div class="catalog-controls"><h2>施引候选 <small id="found" aria-live="polite"></small></h2>
 <input data-scope="search" type="search" aria-label="搜索候选题名" value="${esc(journal.search)}" placeholder="搜索题名或编号">
 <select data-scope="seed" aria-label="被引代表作">${optionList({ '': '全部代表作', ...Object.fromEntries(groups.map((g, i) => [i, g.name])) }, journal.seed)}</select>
 <select data-scope="stage" aria-label="抽样状态">${optionList({ '': '全部状态', ...stageName, preview: '未抽取 · 有原文' }, journal.stage)}</select></div>
 <div class="more-text"><p id="rank-note">未抽取的论文中，补充文库另有 ${withSnippets.length} 篇可查看 ${snippetCount} 段原文。仅核对书目与片段，未进行正式用途判定。</p><button class="outline" data-preview-list>查看补充原文 ${icon('right', 15)}</button></div><div id="rank-list"></div></section>`;
  scopeRows();
}
function filteredPool() {
  return discovery.pool.filter(
    (r) =>
      (!journal.seed || r.k === +journal.seed) &&
      (!journal.stage || journal.stage === r.stage || (journal.stage === 'preview' && previewFor(r))) &&
      (r.title + ' ' + r.wid).toLowerCase().includes(journal.search.trim().toLowerCase()),
  );
}
function scopeRows() {
  const works = tab === 'works',
    list = works ? filteredWorks() : filteredPool();
  $('#found').textContent = list.length + ' 篇';
  if (works)
    $('#rank-note').textContent =
      {
        annual: '年均被引量 = 快照被引数 ÷（截止年份 − 发表年份 + 1）。近年作品的数值易波动。',
        author: '按俞凯在作者名单中的位置升序排列。',
        pair: '按各方向被引量取前两篇，新增三篇只作选文对照，尚未开展正文调查。',
        recent: '按发表年份降序排列，同年按被引量排序。',
      }[journal.sort] || '按 OpenAlex 快照被引量排序，版本不累加。点击题名可查看入选及落选原因。';
  const heading = works
    ? ['作品与年份', '研究方向', '俞凯署名', '被引量', '调查状态']
    : ['施引论文与年份', '被引作品', '抽样状态', '被引量', '材料状态'];
  const max = Math.max(1, ...list.map((r) => r.cited_by_count));
  $('#rank-list').innerHTML =
    `<div class="scope-row headings">${heading.map((x) => `<span>${x}</span>`).join('')}</div>` +
    (list
      .map((r) => {
        const studied = works ? null : studies.find((v) => v.wid === r.wid);
        const extra = works ? null : previewFor(r);
        const title = works
          ? btn(esc(r.title), 'work-id', r.work_id, 'scope-title')
          : studied
            ? btn(esc(r.title), 'study', r.wid, 'scope-title')
            : extra
              ? btn(esc(r.title), 'paper', extra.i, 'scope-title')
              : link('https://openalex.org/' + r.wid, esc(r.title), 'scope-title');
        const status = works
          ? discovery.actual.ids.includes(r.work_id)
            ? '已调查'
            : '仅选文资料'
          : studied
            ? studied.binding === 'bound'
              ? '已核实'
              : missing[studied.access]
            : extra
              ? extra.snippets.length + ' 段原文'
              : sourceNames[r.availability] || '未核查';
        return `<div class="scope-row"><div>${title}<small>${r.year}　${works ? (journal.sort === 'annual' ? rate(r).toFixed(1) + ' 次/年' : r.rank ? '方向内第 ' + r.rank + ' 名' : '未分配方向') : groupNames[r.sample_group]}</small></div>
  <span>${works ? esc(r.assigned_direction_name || '未分类') : label(r.k)}</span>
  <span>${works ? `${r.position || '—'} / ${r.authors.length}` : stageName[r.stage]}</span>
  <span class="volume">${r.cited_by_count} 次<i style="width:${(100 * r.cited_by_count) / max}%"></i></span>
  ${extra ? btn(status, 'paper', extra.i, 'quiet') : `<span class="${status.startsWith('已') ? 'inked' : ''}">${status}</span>`}</div>`;
      })
      .join('') || '<p class="empty">没有匹配的论文。</p>');
}
document.addEventListener('input', (e) => {
  const key = e.target.dataset.scope;
  if (key) {
    journal[key] = e.target.value;
    scopeRows();
  }
});
document.addEventListener('click', (e) => {
  const d = e.target.closest('button')?.dataset;
  if (d && 'previewList' in d) {
    journal.seed = '';
    journal.stage = 'preview';
    journal.search = '';
    poolPage();
    $('[data-scope="stage"]').focus({ preventScroll: true });
    $('.catalog').scrollIntoView({ block: 'start' });
  }
  if (d?.workId) workDetail(d.workId);
  if (d?.poolTarget !== undefined) {
    journal.seed = d.poolTarget;
    journal.stage = '';
    journal.search = '';
    poolPage();
    $('[data-scope="seed"]').focus();
  }
});
function exportScope() {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(
    new Blob(
      [
        JSON.stringify(
          {
            snapshot: stats.snapshot,
            records:
              tab === 'works'
                ? filteredWorks()
                : filteredPool().map((r) => ({
                    ...r,
                    shared_snippets: previewFor(r)?.snippets.length || 0,
                  })),
          },
          null,
          2,
        ),
      ],
      { type: 'application/json' },
    ),
  );
  a.download = 'CiteAtlas-' + tab + '.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
