// One selected paper drives the diagram and its evidence. Different papers may
// have different sets of events. The connectors show dependencies, not timings.
let unavailablePaper = null;
let flowPaused = matchMedia('(prefers-reduced-motion: reduce)').matches;
const specimen = () => unavailablePaper || rowFor(activeKey);
const sampleFor = (k) =>
  studies.filter((x) => x.k === k).sort((a, b) => Number(a.extra) - Number(b.extra));

function plate(symbol) {
  const drawing = {
    source: `<path d="M8 38l24 9 24-9M8 45l24 9 24-9M8 31l24 9 24-9-24-9z" fill="var(--board)"/>
  <path d="M27 27l15 5m-21-2 15 5"/><circle cx="17" cy="19" r="13" fill="var(--wash)"/><circle cx="17" cy="16" r="4"/><path d="M10 26c1-7 13-7 14 0"/>`,
    read: `<path d="M5 12q14-4 26 3 13-7 26-3v34q-13-3-26 4-12-7-26-4z" fill="var(--board)"/><path d="M31 15v35M11 20h13m-13 6h12m-12 6h8m19-12h12"/><rect x="37" y="25" width="14" height="6" fill="var(--acid)"/><path d="M50 48l10 10" stroke-width="4"/><circle cx="44" cy="41" r="10" fill="var(--board)"/><circle cx="44" cy="41" r="6" fill="var(--wash)" stroke="none"/><path class="scanning" d="M8 18h20" stroke="var(--scan)" stroke-width="3"/>`,
    excerpt: `<path d="M12 5h27l12 12v38H12z" fill="var(--board)"/><path d="M39 5v12h12M19 15h12M19 23h24M19 40h22M19 46h12"/><rect x="18" y="28" width="26" height="7" fill="var(--acid)"/><circle cx="48" cy="48" r="10" fill="var(--board)"/><path d="M43 48l4 4 6-8" stroke="var(--green)" stroke-width="3"/>`,
    review: `<path d="M32 7l21 8v14c0 14-10 22-21 28C21 51 11 43 11 29V15z" fill="var(--wash)"/><path d="M15 31q16-21 34 0-18 20-34 0z" fill="var(--board)"/><circle cx="32" cy="31" r="5"/><path d="M20 44l24-27" stroke="var(--scan)" stroke-width="4"/>`,
    person: `<path d="M18 35l-5 22 11-6 11 6-6-22" fill="var(--wash)"/><circle cx="24" cy="24" r="16" fill="var(--board)"/><path d="M16 24l6 6 10-12" stroke="var(--green)" stroke-width="3"/><path d="M48 14v34M48 35l9-9"/><g fill="var(--acid)"><circle cx="48" cy="14" r="4"/><circle cx="48" cy="48" r="4"/><circle cx="57" cy="26" r="4"/></g>`,
    output: `<path d="M8 13h37v44H8z" fill="var(--wash)"/><path d="M15 6h29l10 10v34H15z" fill="var(--board)"/><path d="M44 6v10h10M22 17h13M22 24h24M22 42h15"/><g fill="var(--acid)"><rect x="23" y="33" width="4" height="4"/><rect x="32" y="30" width="4" height="7"/><rect x="41" y="27" width="4" height="10"/></g>`,
  };
  return `<svg class="plate" aria-hidden="true" viewBox="0 0 64 64" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linejoin="round" stroke-linecap="round">${drawing[symbol]}</svg>`;
}

function pipeRoutes({ bound, review, honor, more, extra }) {
  // Coordinates match the four columns of .pipe-board. The return paths
  // distinguish an extra page in this PDF from extra papers in the sample.
  const segments = [
    ['M180 130H241', 'ink', true],
    ['M329 112C357 79 400 79 430 112', 'scan', bound],
    ['M430 145C406 175 352 175 329 145', 'return', more],
    ['M521 121C548 121 549 99 579 99', 'check', review],
    ['M521 140C557 140 542 227 579 227', 'check', honor],
    ['M781 99C812 99 801 151 835 151', 'check', review],
    ['M781 227C813 227 803 181 835 181', 'check', honor],
    ['M521 164H835', 'ink', bound && !review && !honor],
    ['M383 181V204', 'ink', bound],
    ['M247 250C208 250 229 291 183 273', 'return', extra],
  ];
  return `<svg class="pipe-wires" aria-hidden="true" viewBox="0 0 1000 330" preserveAspectRatio="none"><defs>${['ink', 'scan', 'return', 'check'].map((c) => `<marker id="tip-${c}" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3 0 6Z" class="wire-${c}"/></marker>`).join('')}</defs>
 ${segments
   .map(([d, c, active], i) =>
     !active && i === 7
       ? ''
       : `<g class="wire-${c} ${active ? 'conduct' : 'idle'}">
 <path d="${d}" marker-end="url(#tip-${c})"/>${active ? `<path class="packet" d="${d}" pathLength="100" style="--lag:${-i * 0.49}s"/>` : ''}</g>`,
   )
   .join('')}</svg>`;
}

function paperActivity(r) {
  const bound = r.binding === 'bound';
  const events = run.events.filter((e) => e.edge_id === r.edge_id);
  const steps = bound ? activitySteps(r, activeKey) : [];
  const check = steps.find((s) => s[0] === 'audit');
  const honor = steps.find((s) => s[0] === 'scholars');
  const more = events.some((e) => e.action === 'read_pages');
  const sample = sampleFor(r.k);
  return { r, bound, events, steps, check, honor, more, sample, review: !!check, extra: r.extra };
}
function pipeNode(start, id, title, summary, illustration, disabled = false) {
  return `<button data-node="${id}" class="station station-${id} ${disabled ? 'skipped' : ''}" aria-pressed="${id === start}">${plate(illustration)}<span><b>${title}</b><small>${esc(summary)}</small></span></button>`;
}
function eventStream() {
  const info = paperActivity(specimen());
  const { r, bound, check, honor, more, sample } = info;
  const count = sample.filter((p) => p.binding === 'bound').length;
  const title =
    (bound && highlights.find((x) => x.code === codeOf(activeKey))?.name) || r.title.split(':')[0];
  const start = bound ? (check ? 'review' : 'excerpt') : 'read';
  const work = stats.works[r.k];
  return `<div class="now-running" role="status" hidden></div>
 <div class="diagram ${flowPaused ? 'paused' : ''}">
 <div class="pipe-toolbar">
 <label class="pipe-pick"><strong>${r.target}</strong><span>/</span><b title="${esc(r.title)}">${esc(title)}</b>${icon('chevron', 15)}
 <select id="feed-paper" aria-label="切换核查论文">${groups
   .map(
     (g, k) =>
       `<optgroup label="${g.name}">${sampleFor(k)
         .map((x) => `<option value="${x.wid}" ${x === r ? 'selected' : ''}>${esc(x.title)}</option>`)
         .join('')}</optgroup>`,
   )
   .join('')}</select></label>
 <div class="pipe-tools"><span>运行记录 · ${r.extra ? '补查' : '初查'}</span><button data-motion>${flowPaused ? '开启动效' : '暂停动效'}</button></div>
 </div>
 <div class="pipe-board">
 ${pipeRoutes(info)}
 <div class="pc sources">
 <h3>选文与抽样</h3>
 <div class="instrument">
 ${pipeNode(start, 'source', '俞凯', run.selection.confirmed_count + ' 篇确认归属', 'source')}
 <div class="source-choices">${groups.map((g, k) => `<button data-flow-seed="${k}" aria-pressed="${r.k === k}">${icon('file', 15)}${g.name}${icon('right', 12)}</button>`).join('')}</div>
 </div></div>
 <div class="pc reading-lane">
 <h3>全文精读与定位</h3>
 <div class="instruments">
 ${pipeNode(start, 'read', '全文精读', bound ? '核对书目' : missing[r.access], 'read')}
 <span class="forward">定位</span><button data-node="reread" class="backtrack ${more ? '' : 'skipped'}" aria-pressed="false">补读</button>
 ${pipeNode(start, 'excerpt', '原文区间', bound ? bodyKeys(r).length + ' 处正文' : '用途未知', 'excerpt', !bound)}
 </div>
 <div class="matrix-panel">
 <div class="paper-pixels" role="group" aria-label="切换施引论文，每格一篇，虚框表示未获全文">${sample.map((x, i) => `<button data-pixel="${x.wid}" class="${x.binding === 'bound' ? 'matched' : 'absent'} ${x.extra ? 'extra' : ''}" aria-label="${esc(x.title)} · ${x.extra ? '补查' : '初查'} · ${x.binding === 'bound' ? '已核实' : '未获全文'}" title="${esc(x.title)}" aria-pressed="${x === r}" style="--i:${i}"><i></i></button>`).join('')}</div>
 <button data-node="sample" aria-pressed="false"><b>核实 ${count}/${sample.length} 篇</b><small>初查 ${work.selected_initial} 篇</small><small>补查 ${work.selected_supplement} 篇</small></button></div>
 </div>
 <div class="pc verification">
 <h3>独立复核与身份核验</h3>
 ${pipeNode(start, 'review', '盲审复核', check?.[2] || '未触发', 'review', !check)}
 ${pipeNode(start, 'person', '作者身份', honor ? '核实荣誉' : '未触发在线核验', 'person', !honor)}
 </div>
 <div class="pc publication">
 <h3>规则发布</h3>
 <div class="instrument">
 <button class="gate ${bound ? '' : 'skipped'}" data-node="rule" aria-pressed="false"><b>DNF</b><small>证据规则</small></button>
 <span class="mini-arrow">↓</span>
 ${pipeNode(start, 'report', '调研报告', bound ? r.claims.length + ' 条判断' : '仅计入覆盖', 'output')}
 </div></div>
 </div>
 <div class="pipe-details" aria-live="polite">${decisionDetail(info, start)}</div>
 <div class="flow-foot"><div class="pipe-legend"><span>检索定位</span><span>补读与补查</span><span>复核与核验</span></div><a href="#agent/${r.wid}${bound ? '/decision/' + codeOf(activeKey) : ''}">完整决策 ${icon('right', 14)}</a></div>
 </div>`;
}

function decisionDetail(info, stage) {
  const { r, bound, events, steps, check, honor, more } = info;
  const claim = bound ? r.claims.find((c) => supports(c).includes(activeKey)) : null;
  const note = bound ? highlights.find((x) => x.code === codeOf(activeKey)) : null;
  const text = note?.why || (claim ? readingText(claim) : '');
  const ref = steps.find((x) => x[0] === 'book')?.[4] || [];
  const detail = (heading, body, links = '', quote = '') =>
    `<div class="decision-text"><b>${heading}</b><p>${esc(body)}</p>${quote ? `<blockquote lang="en">“${quote}”</blockquote>` : ''}</div><div class="decision-links">${links}</div>`;
  const evidence = (keys) => [...new Set(keys)].map(evidenceLink).join('');
  const reasons = btn('为什么补查', 'plan', '', 'quiet');
  const report = runFile('report.html', '阅读报告');
  const linkToEvidence = bound ? evidence([activeKey]) : '';
  const quote = bound ? quoteText(activeKey) : '';
  const loss = bound ? btn('模拟撤证', 'withdraw', codeOf(activeKey), 'quiet') : '';
  if (stage === 'source')
    return detail(
      '学者消歧与选文',
      `核对了 ${run.selection.evaluated_prefix_count} 条候选记录，确认 ${run.selection.confirmed_count} 篇属于俞凯。从三个研究方向各选一篇代表作。`,
      btn('查看筛选依据', 'selectplan', '', 'quiet') +
        link(groups[r.k].seed.pdf_url, r.target + ' 原文'),
    );
  if (stage === 'sample')
    return detail(
      '增补抽样',
      `${r.target} 去重后有 ${stats.works[r.k].deduplicated_pool} 篇候选。初查后仍有值得核实的线索，追加抽取了 ${stats.works[r.k].selected_supplement} 篇。本篇来自${r.extra ? '补查' : '初次抽样'}。`,
      reasons,
    );
  if (!bound)
    return detail(
      '停止核查 · ' + esc(missing[r.access]),
      '缺少可核查的正文，保留在抽样总数内。引用用途未知，不生成采用或评价判断。',
      btn('查看获取记录', 'study', r.wid, 'quiet') + report,
    );
  switch (stage) {
    case 'read':
      return detail(
        '核对引用对象',
        `参考文献与 ${r.target} 匹配。记录中有 ${events.filter((e) => e.action === 'search_paper').length} 次文内检索、${events.filter((e) => e.action === 'read_pages').length} 次扩读。`,
        evidence(ref) + link(groups[r.k].seed.pdf_url, r.target + ' 原文'),
      );
    case 'reread':
      return detail(
        more ? '补读上下文' : '没有额外翻页',
        more
          ? '首次定位后，Agent 继续阅读这篇论文的其他页面，核对引用语境。'
          : '本篇没有额外翻页记录。补读和增补抽样分别记录。',
        linkToEvidence,
      );
    case 'excerpt':
      return detail('定位正文', '点击页码查看原页高亮和版本信息。', evidence(bodyKeys(r)), quote);
    case 'review': {
      if (!check) return detail('本篇未触发独立复核', text, linkToEvidence, quote);
      const k = check[4][0];
      const phrase = check[5];
      const raw = records[k].quote;
      const pos = phrase ? raw.indexOf(phrase) : -1;
      if (pos < 0) return detail(esc(check[2]), check[3], evidence(check[4]), quoteText(k));
      const before = raw.slice(0, pos),
        after = raw.slice(pos + phrase.length);
      const excerpt =
        esc(before.length > 130 ? '…' + before.slice(-125).replace(/^\S*\s/, '') : before) +
        '<mark>' +
        esc(phrase) +
        '</mark>' +
        esc(after.length > 125 ? after.slice(0, 120).replace(/\s\S*$/, '') + '…' : after);
      return detail(esc(check[2]), check[3], evidence(check[4]), excerpt);
    }
    case 'person':
      return detail(
        '作者身份核验',
        honor?.[3] || '本篇没有在线荣誉核验记录。可在学者关系图中查看已核实的署名。',
        evidence(honor?.[4] || []) +
          '<a href="#formal/network">学者关系</a><a href="#lab/ecosystem">开源仓库</a>',
      );
    case 'rule':
      return detail(
        '证据规则 · DNF',
        '至少有一组证据完整、通过核验且版本兼容，这条判断才可发布。点击模拟撤证，查看去掉所选原文后的变化。',
        loss + '<a href="#lab/loss">离线审计</a>',
      );
    case 'report':
      return detail(
        esc([...new Set(r.claims.map((c) => purpose[c.action]))].join('、')),
        text,
        report + linkToEvidence + loss,
      );
  }
}

function switchSample(r, selector) {
  if (!r) return;
  if (r.binding === 'bound') displayExample(paperKey(r));
  else {
    unavailablePaper = r;
    if ($('#stage-pipeline')) $('#stage-pipeline').innerHTML = eventStream();
    else if ($('#flow')) $('#flow').innerHTML = flowChart();
  }
  if (typeof syncPipeDemoPills === 'function') syncPipeDemoPills(r.wid);
  $(selector)?.focus({ preventScroll: true });
}
function selectPipelineDemo(wid, focusNode) {
  const r = studies.find((x) => x.wid === wid);
  if (!r) return;
  if (r.binding === 'bound') {
    unavailablePaper = null;
    activeKey = paperKey(r);
  } else {
    unavailablePaper = r;
  }
  const host = $('#stage-pipeline');
  if (host) {
    host.innerHTML = eventStream();
    if (focusNode) {
      const targetBtn = host.querySelector(`[data-node="${focusNode}"]`);
      if (targetBtn) {
        host.querySelectorAll('[data-node]').forEach((b) => b.setAttribute('aria-pressed', b === targetBtn));
        const det = host.querySelector('.pipe-details');
        if (det) det.innerHTML = decisionDetail(paperActivity(specimen()), focusNode);
      }
    }
  }
  if (typeof syncPipeDemoPills === 'function') syncPipeDemoPills(wid);
}
document.addEventListener('change', (e) => {
  if (e.target.id === 'feed-paper')
    switchSample(
      studies.find((x) => x.wid === e.target.value),
      '#feed-paper',
    );
});
document.addEventListener('click', (e) => {
  const button = e.target.closest('.diagram button');
  if (!button) return;
  const d = button.dataset;
  if ('flowSeed' in d)
    switchSample(portfolios[Number(d.flowSeed)][0], `[data-flow-seed="${d.flowSeed}"]`);
  if (d.pixel)
    switchSample(
      studies.find((x) => x.wid === d.pixel),
      `[data-pixel="${d.pixel}"]`,
    );
  if ('motion' in d) {
    flowPaused = !flowPaused;
    $('.diagram').classList.toggle('paused', flowPaused);
    button.textContent = flowPaused ? '开启动效' : '暂停动效';
  }
  if (d.node) {
    document
      .querySelectorAll('.diagram [data-node]')
      .forEach((b) => b.setAttribute('aria-pressed', b === button));
    $('.pipe-details').innerHTML = decisionDetail(paperActivity(specimen()), d.node);
  }
});
