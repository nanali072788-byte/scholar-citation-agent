const storyState = {
  sensitivity: 'all',
  cohort: 'all',
  browse: false,
  kind: '',
  target: '',
  search: '',
  selectedWid: cap.wid,
  claimIdx: 0,
  evCode: null,
  detailTab: 'verify',
  retractCode: null,
  ecoFilter: 'all',
  replayIdx: -1,
  replayTimer: null,
  replaySteps: [],
};

const demoCases = [
  ['E113', '改造了哪部分方法？', 'CapSpeech 用 F5-TTS 搭建语音合成模型，并改用交叉注意力控制风格。'],
  ['E043', '为什么选它做基础模型？', 'STAR 选用 LGESQL 作为基础模型，并明确说明选择它是因为表现优异。'],
  ['E020', '提到 SOTA 就是赞扬吗？', 'S2SQL 在比较准确率。这里的 SOTA 描述榜单地位，复核后记为中性对比。'],
].map(([code, question, answer]) => ({
  code, question, answer, row: rowFor(keysByCode.get(code)),
  name: highlights.find(h => h.code === code).name,
}));

const SENS_META = [
  ['all', '全部'],
  ['non_self', '排除自引'],
  ['no_overlap', '无作者重合'],
  ['strict', '严格独立'],
];
const WORK_ORDER = ['F5-TTS', 'LGESQL', 'HIS'];
function matchesSensitivity(r, sens = storyState.sensitivity) {
  if (!r.tier12) return false;
  if (sens === 'non_self') return r.overlap !== 'self_citation';
  if (sens === 'no_overlap') return r.overlap === 'no_overlap_found';
  if (sens === 'strict')
    return r.overlap === 'no_overlap_found' && r.chronology === 'strict_post_publication';
  return true;
}

function storyFilteredRows() {
  const q = storyState.search.trim().toLowerCase();
  return studies.filter((r) => {
    if (storyState.cohort === 'tier12' && !matchesSensitivity(r)) return false;
    if (storyState.cohort === 'bound' && r.binding !== 'bound') return false;
    if (storyState.cohort === 'unavailable' && r.access === 'ok') return false;
    if (storyState.target && r.target !== storyState.target) return false;
    if (storyState.kind && !matchesPaperKind(r, storyState.kind)) return false;
    if (!q) return true;
    return [
      r.title,
      r.wid,
      r.target,
      ...r.authors,
      ...r.claims.map((c) => c.text),
      ...idsOf(r).flatMap((k) => [records[k].display_id, records[k].quote]),
    ]
      .join(' ')
      .toLowerCase()
      .includes(q);
  });
}

function renderHero() {
  return `<section id="demo-hero">
    <div class="ca-eyebrow">离线案例演示</div>
    <h1>哪些论文真正用到了<span>俞凯的研究？</span></h1>
    <p>从代表作出发，跟随 Agent 阅读引用论文，在原文中核对每一项判断。</p>
    <div class="ca-query">
      ${icon('search', 21)}<input readonly aria-label="离线演示学者" value="俞凯（Kai Yu） · 上海交通大学">
      <button class="primary" data-replay-start>启动案例回放 ${icon('arrow',18)}</button>
    </div>
    <small>${groups.length} 篇代表作　·　${studies.length} 篇引用论文　·　截至 ${esc(run.scope.citation_cutoff_date.replaceAll('-', '.'))}</small>
  </section>`;
}

function goStory(id) {
  document.getElementById(id)?.scrollIntoView({
    block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
  });
}

// The same selection drives the diagram, excerpt, PDF and withdrawal simulation.
function selectStoryPaper(row, key = null) {
  key ||= row.claims.length ? paperKey(row) : null;
  Object.assign(storyState, {
    selectedWid: row.wid,
    claimIdx: Math.max(0, row.claims.findIndex(c => supports(c).includes(key))),
    evCode: key ? codeOf(key) : null,
    retractCode: null,
    detailTab: 'verify',
  });
}

function clearStoryFilter() {
  Object.assign(storyState, { search: '', cohort: 'all', sensitivity: 'all', kind: '', target: '' });
}

function syncStoryFilter(target, kind) {
  clearStoryFilter();
  const positive = kind === 'tier12' || kind === 'strictUse';
  const cohort = positive ? 'tier12' : kind === 'bound' ? 'bound' : kind === 'unknown' ? 'unavailable' : 'all';
  Object.assign(storyState, {
    target, cohort, browse: true, kind: cohort === 'all' ? kind : '',
    sensitivity: kind === 'strictUse' ? 'strict' : 'all',
  });
  const row = storyFilteredRows()[0];
  if (row) selectStoryPaper(row, paperKey(row, row.claims.find(c => c.action === kind)));
  renderAuditDynamic();
  goStory('demo-audit');
}

function syncStoryDiagram() {
  const row = studies.find(r => r.wid === storyState.selectedWid);
  unavailablePaper = row.binding === 'bound' ? null : row;
  if (!unavailablePaper) activeKey = keysByCode.get(storyState.evCode) || paperKey(row);
}

function chooseDemoPaper(row, key) {
  clearStoryFilter();
  storyState.browse = false;
  selectStoryPaper(row, key);
  renderAuditDynamic();
}

function stopReplayTimer() {
  clearInterval(storyState.replayTimer);
  storyState.replayTimer = null;
}

function replayControls() {
  const { replayIdx, replaySteps, replayTimer } = storyState;
  const playing = replayTimer !== null;
  const done = replayIdx === replaySteps.length - 1 && replayIdx >= 0;
  const label = playing ? '暂停回放' : done ? '重新回放' : replayIdx < 0 ? '回放此篇' : '继续回放';
  const controls = $('#ca-playback');
  if (!controls) return;
  controls.hidden = flowMode !== 'stream';
  controls.querySelector('[data-play]').textContent = label;
  controls.querySelector('[role=status]').textContent = replayIdx < 0
    ? '每格代表一篇论文，点击可切换'
    : `${replayIdx + 1} / ${replaySteps.length}　${replaySteps[replayIdx][1]}${done ? ' · 回放完成' : ''}`;
  controls.querySelector('[data-verify]').textContent = unavailablePaper ? '查看获取记录 ↓' : '核对原文 ↓';
  const diagram = $('#flow .diagram');
  diagram?.classList.toggle('replaying', playing);
  diagram?.classList.toggle('replay-hold', !playing && !done && replayIdx >= 0);
}

function resetStoryReplay() {
  stopReplayTimer();
  storyState.replayIdx = -1;
  storyState.replaySteps = [];
  replayControls();
}

function replayFrame() {
  const { replayIdx, replaySteps } = storyState;
  if (!$('#flow .diagram') || flowMode !== 'stream') return stopReplayTimer();
  focusPipelineNode(replaySteps[replayIdx][0]);
  if (replayIdx === replaySteps.length - 1) stopReplayTimer();
  replayControls();
}

function playStory(restart = false) {
  const s = storyState;
  if (!restart && s.replayTimer !== null) {
    stopReplayTimer();
    replayControls();
    return;
  }
  stopReplayTimer();
  if (flowMode !== 'stream') {
    flowMode = 'stream';
    history.replaceState(null, '', '#formal/stream');
    $('#flow').innerHTML = flowChart();
  }
  if (restart || s.replayIdx < 0 || s.replayIdx === s.replaySteps.length - 1) {
    const info = paperActivity(specimen());
    s.replaySteps = [['source', '选取代表作'], ['sample', '抽取引用论文'],
      ['read', info.bound ? '核对参考文献' : '未获得全文']];
    if (info.bound) {
      if (info.more) s.replaySteps.push(['reread', '补读上下文']);
      s.replaySteps.push(['excerpt', '定位原句']);
      if (info.check) s.replaySteps.push(['review', '复核评价']);
      if (info.honor) s.replaySteps.push(['person', '核验学者署名']);
      s.replaySteps.push(['rule', '核验证据'], ['report', '汇总判断']);
    }
    s.replayIdx = 0;
  }
  s.replayTimer = setInterval(() => {
    s.replayIdx++;
    replayFrame();
  }, 2450);
  replayFrame();
}

function withdrawalPanel(row, key) {
  const honor = row.people.filter(p => isEligible(row, p))
    .flatMap(p => p.evidence_ids).find(k => records[k].kind === 'honor');
  const removed = records[keysByCode.get(storyState.retractCode)];
  const loss = removed?.loss;
  const toggle = (k, label) => `<button class="ca-retract-btn" data-md-retract="${codeOf(k)}"
      aria-pressed="${removed === records[k]}">${removed === records[k] ? '恢复' : '模拟移除'}${label}</button>`;
  return `<div class="ca-withdraw">
    <div class="links">${toggle(key, '这段原文')}${honor ? toggle(honor, '荣誉依据') : ''}</div>
    <div role="status">${!loss ? '' : `<div class="ca-retract-box">
      <strong>模拟结果 · 原始记录不变</strong>
      <p>撤回 ${loss.withdrawn_claim_ids.length} 条判断、${loss.withdrawn_attribution_ids.length} 条署名归因和 ${loss.withdrawn_report_item_ids.length} 条报告内容。</p>
      ${loss.withdrawn_report_item_ids.length ? `<details><summary>查看受影响的报告内容</summary>
      <ul>${loss.withdrawn_report_item_ids.map(id => `<li>${esc(result.items[id])}</li>`).join('')}</ul></details>` : ''}
    </div>`}</div>
  </div>`;
}

function renderDetailPane(row) {
  if (!row) return '<p class="ca-empty">没有匹配的论文，请调整筛选条件。</p>';
  if (!row.claims.length) {
    return `<div class="ca-empty"><h3>${esc(row.title)}</h3>
      <p>${esc(missing[row.access] || '未获全文')} · 保留在正式样本中，引用用途未知。</p>
      ${accessNote(row)} ${link('https://openalex.org/' + row.wid, '书目记录')}</div>`;
  }
  const claim = row.claims[storyState.claimIdx];
  const keys = supports(claim).filter(k => records[k].kind === 'body');
  const key = keys.find(k => codeOf(k) === storyState.evCode) || paperKey(row, claim);
  const rec = records[key], code = codeOf(key);
  storyState.evCode = code;
  const featured = demoCases.find(c => c.code === code);
  const note = featured?.answer || highlights.find(h => h.code === code)?.why;
  const people = row.people.filter(p => isEligible(row, p));
  const removed = records[keysByCode.get(storyState.retractCode)];
  const withdrawn = removed?.loss?.withdrawn_claim_ids.includes(claim.claim_id);
  const positive = ['adopt', 'extend', 'reuse_resource'].includes(claim.action) || claim.sentiment === 'positive';
  const tag = purpose[claim.action] + (claim.sentiment === 'positive' ? ' · 正面评价' :
    claim.sentiment === 'negative' ? ' · 负面评价' : claim.review.some(v => v.gate_action === 'l4_evaluation_gate_downgrade') ? ' · 复核后为中性' : '');
  const steps = storyState.detailTab === 'steps';
  const v = rec.view;
  return `<article class="ca-proof ${removed === rec ? 'is-removed' : ''}">
    <div class="ca-proof-head">
      <div><small>${esc(row.target)}　/　${row.year}</small><h3>${esc(featured ? featured.name + ' · ' + featured.question : row.title)}</h3></div>
      <button class="quiet" data-md-tab="${steps ? 'verify' : 'steps'}">${steps ? '返回原文' : '查看核查步骤'} ${icon('right', 14)}</button>
    </div>
    ${row.claims.length > 1 ? `<div class="ca-claim-chips" role="group" aria-label="切换本篇判断">
      ${row.claims.map((c,i) => `<button data-md-claim="${i}" aria-pressed="${i === storyState.claimIdx}">${i+1} · ${purpose[c.action]}</button>`).join('')}</div>` : ''}
    ${steps ? `<div class="ca-steps">${activitySteps(row,key).map((st,i) =>
      `<div class="ca-step"><span class="ca-step-num">${i+1}</span><div><b>${esc(st[1])} · ${esc(st[2])}</b><p>${esc(st[3])}</p></div></div>`).join('')}
      <a href="#agent/${row.wid}">打开完整核查轨迹 →</a></div>` : `
    <div class="ca-split-verify">
      <div class="ca-quote-col">
        <div><span class="ca-tag-pos ${positive ? '' : 'is-neutral'}">${esc(tag)}</span></div>
        <p class="ca-verdict ${withdrawn ? 'withdrawn' : ''}">${esc(note || readingText(claim))}</p>
        ${keys.length > 1 ? `<div class="ca-ev-chips">${keys.map((k,i) =>
          `<button data-md-ev="${codeOf(k)}" aria-pressed="${k === key}">原文 ${i+1} · 第 ${records[k].page} 页</button>`).join('')}</div>` : ''}
        <blockquote class="ca-quote-box" lang="en">${quoteText(key)}</blockquote>
        ${withdrawalPanel(row,key)}
        <details class="ca-extra">
          <summary>完整判断与作者信息</summary>
          <strong>${esc(row.title)}</strong>
          ${note ? `<p>${esc(readingText(claim))}</p>` : ''}
          <p>${row.chronology === 'strict_post_publication' ? '正式发表后' : '仅确认晚于预印本'} · ${overlap[row.overlap] || '作者关系待确认'}</p>
          ${people.map(p => `<p>${esc(p.person_name)}（${esc(p.honor)}，${esc(p.awarded_at)}）
            ${p.evidence_ids.filter(k => ['byline','honor'].includes(records[k].kind)).map(k =>
              `<a href="#reader/${codeOf(k)}">${types[records[k].kind]}</a>`).join(' · ')}</p>`).join('')}
          ${people.length ? '共同署名不能代表学者个人的评价。' : ''}
        </details>
        <div class="ca-quote-foot"><a href="#reader/${code}">在阅读器中查看 →</a>${link(sourceURL(rec), '在线原文')}</div>
      </div>
      <div class="ca-pdf-col">
        ${v ? pagePreview(v, 'eager', true) : `<p>当前离线文件未附原页图片。${link(sourceURL(rec), '打开原文')}</p>`}
        <div class="ca-fp"><details><summary>${v?.verified ? '✓ 原页文字已逐字核验' : '查看原文定位信息'}</summary>
          <div class="ca-fp-box">第 ${rec.page} 页 · ${esc(rec.version_id || '来源记录')}${rec.content_sha256 ? ' · 文件指纹 ' + esc(rec.content_sha256) : ''}</div>
        </details></div>
      </div>
    </div>`}
  </article>`;
}

function renderMasterList(rows) {
  const posCount = stats.tier12_works;
  const boundCount = studies.filter((r) => r.binding === 'bound').length;
  const unavailCount = studies.filter((r) => r.access !== 'ok').length;

  const grouped = WORK_ORDER.map((workName) => {
    const items = rows.filter((r) => r.target === workName);
    if (!items.length) return '';
    const wIdx = groups.findIndex((g) => g.name === workName);
    return `<div>
      <div class="ca-group-head c${wIdx}"><span class="w-tag"><i class="w-dot"></i>${workName}</span><span class="mono">${items.length}</span></div>
      ${items
        .map((r) => {
          const primaryWord =
            r.access !== 'ok'
              ? missing[r.access]
              : purpose[
                  (r.claims.find((c) => ['extend', 'adopt', 'reuse_resource'].includes(c.action)) ||
                    r.claims.find((c) => c.sentiment === 'positive') ||
                    r.claims[0])?.action
                ] || '引用';
          const hasFellow = r.people.some((p) => isEligible(r, p));
          return `<button class="ca-item" data-md-select="${esc(r.wid)}" aria-current="${r.wid === storyState.selectedWid}" title="${esc(r.title)}">
            <span class="ca-item-title">${esc(r.title.split(':')[0])}</span>
            <span class="ca-item-meta">
              <span class="mono">${r.year}</span>
              <span>${esc(primaryWord)}</span>
              ${hasFellow ? '<i class="ca-fellow-dot" title="含著名学者共同署名"></i>' : ''}
            </span>
          </button>`;
        })
        .join('')}
    </div>`;
  }).join('');

  return `<div class="ca-master">
    <div class="ca-master-head">
      <div class="ca-cohort-tabs" role="group" aria-label="论文筛选">
        <button data-md-cohort="all" aria-pressed="${storyState.cohort === 'all'}">全部 (${studies.length})</button>
        <button data-md-cohort="tier12" aria-pressed="${storyState.cohort === 'tier12'}">实质正向 (${posCount})</button>
        <button data-md-cohort="bound" aria-pressed="${storyState.cohort === 'bound'}">已核实 (${boundCount})</button>
        <button data-md-cohort="unavailable" aria-pressed="${storyState.cohort === 'unavailable'}">未获全文 (${unavailCount})</button>
      </div>
      <input class="ca-search" id="ca-search-input" type="search" value="${esc(storyState.search)}" placeholder="搜索标题、作者或编号…" aria-label="筛选施引论文">
    </div>
    <div class="ca-list">${grouped || '<p style="padding:16px 14px;font-size:13px;color:var(--muted)">无匹配文献。</p>'}</div>
  </div>`;
}

function renderAuditInner() {
  const s = storyState;
  const rows = storyFilteredRows();
  let selected = rows.find(r => r.wid === s.selectedWid);
  if (!selected && rows.length) {
    selected = rows[0];
    selectStoryPaper(selected, paperKey(selected, selected.claims.find(c => c.action === s.kind)));
  }
  const filterLabel = {
    ...flowLabels.claims, ...flowLabels.papers, ...missing, used: '采用或复用', positive: '明确正面评价',
    bound: '已核实全文', strictUse: '严格独立正向', notable: '学者共同署名', extra: '补查',
    notedUse: '学者共同署名的实质正向引用', downgraded: '复核后调整评价',
  }[s.kind];
  return `<div class="ca-cases">
    <div class="ca-seg" role="group" aria-label="精选案例">
      ${demoCases.map(c => `<button data-case-code="${c.code}" aria-pressed="${!s.browse && s.selectedWid === c.row.wid}">${c.name}</button>`).join('')}
    </div>
    <button class="quiet" data-browse>${s.browse ? '收起论文列表' : '浏览全部 ' + studies.length + ' 篇论文'} ${icon('chevron',14)}</button>
  </div>
  ${s.browse && (s.kind || s.target) ? `<div class="ca-filter">${[s.target,filterLabel].filter(Boolean).map(esc).join(' · ')}　${rows.length} 篇
    <button class="quiet" data-clear-filter>清除筛选 ×</button></div>` : ''}
  ${s.browse && s.cohort === 'tier12' ? `<div class="ca-sens-bar">
    <div class="ca-sens-tabs" role="group" aria-label="正向引用的筛选范围">
      ${SENS_META.map(([key,name]) => `<button data-sens="${key}" aria-pressed="${s.sensitivity === key}">${name}<span class="mono">${studies.filter(r => matchesSensitivity(r,key)).length}</span></button>`).join('')}
    </div><small>严格独立指正式发表后引用，且未发现作者重合。</small>
  </div>` : ''}
  <div class="ca-audit-card ${s.browse ? 'browsing' : ''}">
    ${s.browse ? renderMasterList(rows) : ''}
    ${renderDetailPane(selected)}
  </div>`;
}

function renderAuditSection() {
  return `<section id="demo-audit">
    <div class="ca-sec-head">
      <div class="ca-eyebrow">02　原文核验</div>
      <h2 tabindex="-1">从哪句话能看出作者用了这项研究？</h2>
      <p>对照高亮原文，试着移除一段证据，看看哪些判断还能成立。</p>
    </div>
    <div id="ca-audit-dynamic">${renderAuditInner()}</div>
  </section>`;
}

function renderAuditDynamic() {
  const box = $('#ca-audit-dynamic');
  if (!box) return;
  const focused = document.activeElement?.id === 'ca-search-input';
  const pos = focused ? document.activeElement.selectionStart : null;
  const scroll = box.querySelector('.ca-list')?.scrollTop || 0;
  const oldRow = specimen();
  const oldKey = activeKey;
  box.innerHTML = renderAuditInner();
  syncStoryDiagram();
  if (oldRow !== specimen() || oldKey !== activeKey) {
    if (flowMode === 'stream') $('#flow').innerHTML = flowChart();
    resetStoryReplay();
  }
  const list = box.querySelector('.ca-list');
  if (list && !focused) {
    list.scrollTop = scroll;
    const item = list.querySelector('[aria-current=true]');
    if (item) {
      const delta = item.getBoundingClientRect().top - list.getBoundingClientRect().top;
      if (delta < 0 || delta + item.offsetHeight > list.clientHeight) list.scrollTop += delta;
    }
  }
  if (focused && $('#ca-search-input')) {
    const inp = $('#ca-search-input');
    inp.focus({ preventScroll: true });
    if (pos != null) inp.setSelectionRange(pos, pos);
  }
}

/* ---------- Screen 3: Open-Source Ecosystem & Independent Exploration ---------- */
function renderEcoCards() {
  const repos = result.repos || [];
  const list = repos.filter((r) => {
    if (storyState.ecoFilter === 'official') return r.category_zh.includes('官方');
    if (storyState.ecoFilter === 'community') return r.category_zh.includes('社区');
    return true;
  });
  return `<div class="ca-eco-grid">${list
    .map(
      (r) => `<div class="ca-eco-card">
        <div class="pair">
          <span class="ca-tag-pos ${r.category_zh.includes('官方') ? '' : 'is-neutral'}">${esc(r.category_zh)}</span>
          ${link(r.url, 'GitHub')}
        </div>
        <div class="ca-eco-title">${esc(r.repo_id)}</div>
        <small class="mono">${esc(r.metrics_summary)}</small>
        <p>${esc(r.rationale_zh)}</p>
      </div>`,
    )
    .join('')}</div>`;
}

function renderEcoAndExploration() {
  const eco = stats.ecosystem_summary || {};
  const offN = eco.official_artifacts_count ?? 0;
  const comN = eco.community_derivatives_count ?? 0;
  const excN = eco.excluded_upstream_count ?? 0;
  const oh = result.one_hop;
  const ohSum = oh?.summary;
  const keyFindings = (oh?.results || []).filter((r) => r.tier12);
  const otherFindings = (oh?.results || []).filter((r) => !r.tier12);

  return `<section id="demo-ecosystem">
    <div class="pair" style="flex-wrap:wrap;align-items:flex-end;gap:14px">
      <div class="ca-sec-head" style="margin-bottom:0">
        <div class="ca-eyebrow">04　开源生态与候补探索</div><h2>论文之外，哪些成果被开源和复用？</h2>
        <p>核实了 ${offN} 个官方项目和 ${comN} 个社区衍生项目，排除了 ${excN} 项通用依赖。</p>
      </div>
      <div class="ca-seg" role="group" aria-label="筛选开源生态">
        <button data-eco-filter="all" aria-pressed="${storyState.ecoFilter === 'all'}">全部 (${result.repos.length})</button>
        <button data-eco-filter="official" aria-pressed="${storyState.ecoFilter === 'official'}">官方项目 (${offN})</button>
        <button data-eco-filter="community" aria-pressed="${storyState.ecoFilter === 'community'}">社区衍生 (${comN})</button>
      </div>
    </div>
    <div id="ca-eco-host">${renderEcoCards()}</div>

    ${
      oh
        ? `<div class="ca-onehop-wrap">
            <div class="pair" style="flex-wrap:wrap;gap:10px">
              <h3 style="font-size:17px;font-weight:650">另外抽查的 ${ohSum.works} 篇论文</h3>
              <span class="ca-iso-pill">独立候补探索 · 不计入正式 45 篇统计</span>
            </div>
            <p style="font-size:13.5px;color:var(--muted);margin-top:6px">
              从候补池额外抽查 <span class="mono">${ohSum.works}</span> 篇（均已核对全文），发现 <strong style="color:var(--accent)">${ohSum.tier12} 篇实质正向引用</strong>${oh.retraction ? `，模拟撤证后有 ${oh.retraction.triggers_fired} 项结果受到影响` : ''}。
            </p>
            <div class="ca-two-col">
              ${keyFindings
                .map((r) => {
                  const f = r.findings[0];
                  const anchors = [...(f?.anchors || []), ...(f?.limiting_anchors || [])];
                  return `<div class="ca-card-pad">
                    <div class="pair">
                      <span class="ca-tag-pos">${esc(r.target)} · ${esc(purpose[f?.action] || f?.action || '')}${f?.sentiment === 'positive' ? ' · 正面评价' : ''}</span>
                      <span class="mono" style="font-size:12px;color:var(--sub)">${r.year || '—'}</span>
                    </div>
                    <h4>${esc(r.title)}</h4>
                    <p>${esc(f?.text || '')}</p>
                    <div class="mono" style="font-size:11.5px;color:var(--sub)">${anchors.map((a) => `[${esc(a)}]`).join(' ')}</div>
                  </div>`;
                })
                .join('')}
            </div>
            <details class="ca-drawer">
              <summary>展开其余 ${otherFindings.length} 篇探索文献及 ${ohSum.evidence_count} 条独立探索证据（X001–X${String(ohSum.evidence_count).padStart(3, '0')}）</summary>
              <div class="ca-x-list">
                ${otherFindings
                  .map(
                    (r) => `<div class="ca-x-row"><strong>${esc(r.title)}（${esc(r.target)} · ${esc(purpose[r.findings?.[0]?.action] || '提及')}）</strong><div style="color:var(--muted)">${esc(r.findings?.[0]?.text || '')}</div></div>`,
                  )
                  .join('')}
                ${(oh.evidence || [])
                  .map(
                    (e) => `<div class="ca-x-row">
                      <div class="pair"><span class="mono"><strong>${esc(e.display_id)}</strong> · ${esc(types[e.kind] || e.kind)}${e.page ? ' · 第 ' + e.page + ' 页' : ''}</span>${link(e.source_url, '原文来源')}</div>
                      <small style="color:var(--sub)">${esc(e.citing_title)}</small>
                      <blockquote lang="en">${esc(e.quote)}</blockquote>
                    </div>`,
                  )
                  .join('')}
              </div>
            </details>
          </div>`
        : ''
    }
  </section>`;
}

function renderMechanismAndDelivery() {
  const s = run.selection;
  const totalRecall = stats.works.reduce((n, w) => n + w.recalled_candidates, 0);
  const bound = studies.filter((r) => r.binding === 'bound').length;
  const unavail = studies.length - bound;
  const { actual, baseline } = discovery;
  const litDesc = Object.entries(stats.literature_types || {})
    .map(([k, n]) => `${n} 篇${litTypeLabels[k] || k}`)
    .join('、');
  const failDesc = Object.entries(stats.access_failure_reasons || {})
    .map(([k, n]) => `${n} 篇${failureLabels[k] || k}`)
    .join('、');
  const ohSum = result.one_hop?.summary;
  const counts = result.impact.counts.all;
  const metrics = [
    ['', studies.length, '正式抽样'],
    ['bound', bound, '核实全文'],
    ['tier12', stats.tier12_works, '实质正向'],
    ['strictUse', stats.strict_tier12, '严格独立正向'],
  ];
  return `<section id="demo-mechanism">
    <div class="ca-sec-head">
      <div class="ca-eyebrow">03　整体结果</div>
      <h2>${studies.length} 篇引用论文中，${stats.tier12_works} 篇有实质正向引用</h2>
      <p>其中 ${stats.used_works} 篇采用了方法或复用了资源。只统计正式发表后、未发现作者重合的正向引用，还剩 ${stats.strict_tier12} 篇。</p>
    </div>
    <div class="ca-results">
      <div class="ca-hero-visual">${originalLinks(true)}
        <div class="ca-hero-cap">点击连线核对论文，空心方块表示未获得全文。</div>
      </div>
      <div class="ca-totals">
        ${metrics.map(([kind,n,label]) => `<button data-total="${kind}"><b>${n}</b> ${label} ${icon('right',15)}</button>`).join('')}
        <p>${stats.claims} 条判断 · ${allKeys.length} 条证据 · ${counts.limitation_flag} 篇讨论局限 · ${counts.semantic_negative} 篇含负面评价</p>
        <div class="links"><a href="#formal/claims">查看引用用途 →</a><a href="#formal/network">查看学者关系 →</a></div>
      </div>
    </div>
    <details class="ca-drawer"><summary>如何选出代表作和引用论文？</summary>
    <div class="ca-scale-box">
      <div class="ca-scale-row">
        <div class="ca-scale-head">
          <strong>代表作遴选与学者消歧</strong>
          <span><b class="mono">${s.index_total}</b> 索引 → 审查前 <b class="mono">${s.evaluated_prefix_count}</b> 条 → <b class="mono">${s.confirmed_count}</b> 确认归属（${s.held_ambiguous_count} 搁置） → <strong style="color:var(--accent)">3 篇跨方向代表作</strong></span>
        </div>
        <div class="ca-scale-bar" aria-hidden="true">
          <span class="seg-a" style="width:${Math.max(4, Math.round((3 / s.evaluated_prefix_count) * 100))}%"></span>
          <span class="seg-b" style="width:${Math.round(((s.confirmed_count - 3) / s.evaluated_prefix_count) * 100)}%"></span>
          <span class="seg-c" style="width:${Math.round((s.held_ambiguous_count / s.evaluated_prefix_count) * 100)}%"></span>
        </div>
      </div>
      <div class="ca-scale-row">
        <div class="ca-scale-head">
          <strong>施引抽样与全文获取</strong>
          <span><b class="mono">${totalRecall}</b> 召回 → 剔除 <b class="mono">${stats.blind_total}</b> 篇盲测集 → <b class="mono">${discovery.pool.length}</b> 候选池 → <b class="mono">${studies.length}</b> 正式抽样 → <strong style="color:var(--accent)">${bound} 篇已核对全文</strong>（${unavail} 篇缺少全文，仍计入样本）</span>
        </div>
        <div class="ca-scale-bar" aria-hidden="true">
          <span class="seg-a" style="width:${Math.round((bound / studies.length) * 100)}%"></span>
          <span class="seg-c" style="width:${Math.round((unavail / studies.length) * 100)}%"></span>
        </div>
      </div>
      <div class="pair" style="font-size:13px;color:var(--muted);flex-wrap:wrap">
        <span>正式样本含 ${litDesc}；未获全文的 ${unavail} 篇中 ${failDesc}。</span>
        <div class="links"><a href="#pool">候选池 ${discovery.pool.length} 篇 →</a><a href="#works">代表作详情 →</a><button data-gaps style="color:var(--accent);font-weight:550">未获全文明细</button></div>
      </div>
      <details style="font-size:13px;color:var(--muted)">
        <summary style="color:var(--accent);font-weight:550">对照：按研究方向各选一篇与按被引次数选前三篇</summary>
        <div style="margin-top:8px;display:grid;gap:4px">
          <div><strong>按方向各选一篇（本次采用）</strong>：${actual.ids.map((id) => `${esc(workNames(id))}（${workIdMap.get(id).cited_by_count}）`).join('、')}，合计 ${actual.citations.toLocaleString('en-US')} 次被引，覆盖 ${actual.directions}/${discovery.directions.length} 个方向。</div>
          <div><strong>纯被引前三基线</strong>：${baseline.ids.map((id) => `${esc(workNames(id))}（${workIdMap.get(id).cited_by_count}）`).join('、')}，合计 ${baseline.citations.toLocaleString('en-US')} 次被引，仅覆盖 ${baseline.directions}/${discovery.directions.length} 个方向。</div>
        </div>
      </details>
    </div>

    </details>
  </section>
  ${renderEcoAndExploration()}
  <section id="demo-delivery">
    <div class="ca-delivery">
      <div>
        <strong style="font-size:16px">查看完整调研结果</strong>
        <p style="font-size:13px;color:var(--muted);margin-top:2px">继续查阅原文证据，或了解系统在独立评测中的表现。</p>
      </div>
      <div class="links">
        ${run.files['report.html'] ? `<a class="primary" href="${esc(run.files['report.html'])}" target="_blank" rel="noopener">阅读正式报告 ↗</a>` : ''}
        ${run.files['report.pdf'] ? `<a class="outline" href="${esc(run.files['report.pdf'])}" download>下载 PDF ↓</a>` : ''}
        <button class="outline" data-open-report-modal>导出数据包</button>
        <a class="outline" href="#reader">浏览全部证据</a><a class="outline" href="#lab">基准评测</a>
      </div>
    </div>

    <footer class="ca-footer">
      <details class="ca-drawer">
        <summary>数据口径与历史补充样本（75 篇共享样本 · 独立存档，不计入正式 45 篇）</summary>
        <p style="margin-top:8px;line-height:1.7">
          本系统严格区分四套样本：正式核验样本 <strong>${studies.length} 篇</strong>（${stats.tier12_works} 篇实质正向引用，含 ${stats.used_works} 篇方法采用或资源复用、${stats.strict_tier12} 篇严格独立）、独立候补探索 <strong>${ohSum?.works || 0} 篇</strong>、锁定基准评测 <strong>${stats.blind_total} 篇</strong>（见顶部「实验与基准评测」），以及历史共享样本 <strong>${papers.length} 篇</strong>（其中 ${withSnippets.length} 篇落于未抽取候补池，含 ${snippetCount} 段原文片段）。不同口径绝不相加。
        </p>
        <div class="ca-footer-links">
          <a href="#works">代表作探索</a>
          <a href="#pool">抽样与候选池 (${discovery.pool.length})</a>
          <a href="#scholars">著名学者署名 (${distinctPeople} 位)</a>
          <a href="#formal/ecosystem">开源生态独立视图</a>
          <a href="#overview">历史候选图谱 (75)</a>
          <a href="#library">历史候选文库</a>
          <a href="#audit">书目核查</a>
          <button data-show-sources>查看完整统计口径说明</button>
        </div>
      </details>
    </footer>
  </section>`;
}

function renderStoryPage() {
  stopReplayTimer();
  const focus = location.hash.split('/')[1];
  flowMode = ['claims','papers','network'].includes(focus) ? focus : 'stream';
  asTable = false;
  if (discovery.actual.ids.includes(focus)) {
    clearStoryFilter();
    Object.assign(storyState, { browse: true, target: state.target, kind: state.kind });
    const row = storyFilteredRows()[0];
    if (row) selectStoryPaper(row);
  }
  syncStoryDiagram();
  $('#main').innerHTML = `<div class="ca-demo">
    ${renderHero()}
    <section id="demo-stage">
      <div class="ca-eyebrow">01　调研过程</div>
      <div id="flow">${flowChart()}</div>
      <div id="ca-playback">
        <button class="outline" data-play>回放此篇</button>
        <span role="status"></span>
        <button class="primary" data-verify>核对原文 ↓</button>
      </div>
    </section>
    ${renderAuditSection()}
    ${renderMechanismAndDelivery()}
  </div>`;
  resetStoryReplay();
  const demo = $('.ca-demo');
  demo.querySelector('.ca-query input').addEventListener('keydown', e => {
    if (e.key === 'Enter') demo.querySelector('[data-replay-start]').click();
  });
  demo.addEventListener('input', e => {
    if (e.target.id !== 'ca-search-input') return;
    storyState.search = e.target.value;
    renderAuditDynamic();
  });
  demo.addEventListener('click', handleStoryClick);
  demo.addEventListener('keydown', e => {
    if (e.target.matches('[data-demo-paper]') && ['Enter',' '].includes(e.key)) {
      e.preventDefault();
      handleStoryClick(e);
    }
  });
  demo.addEventListener('click', e => {
    if (!e.target.closest('[data-play],[data-replay-start]') && storyState.replayTimer !== null) {
      stopReplayTimer();
      replayControls();
    }
  }, true);
}

function handleStoryClick(e) {
  const button = e.target.closest('button,[data-demo-paper]');
  if (!button) return;
  const d = button.dataset, s = storyState;
  if ('replayStart' in d) {
    if (s.retractCode || s.detailTab !== 'verify' || s.browse) chooseDemoPaper(specimen(), unavailablePaper ? null : activeKey);
    playStory(true);
    goStory('demo-stage');
    $('#ca-playback [data-play]').focus({preventScroll:true});
    return;
  }
  if ('total' in d) return syncStoryFilter('',d.total);
  if ('play' in d) return playStory();
  if ('verify' in d) {
    if (s.browse || s.detailTab !== 'verify' || s.retractCode) chooseDemoPaper(specimen(), unavailablePaper ? null : activeKey);
    goStory('demo-audit');
    $('#demo-audit h2').focus({preventScroll:true});
    return;
  }
  if (d.demoPaper) {
    chooseDemoPaper(studies.find(r => r.wid === d.demoPaper));
    goStory('demo-audit');
  } else if (d.caseCode) {
    const key = keysByCode.get(d.caseCode);
    chooseDemoPaper(rowFor(key),key);
  } else if ('browse' in d || 'clearFilter' in d) {
    if ('browse' in d) s.browse = !s.browse;
    clearStoryFilter();
    renderAuditDynamic();
  } else if (d.sens || d.mdCohort) {
    if (d.mdCohort) s.kind = s.target = '';
    s.sensitivity = d.sens || 'all';
    s.cohort = d.mdCohort || 'tier12';
    s.retractCode = null;
    renderAuditDynamic();
  } else if (d.mdSelect) {
    const row = studies.find(r => r.wid === d.mdSelect);
    selectStoryPaper(row, paperKey(row, row.claims.find(c => c.action === s.kind)));
    renderAuditDynamic();
  } else if (d.mdTab || d.mdClaim !== undefined || d.mdEv || d.mdRetract) {
    if (d.mdClaim !== undefined) {
      s.claimIdx = Number(d.mdClaim);
      s.evCode = null;
    }
    if (d.mdEv) s.evCode = d.mdEv;
    s.detailTab = d.mdTab || 'verify';
    s.retractCode = d.mdRetract && s.retractCode !== d.mdRetract ? d.mdRetract : null;
    renderAuditDynamic();
  } else if (d.ecoFilter) {
    s.ecoFilter = d.ecoFilter;
    document.querySelectorAll('[data-eco-filter]').forEach(b => {
      b.setAttribute('aria-pressed',String(b.dataset.ecoFilter === s.ecoFilter));
    });
    $('#ca-eco-host').innerHTML = renderEcoCards();
  } else if ('openReportModal' in d) openReportModal();
  else if ('showSources' in d) showSources();
  if (!button.isConnected) {
    const attr = [...button.attributes].find(a => a.name.startsWith('data-'));
    if (attr) {
      const selector = attr.name === 'data-md-tab' ? '[data-md-tab]' : `[${attr.name}="${CSS.escape(attr.value)}"]`;
      $('#demo-audit')?.querySelector(selector)?.focus({preventScroll:true});
    }
  }
}
