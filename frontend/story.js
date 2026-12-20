// Stage 1: 5-stage end-to-end narrative homepage & Master-Detail evidence workbench.
const storyState = {
  sensitivity: 'all',
  cohort: 'tier12',
  search: '',
  selectedWid: 'W7164819714',
  claimIdx: 0,
  evCode: null,
  retractCode: null,
  macroMode: 'claims',
  macroTable: false,
  ecoFilter: 'all',
  pipeWid: 'W4221161254',
};

const SENS_META = [
  ['all', '全部'],
  ['non_self', '非自引'],
  ['no_overlap', '无重合'],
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
    const inCohort =
      storyState.cohort === 'tier12'
        ? matchesSensitivity(r)
        : storyState.cohort === 'bound'
          ? r.binding === 'bound'
          : r.access !== 'ok';
    if (!inCohort) return false;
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

function syncStoryFilter(target, kind) {
  if (kind === 'unknown' || missing[kind]) storyState.cohort = 'unavailable';
  else if (kind === 'tier12' || kind === 'used' || kind === 'strictUse' || kind === 'positive') {
    storyState.cohort = 'tier12';
    storyState.sensitivity = kind === 'strictUse' ? 'strict' : 'all';
  } else {
    storyState.cohort = 'bound';
  }
  storyState.search = target || '';
  const list = storyFilteredRows();
  const match =
    list.find((r) => (!target || r.target === target) && (!purpose[kind] || r.claims.some((c) => c.action === kind))) ||
    list[0];
  if (match) {
    storyState.selectedWid = match.wid;
    storyState.claimIdx = purpose[kind]
      ? Math.max(0, match.claims.findIndex((c) => c.action === kind))
      : 0;
    storyState.evCode = null;
    storyState.retractCode = null;
  }
  renderStage03Dynamic();
  $('#stage-03')?.scrollIntoView({
    block: 'start',
    behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
  });
}

function syncPipeDemoPills(wid) {
  storyState.pipeWid = wid;
  document.querySelectorAll('[data-pipe-demo]').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.pipeDemo === wid));
  });
}

function renderHeroStage() {
  const { scope, budget, used } = run;
  const bound = studies.filter((r) => r.binding === 'bound').length;
  return `<section class="ed-hero" id="stage-00" data-stage-section="stage-00">
    <div>
      <div class="ed-kicker"><span>00</span><span>INPUT CONTRACT · ${esc(stats.snapshot)}</span></div>
      <h1>俞凯<span class="en-sub" lang="en">Kai Yu</span><br>学术引用核验图谱</h1>
      <p class="ed-lead">围绕代表作构建可追溯、可撤证、可复现的引文核查链路：每一条引用用途与学者署名均绑定至同版本 PDF 原页字符区间，并通过异构模型独立复核评价边界。</p>
      <div class="contract-strip" aria-label="输入契约">
        <span><b>学者</b><code>俞凯（SJTU）</code></span>
        <span><b>时间窗</b><code>${scope.year_from}–${scope.year_to}</code></span>
        <span><b>截止</b><code>${esc(scope.citation_cutoff_date.replaceAll('-', '.'))}</code></span>
        <span><b>架构</b><code>${esc(run.model)} + 异构 L4</code></span>
        <span><b>预算</b><code>${used.used_requests}/${budget.max_llm_requests}</code></span>
      </div>
      <div class="ed-hero-actions">
        <button class="primary" data-jump-stage="stage-01">按流程浏览 ↓</button>
        <button class="outline" data-jump-stage="stage-03">直达核心结论</button>
      </div>
    </div>
    <div class="ed-hero-visual">
      ${originalLinks()}
      <div class="ed-hero-caption">
        <span>三篇代表作 · 45 篇正式抽样（实心 ${bound} 篇已核实 · 空心 ${studies.length - bound} 篇未获全文）</span>
        <span class="mono">norm-v2</span>
      </div>
    </div>
  </section>`;
}

function renderStage01() {
  const s = run.selection;
  const totalRecall = stats.works.reduce((n, w) => n + w.recalled_candidates, 0);
  const bound = studies.filter((r) => r.binding === 'bound').length;
  const initTotal = stats.works.reduce((n, w) => n + w.selected_initial, 0);
  const suppTotal = stats.works.reduce((n, w) => n + w.selected_supplement, 0);
  const { actual, baseline } = discovery;
  const litList = Object.entries(stats.literature_types || {})
    .map(([k, n]) => `<span class="meta-chip">${litTypeLabels[k] || k} <span class="mono">${n}</span></span>`)
    .join('');
  const failList = Object.entries(stats.access_failure_reasons || {})
    .map(([k, n]) => `<span class="meta-chip">${failureLabels[k] || k} <span class="mono">${n}</span></span>`)
    .join('');

  return `<section class="ed-stage" id="stage-01" data-stage-section="stage-01">
    <div class="ed-prose">
      <div class="ed-kicker"><span>01</span><span>DATA CLEANING · DISAMBIGUATION · STRATIFIED SAMPLING</span></div>
      <h2>数据清洗、消歧与分层抽样</h2>
      <p class="ed-lead">先在作者索引前缀中完成学者消歧与跨方向代表作遴选，再对施引文献执行去重、27 篇盲测隔离与分层补查；未能获取授权全文的论文严格保留在分母中，不作负例替换。</p>
    </div>
    <div class="ed-wide funnel-stack">
      <div class="funnel-band">
        <div class="funnel-band-head">
          <h3>选代表作 · 作者消歧与跨方向覆盖</h3>
          <span class="mono" style="font-size:12px;color:var(--sub)">OpenAlex ${esc(run.scholar.candidate_author_id)}</span>
        </div>
        <div class="funnel-steps">
          <div class="f-step"><span class="f-num">${s.index_total}</span><span class="f-label">索引作品</span><span class="f-sub">按同源被引降序快照</span></div>
          <div class="f-step"><span class="f-num">${s.evaluated_prefix_count}</span><span class="f-label">审查前缀</span><span class="f-sub">逐篇核对学者归属</span></div>
          <div class="f-step"><span class="f-num">${s.confirmed_count}</span><span class="f-label">确认归属</span><span class="f-sub">另有 <span class="mono">${s.held_ambiguous_count}</span> 篇归属搁置</span></div>
          <div class="f-step is-accent"><span class="f-num">3</span><span class="f-label">跨方向代表作</span><span class="f-sub"><span class="w-tag c0"><i class="w-dot"></i>F5-TTS</span> · <span class="w-tag c1"><i class="w-dot"></i>HIS</span> · <span class="w-tag c2"><i class="w-dot"></i>LGESQL</span></span></div>
        </div>
        <details class="funnel-compare">
          <summary>对照：按研究方向各选一篇 vs 纯被引前三 ${icon('chevron', 14)}</summary>
          <div class="funnel-compare-grid">
            <div class="funnel-compare-box">
              <b>按方向各选一篇（本次采用）</b>
              <p>${actual.ids.map((id) => `${esc(workNames(id))} (<span class="mono">${workIdMap.get(id).cited_by_count}</span>)`).join(' · ')}</p>
              <p class="mono" style="margin-top:4px;color:var(--accent)">合计 ${actual.citations.toLocaleString('en-US')} 次被引 · 覆盖 ${actual.directions}/${discovery.directions.length} 个方向</p>
            </div>
            <div class="funnel-compare-box">
              <b>纯被引前三基线</b>
              <p>${baseline.ids.map((id) => `${esc(workNames(id))} (<span class="mono">${workIdMap.get(id).cited_by_count}</span>)`).join(' · ')}</p>
              <p class="mono" style="margin-top:4px;color:var(--muted)">合计 ${baseline.citations.toLocaleString('en-US')} 次被引 · 仅覆盖 ${baseline.directions}/${discovery.directions.length} 个方向</p>
            </div>
          </div>
        </details>
      </div>

      <div class="funnel-band">
        <div class="funnel-band-head">
          <h3>施引抽样与全文获取 · 盲测隔离与固定分母</h3>
          <span class="mono" style="font-size:12px;color:var(--sub)">${bound}/${studies.length} 篇全文可读绑定</span>
        </div>
        <div class="funnel-steps cols-5">
          <div class="f-step"><span class="f-num">${totalRecall}</span><span class="f-label">施引召回</span><span class="f-sub">三组上限各 100 篇</span></div>
          <div class="f-step"><span class="f-num">-${stats.blind_total}</span><span class="f-label">剔除盲测集</span><span class="f-sub">锁定评估集零泄露</span></div>
          <div class="f-step"><span class="f-num">${discovery.pool.length}</span><span class="f-label">去重候选池</span><span class="f-sub">三组无交叉重复</span></div>
          <div class="f-step"><span class="f-num">${studies.length}</span><span class="f-label">正式抽样</span><span class="f-sub"><span class="mono">${initTotal}</span> 初抽 + <span class="mono">${suppTotal}</span> 补查</span></div>
          <div class="f-step is-accent"><span class="f-num">${bound}/${studies.length}</span><span class="f-label">可读并绑定</span><span class="f-sub"><span class="mono">${studies.length - bound}</span> 篇未获全文留分母</span></div>
        </div>
        <div class="work-coverage-row">
          ${discovery.profile
            .map(
              (p, i) => `<div class="wc-item c${i}">
                <span class="w-tag"><i class="w-dot"></i>${groups[i].name} <small style="color:var(--sub)">(${groups[i].direction})</small></span>
                <span class="mono">${p.bound}/${p.total} 可读 · 补查命中 ${p.extra_bound}/${p.added}</span>
              </div>`,
            )
            .join('')}
        </div>
        <div class="meta-bar">
          <div class="meta-bar-group">
            <span><strong>文献类型</strong>：</span>${litList}
            <span style="color:var(--line-strong)">|</span>
            <span><strong>未获全文原因</strong>：</span>${failList}
          </div>
          <div class="meta-bar-links">
            <a href="#pool">候选池 ${discovery.pool.length} 篇 →</a>
            <a href="#works">代表作详情 →</a>
            <button data-gaps>未获全文明细</button>
          </div>
        </div>
      </div>
    </div>
  </section>`;
}

function renderStage02() {
  const demoRow = studies.find((r) => r.wid === storyState.pipeWid) || studies[0];
  if (demoRow.binding === 'bound') {
    unavailablePaper = null;
    activeKey = paperKey(demoRow);
  } else {
    unavailablePaper = demoRow;
  }
  return `<section class="ed-stage" id="stage-02" data-stage-section="stage-02">
    <div class="ed-prose">
      <div class="ed-kicker"><span>02</span><span>AUTONOMOUS AGENT · HETEROGENEOUS L4 VERIFICATION</span></div>
      <h2>智能体自主核查与异构复核</h2>
      <p class="ed-lead">每篇施引论文先经确定性书目绑定，再由探索模型自主检索正文与扩读原页，随后交由异构 L4 模型盲审评价对象与适用边界，最后经 DNF 证据门控发布；点击下方示范案例或切换任意一篇即可追踪真实操作链。</p>
    </div>
    <div class="ed-wide">
      <div class="demo-strip">
        <div class="demo-pills" role="group" aria-label="一键示范案例">
          <button class="demo-pill" data-pipe-demo="W4221161254" data-pipe-node="review" aria-pressed="${storyState.pipeWid === 'W4221161254'}">
            <span class="mono">E020</span><span>S2SQL · 异构 L4 识别榜单 SOTA 降为中性</span>
          </button>
          <button class="demo-pill" data-pipe-demo="W7164819714" data-pipe-node="person" aria-pressed="${storyState.pipeWid === 'W7164819714'}">
            <span class="mono">E113/E132/E187</span><span>CapSpeech · 方法改造 + IEEE Fellow 时序确权</span>
          </button>
        </div>
        <a href="#agent/${esc(storyState.pipeWid)}" style="font-size:13px;font-weight:550">进入完整决策日志 →</a>
      </div>
      <div class="ed-pipe-host" id="stage-pipeline">${eventStream()}</div>
    </div>
  </section>`;
}

function renderDetailPane(row) {
  if (!row) {
    return `<div class="md-detail"><p style="color:var(--muted)">当前筛选条件下没有匹配的施引论文，请切换上方敏感度口径或清空搜索词。</p></div>`;
  }
  const workIdx = row.k;
  if (row.access !== 'ok' || !row.claims.length) {
    return `<div class="md-detail">
      <div class="md-detail-head">
        <div class="md-detail-top">
          <span class="w-tag c${workIdx}"><i class="w-dot"></i>${esc(row.target)}</span>
          <span class="mono">${esc(row.wid)} · ${row.year} · ${row.extra ? '补查' : '初选'}</span>
        </div>
        <h3>${esc(row.title)}</h3>
        <div class="md-detail-links">
          ${link('https://openalex.org/' + row.wid, 'OpenAlex 书目')}
          <a href="#agent/${esc(row.wid)}">查看获取日志 →</a>
        </div>
      </div>
      <div class="md-boundary">
        <strong>${esc(missing[row.access] || '全文不可得')} · 保留在正式分母中（不作负例）</strong>
        <div>${accessNote(row)}</div>
      </div>
    </div>`;
  }

  const cIdx = Math.min(storyState.claimIdx, row.claims.length - 1);
  storyState.claimIdx = Math.max(0, cIdx);
  const claim = row.claims[storyState.claimIdx];
  const claimBodyKeys = supports(claim).filter((k) => records[k].kind === 'body');
  const activeEvKey =
    (storyState.evCode && claimBodyKeys.find((k) => codeOf(k) === storyState.evCode)) ||
    claimBodyKeys.find((k) => highlights.some((h) => h.code === codeOf(k))) ||
    claimBodyKeys[0] ||
    bodyKeys(row)[0];
  const rec = records[activeEvKey];
  const activeCode = codeOf(activeEvKey);
  storyState.evCode = activeCode;

  const eligiblePeople = row.people.filter((p) => isEligible(row, p));
  const fellowHonorKey = eligiblePeople
    .flatMap((p) => p.evidence_ids)
    .find((k) => records[k].kind === 'honor');
  const fellowHonorCode = fellowHonorKey ? codeOf(fellowHonorKey) : null;

  // Build verification boundary items
  const l4 = claim.review?.[0];
  const l4Label = l4
    ? {
        l4_evaluation_gate_downgrade: 'L4 独立复核：评价降为中性',
        l4_evaluation_approved: 'L4 独立复核：保留针对目标论文的明确评价',
        l4_evaluation_confirmed_none: 'L4 独立复核：未确认独立主观评价',
      }[l4.gate_action] || 'L4 独立复核'
    : null;
  const limitingKeys = claim.limiting_evidence_ids || [];

  // Inline retraction view
  const retractKey = storyState.retractCode ? keysByCode.get(storyState.retractCode) : null;
  const retractEv = retractKey ? records[retractKey] : null;
  const retractLoss = retractEv?.loss;

  const chronoText =
    row.chronology === 'strict_post_publication' ? '正式发表后' : '仅确认晚于预印本';
  const overlapText = overlap[row.overlap] || row.overlap;
  const sentimentText =
    claim.sentiment === 'positive'
      ? '明确正面评价'
      : claim.sentiment === 'negative'
        ? '局限/负面评价'
        : '中性客观陈述';

  const v = rec.view;
  const isCharRange = rec.locator?.kind === 'pdf_char_range';

  return `<div class="md-detail">
    <div class="md-detail-head">
      <div class="md-detail-top">
        <span class="w-tag c${workIdx}"><i class="w-dot"></i>${esc(row.target)} · ${groups[workIdx].direction}</span>
        <span class="mono">${esc(row.wid)} · ${row.year} · ${row.extra ? '补查样本' : '首轮初选'}</span>
      </div>
      <h3>${esc(row.title)}</h3>
      <div class="md-detail-links">
        <span style="color:var(--muted)">${esc(row.authors.slice(0, 5).join(', '))}${row.authors.length > 5 ? ' 等' : ''}</span>
        <a href="#reader/${activeCode}">双栏阅读器 ${activeCode} →</a>
        <a href="#agent/${esc(row.wid)}">决策轨迹 →</a>
        ${link(sourceURL(rec), '在线原文 p.' + (rec.page || '—'))}
      </div>
      ${
        row.claims.length > 1
          ? `<div class="md-claim-tabs" role="tablist" aria-label="切换本篇主张">${row.claims
              .map(
                (c, i) =>
                  `<button data-md-claim="${i}" aria-pressed="${i === storyState.claimIdx}">主张 ${i + 1} · ${esc(purpose[c.action] || c.action)}</button>`,
              )
              .join('')}</div>`
          : ''
      }
    </div>

    <div class="md-claim-box">
      <div class="md-claim-label">
        <span class="md-badge ${['adopt', 'extend', 'reuse_resource'].includes(claim.action) || claim.sentiment === 'positive' ? 'is-tier12' : ''}">${esc(purpose[claim.action] || claim.action)}</span>
        <span class="md-badge">${sentimentText}</span>
        <span class="mono" style="font-size:11.5px;color:var(--sub)">${esc(claim.claim_id)}</span>
      </div>
      <p class="md-claim-text">${esc(readingText(claim))}</p>
    </div>

    <div class="md-boundary" role="note" aria-label="核验边界说明">
      <div class="md-boundary-row">
        <strong>核验边界</strong>
        <span>时序：${chronoText}</span>
        <span>·</span>
        <span>作者关系：${overlapText}</span>
        ${limitingKeys.length ? `<span>·</span><span>含限定证据：${limitingKeys.map((k) => `<a href="#reader/${codeOf(k)}" class="mono">[${codeOf(k)}]</a>`).join(' ')}</span>` : ''}
      </div>
      ${
        l4Label
          ? `<div><strong>${esc(l4Label)}</strong>${l4.evaluation_phrase_verbatim ? `（原词 “${esc(l4.evaluation_phrase_verbatim)}” · 对象 ${esc(l4.evaluated_subject || '—')}）` : ''} — ${esc(l4.reason)}</div>`
          : ''
      }
      ${eligiblePeople
        .map((p) => {
          const refs = p.evidence_ids
            .filter((k) => ['byline', 'honor'].includes(records[k].kind))
            .map(
              (k) =>
                `<a href="#reader/${codeOf(k)}" class="mono">${records[k].kind === 'byline' ? '署名' : '荣誉'} [${codeOf(k)}]</a>`,
            )
            .join(' ');
          return `<div><strong>Fellow 共同署名</strong>：${esc(p.person_name)}（${esc(p.honor)} · ${esc(p.awarded_at)}）${refs} — 共同署名仅证实作者参与该施引论文，不代表其个人对目标论文的主观评价。</div>`;
        })
        .join('')}
    </div>

    <div class="md-quote-block">
      <div class="md-quote-bar">
        <span class="mono">[${activeCode}] · 正文第 ${rec.page || '—'} 页 · ${esc(rec.version_id || '')}</span>
        ${
          claimBodyKeys.length > 1
            ? `<div class="md-ev-switcher" role="group" aria-label="切换本主张正文证据">${claimBodyKeys
                .map(
                  (k) =>
                    `<button data-md-ev="${codeOf(k)}" aria-pressed="${codeOf(k) === activeCode}">${codeOf(k)} p.${records[k].page || '—'}</button>`,
                )
                .join('')}</div>`
            : ''
        }
      </div>
      <blockquote class="md-quote-text" lang="en">${quoteText(activeEvKey)}</blockquote>
    </div>

    <div class="md-retract-bar">
      <span class="mono">DNF 证据依赖 · 撤证可验证性</span>
      <div class="md-retract-actions">
        <button class="md-retract-btn" data-md-retract="${activeCode}" aria-pressed="${storyState.retractCode === activeCode}">
          ${storyState.retractCode === activeCode ? '恢复正文 ' + activeCode : '模拟撤证 ' + activeCode}
        </button>
        ${
          fellowHonorCode
            ? `<button class="md-retract-btn" data-md-retract="${fellowHonorCode}" aria-pressed="${storyState.retractCode === fellowHonorCode}">
                ${storyState.retractCode === fellowHonorCode ? '恢复荣誉 ' + fellowHonorCode : '模拟撤证荣誉 ' + fellowHonorCode}
              </button>`
            : ''
        }
      </div>
    </div>

    ${
      retractEv && retractLoss
        ? `<div class="md-retract-panel" role="status">
            <div class="pair">
              <strong>假设移除证据 <span class="mono">[${esc(storyState.retractCode)}]</span>（${types[retractEv.kind]}）</strong>
              <button class="quiet" data-md-retract="">恢复证据</button>
            </div>
            <div class="md-retract-kpis">
              <span>撤回主张：${retractLoss.withdrawn_claim_ids.length} 条</span>
              <span>撤回署名归因：${retractLoss.withdrawn_attribution_ids.length} 条</span>
              <span>撤回报告条目：${retractLoss.withdrawn_report_item_ids.length} 条</span>
            </div>
            <ul>${retractLoss.withdrawn_report_item_ids.map((id) => `<li><span class="mono">${esc(id)}</span> — ${esc(result.items[id] || '')}</li>`).join('')}</ul>
          </div>`
        : ''
    }

    <div class="md-pdf-frame">
      <div class="md-pdf-meta">
        <span>
          ${
            v?.verified
              ? `<span class="md-pdf-badge">✓ norm-v2 已逐字核验</span>`
              : isCharRange
                ? `<span class="md-pdf-badge">快照字符区间已记录</span>`
                : ''
          }
          ${isCharRange ? `<span class="mono" style="margin-left:8px">chars [${rec.locator.char_start}, ${rec.locator.char_end})</span>` : ''}
        </span>
        <span class="mono">${rec.content_sha256 ? 'SHA-256 ' + rec.content_sha256.slice(0, 12) : ''}</span>
      </div>
      ${
        v
          ? pagePreview(v, 'eager')
          : `<p style="font-size:13px;color:var(--muted)">当前为轻量单文件构建；使用 <code>frontend/build.py --pages</code> 构建即可在此原地渲染本机 PDF 原页与淡麦黄字符定位框。${link(sourceURL(rec), '打开在线原页 p.' + (rec.page || '—'))}</p>`
      }
    </div>
  </div>`;
}

function renderMasterList(rows) {
  const tier12Count = studies.filter((r) => matchesSensitivity(r)).length;
  const boundCount = studies.filter((r) => r.binding === 'bound').length;
  const unavailCount = studies.filter((r) => r.access !== 'ok').length;

  const grouped = WORK_ORDER.map((workName) => {
    const items = rows.filter((r) => r.target === workName);
    if (!items.length) return '';
    const wIdx = groups.findIndex((g) => g.name === workName);
    return `<div class="md-group">
      <div class="md-group-title c${wIdx}"><span class="w-tag"><i class="w-dot"></i>${workName}</span><span class="mono">${items.length}</span></div>
      ${items
        .map((r) => {
          const actions = [...new Set(r.claims.map((c) => purpose[c.action] || c.action))];
          const primaryLabel = r.access !== 'ok' ? missing[r.access] : actions.slice(0, 2).join(' / ');
          const hasFellow = r.people.some((p) => isEligible(r, p));
          return `<button class="md-item" data-md-select="${esc(r.wid)}" aria-current="${r.wid === storyState.selectedWid}">
            <span class="md-item-title">${esc(r.title)}</span>
            <span class="md-item-meta">
              <span class="mono">${r.year}</span>
              <span class="md-badge ${r.tier12 ? 'is-tier12' : ''}">${esc(primaryLabel)}</span>
              ${hasFellow ? '<span class="md-badge is-fellow">Fellow</span>' : ''}
              ${r.binding === 'bound' ? `<span class="mono">${bodyKeys(r).length} 处正文</span>` : ''}
            </span>
          </button>`;
        })
        .join('')}
    </div>`;
  }).join('');

  return `<div class="md-master">
    <div class="md-master-head">
      <div class="md-cohort-tabs" role="tablist" aria-label="论文分组">
        <button data-md-cohort="tier12" aria-pressed="${storyState.cohort === 'tier12'}">一二档 (${tier12Count})</button>
        <button data-md-cohort="bound" aria-pressed="${storyState.cohort === 'bound'}">已核实 (${boundCount})</button>
        <button data-md-cohort="unavailable" aria-pressed="${storyState.cohort === 'unavailable'}">未获全文 (${unavailCount})</button>
      </div>
      <input class="md-search" id="md-search-input" type="search" value="${esc(storyState.search)}" placeholder="筛选标题、作者或 E 编号…" aria-label="筛选审查列表">
    </div>
    <div class="md-list">${grouped || '<p style="padding:18px 14px;font-size:13px;color:var(--muted)">无匹配文献。</p>'}</div>
  </div>`;
}

function renderMacroCard() {
  flowMode = storyState.macroMode;
  asTable = storyState.macroTable;
  const body =
    storyState.macroMode === 'network'
      ? network()
      : (() => {
          const d = distribution('claims'),
            { labels, keys, grid, left, right, total, unit } = d;
          const height = 270,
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
                `<button class="from c${k}" data-from="${k}" style="top:${v.center}%">${cover(k)}<span><b>${groups[k].name}</b><small class="mono">${left[k]} ${unit}</small></span></button>`,
            )
            .join('');
          const endButtons = z
            .map(
              (v, i) =>
                `<button class="to" data-to="${keys[i]}" style="top:${v.center}%"><span>${labels[keys[i]]}</span><b class="mono">${right[i]}</b></button>`,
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
                  return `<path class="ribbon c${k}" role="button" tabindex="0" aria-label="${name}" data-from="${k}" data-to="${key}" d="M0 ${from} C140 ${from} 140 ${top} 280 ${top} v${h} C140 ${top + h} 140 ${from + h} 0 ${from + h}Z"><title>${name}</title></path>`;
                })
                .join('');
            })
            .join('');
          const chart = `<div class="bands"><div class="origins">${targetButtons}</div>
            <div class="loom"><svg viewBox="0 0 280 ${height}" preserveAspectRatio="none" aria-label="${total} ${unit}引用分布">${strips}</svg>
            ${a.map((v, k) => `<i class="c${k}" style="top:${(v.top / height) * 100}%;height:${(v.h / height) * 100}%"></i>`).join('')}
            ${z.map((v) => `<i class="terminal" style="top:${(v.top / height) * 100}%;height:${(v.h / height) * 100}%"></i>`).join('')}</div>
            <div class="destinations">${endButtons}</div></div>`;
          const matrix = `<table class="flow-table"><thead><tr><th>用途</th>${groups.map((g) => `<th>${g.name}</th>`).join('')}<th>合计</th></tr></thead><tbody>
            ${keys.map((key, i) => `<tr><th scope="row">${labels[key]}</th>${grid.map((counts, k) => `<td>${counts[key] ? `<button data-from="${k}" data-to="${key}">${counts[key]}</button>` : '0'}</td>`).join('')}<td class="mono">${right[i]}</td></tr>`).join('')}</tbody></table>`;
          return `${storyState.macroTable ? matrix : chart}
            <div class="flow-foot"><span id="flow-hint">按 ${total} 条主张统计，同一论文可有多种用途；点击色带可在上方审查器定位对应论文。</span><button data-stat="claims">查看全部 ${stats.claims} 条主张索引 →</button></div>`;
        })();
  return `<div class="macro-card" id="macro-panel">
    <div class="pair flow-head">
      <h3 style="font-size:16px;font-weight:600">${storyState.macroMode === 'network' ? `知名学者关系网（${distinctPeople} 位 Fellow · ${qualifiedPapers.length} 篇论文）` : `引用用途桑基图（${stats.claims} 条正式主张）`}</h3>
      <div class="flow-controls">
        <button data-macro-tab="claims" aria-pressed="${storyState.macroMode === 'claims'}">引用用途桑基图</button>
        <button data-macro-tab="network" aria-pressed="${storyState.macroMode === 'network'}">Fellow 学者关系网</button>
        ${storyState.macroMode === 'claims' ? `<button data-macro-table title="切换表格/桑基图">${icon(storyState.macroTable ? 'flow' : 'matrix', 16)}</button>` : ''}
      </div>
    </div>
    <div id="flow">${body}</div>
  </div>`;
}

function renderStage03Inner() {
  const imp = result.impact?.counts || {};
  const sensData = imp[storyState.sensitivity] || {
    tier12: stats.tier12_works,
    limitation_flag: 0,
    semantic_negative: 0,
  };
  const rows = storyFilteredRows();
  let selected = rows.find((r) => r.wid === storyState.selectedWid);
  if (!selected && rows.length) {
    selected = rows[0];
    storyState.selectedWid = selected.wid;
    storyState.claimIdx = 0;
    storyState.evCode = null;
    storyState.retractCode = null;
  }
  return `
    <div class="sensitivity-bar" role="region" aria-label="impact.json 敏感度分层切换">
      <div class="sens-tabs" role="group" aria-label="敏感度口径">
        ${SENS_META.map(([key, name]) => {
          const n = imp[key]?.tier12 ?? studies.filter((r) => matchesSensitivity(r, key)).length;
          return `<button data-sens="${key}" aria-pressed="${storyState.sensitivity === key}">${name}<span class="mono">${n}</span></button>`;
        }).join('')}
      </div>
      <div class="sens-meta">
        <span>当前口径：局限讨论 <span class="mono">${sensData.limitation_flag ?? 0}</span> · 语义负面 <span class="mono">${sensData.semantic_negative ?? 0}</span></span>
      </div>
    </div>
    <div class="md-workbench" id="md-workbench">
      ${renderMasterList(rows)}
      ${renderDetailPane(selected)}
    </div>`;
}

function renderStage03() {
  const bound = studies.filter((r) => r.binding === 'bound').length;
  return `<section class="ed-stage" id="stage-03" data-stage-section="stage-03">
    <div class="ed-prose">
      <div class="ed-kicker"><span>03</span><span>VERIFIED FINDINGS · MASTER-DETAIL EVIDENCE WORKBENCH</span></div>
      <h2>清洗后的核心产出与证据审查</h2>
      <p class="ed-lead">严格遵循 <code>metrics_v2_unified_tier12</code> 统计口径。切换敏感度标签可实时查看自引、合著者重合与发表时序对核心结论的影响；点击左侧任意论文，即可原地核对英文原句、PDF 原页高亮与单条撤证后果。</p>
    </div>
    <div class="ed-wide">
      <div class="causal-band" aria-label="核心因果漏斗指标">
        <div class="causal-chain">
          <div class="causal-node"><span class="c-num">${studies.length}</span><span class="c-lbl">正式抽样</span></div>
          <span class="causal-arrow">→</span>
          <div class="causal-node"><span class="c-num">${bound}</span><span class="c-lbl">核实全文</span></div>
          <span class="causal-arrow">→</span>
          <div class="causal-node is-accent"><span class="c-num">${stats.tier12_works}</span><span class="c-lbl">一、二档正向</span></div>
        </div>
        <div class="causal-aside">
          <span><strong>${stats.used_works}</strong> 实质使用/复用</span>
          <span>·</span>
          <span><strong>${stats.strict_tier12}</strong> 严格独立</span>
          <span>·</span>
          <span><strong>${stats.claims}</strong> 条主张</span>
          <span>·</span>
          <span><strong>${allKeys.length}</strong> 条证据</span>
        </div>
      </div>
      <div id="stage-03-dynamic">${renderStage03Inner()}</div>
      <div id="stage-03-macro">${renderMacroCard()}</div>
    </div>
  </section>`;
}

function renderStage03Dynamic() {
  const box = $('#stage-03-dynamic');
  if (!box) return;
  const searchFocused = document.activeElement?.id === 'md-search-input';
  const cursorPos = searchFocused ? document.activeElement.selectionStart : null;
  box.innerHTML = renderStage03Inner();
  if (searchFocused && $('#md-search-input')) {
    const inp = $('#md-search-input');
    inp.focus();
    if (cursorPos != null) inp.setSelectionRange(cursorPos, cursorPos);
  }
}

function renderEcoGrid() {
  const repos = result.repos || [];
  const filtered = repos.filter((r) => {
    if (storyState.ecoFilter === 'official') return r.category_zh.includes('官方');
    if (storyState.ecoFilter === 'community') return r.category_zh.includes('社区');
    return true;
  });
  return `<div class="eco-grid">${filtered
    .map(
      (r) => `<div class="eco-card">
        <div class="pair">
          <span class="md-badge ${r.category_zh.includes('官方') ? 'is-tier12' : ''}">${esc(r.category_zh)}</span>
          ${link(r.url, 'GitHub')}
        </div>
        <div class="eco-card-title">${esc(r.repo_id)}</div>
        <small class="mono">${esc(r.metrics_summary)}</small>
        <p>${esc(r.rationale_zh)}</p>
      </div>`,
    )
    .join('')}</div>`;
}

function renderStage04() {
  const oh = result.one_hop;
  const ohSum = oh?.summary;
  const keyFindings = (oh?.results || []).filter((r) => r.tier12);
  const otherFindings = (oh?.results || []).filter((r) => !r.tier12);
  const eco = stats.ecosystem_summary || {};
  const officialCount = eco.official_artifacts_count ?? 0;
  const communityCount = eco.community_derivatives_count ?? 0;
  const excludedCount = eco.excluded_upstream_count ?? 0;
  const downloadHref = (k) => (run.files[k] ? esc(run.files[k]) : '');

  return `<section class="ed-stage" id="stage-04" data-stage-section="stage-04">
    <div class="ed-prose">
      <div class="ed-kicker"><span>04</span><span>EXPLORATORY DISCOVERIES · ECOSYSTEM · REPRODUCIBLE DELIVERY</span></div>
      <h2>延伸发现、开源生态与报告交付</h2>
      <p class="ed-lead">在正式 45 篇抽样边界之外，系统另行披露候补池独立探索与开源生态线索，并提供完整离线报告与机器可读核验数据包。</p>
    </div>
    <div class="ed-wide">
      ${
        oh
          ? `<div class="ed-subblock">
              <div class="ed-subhead">
                <h3>独立探索发现（候补池外延核查）</h3>
                <span class="iso-badge">included_in_metrics = false · 不计入正式 45 篇</span>
              </div>
              <p style="font-size:13.5px;color:var(--muted)">
                每代表作探索上限 <span class="mono">${oh.cap_per_target}</span> 篇：共核查 <span class="mono">${ohSum.works}</span> 篇（可读 <span class="mono">${ohSum.readable}</span> · 绑定 <span class="mono">${ohSum.bound}</span> · 主张 <span class="mono">${ohSum.claims}</span> 条），检出 <strong style="color:var(--accent)">${ohSum.tier12} 篇一、二档正向发现</strong>，独立编号 <span class="mono">X001–X${String(ohSum.evidence_count).padStart(3, '0')}</span>${oh.retraction ? `，探索撤证复核 <span class="mono">${oh.retraction.triggers_fired}/${oh.retraction.results_tested}</span> 触发` : ''}。
              </p>
              <div class="onehop-grid">
                ${keyFindings
                  .map((r) => {
                    const f = r.findings[0];
                    const anchors = [...(f?.anchors || []), ...(f?.limiting_anchors || [])];
                    return `<div class="onehop-card">
                      <div class="pair">
                        <span class="md-badge is-tier12">${esc(r.target)} · ${esc(purpose[f?.action] || f?.action || '')}${f?.sentiment === 'positive' ? ' · 正面评价' : ''}</span>
                        <span class="mono" style="font-size:11.5px;color:var(--sub)">${esc(r.citing_work_id)} · ${r.year || '—'}</span>
                      </div>
                      <h4>${esc(r.title)}</h4>
                      <p>${esc(f?.text || '')}</p>
                      <div class="mono" style="font-size:11.5px;color:var(--accent)">${anchors.map((a) => `[${esc(a)}]`).join(' ')}</div>
                    </div>`;
                  })
                  .join('')}
              </div>
              <details class="ed-drawer">
                <summary>展开其余 ${otherFindings.length} 篇三档探索文献（背景/提及）</summary>
                <div class="x-ev-list">
                  ${otherFindings
                    .map((r) => {
                      const f = r.findings[0];
                      return `<div class="x-ev-row">
                        <div class="pair"><strong>${esc(r.title)}</strong><span class="mono">${esc(r.target)} · ${esc(purpose[f?.action] || '提及')}</span></div>
                        <div style="color:var(--muted)">${esc(f?.text || '')}</div>
                      </div>`;
                    })
                    .join('')}
                </div>
              </details>
              <details class="ed-drawer">
                <summary>查看独立探索 X 编号证据表（X001–X${String(ohSum.evidence_count).padStart(3, '0')}，共 ${ohSum.evidence_count} 条）</summary>
                <div class="x-ev-list">
                  ${(oh.evidence || [])
                    .map(
                      (e) => `<div class="x-ev-row">
                        <div class="pair">
                          <span class="mono"><strong>${esc(e.display_id)}</strong> · ${esc(types[e.kind] || e.kind)}${e.page ? ' · p.' + e.page : ''} · ${esc(e.target)}</span>
                          ${link(e.source_url, '原文来源')}
                        </div>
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

      <div class="ed-subblock">
        <div class="ed-subhead">
          <div>
            <h3>开源生态线索</h3>
            <p style="font-size:13px;color:var(--muted);margin-top:2px">从 ${eco.total_links_extracted ?? result.repos.length} 条仓库/模型链接中保留 ${officialCount + communityCount} 项（已自动排除 ${excludedCount} 条上游通用依赖）。</p>
          </div>
          <div class="eco-filters" role="group" aria-label="筛选开源生态">
            <button data-eco-filter="all" aria-pressed="${storyState.ecoFilter === 'all'}">全部 (${result.repos.length})</button>
            <button data-eco-filter="official" aria-pressed="${storyState.ecoFilter === 'official'}">官方项目 (${officialCount})</button>
            <button data-eco-filter="community" aria-pressed="${storyState.ecoFilter === 'community'}">社区衍生 (${communityCount})</button>
            <a href="#formal/ecosystem" style="font-size:12.5px;margin-left:6px">独立页查看 →</a>
          </div>
        </div>
        <div id="eco-grid-host">${renderEcoGrid()}</div>
      </div>

      <div class="ed-subblock">
        <div class="ed-subhead">
          <h3>报告与可复现交付</h3>
          <span class="mono" style="font-size:12px;color:var(--sub)">${esc(stats.study)} / ${esc(stats.snapshot)}</span>
        </div>
        <div class="delivery-grid">
          ${
            downloadHref('report.html')
              ? `<a class="delivery-item" href="${downloadHref('report.html')}" target="_blank" rel="noopener"><b>阅读 HTML 正式报告</b><small>V3.2 完整证据绑定报告</small><span class="mono" style="font-size:12px;color:var(--accent)">report.html ↗</span></a>`
              : ''
          }
          ${
            downloadHref('report.pdf')
              ? `<a class="delivery-item" href="${downloadHref('report.pdf')}" download><b>下载 PDF 打印版</b><small>固定分页与引文附录</small><span class="mono" style="font-size:12px;color:var(--accent)">report.pdf ↓</span></a>`
              : ''
          }
          <button class="delivery-item" data-open-report-modal>
            <b>数据包与原始 JSON/CSV</b>
            <small>evidence / impact / exploration / acquisition / coverage</small>
            <span class="mono" style="font-size:12px;color:var(--accent)">打包与下载 →</span>
          </button>
          <a class="delivery-item" href="/studio">
            <b>本地 Studio 工作台</b>
            <small>历史运行对比、离线回放与新建调研（需本机服务）</small>
            <span class="mono" style="font-size:12px;color:var(--accent)">/studio →</span>
          </a>
        </div>
      </div>

      <footer class="ed-footer">
        <details>
          <summary>数据口径与历史补充样本（75 篇共享样本 · 独立存档，不计入正式 45 篇）</summary>
          <p style="margin-top:8px;line-height:1.7">
            本看板严格隔离四套数据口径：正式冻结快照 <strong>${studies.length} 篇</strong>（<code>used=${stats.used_works} / tier12=${stats.tier12_works} / strict=${stats.strict_tier12}</code>）、独立探索 <strong>${ohSum?.works || 0} 篇</strong>（<code>included_in_metrics=false</code>）、锁定盲测基准 <strong>${stats.blind_total} 篇</strong>（见「实验与方法审计」）、以及历史共享样本 <strong>${papers.length} 篇</strong>（其中 ${withSnippets.length} 篇落于未抽取候补池，含 ${snippetCount} 段原文片段）。不同口径绝不相加。
          </p>
          <div class="ed-footer-links">
            <a href="#works">代表作探索</a>
            <a href="#pool">抽样与候选池 (${discovery.pool.length})</a>
            <a href="#scholars">知名学者署名 (${distinctPeople} 位)</a>
            <a href="#overview">历史候选图谱 (75)</a>
            <a href="#library">历史候选文库</a>
            <a href="#audit">书目核查</a>
            <button data-show-sources>查看完整统计口径说明</button>
          </div>
        </details>
      </footer>
    </div>
  </section>`;
}

let storyObserver = null;
function bindStoryScrollSpy() {
  if (storyObserver) storyObserver.disconnect();
  const sections = [...document.querySelectorAll('[data-stage-section]')];
  if (!sections.length || typeof IntersectionObserver === 'undefined') return;
  storyObserver = new IntersectionObserver(
    (entries) => {
      const visible = entries
        .filter((e) => e.isIntersecting)
        .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
      if (!visible) return;
      const id = visible.target.id;
      document.querySelectorAll('.ed-rail button').forEach((b) => {
        b.setAttribute('aria-current', String(b.dataset.jumpStage === id));
      });
    },
    { rootMargin: '-22% 0px -58% 0px', threshold: [0.05, 0.25, 0.5] },
  );
  sections.forEach((el) => storyObserver.observe(el));
}

function renderStoryPage() {
  const railSteps = [
    ['stage-00', '00', '输入'],
    ['stage-01', '01', '清洗抽样'],
    ['stage-02', '02', '智能体核查'],
    ['stage-03', '03', '结论与证据'],
    ['stage-04', '04', '生态与交付'],
  ];
  $('#main').innerHTML = `
    <div class="ed-rail-wrap">
      <div class="ed-rail" role="navigation" aria-label="流程阶段锚点">
        ${railSteps
          .map(
            ([id, num, label], i) =>
              `${i ? '<span class="ed-rail-sep" aria-hidden="true">·</span>' : ''}<button data-jump-stage="${id}" aria-current="${i === 0}"><span class="mono">${num}</span><span>${label}</span></button>`,
          )
          .join('')}
      </div>
    </div>
    <div class="ed-story">
      ${renderHeroStage()}
      ${renderStage01()}
      ${renderStage02()}
      ${renderStage03()}
      ${renderStage04()}
    </div>`;
  // Focus L4 review node by default for S2SQL demo in Stage 02
  if (storyState.pipeWid === 'W4221161254') {
    selectPipelineDemo('W4221161254', 'review');
  }
  bindStoryScrollSpy();
}

document.addEventListener('input', (e) => {
  if (e.target.id === 'md-search-input') {
    storyState.search = e.target.value;
    renderStage03Dynamic();
  }
});

document.addEventListener('click', (e) => {
  const btnEl = e.target.closest('button');
  if (!btnEl) return;
  const d = btnEl.dataset;
  if (d.jumpStage) {
    const el = document.getElementById(d.jumpStage);
    el?.scrollIntoView({
      block: 'start',
      behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
    });
    document.querySelectorAll('.ed-rail button').forEach((b) => {
      b.setAttribute('aria-current', String(b.dataset.jumpStage === d.jumpStage));
    });
    return;
  }
  if (d.pipeDemo) {
    selectPipelineDemo(d.pipeDemo, d.pipeNode || null);
    return;
  }
  if (d.sens) {
    storyState.sensitivity = d.sens;
    storyState.cohort = 'tier12';
    storyState.retractCode = null;
    renderStage03Dynamic();
    return;
  }
  if (d.mdCohort) {
    storyState.cohort = d.mdCohort;
    storyState.retractCode = null;
    renderStage03Dynamic();
    return;
  }
  if (d.mdSelect) {
    storyState.selectedWid = d.mdSelect;
    storyState.claimIdx = 0;
    storyState.evCode = null;
    storyState.retractCode = null;
    renderStage03Dynamic();
    return;
  }
  if (d.mdClaim !== undefined) {
    storyState.claimIdx = Number(d.mdClaim);
    storyState.evCode = null;
    storyState.retractCode = null;
    renderStage03Dynamic();
    return;
  }
  if (d.mdEv) {
    storyState.evCode = d.mdEv;
    storyState.retractCode = null;
    renderStage03Dynamic();
    return;
  }
  if (d.mdRetract !== undefined) {
    storyState.retractCode =
      !d.mdRetract || storyState.retractCode === d.mdRetract ? null : d.mdRetract;
    renderStage03Dynamic();
    return;
  }
  if (d.macroTab) {
    storyState.macroMode = d.macroTab;
    const host = $('#stage-03-macro');
    if (host) host.innerHTML = renderMacroCard();
    return;
  }
  if ('macroTable' in d) {
    storyState.macroTable = !storyState.macroTable;
    const host = $('#stage-03-macro');
    if (host) host.innerHTML = renderMacroCard();
    return;
  }
  if (d.ecoFilter) {
    storyState.ecoFilter = d.ecoFilter;
    document.querySelectorAll('[data-eco-filter]').forEach((b) => {
      b.setAttribute('aria-pressed', String(b.dataset.ecoFilter === d.ecoFilter));
    });
    const host = $('#eco-grid-host');
    if (host) host.innerHTML = renderEcoGrid();
    return;
  }
  if ('openReportModal' in d) {
    openReportModal();
    return;
  }
  if ('showSources' in d) {
    showSources();
    return;
  }
});
