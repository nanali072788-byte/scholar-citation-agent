// Full-Width TraceCite-Inspired Case Demo (#formal) with Real PDF Highlights, Retraction & Playback.
// Strictly zero engineering codenames in visible UI.
const storyState = {
  sensitivity: 'all',
  cohort: 'tier12',
  search: '',
  selectedWid: 'W7164819714',
  claimIdx: 0,
  evCode: null,
  detailTab: 'verify', // 'verify' | 'steps' | 'retract'
  retractCode: null,
  macroMode: 'claims',
  macroTable: false,
  ecoFilter: 'all',
  pipeWid: 'W4221161254',
  replayActive: false,
  replayPaused: false,
  replayIdx: 0,
  replayTimer: null,
};

const SENS_META = [
  ['all', '全部'],
  ['non_self', '排除自引'],
  ['no_overlap', '无作者重合'],
  ['strict', '严格独立'],
];
const WORK_ORDER = ['F5-TTS', 'LGESQL', 'HIS'];
const PLAYBACK_ACT = {
  bind_target_reference: '书目绑定',
  search_paper: '检索正文',
  read_pages: '扩读原页',
  submit_findings: '整理结论',
  l4_falsification: '独立交叉复核',
  online_honor_verification: '核验学者荣誉',
  acquire_unavailable: '全文受阻留分母',
};
const edgeById = new Map(studies.map((r) => [r.edge_id, r]));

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
    list.find(
      (r) => (!target || r.target === target) && (!purpose[kind] || r.claims.some((c) => c.action === kind)),
    ) || list[0];
  if (match) {
    storyState.selectedWid = match.wid;
    storyState.claimIdx = purpose[kind]
      ? Math.max(0, match.claims.findIndex((c) => c.action === kind))
      : 0;
    storyState.evCode = null;
    storyState.retractCode = null;
  }
  renderAuditDynamic();
  $('#demo-audit')?.scrollIntoView({ block: 'start' });
}

function syncPipeDemoPills(wid) {
  storyState.pipeWid = wid;
}

/* ---------- Live Playback driven by real events.json ---------- */
function stopReplayTimer() {
  if (storyState.replayTimer) {
    clearInterval(storyState.replayTimer);
    storyState.replayTimer = null;
  }
}

function renderReplayBanner() {
  const host = $('#ca-replay-host');
  if (!host) return;
  if (!storyState.replayActive) {
    host.innerHTML = '';
    return;
  }
  const evs = run.events;
  const idx = Math.min(storyState.replayIdx, evs.length - 1);
  const ev = evs[idx];
  const row = edgeById.get(ev.edge_id);
  const pct = Math.round(((idx + 1) / evs.length) * 100);
  const done = idx >= evs.length - 1 && storyState.replayPaused;
  const shortTitle = row ? row.title.split(':')[0] : '施引文献';
  host.innerHTML = `<div class="ca-replay-bar" role="status" aria-live="polite">
    <div class="ca-replay-top">
      <strong style="font-size:13.5px"><span class="mono" style="color:var(--accent);margin-right:8px">${idx + 1}/${evs.length}</span>${done ? '已完成全部真实核查记录回放' : `${esc(row?.target || '')} · ${esc(shortTitle)} — ${PLAYBACK_ACT[ev.action] || '核查步骤'}`}</strong>
      <div class="ca-replay-ctls">
        ${done ? '<button data-replay-ctl="restart">重新回放</button>' : `<button data-replay-ctl="toggle">${storyState.replayPaused ? '继续' : '暂停'}</button>`}
        <button data-replay-ctl="skip">直达核验台</button>
        <button data-replay-ctl="close">关闭</button>
      </div>
    </div>
    <div class="ca-replay-track"><div class="ca-replay-fill" style="width:${pct}%"></div></div>
    <div class="pair" style="font-size:12.5px;color:var(--muted)">
      <span>${esc(acts[ev.action]?.[1] || '逐篇核验引用依据并记录可追溯证据。')}</span>
      ${row && row.binding === 'bound' ? `<button data-jump-paper="${esc(row.wid)}" style="color:var(--accent);font-weight:600;font-size:12.5px">在核验台查看此篇 →</button>` : ''}
    </div>
  </div>`;
}

function startReplay() {
  stopReplayTimer();
  storyState.replayActive = true;
  storyState.replayPaused = false;
  storyState.replayIdx = 0;
  renderReplayBanner();
  storyState.replayTimer = setInterval(() => {
    if (storyState.replayPaused || !$('#ca-replay-host')) {
      if (!$('#ca-replay-host')) stopReplayTimer();
      return;
    }
    if (storyState.replayIdx >= run.events.length - 1) {
      storyState.replayPaused = true;
      stopReplayTimer();
      renderReplayBanner();
      return;
    }
    storyState.replayIdx += 1;
    renderReplayBanner();
  }, 420);
}

/* ---------- Screen 1: TraceCite-Style Clean Hero ---------- */
function renderHero() {
  const { scope } = run;
  const bound = studies.filter((r) => r.binding === 'bound').length;
  return `<section id="demo-hero">
    <div class="ca-hero">
      <div>
        <span class="ca-pill-accent">学者案例演示 · 俞凯（上海交通大学）· ${scope.year_from}–${scope.year_to}</span>
        <h1>沿着代表作追踪每一条<br>可回查原文的学术影响</h1>
        <p class="ca-hero-sub">从跨方向选出的 3 篇代表作（F5-TTS、HIS、LGESQL）出发，在固定分母下逐篇核查后续施引全文，并将每条引用判断与著名学者共同署名锚定至同版本 PDF 原页。</p>
        <div class="ca-causal" aria-label="核心结论指标">
          <div class="ca-causal-item"><strong>${studies.length}</strong><span>篇正式抽样</span></div>
          <span class="ca-causal-sep">→</span>
          <div class="ca-causal-item"><strong>${bound}</strong><span>篇核实全文</span></div>
          <span class="ca-causal-sep">→</span>
          <div class="ca-causal-item is-accent"><strong>${stats.tier12_works}</strong><span>篇实质正向引用</span></div>
        </div>
        <div class="ca-causal-note">含 ${stats.used_works} 篇方法采用或资源复用与独立明确正面评价 · 其中 ${stats.strict_tier12} 篇为严格独立引用 · 共 ${stats.claims} 条主张与 ${allKeys.length} 条可撤证证据</div>
        <div class="ca-hero-btns">
          <button class="primary" data-jump-sec="demo-audit">进入证据核验台 ↓</button>
          <button class="outline" data-replay-start>▶ 回放智能体运转</button>
          ${run.files['report.html'] ? `<a class="outline" href="${esc(run.files['report.html'])}" target="_blank" rel="noopener">阅读正式报告 ↗</a>` : ''}
        </div>
      </div>
      <div class="ca-hero-visual">
        ${originalLinks()}
        <div class="ca-hero-cap">
          <span>实心 ${bound} 篇已核实引用 · 空心 ${studies.length - bound} 篇未获全文（保留分母）</span>
          <span>截止 ${esc(scope.citation_cutoff_date.replaceAll('-', '.'))}</span>
        </div>
      </div>
    </div>
    <div id="ca-replay-host"></div>
  </section>`;
}

/* ---------- Screen 2: Evidence Verification Stage (Side-by-Side Quote | Real PDF) ---------- */
function renderDetailTabBody(row, claim, activeEvKey) {
  const rec = records[activeEvKey];
  const activeCode = codeOf(activeEvKey);
  const claimBodyKeys = supports(claim).filter((k) => records[k].kind === 'body');
  const eligiblePeople = row.people.filter((p) => isEligible(row, p));
  const fellowHonorKey = eligiblePeople
    .flatMap((p) => p.evidence_ids)
    .find((k) => records[k].kind === 'honor');
  const fellowHonorCode = fellowHonorKey ? codeOf(fellowHonorKey) : null;

  if (storyState.detailTab === 'steps') {
    const steps = activitySteps(row, activeEvKey);
    return `<div class="ca-steps">
      ${steps
        .map(
          (st, i) => `<div class="ca-step">
            <span class="ca-step-num">${i + 1}</span>
            <div>
              <b>${esc(st[1])} · ${esc(st[2])}</b>
              <p>${esc(st[3])}</p>
            </div>
          </div>`,
        )
        .join('')}
      <div style="padding-top:4px;font-size:12.5px">
        <a href="#agent/${esc(row.wid)}" style="font-weight:600">打开该篇完整核查轨迹 →</a>
      </div>
    </div>`;
  }

  if (storyState.detailTab === 'retract') {
    const retractKey = storyState.retractCode ? keysByCode.get(storyState.retractCode) : null;
    const retractEv = retractKey ? records[retractKey] : null;
    const retractLoss = retractEv?.loss;
    return `<div style="display:grid;gap:14px">
      <p style="font-size:13.5px;color:var(--muted);line-height:1.6">
        每条已发布结论都建立在同版本可验证证据链之上。点击下方按钮可就地模拟移除单条正文或荣誉依据，查看受影响的主张、署名归因与报告条目（不改动原始记录）。
      </p>
      <div style="display:flex;flex-wrap:wrap;gap:8px">
        <button class="ca-retract-btn" data-md-retract="${activeCode}" aria-pressed="${storyState.retractCode === activeCode}">
          ${storyState.retractCode === activeCode ? '恢复正文依据 ' + activeCode : '模拟移除正文依据 ' + activeCode}
        </button>
        ${
          fellowHonorCode
            ? `<button class="ca-retract-btn" data-md-retract="${fellowHonorCode}" aria-pressed="${storyState.retractCode === fellowHonorCode}">
                ${storyState.retractCode === fellowHonorCode ? '恢复荣誉依据 ' + fellowHonorCode : '模拟移除荣誉依据 ' + fellowHonorCode}
              </button>`
            : ''
        }
      </div>
      ${
        retractEv && retractLoss
          ? `<div class="ca-retract-box" role="status">
              <div class="pair">
                <strong>假设移除 ${types[retractEv.kind]}（${esc(storyState.retractCode)}）后的撤回影响</strong>
                <button class="quiet" data-md-retract="">恢复依据</button>
              </div>
              <div class="ca-retract-kpis">
                <span>撤回主张：${retractLoss.withdrawn_claim_ids.length} 条</span>
                <span>撤回署名归因：${retractLoss.withdrawn_attribution_ids.length} 条</span>
                <span>撤回报告条目：${retractLoss.withdrawn_report_item_ids.length} 条</span>
              </div>
              <ul>${retractLoss.withdrawn_report_item_ids.map((id) => `<li>${esc(result.items[id] || '')}</li>`).join('')}</ul>
            </div>`
          : '<p style="font-size:12.5px;color:var(--sub)">当前证据链完整：点击上方模拟按钮即可查看逐条撤证影响。</p>'
      }
    </div>`;
  }

  const rv = claim.review?.[0];
  const rvLabel = rv
    ? {
        l4_evaluation_gate_downgrade: '独立交叉复核：评价降为中性',
        l4_evaluation_approved: '独立交叉复核：保留针对目标论文的明确评价',
        l4_evaluation_confirmed_none: '独立交叉复核：未确认独立主观评价',
      }[rv.gate_action] || '独立交叉复核'
    : null;
  const v = rec.view;
  const isCharRange = rec.locator?.kind === 'pdf_char_range';

  return `<div class="ca-split-verify">
    <div class="ca-quote-col">
      <div class="pair" style="font-size:12px;color:var(--muted)">
        <span>正文第 <strong class="mono">${rec.page || '—'}</strong> 页 · 编号 <strong class="mono">${activeCode}</strong></span>
        ${
          claimBodyKeys.length > 1
            ? `<div class="ca-ev-chips">${claimBodyKeys
                .map(
                  (k) =>
                    `<button data-md-ev="${codeOf(k)}" aria-pressed="${codeOf(k) === activeCode}">${codeOf(k)} p.${records[k].page || '—'}</button>`,
                )
                .join('')}</div>`
            : ''
        }
      </div>
      <blockquote class="ca-quote-box" lang="en">${quoteText(activeEvKey)}</blockquote>
      ${
        rvLabel
          ? `<div class="ca-review-note"><strong>${esc(rvLabel)}</strong>${rv.evaluation_phrase_verbatim ? `（原词 “${esc(rv.evaluation_phrase_verbatim)}”）` : ''}：${esc(rv.reason)}</div>`
          : ''
      }
      <div class="ca-quote-foot">
        <a href="#reader/${activeCode}">双栏阅读器打开 ${activeCode} →</a>
        ${link(sourceURL(rec), '在线原文 p.' + (rec.page || '—'))}
      </div>
    </div>

    <div class="ca-pdf-col">
      ${
        v
          ? pagePreview(v, 'eager')
          : `<div style="padding:18px 12px;font-size:13px;color:var(--muted)">当前为轻量离线构建，未嵌入原页图片。${link(sourceURL(rec), '打开在线原页 p.' + (rec.page || '—'))}</div>`
      }
      <div class="ca-fp">
        <details>
          <summary>${v?.verified ? '✓ 原页文字已逐字核验 ⓘ' : '原页定位核验信息 ⓘ'}</summary>
          <div class="ca-fp-box">
            版本：${esc(rec.version_id || '来源记录')}${isCharRange ? ` · 偏移 [${rec.locator.char_start}, ${rec.locator.char_end})` : ''}${rec.content_sha256 ? ` · 指纹 ${esc(rec.content_sha256.slice(0, 16))}…` : ''}
          </div>
        </details>
      </div>
    </div>
  </div>`;
}

function renderDetailPane(row) {
  if (!row) {
    return '<div class="ca-detail"><div class="ca-detail-body"><p style="color:var(--muted)">当前条件下无匹配论文，请切换口径或清空搜索词。</p></div></div>';
  }
  if (row.access !== 'ok' || !row.claims.length) {
    return `<div class="ca-detail">
      <div class="ca-detail-head">
        <div class="ca-detail-top"><h3>${esc(row.title)}</h3><span style="font-size:12px;color:var(--muted);flex:none">${esc(row.target)} · ${row.year}</span></div>
        <div class="ca-boundary"><strong>${esc(missing[row.access] || '全文不可得')}</strong><span>保留在正式分母中，用途未知，不作负例。</span>${link('https://openalex.org/' + row.wid, '书目记录')}</div>
      </div>
      <div class="ca-detail-body">${accessNote(row)}</div>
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
  storyState.evCode = codeOf(activeEvKey);

  const eligiblePeople = row.people.filter((p) => isEligible(row, p));
  const chronoText = row.chronology === 'strict_post_publication' ? '正式发表后' : '仅确认晚于预印本';
  const overlapText = overlap[row.overlap] || row.overlap;
  const isPos =
    ['adopt', 'extend', 'reuse_resource'].includes(claim.action) || claim.sentiment === 'positive';
  const actionLabel =
    (purpose[claim.action] || claim.action) + (claim.sentiment === 'positive' ? ' · 正面评价' : '');

  return `<div class="ca-detail">
    <div class="ca-detail-head">
      <div class="ca-detail-top">
        <h3 style="flex:1;min-width:0">${esc(row.title)}</h3>
        <div class="ca-seg" role="tablist" aria-label="核验视图">
          <button data-md-tab="verify" aria-pressed="${storyState.detailTab === 'verify'}">原文与原页</button>
          <button data-md-tab="steps" aria-pressed="${storyState.detailTab === 'steps'}">核查步骤</button>
          <button data-md-tab="retract" aria-pressed="${storyState.detailTab === 'retract'}">撤证检验</button>
        </div>
      </div>
      <div class="ca-claim-line">
        <span class="ca-tag-pos ${isPos ? '' : 'is-neutral'}">${esc(actionLabel)}</span>
        <span>${esc(readingText(claim))}</span>
      </div>
      <div class="ca-boundary" role="note">
        <span>${esc(row.target)} · ${row.year} · ${chronoText} · ${overlapText}</span>
        ${eligiblePeople
          .map((p) => {
            const refs = p.evidence_ids
              .filter((k) => ['byline', 'honor'].includes(records[k].kind))
              .map(
                (k) =>
                  `<a href="#reader/${codeOf(k)}">${records[k].kind === 'byline' ? '署名' : '荣誉'} ${codeOf(k)}</a>`,
              )
              .join(' ');
            return `<span>著名学者共同署名：${esc(p.person_name)}（${esc(p.honor)}，${esc(p.awarded_at)}）${refs}（共同署名不代表个人主观评价）</span>`;
          })
          .join('')}
      </div>
      ${
        row.claims.length > 1
          ? `<div class="ca-claim-chips" role="group" aria-label="切换本篇主张">${row.claims
              .map(
                (c, i) =>
                  `<button data-md-claim="${i}" aria-pressed="${i === storyState.claimIdx}">主张 ${i + 1} · ${esc(purpose[c.action] || c.action)}</button>`,
              )
              .join('')}</div>`
          : ''
      }
    </div>
    <div class="ca-detail-body">${renderDetailTabBody(row, claim, activeEvKey)}</div>
  </div>`;
}

function renderMasterList(rows) {
  const posCount = studies.filter((r) => matchesSensitivity(r)).length;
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
      <div class="ca-cohort-tabs" role="tablist" aria-label="论文筛选">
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
    <div class="ca-sens-bar" role="region" aria-label="统计口径敏感度切换">
      <div class="ca-sens-tabs" role="group" aria-label="敏感度口径">
        ${SENS_META.map(([key, name]) => {
          const n = imp[key]?.tier12 ?? studies.filter((r) => matchesSensitivity(r, key)).length;
          return `<button data-sens="${key}" aria-pressed="${storyState.sensitivity === key}">${name}<span class="mono">${n}</span></button>`;
        }).join('')}
      </div>
      <div class="ca-sens-meta">含局限讨论 <span class="mono">${sensData.limitation_flag ?? 0}</span> 篇 · 负面评价 <span class="mono">${sensData.semantic_negative ?? 0}</span> 篇</div>
    </div>
    <div class="ca-audit-card" id="ca-audit-card">
      ${renderMasterList(rows)}
      ${renderDetailPane(selected)}
    </div>`;
}

function renderAuditSection() {
  return `<section id="demo-audit">
    <div class="ca-sec-head">
      <h2>点击施引论文，同屏核对原文短引、原页高亮与撤证影响</h2>
      <p>左侧按代表作浏览正式抽样论文，上方切换自引、作者重合与发表时序口径；右侧同屏呈现中文结论、英文原句与本机 PDF 原页定位，并支持就地检验撤证影响。</p>
    </div>
    <div id="ca-audit-dynamic">${renderAuditInner()}</div>
  </section>`;
}

function renderAuditDynamic() {
  const box = $('#ca-audit-dynamic');
  if (!box) return;
  const focused = document.activeElement?.id === 'ca-search-input';
  const pos = focused ? document.activeElement.selectionStart : null;
  box.innerHTML = renderAuditInner();
  if (focused && $('#ca-search-input')) {
    const inp = $('#ca-search-input');
    inp.focus();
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
        <h2>开源生态采集与独立候补探索</h2>
        <p>从 ${eco.total_links_extracted ?? result.repos.length} 条开源链接中保留 ${offN + comN} 项官方成果与社区衍生（已自动排除 ${excN} 项通用上游依赖），同时在正式分母之外披露候补池独立探索发现。</p>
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
              <h3 style="font-size:17px;font-weight:650">独立候补探索发现</h3>
              <span class="ca-iso-pill">独立候补探索 · 不计入正式 45 篇统计</span>
            </div>
            <p style="font-size:13.5px;color:var(--muted);margin-top:6px">
              从候补池额外抽查 <span class="mono">${ohSum.works}</span> 篇（全部可读绑定），发现 <strong style="color:var(--accent)">${ohSum.tier12} 篇实质正向引用</strong>${oh.retraction ? `，逐篇撤证复核 ${oh.retraction.triggers_fired}/${oh.retraction.results_tested} 触发` : ''}。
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

/* ---------- Screen 4: Verification Mechanism, Funnels, Macro Charts & Delivery ---------- */
function renderMacroInner() {
  flowMode = storyState.macroMode;
  asTable = storyState.macroTable;
  const body =
    storyState.macroMode === 'network'
      ? network()
      : (() => {
          const d = distribution('claims'),
            { labels, keys, grid, left, right, total, unit } = d;
          const height = 260,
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
            <div class="flow-foot"><span id="flow-hint">按 ${total} 条主张统计，点击色带可在上方核验台定位对应论文。</span><button data-stat="claims">查看全部 ${stats.claims} 条主张索引 →</button></div>`;
        })();
  return `<div class="ca-macro-body" id="macro-panel">
    <div class="pair" style="margin-bottom:12px">
      <strong style="font-size:15px">${storyState.macroMode === 'network' ? `著名学者关系网（${distinctPeople} 位学者 · ${qualifiedPapers.length} 篇论文）` : `引用用途流向图（${stats.claims} 条正式主张）`}</strong>
      <div class="ca-seg">
        <button data-macro-tab="claims" aria-pressed="${storyState.macroMode === 'claims'}">主张流向图</button>
        <button data-macro-tab="network" aria-pressed="${storyState.macroMode === 'network'}">学者关系网</button>
        ${storyState.macroMode === 'claims' ? `<button data-macro-table>${storyState.macroTable ? '流向视图' : '表格视图'}</button>` : ''}
      </div>
    </div>
    <div id="flow">${body}</div>
  </div>`;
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
  const s2sqlEv = records[keysByCode.get('E020')];
  const ohSum = result.one_hop?.summary;

  return `<section id="demo-mechanism">
    <div class="ca-sec-head">
      <h2>核查机制、数据筛选与报告交付</h2>
      <p>所有正面措辞与学者荣誉均经独立交叉复核；代表作遴选、盲测隔离与固定分母覆盖率全程透明可复现。</p>
    </div>

    <div class="ca-two-col" style="margin-top:0">
      <div class="ca-card-pad">
        <div class="pair"><h4>S2SQL · 识别“SOTA 基线”为客观榜单事实</h4><span class="ca-tag-pos is-neutral">复核降为中性</span></div>
        <blockquote class="ca-case-quote" lang="en">“${esc(s2sqlEv.quote)}”</blockquote>
        <p>原句在实验对比中称 LGESQL + ELECTRA 为既往排行榜上的 SOTA 基线并列出分数，随后展示自身模型更高准确率。独立交叉复核判定其为客观榜单陈述而非主观赞扬，记为中性实验对比。</p>
        <div class="pair" style="margin-top:auto"><small style="color:var(--sub)">LGESQL 施引论文 · 第 4 页</small><button data-jump-paper="W4221161254" style="color:var(--accent);font-weight:600;font-size:13px">在核验台查看此篇 →</button></div>
      </div>

      <div class="ca-card-pad">
        <div class="pair"><h4>CapSpeech · 确认方法改造与学者荣誉时序</h4><span class="ca-tag-pos">实质正向 + 荣誉确权</span></div>
        <blockquote class="ca-case-quote" lang="en">“In our adaptation, we remove the audio-prompt masking component and instead use <mark>cross-attention</mark> to incorporate caption-based style conditioning.”</blockquote>
        <p>原文明确改造 F5-TTS 的结构并给出正面评价；同时核验合著者 Shrikanth Narayanan 的荣誉授予早于论文发表（并注明共同署名不代表个人主观评价）。</p>
        <div class="pair" style="margin-top:auto"><small style="color:var(--sub)">F5-TTS 施引论文 · 第 7 页（正文）与第 1 页（署名）</small><button data-jump-paper="W7164819714" style="color:var(--accent);font-weight:600;font-size:13px">在核验台查看此篇 →</button></div>
      </div>
    </div>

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
          <span><b class="mono">${totalRecall}</b> 召回 → 剔除 <b class="mono">${stats.blind_total}</b> 篇盲测集 → <b class="mono">${discovery.pool.length}</b> 候选池 → <b class="mono">${studies.length}</b> 正式抽样 → <strong style="color:var(--accent)">${bound} 篇可读绑定</strong>（${unavail} 篇缺全文留分母）</span>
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
        <summary style="color:var(--accent);font-weight:550">对照：按研究方向各选一篇 vs 纯被引前三</summary>
        <div style="margin-top:8px;display:grid;gap:4px">
          <div><strong>按方向各选一篇（本次采用）</strong>：${actual.ids.map((id) => `${esc(workNames(id))}（${workIdMap.get(id).cited_by_count}）`).join('、')}，合计 ${actual.citations.toLocaleString('en-US')} 次被引，覆盖 ${actual.directions}/${discovery.directions.length} 个方向。</div>
          <div><strong>纯被引前三基线</strong>：${baseline.ids.map((id) => `${esc(workNames(id))}（${workIdMap.get(id).cited_by_count}）`).join('、')}，合计 ${baseline.citations.toLocaleString('en-US')} 次被引，仅覆盖 ${baseline.directions}/${discovery.directions.length} 个方向。</div>
        </div>
      </details>
    </div>

    <details class="ca-drawer" id="macro-drawer">
      <summary>展开宏观分布（${stats.claims} 条主张流向图 / ${distinctPeople} 位著名学者关系网）</summary>
      <div id="ca-macro-host"></div>
    </details>

    <details class="ca-drawer" id="pipe-collapse">
      <summary>展开 45 篇完整运行流程图（逐篇切换查看检索、扩读与复核路径）</summary>
      <div class="ca-pipe-host" id="stage-pipeline"></div>
    </details>

    <div class="ca-delivery">
      <div>
        <strong style="font-size:16px">完整报告与可复现数据包</strong>
        <p style="font-size:13px;color:var(--muted);margin-top:2px">下载正式调研报告或原始结构化证据，或返回工作台对其他学者发起调研。</p>
      </div>
      <div class="links">
        ${run.files['report.html'] ? `<a class="primary" href="${esc(run.files['report.html'])}" target="_blank" rel="noopener">阅读正式报告 ↗</a>` : ''}
        ${run.files['report.pdf'] ? `<a class="outline" href="${esc(run.files['report.pdf'])}" download>下载 PDF ↓</a>` : ''}
        <button class="outline" data-open-report-modal>导出数据包</button>
        <a class="outline" href="#workspace">返回工作台新建调研</a>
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
  $('#main').innerHTML = `<div class="ca-demo">
    ${renderHero()}
    ${renderAuditSection()}
    ${renderEcoAndExploration()}
    ${renderMechanismAndDelivery()}
  </div>`;
  renderReplayBanner();

  const pipeDetails = $('#pipe-collapse');
  if (pipeDetails) {
    pipeDetails.addEventListener('toggle', () => {
      const host = $('#stage-pipeline');
      if (pipeDetails.open && host && !host.innerHTML) {
        selectPipelineDemo(storyState.pipeWid, 'review');
      }
    });
  }
  const macroDetails = $('#macro-drawer');
  if (macroDetails) {
    macroDetails.addEventListener('toggle', () => {
      const host = $('#ca-macro-host');
      if (macroDetails.open && host && !host.innerHTML) {
        host.innerHTML = renderMacroInner();
      }
    });
  }
}

document.addEventListener('input', (e) => {
  if (e.target.id === 'ca-search-input') {
    storyState.search = e.target.value;
    renderAuditDynamic();
  }
});

document.addEventListener('click', (e) => {
  const btnEl = e.target.closest('button');
  if (!btnEl) return;
  const d = btnEl.dataset;
  if ('replayStart' in d) {
    startReplay();
    return;
  }
  if (d.replayCtl) {
    if (d.replayCtl === 'toggle') {
      storyState.replayPaused = !storyState.replayPaused;
      renderReplayBanner();
    } else if (d.replayCtl === 'restart') {
      startReplay();
    } else if (d.replayCtl === 'skip') {
      stopReplayTimer();
      storyState.replayActive = false;
      renderReplayBanner();
      $('#demo-audit')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } else if (d.replayCtl === 'close') {
      stopReplayTimer();
      storyState.replayActive = false;
      renderReplayBanner();
    }
    return;
  }
  if (d.jumpSec) {
    document.getElementById(d.jumpSec)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    return;
  }
  if (d.jumpPaper) {
    const r = studies.find((x) => x.wid === d.jumpPaper);
    if (r) {
      storyState.cohort =
        r.tier12 && matchesSensitivity(r) ? 'tier12' : r.binding === 'bound' ? 'bound' : 'unavailable';
      storyState.search = '';
      storyState.selectedWid = r.wid;
      storyState.claimIdx =
        r.wid === 'W4221161254' ? Math.max(0, r.claims.findIndex((c) => c.review.length)) : 0;
      storyState.evCode = null;
      storyState.retractCode = null;
      storyState.detailTab = 'verify';
      renderAuditDynamic();
      $('#demo-audit')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
    return;
  }
  if (d.sens) {
    storyState.sensitivity = d.sens;
    storyState.cohort = 'tier12';
    storyState.retractCode = null;
    renderAuditDynamic();
    return;
  }
  if (d.mdCohort) {
    storyState.cohort = d.mdCohort;
    storyState.retractCode = null;
    renderAuditDynamic();
    return;
  }
  if (d.mdSelect) {
    storyState.selectedWid = d.mdSelect;
    storyState.claimIdx = 0;
    storyState.evCode = null;
    storyState.retractCode = null;
    renderAuditDynamic();
    return;
  }
  if (d.mdTab) {
    storyState.detailTab = d.mdTab;
    renderAuditDynamic();
    return;
  }
  if (d.mdClaim !== undefined) {
    storyState.claimIdx = Number(d.mdClaim);
    storyState.evCode = null;
    storyState.retractCode = null;
    renderAuditDynamic();
    return;
  }
  if (d.mdEv) {
    storyState.evCode = d.mdEv;
    storyState.retractCode = null;
    renderAuditDynamic();
    return;
  }
  if (d.mdRetract !== undefined) {
    storyState.retractCode =
      !d.mdRetract || storyState.retractCode === d.mdRetract ? null : d.mdRetract;
    renderAuditDynamic();
    return;
  }
  if (d.macroTab) {
    storyState.macroMode = d.macroTab;
    const host = $('#ca-macro-host');
    if (host) host.innerHTML = renderMacroInner();
    return;
  }
  if ('macroTable' in d) {
    storyState.macroTable = !storyState.macroTable;
    const host = $('#ca-macro-host');
    if (host) host.innerHTML = renderMacroInner();
    return;
  }
  if (d.ecoFilter) {
    storyState.ecoFilter = d.ecoFilter;
    document.querySelectorAll('[data-eco-filter]').forEach((b) => {
      b.setAttribute('aria-pressed', String(b.dataset.ecoFilter === d.ecoFilter));
    });
    const host = $('#ca-eco-host');
    if (host) host.innerHTML = renderEcoCards();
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
