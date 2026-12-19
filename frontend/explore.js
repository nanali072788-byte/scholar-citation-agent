// Reader-facing stages group the recorded actions. Preserve their exact order in the log.
function investigation(r, events) {
  const selected = paperKey(r);
  const cases = {
    E082: '综述评价',
    E113: '方法改造',
    E110: '局部采用',
    E116: '数据生成',
    E001: '背景提及',
    E019: '基线比较',
  };
  const lead = Object.keys(cases).map((code) => rowFor(keysByCode.get(code)));
  const samples = lead.filter((x) => x.k === r.k);
  const absent = studies.find((x) => x.k === r.k && x.access !== 'ok');
  const options = studies.filter((x) => x.k === r.k);
  const choose = (x, label) =>
    `<a href="#agent/${x.wid}" ${x.wid === r.wid ? 'aria-current="true"' : ''}>${esc(label)}</a>`;
  const log = events
    .map(
      (
        ev,
      ) => `<li><b>操作 #${ev.sequence} · ${esc(acts[ev.action]?.[0] || ev.action)}</b>　${ev.source === 'model' ? '模型' : '规则'}<p>${esc(acts[ev.action]?.[1])}</p>
 <code>${esc(ev.action)}　${esc(ev.reason)}</code>${ev.gap ? `<p>${esc(ev.gap)}</p>` : ''}
 ${ev.cost?.prompt_tokens ? `<small>输入 ${ev.cost.prompt_tokens.toLocaleString()} · 输出 ${ev.cost.completion_tokens.toLocaleString()} tokens</small>` : ''}</li>`,
    )
    .join('');
  return `<section class="card inquiry">
 <div class="choose-work"><div role="group" aria-label="代表作">${groups.map((g, k) => choose(k === r.k ? r : lead.find((x) => x.k === k), g.name)).join('')}</div>
 <label>施引论文<select id="agent-select">${options.map((x) => `<option value="${x.wid}" ${r.wid === x.wid ? 'selected' : ''}>${esc(x.title)}</option>`).join('')}</select></label></div>
 <div class="quick-cases"><span>典型案例</span>${samples.map((x) => choose(x, cases[codeOf(paperKey(x))])).join('')}${absent ? choose(absent, '未获全文') : ''}</div>
 <div class="case-header"><h2>${esc(r.title)}</h2>${btn('论文详情', 'study', r.wid, 'quiet')}</div>
 <div class="walk">
 <div class="walk-path" role="group" aria-label="核查步骤">
 ${(selected
   ? [
       ['核对文献', '确认引用对象'],
       ['阅读原文', events.some((e) => e.action === 'read_pages') ? '扩读上下文' : '定位引用段落'],
       [
         '查看判断',
         events.some((e) => e.action === 'l4_falsification') ? '追踪复核结果' : '核对引用用途',
       ],
     ]
   : [
       ['检查来源', '查看全文获取情况'],
       ['停止核查', '保留用途未知'],
     ]
 )
   .map(
     ([title, detail], i) =>
       `<button data-stage="${i}" aria-controls="walk-panel"><span>${title}<small>${detail}</small></span>${icon('right', 16)}</button>`,
   )
   .join('')}
 </div>
 <div id="walk-panel" aria-live="polite"></div>
 </div>
 <details class="operation-log"><summary>原始操作记录 · ${events.length} 条</summary>
 <p># 表示本次调研中所有论文共用的操作序号。E 开头的编号对应证据表中的一条材料。</p>
 <ol>${log}</ol></details></section>`;
}

function evidenceLink(k) {
  const e = records[k];
  return readLink(
    k,
    `${types[e.kind] || '材料'}${e.page ? ' · 第 ' + e.page + ' 页' : ''} · ${codeOf(k)}`,
    'proof-link',
  );
}

function bindInvestigation(r) {
  $('#agent-select').onchange = (e) => (location.hash = 'agent/' + e.target.value);
  const path = [...document.querySelectorAll('.walk-path button')];
  const box = $('#walk-panel');
  const keys = bodyKeys(r);
  const ref = idsOf(r).find((k) => records[k].kind === 'reference_entry');
  const [, , step, code] = location.hash.split('/');
  let key = paperKey(r);
  if (keys.includes(keysByCode.get(code))) key = keysByCode.get(code);
  let phase = step === 'start' ? 0 : step === 'read' ? 1 : path.length - 1;
  let withdrawn = false;
  const next = () =>
    phase < path.length - 1
      ? `<button class="primary" data-forward>${path[phase + 1].querySelector('span').firstChild.textContent} ${icon('arrow', 16)}</button>`
      : '';
  function content() {
    if (!key) {
      const reason = {
        no_link: '已收集的书目信息中缺少可用的全文链接。',
        unsupported_source: '全文所在平台超出了本次调研允许的下载范围。',
        download_failed: '下载请求未能取得可核查的原文。',
      }[r.access];
      return `<h3>${phase ? '引用用途仍未知' : esc(missing[r.access])}</h3><p>${esc(reason)}${phase ? '这篇论文仍计入抽样总数，无法判断它是否采用或评价了 ' + esc(r.target) + '。' : ''}</p>
   <div class="proof-actions">${link('https://openalex.org/' + r.wid, '查看书目记录')}${next()}</div>
   <details><summary>查看获取记录</summary>${accessNote(r)}</details>`;
    }
    if (phase === 0) {
      return `<h3>这篇论文引用了哪项工作？</h3>
   <p>${r.extra ? '这篇论文来自补查样本。' : '这篇论文来自初次抽样。'}Agent 核对参考文献，确认文中引用指向 ${esc(r.target)}。</p>
   ${ref ? `<blockquote>${esc(records[ref].quote)}</blockquote>` : ''}
   <div class="proof-actions">${ref ? evidenceLink(ref) : ''}${link(groups[r.k].seed.pdf_url, r.target + ' 原论文')}${next()}</div>
   ${r.extra ? `<details><summary>为什么补查？</summary><p>${esc(stats.works[r.k].reason)}</p></details>` : ''}`;
    }
    const rec = records[key],
      code = codeOf(key);
    const note = highlights.find((x) => x.code === code);
    const claims = r.claims.filter((c) => supports(c).includes(key));
    const kinds = [...new Set(claims.map((c) => purpose[c.action] || c.action))];
    const reviewed = claims.some((c) => c.review.length);
    const limiting = claims.some((c) => c.limiting_evidence_ids.includes(key));
    const explanation = note?.why || claims.map(readingText).join(' ');
    const verdict =
      {
        E082: '这句话没有单独肯定 F5-TTS',
        E110: '只沿用了采样策略',
        E113: '改造 F5-TTS 用于实验',
        E019: '用 LGESQL 作基线比较',
        E001: '提到 HIS 的研究背景',
        E116: '用模型生成数据',
      }[code] || kinds.join('、');
    const quote = note && rec.quote.includes(note.quote) ? quoteText(key) : esc(rec.quote);
    const contextual = code === 'E082' && phase === 1;
    const contextView = contextual
      ? `<details class="phrase-context"><summary>只看评价短语，能判断它在夸谁吗？</summary>
       <blockquote lang="en">“${esc(note.focus)}”</blockquote><p>短语省略了评价对象。对照上方完整句子，主语是 <b>Flow-based models</b>，括号里的两项工作都是例子。</p></details>`
      : '';
    const labelFor = (k) =>
      r.claims.some((c) => c.limiting_evidence_ids.includes(k))
        ? '限定条件'
        : [
            ...new Set(
              r.claims.filter((c) => supports(c).includes(k)).map((c) => purpose[c.action] || c.action),
            ),
          ].join('、');
    const navigation =
      keys.length > 1
        ? `<label class="passages">切换原文<select id="passage">${keys.map((k) => `<option value="${codeOf(k)}" ${key === k ? 'selected' : ''}>第 ${records[k].page} 页 · ${codeOf(k)} · ${esc(labelFor(k))}</option>`).join('')}</select></label>`
        : '';
    const loss = rec.loss;
    return `<div class="stage-head"><small>${limiting ? '限定条件' : phase === 1 ? '后续论文正文' : reviewed ? '证据复核' : '引用判断'}</small>${navigation}</div>
   <h3>${withdrawn ? '哪些结论会受影响？' : phase === 1 ? `原文怎样提到 ${esc(r.target)}？` : esc(verdict)}</h3>
   ${
     withdrawn
       ? `<div class="lost"><b>暂时移除证据 ${code}</b><p>根据本次撤证实验，${loss.withdrawn_claim_ids.length} 条判断、${loss.withdrawn_attribution_ids.length} 条署名归因和 ${loss.withdrawn_report_item_ids.length} 条报告内容需要撤回。</p>${code === 'E082' ? '<p>关于这句话的背景引用判断将失去支持。同篇论文中另有证据的对比判断仍保留。</p>' : ''}</div>`
       : `<blockquote lang="en">${code === 'E082' && phase === 2 ? quote.replace('Flow-based models', '<mark>Flow-based models</mark>') : quote}</blockquote>
   ${phase === 2 ? `<p>${esc(explanation)}</p>` : contextView}`
   }
   <div class="proof-actions">
   ${withdrawn ? '' : readLink(key, `查看第 ${rec.page} 页原文 · ${code}`, 'proof-link')}
   ${next()}
   ${phase === 2 && loss ? `<button class="quiet" data-test-loss>${withdrawn ? '恢复证据' : '如果缺少这条证据？'}</button>` : ''}
   </div>
   ${phase === 2 && r.people.length ? `<details><summary>共同署名与身份依据</summary>${r.people.map((p) => `<p>${esc(p.person_name)} · ${esc(p.honor)}</p><div class="proof-actions">${p.evidence_ids.map(evidenceLink).join('')}</div>`).join('')}</details>` : ''}`;
  }
  function show(i, remember = true) {
    phase = i;
    if (remember) {
      const segment = i === 0 ? 'start' : i === 1 && key ? 'read' : 'decision';
      history.replaceState(null, '', `#agent/${r.wid}/${segment}${i && key ? '/' + codeOf(key) : ''}`);
    }
    path.forEach((b, n) => {
      b.setAttribute('aria-pressed', n === phase);
      b.classList.toggle('traversed', n < phase);
    });
    box.innerHTML = `<div class="stage-result">${content()}</div>`;
  }
  path.forEach(
    (b, i) =>
      (b.onclick = () => {
        withdrawn = false;
        show(i);
      }),
  );
  box.onchange = (e) => {
    if (e.target.id !== 'passage') return;
    key = keysByCode.get(e.target.value);
    withdrawn = false;
    show(phase);
    $('#passage').focus({ preventScroll: true });
  };
  box.onclick = (e) => {
    if (e.target.closest('[data-forward]')) {
      show(phase + 1);
      path[phase].focus({ preventScroll: true });
    }
    if (e.target.closest('[data-test-loss]')) {
      withdrawn = !withdrawn;
      show(phase);
      box.querySelector('[data-test-loss]').focus({ preventScroll: true });
    }
  };
  show(phase, false);
}

// A recorded investigation stays bound to the adjacent paper. A live job, when
// available, gets a separate status line and never changes this evidence.
function activitySteps(r, key) {
  const ref = idsOf(r).find((k) => records[k].kind === 'reference_entry');
  const description =
    highlights.find((h) => h.code === codeOf(key))?.why ||
    readingText(r.claims.find((c) => supports(c).includes(key)));
  const events = run.events.filter((e) => e.edge_id === r.edge_id);
  return events.map((e) => {
    switch (e.action) {
      case 'bind_target_reference':
        return [
          'book',
          '核对书目',
          '确认引用 ' + r.target,
          '参考文献中的条目与代表作匹配。',
          ref ? [ref] : [],
        ];
      case 'search_paper':
        return [
          'search',
          '检索正文',
          '查找引用上下文',
          '在施引论文中检索相关段落，核对作者如何提到这项工作。',
          [key],
        ];
      case 'read_pages':
        return [
          'reader',
          '扩读原页',
          '继续核查上下文',
          '在检索结果之外继续阅读论文页面，核对引用对象与适用范围。',
          [key],
        ];
      case 'submit_findings':
        return [
          'file',
          '提交判断',
          '整理引用依据',
          '本篇最终记录了 ' + r.claims.length + ' 条判断。' + description,
          [key],
        ];
      case 'l4_falsification': {
        const claim = r.claims.find((c) => e.reason.includes('claim=' + c.claim_id + ' '));
        const k = claim ? paperKey(r, claim) : key;
        const review = claim?.review.find((v) => e.reason.includes(v.gate_action));
        const decision = {
          l4_evaluation_gate_downgrade: '评价降为中性',
          l4_evaluation_approved: '保留明确评价',
          l4_evaluation_confirmed_none: '未确认独立评价',
        }[review?.gate_action];
        const reason =
          review?.gate_action === 'l4_evaluation_approved' && review.evaluation_phrase_verbatim
            ? '原文用 “' +
              review.evaluation_phrase_verbatim +
              '” 评价 ' +
              review.evaluated_subject +
              '。'
            : highlights.find((h) => h.code === codeOf(k))?.why ||
              (claim ? readingText(claim) : '核对原文能否支持针对目标工作的判断。');
        return ['audit', '复核证据', decision || '核查评价对象', reason, [k]];
      }
      case 'online_honor_verification': {
        const people = r.people.filter((p) => isEligible(r, p));
        return [
          'scholars',
          '核验身份',
          people.map((p) => p.person_name).join('、') || '查证学者荣誉',
          people.length
            ? people.map((p) => p.person_name + '（' + p.honor + '）在这篇论文中共同署名。').join('')
            : '查找作者的公开荣誉记录，本篇未计入已核实的 Fellow 署名。',
          people.flatMap((p) =>
            p.evidence_ids.filter((k) => ['byline', 'honor'].includes(records[k].kind)),
          ),
        ];
      }
      default:
        return ['agent', '检查材料', acts[e.action]?.[0] || '核对材料', acts[e.action]?.[1] || '', []];
    }
  });
}
function eventStream() {
  const r = rowFor(activeKey);
  const steps = activitySteps(r, activeKey);
  const review = steps.findIndex((s) => s[0] === 'audit');
  const current = review < 0 ? steps.length - 1 : review;
  const name = highlights.find(h=>h.code===codeOf(activeKey))?.name || r.title.split(':')[0];
  const papers = portfolios.flat();
  return `<div class="run-feed">
 <div class="now-running" role="status" hidden></div>
 <div class="run-caption"><span>已完成 · ${steps.length} 步</span><label>${esc(r.target)}<span> / </span><b title="${esc(r.title)}">${esc(name)}</b>${icon('chevron', 14)}
 <select id="feed-paper" aria-label="切换核查论文">${papers.map((x) => `<option value="${x.wid}" ${x === r ? 'selected' : ''}>${x.target} / ${esc(x.title)}</option>`).join('')}</select></label></div>
 <ol class="run-steps">${steps
   .map(
     ([symbol, title, summary, body, refs], i) => `<li style="--order:${i}">
 <button data-event-step="${i}" aria-expanded="${i === current}" aria-controls="progress-note-${i}">
 <span class="action-icon">${icon(symbol, 17)}</span><strong>${esc(title)}</strong><span class="step-result">${esc(summary)}</span>${icon('chevron', 15)}</button>
 <div id="progress-note-${i}" class="step-note" ${i === current ? '' : 'hidden'}><p>${esc(body)}</p><div>${refs.map(evidenceLink).join('')}</div></div>
 </li>`,
   )
   .join('')}</ol>
 </div>
 <div class="flow-foot"><span>${r.extra ? '补查' : '初查'} · ${bodyKeys(r).length} 处正文证据</span><a href="#agent/${r.wid}/decision/${codeOf(activeKey)}">查看完整决策 ${icon('right', 14)}</a></div>`;
}
document.addEventListener('change', (e) => {
  if (e.target.id !== 'feed-paper') return;
  const r = studies.find((x) => x.wid === e.target.value);
  displayExample(paperKey(r));
  $('#feed-paper').focus({ preventScroll: true });
});
document.addEventListener('click', (e) => {
  const button = e.target.closest('[data-event-step]');
  if (!button) return;
  const expand = button.getAttribute('aria-expanded') !== 'true';
  for (const b of document.querySelectorAll('[data-event-step]')) {
    const open = b === button && expand;
    b.setAttribute('aria-expanded', open);
    document.getElementById(b.getAttribute('aria-controls')).hidden = !open;
  }
});

// This loop only reads the local service while the stream tab is visible.
if (location.protocol === 'http:' && location.hostname === '127.0.0.1') {
  let watching;
  async function updateLive(node) {
    if (!node.isConnected || node !== watching) return;
    try {
      const s = await (await fetch('/api/status', { cache: 'no-store' })).json();
      node.hidden = !(s.busy && s.action === 'live');
      if (!node.hidden) {
        const p = s.progress || {};
        const title =
          {
            scholar_compiler: '确认学者',
            contribution_extractor: '提取贡献',
            lead_selector: '筛选引用',
            explorer: '阅读原文',
            l4_verifier: '复核判断',
            report_synthesizer: '生成报告',
          }[p.last?.role] || '调研中';
        const text = `工作台实时任务 · ${title}${p.total ? ' · 已处理 ' + p.done + ' / ' + p.total + ' 篇' : ''}`;
        if (node.textContent !== text) node.innerHTML = `<a href="/studio#new">${esc(text)}</a>`;
      }
    } catch {
      node.hidden = true;
    }
    if (node.isConnected) setTimeout(() => updateLive(node), node.hidden ? 4500 : 1500);
  }
  new MutationObserver(() => {
    const node = $('.now-running');
    if (node === watching) return;
    watching = node;
    if (node) updateLive(node);
  }).observe($('#main'), { childList: true, subtree: true });
}
