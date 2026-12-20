const result = JSON.parse($('#formalData').textContent);
const { stats, rows: studies, evidence: records } = result;
const purpose = {
  adopt: '采用方法',
  extend: '扩展方法',
  reuse_resource: '复用资源',
  compare: '比较',
  background: '背景',
  mention: '提及',
};
const types = {
  reference_entry: '参考条目',
  body: '正文',
  date: '版本日期',
  work_contribution: '代表作贡献',
  byline: '论文署名',
  honor: '荣誉来源',
};
const missing = {
  no_link: '无全文链接',
  unsupported_source: '来源暂不支持',
  download_failed: '下载失败',
};
const overlap = {
  no_overlap_found: '未发现作者重合',
  self_citation: '自引',
  coauthor_overlap: '合著者重合',
};
const cap = studies.find((r) => r.wid === 'W7164819714');
const state = { target: '', kind: '', query: '' };
const supports = (a) => [...new Set(a.support_sets.flat().concat(a.limiting_evidence_ids))];
// Presentation helper. Keep the original claim text intact in exports.
function readingText(c) {
  return c.text;
}
const idsOf = (r) => [
  ...new Set([...r.dates, ...r.claims.flatMap(supports), ...r.people.flatMap((a) => a.evidence_ids)]),
];
const papersMatching = () =>
  studies.filter((r) => {
    const q = state.query.trim().toLowerCase();
    return (
      (!state.target || state.target === r.target) &&
      (!state.kind ||
        ({
          used: r.used,
          tier12: r.tier12,
          otherBound: r.binding === 'bound' && !r.tier12,
          bound: r.binding === 'bound',
          strictUse:
            r.tier12 && r.chronology === 'strict_post_publication' && r.overlap === 'no_overlap_found',
          notedUse: r.tier12 && r.notable,
          downgraded: r.claims.some((a) =>
            a.review.some((v) => v.gate_action === 'l4_evaluation_gate_downgrade'),
          ),
          unknown: r.access !== 'ok',
          ...Object.fromEntries(Object.keys(missing).map((k) => [k, r.access === k])),
          notable: r.notable,
          extra: r.extra,
          positive: r.positive,
        }[state.kind] ??
          r.claims.some((a) => a.action === state.kind))) &&
      (!q ||
        [
          r.title,
          r.wid,
          ...r.authors,
          ...r.claims.map((a) => a.text),
          ...idsOf(r).flatMap((k) => [records[k].display_id, records[k].quote]),
        ]
          .join(' ')
          .toLowerCase()
          .includes(q))
    );
  });
function picklist(key, title, items) {
  return `<label class="select"><select aria-label="${title}" id="f-${key}"><option value="">${title}</option>${Object.entries(
    items,
  )
    .map(
      ([k, v]) => `<option value="${esc(k)}" ${state[key] === k ? 'selected' : ''}>${esc(v)}</option>`,
    )
    .join('')}</select>${icon('chevron', 15)}</label>`;
}
function showFormal() {
  if (tab === 'lab') {
    $('#main').innerHTML = labPage();
    return;
  }
  $('#main').innerHTML = `${opening()}
 <section class="card library" id="formal-list" tabindex="-1" aria-label="施引论文筛选结果"><div class="bar"><h2>施引论文 <small id="f-count" aria-live="polite"></small></h2>
 <div class="tools"><label class="search">${icon('search', 17)}<input type="search" id="f-query" aria-label="搜索正式样本" name="papers" autocomplete="off" placeholder="搜索论文、作者或 E 编号…" value="${esc(state.query)}"></label>
 ${picklist('target', '全部代表作', Object.fromEntries(stats.works.map((w) => [w.name, w.name])))}
 ${picklist('kind', '全部结果', { tier12: '一、二档正向（使用/复用/好评）', used: '实质使用或资源复用', strictUse: '严格独立一、二档（发表后且无重合）', bound: '已核实引用', otherBound: '其他已核实（对比/背景/提及）', notedUse: '一、二档且有知名学者参与', downgraded: '复核后评价降级', positive: '明确正面评价', notable: '知名学者参与（排除自引）', extra: '补查样本', unknown: '未获全文', ...missing, ...purpose })}
 ${btn('重置', 'resetformal', '', 'quiet')}</div></div><div id="f-results"></div></section>`;
  for (const key of Object.keys(state))
    $('#f-' + key).oninput = (e) => {
      state[key] = e.target.value;
      showList();
      setFlowFocus();
    };
  showList();
  setFlowFocus();
}
function showList() {
  const list = papersMatching();
  const claims = list.flatMap((r) => r.claims);
  const matched = Object.hasOwn(purpose, state.kind)
    ? claims.filter((c) => c.action === state.kind).length
    : claims.length;
  $('#f-count').textContent =
    `${list.length} 篇 · ${matched} 条${matched === claims.length ? '' : '匹配'}主张`;
  $('#f-results').innerHTML = list.length
    ? `<div class="index-grid index-heading"><span>论文与年份</span><span>被引代表作</span><span>引用用途</span><span>正文证据</span></div>${list.map(paperLine).join('')}`
    : `<div class="empty">没有符合条件的论文。${btn('清空筛选', 'resetformal', '', 'outline')}</div>`;
}
function evCard(key, limiting = false) {
  const a = records[key];
  const url = sourceURL(a);
  return `<article><div class="pair"><b>${esc(a.display_id)}　${limiting ? '限定证据 · ' : ''}${types[a.kind]}</b>${link(url, a.page ? '第 ' + a.page + ' 页' : '来源')}</div>
 <blockquote>${esc(a.quote)}</blockquote><div class="links">${readLink(key, a.kind === 'work_contribution' ? '查看代表作原文' : a.page ? '对照原文' : '查看来源记录')} </div><div class="pair"><small>${esc(a.version_id)}</small>${btn('模拟撤证', 'removeone', key, 'quiet')}</div></article>`;
}
let activeStudy = null;
function reviewNote(a) {
  return a.review
    .map((v) => {
      const decision = {
        l4_evaluation_gate_downgrade: '评价降为中性',
        l4_evaluation_approved: '保留明确评价',
        l4_evaluation_confirmed_none: '没有独立评价',
      }[v.gate_action];
      return `<details class="f-trace" ${v.evaluation_phrase_verbatim ? 'open' : ''}><summary>模型复核 · ${esc(decision)}</summary>
 ${v.evaluation_phrase_verbatim ? `<p>评价对象　${esc(v.evaluated_subject)}<br>原文措辞　“${esc(v.evaluation_phrase_verbatim)}”</p>` : ''}
 <p>${esc(v.reason)}</p></details>`;
    })
    .join('');
}
function showStudy(wid) {
  const r = studies.find((z) => z.wid === wid);
  activeStudy = r;
  modal(
    '论文与证据',
    `<div class="meta">${label(r.k)} ${esc(wid)} · ${r.extra ? '补查' : '初选'}</div><h3>${esc(r.title)}</h3><p>${esc(r.authors.join(', '))}</p>
 <p>${esc(r.versions.join(', '))} · ${r.chronology === 'strict_post_publication' ? '晚于正式发表' : '仅确认晚于预印本'} · ${overlap[r.overlap]}</p>
 <div class="links">${link(groups[r.k].seed.pdf_url, r.target + ' 原论文')}${bodyKeys(r).length ? readLink(bodyKeys(r)[0], '施引原文 · ' + bodyKeys(r).length + ' 处', 'primary') : ''}<a href="#agent/${wid}">Agent 过程</a>${link('https://openalex.org/' + wid, '书目来源')}${r.dates.map((k) => readLink(k, '版本依据 ' + codeOf(k))).join('')}</div>
 <details class="f-trace" ><summary>运行记录 · ${r.trace.length} 步</summary>${r.trace.map((ev) => `<p><b>#${ev.sequence}　${ev.source === 'model' ? '模型' : '规则'} · ${esc(ev.action)}</b><br>${esc(ev.reason)}</p>`).join('') || '本条没有独立事件记录。'}</details>
 ${accessNote(r)}
 ${r.claims
   .map(
     (
       a,
       i,
     ) => `<h4>主张 ${i + 1}　${purpose[a.action]} · ${a.sentiment === 'positive' ? '正面评价' : '中性'}</h4><p>${esc(readingText(a))}</p><small>${esc(a.claim_id)}</small>${reviewNote(a)}
 ${supports(a)
   .sort((x, y) => Number(records[y].kind === 'body') - Number(records[x].kind === 'body'))
   .map((k) => evCard(k, a.limiting_evidence_ids.includes(k)))
   .join('')}`,
   )
   .join('')}
 ${r.people.map((a) => `<h4>${esc(a.person_name)} · ${esc(a.honor)} ${esc(a.awarded_at)}</h4><p>${a.temporal_relation === 'prior_or_concurrent' ? '同期或更早获得荣誉。' : '在该版本之后获得荣誉，不能回溯。'}</p>${a.evidence_ids.map((k) => evCard(k)).join('')}`).join('')}`,
  );
}
function simulate(key) {
  const ev = records[key],
    loss = ev.loss;
  const n = loss.withdrawn_claim_ids.length,
    m = loss.withdrawn_attribution_ids.length,
    items = loss.withdrawn_report_item_ids;
  modal(
    '单条撤证回放',
    `<h3>移除 ${esc(ev.display_id)} · ${types[ev.kind]}</h3><blockquote>${esc(ev.quote)}</blockquote>
 <div class="f-loss"><b>${n} 条主张</b><b>${m} 条署名归因</b><b>${items.length} 条报告内容</b></div>
 <p>以上为撤回数量。每次从完整快照独立移除一条证据，复用已验证的撤证记录。原始文件保持不变。</p>
 ${activeStudy === cap ? `<div class="f-buttons">${btn('移除正文 E113', 'simulate', '[E113]', 'outline')}${btn('移除荣誉 E187', 'simulate', '[E187]', 'outline')}</div>` : ''}
 <h4>受影响的报告内容</h4>${items.map((id) => `<article><small>${esc(id)}</small><p>${esc(result.items[id])}</p></article>`).join('')}
 ${btn('恢复并返回论文', 'study', activeStudy.wid, 'primary')}`,
  );
}
function table(head, rows) {
  return `<div class="f-scroll"><table><thead><tr>${head.map((v) => '<th>' + esc(v) + '</th>').join('')}</tr></thead><tbody>${rows.map((row) => '<tr>' + row.map((v) => '<td>' + esc(v) + '</td>').join('') + '</tr>').join('')}</tbody></table></div>`;
}
function plan() {
  const extraTotal = studies.filter((r) => r.extra).length;
  const extraBound = studies.filter((r) => r.extra && r.binding === 'bound').length;
  modal(
    '分层抽样与动态补查',
    `<h3>每篇代表作初选 12 篇，随后各补查 3 篇</h3>
 <p>候选池仍有未核实的贡献线索。系统依照剩余线索和预算追加了 ${extraTotal} 篇，随后 ${extraBound} 篇取得全文并核实引用。</p>
 ${table(
   ['代表作', '召回', '去重', '初选', '补查', '已绑定'],
   stats.works.map((w) => [
     w.name,
     w.recalled_candidates,
     w.deduplicated_pool,
     w.selected_initial,
     w.selected_supplement,
     w.reference_bound,
   ]),
 )}
 ${stats.works
   .map(
     (w, k) =>
       `<article><b>${w.name}</b><p>${esc(w.reason)}</p>${studies
         .filter((r) => r.extra && r.k === k)
         .map((r) =>
           btn(
             esc(r.title) + ' · ' + (missing[r.access] || r.claims.length + ' 条主张'),
             'study',
             r.wid,
             'yearItem',
           ),
         )
         .join('')}</article>`,
   )
   .join('')}
 <p>记录来源为 selection.json 中的 sampling_plans。补查是一项规则决策，模型逐篇阅读的动作另见运行记录。</p>`,
  );
}
function labPage() {
  const a = stats.arms,
    review = stats.review;
  const panels = {
    search: '找回原文',
    judgment: '评价归属',
    loss: '撤证检查',
    review: '人工审计',
    ecosystem: '开源线索',
  };
  const selected = location.hash.split('/')[1];
  const current = Object.hasOwn(panels, selected) ? selected : 'search';
  const metric = (number, label) => `<div><b>${number}</b><span>${label}</span></div>`;
  const lead = (title, insight) => `<h2>${title}</h2><p class="takeaway">${insight}</p>`;
  const eco = stats.ecosystem_summary || {};
  const oneHopRet = result.one_hop?.retraction;
  const regHnt = studies.find((r) => r.wid === 'W4296415390');
  const regHntKey = regHnt ? bodyKeys(regHnt)[0] : null;
  const main = {
    search:
      () => `${lead('开放检索后，多找到了 1 篇论文的关键证据', '同样四篇论文，比较三种阅读方式。测试时人为隐藏了 RegHNT 的附录，观察系统能否主动找回关键句。')}
 <div class="outcomes">${a.map((arm, i) => metric(arm.effective_evidence_recovered_count + ' / 4', ['仅看初始材料', '允许检索与翻页', '再提示阅读缺口'][i])).join('')}</div>
 <h3>RegHNT 第 11 页的关键句</h3><p>RegHNT 最初只提供前 9 页。受限组只找到参考条目。另外两组检索全文，在第 11 页附录 B 找到与 LGESQL 相关的设计启发句。</p>
 ${regHntKey ? `<blockquote lang="en">“${esc(records[regHntKey].quote)}”</blockquote><div class="links">${readLink(regHntKey, '核对第 11 页 · ' + codeOf(regHntKey), 'primary')}</div>` : '<p class="takeaway">该消融实验使用独立冻结实验记录，RegHNT 未在 V3.2 正式 45 篇抽样名单内，下表展示四篇消融对照结果。</p>'}
 <p>该对照表明开放全文检索与翻页工具能找回初始上下文截断区之外的关键引用证据。</p>
 <details class="experiment-cases"><summary>查看四篇论文的逐篇结果</summary>${table(
   ['施引论文', '预期证据页', '受限', '开放工具', '开放工具与反馈'],
   stats.recovery.map((item) => [
     { W4399175046: 'CodeS', W7164819714: 'CapSpeech', W4296415390: 'RegHNT', W7163894534: 'VoxCPM2' }[
       item.wid
     ] || item.title,
     item.pages.join('、'),
     ...item.recovered.map((hit) => (hit ? '找到' : '未找到')),
   ]),
 )}
 <p>只统计是否找回实验指定的证据，不代表该论文全部引用判断都正确。</p></details>
 <details><summary>模型调用与成本</summary>${table(
   [
     '实验条件',
     '找回证据的案例',
     '归因错误',
     '其余 3 篇探索调用',
     '平均轮数',
     '输入 token',
     '输出 token',
   ],
   a.map((v, i) => [
     ['受限', '开放工具', '开放工具与反馈'][i],
     v.effective_evidence_recovered_count + '/4',
     v.attribution_errors_total,
     v.redundant_tool_calls_on_normal_samples,
     v.mean_rounds_all_4_cases,
     v.prompt_tokens.toLocaleString('en-US'),
     v.completion_tokens.toLocaleString('en-US'),
   ]),
 )}
 <p>加入反馈后比只开放工具少用 ${((1 - a[2].prompt_tokens / a[1].prompt_tokens) * 100).toFixed(1)}% 输入 token。实验也改变了提示词，无法单独估计工具的作用。</p></details>`,
    judgment:
      () => `${lead('只把明确指向目标论文的主观评价算作正面评价', '同一句话可能评价一整类模型，或仅陈述既往排行榜 SOTA 分数。异构独立复核会撤回误归给单篇论文或非主观评价的判断。')}
 <h3>不同设置下保留的正面评价条数</h3>
 ${table(
   ['样本', '无复核', '旧提示词', '独立模型复核'],
   [
     ['开发诊断 · 3 篇', ...stats.l4.dev_diagnostic],
     ['高风险回归 · 6 篇', ...stats.l4.extended_high_risk_regression],
   ],
 )}

 <p>两组分别发布 3 条和 17 条主张。表中是其中明确评价目标论文的数量，不能用多少判断哪个设置更准确。</p>
 <h3>V3.2 实例 · S2SQL（W4221161254）</h3>
 <p>原文第 4 页称 LGESQL + ELECTRA 为当时的 SOTA 基线模型并列出准确率。异构 L4 复核判定该措辞属于既往榜单客观事实，将其降为中性对比。</p>
 <div class="links">${readLink(keysByCode.get('E020'), '查看 E020 原文', 'primary')}<a href="#agent/W4221161254">回看复核决定 ${icon('right', 16)}</a></div>
 <details><summary>两篇容易混淆的论文 · 定向回归</summary>${stats.targeted.map((r, i) => `<article><b>${i === 0 ? '设计启发与方法采用' : '综述作者与第三方系统'}</b>${r.claims.map((c) => `<p>${esc(c.statement_zh)}</p><small>${purpose[c.action]} · 第 ${esc(c.pages.join('、'))} 页 · ${esc(r.wid)}</small>`).join('')}</article>`).join('')}</details>`,
    loss: () => `${lead('逐条撤证后，系统撤回了所有失去依据的结论', '每次只撤回一条记录，再从原始快照开始下一次检查。系统输出与按证据依赖关系单独复算的结果一致。')}
 <div class="outcomes">${metric(stats.retractions, '正式证据逐条撤证') + metric(stats.claims, '关联同版本正文与书目的主张') + metric(verifiedCount, '本机已核验的 PDF 字符区间') + (oneHopRet ? metric(oneHopRet.triggers_fired + ' / ' + oneHopRet.results_tested, '独立探索撤证触发') : '')}</div>
 <h3>用 CapSpeech 比较两次撤证</h3><p>移除正文 E113，相关方法扩展判断失去依据。移除荣誉 E187，受影响的是学者署名归因和对应报告条目。</p>
 <div class="f-buttons">${btn('撤回正文 E113', 'simulate', '[E113]', 'primary')}${btn('撤回荣誉 E187', 'simulate', '[E187]', 'outline')}</div>
 <p>这个实验检验证据与结论的关联是否正确，不能证明模型读懂了每一句话。</p>`,
    review:
      () => `${lead(review ? review.matched + ' / ' + review.excerpts + ' 段摘录可回查到原页' : '锁定材料中有 ' + stats.blind_readable + ' 篇可读', '审计样本与正式调查分开统计。核验范围包括 PDF 版本、页码和摘录文字。')}
 <div class="outcomes">${metric(stats.blind_readable + ' / ' + stats.blind_total, '可读论文') + metric(((100 * stats.blind_readable) / stats.blind_total).toFixed(1) + '%', '材料覆盖率') + metric(stats.blind_total - stats.blind_readable, '覆盖损失')}</div>
 ${
   review
     ? `<h3>人工审计 · 原页核验</h3>
 <p>${review.readable} 份 PDF 的文件哈希与锁定清单一致。共检查 ${review.pages} 个原页，${review.matched} / ${review.excerpts} 段摘录可在对应页匹配。比对时统一大小写、空格、连字符和表格分隔符。</p>
 <p>${review.judgments} 组判断中有 ${review.pending} 组待仲裁，另有 ${review.unbound} 篇可读论文未能绑定目标引用。下表不含待仲裁项。</p>
 <details><summary>查看复核稿中的 ${Object.values(review.actions).reduce((n, v) => n + v, 0)} 组判断</summary>${table(
   ['引用用途', '记录数'],
   Object.entries(review.actions).map(([k, n]) => [flowLabels.claims[k], n]),
 )}</details>`
     : ''
 }
 `,
    ecosystem: () =>
      `${lead(`${eco.total_links_extracted ?? result.repos.length} 条链接中有 ${(eco.official_artifacts_count ?? 0) + (eco.community_derivatives_count ?? 0)} 条值得跟进`, `保留 ${eco.official_artifacts_count ?? 0} 个官方项目、${eco.community_derivatives_count ?? 0} 条社区线索，排除 ${eco.excluded_upstream_count ?? 0} 条上游依赖。仓库活动不能证明已有产业使用。`)}${result.repos.map((r) => `<article>${link(r.url, esc(r.repo_id))}<small>${esc(r.category_zh)}　${esc(r.metrics_summary)}</small><p>${esc(r.rationale_zh)}</p></article>`).join('')}`,
  };
  return (
    scopeHead('实验评测', '分项结果 · 各实验样本单独统计') +
    `<div class="trial-menu">${Object.entries(panels)
      .map(
        ([id, name]) =>
          `<a href="#lab/${id}" ${current === id ? 'aria-current="page"' : ''}>${name}</a>`,
      )
      .join('')}</div>
 <section class="card research-panel trial">${main[current]()}</section>`
  );
}

function exportFormal() {
  const list = papersMatching();
  modal(
    '导出正式数据',
    tab === 'lab'
      ? btn('评测汇总 JSON', 'fdownload', 'metrics', 'primary')
      : `<p>当前筛选共有 ${list.length} 篇。导出包含匹配论文的全部主张。</p>${list.length ? `<div class="f-buttons">${btn('论文与证据 JSON', 'fdownload', 'json', 'primary')}${btn('论文汇总 CSV', 'fdownload', 'csv', 'outline')}</div>` : '请调整筛选条件。'}`,
  );
}
function downloadFormal(kind) {
  const list = papersMatching(),
    csv = kind === 'csv';
  const cell = (v) =>
    '"' +
    String(v ?? '')
      .replace(/^(\s*[=+@-])/, "'$1")
      .replaceAll('"', '""') +
    '"';
  const text = csv
    ? '\uFEFF' +
      [
        ['代表作', '施引 ID', '标题', '状态', '主张数', '用途', '证据编号'],
        ...list.map((r) => [
          r.target,
          r.wid,
          r.title,
          r.access,
          r.claims.length,
          r.claims.map((a) => purpose[a.action]).join('/'),
          idsOf(r)
            .map((k) => records[k].display_id)
            .join(' '),
        ]),
      ]
        .map((row) => row.map(cell).join(','))
        .join('\r\n')
    : JSON.stringify(
        kind === 'metrics'
          ? stats
          : {
              snapshot: stats.snapshot,
              rows: list,
              evidence: Object.fromEntries(
                [...new Set(list.flatMap(idsOf))].map((k) => [k, records[k]]),
              ),
            },
        null,
        2,
      );
  const a = document.createElement('a');
  a.href = URL.createObjectURL(
    new Blob([text], { type: csv ? 'text/csv;charset=utf-8' : 'application/json' }),
  );
  a.download = 'CiteAtlas-' + (kind === 'metrics' ? 'metrics' : 'formal') + (csv ? '.csv' : '.json');
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  detail.close();
}
document.addEventListener('click', (e) => {
  const d = e.target.closest('button')?.dataset;
  if (!d) return;
  if ('plan' in d) plan();
  if ('gaps' in d) showGaps();
  if (d.study) showStudy(d.study);
  if (d.simulate) {
    activeStudy = cap;
    simulate(Object.keys(records).find((k) => records[k].display_id === d.simulate));
  }
  if (d.removeone) simulate(d.removeone);
  if (d.fdownload) downloadFormal(d.fdownload);
  if ('resetformal' in d || d.target) {
    Object.assign(state, { kind: '', target: d.target || '', query: '' });
    if (d.target) activeKey = paperKey(portfolios[groups.findIndex((g) => g.name === d.target)][0]);
    showFormal();
    $('#formal-list').focus({ preventScroll: true });
    $('#formal-list').scrollIntoView({ block: 'start' });
  }
});

function accessNote(r) {
  if (!missing[r.access]) return '';
  const reason = {
    no_link: '已有元数据未提供可用的公开全文链接。',
    unsupported_source: '来源不在项目允许的下载范围内，未改用其他网站。',
    download_failed:
      '原始运行停止原因　' +
      esc(r.trace.find((e) => e.action === 'acquire_unavailable')?.reason || '下载请求失败'),
  }[r.access];
  const attempts = (r.retries || [])
    .map((e) => {
      const outcome =
        {
          payload_too_large: '超过 ' + esc(e.limit) + ' MiB，下载器按上限停止',
          ok:
            e.identity === 'confirmed' ? '文件身份通过，书目绑定 ' + esc(e.binding) : '尚未确认文件身份',
          invalid_pdf_response: '响应内容不是 PDF',
          download_failed: '下载失败',
        }[e.status] || esc(e.status);
      return `<p>${esc(e.date)} 原链接复查　${e.http ? 'HTTP ' + esc(e.http) + ' · ' : ''}${outcome}</p>`;
    })
    .join('');
  return `<p>${reason}</p>${attempts}<small>冻结运行中用途未知，未当作负例。后续复查不改写原统计。</small>`;
}

const failureLabels = {
  no_authorized_open_pdf_link: '缺少授权开放 PDF 链接',
  non_open_or_paywalled_source_url: '非开放或付费墙来源',
  download_failed: '下载失败',
};
const litTypeLabels = {
  research: '研究论文',
  survey: '综述文献',
  monograph: '专著/书籍',
};

function showGaps() {
  const acq = result.acquisition || {};
  const failEntries = Object.entries(acq.failure_reasons || {});
  const litEntries = Object.entries(acq.literature_types || {});
  modal(
    '全文缺失与获取分布',
    `<p>只统计正式 45 篇样本。文件下载、身份核验、书目绑定和引用用途判断分别记录。</p>
    ${litEntries.length ? `<p><strong>正式样本类型分布</strong>：${litEntries.map(([k, n]) => `${litTypeLabels[k] || k} ${n} 篇`).join(' · ')}${acq.formal_attempts ? `（共记录 ${acq.formal_attempts} 次正式获取尝试）` : ''}。</p>` : ''}
    ${failEntries.length ? `<p><strong>未获全文原因分布</strong>：${failEntries.map(([k, n]) => `${failureLabels[k] || k} ${n} 篇`).join(' · ')}。</p>` : ''}
    ${Object.entries(missing)
      .map(([key, name]) => {
        const subset = studies.filter((r) => r.access === key);
        return `<h4>${name} · ${subset.length} 篇</h4>${subset.map((r) => `<article>${label(r.k)}<h4>${esc(r.title)}</h4>${accessNote(r)}<a href="#agent/${r.wid}">查看 Agent 记录</a></article>`).join('')}`;
      })
      .join('')}`,
  );
}
