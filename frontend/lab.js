// Only aggregate scores live in the repository. The local build can add reviewed examples.
const bench = stats.benchmark;
const labGroups = { D: '完整 Agent', E1: '单轮大模型', E2: 'BM25 + 大模型' };
const labCodes = Object.keys(labGroups);
const labTotal = Object.values(bench.actions).reduce((a, b) => a + b, 0);
const labScore = (n) => (typeof n === 'number' ? (n * 100).toFixed(2) + '%' : '—');
const labNum = (n) => n.toLocaleString('en-US');
const labCount = (code, p) => bench.groups[code].counts[p.index - 1];
const labName = (code) => `<span class="lab-code">${code}</span>${labGroups[code]}`;
const labMethods = {
  action: '引用用途',
  evidence: '用途与证据',
};
const labTabs = {
  compare: '系统对照',
  errors: '误差分析',
  loss: '证据可靠性',
  modules: '模块实验',
  review: '人工审计',
};
const labMetricText = {
  f1: 'F1 综合精确率与召回率。每条预测和每条共识最多各匹配一次。',
  precision: '精确率表示系统输出的主张中，有多少与小组共识匹配。',
  recall: '召回率表示 37 条共识主张中，系统找到了多少。',
};
let labMetric = 'f1';

function labPage() {
  const [, part, sub] = location.hash.split('/');
  const active = ['search', 'judgment'].includes(part)
    ? 'modules'
    : Object.hasOwn(labTabs, part)
      ? part
      : 'compare';
  const tabsHtml = Object.entries(labTabs)
    .map(
      ([key, name], i) =>
        `<a href="#lab/${key}" ${key === active ? 'aria-current="page"' : ''}><span>0${i + 1}</span>${name}</a>`,
    )
    .join('');
  const pages = {
    compare: scoreOverview,
    errors: () => errorExplorer(sub),
    loss: () => moduleExperiment('loss') + replayPanel(),
    modules: () => {
      const chosen = part === 'judgment' || sub === 'judgment' ? 'judgment' : 'search';
      return (
        `<div class="lab-switch">${[
          ['search', '自主检索与翻页'],
          ['judgment', '评价归属与复核'],
        ]
          .map(
            ([id, name]) =>
              `<a href="#lab/modules/${id}" ${chosen === id ? 'aria-current="page"' : ''}>${name}</a>`,
          )
          .join('')}</div>` + moduleExperiment(chosen)
      );
    },
    review: reviewPanel,
  };
  return `<div class="lab">${scopeHead('实验评测', '各实验独立统计 · 正式调研 45 篇与锁定评测 27 篇分开计算')}
    <div role="navigation" class="trial-menu" aria-label="评测模块">${tabsHtml}</div>
    <section class="card research-panel trial lab-${active}">${pages[active]()}</section></div>`;
}

function labTable(title, header, rows) {
  return `<details><summary>${title}</summary>${table(header, rows)}</details>`;
}

function scoreOverview() {
  return `<div class="lab-lead"><div>
    <div class="lab-kicker">三组系统对照 &nbsp; / &nbsp; ${esc(bench.model_name)}</div>
    <h2>引用用途识别与原文对齐</h2>
    <p>锁定 <b>${stats.blind_total}</b> 篇，<b>${stats.blind_readable}</b> 篇可读，按小组确认的 <b>${labTotal}</b> 条主张评分。其余 ${stats.blind_total - stats.blind_readable} 篇只计覆盖损失。</p>
    </div><a class="lab-jump" href="#lab/review">查看评分规则 ${icon('right', 16)}</a></div>
  <div class="lab-hero">
    <div class="lab-plot">
      <div class="lab-row"><div class="lab-legend"><span>引用用途</span><span>用途与证据</span></div>
      <div role="group" class="lab-switch" aria-label="选择对照指标">${[
        ['f1', 'F1'],
        ['precision', '精确率'],
        ['recall', '召回率'],
      ]
        .map(
          ([key, name]) =>
            `<button data-lab-metric="${key}" aria-pressed="${key === labMetric}">${name}</button>`,
        )
        .join('')}</div></div>
      <div aria-live="polite" id="lab-chart">${labChart()}</div>
    </div>
    <aside class="lab-insight">${labInsight()}
    </aside>
  </div>
  <h3>阅读范围与调用成本</h3>
  <div class="lab-cost">${labCodes
    .map((c) => {
      const g = bench.groups[c];
      const text = {
        D: '核查书目，检索全文并复核',
        E1: '元数据与首页前 1,200 个字符',
        E2: '检索排名前 5 的段落，不绑定书目',
      }[c];
      return `<div><b>${labName(c)}</b><span>${text}</span><span>${g.calls} 次请求</span><strong>${labNum(g.tokens)} Token</strong><span>整篇漏报 ${g.missed} / 18</span></div>`;
    })
    .join('')}</div>
  <p>三组使用同一模型，但阅读范围、工具、复核流程和预算不同。差异反映整套配置的表现。整篇漏报指有共识主张却未输出任何主张。</p>
  ${labTable(
    '精确率、召回率与 F1 明细',
    ['系统', '匹配要求', '命中', '误报', '漏报', '精确率', '召回率', 'F1'],
    labCodes.flatMap((c) =>
      ['action', 'evidence'].map((k) => {
        const v = bench.groups[c][k];
        return [
          labGroups[c],
          labMethods[k],
          v.tp,
          v.fp,
          v.fn,
          labScore(v.precision),
          labScore(v.recall),
          labScore(v.f1),
        ];
      }),
    ),
  )}
  <details><summary>按引用用途查看 F1</summary>
    ${table(
      ['用途', '共识主张', ...Object.values(labGroups)],
      Object.entries(bench.actions)
        .sort((a, b) => b[1] - a[1])
        .map(([a, n]) => [
          flowLabels.claims[a],
          n,
          ...labCodes.map((c) => labScore(bench.groups[c].by_action[a])),
        ]),
    )}
    <p>“—”表示该组没有此类预测，精确率与 F1 无定义。采用、扩展、资源复用各仅 1 条，样本较少。</p>
  </details>
  <details><summary>运行记录与复验口径</summary>
  <p>2026 年 12 月 20 日，致远一号 · ${esc(bench.model_name)}，温度 ${bench.temperature}，代码版本 ${esc(bench.git_commit)}。三组预测冻结后才与共识配对。原始指标与额外回放复验分列。</p>
  ${table(
    ['组别', '运行 ID', '预测 SHA-256 前 12 位'],
    labCodes.map((c) => [c, bench.groups[c].study, bench.groups[c].frozen.slice(0, 12)]),
  )}
  <a class="lab-jump" href="#lab/loss">查看回放复验 ${icon('right', 15)}</a></details>`;
}

function labInsight() {
  const d = bench.groups.D,
    b = bench.groups.E2;
  const gains = ((d.evidence[labMetric] - b.evidence[labMetric]) * 100).toFixed(2);
  const metric = { f1: 'F1', precision: '精确率', recall: '召回率' }[labMetric];
  return `
      <div>完整 Agent &nbsp; / &nbsp; 证据对齐 ${metric}</div>
      <strong>${labScore(d.evidence[labMetric])}</strong>
      <p>输出 ${d.action.tp + d.action.fp} 条主张，${d.action.tp} 条用途匹配，其中 ${d.evidence.tp} 条也找到了相符的原文。</p>
      <p>比 BM25 组高 <b>${gains}</b> 个百分点，Token 用量约为其 <b>${(d.tokens / b.tokens).toFixed(1)}</b> 倍。</p>
      <a href="#lab/errors/20">查看 DIN-SQL 漏报案例 ${icon('arrow', 18)}</a>
`;
}

function labChart() {
  return `<div class="lab-scale" aria-hidden="true"><div>${[0, 25, 50, 75, 100].map((v) => `<span>${v}%</span>`).join('')}</div></div>
  ${labCodes
    .map(
      (c) => `<div class="lab-track"><div><b>${labGroups[c]}</b><small>${c}</small></div>
    <div class="lab-bars">${['action', 'evidence']
      .map((key) => {
        const v = bench.groups[c][key][labMetric];
        return `<div><i style="--fraction:${v}"></i><b><span class="sr">${labMethods[key]}</span>${labScore(v)}</b></div>`;
      })
      .join('')}</div></div>`,
    )
    .join('')}
  <p>${labMetricText[labMetric]}</p>`;
}

function replayPanel() {
  return `<div class="lab-separator"></div><div class="lab-kicker">锁定评测 &nbsp; / &nbsp; ${stats.blind_readable} 篇可读论文</div>
    <h2>能定位原文，也要核对它支持什么</h2>
    <p>单轮组的 19 条引文均可定位，但没有一条同时对齐用途和共识原文。复验要求预测证据能在指定版本按页码和字符区间回放，再按原分母重新配对。</p>
    ${table(
      ['组别', '正文可定位', '证据命中', '回放后命中', '证据 F1', '复验 F1'],
      labCodes.map((c) => {
        const g = bench.groups[c];
        return [
          labGroups[c],
          g.located + ' / ' + (g.action.tp + g.action.fp),
          g.evidence.tp,
          g.strict.tp,
          labScore(g.evidence.f1),
          labScore(g.strict.f1),
        ];
      }),
    )}
    <p>BM25 在第 23 篇用省略号拼接了两处文字。文本包含匹配通过，但无法定位为同一段连续原文。</p>
    <a class="lab-jump" href="#lab/errors/23">核对 Proton 的引文 ${icon('right', 16)}</a>`;
}

function reviewPanel() {
  const audit = stats.review;
  return `<div class="lab-kicker">锁定评测 &nbsp; / &nbsp; 小组共识定稿</div>
    <h2>${labTotal} 条共识主张，待仲裁 0 条</h2>
    <p>三位组员核对了 AI 辅助整理的审计稿，合并保存一份共识。未收集三份独立盲标原稿，不计算标注者间一致性。</p>
    <div class="outcomes">${[
      ['19 / 27', '锁定材料可读 · 70.4%'],
      ['18 / 19', '可读且有确认主张'],
      ['8 篇', '覆盖损失 · 不作负例'],
    ]
      .map(([n, t]) => `<div><b>${n}</b><span>${t}</span></div>`)
      .join('')}</div>
    <h3>如何处理边界案例</h3>
    <p>第 8 篇可读，但无法确认目标引用，记 0 条。第 20 篇 DIN-SQL 在第 3 页点名 LGESQL 并给出作者年份，计 1 条中性背景引用，书目仍未核实。</p>
    <div class="links"><a href="#lab/errors/8">查看第 8 篇</a><a href="#lab/errors/20">查看 DIN-SQL 仲裁</a><a href="#lab/errors/16/missing">查看覆盖损失</a></div>
    ${audit ? `<h3>审计稿的原文核验</h3><p>锁定 PDF 的文件哈希一致。核对 ${audit.pages} 个原页，${audit.matched} / ${audit.excerpts} 段摘录经规范化后匹配。摘录包括辅助线索，一条主张可以涉及多段原文。</p>` : ''}
    <h3>用途判定与计分规则</h3>
    <p>同一篇论文可以有多个用途。用途评分在篇内按相同类别一对一匹配。证据对齐还要匹配引文，有有效页码时核对页码。分数按所有主张合计后计算。</p>
    <p>单独使用数据资源归为资源复用。只提到某方法或将其用作基线，都不能据此认定方法采用。第 9 篇有一条主张无法确认组件改动程度，整体细粒度 F1 不适用。</p>
    ${table(['用途', ...Object.keys(bench.actions).map((k) => flowLabels.claims[k])], [['共识数量', ...Object.values(bench.actions)]])}`;
}

function ecosystemPage() {
  const eco = stats.ecosystem_summary || {};
  const total = eco.total_links_extracted ?? result.repos.length;
  const official = eco.official_artifacts_count ?? 0;
  const community = eco.community_derivatives_count ?? 0;
  const excluded = eco.excluded_upstream_count ?? 0;
  const kept = official + community || result.repos.length;
  return (
    scopeHead('开源生态', '开源调查与正式论文样本分开统计') +
    `<section class="card research-panel trial"><a class="lab-jump" href="#formal">${icon('left', 16)} 返回调研总览</a>
    <h2>从 ${total} 条链接中筛出 ${kept} 条开源线索</h2>
    <p>保留 ${official} 个官方项目和 ${community} 条社区线索，排除 ${excluded} 条上游依赖。仓库活动不能证明已有产业使用。</p>
    ${result.repos.map((r) => `<article class="lab-repo">${link(r.url, esc(r.repo_id))}<small>${esc(r.category_zh)}　${esc(r.metrics_summary)}</small><p>${esc(r.rationale_zh)}</p></article>`).join('')}</section>`
  );
}

const labFilters = {
  all: ['全部论文', () => true],
  missed: ['Agent 漏报', (p) => labCount('D', p)?.[0] > labCount('D', p)?.[2]],
  extra: ['Agent 误报', (p) => labCount('D', p)?.[1] > labCount('D', p)?.[2]],
  evidence: ['Agent 证据偏差', (p) => labCount('D', p)?.[2] > labCount('D', p)?.[3]],
  missing: ['覆盖损失', (p) => p.status !== 'ok'],
};
const labExample = {
  20: [
    '锁定版第 3 页点名 LGESQL 并给出作者年份，按中性背景引用计 1 条。文末没有参考文献表。',
    '书目核验未通过，系统放弃判断，漏掉第 3 页的背景引用。',
    '摘要比较两类方法，不能据此认定作者直接比较了 LGESQL。',
    '检索找到了第 3 页的原句，结构化标签却将背景介绍记为实验对比。',
  ],
  23: [
    '同篇既有方法改造、实验对比，也有错误分析。各自按不同的原文依据计分。',
    '部分性能对照和错误分析没有单独识别。',
    '仅有首页信息，未能对齐共识中的原文。',
    'PetType 的引文用省略号拼接。文本匹配通过，原页连续区间复验未通过。',
  ],
};
let labSources = [];

function labQuotes(paper, quotes) {
  return quotes
    .map((q) => {
      const page = q.page ? '第 ' + q.page + ' 页' : '缺少页码';
      const btn = paper.pages?.[q.page]
        ? `<button class="lab-jump" data-lab-source="${labSources.push([paper, q]) - 1}">查看原页 · ${page} ${icon('arrow', 14)}</button>`
        : page;
      return `<div class="lab-quote"><div>${btn} ${q.status === '已定位' ? '' : esc(q.status)}</div><blockquote lang="en">${esc(q.quote)}</blockquote></div>`;
    })
    .join('');
}

function casePanel(paper) {
  labSources = [];
  const n = paper.index;
  const head = `<div class="lab-kicker">锁定样本 ${String(n).padStart(2, '0')} &nbsp; / &nbsp; ${esc(workNames(paper.work))}</div>
    <h2>${esc(paper.title)}</h2>`;
  if (paper.status !== 'ok')
    return (
      head +
      `<p>${esc(paper.status === 'parse_failed' ? '正文解析失败' : missing[paper.status] || paper.status)}。三组均未读取此篇。仅保留在材料覆盖分母中，引用用途未知。</p>
    <a class="lab-jump" href="#lab/review">查看覆盖口径 ${icon('right', 15)}</a>`
    );
  const total = labCount('D', paper)[0];
  const example = labExample[n];
  const consensus = `<div class="lab-gold">
      <b>小组共识 · ${total} 条</b>
      <p>${esc(paper.reason || example?.[0] || '此版本仅展示配对数量。')}</p>
      ${(paper.units || [])
        .map(
          (
            u,
          ) => `<details ${total === 1 ? 'open' : ''}><summary>${esc(u.id)}　${esc(flowLabels.claims[u.action])} · ${esc(u.obj)}</summary>
        ${labQuotes(paper, u.quotes)}<p>${esc(u.why)}</p></details>`,
        )
        .join('')}
    </div>`;
  const predictions = labCodes
    .map((c, i) => {
      const [, count, hit, evidence] = labCount(c, paper);
      const wrong = count - hit,
        missed = total - hit;
      const flags = [
        wrong && '误报 ' + wrong,
        missed && '漏报 ' + missed,
        hit - evidence && '证据偏差 ' + (hit - evidence),
      ].filter(Boolean);
      return `<article><b>${labName(c)}</b>
      <div class="lab-status ${flags.length ? 'flagged' : ''}">${flags.join(' · ') || (total ? '全部对齐' : '均无主张')}</div>
      <small>预测 ${count}　用途命中 ${hit}　证据命中 ${evidence}</small>
      ${example?.[i + 1] ? `<p>${example[i + 1]}</p>` : ''}
      ${(paper.predictions?.[c] || [])
        .map(
          (
            item,
            j,
          ) => `<details><summary>${j + 1}. ${esc(flowLabels.claims[item.action])} · ${item.match ? '对齐 ' + esc(item.match) : '未对齐'}</summary>
        <p>${esc(item.text)}</p>${labQuotes(paper, item.quotes)}</details>`,
        )
        .join('')}
      </article>`;
    })
    .join('');
  return (
    head +
    consensus +
    `<div class="lab-cases">${predictions}</div>
    <p>误报与漏报按篇内用途匹配计数。证据偏差指用途命中数与证据命中数之差。${paper.predictions ? '展开记录可查看用途与证据的联合配对。' : '汇总版未加载逐条预测和共识原文。'}</p>`
  );
}

function errorExplorer(index) {
  const requested = location.hash.split('/')[3];
  const filter = Object.hasOwn(labFilters, requested) ? requested : 'all';
  const list = result.labPapers.filter(labFilters[filter][1]);
  const selected = list.find((p) => p.index === Number(index || 20)) || list[0];
  const pos = list.indexOf(selected);
  const jump = (delta, text, ico) =>
    `<button aria-label="${text}" data-lab-paper="${list[pos + delta]?.index || ''}" ${list[pos + delta] ? '' : 'disabled'}>${icon(ico, 18)}</button>`;
  return `<div class="lab-tools">
      <select id="lab-filter" aria-label="筛选评测论文">${Object.entries(labFilters)
        .map(
          ([k, [name, fn]]) =>
            `<option value="${k}" ${filter === k ? 'selected' : ''}>${name} (${result.labPapers.filter(fn).length})</option>`,
        )
        .join('')}</select>
      <select id="lab-paper" aria-label="选择评测论文">${list.map((p) => `<option value="${p.index}" ${selected === p ? 'selected' : ''}>${p.index}. ${esc(p.title)}</option>`).join('')}</select>
      <div>${jump(-1, '上一篇评测论文', 'left')}<span>${pos + 1} / ${list.length}</span>${jump(1, '下一篇评测论文', 'right')}</div></div>
    ${selected ? casePanel(selected) : '<p>没有符合条件的论文，请切换筛选条件。</p>'}`;
}

function labGo(index, filter) {
  location.hash = 'lab/errors/' + index + (filter === 'all' ? '' : '/' + filter);
}
document.addEventListener('change', (e) => {
  if (e.target.id === 'lab-filter') {
    const key = e.target.value;
    labGo(result.labPapers.find(labFilters[key][1])?.index || 0, key);
  }
  if (e.target.id === 'lab-paper') labGo(e.target.value, $('#lab-filter').value);
});
document.addEventListener('click', (e) => {
  const target = e.target.closest('button');
  if (!target) return;
  const { labMetric: key, labSource: src, labPaper: index } = target.dataset;
  if (key) {
    labMetric = key;
    for (const el of document.querySelectorAll('[data-lab-metric]'))
      el.setAttribute('aria-pressed', String(el === target));
    $('#lab-chart').innerHTML = labChart();
    $('.lab-insight').innerHTML = labInsight();
  }
  if (index) labGo(index, $('#lab-filter').value);
  if (src !== undefined) {
    const [p, q] = labSources[Number(src)];
    const view = { page: q.page, image: 'data:image/jpeg;base64,' + p.pages[q.page], rects: q.rects };
    modal(
      '锁定原页 · 样本 ' + p.index,
      `<div class="read-image lab-preview">${pagePreview(view, 'eager')}</div>
      <p>${q.rects.length ? '黄色为摘录定位提示，请结合原页上下文核查。' : '未找到唯一高亮位置，请对照原页核查。'}</p><blockquote>${esc(q.quote)}</blockquote>`,
    );
  }
});
