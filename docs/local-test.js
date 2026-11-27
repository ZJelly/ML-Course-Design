const list = document.querySelector('#record-list');
const detail = document.querySelector('#record-detail');
const search = document.querySelector('#record-search');
const count = document.querySelector('#record-count');
let runs = [];
let filter = 'all';
let activeId = '';
let systemPrompt = '';

const labels = { answered: '已回答', partial: '部分回答', refused: '拒答', error: '校验失败' };
const element = (tag, className, value) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== undefined) node.textContent = value;
  return node;
};

function section(number, title) {
  const box = element('section', 'detail-section');
  box.append(element('p', 'eyebrow', number), element('h3', '', title));
  detail.append(box);
  return box;
}

function renderDetail(row) {
  activeId = row.id;
  history.replaceState(null, '', `#${row.id}`);
  detail.replaceChildren();
  const top = element('div', 'detail-top');
  top.append(element('span', 'record-id', `${row.id} / ${row.type}`), element('span', `badge ${row.status}`, labels[row.status] || row.status));
  detail.append(top, element('h2', 'detail-question', row.question));
  const metrics = element('div', 'detail-metrics');
  metrics.append(element('span', '', `检索 ${row.retrieval_s.toFixed(3)} 秒`), element('span', '', `总耗时 ${row.total_s.toFixed(3)} 秒`), element('span', '', `入选 ${row.selected.length} 段`));
  detail.append(metrics);

  const retrieved = section('01 / 检索', '入选的证据位置');
  retrieved.append(element('p', 'detail-note', '本机 BM25 与 BGE 检索、RRF 融合后的候选。此页保留首次测试的定位信息和模型引用原句，可打开对应 PDF 核对。'));
  const sources = element('ol', 'source-list');
  for (const hit of row.selected) {
    const li = element('li');
    const pdf = element('a', '', `${hit.name} · PDF 第 ${hit.page} 页 ↗`);
    pdf.href = `./sources/${encodeURIComponent(hit.name)}#page=${hit.page}`;
    pdf.target = '_blank'; pdf.rel = 'noopener';
    li.append(pdf);
    li.append(element('small', '', `子段 ${hit.id}`));
    sources.append(li);
  }
  retrieved.append(sources);
  const coverage = row.point_hits.selected;
  if (coverage.length) retrieved.append(element('p', 'coverage', `标注要点被选入：${coverage.filter(Boolean).length}/${coverage.length}。这不代表模型回答正确。`));

  const generated = section('02 / Qwen 输出', '程序最终展示的回答');
  generated.append(element('div', `output ${row.status}`, row.error || row.answer || '无输出'));
  if (row.missing.length) generated.append(element('p', 'detail-note', `未确认：${row.missing.join('；')}`));
  if (row.status === 'error') generated.append(element('p', 'detail-note', '模型输出未通过原句校验，程序丢弃了该回答。'));

  const cited = section('03 / 引文检查', '实际引用的短原句');
  if (!row.claims.length) cited.append(element('p', 'detail-note', '本题没有通过校验的引用结论。'));
  for (const claim of row.claims) {
    const card = element('div', 'claim');
    card.append(element('p', 'claim-text', claim.text), element('blockquote', '', claim.quote));
    card.append(element('small', '', `${claim.source.name} · PDF 第 ${claim.source.page} 页 · 父段 ${claim.source.id}`));
    cited.append(card);
  }
  if (row.id === 'N18') cited.append(element('p', 'caution', '复核发现：本题两条结论的引文并不支持相应事实。原句匹配通过，不代表语义正确。'));

  const prompt = section('04 / 生成约束', '当前项目的 Qwen 系统提示词');
  prompt.append(element('p', 'detail-note', '提示词取自当前 qa.py。首次冻结运行的代码版本见仓库记录；模型实际接收的用户消息还包含该题选中的完整父段。'));
  const disclosure = element('details', 'prompt-box');
  disclosure.append(element('summary', '', '展开系统提示词'), element('pre', '', systemPrompt));
  prompt.append(disclosure);
  for (const button of list.querySelectorAll('button')) button.setAttribute('aria-current', button.dataset.id === row.id ? 'true' : 'false');
}

function renderList() {
  const term = search.value.trim().toLowerCase();
  const visible = runs.filter((row) => (filter === 'all' || row.status === filter) &&
    `${row.id} ${row.question}`.toLowerCase().includes(term));
  list.replaceChildren();
  count.textContent = `冻结首次运行 · ${runs.length} 题 · 当前显示 ${visible.length} 题`;
  if (!visible.length) list.append(element('p', 'empty', '没有匹配的已运行题目。任意新题需在本机运行。'));
  for (const row of visible) {
    const button = element('button', 'record-item');
    button.type = 'button';
    button.dataset.id = row.id;
    button.setAttribute('aria-current', row.id === activeId ? 'true' : 'false');
    button.append(element('span', 'record-item-meta', `${row.id} · ${labels[row.status]}`), element('strong', '', row.question));
    button.addEventListener('click', () => renderDetail(row));
    list.append(button);
  }
}

search.addEventListener('input', renderList);
for (const button of document.querySelectorAll('[data-filter]')) button.addEventListener('click', () => {
  filter = button.dataset.filter;
  for (const option of document.querySelectorAll('[data-filter]')) option.setAttribute('aria-pressed', String(option === button));
  renderList();
});

if (location.hostname.endsWith('.github.io')) {
  const owner = location.hostname.split('.')[0], repo = location.pathname.split('/')[1];
  document.querySelector('#run-link').href = `https://github.com/${owner}/${repo}#readme`;
}

Promise.all([
  fetch('./runs.json').then((response) => { if (!response.ok) throw new Error('运行记录读取失败'); return response.json(); }),
  fetch('./qwen-prompt.txt').then((response) => { if (!response.ok) throw new Error('提示词读取失败'); return response.text(); }),
]).then(([data, prompt]) => {
  if (data.kind !== 'frozen-holdout-first-run' || data.runs.length !== 30) throw new Error('运行记录格式不符');
  runs = data.runs;
  systemPrompt = prompt.trim();
  const requested = location.hash.slice(1);
  renderDetail(runs.find((row) => row.id === requested) || runs[0]);
  renderList();
}).catch((error) => {
  count.textContent = error.message;
  detail.textContent = '无法展示运行记录，请检查页面数据文件。';
});
