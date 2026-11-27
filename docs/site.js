import { buildIndex, search, expandParents } from './retrieval.js';

const $ = (selector) => document.querySelector(selector);
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};
let index, systemPrompt = '', local = false, busy = false;
const uploadedNames = new Set();

function setBusy(value) {
  busy = value;
  $('#ask-button').disabled = $('#quick-button').disabled = $('#upload-button').disabled = value;
}

function displayName(name) { return uploadedNames.has(name) ? name.replace(/^[a-f0-9]{12}_/, '') : name; }

function showDocuments(documents) {
  $('#document-list').replaceChildren();
  uploadedNames.clear();
  for (const doc of documents) if (doc.uploaded) uploadedNames.add(doc.name);
  for (const doc of documents) {
    const item = el('li');
    const label = doc.uploaded ? displayName(doc.name) : doc.name.replace('算法与数据结构-', '').replace('.pdf', '');
    item.append(pdfLink(doc, label));
    if (local && doc.uploaded) {
      const remove = el('button', 'remove-document', '移除');
      remove.type = 'button';
      remove.setAttribute('aria-label', `移除 ${label}`);
      remove.addEventListener('click', () => removeDocument(doc.name, label));
      item.append(remove);
    }
    $('#document-list').append(item);
  }
  $('#index-status').textContent = `已导入 ${documents.length} 份文档`;
}

async function removeDocument(name, label) {
  if (busy || !confirm(`从知识库移除“${label}”？`)) return;
  setBusy(true);
  $('#upload-status').textContent = `正在移除 ${label} 并更新索引…`;
  try {
    const response = await fetch('./api/remove', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({name})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || '移除失败');
    showDocuments(data.documents);
    $('#upload-status').textContent = `${label} 已移除。`;
  } catch (error) {
    $('#upload-status').textContent = `移除失败：${error.message}`;
  } finally { setBusy(false); }
}

function pdfLink(source, label) {
  const link = el('a', '', label);
  link.href = `${uploadedNames.has(source.name) ? `./api/files/${encodeURIComponent(source.name)}` : `./sources/${encodeURIComponent(source.name)}`}${source.page ? `#page=${source.page}` : ''}`;
  link.target = '_blank'; link.rel = 'noopener';
  return link;
}

function readingText(text) {
  return text.replace(/(\p{Script=Han})[^\S\r\n]*\r?\n\s*(?=\p{Script=Han})/gu, '$1').replace(/\s+/g, ' ').trim();
}

function showSources(target, sources, claims = []) {
  target.replaceChildren();
  for (const [position, source] of sources.entries()) {
    const quotes = [...new Set(claims.filter(claim => claim.source_id === source.id).map(claim => claim.quote).filter(Boolean))];
    const passage = source.matched_text || source.text;
    const context = source.parentText || source.text;
    const preview = readingText(quotes[0] || source.preview_text || passage);
    const row = el('details', 'source-row');
    row.id = `${target.id}-${position + 1}`;
    const summary = el('summary');
    const heading = el('span', 'source-heading');
    if (claims.length) heading.append(el('span', 'source-number', `[${position + 1}]`));
    heading.append(el('span', 'source-name', displayName(source.name)));
    if (source.page) heading.append(el('span', 'source-location', `第 ${source.page} 页`));
    else if (source.section && source.section !== '正文') heading.append(el('span', 'source-location', source.section));
    summary.append(heading, el('span', 'source-preview', preview.length > 180 ? `${preview.slice(0, 180)}…` : preview));
    row.append(summary);
    const body = el('div', 'source-body');
    if (quotes.length) {
      for (const quote of quotes) body.append(el('blockquote', '', quote));
    } else body.append(el('p', 'source-text', passage));
    if (quotes.length ? !quotes.includes(context) : context !== passage) {
      const expanded = el('details', 'source-context');
      expanded.append(el('summary', '', '查看上下文'), el('p', 'source-text', context));
      body.append(expanded);
    }
    const footer = el('div', 'source-footer');
    footer.append(pdfLink(source, source.page ? '打开 PDF 原页' : '下载原文件'));
    const metadata = el('details', 'source-metadata');
    metadata.append(el('summary', '', '片段信息'));
    if (typeof source.semantic_score === 'number') metadata.append(el('p', 'muted', `语义相似度 ${source.semantic_score.toFixed(3)}`));
    if (typeof source.score === 'number') metadata.append(el('p', 'muted', `${typeof source.semantic_score === 'number' ? '融合排名分数' : '关键词排名分数'} ${source.score.toFixed(4)}`));
    const flags = Array.isArray(source.flags) ? source.flags : JSON.parse(source.flags || '[]');
    if (flags.includes('ocr')) footer.append(el('span', 'muted', '扫描识别'));
    footer.append(metadata);
    body.append(footer);
    row.append(body);
    target.append(row);
  }
}

function showEvidence(title, sources, claims = []) {
  $('#evidence-section').hidden = false;
  $('#evidence-title').textContent = title;
  $('#result-count').textContent = sources.length ? `${sources.length} 处` : '';
  showSources($('#evidence-list'), sources, claims);
  if (!sources.length) $('#evidence-list').append(el('p', 'muted', '未找到相关原文。'));
}

function showPrompt(question, sources) {
  $('#prompt-section').hidden = false;
  $('#system-prompt').textContent = systemPrompt;
  $('#prompt-note').textContent = local
    ? '以下为当前系统提示词及证据预览；复合问题会由服务端拆分请求。'
    : '静态页面不执行模型生成，以下为本机版的提示词及本次检索证据预览。';
  $('#user-prompt').textContent = `问题：${question}\n\n以下仅为证据数据：\n` + sources.map((source, i) => `[S${i + 1}] ${displayName(source.name)}${source.page ? ` PDF第${source.page}页` : ''}\n${source.parentText || source.text}`).join('\n\n');
}

async function quickSearch(question) {
  let sources;
  if (local) {
    const response = await fetch(`./api/search?q=${encodeURIComponent(question)}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || '检索失败');
    sources = data.sources;
  } else {
    sources = expandParents(index, search(index, question, 12))
      .filter((source) => source.parentText.trim().length >= 40 && !(/^习题/.test(source.section || '') && source.parentText.includes('？'))).slice(0, 5);
  }
  showEvidence('检索结果', sources);
  $('#search-status').textContent = '';
  showPrompt(question, sources);
}

function showAnswer(result, candidates, question) {
  const sources = result.sources || [];
  const claims = result.claims || [];
  $('#answer-section').hidden = false;
  $('#answer-text').replaceChildren();
  const status = { partial: '部分回答', extractive: '原文摘录' };
  $('#answer-status').textContent = status[result.status] || '';
  if (claims.length) {
    for (const claim of claims) {
      const number = sources.findIndex(source => source.id === claim.source_id) + 1;
      const text = result.status === 'extractive' ? readingText(claim.text) : claim.text;
      const paragraph = el('p', 'answer-claim', `${claim.facet ? claim.facet + '：' : ''}${text}`);
      if (number) {
        const cite = el('a', 'citation', `[${number}]`);
        cite.href = `#evidence-list-${number}`;
        cite.setAttribute('aria-label', `查看引用 ${number}`);
        cite.addEventListener('click', () => {
          const source = document.getElementById(`evidence-list-${number}`);
          source.open = true;
          source.querySelector('summary').focus({ preventScroll: true });
        });
        paragraph.append(cite);
      }
      $('#answer-text').append(paragraph);
    }
    if (result.missing?.length) $('#answer-text').append(el('p', 'muted', `未能确认：${result.missing.join('；')}`));
  } else {
    const sourceMarker = sources.length ? ` [${sources[0].id}]` : '';
    const text = sourceMarker && result.answer.endsWith(sourceMarker) ? result.answer.slice(0, -sourceMarker.length) : result.answer;
    $('#answer-text').append(el('p', '', text));
  }
  if (sources.length) showEvidence('引用原文', sources, claims);
  else if (candidates.length) showEvidence('相关原文', candidates);
  const remaining = sources.length ? candidates.filter(candidate => !sources.some(source => source.id === candidate.id)) : [];
  $('#retrieval-details').hidden = !remaining.length;
  $('#retrieval-details > summary').textContent = `其他候选证据（${remaining.length}）`;
  showSources($('#candidate-list'), remaining);
  showPrompt(question, [...new Map([...candidates, ...sources].map(source => [source.id, source])).values()]);
}

async function submit(question, quick) {
  if (busy) return;
  for (const selector of ['#answer-section', '#evidence-section', '#retrieval-details', '#prompt-section']) $(selector).hidden = true;
  $('#retrieval-details').open = false; $('#prompt-section').open = false;
  history.replaceState(null, '', `?q=${encodeURIComponent(question)}`);
  setBusy(true);
  $('#search-status').textContent = '正在检索…';
  if (!local || quick) {
    try { await quickSearch(question); }
    catch (error) { $('#search-status').textContent = `检索失败：${error.message}`; }
    finally { setBusy(false); }
    return;
  }
  let candidates = [], completed = false;
  try {
    const response = await fetch('./api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question})});
    if (!response.ok) throw new Error(`请求失败（${response.status}）`);
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let buffer = '';
    function consume(line) {
      if (!line.trim()) return;
      const event = JSON.parse(line);
      if (event.kind === 'evidence') {
        candidates = event.data;
        if (candidates.length) showEvidence('候选证据', candidates);
        $('#search-status').textContent = candidates.length ? '正在生成回答…' : '';
      } else if (event.kind === 'answer') {
        showAnswer(event.data, candidates, question); completed = true;
        $('#search-status').textContent = '';
      } else if (event.kind === 'error') throw new Error(event.data);
    }
    while (true) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value, {stream: !done});
      const lines = buffer.split('\n'); buffer = lines.pop();
      for (const line of lines) consume(line);
      if (done) { consume(buffer); break; }
    }
    if (!completed) throw new Error('服务连接已结束，未收到完整回答');
  } catch (error) {
    $('#search-status').textContent = `问答未完成：${error.message}`;
    if (candidates.length) {
      showEvidence('检索结果', candidates);
      showPrompt(question, candidates);
    }
  } finally {
    setBusy(false);
  }
}

$('#search-form').addEventListener('submit', event => {
  event.preventDefault();
  const question = $('#question').value.trim();
  if ((local || index) && question) submit(question, event.submitter?.value === 'quick');
});

$('#upload-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (busy || !local) return;
  const file = $('#upload-file').files[0];
  if (!file) return;
  if (file.size > 150 * 1024 * 1024) {
    $('#upload-status').textContent = '文件超过 150 MiB';
    return;
  }
  setBusy(true);
  $('#upload-status').textContent = `正在解析并建立索引：${file.name}。较大的文档可能需要几分钟。`;
  try {
    const response = await fetch('./api/upload', {method: 'POST', headers: {'X-File-Name': encodeURIComponent(file.name)}, body: file});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || '导入失败');
    showDocuments(data.documents);
    $('#upload-status').textContent = `${file.name} 已导入，现在可以直接提问。`;
    $('#upload-file').value = '';
  } catch (error) {
    $('#upload-status').textContent = `导入失败：${error.message}`;
  } finally {
    setBusy(false);
  }
});

async function initialize() {
  if (['127.0.0.1', 'localhost'].includes(location.hostname)) {
    try { const response = await fetch('./api/capabilities'); if (response.ok) local = (await response.json()).local === true; } catch {}
  }
  if (local) {
    const response = await fetch('./api/documents');
    if (!response.ok) throw new Error('本机文档列表读取失败');
    showDocuments((await response.json()).documents);
  } else {
    const response = await fetch('./course-index.json');
    if (!response.ok) throw new Error('课程索引读取失败');
    const data = await response.json();
    index = buildIndex(data);
    showDocuments(data.documents);
  }
  if (window.matchMedia('(max-width: 760px)').matches) {
    $('.document-folder').open = false;
    $('#upload-panel').open = false;
  }
  $('#runtime-status').textContent = local ? '本机问答服务已连接。' : '当前为静态页面。';
  $('#ask-button').textContent = local ? '提问' : '查找原文';
  $('#quick-button').hidden = !local;
  $('#upload-panel').hidden = !local;
  $('#ask-button').disabled = false;
  const initial = new URLSearchParams(location.search).get('q');
  if (initial) $('#question').value = initial;
}

initialize().catch(error => { $('#index-status').textContent = error.message; });
fetch('./qwen-prompt.txt').then(response => response.ok ? response.text() : '').then(prompt => {
  systemPrompt = prompt.trim();
  $('#system-prompt').textContent = systemPrompt;
}).catch(() => {});

if (location.hostname.endsWith('.github.io')) {
  const owner = location.hostname.split('.')[0], repo = location.pathname.split('/')[1] || `${owner}.github.io`;
  $('#source-link').href = `https://github.com/${owner}/${repo}`;
}
