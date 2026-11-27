// The published document tokens come from retrieval.tokenize (jieba + Chinese characters).
// Query word boundaries use the browser's Chinese segmenter; character tokens keep
// Chinese searches useful even when its boundaries differ from jieba.
const chinese = /[\u4e00-\u9fff]/g;
const useful = /[\w\u4e00-\u9fff]/;
const segmenter = new Intl.Segmenter('zh', { granularity: 'word' });

export function tokenizeQuery(text) {
  const words = Array.from(segmenter.segment(text), ({ segment }) => segment.toLowerCase())
    .filter((word) => useful.test(word));
  return words.concat(text.match(chinese) || []);
}

export function expandQuery(query) {
  if (/\bFIFO\b/i.test(query)) query += ' 先进先出 队列';
  if (/\bLIFO\b/i.test(query)) query += ' 后进先出 栈';
  if (query.includes('自调用')) query += ' 递归';
  return query;
}

export function buildIndex(data) {
  if (data.kind !== 'course-index' || data.documents.length !== 9 || !data.chunks.length) {
    throw new Error('课程索引格式不正确');
  }
  const rows = data.chunks.map((chunk) => {
    const frequency = new Map();
    for (const token of chunk.tokens) frequency.set(token, (frequency.get(token) || 0) + 1);
    return { chunk, frequency, length: chunk.tokens.length };
  });
  const count = rows.length;
  const meanLength = rows.reduce((sum, row) => sum + row.length, 0) / count;
  const documentFrequency = new Map();
  for (const row of rows) for (const token of row.frequency.keys()) {
    documentFrequency.set(token, (documentFrequency.get(token) || 0) + 1);
  }
  const idf = new Map();
  let idfSum = 0;
  for (const [token, frequency] of documentFrequency) {
    const value = Math.log(count - frequency + .5) - Math.log(frequency + .5);
    idf.set(token, value);
    idfSum += value;
  }
  const floor = .25 * idfSum / idf.size;
  for (const [token, value] of idf) if (value < 0) idf.set(token, floor);
  return { rows, idf, meanLength, parents: data.parents, documents: data.documents };
}

export function search(index, query, topK = 3) {
  const tokens = tokenizeQuery(expandQuery(query.trim()));
  if (!tokens.length) return [];
  const scored = index.rows.map(({ chunk, frequency, length }) => {
    let score = 0;
    for (const token of tokens) {
      const occurrences = frequency.get(token) || 0;
      if (occurrences) score += (index.idf.get(token) || 0) *
        (occurrences * 2.5 / (occurrences + 1.5 * (.25 + .75 * length / index.meanLength)));
    }
    return { chunk, score };
  });
  return scored.filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score || a.chunk.id.localeCompare(b.chunk.id))
    .slice(0, topK);
}

export function expandParents(index, hits) {
  const seen = new Set();
  return hits.flatMap(({ chunk, score }) => {
    if (seen.has(chunk.parent_id)) return [];
    seen.add(chunk.parent_id);
    return [{ ...chunk, score, parentText: index.parents[chunk.parent_id] }];
  });
}
