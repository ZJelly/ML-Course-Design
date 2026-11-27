"""Two reproducible retrieval baselines over the same SQLite chunks."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).parent
DB = ROOT / "data" / "index.sqlite3"
VECTORS = ROOT / "data" / "embeddings.npz"
MODEL = "BAAI/bge-small-zh-v1.5"
MODEL_REVISION = "7999e1d3359715c523056ef9478215996d62a620"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
MIN_EVIDENCE_SCORE = .55  # Similarity floor, not a probability of correctness.
DEFINITION_QUERY = re.compile(
    r"(?:请问\s*)?(?:什么是(?P<prefix>[^，。；！？,;!?]{1,40})|"
    r"(?P<suffix>[^，。；！？,;!?]{1,40}?)(?:的定义是什么|是指什么|指的是什么|"
    r"是什么意思|是什么|指什么))[？?]?"
)
EXERCISE_TERMS = re.compile(r"习题|练习|思考题|选择题|问答题")
OPTION_LABEL = re.compile(r"^[ \t]*([A-D])[.．、)）]", re.MULTILINE)


def expand_query(query):
    for acronym, terms in (("FIFO", "先进先出 队列"), ("LIFO", "后进先出 栈")):
        if re.search(rf"\b{acronym}\b", query, re.IGNORECASE):
            query += " " + terms
    if "自调用" in query:
        query += " 递归"
    return query


def tokenize(text):
    words = [word.lower() for word in jieba.lcut(text) if re.search(r"[\w\u4e00-\u9fff]", word)]
    return words + re.findall(r"[\u4e00-\u9fff]", text)


def records(db_path=DB):
    with closing(sqlite3.connect(db_path)) as conn:
        return [dict(zip(("id", "name", "page", "section", "text", "flags", "parent_id"), row)) for row in conn.execute(
            "SELECT c.id,d.name,c.page,c.section,c.text,c.flags,c.parent_id FROM chunks c JOIN documents d ON c.document_id=d.id ORDER BY c.id")]


def expand_parents(rows):
    """Use page-local parent passages for generation while retaining child trace IDs."""
    expanded, seen = [], set()
    with closing(sqlite3.connect(DB)) as conn:
        for row in rows:
            parent = conn.execute("""
                SELECT p.id,p.text,u.flags FROM chunks c
                JOIN parents p ON p.id=c.parent_id JOIN units u ON u.id=p.unit_id
                WHERE c.id=?
            """, (row["id"],)).fetchone()
            if not parent:
                raise RuntimeError(f"Missing parent passage for {row['id']}")
            if parent[0] in seen:
                continue
            seen.add(parent[0])
            expanded_row = dict(row, id=parent[0], text=parent[1], matched_text=row['text'],
                                flags=parent[2], child_id=row["id"])
            topic = expanded_row.pop('_definition_topic', None)
            if topic and 'preview_text' not in expanded_row:
                excerpt = definition_excerpt(parent[1], topic)
                if excerpt:
                    expanded_row['preview_text'] = excerpt
            expanded.append(expanded_row)
    return expanded


@lru_cache(maxsize=1)
def model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu")


def build_vectors(batch_size=32, db_path=DB, output=VECTORS):
    rows = records(db_path)
    if not rows:
        raise RuntimeError("No indexed chunks")
    embeddings = model().encode([row["text"] for row in rows], batch_size=batch_size,
                                normalize_embeddings=True, show_progress_bar=True)
    np.savez_compressed(output, ids=np.array([row["id"] for row in rows]), vectors=embeddings)
    return len(rows)


@lru_cache(maxsize=2)
def _corpus(db_mtime, vector_mtime):
    rows = records()
    with np.load(VECTORS) as index:
        if list(index["ids"]) != [row["id"] for row in rows]:
            raise RuntimeError("Embeddings are stale; rebuild the index")
        vectors = index["vectors"].copy()
    return rows, BM25Okapi([tokenize(row["text"]) for row in rows]), vectors


def facets(query):
    pair = re.search(r"([^\s，？、]{2,12})\s*(?:与|和)\s*([^\s，？、]{2,12})\s*分别", query)
    if pair:
        return [pair.group(1), pair.group(2)]
    return []


def evidence_quality(row, query):
    """Screen empty prompts and rank useful prose without discarding code answers."""
    text = row['text'].strip()
    compact = re.sub(r'\s+', '', text)
    if len(compact) < 8:
        return None
    if len(compact) < 35 and not re.search(r'[。；;=]|特点|是|为|指|表示|称|允许|先出', compact):
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if all(len(re.sub(r'\s+', '', line)) < 35 for line in lines) and text.endswith(('？', '?')):
        return None
    terms = {term.lower() for term in jieba.lcut(expand_query(query))
             if len(term.strip()) >= 2 and term not in {'什么', '如何', '怎样', '为什么', '哪些', '多少', '是否', '一个', '可以', '进行', '怎么', '计算', '信息', '方法', '问题', '需要', '条件', '结果', '过程'}}
    coverage = sum(term in compact.lower() for term in terms) / max(1, len(terms))
    exercise = (EXERCISE_TERMS.search((row.get('section') or '') + text[:80])
                or len(set(OPTION_LABEL.findall(text))) >= 3)
    penalty = .18 if exercise and not EXERCISE_TERMS.search(query) else 0
    return coverage, penalty


def evidence_key(row):
    return row['name'], row['page'] if row['page'] is not None else row.get('parent_id', row['id'])


def definition_topic(query):
    match = DEFINITION_QUERY.fullmatch(query.strip())
    if not match:
        return None
    topic = (match['prefix'] or match['suffix']).strip()
    if re.search(r'怎么|如何|为什么|有何|有哪些|的(?:条件|要求|步骤|复杂度|用途|区别)', topic):
        return None
    return topic.rsplit('中的', 1)[-1].strip() or None


def definition_excerpt(text, topic):
    term = re.escape(topic)
    direct = re.compile(
        rf"(?:^|(?<=[\n：:；]))\s*{term}\s*(?:是指|指的是|又称|也称|"
        rf"是(?:一种|指|将|由)|的(?:定义|基本思想|主要思想))",
        re.IGNORECASE,
    )
    named = re.compile(rf"(?:称为|称作|叫作|叫做)\s*{term}(?=[\s。，；、]|$)", re.IGNORECASE)
    for sentence in re.findall(r"[^。！？!?]+[。！？!?]?", text):
        if sentence.endswith(('？', '?')):
            continue
        if (match := direct.search(sentence)) and len(excerpt := sentence[match.start():].strip()) >= 15:
            return excerpt
        if (match := named.search(sentence)) and len(excerpt := sentence[:match.end()].strip()) >= 15:
            return excerpt

    heading = text.split('\n', 1)[0].strip()
    if re.fullmatch(rf"(?:.+?[—-]+)?{term}(?:[（(][^()（）]+[）)])?", heading, re.IGNORECASE):
        thought = re.search(r"(?:主要|基本)(?:思想|原理)(?:是)?[：:]\s*[^。！？]+[。！？]?", text)
        if thought:
            return thought.group().strip()
    return None


def keyword_evidence(query, top_k=5):
    candidates = []
    for row in search(query, 'bm25', 30):
        quality = evidence_quality(row, query)
        if quality is not None:
            coverage, penalty = quality
            if coverage == 0:
                continue
            candidates.append((row['score'] * (1 + coverage) * (1 - penalty * 3), row))
    chosen, seen = [], set()
    for _, row in sorted(candidates, key=lambda item: -item[0]):
        key = evidence_key(row)
        if key not in seen:
            chosen.append(row)
            seen.add(key)
        if len(chosen) >= top_k:
            break
    return expand_parents(chosen)


def evidence_search(query, top_k=5):
    if not query.strip():
        return {"bm25": [], "semantic": [], "hybrid": [], "selected": [], "facets": []}
    rows, bm25, vectors = _corpus(DB.stat().st_mtime_ns, VECTORS.stat().st_mtime_ns)
    expanded = expand_query(query)
    keyword_scores = bm25.get_scores(tokenize(expanded))
    query_vector = model().encode([QUERY_PREFIX + expanded], normalize_embeddings=True)[0]
    semantic_scores = vectors @ query_vector
    pool_size = min(30, len(rows))
    keyword_order = [int(i) for i in np.argsort(-keyword_scores)[:pool_size] if keyword_scores[i] > 0]
    semantic_order = [int(i) for i in np.argsort(-semantic_scores)[:pool_size] if semantic_scores[i] > 0]
    def ranked(order, scores, count):
        return [dict(rows[i], score=float(scores[i])) for i in order[:count]]
    fused = {}
    for order in (keyword_order, semantic_order):
        for rank, i in enumerate(order, 1):
            fused[i] = fused.get(i, 0) + 1 / (60 + rank)
    hybrid_order = sorted(fused, key=lambda i: (-fused[i], rows[i]["id"]))
    hybrid = [dict(rows[i], score=float(fused[i]), semantic_score=float(semantic_scores[i]),
                   keyword_score=float(keyword_scores[i])) for i in hybrid_order]
    topic = definition_topic(query)
    page_best = {}
    for row in hybrid:
        page_key = evidence_key(row)
        quality = evidence_quality(row, query)
        if quality is None or row['semantic_score'] < .45:
            continue
        coverage, penalty = quality
        if coverage == 0 and row['semantic_score'] < .65:
            continue
        # Heuristic ranking only; these values are not calibrated probabilities.
        adjusted = .35 * row['score'] / (2 / 61) + .45 * row['semantic_score'] + .2 * coverage - penalty
        if topic and (excerpt := definition_excerpt(row['text'], topic)):
            row['preview_text'] = excerpt
            adjusted += .20
        row['selection_score'] = adjusted
        if page_key not in page_best or adjusted > page_best[page_key][0]:
            page_best[page_key] = (adjusted, row)
    diverse_order = [item[1] for item in sorted(page_best.values(), key=lambda item: -item[0])]
    wanted = facets(query)
    selected = []
    used_pages = set()
    def take(row):
        key = evidence_key(row)
        if key in used_pages:
            return False
        selected.append(row)
        used_pages.add(key)
        return True
    for facet in wanted:
        subquery = facet + (" 存储结构" if "存放" in query or "结构" in query else "")
        facet_rows = evidence_search(subquery, top_k=5)["selected"]
        match = next((row for row in facet_rows
                      if facet.lower() in (row["section"] or "").lower()
                      and len(row["text"]) >= 80
                      and not any(other != facet and other.lower() in (row["section"] or "").lower() for other in wanted)
                      and evidence_key(row) not in used_pages), None)
        if match:
            take(match)
    for row in diverse_order:
        if len(selected) >= top_k:
            break
        take(row)
    if selected and max(row['semantic_score'] for row in selected) < MIN_EVIDENCE_SCORE:
        selected = []
    if topic:
        selected = [dict(row, _definition_topic=topic) for row in selected]
    return {"bm25": ranked(keyword_order, keyword_scores, 5),
            "semantic": ranked(semantic_order, semantic_scores, 5),
            "hybrid": hybrid[:max(5, top_k)], "selected": selected, "facets": wanted}


def search(query, method="bm25", top_k=5):
    if not query.strip():
        return []
    query = expand_query(query)
    if method == "hybrid":
        return evidence_search(query, top_k)["hybrid"][:top_k]
    rows, bm25, vectors = _corpus(DB.stat().st_mtime_ns, VECTORS.stat().st_mtime_ns)
    if method == "bm25":
        scores = bm25.get_scores(tokenize(query))
    elif method == "semantic":
        vector = model().encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        scores = vectors @ vector
    else:
        raise ValueError(f"Unknown method: {method}")
    order = np.argsort(-scores)[:top_k]
    return [dict(rows[i], score=float(scores[i])) for i in order if scores[i] > 0]


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    find = sub.add_parser("search")
    find.add_argument("query")
    find.add_argument("--method", choices=("bm25", "semantic", "hybrid"), default="bm25")
    args = parser.parse_args()
    if args.command == "build":
        print(f"Encoded {build_vectors()} chunks")
    else:
        print(json.dumps(search(args.query, args.method), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
