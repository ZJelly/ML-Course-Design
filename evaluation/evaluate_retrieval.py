"""Evaluate BM25 and BGE on manually specified supporting passages."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qa import MIN_SEMANTIC_SCORE  # noqa: E402
from retrieval import QUERY_PREFIX, VECTORS, expand_query, model, records, tokenize  # noqa: E402


def resolve_supports(question, rows):
    result = []
    for support in question["supports"]:
        matches = [row for row in rows if row["name"] == support["name"]
                   and row["page"] == support["page"] and support["needle"] in row["text"]]
        if len(matches) != 1:
            raise ValueError(f"{question['id']}: support match count {len(matches)} for {support}")
        result.append(matches[0]["id"])
    return result


def evaluate(path):
    questions = json.loads(path.read_text(encoding="utf-8"))
    rows = records()
    ids = [row["id"] for row in rows]
    with np.load(VECTORS) as index:
        if list(index["ids"]) != ids:
            raise RuntimeError("Embedding index does not match SQLite chunks")
        vectors = index["vectors"]
    bm25 = BM25Okapi([tokenize(row["text"]) for row in rows])
    encoder = model()
    outcomes = []
    for question in questions:
        gold = resolve_supports(question, rows)
        query = expand_query(question["question"])
        start = time.perf_counter()
        keyword_scores = bm25.get_scores(tokenize(query))
        keyword_ms = round((time.perf_counter() - start) * 1000, 1)
        start = time.perf_counter()
        query_vector = encoder.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        semantic_scores = vectors @ query_vector
        semantic_ms = round((time.perf_counter() - start) * 1000, 1)
        methods = {}
        for name, scores in (("bm25", keyword_scores), ("semantic", semantic_scores)):
            top = np.argsort(-scores)[:5]
            methods[name] = [{"id": ids[i], "name": rows[i]["name"], "page": rows[i]["page"],
                              "score": round(float(scores[i]), 4)} for i in top]
        outcomes.append({"id": question["id"], "type": question["type"], "question": query,
                         "status": question["status"], "gold_ids": gold, "bm25": methods["bm25"],
                         "semantic": methods["semantic"], "bm25_ms": keyword_ms,
                         "semantic_ms": semantic_ms,
                         "gate_answer": methods["semantic"][0]["score"] >= MIN_SEMANTIC_SCORE})
        print(f"{question['id']}: BM25 {len(set(gold)&{x['id'] for x in methods['bm25']})}/{len(gold)}; "
              f"semantic {len(set(gold)&{x['id'] for x in methods['semantic']})}/{len(gold)}", flush=True)
    answerable = [row for row in outcomes if row["status"] == "可回答"]
    no_answer = [row for row in outcomes if row["status"] == "无答案"]
    gold_total = sum(len(row["gold_ids"]) for row in answerable)
    summary = {"questions": len(outcomes), "answerable": len(answerable), "no_answer": len(no_answer),
               "bm25_recall_at_5": sum(len(set(row["gold_ids"]) & {x["id"] for x in row["bm25"]}) for row in answerable) / gold_total,
               "semantic_recall_at_5": sum(len(set(row["gold_ids"]) & {x["id"] for x in row["semantic"]}) for row in answerable) / gold_total,
               "negative_gate_false_answer_rate": sum(row["gate_answer"] for row in no_answer) / len(no_answer) if no_answer else None,
               "positive_gate_answer_rate": sum(row["gate_answer"] for row in answerable) / len(answerable) if answerable else None,
               "mean_bm25_ms": sum(row["bm25_ms"] for row in outcomes) / len(outcomes),
               "mean_semantic_ms": sum(row["semantic_ms"] for row in outcomes) / len(outcomes),
               "semantic_gate": MIN_SEMANTIC_SCORE}
    output = ROOT / "data" / "evaluation" / (path.stem + "_retrieval.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"summary": summary, "questions": outcomes}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Per-question results: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", type=Path)
    evaluate(parser.parse_args().questions)
