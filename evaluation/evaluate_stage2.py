"""Diagnostic retrieval comparison on already inspected questions."""

import json
import statistics
import time
from pathlib import Path

from evaluation.evaluate_retrieval import resolve_supports
from retrieval import evidence_search, records


ROOT = Path(__file__).resolve().parents[1]


def evaluate(path):
    questions = json.loads(path.read_text(encoding="utf-8"))
    rows = records()
    output = []
    for question in questions:
        start = time.perf_counter()
        result = evidence_search(question["question"])
        elapsed = round((time.perf_counter() - start) * 1000, 1)
        gold = resolve_supports(question, rows)
        found = {name: len(set(gold) & {row["id"] for row in result[name]})
                 for name in ("bm25", "semantic", "hybrid", "selected")}
        output.append({"id": question["id"], "type": question["type"], "status": question["status"],
                       "gold_count": len(gold), "found": found, "elapsed_ms": elapsed,
                       "selected": [{"id": row["id"], "name": row["name"], "page": row["page"]}
                                    for row in result["selected"]]})
        print(question["id"], found, elapsed, flush=True)
    answerable = [row for row in output if row["status"] == "可回答"]
    total = sum(row["gold_count"] for row in answerable)
    summary = {"questions": len(output), "answerable": len(answerable), "strict_gold_passages": total,
               "strict_recall": {method: round(sum(row["found"][method] for row in answerable) / total, 4)
                                 for method in ("bm25", "semantic", "hybrid", "selected")},
               "complete_question_coverage": round(sum(row["found"]["selected"] == row["gold_count"]
                                                       for row in answerable) / len(answerable), 4),
               "p50_ms": round(statistics.median(row["elapsed_ms"] for row in output), 1),
               "p95_ms": round(sorted(row["elapsed_ms"] for row in output)[int(len(output) * 0.95) - 1], 1)}
    destination = ROOT / "data" / "evaluation" / (path.stem + "_stage2.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"summary": summary, "questions": output}, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(destination)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("questions", type=Path)
    evaluate(parser.parse_args().questions)
