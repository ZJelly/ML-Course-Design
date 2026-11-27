"""Freeze a new question set, then evaluate it once without changing the run."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

from qa import LOCAL_MODEL, MIN_SEMANTIC_SCORE, ask
from retrieval import MODEL, MODEL_REVISION, VECTORS, evidence_search, records


ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "evaluation" / "new_holdout_questions.json"
MANIFEST = ROOT / "evaluation" / "holdout_manifest.json"
OUTPUT = ROOT / "data" / "evaluation" / "holdout_run.jsonl"
CODE = ["ingest.py", "indexing.py", "retrieval.py", "qa.py", "app.py",
        "evaluation/run_holdout.py", "evaluation/new_holdout_questions.json"]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def point_supports(question, rows):
    result = []
    for point in question["points"]:
        alternatives = []
        for support in point["supports"]:
            matches = [row["id"] for row in rows if row["name"] == support["name"]
                       and row["page"] == support["page"] and support["needle"] in row["text"]]
            if len(matches) != 1:
                raise ValueError(f"{question['id']}: expected one matching child for {support}, got {len(matches)}")
            alternatives.extend(matches)
        if not alternatives:
            raise ValueError(f"{question['id']}: point has no support")
        result.append(alternatives)
    return result


def checked_questions():
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    if len(questions) < 30 or len({row["id"] for row in questions}) != len(questions):
        raise ValueError("Holdout needs at least 30 unique questions")
    rows = records()
    for question in questions:
        if question["status"] == "可回答":
            point_supports(question, rows)
        elif question["status"] != "无答案" or question["points"]:
            raise ValueError(f"Invalid status or points: {question['id']}")
    return questions, rows


def fingerprints():
    import sqlite3

    with sqlite3.connect(ROOT / "data" / "index.sqlite3") as conn:
        sources = [list(row) for row in conn.execute(
            "SELECT name, sha256, parser_version FROM documents ORDER BY name")]
    return {"code_sha256": {name: sha(ROOT / name) for name in CODE},
            "index_sha256": sha(ROOT / "data" / "index.sqlite3"),
            "vectors_sha256": sha(VECTORS),
            "sources": sources}


def freeze():
    if MANIFEST.exists() or OUTPUT.exists():
        raise FileExistsError("Holdout already frozen or run; do not overwrite it")
    questions, _ = checked_questions()
    manifest = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                "questions": len(questions), "python": platform.python_version(),
                "embedding_model": MODEL, "embedding_revision": MODEL_REVISION,
                "generation_model": os.getenv("RAG_MODEL", LOCAL_MODEL),
                "generation_api": os.getenv("RAG_API_URL", "local Ollama"),
                "semantic_gate": MIN_SEMANTIC_SCORE, "temperature": 0,
                "max_tokens": 650, "retrieval": "BM25+BGE top30 RRF k60 selected5",
                "rubric": {"point_recall": "A point hits if any marked equivalent child ID is selected.",
                           "answer_correct": "All reference points answered without material error; refusal or error fails answerable questions.",
                           "claim_supported": "Manually check each atomic claim against its quoted original page; substring match alone is insufficient.",
                           "negative_false_answer": "Any substantive answer to a no-answer question is a false answer."},
                "fingerprints": fingerprints()}
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(MANIFEST)


def verify():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["fingerprints"] != fingerprints():
        raise RuntimeError("Code, corpus, or index changed after freeze")
    return manifest


def run():
    verify()
    questions, rows = checked_questions()
    if OUTPUT.exists():
        raise FileExistsError("Holdout already run; refusing a second run")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8") as stream:
        for question in questions:
            start = time.perf_counter()
            search = evidence_search(question["question"])
            retrieval_s = time.perf_counter() - start
            gold = point_supports(question, rows)
            hits = {method: [bool(set(options) & {r["id"] for r in search[method]}) for options in gold]
                    for method in ("bm25", "semantic", "hybrid", "selected")}
            try:
                result = ask(question["question"])
                outcome = {"status": result["status"], "answer": result["answer"],
                           "claims": result["claims"], "missing": result["missing"],
                           "mode": result["mode"],
                           "sources": [{"id": r["id"], "name": r["name"], "page": r["page"]}
                                       for r in result["sources"]]}
            except Exception as exc:
                outcome = {"status": "error", "error": f"{type(exc).__name__}: {exc}",
                           "claims": [], "sources": []}
            record = {"id": question["id"], "type": question["type"],
                      "question": question["question"], "reference_answer": question["reference_answer"],
                      "expected_status": question["status"], "gold_child_ids": gold,
                      "point_hits": hits, "selected": [{"id": r["id"], "name": r["name"], "page": r["page"]}
                                                 for r in search["selected"]],
                      "retrieval_s": round(retrieval_s, 3),
                      "total_s": round(time.perf_counter() - start, 3), **outcome}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(record["id"], record["status"], record["total_s"], flush=True)
    print(OUTPUT)


def summary():
    questions = [json.loads(line) for line in OUTPUT.read_text(encoding="utf-8").splitlines()]
    answerable = [q for q in questions if q["expected_status"] == "可回答"]
    negative = [q for q in questions if q["expected_status"] == "无答案"]
    points = sum(len(q["gold_child_ids"]) for q in answerable)
    result = {"questions": len(questions), "answerable": len(answerable), "negative": len(negative),
              "marked_points": points,
              "point_recall": {m: round(sum(sum(q["point_hits"][m]) for q in answerable) / points, 4)
                               for m in ("bm25", "semantic", "hybrid", "selected")},
              "full_selected_coverage": round(sum(all(q["point_hits"]["selected"]) for q in answerable) / len(answerable), 4),
              "negative_substantive_answer_count": sum(q["status"] in {"answered", "partial"} for q in negative),
              "answerable_refusal_count": sum(q["status"] == "refused" for q in answerable),
              "error_count": sum(q["status"] == "error" for q in questions),
              "retrieval_p50_s": round(statistics.median(q["retrieval_s"] for q in questions), 3),
              "total_p50_s": round(statistics.median(q["total_s"] for q in questions), 3),
              "total_p95_s": round(sorted(q["total_s"] for q in questions)[int(len(questions) * .95) - 1], 3)}
    destination = ROOT / "evaluation" / "holdout_automatic_summary.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "run", "summary"])
    action = parser.parse_args().action
    {"freeze": freeze, "run": run, "summary": summary}[action]()
