"""Generate a fixed diagnostic sample for manual claim and quote review."""

import json
import os
import time
from pathlib import Path

from qa import ask


ROOT = Path(__file__).resolve().parents[1]
IDS = {"T01", "T02", "T04", "T05", "T06", "T07", "T10", "T11", "T13", "T14",
       "T16", "T17", "T18", "T22", "T23", "T25", "T26", "T27", "T28", "T38"}


def main():
    if os.getenv("RAG_SEND_EVIDENCE") != "1":
        raise RuntimeError("Set RAG_SEND_EVIDENCE=1")
    questions = json.loads((ROOT / "evaluation" / "test_questions.json").read_text(encoding="utf-8"))
    output = ROOT / "data" / "evaluation" / "stage3_diagnostic.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in output.read_text(encoding="utf-8").splitlines()} if output.exists() else set()
    with output.open("a", encoding="utf-8") as stream:
        for question in questions:
            if question["id"] not in IDS or question["id"] in done:
                continue
            start = time.perf_counter()
            try:
                result = ask(question["question"])
                record = {"id": question["id"], "question": question["question"],
                          "reference_answer": question["reference_answer"], "status": result["status"],
                          "answer": result["answer"], "claims": result["claims"], "missing": result["missing"],
                          "sources": [{"id": row["id"], "name": row["name"], "page": row["page"]}
                                      for row in result["sources"]]}
            except Exception as exc:
                record = {"id": question["id"], "question": question["question"],
                          "reference_answer": question["reference_answer"],
                          "status": "error", "error": f"{type(exc).__name__}: {exc}"}
            record["latency_s"] = round(time.perf_counter() - start, 2)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(record["id"], record["status"], len(record.get("claims", [])), record["latency_s"], flush=True)
    print(output)


if __name__ == "__main__":
    main()
