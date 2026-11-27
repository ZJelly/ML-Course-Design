"""Record one local-model answer per frozen question for manual grading."""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qa import ask  # noqa: E402


def main():
    if os.getenv("RAG_SEND_EVIDENCE") != "1":
        raise RuntimeError("Set RAG_SEND_EVIDENCE=1 to evaluate generation")
    questions = json.loads((ROOT / "evaluation" / "test_questions.json").read_text(encoding="utf-8"))
    output = ROOT / "data" / "evaluation" / "test_answers.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output.exists():
        done = {json.loads(line)["id"] for line in output.read_text(encoding="utf-8").splitlines() if line}
    with output.open("a", encoding="utf-8") as stream:
        for question in questions:
            if question["id"] in done:
                continue
            start = time.perf_counter()
            try:
                result = ask(question["question"])
                item = {"id": question["id"], "type": question["type"], "status": question["status"],
                        "question": question["question"], "reference_answer": question["reference_answer"],
                        "answer": result["answer"], "mode": result["mode"], "sources": result["sources"],
                        "semantic_top_score": result["semantic"][0]["score"] if result["semantic"] else None}
            except Exception as exc:
                item = {"id": question["id"], "type": question["type"], "status": question["status"],
                        "question": question["question"], "reference_answer": question["reference_answer"],
                        "error": f"{type(exc).__name__}: {exc}"}
            item["latency_s"] = round(time.perf_counter() - start, 2)
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{item['id']}: {item.get('mode', 'error')} {item['latency_s']}s", flush=True)
    print(output)


if __name__ == "__main__":
    main()
