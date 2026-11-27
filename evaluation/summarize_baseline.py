"""Check the manually reviewed old-run grades against the preserved JSONL."""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
answers = [json.loads(line) for line in (ROOT / "data/evaluation/test_answers.jsonl").read_text(encoding="utf-8").splitlines()]
grading = json.loads((ROOT / "evaluation/baseline_v1_grades.json").read_text(encoding="utf-8"))
grades = {row["id"]: row for row in grading["grades"]}
assert len(answers) == len(grades) == 40
assert {row["id"] for row in answers} == set(grades)

positive = [row for row in answers if row["status"] == "可回答"]
negative = [row for row in answers if row["status"] == "无答案"]
generated = [row for row in answers if row.get("mode") == "api"]
correct_positive = sum(grades[row["id"]]["answer_correct"] for row in positive)
supported = sum(grades[row["id"]]["citation_all_supported"] for row in generated)
false_answers = sum(row.get("mode") == "api" for row in negative)
latencies = sorted(row["latency_s"] for row in answers)
summary = {
    "questions": len(answers),
    "answerable_correct": f"{correct_positive}/{len(positive)}",
    "generated_answers_all_claims_supported": f"{supported}/{len(generated)}",
    "no_answer_false_answer": f"{false_answers}/{len(negative)}",
    "answerable_wrong_refusal": [row["id"] for row in positive if row.get("mode") == "refused"],
    "invalid_citation_errors": [row["id"] for row in answers if "error" in row],
    "latency_p50_s": statistics.median(latencies),
    "latency_p95_s": latencies[37],
    "latency_mean_s": round(statistics.mean(latencies), 2),
}
print(json.dumps(summary, ensure_ascii=False, indent=2))
