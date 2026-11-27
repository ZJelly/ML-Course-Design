"""Publish a small, auditable view of existing local runs, without source PDFs."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/evaluation/holdout_run.jsonl"
OUTPUT = ROOT / "docs/runs.json"


def compact(row):
    sources = {source["id"]: source for source in row.get("sources", [])}
    claims = []
    for claim in row.get("claims", []):
        source = sources.get(claim["source_id"])
        if source is None or not claim.get("quote"):
            raise ValueError(f"Broken citation in {row['id']}")
        claims.append({
            "text": claim["text"],
            "quote": claim["quote"],
            "source": source,
        })
    return {
        "id": row["id"],
        "type": row["type"],
        "question": row["question"],
        "expected_status": row["expected_status"],
        "status": row["status"],
        "mode": row.get("mode"),
        "answer": row.get("answer"),
        "error": "引文校验失败，程序未展示生成内容" if row.get("error") else None,
        "missing": row.get("missing", []),
        "claims": claims,
        "selected": row.get("selected", []),
        "point_hits": row["point_hits"],
        "retrieval_s": row["retrieval_s"],
        "total_s": row["total_s"],
    }


rows = [compact(json.loads(line)) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line]
if len(rows) != 30 or len({row["id"] for row in rows}) != 30:
    raise ValueError("Expected the one frozen 30-question run")
OUTPUT.write_text(json.dumps({"kind": "frozen-holdout-first-run", "date": "2026-11-25", "runs": rows},
                             ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Exported {len(rows)} original runs to {OUTPUT}")
