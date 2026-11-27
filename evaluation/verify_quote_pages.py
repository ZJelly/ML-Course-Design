"""Compare first-run displayed quotes to their original PDF pages.

This checks page identity and text presence, not whether a quote entails a claim.
Scanned pages require visual review because their PDF has no text layer.
"""

import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data" / "evaluation" / "holdout_run.jsonl"
DB = ROOT / "data" / "index.sqlite3"
OUT = ROOT / "evaluation" / "holdout_page_audit.json"


def compact(value):
    return re.sub(r"\s+", "", value)


def main():
    questions = [json.loads(line) for line in RUN.read_text(encoding="utf-8").splitlines()]
    readers = {}
    rows = []
    with sqlite3.connect(DB) as conn:
        for question in questions:
            for number, claim in enumerate(question["claims"], 1):
                source = conn.execute(
                    "SELECT d.name,d.path,u.page,p.text,u.text FROM parents p "
                    "JOIN units u ON u.id=p.unit_id JOIN documents d ON d.id=u.document_id "
                    "WHERE p.id=?", (claim["source_id"],)).fetchone()
                if source is None:
                    raise ValueError(f"Missing parent {question['id']}:{number}")
                name, path, page, parent, unit = source
                quote = compact(claim["quote"])
                if quote not in compact(parent) or quote not in compact(unit):
                    raise ValueError(f"Indexed quote absent {question['id']}:{number}")
                reader = readers.setdefault(path, PdfReader(path))
                original = reader.pages[page - 1].extract_text() or ""
                rows.append({"question": question["id"], "claim": number,
                             "name": name, "pdf_page": page,
                             "original_text_layer": bool(original.strip()),
                             "quote_in_original_text_layer": quote in compact(original) if original.strip() else None})
    counts = defaultdict(int)
    for row in rows:
        if row["quote_in_original_text_layer"] is True:
            counts["exact_original_text_layer"] += 1
        elif row["original_text_layer"]:
            counts["text_layer_nonexact"] += 1
        else:
            counts["scanned_visual_check_needed"] += 1
    result = {"counts": dict(counts), "claims": rows,
              "scope": "Original PDF page text presence only; semantic support needs separate review."}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False))
    for row in rows:
        if row["quote_in_original_text_layer"] is not True:
            print(row)


if __name__ == "__main__":
    main()
