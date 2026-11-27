"""Check the published index, vector alignment, and source offsets."""

import json
import sqlite3

import numpy as np

from ingest import DB
from retrieval import VECTORS


def audit():
    with sqlite3.connect(DB) as conn, np.load(VECTORS) as vectors:
        counts = {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                  for table in ("documents", "units", "parents", "chunks")}
        bad_offsets = conn.execute("""
            SELECT COUNT(*) FROM chunks c JOIN units u ON u.id=c.unit_id
            WHERE substr(u.text,c.start_char+1,c.end_char-c.start_char) != c.text
               OR c.token_count > 230
        """).fetchone()[0]
        bad_parents = conn.execute("""
            SELECT COUNT(*) FROM chunks c LEFT JOIN parents p ON p.id=c.parent_id
            WHERE p.id IS NULL OR c.start_char < p.start_char OR c.end_char > p.end_char
        """).fetchone()[0]
        book_pages = conn.execute("""
            SELECT COUNT(DISTINCT c.page) FROM chunks c JOIN documents d ON c.document_id=d.id
            WHERE d.name='算法与数据结构.pdf'
        """).fetchone()[0]
        ids = [row[0] for row in conn.execute("SELECT id FROM chunks ORDER BY id")]
        aligned = ids == list(vectors["ids"])
        shape = list(vectors["vectors"].shape)
    result = {"counts": counts, "book_pages": book_pages, "bad_offsets": bad_offsets,
              "bad_parents": bad_parents, "vector_shape": shape, "vector_ids_aligned": aligned}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if bad_offsets or bad_parents or not aligned or shape[0] != counts["chunks"]:
        raise SystemExit(1)


if __name__ == "__main__":
    audit()
