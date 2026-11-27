"""Export the real nine-document index and PDFs for the static quick-search page."""

import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

from retrieval import tokenize

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data/index.sqlite3"
SITE = ROOT / "docs"
SOURCES = SITE / "sources"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    with sqlite3.connect(DB) as conn:
        conn.row_factory = sqlite3.Row
        documents = [dict(row) for row in conn.execute(
            "SELECT name,path,sha256 FROM documents WHERE status='ok' ORDER BY name")]
        if len(documents) != 9 or len({row["name"] for row in documents}) != 9:
            raise RuntimeError("Pages export requires exactly the nine indexed course PDFs")
        chunks = [dict(row) for row in conn.execute("""
            SELECT c.id,d.name,c.page,c.section,c.text,c.parent_id,c.flags
            FROM chunks c JOIN documents d ON d.id=c.document_id ORDER BY c.id
        """)]
        parents = {row["id"]: row["text"] for row in conn.execute("SELECT id,text FROM parents")}
    if not chunks or any(row["parent_id"] not in parents for row in chunks):
        raise RuntimeError("Index is empty or has missing parent passages")

    SOURCES.mkdir(parents=True, exist_ok=True)
    public_docs = []
    for row in documents:
        origin = Path(row["path"])
        if not origin.is_file() or digest(origin) != row["sha256"]:
            raise RuntimeError(f"Indexed source is missing or changed: {row['name']}")
        target = SOURCES / row["name"]
        if origin.resolve() != target.resolve():
            if target.exists() and digest(target) != row["sha256"]:
                raise RuntimeError(f"Published PDF differs from the index: {target}")
            if not target.exists():
                shutil.copy2(origin, target)
        if digest(target) != row["sha256"]:
            raise RuntimeError(f"PDF copy did not verify: {target}")
        public_docs.append({"name": row["name"], "sha256": row["sha256"], "bytes": target.stat().st_size})

    public_chunks = [{"id": row["id"], "name": row["name"], "page": row["page"],
                      "section": row["section"], "text": row["text"],
                      "parent_id": row["parent_id"], "flags": json.loads(row["flags"]),
                      "tokens": tokenize(row["text"])}
                     for row in chunks]
    data = {"kind": "course-index", "documents": public_docs, "chunks": public_chunks,
            "parents": parents}
    (SITE / "course-index.json").write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Exported {len(public_docs)} PDFs, {len(public_chunks)} chunks and {len(parents)} parents")


if __name__ == "__main__":
    main()
