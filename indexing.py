"""Build a candidate SQLite/vector pair, then publish both with rollback."""

import hashlib
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from ingest import DB, build
from retrieval import VECTORS, build_vectors


def aligned(db_path=None, vector_path=None):
    db_path = db_path or DB
    vector_path = vector_path or VECTORS
    if not db_path.exists() and not vector_path.exists():
        return True
    if not db_path.exists() or not vector_path.exists():
        return False
    try:
        with closing(sqlite3.connect(db_path)) as conn, np.load(vector_path) as vectors:
            ids = [row[0] for row in conn.execute("SELECT id FROM chunks ORDER BY id")]
            return ids == list(vectors["ids"]) and len(ids) == len(vectors["vectors"])
    except (sqlite3.DatabaseError, OSError, ValueError, KeyError):
        return False


def check_sources(db_path=DB):
    problems = []
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute("SELECT name,path,sha256 FROM documents").fetchall()
    for name, raw_path, expected in rows:
        path = Path(raw_path)
        if not path.is_file():
            problems.append(f"{name}：原文件已移动或删除")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            problems.append(f"{name}：文件已改变，索引需要重建")
    return problems


def recover():
    backups = ((DB, DB.with_name("index.backup.sqlite3")),
               (VECTORS, VECTORS.with_name("embeddings.backup.npz")))
    if aligned():
        for _, backup in backups:
            backup.unlink(missing_ok=True)
        return
    if all(backup.exists() for _, backup in backups) and aligned(backups[0][1], backups[1][1]):
        for original, backup in backups:
            os.replace(backup, original)
        return
    raise RuntimeError("SQLite 与向量索引不一致，且没有完整备份；请重建索引")


def rebuild(paths, progress=None):
    recover()
    candidate_db = DB.with_name("index.candidate.sqlite3")
    candidate_vectors = VECTORS.with_name("embeddings.candidate.npz")
    backups = ((DB, DB.with_name("index.backup.sqlite3")),
               (VECTORS, VECTORS.with_name("embeddings.backup.npz")))
    for candidate in (candidate_db, candidate_vectors):
        candidate.unlink(missing_ok=True)
    try:
        summary = build(paths, output=candidate_db, progress=progress)
        build_vectors(db_path=candidate_db, output=candidate_vectors)
        for original, backup in backups:
            backup.unlink(missing_ok=True)
            if original.exists():
                shutil.copy2(original, backup)
        try:
            os.replace(candidate_db, DB)
            os.replace(candidate_vectors, VECTORS)
        except Exception:
            for original, backup in backups:
                if backup.exists():
                    os.replace(backup, original)
                else:
                    original.unlink(missing_ok=True)
            raise
        return summary
    finally:
        for candidate in (candidate_db, candidate_vectors):
            candidate.unlink(missing_ok=True)
        for _, backup in backups:
            backup.unlink(missing_ok=True)
