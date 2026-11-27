"""Build a local, page-addressable text index without copying source documents."""

import argparse
import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, NativePdfFormatOption, NativePdfPipelineOptions

from retrieval import MODEL, MODEL_REVISION

ROOT = Path(__file__).parent
DB = ROOT / "data" / "index.sqlite3"
INVENTORY = ROOT / "source_inventory.json"
PARSER_VERSION = "5"


@lru_cache(maxsize=1)
def chunk_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    tokenizer.model_max_length = 1000000  # Offsets scan full pages; only child spans reach the encoder.
    return tokenizer


def token_spans(text, limit, overlap=0):
    """Return character offsets after respecting the BGE input token budget."""
    offsets = chunk_tokenizer()(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    start_token = 0
    while start_token < len(offsets):
        end_token = min(start_token + limit, len(offsets))
        if end_token < len(offsets):
            boundary = text.rfind("\n", offsets[start_token][0], offsets[end_token - 1][1])
            if boundary >= offsets[start_token + limit // 2][0]:
                end_token = next((i for i in range(start_token + 1, end_token)
                                  if offsets[i][0] >= boundary + 1), end_token)
        start, end = offsets[start_token][0], offsets[end_token - 1][1]
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            yield start, end, end_token - start_token
        if end_token == len(offsets):
            break
        start_token = max(start_token + 1, end_token - overlap)


def section_title(text, current, is_book):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if is_book:
        opening = " ".join(lines[:10])
        reversed_heading = re.search(r"\b([1-9])\s*第\s*章", opening)
        if reversed_heading:
            book_chapters = {1: "绪论", 2: "线性表", 3: "栈", 4: "队列", 5: "数组和稀疏矩阵",
                             6: "树和二叉树", 7: "图", 8: "查找", 9: "排序"}
            number = int(reversed_heading.group(1))
            return f"第{number}章 {book_chapters[number]}"
        for line in lines[:10]:
            match = re.search(r"第\s*[一二三四五六七八九十\d]+\s*章\s*[^\n]{0,20}", line)
            if match:
                title = match.group(0).strip()
                if re.fullmatch(r"第\s*[一二三四五六七八九十\d]+\s*章", title) and current:
                    return current
                return title
        return current or "教材正文"
    return next((line[:80] for line in lines[:3] if not line.isdigit()), current or "正文")


def quality_flags(text, is_ocr, score):
    flags = []
    if is_ocr:
        flags.append("ocr")
        if score < 0.85:
            flags.append("low_ocr_score")
    if re.search(r"#include|\b(?:int|void|struct)\s+\w+|\b(?:return|for|while|cout|printf|scanf|typedef)\b|[{};]{3,}", text):
        flags.append("code")
    if re.search(r"[=∑∞∈≤≥]{3,}|\b[A-Za-z]\s*[=<>]\s*\w", text):
        flags.append("formula")
    if re.search(r"表\s*\d+[.．]\d+|\btable\b", text, re.IGNORECASE):
        flags.append("table_possible")
    if re.search(r"图\s*\d+[.．]\d+", text):
        flags.append("diagram_possible")
    return flags


def chunks(text, limit=500):
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not text:
        return []
    parts = []
    while text:
        if len(text) <= limit:
            parts.append(text)
            break
        cut = text.rfind("\n", 200, limit)
        if cut < 200:
            cut = limit
        parts.append(text[:cut].strip())
        text = text[max(0, cut - 50):].strip()
    return parts


def extract(path, file_hash, converter):
    suffix = path.suffix.lower()
    if suffix == ".pdf" and path.name == "算法与数据结构.pdf":
        folder = ROOT / "data" / "ocr" / file_hash[:16]
        expected = json.loads(INVENTORY.read_text(encoding="utf-8"))
        count = next(row["pages"] for row in expected["files"] if row["sha256"] == file_hash)
        missing = [i for i in range(1, count + 1) if not (folder / f"{i:04d}.json").exists()]
        if missing:
            raise RuntimeError(f"OCR incomplete: {len(missing)} pages missing, first={missing[0]}")
        for number in range(1, count + 1):
            row = json.loads((folder / f"{number:04d}.json").read_text(encoding="utf-8"))
            yield number, "", row["text"]
    elif suffix == ".pdf":
        document = converter.convert(path).document
        pages = defaultdict(list)
        for item, _ in document.iterate_items():
            if getattr(item, "text", "") and getattr(item, "prov", None):
                pages[item.prov[0].page_no].append(item.text)
        for number, lines in sorted(pages.items()):
            yield number, "", "\n".join(lines)
    elif suffix == ".docx":
        document = converter.convert(path).document
        lines = [item.text for item, _ in document.iterate_items() if getattr(item, "text", "")]
        yield None, "正文", "\n".join(lines)
    elif suffix == ".md":
        section, lines = "正文", []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            heading = re.match(r"^#{1,6}\s+(.+)$", line)
            if heading:
                if lines:
                    yield None, section, "\n".join(lines)
                section, lines = heading.group(1), []
            else:
                lines.append(line)
        if lines:
            yield None, section, "\n".join(lines)
    elif suffix == ".txt":
        yield None, "正文", path.read_text(encoding="utf-8-sig")
    else:
        raise ValueError(f"Unsupported format: {suffix}")


def build(paths, output=DB, progress=None):
    paths = list(paths)
    DB.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    if temp.exists():
        temp.unlink()
    conn = sqlite3.connect(temp)
    conn.executescript("""
        CREATE TABLE documents (id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL,
                                sha256 TEXT NOT NULL, status TEXT NOT NULL, error TEXT,
                                parser_version TEXT NOT NULL);
        CREATE TABLE units (id TEXT PRIMARY KEY, document_id TEXT NOT NULL, page INTEGER,
                            section TEXT, text TEXT NOT NULL, ocr_score REAL, flags TEXT NOT NULL);
        CREATE TABLE parents (id TEXT PRIMARY KEY, unit_id TEXT NOT NULL, start_char INTEGER NOT NULL,
                              end_char INTEGER NOT NULL, text TEXT NOT NULL, token_count INTEGER NOT NULL);
        CREATE TABLE chunks (id TEXT PRIMARY KEY, document_id TEXT NOT NULL, page INTEGER,
                             section TEXT, ordinal INTEGER NOT NULL, text TEXT NOT NULL,
                             unit_id TEXT NOT NULL, parent_id TEXT NOT NULL,
                             start_char INTEGER NOT NULL, end_char INTEGER NOT NULL,
                             token_count INTEGER NOT NULL, flags TEXT NOT NULL,
                             FOREIGN KEY(document_id) REFERENCES documents(id));
        CREATE INDEX chunks_document ON chunks(document_id);
        CREATE INDEX chunks_unit ON chunks(unit_id);
    """)
    reusable = False
    if DB.exists():
        conn.execute("ATTACH DATABASE ? AS previous", (str(DB),))
        reusable = "parser_version" in {row[1] for row in conn.execute("PRAGMA previous.table_info(documents)")}
    pdf_options = NativePdfPipelineOptions(generate_page_images=False, generate_picture_images=False)
    converter = DocumentConverter(format_options={InputFormat.PDF: NativePdfFormatOption(pipeline_options=pdf_options)})
    summary = []
    for file_number, path in enumerate(paths, 1):
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        doc_id = hashlib.sha256(f"{path.resolve()}:{file_hash}".encode()).hexdigest()[:20]
        if reusable and conn.execute(
            "SELECT 1 FROM previous.documents WHERE id=? AND sha256=? AND status='ok' AND parser_version=?",
            (doc_id, file_hash, PARSER_VERSION),
        ).fetchone():
            conn.execute("INSERT INTO documents SELECT * FROM previous.documents WHERE id=?", (doc_id,))
            conn.execute("INSERT INTO units SELECT * FROM previous.units WHERE document_id=?", (doc_id,))
            conn.execute("INSERT INTO parents SELECT p.* FROM previous.parents p JOIN previous.units u ON p.unit_id=u.id WHERE u.document_id=?", (doc_id,))
            conn.execute("INSERT INTO chunks SELECT * FROM previous.chunks WHERE document_id=?", (doc_id,))
            count = conn.execute("SELECT COUNT(*) FROM chunks WHERE document_id=?", (doc_id,)).fetchone()[0]
            summary.append({"name": path.name, "status": "ok", "chunks": count, "reused": True, "error": None})
            print(f"{path.name}: reused, {count} chunks", flush=True)
            if progress:
                progress(file_number, len(paths), path.name, "reused")
            continue
        units, parents, rows = [], [], []
        status, error = "ok", None
        chapter = ""
        try:
            for unit_no, (page, section, source_text) in enumerate(extract(path, file_hash, converter)):
                text = "\n".join(line.strip() for line in source_text.splitlines() if line.strip())
                if not text:
                    continue
                is_book = path.suffix.lower() == ".pdf" and path.name == "算法与数据结构.pdf"
                if is_book:
                    chapter = section_title(text, chapter, True)
                    section = chapter
                elif path.suffix.lower() == ".pdf":
                    section = section_title(text, section, False)
                score = None
                if is_book:
                    cache = ROOT / "data" / "ocr" / file_hash[:16] / f"{page:04d}.json"
                    score = json.loads(cache.read_text(encoding="utf-8"))["mean_score"]
                flags = quality_flags(text, is_book, score or 0)
                unit_id = hashlib.sha256(f"{doc_id}:{unit_no}:{page}:{section}".encode()).hexdigest()[:20]
                units.append((unit_id, doc_id, page, section, text, score,
                              json.dumps(flags, ensure_ascii=False)))
                for parent_start, parent_end, parent_tokens in token_spans(text, 700):
                    parent_text = text[parent_start:parent_end]
                    parent_id = hashlib.sha256(f"{unit_id}:{parent_start}:{parent_end}".encode()).hexdigest()[:20]
                    parents.append((parent_id, unit_id, parent_start, parent_end, parent_text, parent_tokens))
                    for child_start, child_end, child_tokens in token_spans(parent_text, 230, 25):
                        start, end = parent_start + child_start, parent_start + child_end
                        part = text[start:end]
                        chunk_id = hashlib.sha256(f"{unit_id}:{start}:{end}:{part}".encode()).hexdigest()[:20]
                        rows.append((chunk_id, doc_id, page, section, len(rows), part, unit_id,
                                     parent_id, start, end, child_tokens,
                                     json.dumps(quality_flags(part, is_book, score or 0), ensure_ascii=False)))
            if not rows:
                raise RuntimeError("No extractable text")
        except Exception as exc:
            status, error, units, parents, rows = "failed", str(exc), [], [], []
        conn.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?)",
                     (doc_id, path.name, str(path.resolve()), file_hash, status, error, PARSER_VERSION))
        conn.executemany("INSERT INTO units VALUES (?,?,?,?,?,?,?)", units)
        conn.executemany("INSERT INTO parents VALUES (?,?,?,?,?,?)", parents)
        conn.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        summary.append({"name": path.name, "status": status, "chunks": len(rows),
                        "reused": False, "error": error})
        print(f"{path.name}: {status}, {len(rows)} chunks{f', {error}' if error else ''}", flush=True)
        if progress:
            progress(file_number, len(paths), path.name, status)
    conn.commit()
    conn.close()
    (ROOT / "data" / "ingest_status.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if any(row["status"] == "failed" for row in summary):
        temp.unlink()
        raise RuntimeError("One or more files failed; kept the previous index. See data/ingest_status.json")
    temp.replace(output)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path, help="Files to index; default: selected source inventory")
    args = parser.parse_args()
    if args.paths:
        paths = args.paths
    else:
        inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
        paths = [Path(inventory["source"]) / row["name"] for row in inventory["files"] if row["selected"]]
    if any(not path.is_file() for path in paths):
        raise SystemExit("One or more source files are missing")
    from indexing import rebuild

    rebuild(paths)


if __name__ == "__main__":
    main()
