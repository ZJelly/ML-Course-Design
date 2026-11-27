"""Read-only inventory of the course source directory; writes metadata only."""

import hashlib
import json
import os
import zipfile
from pathlib import Path
from xml.etree import ElementTree

SOURCE = Path(os.environ.get("RAG_SOURCE_DIR", Path(__file__).parent / "docs" / "sources"))
OUT = Path(__file__).with_name("source_inventory.json")
TOPIC = {"绪论", "线性表", "栈", "队列", "树与二叉树", "图", "查找", "排序"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def docx_text_length(path):
    with zipfile.ZipFile(path) as archive:
        xml = ElementTree.fromstring(archive.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    return sum(len(node.text or "") for node in xml.findall(".//w:t", ns))


def pdf_stats(path, extract_text):
    from pypdf import PdfReader

    reader = PdfReader(path)
    stats = {"pages": len(reader.pages)}
    if extract_text:
        lengths = [len(page.extract_text() or "") for page in reader.pages]
        stats.update(extractable_chars=sum(lengths), empty_text_pages=sum(n == 0 for n in lengths))
    return stats


def main():
    if not SOURCE.is_dir():
        raise SystemExit(f"Source directory missing: {SOURCE}")
    rows = []
    for path in sorted(SOURCE.iterdir(), key=lambda p: p.name):
        if not path.is_file():
            continue
        row = {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
        row["selected"] = path.suffix.lower() == ".pdf" and (
            path.name == "算法与数据结构.pdf" or path.stem.removeprefix("算法与数据结构-") in TOPIC
        )
        try:
            if path.suffix.lower() == ".pdf":
                row.update(pdf_stats(path, row["selected"]))
            elif path.suffix.lower() == ".docx":
                row["docx_text_chars"] = docx_text_length(path)
        except Exception as exc:
            row["inspection_error"] = str(exc)
        rows.append(row)
    report = {"source": str(SOURCE), "files": rows}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} files; {sum(row['selected'] for row in rows)} selected; inventory: {OUT}")
    assert len({row["sha256"] for row in rows}) == len(rows), "Duplicate file hashes found"


if __name__ == "__main__":
    main()
