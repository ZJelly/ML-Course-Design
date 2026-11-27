"""OCR the scanned textbook into a resumable, local-only page cache."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pypdfium2 as pdfium
from rapidocr import RapidOCR

from inventory import SOURCE

BOOK = SOURCE / "算法与数据结构.pdf"
CACHE = Path(__file__).with_name("data") / "ocr"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--page", type=int, help="OCR one 1-based PDF page")
    args = parser.parse_args()
    digest = hashlib.sha256(BOOK.read_bytes()).hexdigest()[:16]
    folder = CACHE / digest
    folder.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(BOOK)
    engine = RapidOCR()
    pages = [args.page] if args.page else range(1, len(pdf) + 1)
    failed = []
    for number in pages:
        if not 1 <= number <= len(pdf):
            raise ValueError(f"Page out of range: {number}")
        output = folder / f"{number:04d}.json"
        if output.exists():
            try:
                cached = json.loads(output.read_text(encoding="utf-8"))
                if (cached.get("pdf_page") == number
                        and isinstance(cached.get("text"), str)
                        and isinstance(cached.get("line_count"), int)
                        and isinstance(cached.get("mean_score"), (int, float))):
                    output.with_suffix(".error.txt").unlink(missing_ok=True)
                    continue
            except (OSError, ValueError, AttributeError):
                pass
        temporary = output.with_suffix(".json.tmp")
        try:
            image = pdf[number - 1].render(scale=2.5).to_pil()
            result = engine(image)
            lines = result.txts or []
            scores = result.scores or []
            row = {"pdf_page": number, "text": "\n".join(lines),
                   "line_count": len(lines), "mean_score": round(sum(scores) / len(scores), 4) if scores else 0}
            temporary.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(temporary, output)
            output.with_suffix(".error.txt").unlink(missing_ok=True)
            print(f"{number}/{len(pdf)} chars={len(row['text'])} score={row['mean_score']}", flush=True)
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            (folder / f"{number:04d}.error.txt").write_text(str(exc), encoding="utf-8")
            print(f"{number}/{len(pdf)} ERROR {exc}", flush=True)
            failed.append(number)
    if failed:
        raise SystemExit(f"OCR failed on {len(failed)} page(s): {failed}")


if __name__ == "__main__":
    main()
