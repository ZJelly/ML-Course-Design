import unittest
import shutil
import sqlite3
import hashlib
import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import indexing
import ocr_book
import qa
from ingest import chunks, extract, quality_flags, section_title, token_spans
from qa import REFUSAL, source_quote, validate_citations, validate_claims
from retrieval import expand_query, tokenize, evidence_quality, keyword_evidence, evidence_key
from retrieval import definition_excerpt, definition_topic


class CoreTests(unittest.TestCase):
    def test_definition_prefers_explanation_of_requested_topic(self):
        topic = definition_topic('选择排序是什么')
        explanation = '主要思想：每一趟从待排序的元素中选出最小值，放到已排序部分的末尾。'
        self.assertEqual(definition_excerpt('选择排序\n' + explanation, topic), explanation)
        self.assertIsNone(definition_excerpt('选择排序--堆排序\n' + explanation, topic))
        self.assertIsNone(definition_topic('冒泡排序提前结束的条件是什么？'))

    def test_uploaded_text_deduplicates_by_passage_not_entire_document(self):
        first = {'name': 'notes.txt', 'page': None, 'section': '正文', 'id': 'child1', 'parent_id': 'p1'}
        second = dict(first, id='child2', parent_id='p2')
        self.assertNotEqual(evidence_key(first), evidence_key(second))
        self.assertEqual(evidence_key(first), evidence_key(dict(first, id='child3')))

    def test_evidence_screening_keeps_facts_and_filters_question_only_pages(self):
        self.assertIsNone(evidence_quality({'text': '循环队列：如何判断队空和队满？'}, '循环队列如何判满'))
        self.assertIsNotNone(evidence_quality({'text': '项目的联系编号为 271828。'}, '项目编号是什么'))
        code = {'text': '冒泡排序：当本趟没有交换时提前结束。\nif (!swapped) break;', 'flags': '["code"]'}
        self.assertEqual(evidence_quality(code, '冒泡排序结束条件')[1], 0)
        exercise = {'text': '冒泡排序：练习\n请给出下面一组数据经过每一趟排序的结果。'}
        self.assertGreater(evidence_quality(exercise, '冒泡排序结束条件')[1], 0)
        multiple_choice = {'text': '采用的算法是？\nA. 选择排序\nB. 希尔排序\nC. 归并排序\nD. 快速排序'}
        self.assertGreater(evidence_quality(multiple_choice, '选择排序是什么')[1], 0)
        self.assertEqual(evidence_quality(multiple_choice, '选择排序的选择题')[1], 0)

    def test_keyword_evidence_does_not_return_heading_or_unrelated_character_hits(self):
        rows = [{'id': 'a', 'name': 'notes.txt', 'page': None, 'section': '正文', 'score': 20,
                 'text': '循环队列：如何判断队空和队满？'},
                {'id': 'b', 'name': 'notes.txt', 'page': None, 'section': '解答', 'score': 10,
                 'text': '循环队列判满的条件是队尾的下一位置等于队头。'}]
        with patch('retrieval.search', return_value=rows), patch('retrieval.expand_parents', side_effect=lambda x: x):
            self.assertEqual([r['id'] for r in keyword_evidence('循环队列如何判满')], ['b'])
            self.assertEqual(keyword_evidence('借书期限'), [])

    def test_chunk_size_and_overlap(self):
        text = "第一段。\n" + "图的遍历" * 160
        parts = chunks(text, limit=120)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(0 < len(part) <= 120 for part in parts))
        self.assertIn("图的遍历", "".join(parts))

    def test_token_offsets_and_quality_flags(self):
        text = "第一章\n" + "图的遍历方法包括深度优先和广度优先。" * 100
        spans = list(token_spans(text, 230, 25))
        self.assertGreater(len(spans), 1)
        self.assertTrue(all(text[start:end] and count <= 230 for start, end, count in spans))
        self.assertEqual(section_title("第6章", "第6章 树和二叉树", True), "第6章 树和二叉树")
        self.assertEqual(section_title("普通高校本科计算机专业 8 第 章 查 找 本章学习目标", "第7章 图", True),
                         "第8章 查找")
        self.assertEqual(section_title("普通高校本科计算机专业\n8\n第\n章\n查\n找", "第7章 图", True),
                         "第8章 查找")
        self.assertIn("diagram_possible", quality_flags("图 6.8 树的孩子兄弟表示", True, 0.9))
        self.assertIn("code", quality_flags("while (x) return y;", True, 0.9))

    def test_chinese_tokens(self):
        self.assertIn("栈", tokenize("栈是后进先出的线性表"))

    def test_course_acronym_expansion(self):
        self.assertIn("先进先出 队列", expand_query("FIFO 是什么"))
        self.assertEqual(expand_query("普通问题"), "普通问题")

    def test_markdown_sections(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.md"
            path.write_text("# 栈\n后进先出\n## 队列\n先进先出\n", encoding="utf-8")
            parts = list(extract(path, "unused", None))
        self.assertEqual([(section, text) for _, section, text in parts],
                         [("栈", "后进先出"), ("队列", "先进先出")])

    def test_utf8_txt(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.txt"
            path.write_text("图的遍历", encoding="utf-8")
            self.assertEqual(list(extract(path, "unused", None)), [(None, "正文", "图的遍历")])

    def test_generated_citations_must_match_evidence(self):
        sources = [{"id": "a" * 20}]
        self.assertEqual(validate_citations("结论 [" + "a" * 20 + "]", sources), "结论 [" + "a" * 20 + "]")
        with self.assertRaises(RuntimeError):
            validate_citations("结论 [" + "b" * 20 + "]", sources)
        with self.assertRaises(RuntimeError):
            validate_citations("无引用", sources)
        with self.assertRaises(RuntimeError):
            validate_citations("结论 [" + "a" * 20 + "]，另见 [1]", sources)
        self.assertEqual(validate_citations(REFUSAL, sources), REFUSAL)

    def test_answer_reports_retrieval_once(self):
        evidence = {"bm25": [], "semantic": [], "hybrid": [], "selected": [], "facets": []}
        seen = []
        with patch.object(qa, "evidence_search", return_value=evidence) as lookup:
            result = qa.ask("不存在的内容", on_retrieved=seen.append)
        self.assertEqual(result["status"], "refused")
        self.assertEqual(seen, [evidence])
        lookup.assert_called_once()

    def test_claim_quote_must_match_source_even_with_whitespace(self):
        source = {"id": "a" * 20, "text": "通过多次重复比较、交换相邻记录而实现排序；每一趟的 效果不同。",
                  "section": "冒泡排序"}
        payload = {"status": "answered", "claims": [{"text": "这是冒泡排序。", "source": "S1",
                                                    "quote": "通过多次重复比较、交换相邻记录而实现排序；每一趟的效果不同。"}],
                   "missing": []}
        self.assertIn("的 效果", validate_claims(payload, [source])["claims"][0]["quote"])
        with self.assertRaises(RuntimeError):
            source_quote(source["text"], "这段原文没有出现在证据中")

    def test_interrupted_pair_publish_recovers_both_files(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            db = base / "index.sqlite3"
            vectors = base / "embeddings.npz"
            with closing(sqlite3.connect(db)) as conn:
                conn.execute("CREATE TABLE chunks (id TEXT PRIMARY KEY)")
                conn.execute("INSERT INTO chunks VALUES ('original')")
                conn.commit()
            np.savez_compressed(vectors, ids=np.array(["original"]), vectors=np.ones((1, 2)))
            shutil.copy2(db, base / "index.backup.sqlite3")
            shutil.copy2(vectors, base / "embeddings.backup.npz")
            np.savez_compressed(vectors, ids=np.array(["new"]), vectors=np.ones((1, 2)))
            with patch.object(indexing, "DB", db), patch.object(indexing, "VECTORS", vectors):
                self.assertFalse(indexing.aligned())
                indexing.recover()
                self.assertTrue(indexing.aligned())
            self.assertFalse((base / "index.backup.sqlite3").exists())

    def test_moved_source_is_reported_without_touching_real_corpus(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / "lesson.md"
            source.write_text("# 测试\n原句", encoding="utf-8")
            db = base / "index.sqlite3"
            with closing(sqlite3.connect(db)) as conn:
                conn.execute("CREATE TABLE documents (name TEXT,path TEXT,sha256 TEXT)")
                conn.execute("INSERT INTO documents VALUES (?,?,?)",
                             (source.name, str(source), hashlib.sha256(source.read_bytes()).hexdigest()))
                conn.commit()
            self.assertEqual(indexing.check_sources(db), [])
            source.rename(base / "moved.md")
            self.assertIn("已移动或删除", indexing.check_sources(db)[0])

    def test_ocr_repairs_partial_cache_and_reports_page_failure(self):
        class FakePage:
            def render(self, scale):
                return SimpleNamespace(to_pil=lambda: object())

        class FakePdf:
            def __len__(self):
                return 1

            def __getitem__(self, index):
                return FakePage()

        with TemporaryDirectory() as folder:
            root = Path(folder)
            book = root / "book.pdf"
            book.write_bytes(b"test fixture")
            cache = root / "ocr" / hashlib.sha256(book.read_bytes()).hexdigest()[:16]
            cache.mkdir(parents=True)
            output = cache / "0001.json"
            output.write_text('{"pdf_page":', encoding="utf-8")
            error = cache / "0001.error.txt"
            error.write_text("older failure", encoding="utf-8")
            calls = []

            def recognize(_image):
                calls.append(1)
                return SimpleNamespace(txts=["测试原文"], scores=[0.95])

            with (patch.object(ocr_book, "BOOK", book), patch.object(ocr_book, "CACHE", root / "ocr"),
                  patch.object(ocr_book.pdfium, "PdfDocument", lambda _path: FakePdf()),
                  patch.object(ocr_book, "RapidOCR", lambda: recognize),
                  patch("sys.argv", ["ocr_book.py", "--page", "1"])):
                ocr_book.main()
                ocr_book.main()
            self.assertEqual(len(calls), 1)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["text"], "测试原文")
            self.assertFalse(error.exists())
            self.assertFalse(output.with_suffix(".json.tmp").exists())

            output.unlink()

            def fail(_image):
                raise RuntimeError("simulated failure")

            with (patch.object(ocr_book, "BOOK", book), patch.object(ocr_book, "CACHE", root / "ocr"),
                  patch.object(ocr_book.pdfium, "PdfDocument", lambda _path: FakePdf()),
                  patch.object(ocr_book, "RapidOCR", lambda: fail),
                  patch("sys.argv", ["ocr_book.py", "--page", "1"])):
                with self.assertRaises(SystemExit):
                    ocr_book.main()
            self.assertTrue(error.exists())
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
