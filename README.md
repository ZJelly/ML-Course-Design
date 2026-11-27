# 可溯源资料问答 Agent

面向本机文档的检索问答工具。支持上传 PDF、DOCX、Markdown、TXT，解析后建立 BM25 与 BGE 索引。释义题可直接返回原文，其他问题通过本机 Qwen 生成回答。每条回答附原句和出处。

## 启动

已建好环境和索引时，在项目目录运行下面的命令，然后打开 http://127.0.0.1:8766/ 。

```powershell
.\.venv\Scripts\python.exe -X utf8 serve.py
```

左侧“添加文档”用于上传。导入完成后可提问或查原文，上传文件可从列表中移除。“测试记录”保存冻结题首次运行的历史结果。

## 从头准备

使用 Python 3.12。首次模型下载需要网络。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 inventory.py
.\.venv\Scripts\python.exe -X utf8 ocr_book.py
.\.venv\Scripts\python.exe -X utf8 ingest.py
ollama pull qwen3:4b-instruct-2507-q4_K_M
.\.venv\Scripts\python.exe -X utf8 serve.py
```

首批九份资料放在 `docs/sources/`。资料在其他目录时，先设置 `RAG_SOURCE_DIR` 再运行盘点。扫描教材由 OCR 逐页识别，结果缓存在 `data/ocr/`，中断后可继续。上传、移除和建库均会更新本机索引，失败时保留上一份可用索引。

Ollama 默认地址为 `http://127.0.0.1:11434`。BGE 使用固定修订 `7999e1d3359715c523056ef9478215996d62a620`。可通过 `RAG_SEND_EVIDENCE=0` 使用摘录模式。外部兼容服务需要显式设置 `RAG_SEND_EVIDENCE=1`、`RAG_API_URL`、`RAG_MODEL` 和 `RAG_API_KEY`。

## 代码与资料

| 文件或目录 | 用途 |
| --- | --- |
| `serve.py`、`docs/` | 本机 HTTP 服务和网页 |
| `inventory.py`、`ocr_book.py`、`ingest.py` | 盘点、OCR 与解析切分 |
| `indexing.py`、`retrieval.py` | 索引更新、融合检索与证据排序 |
| `qa.py` | 原文摘录、模型回答与引文校验 |
| `evaluation/` | 评测代码、题目和结果记录 |
| `test_core.py` | 核心回归测试 |
| `report_assets/`、报告 MD/DOCX/PDF | 报告正文和当前使用的图表 |
| `data/` | 本机索引、OCR、上传文档和原始实验记录 |
| `app.py` | 旧版 Streamlit 实验入口 |
| `archive/` | 本地历史计划、临时脚本与过期截图 |

## 验证

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest -q test_core
.\.venv\Scripts\python.exe -X utf8 -m evaluation.audit_index
```

冻结 30 题的首轮结果见 `evaluation/holdout_review.md`，配置见 `evaluation/holdout_manifest.json`，当时的提交为 `6a021f6`。当前代码包含后续检索和界面改进。开发诊断保存在 `evaluation/`，原始模型输出与待本人填写的复核表在 `data/evaluation/`。回答正确数和引文支持数仍待本人逐题复核。

## 静态预览与交付

```powershell
.\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory docs
```

静态页面提供浏览器关键词检索、原文和历史记录。本机服务提供上传和完整问答。整理交付包时排除 `.git/`、`.venv/`、`__pycache__/` 和 `archive/`。保留 `data/` 中需要交给教师复核的记录及运行索引，模型权重通过上述命令另行准备。

提交前需要完成本人逐题复核，并确定教师可访问的仓库或云盘地址。九份课程资料的公开再分发许可仍需确认。

## 来源

组件的版本、用途、来源和许可见 `来源与许可证.md`。扫描资料抽查见 `解析抽查.md`。报告说明了 Codex 辅助编程、实验整理和文字修订的参与情况。
