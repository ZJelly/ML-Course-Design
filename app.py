"""Local Streamlit interface for evidence-first course document Q&A."""

import hashlib
import io
import json
import os
import sqlite3
import urllib.request
from contextlib import closing
from pathlib import Path
from time import perf_counter

import streamlit as st
import pypdfium2 as pdfium

from ingest import DB, INVENTORY, ROOT
from indexing import check_sources, rebuild as rebuild_index, recover
from qa import LOCAL_MODEL, LOCAL_URL, ask
from retrieval import VECTORS, expand_parents, search

st.set_page_config(page_title="可溯源资料问答", layout="wide")
st.markdown("""<style>
@media (max-width: 600px) {
  h1 { font-size: 1.8rem !important; overflow-wrap: anywhere; }
  [data-testid="stMainBlockContainer"] { padding-left: 1rem; padding-right: 1rem; }
}
</style>""", unsafe_allow_html=True)
MAX_UPLOAD_BYTES = 150 * 1024 * 1024
try:
    recover()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()


def validate_upload(name, content):
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".docx", ".md", ".txt"}:
        raise ValueError(f"不支持的文件格式：{name}")
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(f"文件为空或超过 150 MiB：{name}")
    if suffix == ".pdf" and not content.startswith(b"%PDF-"):
        raise ValueError(f"PDF 文件头无效：{name}")
    if suffix == ".docx" and not content.startswith(b"PK"):
        raise ValueError(f"DOCX 文件头无效：{name}")
    if suffix in {".md", ".txt"}:
        content.decode("utf-8-sig")


def selected_paths():
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
    source = Path(inventory["source"])
    return [source / row["name"] for row in inventory["files"] if row["selected"]]


def rebuild(progress=None):
    uploads = ROOT / "data" / "uploads"
    paths = selected_paths() + sorted(path for path in uploads.glob("*") if path.is_file()) if uploads.exists() else selected_paths()
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("盘点中的源文件已移动，请先重跑 inventory.py")
    rebuild_index(paths, progress=progress)
    st.cache_data.clear()
    st.session_state.pop("result", None)


def document_status():
    if not DB.exists():
        return []
    with closing(sqlite3.connect(DB)) as conn:
        return conn.execute("SELECT name,status,error FROM documents ORDER BY name").fetchall()


def source_health():
    if not DB.exists():
        return []
    return check_sources(DB)


@st.cache_data(show_spinner=False)
def pdf_page(path, page):
    document = pdfium.PdfDocument(path)
    image = document[page - 1].render(scale=1.6).to_pil()
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def source_path(chunk_id):
    with closing(sqlite3.connect(DB)) as conn:
        row = conn.execute("""
            SELECT d.path FROM chunks c JOIN documents d ON c.document_id=d.id WHERE c.id=?
            UNION ALL
            SELECT d.path FROM parents p JOIN units u ON p.unit_id=u.id
            JOIN documents d ON u.document_id=d.id WHERE p.id=?
        """, (chunk_id, chunk_id)).fetchone()
    return Path(row[0]) if row else None


st.title("可溯源资料问答")
st.caption("本机知识库 · 回答只基于已导入资料 · PDF 引用使用阅读器页码")

with st.sidebar:
    st.header("知识库")
    status = document_status()
    if status:
        st.metric("已导入文件", sum(state == "ok" for _, state, _ in status))
        st.caption(f"{sum(state == 'failed' for _, state, _ in status)} 个文件失败")
        with st.expander("逐文件状态"):
            for name, state, error in status:
                st.write(f"{'✓' if state == 'ok' else '×'} {name}")
                if error:
                    st.caption(error)
    else:
        st.info("尚无索引。先导入测试资料。")

    if DB.exists():
        for problem in source_health():
            st.warning(problem)
    attempt_path = ROOT / "data" / "ingest_status.json"
    if attempt_path.exists():
        failed = [row for row in json.loads(attempt_path.read_text(encoding="utf-8")) if row["status"] == "failed"]
        if failed:
            with st.expander(f"上次导入失败：{len(failed)} 个文件"):
                for row in failed:
                    st.error(f"{row['name']}：{row['error']}")

    if os.getenv("RAG_SEND_EVIDENCE") != "0" and os.getenv("RAG_API_URL", LOCAL_URL).startswith(("http://127.0.0.1:", "http://localhost:")):
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as response:
                models = {row["name"] for row in json.load(response).get("models", [])}
            if LOCAL_MODEL in models:
                st.caption(f"本机生成模型已就绪：{LOCAL_MODEL}")
            else:
                st.warning(f"本机未找到生成模型 {LOCAL_MODEL}；仅显示原文摘录。")
        except Exception:
            st.warning("本机 Ollama 服务未连接；仅显示原文摘录。")

    uploads = st.file_uploader("添加本地文件", type=["pdf", "docx", "md", "txt"], accept_multiple_files=True,
                               help="文件只保存在本机 data/uploads，不会自动发送到模型 API。")
    if st.button("导入并重建索引", use_container_width=True):
        added = []
        try:
            folder = ROOT / "data" / "uploads"
            folder.mkdir(parents=True, exist_ok=True)
            for upload in uploads or []:
                if upload.size > MAX_UPLOAD_BYTES:
                    raise ValueError(f"文件超过 150 MiB：{upload.name}")
                content = upload.getvalue()
                validate_upload(upload.name, content)
                safe_name = Path(upload.name).name
                target = folder / f"{hashlib.sha256(content).hexdigest()[:12]}_{safe_name}"
                if not target.exists():
                    target.write_bytes(content)
                    added.append(target)
            bar = st.progress(0, text="准备解析文件")
            def update_progress(current, total, name, state):
                bar.progress(min(0.8, 0.8 * current / total), text=f"{current}/{total} · {name} · {state}")
            with st.spinner("正在解析文件并生成检索索引…"):
                rebuild(progress=update_progress)
            bar.progress(1.0, text="索引与向量已更新")
            st.success("索引已更新")
            st.rerun()
        except Exception as exc:
            for target in added:
                target.unlink(missing_ok=True)
            st.error(f"导入失败：{exc}")

    upload_folder = ROOT / "data" / "uploads"
    existing_uploads = sorted(path for path in upload_folder.glob("*") if path.is_file()) if upload_folder.exists() else []
    if existing_uploads:
        with st.expander(f"已上传文件（{len(existing_uploads)}）"):
            for path in existing_uploads:
                label = path.name[13:] if len(path.name) > 13 and path.name[12] == "_" else path.name
                if st.button(f"移除 {label}", key=f"remove_{path.name}"):
                    trash = upload_folder / ".trash"
                    trash.mkdir(exist_ok=True)
                    parked = trash / path.name
                    try:
                        if parked.exists():
                            raise FileExistsError("待恢复文件已存在")
                        path.replace(parked)
                        with st.spinner("正在移除文件并重建索引…"):
                            rebuild()
                        parked.unlink()
                        st.success(f"已移除 {label}")
                        st.rerun()
                    except Exception as exc:
                        if parked.exists():
                            parked.replace(path)
                        st.error(f"移除失败，文件已恢复：{exc}")

if not DB.exists() or not VECTORS.exists():
    st.info("请先在左侧导入资料，或按 README 运行导入命令。")
    st.stop()

with st.form("question"):
    question = st.text_area("问题", placeholder="请输入关于资料的问题", height=100)
    submitted = st.form_submit_button("完整问答（本机模型）", type="primary")
    quick_submitted = st.form_submit_button("快速查原文（关键词）")

if submitted or quick_submitted:
    st.session_state.pop("result", None)
    if not question.strip():
        st.warning("请输入问题。")
    else:
        started = perf_counter()
        progress = st.empty()
        try:
            if quick_submitted:
                progress.info("正在用关键词查找原文…")
                hits = search(question.strip(), method="bm25", top_k=3)
                st.session_state["result"] = {
                    "answer": "关键词检索只展示候选原文；请展开引用并核对原页，尚未生成答案。" if hits else "关键词未找到候选原文。",
                    "sources": expand_parents(hits) if hits else [],
                    "semantic": [], "keyword": hits, "hybrid": [], "facets": [],
                    "mode": "quick", "status": "extractive", "claims": [], "missing": [], "quick": True,
                }
            else:
                progress.info("正在定位证据；首次提问需加载本地 BGE 模型，可能稍慢。")
                timing = {}
                def on_retrieved(evidence):
                    retrieval_seconds = perf_counter() - started
                    progress.info(f"证据检索完成（{retrieval_seconds:.1f} 秒，候选 {len(evidence['selected'])} 处）；本机 Qwen 正在组织回答，CPU 推理通常还需数十秒。")
                    timing["retrieval_seconds"] = retrieval_seconds
                st.session_state["result"] = ask(question.strip(), on_retrieved=on_retrieved)
                st.session_state["result"].update(timing)
            st.session_state["result"]["elapsed_seconds"] = perf_counter() - started
        except Exception as exc:
            st.error(f"回答失败：{exc}")
        finally:
            progress.empty()

result = st.session_state.get("result")
if result:
    st.subheader("回答")
    st.caption({"answered": "已回答", "partial": "部分回答", "refused": "证据不足，已拒答",
                "extractive": "原文摘录，尚未生成回答"}.get(result.get("status"), result["mode"]))
    st.write(result["answer"])
    st.caption({"extractive": "本地摘录模式：请核对原文后使用。", "api": "模型生成模式：证据标签和原句已校验，语义支持性仍需人工核对。",
                "refused": "现有证据不足以回答。", "quick": "快速关键词检索：未运行 BGE 或 Qwen，候选原文不能当作答案。"}[result["mode"]])
    if "elapsed_seconds" in result:
        timing = f"本次用时 {result['elapsed_seconds']:.1f} 秒"
        if "retrieval_seconds" in result:
            timing += f"；首次证据检索 {result['retrieval_seconds']:.1f} 秒"
        st.caption(timing)

    if result.get("claims"):
        st.subheader("逐条结论与对应原句")
        for number, claim in enumerate(result["claims"], 1):
            st.write(f"{number}. {claim['text']}")
            st.caption(f"证据 {claim['source_id']} · 原句：{claim['quote']}")
    if result.get("missing") and result.get("status") == "partial":
        st.warning("仍缺证据：" + "；".join(result["missing"]))

    if result["sources"]:
        st.subheader("引用原文")
        for row in result["sources"]:
            location = f"PDF 第 {row['page']} 页" if row["page"] else row["section"] or "正文"
            with st.expander(f"{row['name']} · {location} · {row['id']}"):
                flags = json.loads(row.get("flags", "[]"))
                if any(flag in flags for flag in ("low_ocr_score", "code", "formula", "table_possible", "diagram_possible")):
                    st.warning("此片段可能含 OCR、代码、公式、表或图的识别误差，请打开原页核对。")
                st.text(row["text"])
                if st.button("打开原文件对应页", key=f"open_{row['id']}"):
                    st.session_state["open_source"] = row["id"]
                if st.session_state.get("open_source") == row["id"]:
                    path = source_path(row["id"])
                    if path and path.exists() and path.suffix.lower() == ".pdf" and row["page"]:
                        st.image(pdf_page(str(path), row["page"]), caption=f"{path.name} · PDF 第 {row['page']} 页")
                    elif path and path.exists():
                        st.download_button("打开源文件副本", path.read_bytes(), file_name=path.name, key=f"download_{row['id']}")
                    else:
                        st.error("源文件已移动，无法打开。")

    st.subheader("检索详情")
    methods = [("关键词 Top 3", "keyword")] if result.get("quick") else [
        ("语义 Top 5", "semantic"), ("关键词 Top 5", "keyword"), ("融合 Top 5", "hybrid")]
    for tab, (_, method) in zip(st.tabs([label for label, _ in methods]), methods):
        with tab:
            if method == "hybrid":
                st.caption("RRF 排名分数，只用于排序；不能与语义相似度比较。")
            for rank, row in enumerate(result[method], 1):
                location = f"第 {row['page']} 页" if row["page"] else row["section"] or "正文"
                with st.expander(f"{rank}. {row['name']} · {location} · 分数 {row['score']:.3f}"):
                    st.caption(row["id"])
                    st.text(row["text"])
