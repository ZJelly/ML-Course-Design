"""Serve the local document Q&A page and its upload/retrieval endpoints."""
import hashlib
import json
import mimetypes
import sqlite3
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, unquote, urlsplit

from indexing import rebuild
from ingest import DB, INVENTORY

ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / 'data' / 'uploads'
MAX_UPLOAD_BYTES = 150 * 1024 * 1024
INDEX_LOCK = Lock()


def documents():
    with sqlite3.connect(DB) as conn:
        rows = conn.execute('SELECT name, path, status, error FROM documents ORDER BY name').fetchall()
    return [{'name': name, 'uploaded': Path(path).parent == UPLOADS,
             'status': status, 'error': error} for name, path, status, error in rows]


def all_paths():
    inventory = json.loads(INVENTORY.read_text(encoding='utf-8'))
    course = [Path(inventory['source']) / row['name'] for row in inventory['files'] if row['selected']]
    uploads = sorted(path for path in UPLOADS.iterdir() if path.is_file()) if UPLOADS.exists() else []
    paths = course + uploads
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError('课程资料已移动，请重新盘点资料')
    return paths


def validate_upload(name, content):
    if not name or name != Path(name).name or '/' in name or '\\' in name or '\x00' in name:
        raise ValueError('文件名无效')
    suffix = Path(name).suffix.lower()
    if suffix not in {'.pdf', '.docx', '.md', '.txt'}:
        raise ValueError('仅支持 PDF、DOCX、Markdown 和 TXT')
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise ValueError('文件为空或超过 150 MiB')
    if suffix == '.pdf' and not content.startswith(b'%PDF-'):
        raise ValueError('PDF 文件头无效')
    if suffix == '.docx' and not content.startswith(b'PK'):
        raise ValueError('DOCX 文件头无效')
    if suffix in {'.md', '.txt'}:
        content.decode('utf-8-sig')


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / 'docs'), **kwargs)

    def json_response(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = urlsplit(self.path)
        if route.path == '/api/capabilities':
            return self.json_response(200, {'local': True, 'upload': True})
        if route.path == '/api/documents':
            with INDEX_LOCK:
                return self.json_response(200, {'documents': documents()})
        if route.path == '/api/search':
            question = parse_qs(route.query).get('q', [''])[0].strip()
            if not question or len(question) > 2000:
                return self.json_response(400, {'error': '请输入不超过 2000 字的问题'})
            try:
                from retrieval import evidence_search, expand_parents
                with INDEX_LOCK:
                    selected = evidence_search(question, top_k=5)['selected']
                    rows = expand_parents(selected)
                return self.json_response(200, {'sources': rows, 'limit': 5})
            except Exception as exc:
                return self.json_response(500, {'error': str(exc)})
        if route.path.startswith('/api/files/'):
            name = unquote(route.path.removeprefix('/api/files/'))
            if not name or name != Path(name).name or '/' in name or '\\' in name:
                return self.send_error(404)
            path = UPLOADS / name
            if not path.is_file():
                return self.send_error(404)
            self.send_response(200)
            self.send_header('Content-Type', mimetypes.guess_type(name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(path.stat().st_size))
            self.send_header('Content-Disposition', 'inline' if path.suffix.lower() == '.pdf' else 'attachment')
            self.end_headers()
            with path.open('rb') as stream:
                while block := stream.read(1024 * 1024):
                    self.wfile.write(block)
            return
        return super().do_GET()

    def do_POST(self):
        if self.headers.get('Origin') not in (None, f'http://{self.headers.get("Host")}'):
            return self.send_error(403)
        if self.path == '/api/upload':
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= MAX_UPLOAD_BYTES:
                    raise ValueError('文件为空或超过 150 MiB')
                name = unquote(self.headers.get('X-File-Name', ''))
                content = self.rfile.read(length)
                if len(content) != length:
                    raise ValueError('文件传输不完整')
                validate_upload(name, content)
            except (ValueError, UnicodeDecodeError) as exc:
                return self.json_response(400, {'error': str(exc)})
            with INDEX_LOCK:
                UPLOADS.mkdir(parents=True, exist_ok=True)
                target = UPLOADS / f'{hashlib.sha256(content).hexdigest()[:12]}_{name}'
                added = not target.exists()
                try:
                    if added:
                        target.write_bytes(content)
                    summary = rebuild(all_paths())
                    return self.json_response(200, {'name': target.name, 'summary': summary,
                                                     'documents': documents()})
                except Exception as exc:
                    if added:
                        target.unlink(missing_ok=True)
                    return self.json_response(500, {'error': str(exc)})
        if self.path == '/api/remove':
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length < 1024:
                    raise ValueError('请求无效')
                name = json.loads(self.rfile.read(length))['name']
                if not isinstance(name, str) or name != Path(name).name or '/' in name or '\\' in name:
                    raise ValueError('文件名无效')
            except (ValueError, KeyError, TypeError):
                return self.json_response(400, {'error': '移除请求无效'})
            with INDEX_LOCK:
                target = UPLOADS / name
                if not target.is_file():
                    return self.json_response(404, {'error': '未找到该上传文件'})
                trash = UPLOADS / '.trash'
                trash.mkdir(exist_ok=True)
                parked = trash / name
                if parked.exists():
                    return self.json_response(409, {'error': '待恢复文件已存在'})
                try:
                    target.replace(parked)
                    rebuild(all_paths())
                    parked.unlink()
                    return self.json_response(200, {'documents': documents()})
                except Exception as exc:
                    if parked.exists():
                        parked.replace(target)
                    return self.json_response(500, {'error': str(exc)})
        if self.path != '/api/ask':
            return self.send_error(404)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length < 16384:
                raise ValueError('问题请求过长或为空')
            question = json.loads(self.rfile.read(length))['question'].strip()
            if not question or len(question) > 2000:
                raise ValueError('请输入不超过 2000 字的问题')
        except (ValueError, KeyError, TypeError):
            return self.send_error(400)
        self.send_response(200)
        self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()

        def emit(kind, data):
            self.wfile.write((json.dumps({'kind': kind, 'data': data}, ensure_ascii=False) + '\n').encode())
            self.wfile.flush()

        try:
            from qa import ask
            from retrieval import expand_parents
            with INDEX_LOCK:
                result = ask(question, on_retrieved=lambda evidence: emit('evidence', expand_parents(evidence['selected'])))
            emit('answer', result)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            emit('error', str(exc))


if __name__ == '__main__':
    print('统一问答页面：http://127.0.0.1:8766/  (Ctrl+C 停止)', flush=True)
    ThreadingHTTPServer(('127.0.0.1', 8766), Handler).serve_forever()
