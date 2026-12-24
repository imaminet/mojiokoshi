from __future__ import annotations

import argparse
import asyncio
import fnmatch
import hmac
import html
import json
import os
import re
import shutil
import tempfile
import threading
import time
import unicodedata
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel

from mojiokoshi.transcriber import (
    DEFAULT_DEVICE,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_DIR,
    MODEL_CATALOG,
    MODEL_META,
    SUPPORTED_DEVICES,
    SUPPORTED_MODELS,
    build_md,
    build_srt,
    build_txt,
    compute_waveform_peaks,
    load_audio_16k_mono,
    normalize_language,
    resolve_default_model,
    save_smart_audio,
    transcribe_file,
)

JST = timezone(timedelta(hours=9))
_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_VALID_ITEM_STATUSES = frozenset({"queued", "running", "done", "error"})
_RESERVED_DIR_NAMES = frozenset({"watch_inbox", "eval_set_5clips"})
_WATCH_MEDIA_EXTS = frozenset({
    ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma",
    ".mp4", ".mov", ".mkv", ".webm", ".avi",
})
_DEFAULT_ALLOWED_HOSTS = ("127.0.0.1", "localhost", "[::1]", "::1", "testserver")
_LOCAL_BIND_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_MUTATING_METHODS = frozenset({"POST", "PATCH", "DELETE", "PUT"})
_AUTH_COOKIE_NAME = "mojiokoshi_auth"
_AUTH_EXEMPT_PATHS = frozenset({"/api/health", "/login"})
_AUTH_RATE_WINDOW_SEC = 60.0
_AUTH_RATE_MAX_FAILURES = 5
_MAX_FINISHED_JOBS = 500
_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'"
)
_JOB_PRIVATE_KEYS = frozenset({"txt_path", "srt_path", "md_path"})
MAX_UPLOAD_MB = int(os.environ.get("MOJIOKOSHI_MAX_UPLOAD_MB", "2048"))
MAX_SINGLE_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_CHUNK_BYTES = 16 * 1024 * 1024
MAX_ACTIVE_UPLOADS = 10
_NUM_TOKEN_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?%?")
_ABBR_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{1,}")
_AUDIO_MIME_MAP: dict[str, str] = {
    ".opus": "audio/ogg",
    ".ogg": "audio/ogg",
    ".webm": "audio/webm",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
}
_STATIC_DIR = Path(__file__).resolve().parent / "static"

_ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 192 192">
<rect width="192" height="192" rx="40" fill="#3d6b61"/>
<text x="96" y="128" text-anchor="middle" font-family="sans-serif" font-weight="700" font-size="96" fill="#ffffff">文</text>
</svg>
"""


class SegmentUpdateRequest(BaseModel):
    segments: list[dict[str, Any]] | None = None
    folder: str | None = None
    title: str | None = None


class UploadInitRequest(BaseModel):
    filename: str
    total_size: int = 0
    total_chunks: int = 1
    model: str = DEFAULT_MODEL
    language: str = DEFAULT_LANGUAGE
    device: str = DEFAULT_DEVICE
    hotwords: str = ""
    folder: str = "meetings"
    dict_preset: str = "none"


class RetranscribeRequest(BaseModel):
    model: str = DEFAULT_MODEL
    language: str = DEFAULT_LANGUAGE
    device: str = DEFAULT_DEVICE
    hotwords: str = ""
    dict_preset: str = "none"


class CompareRequest(BaseModel):
    alt_model: str = "haas-ja-v1.5"
    language: str = DEFAULT_LANGUAGE
    device: str = DEFAULT_DEVICE
    dict_preset: str = "none"


def _extract_num_tokens(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", text or "")
    return _NUM_TOKEN_RE.findall(norm)


def _extract_abbr_tokens(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", text or "")
    return [tok.upper() for tok in _ABBR_TOKEN_RE.findall(norm)]


def _attach_compare_diffs(
    base_segments: list[dict[str, Any]],
    alt_segments: list[dict[str, Any]],
    alt_model: str,
) -> tuple[list[dict[str, Any]], int]:
    """既存セグメントとセカンダリモデル出力を時間区間で突き合わせ、数値・略語差分に注記を付ける。"""
    updated: list[dict[str, Any]] = []
    diff_count = 0

    for seg in base_segments:
        new_seg = {
            "start": float(seg.get("start") or 0.0),
            "end": float(seg.get("end") or 0.0),
            "text": str(seg.get("text") or ""),
        }
        s_start = new_seg["start"]
        s_end = max(new_seg["end"], s_start + 0.01)

        overlaps = [
            a for a in alt_segments
            if min(s_end, float(a.get("end") or 0.0)) > max(s_start, float(a.get("start") or 0.0))
        ]
        if not overlaps and alt_segments:
            mid = (s_start + s_end) / 2.0
            nearest = min(
                alt_segments,
                key=lambda a: abs(((float(a.get("start") or 0.0) + float(a.get("end") or 0.0)) / 2.0) - mid),
            )
            overlaps = [nearest]

        alt_text = " ".join(str(a.get("text") or "").strip() for a in overlaps if str(a.get("text") or "").strip()).strip()
        if alt_text:
            base_nums = _extract_num_tokens(new_seg["text"])
            alt_nums = _extract_num_tokens(alt_text)
            base_abbrs = _extract_abbr_tokens(new_seg["text"])
            alt_abbrs = _extract_abbr_tokens(alt_text)

            notes: list[str] = []
            if base_nums != alt_nums:
                b_str = ",".join(base_nums) if base_nums else "なし"
                a_str = ",".join(alt_nums) if alt_nums else "なし"
                notes.append(f"数値の差分候補 ({b_str} vs {a_str})")
            if base_abbrs != alt_abbrs:
                b_str = ",".join(base_abbrs) if base_abbrs else "なし"
                a_str = ",".join(alt_abbrs) if alt_abbrs else "なし"
                notes.append(f"略語の差分候補 ({b_str} vs {a_str})")

            if notes:
                new_seg["alt_model"] = alt_model
                new_seg["alt_text"] = alt_text
                new_seg["diff_note"] = " / ".join(notes)
                diff_count += 1

        updated.append(new_seg)

    return updated, diff_count


def _now_iso() -> str:
    return datetime.now(JST).isoformat(timespec="seconds")


def _sanitize_filename(name: str) -> str:
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    base = _INVALID_FILENAME_CHARS.sub("_", base)
    base = base.strip().rstrip(". ")
    if not base:
        return ""
    p = Path(base)
    stem = p.stem
    if stem.upper() in _WINDOWS_RESERVED_NAMES:
        base = f"_{base}"
    return base


def _sanitize_alt_model(val: Any) -> str:
    cleaned = _CONTROL_CHARS_RE.sub("", str(val or "")).strip()
    return cleaned[:64]


def _parse_allowed_hosts(raw: str | None) -> list[str]:
    hosts = list(_DEFAULT_ALLOWED_HOSTS)
    if raw:
        for part in raw.split(","):
            entry = part.strip().lower()
            if entry and entry not in hosts:
                hosts.append(entry)
    return hosts


def _strip_host_port(host_header: str) -> str:
    value = (host_header or "").strip().lower()
    if not value:
        return ""
    if value.startswith("["):
        end = value.find("]")
        if end != -1:
            return value[: end + 1]
        return value
    if value.count(":") == 1:
        host, _port = value.rsplit(":", 1)
        return host
    return value


def _is_host_allowed(host_header: str, allowed_hosts: list[str]) -> bool:
    raw = (host_header or "").strip().lower()
    if not raw:
        return False
    stripped = _strip_host_port(raw)
    for pattern in allowed_hosts:
        pat = pattern.strip().lower()
        if not pat:
            continue
        if pat == "*":
            return True
        if raw == pat or stripped == pat:
            return True
        if pat.startswith("[") and pat.endswith("]") and stripped == pat[1:-1]:
            return True
        if fnmatch.fnmatch(stripped, pat):
            return True
    return False


def _is_local_bind_host(host: str) -> bool:
    return (host or "").strip().lower() in _LOCAL_BIND_HOSTS


def _is_https_request(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return proto == "https"


def _extract_bearer_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            return token
    return None


def _is_authenticated(request: Request, expected_token: str) -> bool:
    bearer = _extract_bearer_token(request)
    if bearer and hmac.compare_digest(bearer, expected_token):
        return True
    cookie_token = request.cookies.get(_AUTH_COOKIE_NAME)
    if cookie_token and hmac.compare_digest(cookie_token, expected_token):
        return True
    return False


def _sanitize_single_line(value: Any, max_len: int) -> str:
    cleaned = _CONTROL_CHARS_RE.sub("", str(value or "")).strip()
    return cleaned[:max_len]


def _validate_language(language: str | None) -> str:
    try:
        norm = normalize_language(language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return norm or DEFAULT_LANGUAGE


def _apply_security_headers(response: Response) -> Response:
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = _CSP_HEADER
    return response


def _client_ip(request: Request) -> str:
    cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
    if cf_ip:
        return cf_ip
    if request.client and request.client.host:
        return str(request.client.host)
    return "unknown"


def _build_login_page(error_msg: str = "") -> str:
    err_html = ""
    if error_msg:
        err_html = f'<p class="err">{html.escape(error_msg)}</p>'
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>mojiokoshi — ログイン</title>
<style>
  body {{
    margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    background: #f4f5f2; color: #1d2824; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  }}
  .card {{
    width: min(360px, 90vw); background: #fff; border: 1px solid #d7dfdb; border-radius: 14px;
    padding: 28px 24px; box-shadow: 0 8px 28px rgba(31, 56, 49, 0.08);
  }}
  h1 {{ margin: 0 0 8px; font-size: 20px; color: #2f554d; }}
  p {{ margin: 0 0 18px; font-size: 13px; color: #54635e; line-height: 1.5; }}
  .err {{ color: #b42318; background: #fef3f2; border: 1px solid #fecdca; padding: 8px 10px; border-radius: 8px; }}
  input[type="password"] {{
    width: 100%; box-sizing: border-box; padding: 10px 12px; border: 1px solid #c6d1cc;
    border-radius: 8px; font-size: 14px; margin-bottom: 12px;
  }}
  button {{
    width: 100%; padding: 10px 12px; border: 0; border-radius: 8px; background: #3d6b61;
    color: #fff; font-size: 14px; font-weight: 600; cursor: pointer;
  }}
  button:hover {{ background: #2f554d; }}
</style>
</head>
<body>
  <form class="card" method="post" action="/login">
    <h1>mojiokoshi</h1>
    <p>アクセストークンを入力して続行してください。</p>
    {err_html}
    <input type="password" name="token" placeholder="アクセストークン" autocomplete="current-password" required autofocus>
    <button type="submit">ログイン</button>
  </form>
</body>
</html>
"""


def _make_item_id(out_dir: Path, filename: str) -> str:
    stamp = datetime.now(JST).strftime("%Y%m%d_%H%M%S")
    stem = _sanitize_filename(Path(filename).stem)[:48] or "audio"
    base_id = f"{stamp}_{stem}"
    candidate = base_id
    num = 2
    while (out_dir / candidate).exists():
        candidate = f"{base_id}_{num}"
        num += 1
    return candidate


def _resolve_item_dir(out_dir: Path, item_id: str) -> Path:
    if not item_id or "/" in item_id or "\\" in item_id or ".." in item_id:
        raise HTTPException(status_code=400, detail="不正なアイテムIDです")
    root = out_dir.resolve()
    target = (root / item_id).resolve()
    if target.parent != root:
        raise HTTPException(status_code=400, detail="不正なアイテムIDです")
    return target


def _is_valid_item_meta(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    if not isinstance(data.get("id"), str) or not data["id"]:
        return False
    if data.get("status") not in _VALID_ITEM_STATUSES:
        return False
    if not isinstance(data.get("segments"), list):
        return False
    return True


def _read_meta(item_dir: Path) -> dict[str, Any] | None:
    meta_path = item_dir / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not _is_valid_item_meta(data):
        return None
    return data


def _write_meta(item_dir: Path, meta: dict[str, Any]) -> None:
    item_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = item_dir / "meta.json.tmp"
    meta_path = item_dir / "meta.json"
    tmp_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp_path, meta_path)


def _write_transcript_files(item_dir: Path, meta: dict[str, Any]) -> tuple[Path, Path, Path]:
    segments = meta.get("segments") or []
    txt_text = build_txt(segments)
    srt_text = build_srt(segments)
    md_text = build_md(meta, segments)

    txt_path = item_dir / "transcript.txt"
    srt_path = item_dir / "transcript.srt"
    md_path = item_dir / "transcript.md"
    txt_path.write_text(txt_text, encoding="utf-8", newline="\n")
    srt_path.write_text(srt_text, encoding="utf-8", newline="\n")
    md_path.write_text(md_text, encoding="utf-8", newline="\n")
    return txt_path, srt_path, md_path


def _summarize_item(meta: dict[str, Any], matched_snippet: str | None = None) -> dict[str, Any]:
    segments = meta.get("segments") or []
    diff_count = sum(1 for seg in segments if isinstance(seg, dict) and seg.get("alt_text"))
    summary: dict[str, Any] = {
        "id": meta.get("id"),
        "title": meta.get("title") or meta.get("original_filename") or meta.get("id"),
        "original_filename": meta.get("original_filename") or meta.get("title") or "",
        "folder": meta.get("folder") or "meetings",
        "created_at": meta.get("created_at") or "",
        "status": meta.get("status") or "queued",
        "model": meta.get("model") or DEFAULT_MODEL,
        "language": meta.get("language") or DEFAULT_LANGUAGE,
        "device": meta.get("device") or DEFAULT_DEVICE,
        "duration": float(meta.get("duration") or 0.0),
        "elapsed": float(meta.get("elapsed") or 0.0),
        "audio_file": meta.get("audio_file"),
        "audio_size_bytes": int(meta.get("audio_size_bytes") or 0),
        "segment_count": int(meta.get("segment_count") if meta.get("segment_count") is not None else len(segments)),
        "diff_count": diff_count,
        "error": meta.get("error"),
    }
    if matched_snippet is not None:
        summary["matched_snippet"] = matched_snippet
    return summary


def create_app(
    output_dir: Path | None = None,
    enable_watch: bool = False,
    watch_interval: float = 3.0,
    auth_token: str | None = None,
    allowed_hosts: list[str] | None = None,
    allow_tunnel_without_token: bool | None = None,
) -> FastAPI:
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    watch_inbox_dir = out_dir / "watch_inbox"
    watch_processed_dir = watch_inbox_dir / "processed"

    configured_token = (
        auth_token if auth_token is not None else (os.environ.get("MOJIOKOSHI_AUTH_TOKEN") or None)
    )
    if configured_token is not None:
        configured_token = configured_token.strip() or None
    if configured_token is not None and len(configured_token) < 16:
        print(
            "警告: MOJIOKOSHI_AUTH_TOKEN が16文字未満です。推測されにくい16文字以上のランダム文字列を推奨します。",
            flush=True,
        )
    effective_allowed_hosts = (
        [h.strip().lower() for h in allowed_hosts if h.strip()]
        if allowed_hosts is not None
        else _parse_allowed_hosts(os.environ.get("MOJIOKOSHI_ALLOWED_HOSTS"))
    )
    if not effective_allowed_hosts:
        effective_allowed_hosts = list(_DEFAULT_ALLOWED_HOSTS)
    allow_tunnel_no_auth = (
        bool(allow_tunnel_without_token)
        if allow_tunnel_without_token is not None
        else os.environ.get("MOJIOKOSHI_ALLOW_TUNNEL_WITHOUT_TOKEN") == "1"
    )

    # 起動時に running / queued のまま残ったアイテムを error に自動復旧
    if out_dir.is_dir():
        for entry in out_dir.iterdir():
            if entry.is_symlink() or not entry.is_dir() or entry.name in _RESERVED_DIR_NAMES:
                continue
            meta = _read_meta(entry)
            if meta is not None and meta.get("status") in ("running", "queued"):
                meta["status"] = "error"
                meta["error"] = "サーバー終了により処理が中断されました（右パネルから再実行できます）"
                try:
                    _write_meta(entry, meta)
                except Exception:
                    pass

    jobs: dict[str, dict[str, Any]] = {}
    item_active_job: dict[str, str] = {}
    uploads: dict[str, dict[str, Any]] = {}
    auth_failures: dict[str, list[float]] = {}
    lock = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1)
    watch_state: dict[str, Any] = {
        "enabled": bool(enable_watch),
        "model": resolve_default_model(),
        "seen": {},
        "stop_event": threading.Event(),
        "thread": None,
    }

    def _is_auth_rate_limited(ip: str) -> bool:
        now = time.monotonic()
        cutoff = now - _AUTH_RATE_WINDOW_SEC
        with lock:
            recent = [t for t in auth_failures.get(ip, []) if t >= cutoff]
            if recent:
                auth_failures[ip] = recent
            else:
                auth_failures.pop(ip, None)
            return len(recent) >= _AUTH_RATE_MAX_FAILURES

    def _record_auth_failure(ip: str) -> bool:
        now = time.monotonic()
        cutoff = now - _AUTH_RATE_WINDOW_SEC
        with lock:
            recent = [t for t in auth_failures.get(ip, []) if t >= cutoff]
            recent.append(now)
            auth_failures[ip] = recent
            return len(recent) >= _AUTH_RATE_MAX_FAILURES

    def _clear_auth_failures(ip: str) -> None:
        with lock:
            auth_failures.pop(ip, None)

    def _prune_finished_jobs_locked() -> None:
        active_jids = set(item_active_job.values())
        finished_ids = [
            jid
            for jid, j in jobs.items()
            if j.get("status") in ("done", "error") and jid not in active_jids
        ]
        overflow = len(finished_ids) - _MAX_FINISHED_JOBS
        if overflow > 0:
            for jid in finished_ids[:overflow]:
                jobs.pop(jid, None)

    def _cleanup_stale_uploads(max_age_sec: float = 3600.0) -> int:
        now = time.monotonic()
        stale_dirs: list[str] = []
        with lock:
            for up_id, sess in list(uploads.items()):
                created = float(sess.get("created_at") or 0.0)
                if now - created >= max_age_sec:
                    uploads.pop(up_id, None)
                    tmpdir_val = sess.get("tmpdir")
                    if tmpdir_val:
                        stale_dirs.append(str(tmpdir_val))
        for d in stale_dirs:
            shutil.rmtree(d, ignore_errors=True)
        return len(stale_dirs)

    def _shutdown() -> None:
        watch_state["stop_event"].set()
        executor.shutdown(wait=False, cancel_futures=True)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            _shutdown()

    app = FastAPI(title="mojiokoshi", version="0.2.0", lifespan=_lifespan)

    @app.middleware("http")
    async def _security_middleware(request: Request, call_next):
        host_header = request.headers.get("host", "")
        if not _is_host_allowed(host_header, effective_allowed_hosts):
            return _apply_security_headers(
                JSONResponse(status_code=400, content={"detail": "許可されていない Host ヘッダーです"})
            )

        is_tunnel = bool(request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for"))
        if is_tunnel and not configured_token and not allow_tunnel_no_auth:
            return _apply_security_headers(
                JSONResponse(
                    status_code=403,
                    content={"detail": "Cloudflare Tunnel経由でアクセスする場合は MOJIOKOSHI_AUTH_TOKEN を設定してください"},
                )
            )

        path = request.url.path
        client_ip = _client_ip(request)
        if configured_token and path not in _AUTH_EXEMPT_PATHS:
            if _is_auth_rate_limited(client_ip):
                return _apply_security_headers(
                    JSONResponse(
                        status_code=429,
                        content={"detail": "試行回数が上限を超えました。しばらく待ってから再試行してください"},
                    )
                )
            if not _is_authenticated(request, configured_token):
                has_credential_attempt = bool(
                    _extract_bearer_token(request) or request.cookies.get(_AUTH_COOKIE_NAME)
                )
                if request.method == "GET" and path == "/" and not has_credential_attempt:
                    return _apply_security_headers(HTMLResponse(_build_login_page(), status_code=200))
                if _record_auth_failure(client_ip):
                    return _apply_security_headers(
                        JSONResponse(
                            status_code=429,
                            content={"detail": "試行回数が上限を超えました。しばらく待ってから再試行してください"},
                        )
                    )
                return _apply_security_headers(JSONResponse(status_code=401, content={"detail": "認証が必要です"}))

        if request.method in _MUTATING_METHODS and path != "/login":
            sec_fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
            if sec_fetch_site == "cross-site":
                return _apply_security_headers(
                    JSONResponse(status_code=403, content={"detail": "クロスサイトリクエストは拒否されました"})
                )
            has_client_hdr = request.headers.get("x-mojiokoshi-client") == "1"
            has_bearer = _extract_bearer_token(request) is not None
            if not has_client_hdr and not has_bearer:
                return _apply_security_headers(
                    JSONResponse(
                        status_code=403,
                        content={"detail": "X-Mojiokoshi-Client ヘッダーが必要です"},
                    )
                )

        response = await call_next(request)
        return _apply_security_headers(response)

    def _run_item_job(
        job_id: str,
        item_id: str,
        source_path: Path,
        cleanup_dir: str | None,
        save_audio: bool,
        model: str,
        language: str,
        device: str,
        hotwords: str | None,
        dict_preset: str | None,
    ) -> None:
        item_dir = out_dir / item_id
        with lock:
            job = jobs.get(job_id)
            if job is None:
                if cleanup_dir:
                    shutil.rmtree(cleanup_dir, ignore_errors=True)
                return
            job["status"] = "running"
            job["started_at"] = time.monotonic()
            started_at = job["started_at"]

        meta = _read_meta(item_dir) or {
            "id": item_id,
            "title": source_path.name,
            "original_filename": source_path.name,
            "folder": "meetings",
            "created_at": _now_iso(),
            "status": "running",
            "model": model,
            "language": language,
            "device": device,
            "hotwords": hotwords or "",
            "dict_preset": dict_preset or "none",
            "duration": 0.0,
            "elapsed": 0.0,
            "audio_file": None,
            "audio_size_bytes": 0,
            "segment_count": 0,
            "segments": [],
            "error": None,
        }
        meta["status"] = "running"
        meta["model"] = model
        meta["language"] = language
        meta["device"] = device
        meta["hotwords"] = hotwords or ""
        meta["dict_preset"] = dict_preset or "none"
        meta["error"] = None
        _write_meta(item_dir, meta)

        def on_progress(current_sec: float, total_sec: float | None, text: str) -> None:
            with lock:
                current = jobs.get(job_id)
                if current is None:
                    return
                current["current_sec"] = float(current_sec)
                if total_sec is not None:
                    current["duration"] = float(total_sec)
                    if total_sec > 0:
                        ratio = float(current_sec) / float(total_sec) * 100.0
                        current["progress"] = round(max(0.0, min(100.0, ratio)), 1)
                if text:
                    current["last_text"] = text

        try:
            transcribe_input = source_path
            if save_audio:
                audio_name, audio_size = save_smart_audio(source_path, item_dir)
                meta["audio_file"] = audio_name
                meta["audio_size_bytes"] = audio_size
                _write_meta(item_dir, meta)
                # 保存済み音声がある場合はそのまま推論にも使えるが、元ファイルが無変換コピーと同じか
                # Opus変換済みの場合でも元の source_path はこの try ブロック中は生きているので安全に読める
                transcribe_input = source_path

            result = transcribe_file(
                transcribe_input,
                output_dir=out_dir,
                model_name=model,
                language=language,
                device=device,
                hotwords=hotwords,
                progress_callback=on_progress,
                dict_preset=dict_preset,
                write_outputs=False,
            )

            segments = result.get("segments") or []
            duration = float(result.get("duration") or 0.0)
            elapsed = round(float(result.get("elapsed") or (time.monotonic() - started_at)), 2)
            peaks = result.get("peaks") or []
            if not peaks and meta.get("audio_file"):
                audio_candidate = item_dir / str(meta["audio_file"])
                if audio_candidate.is_file():
                    try:
                        peaks = compute_waveform_peaks(load_audio_16k_mono(audio_candidate))
                    except Exception:
                        peaks = []

            meta["status"] = "done"
            meta["duration"] = round(duration, 2)
            meta["elapsed"] = elapsed
            meta["model"] = str(result.get("model") or model)
            meta["language"] = str(result.get("language") or language)
            meta["device"] = str(result.get("device") or device)
            meta["segments"] = segments
            meta["segment_count"] = len(segments)
            meta["peaks"] = peaks
            meta["error"] = None
            _write_meta(item_dir, meta)
            txt_path, srt_path, md_path = _write_transcript_files(item_dir, meta)

            with lock:
                job = jobs.get(job_id)
                if job is not None:
                    job["status"] = "done"
                    job["progress"] = 100.0
                    job["txt_path"] = str(txt_path.resolve())
                    job["srt_path"] = str(srt_path.resolve())
                    job["md_path"] = str(md_path.resolve())
                    job["txt_text"] = result.get("txt_text") or build_txt(segments)
                    job["duration"] = round(duration, 2)
                    job["elapsed"] = round(elapsed, 1)
                    job["segment_count"] = len(segments)
                    job["model"] = meta["model"]
                    job["language"] = meta["language"]
                    job["audio_file"] = meta.get("audio_file")
                    job["audio_size_bytes"] = meta.get("audio_size_bytes")
                if item_active_job.get(item_id) == job_id:
                    item_active_job.pop(item_id, None)
                _prune_finished_jobs_locked()
        except Exception as exc:
            err_msg = str(exc) or exc.__class__.__name__
            elapsed_err = round(time.monotonic() - started_at, 1)
            meta["status"] = "error"
            meta["error"] = err_msg
            meta["elapsed"] = elapsed_err
            try:
                _write_meta(item_dir, meta)
            except Exception:
                pass
            with lock:
                job = jobs.get(job_id)
                if job is not None:
                    job["status"] = "error"
                    job["error"] = err_msg
                    job["elapsed"] = elapsed_err
                if item_active_job.get(item_id) == job_id:
                    item_active_job.pop(item_id, None)
                _prune_finished_jobs_locked()
        finally:
            if cleanup_dir:
                shutil.rmtree(cleanup_dir, ignore_errors=True)

    def _enqueue_new_file(
        source_path: Path,
        original_name: str,
        cleanup_dir: str | None,
        model: str,
        language: str,
        device: str,
        hotwords: str | None,
        folder: str = "meetings",
        dict_preset: str = "none",
    ) -> tuple[str, str]:
        out_dir.mkdir(parents=True, exist_ok=True)
        item_id = _make_item_id(out_dir, original_name)
        item_dir = out_dir / item_id
        initial_meta: dict[str, Any] = {
            "id": item_id,
            "title": original_name,
            "original_filename": original_name,
            "folder": (folder or "meetings").strip() or "meetings",
            "created_at": _now_iso(),
            "status": "queued",
            "model": model,
            "language": language,
            "device": device,
            "hotwords": hotwords or "",
            "dict_preset": dict_preset or "none",
            "duration": 0.0,
            "elapsed": 0.0,
            "audio_file": None,
            "audio_size_bytes": 0,
            "segment_count": 0,
            "segments": [],
            "error": None,
        }
        _write_meta(item_dir, initial_meta)

        job_id = uuid.uuid4().hex[:12]
        job: dict[str, Any] = {
            "job_id": job_id,
            "item_id": item_id,
            "filename": original_name,
            "status": "queued",
            "progress": 0.0,
            "current_sec": 0.0,
            "duration": None,
            "last_text": "",
            "started_at": None,
            "elapsed": 0.0,
            "txt_path": None,
            "srt_path": None,
            "md_path": None,
            "txt_text": None,
            "segment_count": None,
            "model": model,
            "language": language,
            "error": None,
        }
        with lock:
            jobs[job_id] = job
            item_active_job[item_id] = job_id

        try:
            executor.submit(
                _run_item_job,
                job_id,
                item_id,
                source_path,
                cleanup_dir,
                True,
                model,
                language,
                device,
                hotwords,
                dict_preset,
            )
        except Exception as exc:
            with lock:
                jobs.pop(job_id, None)
                item_active_job.pop(item_id, None)
            if cleanup_dir:
                shutil.rmtree(cleanup_dir, ignore_errors=True)
            raise HTTPException(status_code=500, detail="文字起こしを開始できませんでした") from exc
        return job_id, item_id

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        index_file = _STATIC_DIR / "index.html"
        if not index_file.is_file():
            return HTMLResponse("<h1>mojiokoshi v0.2</h1><p>index.html が見つかりません。</p>", status_code=500)
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.post("/login")
    async def login(request: Request, token: str = Form("")) -> Response:
        if not configured_token:
            return RedirectResponse(url="/", status_code=303)
        client_ip = _client_ip(request)
        if _is_auth_rate_limited(client_ip):
            return JSONResponse(
                status_code=429,
                content={"detail": "試行回数が上限を超えました。しばらく待ってから再試行してください"},
            )
        submitted = token
        if not submitted:
            content_type = request.headers.get("content-type", "")
            if "application/json" in content_type.lower():
                try:
                    payload = await request.json()
                    submitted = str(payload.get("token") or "")
                except Exception:
                    submitted = ""
        if not submitted or not hmac.compare_digest(submitted, configured_token):
            if _record_auth_failure(client_ip):
                return JSONResponse(
                    status_code=429,
                    content={"detail": "試行回数が上限を超えました。しばらく待ってから再試行してください"},
                )
            return HTMLResponse(_build_login_page("トークンが正しくありません。"), status_code=401)
        _clear_auth_failures(client_ip)
        resp = RedirectResponse(url="/", status_code=303)
        resp.set_cookie(
            key=_AUTH_COOKIE_NAME,
            value=configured_token,
            httponly=True,
            samesite="lax",
            secure=_is_https_request(request),
            path="/",
        )
        return resp

    @app.get("/manifest.webmanifest")
    async def manifest() -> JSONResponse:
        data = {
            "name": "mojiokoshi — ローカル文字起こし",
            "short_name": "mojiokoshi",
            "description": "手元のPCだけで音声・動画を文字起こしするローカルワークスペース",
            "start_url": "/",
            "display": "standalone",
            "background_color": "#f4f5f2",
            "theme_color": "#2f554d",
            "lang": "ja",
            "icons": [
                {
                    "src": "/icon.svg",
                    "sizes": "any",
                    "type": "image/svg+xml",
                    "purpose": "any maskable",
                }
            ],
        }
        return JSONResponse(content=data, media_type="application/manifest+json")

    @app.get("/icon.svg")
    async def icon_svg() -> Response:
        return Response(content=_ICON_SVG, media_type="image/svg+xml")

    @app.get("/api/models")
    async def list_models() -> dict[str, Any]:
        models_list = []
        for key, label, backend, _ in MODEL_CATALOG:
            meta = MODEL_META.get(key, {})
            models_list.append(
                {
                    "id": key,
                    "label": label,
                    "backend": backend,
                    "pinned": bool(meta.get("pinned", False)),
                    "badge": meta.get("badge", ""),
                    "cer": meta.get("cer", "—"),
                    "read_cer": meta.get("read_cer", "—"),
                    "rtf": meta.get("rtf", 8.0),
                    "time_18m": meta.get("time_18m", "—"),
                    "hotwords": meta.get("hotwords", "辞書後処理"),
                    "note": meta.get("note", ""),
                }
            )
        return {"default": resolve_default_model(), "models": models_list}

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/transcribe")
    async def transcribe(
        file: UploadFile = File(...),
        model: str = Form(DEFAULT_MODEL),
        language: str = Form(DEFAULT_LANGUAGE),
        device: str = Form(DEFAULT_DEVICE),
        hotwords: str = Form(""),
        folder: str = Form("meetings"),
        dict_preset: str = Form("none"),
    ) -> dict[str, str]:
        original_name = file.filename or ""
        if not original_name.strip():
            raise HTTPException(status_code=400, detail="ファイル名が空です")
        if model not in SUPPORTED_MODELS:
            raise HTTPException(status_code=400, detail="未対応のモデルです")
        if device not in SUPPORTED_DEVICES:
            raise HTTPException(status_code=400, detail="未対応のデバイスです")
        norm_language = _validate_language(language)
        clean_folder = _sanitize_single_line(folder, 32) or "meetings"

        safe_name = _sanitize_filename(original_name)
        if not safe_name:
            raise HTTPException(status_code=400, detail="ファイル名が不正です")

        tmpdir = tempfile.mkdtemp(prefix="mojiokoshi_")
        destination = Path(tmpdir) / safe_name
        written = 0
        try:
            with destination.open("wb") as handle:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > MAX_SINGLE_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"単発アップロードの上限（{MAX_SINGLE_UPLOAD_BYTES // (1024 * 1024)}MB）を超えました。チャンクアップロードAPIを使用してください。",
                        )
                    handle.write(chunk)
        except BaseException:
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise
        finally:
            await file.close()

        job_id, item_id = _enqueue_new_file(
            source_path=destination,
            original_name=original_name,
            cleanup_dir=tmpdir,
            model=model,
            language=norm_language,
            device=device,
            hotwords=hotwords.strip() or None,
            folder=clean_folder,
            dict_preset=dict_preset,
        )
        return {"job_id": job_id, "item_id": item_id, "status": "queued"}

    # ---- 10MB チャンク分割アップロード（Cloudflare Tunnel 100MB上限回避）----
    @app.post("/api/upload/init")
    async def upload_init(req: UploadInitRequest) -> dict[str, Any]:
        if not req.filename.strip():
            raise HTTPException(status_code=400, detail="ファイル名が空です")
        if req.model not in SUPPORTED_MODELS:
            raise HTTPException(status_code=400, detail="未対応のモデルです")
        if req.device not in SUPPORTED_DEVICES:
            raise HTTPException(status_code=400, detail="未対応のデバイスです")
        norm_language = _validate_language(req.language)
        if req.total_size < 0:
            raise HTTPException(status_code=400, detail="total_size は 0 以上を指定してください")
        max_chunks = max(512, (MAX_UPLOAD_MB // 5) + 16)
        if req.total_chunks < 1 or req.total_chunks > max_chunks:
            raise HTTPException(status_code=400, detail=f"total_chunks は 1〜{max_chunks} の範囲で指定してください")

        safe_name = _sanitize_filename(req.filename)
        if not safe_name:
            raise HTTPException(status_code=400, detail="ファイル名が不正です")
        max_total_bytes = MAX_UPLOAD_MB * 1024 * 1024
        if req.total_size > max_total_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"アップロードサイズの上限（{MAX_UPLOAD_MB}MB）を超えています",
            )

        _cleanup_stale_uploads()
        upload_id = uuid.uuid4().hex[:16]
        with lock:
            if len(uploads) >= MAX_ACTIVE_UPLOADS:
                raise HTTPException(
                    status_code=429,
                    detail="未完了のアップロードセッションが上限に達しています。しばらく待ってから再試行してください。",
                )
            tmpdir = tempfile.mkdtemp(prefix=f"mojiokoshi_up_{upload_id}_")
            uploads[upload_id] = {
                "upload_id": upload_id,
                "tmpdir": tmpdir,
                "filename": req.filename,
                "safe_name": safe_name,
                "total_size": req.total_size,
                "total_chunks": req.total_chunks,
                "received_chunks": set(),
                "received_bytes": 0,
                "model": req.model,
                "language": norm_language,
                "device": req.device,
                "hotwords": req.hotwords.strip() or None,
                "folder": _sanitize_single_line(req.folder, 32) or "meetings",
                "dict_preset": req.dict_preset,
                "created_at": time.monotonic(),
            }
        return {"upload_id": upload_id, "chunk_size": 10 * 1024 * 1024}

    @app.post("/api/upload/{upload_id}/chunk")
    async def upload_chunk(
        upload_id: str,
        chunk_index: int = Form(...),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        with lock:
            session = uploads.get(upload_id)
            if session is None:
                raise HTTPException(status_code=404, detail="アップロードセッションが見つかりません")
            total_chunks = int(session["total_chunks"])
            tmpdir = Path(session["tmpdir"])
            current_total = int(session.get("received_bytes") or 0)

        if chunk_index < 0 or chunk_index >= total_chunks:
            await file.close()
            raise HTTPException(status_code=400, detail="chunk_index が範囲外です")

        max_total_bytes = MAX_UPLOAD_MB * 1024 * 1024
        part_path = tmpdir / f"chunk_{chunk_index:06d}.part"
        written = 0
        try:
            with part_path.open("wb") as handle:
                while True:
                    buf = await file.read(1024 * 1024)
                    if not buf:
                        break
                    written += len(buf)
                    if written > MAX_CHUNK_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"1チャンクの上限（{MAX_CHUNK_BYTES // (1024 * 1024)}MB）を超えました",
                        )
                    if current_total + written > max_total_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"アップロードサイズの上限（{MAX_UPLOAD_MB}MB）を超えました",
                        )
                    handle.write(buf)
        except BaseException:
            part_path.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

        with lock:
            session = uploads.get(upload_id)
            if session is not None:
                session["received_chunks"].add(chunk_index)
                session["received_bytes"] = int(session.get("received_bytes") or 0) + written
                received_count = len(session["received_chunks"])
            else:
                received_count = 0

        return {
            "upload_id": upload_id,
            "chunk_index": chunk_index,
            "bytes": written,
            "received": received_count,
            "total_chunks": total_chunks,
        }

    @app.post("/api/upload/{upload_id}/complete")
    async def upload_complete(upload_id: str) -> dict[str, str]:
        with lock:
            session = uploads.pop(upload_id, None)
        if session is None:
            raise HTTPException(status_code=404, detail="アップロードセッションが見つかりません")

        tmpdir = Path(session["tmpdir"])
        total_chunks = int(session["total_chunks"])
        missing = [i for i in range(total_chunks) if not (tmpdir / f"chunk_{i:06d}.part").is_file()]
        if missing:
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"未受信のチャンクがあります: {missing[:5]}")

        merged_path = tmpdir / session["safe_name"]
        try:
            with merged_path.open("wb") as out_f:
                for i in range(total_chunks):
                    part_path = tmpdir / f"chunk_{i:06d}.part"
                    with part_path.open("rb") as in_f:
                        shutil.copyfileobj(in_f, out_f, length=1024 * 1024)
                    part_path.unlink(missing_ok=True)
        except BaseException:
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise

        job_id, item_id = _enqueue_new_file(
            source_path=merged_path,
            original_name=session["filename"],
            cleanup_dir=str(tmpdir),
            model=session["model"],
            language=session["language"],
            device=session["device"],
            hotwords=session["hotwords"],
            folder=session["folder"],
            dict_preset=session["dict_preset"],
        )
        return {"job_id": job_id, "item_id": item_id, "status": "queued"}

    # ---- 既存ジョブAPI（後方互換）----
    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        with lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="ジョブが見つかりません")
            if job["status"] == "running" and job["started_at"] is not None:
                job["elapsed"] = round(time.monotonic() - job["started_at"], 1)
            return {k: v for k, v in job.items() if k not in _JOB_PRIVATE_KEYS}

    @app.get("/api/jobs/{job_id}/download/{fmt}")
    async def download_job(job_id: str, fmt: str) -> FileResponse:
        if fmt not in ("txt", "srt", "md"):
            raise HTTPException(status_code=400, detail="形式は txt / srt / md を指定してください")
        with lock:
            job = jobs.get(job_id)
            if job is None or job["status"] != "done":
                raise HTTPException(status_code=404, detail="ファイルがありません")
            raw_path = job.get(f"{fmt}_path")
        path = Path(raw_path) if raw_path else None
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="ファイルがありません")
        return FileResponse(path, media_type="text/plain; charset=utf-8", filename=path.name)

    # ---- v0.2 永続アイテムAPI ----
    @app.get("/api/items")
    async def list_items(
        q: str = Query(default=""),
        folder: str = Query(default="all"),
    ) -> dict[str, Any]:
        query_lower = q.strip().lower()
        folder_filter = (folder or "all").strip()
        all_metas: list[dict[str, Any]] = []

        if out_dir.is_dir():
            for entry in out_dir.iterdir():
                if entry.is_symlink() or not entry.is_dir() or entry.name in _RESERVED_DIR_NAMES:
                    continue
                meta = _read_meta(entry)
                if meta is not None:
                    all_metas.append(meta)

        all_metas.sort(key=lambda m: str(m.get("created_at") or ""), reverse=True)

        counts: dict[str, int] = {"all": len(all_metas), "meetings": 0, "videos": 0, "mobile_inbox": 0}
        for meta in all_metas:
            f_name = str(meta.get("folder") or "meetings")
            counts[f_name] = counts.get(f_name, 0) + 1

        results: list[dict[str, Any]] = []
        for meta in all_metas:
            if folder_filter and folder_filter != "all" and (meta.get("folder") or "meetings") != folder_filter:
                continue
            matched_snippet: str | None = None
            if query_lower:
                title = str(meta.get("title") or "").lower()
                orig = str(meta.get("original_filename") or "").lower()
                hit = query_lower in title or query_lower in orig
                if not hit:
                    for seg in meta.get("segments") or []:
                        text = str(seg.get("text") or "")
                        if query_lower in text.lower():
                            hit = True
                            matched_snippet = text[:120]
                            break
                if not hit:
                    continue
            item_summary = _summarize_item(meta, matched_snippet=matched_snippet)
            with lock:
                active_jid = item_active_job.get(str(meta.get("id")))
                if active_jid and active_jid in jobs:
                    live = jobs[active_jid]
                    item_summary["job_id"] = active_jid
                    item_summary["progress"] = live.get("progress", 0.0)
            results.append(item_summary)

        return {"items": results, "counts": counts}

    @app.get("/api/items/{item_id}")
    async def get_item(item_id: str) -> dict[str, Any]:
        item_dir = _resolve_item_dir(out_dir, item_id)
        meta = _read_meta(item_dir)
        if meta is None:
            raise HTTPException(status_code=404, detail="アイテムが見つかりません")
        data = dict(meta)
        with lock:
            active_jid = item_active_job.get(item_id)
            if active_jid and active_jid in jobs:
                live = jobs[active_jid]
                data["job_id"] = active_jid
                data["progress"] = live.get("progress", 0.0)
                data["last_text"] = live.get("last_text", "")
                if live["status"] == "running" and live["started_at"] is not None:
                    data["elapsed"] = round(time.monotonic() - live["started_at"], 1)
        return data

    @app.get("/api/items/{item_id}/audio")
    async def get_item_audio(item_id: str) -> FileResponse:
        item_dir = _resolve_item_dir(out_dir, item_id)
        meta = _read_meta(item_dir)
        if meta is None:
            raise HTTPException(status_code=404, detail="アイテムが見つかりません")
        audio_file = meta.get("audio_file")
        if not audio_file or "/" in str(audio_file) or "\\" in str(audio_file):
            raise HTTPException(status_code=404, detail="音声ファイルがありません")
        audio_path = (item_dir / str(audio_file)).resolve()
        if audio_path.parent != item_dir.resolve() or not audio_path.is_file():
            raise HTTPException(status_code=404, detail="音声ファイルがありません")
        media_type = _AUDIO_MIME_MAP.get(audio_path.suffix.lower(), "application/octet-stream")
        return FileResponse(audio_path, media_type=media_type, filename=audio_path.name)

    @app.get("/api/items/{item_id}/download/{fmt}")
    async def download_item(item_id: str, fmt: str) -> FileResponse:
        if fmt not in ("txt", "srt", "md", "audio"):
            raise HTTPException(status_code=400, detail="形式は txt / srt / md / audio を指定してください")
        item_dir = _resolve_item_dir(out_dir, item_id)
        meta = _read_meta(item_dir)
        if meta is None:
            raise HTTPException(status_code=404, detail="アイテムが見つかりません")
        stem = _sanitize_filename(Path(str(meta.get("title") or item_id)).stem) or item_id
        if fmt == "audio":
            audio_file = meta.get("audio_file")
            if not audio_file:
                raise HTTPException(status_code=404, detail="音声ファイルがありません")
            audio_path = (item_dir / str(audio_file)).resolve()
            if audio_path.parent != item_dir.resolve() or not audio_path.is_file():
                raise HTTPException(status_code=404, detail="音声ファイルがありません")
            media_type = _AUDIO_MIME_MAP.get(audio_path.suffix.lower(), "application/octet-stream")
            return FileResponse(audio_path, media_type=media_type, filename=f"{stem}{audio_path.suffix}")

        target_path = item_dir / f"transcript.{fmt}"
        if not target_path.is_file():
            _write_transcript_files(item_dir, meta)
        media_type = "text/markdown; charset=utf-8" if fmt == "md" else "text/plain; charset=utf-8"
        return FileResponse(target_path, media_type=media_type, filename=f"{stem}.{fmt}")

    @app.patch("/api/items/{item_id}/segments")
    async def update_item_segments(item_id: str, req: SegmentUpdateRequest) -> dict[str, Any]:
        item_dir = _resolve_item_dir(out_dir, item_id)
        with lock:
            if item_id in item_active_job:
                raise HTTPException(status_code=409, detail="処理中のアイテムは操作できません")
        meta = _read_meta(item_dir)
        if meta is None:
            raise HTTPException(status_code=404, detail="アイテムが見つかりません")

        if req.segments is not None:
            cleaned: list[dict[str, Any]] = []
            for seg in req.segments:
                item_seg: dict[str, Any] = {
                    "start": float(seg.get("start") or 0.0),
                    "end": float(seg.get("end") or 0.0),
                    "text": str(seg.get("text") or ""),
                }
                if seg.get("alt_model"):
                    alt_model_clean = _sanitize_alt_model(seg["alt_model"])
                    if alt_model_clean:
                        item_seg["alt_model"] = alt_model_clean
                if seg.get("alt_text"):
                    item_seg["alt_text"] = str(seg["alt_text"])
                if seg.get("diff_note"):
                    item_seg["diff_note"] = str(seg["diff_note"])
                cleaned.append(item_seg)
            meta["segments"] = cleaned
            meta["segment_count"] = len(cleaned)
        if req.folder is not None:
            clean_folder = _sanitize_single_line(req.folder, 32)
            if clean_folder:
                meta["folder"] = clean_folder
        if req.title is not None:
            clean_title = _sanitize_single_line(req.title, 200)
            if clean_title:
                meta["title"] = clean_title

        _write_meta(item_dir, meta)
        _write_transcript_files(item_dir, meta)
        return meta

    @app.post("/api/items/{item_id}/retranscribe")
    async def retranscribe_item(item_id: str, req: RetranscribeRequest) -> dict[str, str]:
        if req.model not in SUPPORTED_MODELS:
            raise HTTPException(status_code=400, detail="未対応のモデルです")
        if req.device not in SUPPORTED_DEVICES:
            raise HTTPException(status_code=400, detail="未対応のデバイスです")
        norm_language = _validate_language(req.language)
        item_dir = _resolve_item_dir(out_dir, item_id)
        meta = _read_meta(item_dir)
        if meta is None:
            raise HTTPException(status_code=404, detail="アイテムが見つかりません")
        audio_file = meta.get("audio_file")
        if not audio_file:
            raise HTTPException(status_code=404, detail="音声ファイルがありません")
        audio_path = (item_dir / str(audio_file)).resolve()
        if audio_path.parent != item_dir.resolve() or not audio_path.is_file():
            raise HTTPException(status_code=404, detail="音声ファイルがありません")

        job_id = uuid.uuid4().hex[:12]
        job: dict[str, Any] = {
            "job_id": job_id,
            "item_id": item_id,
            "filename": meta.get("title") or audio_path.name,
            "status": "queued",
            "progress": 0.0,
            "current_sec": 0.0,
            "duration": meta.get("duration"),
            "last_text": "",
            "started_at": None,
            "elapsed": 0.0,
            "txt_path": None,
            "srt_path": None,
            "md_path": None,
            "txt_text": None,
            "segment_count": None,
            "model": req.model,
            "language": norm_language,
            "error": None,
        }
        with lock:
            if item_id in item_active_job:
                raise HTTPException(status_code=409, detail="処理中のアイテムは操作できません")
            jobs[job_id] = job
            item_active_job[item_id] = job_id

        try:
            executor.submit(
                _run_item_job,
                job_id,
                item_id,
                audio_path,
                None,
                False,
                req.model,
                norm_language,
                req.device,
                req.hotwords.strip() or None,
                req.dict_preset,
            )
        except Exception as exc:
            with lock:
                jobs.pop(job_id, None)
                if item_active_job.get(item_id) == job_id:
                    item_active_job.pop(item_id, None)
            raise HTTPException(status_code=500, detail="再実行を開始できませんでした") from exc
        return {"job_id": job_id, "item_id": item_id, "status": "queued"}

    @app.delete("/api/items/{item_id}")
    async def delete_item(item_id: str) -> dict[str, Any]:
        item_dir = _resolve_item_dir(out_dir, item_id)
        meta = _read_meta(item_dir)
        if meta is None:
            raise HTTPException(status_code=404, detail="アイテムが見つかりません")
        with lock:
            if item_id in item_active_job:
                raise HTTPException(status_code=409, detail="処理中のアイテムは削除できません")
        shutil.rmtree(item_dir, ignore_errors=False)
        return {"deleted": True, "id": item_id}

    @app.post("/api/items/{item_id}/compare")
    async def compare_item(item_id: str, req: CompareRequest) -> dict[str, Any]:
        if req.alt_model not in SUPPORTED_MODELS:
            raise HTTPException(status_code=400, detail="未対応のモデルです")
        if req.device not in SUPPORTED_DEVICES:
            raise HTTPException(status_code=400, detail="未対応のデバイスです")
        norm_language = _validate_language(req.language)
        item_dir = _resolve_item_dir(out_dir, item_id)
        meta = _read_meta(item_dir)
        if meta is None:
            raise HTTPException(status_code=404, detail="アイテムが見つかりません")
        audio_file = meta.get("audio_file")
        if not audio_file:
            raise HTTPException(status_code=404, detail="音声ファイルがありません")
        audio_path = (item_dir / str(audio_file)).resolve()
        if audio_path.parent != item_dir.resolve() or not audio_path.is_file():
            raise HTTPException(status_code=404, detail="音声ファイルがありません")

        compare_job_id = f"compare_{uuid.uuid4().hex[:8]}"
        with lock:
            if item_id in item_active_job:
                raise HTTPException(status_code=409, detail="処理中のアイテムは操作できません")
            item_active_job[item_id] = compare_job_id

        try:
            def _do_compare() -> dict[str, Any]:
                return transcribe_file(
                    audio_path,
                    output_dir=out_dir,
                    model_name=req.alt_model,
                    language=norm_language or str(meta.get("language") or DEFAULT_LANGUAGE),
                    device=req.device,
                    dict_preset=req.dict_preset,
                    write_outputs=False,
                )

            loop = asyncio.get_running_loop()
            alt_result = await loop.run_in_executor(executor, _do_compare)
            alt_segments = alt_result.get("segments") or []

            updated_segments, diff_count = _attach_compare_diffs(
                meta.get("segments") or [],
                alt_segments,
                req.alt_model,
            )
            meta["segments"] = updated_segments
            meta["segment_count"] = len(updated_segments)
            _write_meta(item_dir, meta)
            return {
                "item": meta,
                "alt_model": req.alt_model,
                "diff_count": diff_count,
                "alt_elapsed": alt_result.get("elapsed"),
            }
        finally:
            with lock:
                if item_active_job.get(item_id) == compare_job_id:
                    item_active_job.pop(item_id, None)

    # ---- watch_inbox/ 自動監視スレッド ----
    def _move_to_processed(src: Path) -> Path:
        watch_processed_dir.mkdir(parents=True, exist_ok=True)
        dest = watch_processed_dir / src.name
        num = 2
        while dest.exists():
            dest = watch_processed_dir / f"{src.stem}_{num}{src.suffix}"
            num += 1
        shutil.move(str(src), str(dest))
        return dest

    def _watch_once() -> None:
        if not watch_state["enabled"]:
            return
        watch_inbox_dir.mkdir(parents=True, exist_ok=True)
        seen: dict[str, tuple[int, int]] = watch_state["seen"]
        current_names: set[str] = set()
        for entry in list(watch_inbox_dir.iterdir()):
            if entry.is_symlink() or not entry.is_file():
                continue
            if entry.suffix.lower() not in _WATCH_MEDIA_EXTS:
                continue
            current_names.add(entry.name)
            try:
                st = entry.stat()
            except OSError:
                continue
            sig = (st.st_size, st.st_mtime_ns)
            if st.st_size == 0:
                continue
            prev = seen.get(entry.name)
            if prev != sig:
                seen[entry.name] = sig
                continue
            # サイズと更新時刻が安定したら processed/ へ移動して自動キュー投入
            seen.pop(entry.name, None)
            try:
                moved = _move_to_processed(entry)
                _enqueue_new_file(
                    source_path=moved,
                    original_name=entry.name,
                    cleanup_dir=None,
                    model=str(watch_state["model"]),
                    language=DEFAULT_LANGUAGE,
                    device=DEFAULT_DEVICE,
                    hotwords=None,
                    folder="mobile_inbox",
                    dict_preset="none",
                )
            except Exception:
                continue
        for stale in list(seen.keys()):
            if stale not in current_names:
                seen.pop(stale, None)

    def _watch_loop() -> None:
        stop_ev: threading.Event = watch_state["stop_event"]
        while not stop_ev.wait(max(0.1, float(watch_interval))):
            try:
                _cleanup_stale_uploads()
                _watch_once()
            except Exception:
                pass

    def _ensure_watch_thread() -> None:
        with lock:
            existing = watch_state.get("thread")
            if existing is not None and existing.is_alive():
                return
            watch_state["stop_event"].clear()
            t = threading.Thread(target=_watch_loop, name="mojiokoshi-watch-inbox", daemon=True)
            watch_state["thread"] = t
            t.start()

    if watch_state["enabled"]:
        _ensure_watch_thread()

    @app.get("/api/watch/status")
    async def get_watch_status() -> dict[str, Any]:
        return {
            "enabled": bool(watch_state["enabled"]),
            "inbox_dir": "output/watch_inbox",
            "processed_dir": "output/watch_inbox/processed",
            "model": str(watch_state["model"]),
        }

    @app.post("/api/watch/toggle")
    async def toggle_watch() -> dict[str, Any]:
        watch_state["enabled"] = not bool(watch_state["enabled"])
        if watch_state["enabled"]:
            watch_inbox_dir.mkdir(parents=True, exist_ok=True)
            watch_processed_dir.mkdir(parents=True, exist_ok=True)
            _ensure_watch_thread()
        return {
            "enabled": bool(watch_state["enabled"]),
            "inbox_dir": "output/watch_inbox",
            "processed_dir": "output/watch_inbox/processed",
            "model": str(watch_state["model"]),
        }

    app.state.stop_watch = lambda: watch_state["stop_event"].set()
    app.state.shutdown = _shutdown
    app.state.cleanup_stale_uploads = _cleanup_stale_uploads
    return app


app = create_app()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="mojiokoshi ローカル文字起こしサーバー")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--auth-token", default=None, help="認証トークン（未指定時は MOJIOKOSHI_AUTH_TOKEN）")
    parser.add_argument("--allowed-hosts", default=None, help="許可 Host ヘッダー（カンマ区切り、未指定時は MOJIOKOSHI_ALLOWED_HOSTS）")
    parser.add_argument("--allow-unauthenticated", action="store_true", help="非ローカルホストでもトークン未設定で起動を許可（非推奨）")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args(argv)

    token = args.auth_token if args.auth_token is not None else os.environ.get("MOJIOKOSHI_AUTH_TOKEN")
    token = (token or "").strip() or None
    if not _is_local_bind_host(args.host) and not token:
        if not args.allow_unauthenticated:
            print(
                f"エラー: --host {args.host} で起動する場合は --auth-token または MOJIOKOSHI_AUTH_TOKEN の設定が必要です"
                "（理解したうえで許可する場合は --allow-unauthenticated を指定してください）。",
                flush=True,
            )
            return 1
        print(
            f"警告: --host {args.host} でトークン未設定のまま起動します（--allow-unauthenticated 指定済み）。",
            flush=True,
        )

    hosts_raw = args.allowed_hosts if args.allowed_hosts is not None else os.environ.get("MOJIOKOSHI_ALLOWED_HOSTS")
    allowed_hosts = _parse_allowed_hosts(hosts_raw)

    if args.open:
        threading.Timer(1.0, webbrowser.open, args=[f"http://127.0.0.1:{args.port}"]).start()
    uvicorn.run(
        create_app(
            Path(args.output_dir),
            enable_watch=True,
            auth_token=token,
            allowed_hosts=allowed_hosts,
            allow_tunnel_without_token=True if args.allow_unauthenticated else None,
        ),
        host=args.host,
        port=args.port,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
