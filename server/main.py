"""FastAPI 服务：上传表格文件 → 提问 → 返回答案、图表和完整步骤轨迹。

支持 CSV / TSV / Excel / JSON / Parquet / Feather / HTML 表格，
读取逻辑与 CLI 共用 :mod:`app.loaders`。

启动::

    uvicorn server.main:app --reload
    # 或者
    python -m app.cli serve
"""

from __future__ import annotations

import hmac
import json
import re
import shutil
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile  # noqa: E402
from fastapi.concurrency import iterate_in_threadpool, run_in_threadpool  # noqa: E402
from fastapi.responses import (                                       # noqa: E402
    FileResponse,
    JSONResponse,
    StreamingResponse,
)
from pydantic import BaseModel, Field                                 # noqa: E402

from app.agent import DataAnalystAgent                                # noqa: E402
from app.auth import LoginLimiter, issue, verify                      # noqa: E402
from app.charts import resolve_chart                                  # noqa: E402
from app.chat import (                                                # noqa: E402
    CHAT_SYSTEM_PROMPT,
    ChatClient,
    ChatError,
    ConversationNotFound,
    ConversationStore,
    build_messages,
    collapse_repetition,
)
from app.config import (                                             # noqa: E402
    apply_provider,
    load_settings,
    providers_path,
    settings,
)
from app.memory import (                                              # noqa: E402
    MAX_MEMORY_CHARS,
    MemoryStore,
    explicit_memory,
    extract_memories,
)
from app.loaders import (                                             # noqa: E402
    describe_formats,
    format_name,
    IMAGE_SUFFIXES,
    load_tables,
    looks_like_image,
    TABULAR_SUFFIXES,
)
from app.profile import build_tables_profile                         # noqa: E402
from app.video import (                                              # noqa: E402
    VIDEO_SUFFIXES,
    VideoError,
    extract_frames,
)
from app.vision import MAX_IMAGE_BYTES                               # noqa: E402

MAX_UPLOAD_BYTES = 10 * 1024 * 1024      # 10 MB，单个文件
MAX_VIDEO_BYTES = 100 * 1024 * 1024      # 100 MB，视频
MAX_UPLOAD_FILES = 10
MAX_QUESTION_CHARS = 500
MAX_CHAT_CHARS = 4000
KEEP_DATASETS = 20
KEEP_CONVERSATIONS = 50

_UPLOAD_DIR = settings.runs_dir / "datasets"
_ASK_DIR = settings.runs_dir / "asks"
_CHAT_DIR = settings.runs_dir / "chat"
_MEMORY_FILE = settings.runs_dir / "memory" / "memory.json"
_PROVIDERS_FILE = providers_path()
_STATIC = Path(__file__).resolve().parent / "static"
_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_FRAME_RE = re.compile(r"^frame_\d{2}\.jpg$")

app = FastAPI(title="小x数据分析助手", version="0.1.0")

SESSION_COOKIE = "ada_session"
_PUBLIC_API = {"/api/login", "/api/health"}
_login_limiter = LoginLimiter(max_failures=8, window=300)


def _current_user(request: Request) -> str | None:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        return None
    return verify(token, settings.session_secret)


@app.middleware("http")
async def require_login(request: Request, call_next):
    """除登录和健康检查外，所有 /api/* 都要求已登录。"""
    path = request.url.path
    if path.startswith("/api/") and path not in _PUBLIC_API:
        if _current_user(request) is None:
            return JSONResponse(status_code=401, content={"detail": "请先登录"})
    return await call_next(request)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _prune(directory: Path, keep: int) -> None:
    """只保留最近 keep 个子目录，避免临时数据无限增长。"""
    if not directory.is_dir():
        return
    entries = sorted(
        (p for p in directory.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for stale in entries[keep:]:
        shutil.rmtree(stale, ignore_errors=True)


def _data_files(directory: Path) -> list[Path]:
    """上传时统一存成 ``data_01<扩展名>``，按序号排好序取回来。"""
    files = [
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.stem.startswith("data")
        and path.suffix.lower()
        in (TABULAR_SUFFIXES | IMAGE_SUFFIXES | VIDEO_SUFFIXES)
    ]
    if not files:
        raise HTTPException(status_code=404, detail="找不到该数据集")
    return sorted(files, key=lambda path: path.name)


def _data_file(directory: Path) -> Path:
    """单文件数据集（图片）的入口。"""
    return _data_files(directory)[0]


def _dataset_sources(directory: Path) -> list[tuple[str, Path]]:
    """把上传目录还原成 [(表名, 路径)]，表名取用户上传时的文件名。"""
    meta = _read_meta(directory)
    names = {
        str(entry.get("stored")): str(entry.get("name") or "")
        for entry in meta.get("files", [])
        if entry.get("stored")
    }
    sources = []
    for path in _data_files(directory):
        name = names.get(path.name) or (
            path.stem if path.stem != "data" else "table"
        )
        sources.append((name, path))
    return sources


def _dataset_dir(dataset_id: str) -> Path:
    if not _ID_RE.match(dataset_id):
        raise HTTPException(status_code=404, detail="找不到该数据集")
    directory = _UPLOAD_DIR / dataset_id
    if not directory.is_dir():
        raise HTTPException(status_code=404, detail="找不到该数据集")
    _data_files(directory)  # 不存在会抛 404
    return directory


def _read_meta(directory: Path) -> dict:
    try:
        return json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _sse(event: str, data: dict) -> str:
    """Server-Sent Events 的一帧。"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _contextual_question(question: str, history: list[dict]) -> str:
    """把前几轮对话拼进问题，让"那北京呢"这类追问能接上。

    数据分析 Agent 本身是无状态的（每个问题一个新沙箱），
    所以上下文只能以文字形式补进这一条用户消息。
    """
    turns = [
        message
        for message in history
        if message.get("text") and message.get("role") in {"user", "assistant"}
    ][-6:]
    if not turns:
        return question

    lines = []
    for message in turns:
        who = "用户" if message["role"] == "user" else "助手"
        lines.append(f"{who}：{str(message['text'])[:300]}")
    return (
        "以下是本次对话的上下文（可能相关，也可能无关）：\n"
        + "\n".join(lines)
        + f"\n\n现在回答最后这个问题：{question}"
    )


def _chat_payload(conversation_id: str, messages: list[dict]) -> list[dict]:
    """补上图片的访问地址，前端不用自己拼。"""
    payload = []
    for message in messages:
        item = dict(message)
        item["image_urls"] = [
            f"/api/chat/{conversation_id}/images/{name}"
            for name in message.get("images", [])
        ]
        payload.append(item)
    return payload


def _memory_store() -> MemoryStore:
    return MemoryStore(_MEMORY_FILE)


def _system_prompt() -> str:
    """把长期记忆拼进系统提示词；没有记忆时保持原样。"""
    memories = _memory_store().render()
    return f"{CHAT_SYSTEM_PROMPT}\n\n{memories}" if memories else CHAT_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------
class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


@app.post("/api/login")
def login(request: LoginRequest, response: Response, http_request: Request) -> dict:
    client_key = http_request.client.host if http_request.client else "unknown"
    retry = _login_limiter.retry_after(client_key)
    if retry:
        raise HTTPException(
            status_code=429,
            detail=f"登录失败次数过多，请 {retry} 秒后再试",
            headers={"Retry-After": str(retry)},
        )

    # compare_digest 对含非 ASCII 字符的 str 会抛 TypeError（中文用户名 → 500）。
    # 统一编码成 bytes 再比较。
    user_ok = hmac.compare_digest(
        request.username.encode("utf-8"), settings.app_username.encode("utf-8")
    )
    pass_ok = hmac.compare_digest(
        request.password.encode("utf-8"), settings.app_password.encode("utf-8")
    )
    if not (user_ok and pass_ok):
        _login_limiter.record_failure(client_key)
        raise HTTPException(status_code=401, detail="用户名或密码不正确")
    _login_limiter.reset(client_key)
    token = issue(settings.app_username, settings.session_secret, settings.session_ttl)
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=settings.session_ttl,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return {"username": settings.app_username}


@app.post("/api/logout")
def logout(response: Response) -> dict:
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"ok": True}


@app.get("/api/me")
def me(request: Request) -> dict:
    return {"username": _current_user(request)}


@app.get("/api/health")
def health() -> dict:
    # 只报告"有没有配置"，绝不返回密钥本身
    return {
        "ok": True,
        "model": settings.model,
        "vision_model": settings.vision_model,
        "api_key_configured": settings.has_api_key,
        "vision_configured": settings.has_vision_key,
        "max_steps": settings.max_steps,
    }


def _read_providers() -> dict:
    try:
        data = json.loads(_PROVIDERS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"active": "", "providers": []}
    if not isinstance(data, dict):
        return {"active": "", "providers": []}
    providers = data.get("providers")
    if not isinstance(providers, list):
        providers = []
    return {
        "active": str(data.get("active") or ""),
        "providers": [item for item in providers if isinstance(item, dict)],
    }


def _public_provider(provider: dict) -> dict:
    return {
        "id": str(provider.get("id") or ""),
        "name": str(provider.get("name") or ""),
        "base_url": str(provider.get("base_url") or ""),
        "model": str(provider.get("model") or ""),
        "vision_base_url": str(provider.get("vision_base_url") or ""),
        "vision_model": str(provider.get("vision_model") or ""),
        "has_api_key": bool(str(provider.get("api_key") or "").strip()),
        "has_vision_key": bool(str(provider.get("vision_api_key") or "").strip()),
    }


def _providers_response(data: dict) -> dict:
    active = str(data.get("active") or "")
    providers = [_public_provider(item) for item in data.get("providers", [])]
    current = next((item for item in providers if item["id"] == active), None)
    return {"active": active, "current": current, "providers": providers}


class ProviderRequest(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    base_url: str = Field(min_length=1, max_length=300)
    api_key: str = Field(default="", max_length=400)
    model: str = Field(min_length=1, max_length=100)
    vision_base_url: str = Field(default="", max_length=300)
    vision_model: str = Field(default="", max_length=100)
    vision_api_key: str = Field(default="", max_length=400)


def _write_providers(data: dict) -> None:
    _PROVIDERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    _PROVIDERS_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


@app.get("/api/providers")
def list_providers() -> dict:
    return _providers_response(_read_providers())


@app.post("/api/providers", status_code=201)
def create_provider(request: ProviderRequest) -> dict:
    global settings
    data = _read_providers()
    provider = request.model_dump()
    provider["id"] = uuid.uuid4().hex
    data["providers"].append(provider)
    # 第一个供应商直接启用：否则用户保存后界面毫无变化，还得再点一次「启用」。
    activate = not str(data.get("active") or "")
    if activate:
        data["active"] = provider["id"]
        apply_provider(provider)
        settings = load_settings()
    _write_providers(data)
    return _providers_response(data)


@app.put("/api/providers/{provider_id}")
def update_provider(provider_id: str, request: ProviderRequest) -> dict:
    global settings
    data = _read_providers()
    for index, provider in enumerate(data["providers"]):
        if provider.get("id") != provider_id:
            continue
        updated = request.model_dump()
        if not updated["api_key"]:
            updated["api_key"] = str(provider.get("api_key") or "")
        if not updated["vision_api_key"]:
            updated["vision_api_key"] = str(provider.get("vision_api_key") or "")
        updated["id"] = provider_id
        data["providers"][index] = updated
        _write_providers(data)
        if data.get("active") == provider_id:
            apply_provider(updated)
            settings = load_settings()
        return _providers_response(data)
    raise HTTPException(status_code=404, detail="找不到该供应商")


@app.delete("/api/providers/{provider_id}")
def delete_provider(provider_id: str) -> dict:
    global settings
    data = _read_providers()
    before = len(data["providers"])
    data["providers"] = [
        item for item in data["providers"] if item.get("id") != provider_id
    ]
    if len(data["providers"]) == before:
        raise HTTPException(status_code=404, detail="找不到该供应商")
    if data.get("active") == provider_id:
        data["active"] = ""
        # 回到 .env 基线，否则删掉的供应商还占着环境变量继续被调用。
        apply_provider(None)
        settings = load_settings()
    _write_providers(data)
    return _providers_response(data)


@app.post("/api/providers/{provider_id}/activate")
def activate_provider(provider_id: str) -> dict:
    global settings
    data = _read_providers()
    for provider in data["providers"]:
        if provider.get("id") == provider_id:
            data["active"] = provider_id
            _write_providers(data)
            apply_provider(provider)
            settings = load_settings()
            return _providers_response(data)
    raise HTTPException(status_code=404, detail="找不到该供应商")


@app.post("/api/upload")
async def upload(
    files: list[UploadFile] | None = File(default=None),
    file: UploadFile | None = File(default=None),
) -> dict:
    """上传表格、图片或视频；图片和视频只能单张上传。"""
    uploads = [item for item in (files or []) if item is not None]
    if file is not None:
        uploads.append(file)
    if not uploads:
        raise HTTPException(status_code=400, detail="没有收到文件")
    if len(uploads) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=400, detail=f"一次最多上传 {MAX_UPLOAD_FILES} 个文件"
        )

    prepared: list[tuple[str, str, bool, bool, bytes]] = []
    for item in uploads:
        filename = Path(item.filename or "").name
        suffix = Path(filename).suffix.lower()
        image = suffix in IMAGE_SUFFIXES
        video = suffix in VIDEO_SUFFIXES
        if suffix not in TABULAR_SUFFIXES and not image and not video:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"不支持 {suffix or '无扩展名'} 文件；"
                    "支持：图片（PNG / JPG / WEBP / BMP）、"
                    "视频（MP4 / MOV / M4V / AVI / MKV / WEBM）、"
                    f"{describe_formats()}"
                ),
            )
        limit = (
            MAX_VIDEO_BYTES if video
            else MAX_IMAGE_BYTES if image
            else MAX_UPLOAD_BYTES
        )
        payload = await item.read(limit + 1)
        if len(payload) > limit:
            raise HTTPException(
                status_code=413,
                detail=f"{filename} 超过 {limit // 1024 // 1024} MB",
            )
        if not payload:
            raise HTTPException(status_code=400, detail=f"{filename} 是空的")
        prepared.append((filename, suffix, image, video, payload))

    if any(entry[2] or entry[3] for entry in prepared) and len(prepared) > 1:
        raise HTTPException(
            status_code=400, detail="图片和视频只能单张上传；表格可以多个一起传"
        )

    dataset_id = uuid.uuid4().hex
    directory = _UPLOAD_DIR / dataset_id
    directory.mkdir(parents=True, exist_ok=True)

    files_meta: list[dict] = []
    table_sources: list[tuple[str, Path]] = []
    try:
        for index, (filename, suffix, image, video, payload) in enumerate(
            prepared, start=1
        ):
            stored = f"data_{index:02d}{suffix}"
            target = directory / stored
            target.write_bytes(payload)
            if image and not looks_like_image(target):
                raise HTTPException(
                    status_code=400, detail=f"{filename} 不是有效的图片"
                )
            files_meta.append(
                {
                    "name": Path(filename).stem or "table",
                    "filename": filename,
                    "stored": stored,
                    "format": (
                        "图片" if image
                        else "视频" if video
                        else format_name(target)
                    ),
                }
            )
            if not image and not video:
                table_sources.append((Path(filename).stem or "table", target))
    except HTTPException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    except OSError as exc:
        shutil.rmtree(directory, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"文件保存失败：{exc}") from exc

    is_video = len(prepared) == 1 and prepared[0][3]
    if is_video:
        # 视频本身没法直接给模型看，先在本机抽成若干帧
        source = directory / files_meta[0]["stored"]
        try:
            frames, duration = await run_in_threadpool(
                extract_frames, source, directory / "frames"
            )
        except (VideoError, OSError) as exc:
            shutil.rmtree(directory, ignore_errors=True)
            raise HTTPException(
                status_code=400, detail=f"无法处理视频：{exc}"
            ) from exc
        meta = {
            "filename": prepared[0][0],
            "files": files_meta,
            "format": "视频",
            "kind": "video",
            "table_count": 0,
            "rows": 0,
            "columns": [],
            "tables": [],
            "frame_count": len(frames),
            "duration": round(duration, 1),
            "frames": [f"frames/{path.name}" for path in frames],
            "profile": (
                f"（视频 {duration:.1f} 秒，已抽取 {len(frames)} 帧交给视觉模型）"
            ),
        }
    elif len(prepared) == 1 and prepared[0][2]:
        meta = {
            "filename": prepared[0][0],
            "files": files_meta,
            "format": "图片",
            "kind": "image",
            "table_count": 0,
            "rows": 0,
            "columns": [],
            "tables": [],
            "profile": "（图片将由视觉模型识别）",
        }
    else:
        try:
            # pandas 解析可能很慢，放到线程池，避免整站被一个大文件卡住。
            tables = await run_in_threadpool(load_tables, table_sources)
        except Exception as exc:
            shutil.rmtree(directory, ignore_errors=True)
            raise HTTPException(
                status_code=400, detail=f"无法解析表格文件：{exc}"
            ) from exc

        first = next(iter(tables.values()))
        meta = {
            "filename": (
                "、".join(entry[0] for entry in prepared)
                if len(prepared) > 1
                else prepared[0][0]
            ),
            "files": files_meta,
            "format": "、".join(
                dict.fromkeys(entry["format"] for entry in files_meta)
            ),
            "kind": "table",
            "table_count": len(tables),
            "rows": int(len(first)),
            "columns": [str(c) for c in first.columns],
            "tables": [
                {
                    "name": name,
                    "rows": int(len(frame)),
                    "columns": [str(c) for c in frame.columns],
                }
                for name, frame in tables.items()
            ],
            "profile": build_tables_profile(tables),
        }
    (directory / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _prune(_UPLOAD_DIR, KEEP_DATASETS)

    return {
        "dataset_id": dataset_id,
        **meta,
        "vision_configured": settings.has_vision_key,
    }


class AskRequest(BaseModel):
    dataset_id: str
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


@app.post("/api/ask")
async def ask(request: AskRequest) -> dict:
    directory = _dataset_dir(request.dataset_id)
    kind = _read_meta(directory).get("kind", "table")
    if kind == "video":
        raise HTTPException(
            status_code=400,
            detail="视频请在「对话」页提问：系统会先抽帧，再交给视觉模型。",
        )
    is_image = kind == "image"
    data = _data_file(directory) if is_image else _dataset_sources(directory)

    if not settings.has_api_key:
        raise HTTPException(
            status_code=503,
            detail="服务端没有配置 DEEPSEEK_API_KEY，无法调用模型。",
        )
    if is_image and not settings.has_vision_key:
        raise HTTPException(
            status_code=503,
            detail=(
                "图片需要视觉模型：请在 .env 里配置 VISION_API_KEY。"
                "默认接口是智谱 GLM-4.6V-Flash（免费）。"
            ),
        )

    ask_id = uuid.uuid4().hex
    run_dir = _ASK_DIR / ask_id
    run_dir.mkdir(parents=True, exist_ok=True)

    agent = DataAnalystAgent()
    try:
        runner = agent.ask_image if is_image else agent.ask
        result = await run_in_threadpool(
            runner, request.question.strip(), data, run_dir
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent 执行失败：{exc}") from exc

    payload = result.to_dict()
    payload["ask_id"] = ask_id
    payload["chart_urls"] = [
        f"/api/asks/{ask_id}/charts/{name}" for name in payload.get("charts", [])
    ]
    _prune(_ASK_DIR, KEEP_DATASETS * 5)
    return payload


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    message: str = Field(min_length=1, max_length=MAX_CHAT_CHARS)
    dataset_id: str | None = None
    analyze_image: bool = False      # 图片按表格处理：先转 CSV，再交给 pandas


@app.post("/api/chat")
def chat(request: ChatRequest, http_request: Request):
    """统一入口：有表格走 Agent，其他走对话模型，结果以 SSE 流式返回。"""
    question = request.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="消息不能为空")

    if not (settings.has_api_key or settings.has_vision_key):
        raise HTTPException(
            status_code=503,
            detail="服务端没有配置模型密钥，无法对话。",
        )

    store = ConversationStore(_CHAT_DIR)

    dataset_dir = None
    data = None
    meta: dict = {}
    if request.dataset_id:
        dataset_dir = _dataset_dir(request.dataset_id)
        meta = _read_meta(dataset_dir)
        kind = meta.get("kind", "table")
        if kind == "image":
            data = _data_file(dataset_dir)
        elif kind == "video":
            data = None      # 视频用抽出来的帧，不需要读文件
        else:
            data = _dataset_sources(dataset_dir)
    kind = meta.get("kind", "table")
    use_analysis = dataset_dir is not None and (
        kind == "table" or (kind == "image" and request.analyze_image)
    )

    if use_analysis and not settings.has_api_key:
        raise HTTPException(
            status_code=503,
            detail="数据分析需要 DEEPSEEK_API_KEY，服务端没有配置。",
        )
    if use_analysis and kind == "image" and not settings.has_vision_key:
        raise HTTPException(
            status_code=503,
            detail="图片需要视觉模型：请在 .env 里配置 VISION_API_KEY。",
        )
    if kind == "video" and not settings.has_vision_key:
        raise HTTPException(
            status_code=503,
            detail=(
                "视频需要视觉模型：请在 .env 里配置 VISION_API_KEY。"
                "默认接口是智谱 GLM-4.6V-Flash（免费）。"
            ),
        )

    # 会话在参数校验都通过之后才创建，避免 404/400 请求留下一堆空会话目录。
    conversation_id = store.create(request.conversation_id)
    history = store.load(conversation_id)

    user_message: dict = {"role": "user", "text": question}
    if dataset_dir is not None:
        user_message["dataset"] = {
            "filename": meta.get("filename", ""),
            "kind": kind,
        }
        if kind == "image" and not use_analysis:
            try:
                name = store.add_image(
                    conversation_id, data.read_bytes(), data.suffix
                )
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=f"图片读取失败：{exc}") from exc
            user_message["images"] = [name]
        elif kind == "video":
            # 把抽好的帧复制进会话目录：数据集后来被清理也不会丢图
            frames_dir = dataset_dir / "frames"
            names = []
            try:
                for rel in meta.get("frames") or []:
                    path = frames_dir / Path(str(rel)).name
                    names.append(
                        store.add_image(
                            conversation_id, path.read_bytes(), path.suffix.lower()
                        )
                    )
            except (OSError, ValueError) as exc:
                raise HTTPException(
                    status_code=400, detail=f"视频帧读取失败：{exc}"
                ) from exc
            if not names:
                raise HTTPException(
                    status_code=400, detail="这个视频没有可用的画面，请重新上传。"
                )
            user_message["images"] = names
    store.append(conversation_id, user_message)

    route = "analysis" if use_analysis else "chat"

    # 先取系统提示词快照：这一轮刚说"记住……"的内容不应该同时出现在
    # "你之前记住的信息"里，否则模型会以为更早就记过。
    system_prompt = None if use_analysis else _system_prompt()

    # 用户明确说"记住……"时，不依赖模型也先落库。
    # 带表格时这句话通常是在说明分析口径，不是长期偏好，所以只限普通对话。
    explicit = None if use_analysis else explicit_memory(question)
    explicit_remembered = False
    if explicit:
        record = _memory_store().add(explicit)
        # add() 返回 None 可能是重复（其实已经记住了），也可能是被敏感词拒绝。
        # 只有确认真的在库里，才告诉用户「已记住」。
        explicit_remembered = record is not None or _memory_store().has(explicit)

    async def generate():
        yield _sse(
            "meta",
            {
                "conversation_id": conversation_id,
                "route": route,
                "image_urls": _chat_payload(conversation_id, [user_message])[0][
                    "image_urls"
                ],
            },
        )

        if use_analysis:
            yield _sse("status", {"text": "正在分析数据…"})
            ask_id = uuid.uuid4().hex
            run_dir = _ASK_DIR / ask_id
            run_dir.mkdir(parents=True, exist_ok=True)
            agent = DataAnalystAgent()
            try:
                runner = agent.ask_image if kind == "image" else agent.ask
                result = await run_in_threadpool(
                    runner, _contextual_question(question, history), data, run_dir
                )
            except Exception as exc:  # 不把内部堆栈直接甩给前端
                yield _sse("error", {"detail": f"Agent 执行失败：{exc}"})
                return

            if await http_request.is_disconnected():
                # 用户点了「停止」：结果不再落库，避免和新一轮对话交错。
                return

            payload = result.to_dict()
            payload["ask_id"] = ask_id
            payload["chart_urls"] = [
                f"/api/asks/{ask_id}/charts/{name}"
                for name in payload.get("charts", [])
            ]
            answer_text = payload.get("answer") or ""
            store.append(
                conversation_id,
                {
                    "role": "assistant",
                    "text": answer_text,
                    "kind": "analysis",
                    "analysis": payload,
                },
            )
            yield _sse("analysis", payload)
            yield _sse("done", {"text": answer_text})
            return

        try:
            messages = build_messages(
                history + [user_message],
                system=system_prompt,
                image_dir=store.root / conversation_id / "images",
            )
            parts: list[str] = []
            async for delta in iterate_in_threadpool(
                ChatClient(settings).stream(messages)
            ):
                parts.append(delta)
                yield _sse("delta", {"text": delta})
                if await http_request.is_disconnected():
                    return  # 停止后不再保存半截回答
        except ChatError as exc:
            yield _sse("error", {"detail": str(exc)})
            return
        except Exception as exc:
            yield _sse("error", {"detail": f"对话失败：{exc}"})
            return

        raw = collapse_repetition("".join(parts)).strip()
        answer_text, facts = extract_memories(raw)
        if explicit:
            # 用户已经明确说了要记什么，就不再收模型自己挑的版本，
            # 否则同一条偏好会被存成两种说法。
            facts = []

        remembered = [explicit] if explicit_remembered else []
        for fact in facts:
            record = _memory_store().add(fact)
            if record:
                remembered.append(record["text"])
        remembered = list(dict.fromkeys(remembered))

        if answer_text:
            store.append(
                conversation_id,
                {"role": "assistant", "text": answer_text, "kind": "chat"},
            )
        done: dict = {"text": answer_text}
        if remembered:
            done["remembered"] = remembered
        elif explicit and not explicit_remembered:
            done["memory_rejected"] = True
        yield _sse("done", done)
        return

    _prune(_CHAT_DIR, KEEP_CONVERSATIONS)
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.get("/api/conversations")
def list_conversations() -> dict:
    """按最近更新时间列出历史会话，标题取第一条用户消息。

    会话目录里就是 ``messages.json``，数量有上限（默认 50 个），
    直接读文件就够了，不需要额外的索引。
    """
    items = []
    if _CHAT_DIR.is_dir():
        for directory in _CHAT_DIR.iterdir():
            if not directory.is_dir() or not _ID_RE.match(directory.name):
                continue
            messages_file = directory / "messages.json"
            try:
                messages = json.loads(messages_file.read_text(encoding="utf-8"))
                updated = messages_file.stat().st_mtime
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(messages, list) or not messages:
                continue
            title = ""
            for message in messages:
                if message.get("role") != "user":
                    continue
                title = str(message.get("text") or "").strip()
                if not title:
                    title = str(
                        (message.get("dataset") or {}).get("filename") or ""
                    ).strip()
                if title:
                    break
            items.append(
                {
                    "id": directory.name,
                    "title": title[:40] or "新对话",
                    "updated": int(updated * 1000),
                    "message_count": len(messages),
                }
            )
    items.sort(key=lambda item: item["updated"], reverse=True)
    return {"conversations": items[:KEEP_CONVERSATIONS]}


@app.delete("/api/chat/{conversation_id}")
def delete_chat(conversation_id: str) -> dict:
    if not _ID_RE.match(conversation_id):
        raise HTTPException(status_code=404, detail="找不到该会话")
    directory = _CHAT_DIR / conversation_id
    if not directory.is_dir():
        raise HTTPException(status_code=404, detail="找不到该会话")
    shutil.rmtree(directory, ignore_errors=True)
    return {"ok": True}


@app.get("/api/chat/{conversation_id}")
def chat_history(conversation_id: str) -> dict:
    store = ConversationStore(_CHAT_DIR)
    try:
        messages = store.load(conversation_id)
    except ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="找不到该会话") from exc
    return {
        "conversation_id": conversation_id,
        "messages": _chat_payload(conversation_id, messages),
    }


@app.get("/api/chat/{conversation_id}/images/{name}")
def chat_image(conversation_id: str, name: str) -> FileResponse:
    store = ConversationStore(_CHAT_DIR)
    try:
        path = store.image_path(conversation_id, name)
    except ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="找不到该图片") from exc
    return FileResponse(path, media_type=store.image_mime(name))


@app.get("/api/datasets/{dataset_id}/frames/{name}")
def dataset_frame(dataset_id: str, name: str) -> FileResponse:
    """视频抽出来的帧，给前端做缩略图预览。"""
    directory = _dataset_dir(dataset_id)
    if not _FRAME_RE.match(name):
        raise HTTPException(status_code=404, detail="找不到该画面")
    path = directory / "frames" / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="找不到该画面")
    return FileResponse(path, media_type="image/jpeg")


@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict:
    """删除上传目录（原始文件、视频帧、meta 一起清掉）。

    历史会话里已经保存的分析结果和图片副本不受影响；之后再追问这个数据集会 404。
    """
    if not _ID_RE.match(dataset_id):
        raise HTTPException(status_code=404, detail="找不到该数据集")
    directory = _UPLOAD_DIR / dataset_id
    if not directory.is_dir() or directory.parent != _UPLOAD_DIR:
        raise HTTPException(status_code=404, detail="找不到该数据集")
    shutil.rmtree(directory, ignore_errors=True)
    return {"ok": True}


class MemoryRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_MEMORY_CHARS)


@app.get("/api/memory")
def list_memory() -> dict:
    """长期记忆列表。前端用它显示"记住了什么"，也方便用户删除。"""
    return {"memories": _memory_store().load()}


@app.post("/api/memory", status_code=201)
def add_memory(request: MemoryRequest) -> dict:
    record = _memory_store().add(request.text)
    if record is None:
        raise HTTPException(
            status_code=400,
            detail="没有写入：内容为空、过长、重复，或包含密码/密钥等敏感信息。",
        )
    return record


@app.delete("/api/memory/{memory_id}")
def delete_memory(memory_id: str) -> dict:
    if not _memory_store().delete(memory_id):
        raise HTTPException(status_code=404, detail="找不到该记忆")
    return {"ok": True}


@app.get("/api/asks/{ask_id}/charts/{name}")
def chart(ask_id: str, name: str) -> FileResponse:
    if not _ID_RE.match(ask_id):
        raise HTTPException(status_code=404, detail="找不到该图表")
    path = resolve_chart(_ASK_DIR / ask_id, name)
    if path is None:
        raise HTTPException(status_code=404, detail="找不到该图表")
    return FileResponse(path, media_type="image/png")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_STATIC / "index.html", media_type="text/html; charset=utf-8")
