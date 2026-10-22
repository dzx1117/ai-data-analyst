"""FastAPI 服务：上传表格文件 → 提问 → 返回答案、图表和完整步骤轨迹。

支持 CSV / TSV / Excel / JSON / Parquet / Feather / HTML 表格，
读取逻辑与 CLI 共用 :mod:`app.loaders`。

启动::

    uvicorn server.main:app --reload
    # 或者
    python -m app.cli serve
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, HTTPException, UploadFile          # noqa: E402
from fastapi.concurrency import run_in_threadpool                     # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse         # noqa: E402
from pydantic import BaseModel, Field                                 # noqa: E402

from app.agent import DataAnalystAgent                                # noqa: E402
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
from app.config import settings                                       # noqa: E402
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
from app.vision import MAX_IMAGE_BYTES                               # noqa: E402

MAX_UPLOAD_BYTES = 10 * 1024 * 1024      # 10 MB，单个文件
MAX_UPLOAD_FILES = 10
MAX_QUESTION_CHARS = 500
MAX_CHAT_CHARS = 4000
KEEP_DATASETS = 20
KEEP_CONVERSATIONS = 50

_UPLOAD_DIR = settings.runs_dir / "datasets"
_ASK_DIR = settings.runs_dir / "asks"
_CHAT_DIR = settings.runs_dir / "chat"
_MEMORY_FILE = settings.runs_dir / "memory" / "memory.json"
_STATIC = Path(__file__).resolve().parent / "static"
_ID_RE = re.compile(r"^[0-9a-f]{32}$")

app = FastAPI(title="AI 数据分析 Agent", version="0.1.0")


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
        and path.suffix.lower() in (TABULAR_SUFFIXES | IMAGE_SUFFIXES)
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


@app.post("/api/upload")
async def upload(
    files: list[UploadFile] | None = File(default=None),
    file: UploadFile | None = File(default=None),
) -> dict:
    """上传一个或多个表格文件；图片只能单张上传。"""
    uploads = [item for item in (files or []) if item is not None]
    if file is not None:
        uploads.append(file)
    if not uploads:
        raise HTTPException(status_code=400, detail="没有收到文件")
    if len(uploads) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=400, detail=f"一次最多上传 {MAX_UPLOAD_FILES} 个文件"
        )

    prepared: list[tuple[str, str, bool, bytes]] = []
    for item in uploads:
        filename = Path(item.filename or "").name
        suffix = Path(filename).suffix.lower()
        image = suffix in IMAGE_SUFFIXES
        if suffix not in TABULAR_SUFFIXES and not image:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"不支持 {suffix or '无扩展名'} 文件；"
                    f"支持：图片（PNG / JPG / WEBP / BMP）、{describe_formats()}"
                ),
            )
        limit = MAX_IMAGE_BYTES if image else MAX_UPLOAD_BYTES
        payload = await item.read(limit + 1)
        if len(payload) > limit:
            raise HTTPException(
                status_code=413,
                detail=f"{filename} 超过 {limit // 1024 // 1024} MB",
            )
        if not payload:
            raise HTTPException(status_code=400, detail=f"{filename} 是空的")
        prepared.append((filename, suffix, image, payload))

    if any(entry[2] for entry in prepared) and len(prepared) > 1:
        raise HTTPException(
            status_code=400, detail="图片只能单张上传；表格可以多个一起传"
        )

    dataset_id = uuid.uuid4().hex
    directory = _UPLOAD_DIR / dataset_id
    directory.mkdir(parents=True, exist_ok=True)

    files_meta: list[dict] = []
    table_sources: list[tuple[str, Path]] = []
    try:
        for index, (filename, suffix, image, payload) in enumerate(prepared, start=1):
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
                    "format": "图片" if image else format_name(target),
                }
            )
            if not image:
                table_sources.append((Path(filename).stem or "table", target))
    except HTTPException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    except OSError as exc:
        shutil.rmtree(directory, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"文件保存失败：{exc}") from exc

    if len(prepared) == 1 and prepared[0][2]:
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
            tables = load_tables(table_sources)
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
def chat(request: ChatRequest):
    """统一入口：有表格走 Agent，其他走对话模型，结果以 SSE 流式返回。"""
    if not (settings.has_api_key or settings.has_vision_key):
        raise HTTPException(
            status_code=503,
            detail="服务端没有配置模型密钥，无法对话。",
        )

    store = ConversationStore(_CHAT_DIR)
    conversation_id = store.create(request.conversation_id)
    history = store.load(conversation_id)

    dataset_dir = None
    data = None
    meta: dict = {}
    if request.dataset_id:
        dataset_dir = _dataset_dir(request.dataset_id)
        meta = _read_meta(dataset_dir)
        kind = meta.get("kind", "table")
        data = (
            _data_file(dataset_dir)
            if kind == "image"
            else _dataset_sources(dataset_dir)
        )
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

    question = request.message.strip()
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
    store.append(conversation_id, user_message)

    route = "analysis" if use_analysis else "chat"

    # 先取系统提示词快照：这一轮刚说"记住……"的内容不应该同时出现在
    # "你之前记住的信息"里，否则模型会以为更早就记过。
    system_prompt = None if use_analysis else _system_prompt()

    # 用户明确说"记住……"时，不依赖模型也先落库。
    # 带表格时这句话通常是在说明分析口径，不是长期偏好，所以只限普通对话。
    explicit = None if use_analysis else explicit_memory(question)
    if explicit:
        _memory_store().add(explicit)

    def generate():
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
                result = runner(
                    _contextual_question(question, history), data, run_dir
                )
            except Exception as exc:  # 不把内部堆栈直接甩给前端
                yield _sse("error", {"detail": f"Agent 执行失败：{exc}"})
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
            for delta in ChatClient(settings).stream(messages):
                parts.append(delta)
                yield _sse("delta", {"text": delta})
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

        remembered = [explicit] if explicit else []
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
