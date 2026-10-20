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
from fastapi.responses import FileResponse                            # noqa: E402
from pydantic import BaseModel, Field                                 # noqa: E402

from app.agent import DataAnalystAgent                                # noqa: E402
from app.charts import resolve_chart                                  # noqa: E402
from app.config import settings                                       # noqa: E402
from app.loaders import (                                             # noqa: E402
    describe_formats,
    format_name,
    IMAGE_SUFFIXES,
    load_table,
    looks_like_image,
    TABULAR_SUFFIXES,
)
from app.profile import build_profile                                # noqa: E402
from app.vision import MAX_IMAGE_BYTES                               # noqa: E402

MAX_UPLOAD_BYTES = 10 * 1024 * 1024      # 10 MB
MAX_QUESTION_CHARS = 500
KEEP_DATASETS = 20

_UPLOAD_DIR = settings.runs_dir / "datasets"
_ASK_DIR = settings.runs_dir / "asks"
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


def _data_file(directory: Path) -> Path:
    """上传时统一存成 ``data<扩展名>``，这里按文件名找回来。"""
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.stem == "data":
            return path
    raise HTTPException(status_code=404, detail="找不到该数据集")


def _dataset_dir(dataset_id: str) -> Path:
    if not _ID_RE.match(dataset_id):
        raise HTTPException(status_code=404, detail="找不到该数据集")
    directory = _UPLOAD_DIR / dataset_id
    if not directory.is_dir():
        raise HTTPException(status_code=404, detail="找不到该数据集")
    _data_file(directory)  # 不存在会抛 404
    return directory


def _read_meta(directory: Path) -> dict:
    try:
        return json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict:
    # 只报告"有没有配置"，绝不返回密钥本身
    return {
        "ok": True,
        "model": settings.model,
        "api_key_configured": settings.has_api_key,
        "max_steps": settings.max_steps,
    }


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    image = suffix in IMAGE_SUFFIXES
    if image:
        allowed = "图片（PNG / JPG / WEBP / BMP）、" + describe_formats()
    else:
        allowed = describe_formats()
    if suffix not in TABULAR_SUFFIXES and not image:
        raise HTTPException(
            status_code=400,
            detail=f"不支持 {suffix or '无扩展名'} 文件；支持：{allowed}",
        )

    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    limit = MAX_IMAGE_BYTES if image else MAX_UPLOAD_BYTES
    if len(payload) > limit:
        raise HTTPException(
            status_code=413, detail=f"文件超过 {limit // 1024 // 1024} MB"
        )
    if not payload:
        raise HTTPException(status_code=400, detail="文件是空的")

    dataset_id = uuid.uuid4().hex
    directory = _UPLOAD_DIR / dataset_id
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"data{suffix}"
    target.write_bytes(payload)

    if image:
        if not looks_like_image(target):
            shutil.rmtree(directory, ignore_errors=True)
            raise HTTPException(status_code=400, detail="这个文件不是有效的图片")
        meta = {
            "filename": filename,
            "format": "图片",
            "kind": "image",
            "rows": 0,
            "columns": [],
            "profile": "（图片将由视觉模型识别）",
        }
    else:
        try:
            frame = load_table(target)
        except Exception as exc:
            shutil.rmtree(directory, ignore_errors=True)
            raise HTTPException(
                status_code=400, detail=f"无法解析 {format_name(target)} 文件：{exc}"
            ) from exc

        meta = {
            "filename": filename,
            "format": format_name(target),
            "kind": "table",
            "rows": int(len(frame)),
            "columns": [str(c) for c in frame.columns],
            "profile": build_profile(frame),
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
    data_path = _data_file(directory)
    is_image = _read_meta(directory).get("kind") == "image"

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
            runner, request.question.strip(), data_path, run_dir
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
