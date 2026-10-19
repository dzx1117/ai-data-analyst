"""FastAPI 服务：上传 CSV → 提问 → 返回答案、图表和完整步骤轨迹。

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
from app.profile import build_profile, read_csv_flexible              # noqa: E402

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


def _dataset_dir(dataset_id: str) -> Path:
    if not _ID_RE.match(dataset_id):
        raise HTTPException(status_code=404, detail="找不到该数据集")
    directory = _UPLOAD_DIR / dataset_id
    if not (directory / "data.csv").is_file():
        raise HTTPException(status_code=404, detail="找不到该数据集")
    return directory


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
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="只支持 .csv 文件")

    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="文件超过 10 MB")
    if not payload.strip():
        raise HTTPException(status_code=400, detail="文件是空的")

    dataset_id = uuid.uuid4().hex
    directory = _UPLOAD_DIR / dataset_id
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "data.csv"
    target.write_bytes(payload)

    try:
        frame = read_csv_flexible(target)
    except Exception as exc:
        shutil.rmtree(directory, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"无法解析 CSV：{exc}") from exc

    profile = build_profile(frame)
    meta = {
        "filename": filename,
        "rows": int(len(frame)),
        "columns": [str(c) for c in frame.columns],
        "profile": profile,
    }
    (directory / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _prune(_UPLOAD_DIR, KEEP_DATASETS)

    return {"dataset_id": dataset_id, **meta}


class AskRequest(BaseModel):
    dataset_id: str
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


@app.post("/api/ask")
async def ask(request: AskRequest) -> dict:
    csv_path = _dataset_dir(request.dataset_id) / "data.csv"
    if not settings.has_api_key:
        raise HTTPException(
            status_code=503,
            detail="服务端没有配置 DEEPSEEK_API_KEY，无法调用模型。",
        )

    ask_id = uuid.uuid4().hex
    run_dir = _ASK_DIR / ask_id
    run_dir.mkdir(parents=True, exist_ok=True)

    agent = DataAnalystAgent()
    try:
        result = await run_in_threadpool(
            agent.ask, request.question.strip(), csv_path, run_dir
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
