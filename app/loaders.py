"""把各种表格文件读成 DataFrame。

Agent 本身不关心数据来自哪种格式——只要最后变成 ``df``，
后面的代码生成、执行、自纠错都是同一套。

支持的范围是**表格类文件**：

* 分隔文本：``.csv`` / ``.tsv`` / ``.txt``（自动识别 ``,`` `\\t` ``;`` ``|``）
* Excel：``.xlsx`` / ``.xlsm`` / ``.xls``（默认读第一个工作表）
* JSON：``.json`` / ``.jsonl`` / ``.ndjson``
* 列式：``.parquet`` / ``.feather``
* HTML 表格：``.html`` / ``.htm``

PDF / Word / 图片不是表格文件，需要先做文本或表格抽取，不在这一层解决。
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

TABULAR_SUFFIXES = {
    ".csv",
    ".tsv",
    ".txt",
    ".xlsx",
    ".xlsm",
    ".xls",
    ".json",
    ".jsonl",
    ".ndjson",
    ".parquet",
    ".feather",
    ".html",
    ".htm",
}

FORMAT_NAMES = {
    ".csv": "CSV",
    ".tsv": "TSV",
    ".txt": "分隔文本",
    ".xlsx": "Excel",
    ".xlsm": "Excel",
    ".xls": "Excel（旧格式）",
    ".json": "JSON",
    ".jsonl": "JSON Lines",
    ".ndjson": "JSON Lines",
    ".parquet": "Parquet",
    ".feather": "Feather",
    ".html": "HTML 表格",
    ".htm": "HTML 表格",
}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

_ENCODINGS = ("utf-8", "utf-8-sig", "gb18030")


class UnsupportedFormat(ValueError):
    """扩展名不在支持列表里，或缺少对应的读取依赖。"""


def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in TABULAR_SUFFIXES


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def looks_like_image(path: str | Path) -> bool:
    """按文件头判断是不是真图片，避免把改名的任意文件当图片收下。"""
    try:
        with Path(path).open("rb") as handle:
            head = handle.read(12)
    except OSError:
        return False
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if head.startswith(b"\xff\xd8\xff"):
        return True
    if head.startswith(b"BM"):
        return True
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return True
    return False


def format_name(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    return FORMAT_NAMES.get(suffix, suffix.lstrip(".").upper() or "未知格式")


def describe_formats() -> str:
    return " / ".join(
        dict.fromkeys(
            FORMAT_NAMES[s] for s in sorted(TABULAR_SUFFIXES, key=lambda s: FORMAT_NAMES[s])
        )
    )


# ---------------------------------------------------------------------------
# 读取器
# ---------------------------------------------------------------------------
def _first_line(path: Path, encoding: str) -> str:
    with path.open(encoding=encoding) as handle:
        for line in handle:
            if line.strip():
                return line
    return ""


def _sniff_sep(path: Path, encoding: str) -> str:
    """按第一行里各候选分隔符的出现次数选一个。

    比 ``csv.Sniffer`` 稳定：后者在列名带引号或只有两列时经常猜错。
    """
    line = _first_line(path, encoding)
    counts = {sep: line.count(sep) for sep in (",", "\t", ";", "|")}
    sep, count = max(counts.items(), key=lambda item: item[1])
    return sep if count else ","


def _read_delimited(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in _ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding, sep=_sniff_sep(path, encoding))
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error  # type: ignore[misc]


def _read_excel(path: Path, sheet: int | str) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet)


def _read_text(path: Path) -> str:
    last_error: Exception | None = None
    for encoding in _ENCODINGS:
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error  # type: ignore[misc]


def _read_json_lines(path: Path) -> pd.DataFrame:
    return pd.read_json(io.StringIO(_read_text(path)), lines=True)


def _read_json(path: Path) -> pd.DataFrame:
    text = _read_text(path)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # 也可能是 JSON Lines，按行读取
        return pd.read_json(io.StringIO(text), lines=True)

    if isinstance(data, dict):
        for key in ("data", "records", "rows", "items", "result"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = [data]

    if not isinstance(data, list):
        raise ValueError("JSON 顶层需要是对象数组，或包含 data / records / rows 数组")
    return pd.json_normalize(data)


def _read_html(path: Path) -> pd.DataFrame:
    tables = pd.read_html(path)
    if not tables:
        raise ValueError("HTML 里没有找到 <table>")
    return tables[0]


# ---------------------------------------------------------------------------
# 对外入口
# ---------------------------------------------------------------------------
def load_table(path: str | Path, sheet: int | str = 0) -> pd.DataFrame:
    """按扩展名读取一份表格。

    ``sheet`` 只对 Excel 生效：数字是工作表下标（从 0 开始），
    字符串是工作表名。其他格式忽略该参数。
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in IMAGE_SUFFIXES:
        raise UnsupportedFormat(
            "图片不是表格文件，需要先经过视觉模型识别（见 app/vision.py）"
        )
    if suffix not in TABULAR_SUFFIXES:
        raise UnsupportedFormat(
            f"不支持 {suffix or '无扩展名'} 文件；支持：{describe_formats()}"
        )
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")
    if path.stat().st_size == 0:
        raise ValueError("文件是空的")

    try:
        if suffix in {".csv", ".tsv", ".txt"}:
            frame = _read_delimited(path)
        elif suffix in {".xlsx", ".xlsm", ".xls"}:
            frame = _read_excel(path, sheet)
        elif suffix in {".json", ".jsonl", ".ndjson"}:
            frame = (
                _read_json_lines(path)
                if suffix in {".jsonl", ".ndjson"}
                else _read_json(path)
            )
        elif suffix == ".parquet":
            frame = pd.read_parquet(path)
        elif suffix == ".feather":
            frame = pd.read_feather(path)
        else:  # .html / .htm
            frame = _read_html(path)
    except ImportError as exc:
        missing = getattr(exc, "name", None) or str(exc)
        raise UnsupportedFormat(
            f"读取 {format_name(path)} 需要额外依赖（{missing}），"
            f"请先 pip install -r requirements.txt"
        ) from exc

    if frame is None or len(frame.columns) == 0:
        raise ValueError("文件里没有可读取的表格列")
    return frame
