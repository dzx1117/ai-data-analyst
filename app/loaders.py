"""把各种表格文件读成 DataFrame。

Agent 本身不关心数据来自哪种格式——只要最后变成 ``df``，
后面的代码生成、执行、自纠错都是同一套。

支持的范围是**表格类文件**：

* 分隔文本：``.csv`` / ``.tsv`` / ``.txt``（自动识别 ``,`` `\\t` ``;`` ``|``）
* Excel：``.xlsx`` / ``.xlsm`` / ``.xls``（默认读第一个工作表）
* JSON：``.json`` / ``.jsonl`` / ``.ndjson``
* 列式：``.parquet`` / ``.feather``
* HTML 表格：``.html`` / ``.htm``
* PDF / Word：抽取文件里的第一个表格（``.pdf`` / ``.docx``）

一次也可以读多张表（多个文件，或一个目录），见 :func:`load_tables`。
图片不是表格文件，需要先经过视觉模型识别，不在这一层解决。
"""

from __future__ import annotations

import io
import json
import re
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
    ".pdf",
    ".docx",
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
    ".pdf": "PDF 表格",
    ".docx": "Word 表格",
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
# PDF / Word：从文档里抽表格
# ---------------------------------------------------------------------------
def _cell_text(value: object) -> str:
    if value is None:
        return ""
    # 换行压成空格，免得单元格内容在 prompt 里把表结构冲散
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def _unique_columns(names: list[str]) -> list[str]:
    result: list[str] = []
    seen: dict[str, int] = {}
    for index, raw in enumerate(names, start=1):
        name = _cell_text(raw) or f"列{index}"
        count = seen.get(name, 0) + 1
        seen[name] = count
        result.append(name if count == 1 else f"{name}_{count}")
    return result


def _coerce_numbers(frame: pd.DataFrame) -> pd.DataFrame:
    """文档抽取出来的数字都是字符串，能整体转成数值的列就转掉。"""
    for column in frame.columns:
        text = frame[column].astype(str).str.strip()
        filled = text != ""
        if not filled.any():
            continue
        candidate = text.str.replace(",", "", regex=False).where(filled, None)
        numeric = pd.to_numeric(candidate, errors="coerce")
        if numeric.notna().sum() == filled.sum():
            frame[column] = numeric
    return frame


def _frame_from_rows(rows: list[list]) -> pd.DataFrame | None:
    """把文档抽取出来的字符串网格转成带表头的 DataFrame。"""
    cleaned = [[_cell_text(cell) for cell in row] for row in rows or []]
    cleaned = [row for row in cleaned if any(row)]
    if len(cleaned) < 2:
        return None  # 只有一行，分不出表头和数据

    width = max(len(row) for row in cleaned)
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    frame = pd.DataFrame(cleaned[1:], columns=_unique_columns(cleaned[0]))
    return _coerce_numbers(frame)


def _read_pdf_tables(path: Path) -> list[pd.DataFrame]:
    import pdfplumber

    frames: list[pd.DataFrame] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            for rows in page.extract_tables() or []:
                frame = _frame_from_rows(rows)
                if frame is not None:
                    frames.append(frame)
    return frames


def _read_docx_tables(path: Path) -> list[pd.DataFrame]:
    import docx

    frames: list[pd.DataFrame] = []
    for table in docx.Document(str(path)).tables:
        frame = _frame_from_rows(
            [[cell.text for cell in row.cells] for row in table.rows]
        )
        if frame is not None:
            frames.append(frame)
    return frames


def _read_document_tables(path: Path) -> list[pd.DataFrame]:
    if path.suffix.lower() == ".pdf":
        return _read_pdf_tables(path)
    return _read_docx_tables(path)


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
        elif suffix in {".pdf", ".docx"}:
            frames = _read_document_tables(path)
            if not frames:
                raise ValueError(
                    f"{format_name(path)} 里没有找到表格；"
                    "扫描件或纯文本文档需要先做版面抽取"
                )
            frame = frames[0]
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


# ---------------------------------------------------------------------------
# 多张表
# ---------------------------------------------------------------------------
def source_name(path: str | Path) -> str:
    return Path(path).stem.strip() or "table"


def resolve_sources(data) -> list[tuple[str, Path]]:
    """把「单个文件 / 目录 / 一组文件」统一成 ``[(表名, 路径)]``。

    表名默认取文件名（不含扩展名）；这里只负责展开，不做去重——
    真正的表名冲突在 :func:`load_tables` 里统一处理，因为一份 PDF
    可能展开成多张表。
    """
    raw = [data] if isinstance(data, (str, Path)) else list(data)
    sources: list[tuple[str, Path]] = []

    def add(name: str | None, path: str | Path) -> None:
        path = Path(path)
        sources.append(((name or source_name(path)).strip() or "table", path))

    for item in raw:
        if (
            isinstance(item, (tuple, list))
            and len(item) == 2
            and not isinstance(item[0], int)
        ):
            add(str(item[0]), item[1])
            continue
        path = Path(item)
        if path.is_dir():
            files = sorted(
                p for p in path.iterdir() if p.is_file() and is_supported(p)
            )
            if not files:
                raise ValueError(f"目录里没有支持的表格文件：{path}")
            for file in files:
                add(None, file)
        else:
            add(None, path)
    return sources


def _unique_key(base: str, tables: dict[str, pd.DataFrame]) -> str:
    if base not in tables:
        return base
    index = 2
    while f"{base}_{index}" in tables:
        index += 1
    return f"{base}_{index}"


def load_tables(data) -> dict[str, pd.DataFrame]:
    """一次读多张表，返回 ``{表名: DataFrame}``。

    ``data`` 可以是单个文件、目录，或由文件路径 / ``(表名, 路径)``
    组成的序列。PDF / Word 里抽出的多张表格会按出现顺序命名为
    ``<文件名>``、``<文件名>_2``……；重名时依次加 ``_2 / _3``。
    """
    tables: dict[str, pd.DataFrame] = {}
    for name, path in resolve_sources(data):
        if path.suffix.lower() in {".pdf", ".docx"}:
            try:
                frames = _read_document_tables(path)
            except ImportError as exc:
                missing = getattr(exc, "name", None) or str(exc)
                raise UnsupportedFormat(
                    f"读取 {format_name(path)} 需要额外依赖（{missing}），"
                    f"请先 pip install -r requirements.txt"
                ) from exc
            if not frames:
                raise ValueError(
                    f"{format_name(path)} 里没有找到表格：{path.name}"
                )
            for index, frame in enumerate(frames, start=1):
                base = name if index == 1 else f"{name}_{index}"
                tables[_unique_key(base, tables)] = frame
        else:
            tables[_unique_key(name, tables)] = load_table(path)

    if not tables:
        raise ValueError("没有可读取的表格文件")
    return tables
