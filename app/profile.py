"""生成数据表的"概况"，写进 system prompt。

这里是确定性代码，不是模型调用：每次都从真实 CSV 算出来，
所以模型不需要花步数去探索表结构。
"""

from __future__ import annotations

import pandas as pd

MAX_SAMPLE_ROWS = 3
MAX_VALUE_CHARS = 40
MAX_UNIQUE_VALUES = 12


def read_csv_flexible(path) -> pd.DataFrame:
    """按 UTF-8 → UTF-8-BOM → GB18030 的顺序尝试读取。

    Windows 上导出的 CSV 经常是 GBK 系编码，直接 utf-8 会炸。
    """
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error  # type: ignore[misc]


def _short(value: object) -> str:
    """把单元格截断并压成单行——避免数据里的换行/指令污染 prompt。"""
    text = str(value).replace("\r", " ").replace("\n", " ")
    if len(text) > MAX_VALUE_CHARS:
        text = text[:MAX_VALUE_CHARS] + "…"
    return text


def build_profile(df: pd.DataFrame) -> str:
    lines = [f"行数: {len(df)}，列数: {len(df.columns)}", "列:"]

    for col in df.columns:
        series = df[col]
        dtype = str(series.dtype)
        nulls = int(series.isna().sum())
        detail = ""

        if pd.api.types.is_numeric_dtype(series):
            if series.notna().any():
                detail = f"，范围 {series.min():.6g} ~ {series.max():.6g}"
        elif pd.api.types.is_datetime64_any_dtype(series):
            if series.notna().any():
                detail = f"，范围 {series.min():%Y-%m-%d} ~ {series.max():%Y-%m-%d}"
        else:
            unique = series.dropna().unique()
            if 0 < len(unique) <= MAX_UNIQUE_VALUES:
                shown = "、".join(_short(v) for v in unique)
                detail = f"，取值: {shown}"
            elif len(unique) > MAX_UNIQUE_VALUES:
                detail = f"，{len(unique)} 个不同取值，例如: " + "、".join(
                    _short(v) for v in unique[:5]
                )

        lines.append(f"- {col} ({dtype}，空值 {nulls}{detail})")

    sample = df.head(MAX_SAMPLE_ROWS).copy()
    for col in sample.columns:
        sample[col] = sample[col].map(_short)
    lines.append(f"前 {min(MAX_SAMPLE_ROWS, len(df))} 行:")
    lines.append(sample.to_string(index=False))

    return "\n".join(lines)
