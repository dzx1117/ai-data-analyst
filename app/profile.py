"""生成数据表的"概况"，写进 system prompt。

这里是确定性代码，不是模型调用：每次都从真实文件算出来，
所以模型不需要花步数去探索表结构。
"""

from __future__ import annotations

import pandas as pd

from .loaders import load_table

MAX_SAMPLE_ROWS = 3
MAX_VALUE_CHARS = 40
MAX_UNIQUE_VALUES = 12
MAX_TABLES_IN_PROFILE = 12


def read_csv_flexible(path) -> pd.DataFrame:
    """兼容旧名字：现在按扩展名选择读取器（见 :mod:`app.loaders`）。

    名字保留是因为评测脚本和已有调用方都在用它；行为已经覆盖
    CSV / TSV / Excel / JSON / Parquet / Feather / HTML 表格。
    """
    return load_table(path)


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


def build_tables_profile(tables: dict[str, pd.DataFrame]) -> str:
    """多表时给每张表各写一段概况，单表时和 :func:`build_profile` 一样。"""
    if not tables:
        raise ValueError("没有可分析的表")

    names = list(tables)
    if len(names) == 1:
        return build_profile(tables[names[0]])

    shown = names[:MAX_TABLES_IN_PROFILE]
    lines = [
        f"本次共 {len(tables)} 张表，可用表名：{'、'.join(shown)}"
        + ("……（其余表未展开）" if len(names) > len(shown) else ""),
        f"`df` 是第一张表（{shown[0]}），其余表用 `tables[表名]` 获取；"
        "需要跨表分析时用 pandas 的 merge / concat 等关联。",
    ]
    for index, name in enumerate(shown):
        frame = tables[name]
        title = f"{'主表' if index == 0 else '表'} {name}（`tables[{name!r}]`）"
        lines.append("")
        lines.append(f"## {title}")
        lines.append(build_profile(frame))
    return "\n".join(lines)
