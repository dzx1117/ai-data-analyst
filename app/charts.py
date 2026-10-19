"""图表产物的管理（服务端一侧）。

图片本身由 worker 自动保存到运行目录，这里负责：校验文件名、
列出目录里的图表、把路径映射成 URL。文件名经过白名单校验，
不会把任意路径交给 HTTP 层。
"""

from __future__ import annotations

import re
from pathlib import Path

# worker 生成的文件名形如 chart_1743..._3.png
CHART_NAME_RE = re.compile(r"^chart_[0-9]{8,20}_[0-9]{1,4}\.png$")


def is_chart_name(name: str) -> bool:
    return bool(CHART_NAME_RE.match(name))


def resolve_chart(run_dir: str | Path, name: str) -> Path | None:
    """返回图表的绝对路径；名字不合法或文件不存在时返回 None。"""
    if not is_chart_name(name):
        return None
    path = Path(run_dir) / name
    if not path.is_file():
        return None
    return path


def list_charts(run_dir: str | Path) -> list[str]:
    directory = Path(run_dir)
    if not directory.is_dir():
        return []
    names = [p.name for p in directory.iterdir() if p.is_file() and is_chart_name(p.name)]
    return sorted(names)
