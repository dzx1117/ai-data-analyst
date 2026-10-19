"""让 pytest 能 import 到 app / eval 包，并准备一个极小的测试数据表。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for candidate in (str(ROOT), str(ROOT / "eval")):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import pandas as pd
import pytest


@pytest.fixture
def tiny_csv(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.csv"
    pd.DataFrame(
        {
            "order_id": ["O1", "O2", "O3", "O4"],
            "city": ["上海", "北京", "上海", "杭州"],
            "category": ["快餐", "奶茶", "快餐", "奶茶"],
            "pay_amount": [10.0, 20.0, 30.0, 40.0],
            "order_time": [
                "2025-01-01 12:00:00",
                "2025-01-02 13:00:00",
                "2025-02-01 18:00:00",
                "2025-02-02 19:00:00",
            ],
        }
    ).to_csv(path, index=False, encoding="utf-8-sig")
    return path
