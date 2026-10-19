"""脏数据评测集的可复现性测试。

题集里的标准答案必须能从提交的 CSV 和 ``clean()`` 重新算出来——
否则改了生成脚本却忘了重跑题集，评测就会拿旧答案去比新数据。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
if str(EVAL) not in sys.path:
    sys.path.insert(0, str(EVAL))

import build_dirty_questions as bdq     # noqa: E402
import make_dataset as base             # noqa: E402
import make_dirty_dataset as mdd        # noqa: E402

from app.profile import read_csv_flexible  # noqa: E402

DATASET = EVAL / "datasets" / "orders_dirty.csv"
QUESTIONS = EVAL / "questions_dirty.jsonl"


def test_clean_handles_every_kind_of_dirt():
    dirty = pd.DataFrame(
        {
            "order_id": ["A", "A", "B", "C"],
            "city": [" 上海", " 上海", "北京 ", "上海"],
            "order_time": [
                "2025-01-02 10:00:00",
                "2025/01/02 10:00",
                "2025-03-04 11:00:00",
                "2025/03/04 11:00",
            ],
            "amount": ["￥1,234.50", "￥1,234.50", "￥10.00", "￥5.00"],
            "discount": ["￥0.00", "￥0.00", "￥1.00", "￥0.00"],
            "pay_amount": ["￥1,234.50", "￥1,234.50", "", "￥5.00"],
            "refunded": ["是", "是", "N", "True"],
        }
    )

    cleaned = bdq.clean(dirty)

    assert len(cleaned) == 3                      # 重复 order_id 去重
    assert cleaned["city"].tolist() == ["上海", "北京", "上海"]
    assert cleaned["amount"].tolist() == [1234.5, 10.0, 5.0]
    assert int(cleaned["pay_amount"].isna().sum()) == 1
    assert cleaned["refunded"].tolist() == [True, False, True]
    assert cleaned["order_time"].dtype.kind == "M"


def test_dirty_dataset_is_deterministic():
    first = mdd.build()
    second = mdd.build()

    assert first.equals(second)
    assert len(first) == base.ROWS + mdd.DUPLICATE_ROWS
    assert first["amount"].str.startswith("￥").all()
    assert (first["order_time"].str.contains("/")).any()
    assert (first["pay_amount"] == "").any()


@pytest.mark.skipif(not DATASET.exists(), reason="脏数据 CSV 未生成")
def test_committed_questions_match_the_committed_dataset():
    built = {q.id: q.expected for q in bdq.build(read_csv_flexible(DATASET))}

    rows = [
        json.loads(line)
        for line in QUESTIONS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert len(rows) == 17
    for row in rows:
        expected = built[row["id"]]
        if isinstance(expected, float):
            assert expected == pytest.approx(row["expected"], rel=1e-9)
        else:
            assert expected == row["expected"]
