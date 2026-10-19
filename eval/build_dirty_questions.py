"""在脏数据上生成评测题。

干净数据上模型一次就能写对，Agent 的自纠错根本没机会触发。
这一套题用的是 ``orders_dirty.csv``——金额是带 ￥ 的文本、时间混用两种格式、
城市名有空格、退款列有六种写法、还有重复行。模型必须真的把数据洗干净。

**清洗口径**（标准答案按这个口径计算，README 里也写明）：

1. 按 ``order_id`` 去重（保留第一条）
2. 金额列去掉 ￥ 和千分位逗号后转数值，空值记为缺失
3. ``city`` 去掉首尾空格
4. ``order_time`` 按混合格式解析
5. ``refunded`` 中 ``是 / Y / True`` 记为退款，``否 / N / False`` 记为未退款

题目本身只说明业务口径（去重），不提示技术细节（￥、混合日期、空格）——
这些应该由模型自己从数据概况里发现，或者从执行报错里学到。

用法::

    python eval/build_dirty_questions.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from app.profile import read_csv_flexible  # noqa: E402

DATASET = HERE / "datasets" / "orders_dirty.csv"
OUT = HERE / "questions_dirty.jsonl"

NOTE = (
    "（数据是系统导出，同一 order_id 可能有重复行，统计前请按 order_id 去重；"
    "pay_amount 的空单元格视为缺失，不要用其他列推算补全。）"
)


@dataclass
class Question:
    id: str
    split: str
    question: str
    answer_type: str
    expected: object
    tol: float = 0.0


def money_tol(value: float) -> float:
    return max(0.05, abs(float(value)) * 0.001)


COUNT_TOL = 0.01
RATIO_TOL = 0.15


_REFUND_TRUE = {True, "True", "true", "是", "Y", "y", "1", 1}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """按文档里的口径把脏数据洗干净——标准答案就从这个结果算。"""
    data = df.drop_duplicates(subset=["order_id"], keep="first").copy()

    for col in ("amount", "discount", "pay_amount"):
        text = data[col].astype("string")
        for symbol in ("￥", "¥", ","):
            text = text.str.replace(symbol, "", regex=False)
        data[col] = pd.to_numeric(text, errors="coerce")

    data["city"] = data["city"].astype("string").str.strip()
    data["order_time"] = pd.to_datetime(data["order_time"], format="mixed")
    data["refunded"] = data["refunded"].map(lambda v: v in _REFUND_TRUE).astype(bool)
    return data


def build(df: pd.DataFrame) -> list[Question]:
    df = clean(df)
    df["month"] = df["order_time"].dt.strftime("%Y-%m")
    df["date"] = df["order_time"].dt.strftime("%Y-%m-%d")

    qs: list[Question] = []

    def add(qid, split, text, answer_type, expected, tol=0.0):
        qs.append(Question(qid, split, text + NOTE, answer_type, expected, tol))

    revenue = float(df["pay_amount"].sum())
    avg = float(df["pay_amount"].mean())
    city_revenue = df.groupby("city")["pay_amount"].sum().sort_values(ascending=False)
    city_orders = df.groupby("city").size().sort_values(ascending=False)
    city_avg = df.groupby("city")["pay_amount"].mean().sort_values(ascending=False)
    cat_revenue = df.groupby("category")["pay_amount"].sum().sort_values(ascending=False)
    month_orders = df.groupby("month").size().sort_values(ascending=False)
    daily_revenue = df.groupby("date")["pay_amount"].sum().sort_values(ascending=False)

    add("d001", "dev", "一共有多少笔订单？", "number", int(len(df)), COUNT_TOL)
    add("d002", "dev", "实付金额合计是多少元？", "number", round(revenue, 2), money_tol(revenue))
    add("d003", "dev", "平均实付金额是多少元？", "number", round(avg, 2), money_tol(avg))
    add("d004", "dev", "销售额最高的城市是哪个？", "category", str(city_revenue.index[0]))
    add("d005", "dev", "退款订单有多少笔？", "number", int(df["refunded"].sum()), COUNT_TOL)
    add("d006", "dev", "退款订单占全部订单的比例是多少？（百分数，保留两位小数）",
        "ratio", round(float(df["refunded"].mean()) * 100, 2), RATIO_TOL)
    add("d007", "dev", "订单数最多的月份是哪一个？（格式 YYYY-MM）",
        "month", str(month_orders.index[0]))
    add("d008", "dev", "实付金额合计最高的那一天是哪一天？（格式 YYYY-MM-DD）",
        "date", str(daily_revenue.index[0]))
    add("d009", "dev", "销售额最高的品类是哪个？", "category", str(cat_revenue.index[0]))
    add("d010", "dev", "优惠金额合计是多少元？",
        "number", round(float(df["discount"].sum()), 2), money_tol(df["discount"].sum()))
    add("d011", "dev", "优惠金额合计占原价金额合计的比例是多少？（百分数，保留两位小数）",
        "ratio", round(float(df["discount"].sum() / df["amount"].sum()) * 100, 2), RATIO_TOL)
    add("d012", "dev", "实付金额缺失的订单有多少笔？",
        "number", int(df["pay_amount"].isna().sum()), COUNT_TOL)

    add("d013", "holdout", "上海的实付金额合计是多少元？",
        "number", round(float(city_revenue["上海"]), 2), money_tol(city_revenue["上海"]))
    add("d014", "holdout", "新用户订单占全部订单的比例是多少？（百分数，保留两位小数）",
        "ratio", round(float(df["is_new_user"].mean()) * 100, 2), RATIO_TOL)
    add("d015", "holdout", "平均实付金额（客单价）最高的城市是哪个？",
        "category", str(city_avg.index[0]))
    add("d016", "holdout", "订单数第二多的城市是哪个？",
        "category", str(city_orders.index[1]))
    fastfood = df[df["category"] == "中式快餐"].groupby("city").size()
    add("d017", "holdout", "中式快餐品类中，订单数最多的城市是哪个？",
        "category", str(fastfood.idxmax()))

    return qs


def main() -> int:
    if not DATASET.exists():
        print(f"找不到 {DATASET}，先生成：python eval/make_dirty_dataset.py")
        return 1

    questions = build(read_csv_flexible(DATASET))
    with OUT.open("w", encoding="utf-8") as handle:
        for question in questions:
            handle.write(json.dumps(asdict(question), ensure_ascii=False) + "\n")

    dev = sum(1 for q in questions if q.split == "dev")
    print(f"写入 {OUT}")
    print(f"共 {len(questions)} 题：dev {dev} / holdout {len(questions) - dev}")

    # 打印答案用于人工复核（同时检查 Top-N 是否存在并列）
    for q in questions:
        print(f"  {q.id} [{q.split}] {q.expected!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
