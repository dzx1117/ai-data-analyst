"""生成评测题集 questions.jsonl。

每道题 = 自然语言问法 + 校验方式 + 标准答案。
标准答案由这里的 pandas 代码**算出来**，不是手敲的 —— 手敲很容易错，
而且改了数据集之后无法自动同步。

``split`` 字段：
* ``dev`` —— 写 prompt 和调试时看得到的题
* ``holdout`` —— 定稿前不看的题，用来检查是否对 prompt 过拟合
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

import make_dataset

HERE = Path(__file__).resolve().parent


@dataclass
class Question:
    id: str
    split: str
    question: str
    answer_type: str          # number / ratio / category / list / date / month
    expected: object
    tol: float = 0.0


def money_tol(value: float) -> float:
    return max(0.05, abs(float(value)) * 0.001)


COUNT_TOL = 0.01
RATIO_TOL = 0.15          # 百分比，单位是百分点


def build(df: pd.DataFrame) -> list[Question]:
    df = df.copy()
    df["order_time"] = pd.to_datetime(df["order_time"])
    df["month"] = df["order_time"].dt.strftime("%Y-%m")
    df["date"] = df["order_time"].dt.strftime("%Y-%m-%d")
    df["weekend"] = df["order_time"].dt.dayofweek >= 5

    qs: list[Question] = []

    def add(qid, split, question, answer_type, expected, tol=0.0):
        qs.append(Question(qid, split, question, answer_type, expected, tol))

    revenue = df["pay_amount"].sum()
    city_revenue = df.groupby("city")["pay_amount"].sum().sort_values(ascending=False)
    city_orders = df.groupby("city").size().sort_values(ascending=False)
    city_avg = df.groupby("city")["pay_amount"].mean().sort_values(ascending=False)
    cat_revenue = df.groupby("category")["pay_amount"].sum().sort_values(ascending=False)
    cat_avg = df.groupby("category")["pay_amount"].mean().sort_values(ascending=False)
    cat_discount = df.groupby("category")["discount"].mean().sort_values(ascending=False)
    month_orders = df.groupby("month").size().sort_values(ascending=False)
    merchants = df.groupby("merchant_id").size().sort_values(ascending=False)

    # 复购率：某城市里下单 >=2 次的用户，占该城市全部用户的比例
    per_user = df.groupby(["city", "user_id"]).size().reset_index(name="n")
    repeat_rate = (
        per_user.groupby("city")["n"].apply(lambda s: float((s >= 2).mean()))
    ).sort_values(ascending=False)

    # ---------- 单表聚合 ----------
    add("q001", "dev", "所有订单的实付金额（pay_amount）合计是多少？",
        "number", round(float(revenue), 2), money_tol(revenue))
    add("q002", "dev", "一共有多少笔订单？", "number", int(len(df)), COUNT_TOL)
    add("q003", "dev", "全部订单的平均实付金额是多少？",
        "number", round(float(df["pay_amount"].mean()), 2),
        money_tol(df["pay_amount"].mean()))
    add("q004", "dev", "所有订单的平均优惠金额是多少？",
        "number", round(float(df["discount"].mean()), 2), 0.02)
    add("q005", "dev", "单笔实付金额最高是多少？",
        "number", round(float(df["pay_amount"].max()), 2), 0.02)

    # ---------- 分组 Top-N ----------
    add("q010", "dev", "按实付金额统计，总销售额最高的城市是哪个？",
        "category", str(city_revenue.index[0]))
    add("q011", "dev", "按实付金额统计，销售额最高的品类是哪个？",
        "category", str(cat_revenue.index[0]))
    add("q012", "dev", "销售额最高的 3 个品类是哪三个？",
        "list", [str(x) for x in cat_revenue.index[:3]])
    add("q013", "dev", "销售额最高的 3 个城市是哪三个？",
        "list", [str(x) for x in city_revenue.index[:3]])
    add("q014", "dev", "订单数最多的 3 个商家是哪三个？",
        "list", [str(x) for x in merchants.index[:3]])
    add("q015", "dev", "订单数第二多的城市是哪个？", "category", str(city_orders.index[1]))
    add("q016", "dev", "单笔实付金额最高的那笔订单来自哪个城市？",
        "category", str(df.loc[df["pay_amount"].idxmax(), "city"]))

    # ---------- 均值 / 极值 ----------
    add("q020", "dev", "哪个城市的平均实付金额（客单价）最高？",
        "category", str(city_avg.index[0]))
    add("q021", "dev", "哪个城市的平均实付金额（客单价）最低？",
        "category", str(city_avg.index[-1]))
    add("q022", "dev", "平均优惠金额最高的品类是哪个？",
        "category", str(cat_discount.index[0]))

    # ---------- 时间序列 ----------
    add("q030", "dev", "订单数最多的月份是哪一个？（格式 YYYY-MM）",
        "month", str(month_orders.index[0]))
    add("q031", "holdout", "实付总额最高的那一天是哪一天？（格式 YYYY-MM-DD）",
        "date", str(df.groupby("date")["pay_amount"].sum().idxmax()))
    weekend_avg = df.loc[df["weekend"], "pay_amount"].mean()
    weekday_avg = df.loc[~df["weekend"], "pay_amount"].mean()
    add("q032", "dev", "周末订单与工作日订单的平均实付金额相差多少元？（取绝对值，保留两位小数）",
        "number", round(abs(float(weekend_avg - weekday_avg)), 2), 0.05)

    # ---------- 条件筛选 / 比例 ----------
    refund_rate = float(df["refunded"].mean()) * 100
    add("q040", "dev", "退款订单占全部订单的比例是多少？（百分数，保留两位小数）",
        "ratio", round(refund_rate, 2), RATIO_TOL)
    add("q041", "dev", "一共有多少笔退款订单？", "number", int(df["refunded"].sum()), COUNT_TOL)
    add("q042", "dev", "新用户订单占全部订单的比例是多少？（百分数，保留两位小数）",
        "ratio", round(float(df["is_new_user"].mean()) * 100, 2), RATIO_TOL)
    new_avg = df.loc[df["is_new_user"], "pay_amount"].mean()
    old_avg = df.loc[~df["is_new_user"], "pay_amount"].mean()
    add("q043", "dev", "新用户与老用户的平均实付金额相差多少元？（取绝对值，保留两位小数）",
        "number", round(abs(float(new_avg - old_avg)), 2), 0.05)
    over100 = int((df["pay_amount"] > 100).sum())
    add("q044", "dev", "实付金额超过 100 元的订单有多少笔？", "number", over100, COUNT_TOL)
    discount_share = float(df["discount"].sum() / df["amount"].sum()) * 100
    add("q045", "holdout", "优惠金额合计占原价金额合计的比例是多少？（百分数，保留两位小数）",
        "ratio", round(discount_share, 2), RATIO_TOL)

    # ---------- 复购率（多步计算） ----------
    add("q050", "holdout",
        "哪个城市的复购率最高？复购用户指在该城市下单 2 次及以上的用户。",
        "category", str(repeat_rate.index[0]))

    # ---------- 参数化变体：城市 ----------
    for i, city in enumerate(["上海", "北京", "杭州", "南京", "合肥", "成都"], start=1):
        add(f"q1{i:02d}", "dev" if i <= 4 else "holdout",
            f"{city}一共有多少笔订单？", "number", int(city_orders[city]), COUNT_TOL)

    for i, city in enumerate(["上海", "北京", "杭州", "武汉", "苏州"], start=1):
        value = float(city_revenue[city])
        add(f"q2{i:02d}", "dev" if i <= 3 else "holdout",
            f"{city}的实付金额合计是多少？", "number", round(value, 2), money_tol(value))

    for i, city in enumerate(["北京", "上海", "杭州", "南京"], start=1):
        value = int(df.loc[df["city"] == city, "refunded"].sum())
        add(f"q3{i:02d}", "dev" if i <= 3 else "holdout",
            f"{city}有多少笔退款订单？", "number", value, COUNT_TOL)

    # ---------- 参数化变体：月份 ----------
    month_revenue = df.groupby("month")["pay_amount"].sum()
    for i, month in enumerate(["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06"], start=1):
        value = float(month_revenue[month])
        add(f"q4{i:02d}", "dev" if i <= 4 else "holdout",
            f"2025 年 {int(month[-2:])} 月的实付金额合计是多少？",
            "number", round(value, 2), money_tol(value))

    # ---------- 参数化变体：品类 ----------
    for i, category in enumerate(["中式快餐", "奶茶饮品", "火锅烧烤", "甜点烘焙", "水果生鲜"], start=1):
        value = float(cat_avg[category])
        add(f"q5{i:02d}", "dev" if i <= 3 else "holdout",
            f"{category}的平均实付金额是多少？", "number", round(value, 2), money_tol(value))

    for i, category in enumerate(["中式快餐", "奶茶饮品", "火锅烧烤", "水果生鲜"], start=1):
        value = float(cat_revenue[category])
        add(f"q6{i:02d}", "dev" if i <= 3 else "holdout",
            f"{category}的实付金额合计是多少？", "number", round(value, 2), money_tol(value))

    # ---------- 交叉分组 ----------
    top_city_by_category = df.groupby(["category", "city"]).size().reset_index(name="n")
    for i, category in enumerate(["中式快餐", "奶茶饮品", "火锅烧烤", "甜点烘焙", "水果生鲜"], start=1):
        subset = top_city_by_category[top_city_by_category["category"] == category]
        winner = subset.sort_values("n", ascending=False).iloc[0]["city"]
        add(f"q7{i:02d}", "dev" if i <= 3 else "holdout",
            f"{category}品类中，订单数最多的城市是哪个？", "category", str(winner))

    city_top_category = df.groupby(["city", "category"])["pay_amount"].sum().reset_index()
    for i, city in enumerate(["上海", "北京", "杭州"], start=1):
        subset = city_top_category[city_top_category["city"] == city]
        winner = subset.sort_values("pay_amount", ascending=False).iloc[0]["category"]
        add(f"q8{i:02d}", "holdout" if i == 3 else "dev",
            f"{city}的销售额最高的品类是哪个？", "category", str(winner))

    return qs


def main() -> int:
    df = make_dataset.build()
    questions = build(df)

    out = HERE / "questions.jsonl"
    with out.open("w", encoding="utf-8") as handle:
        for question in questions:
            handle.write(json.dumps(asdict(question), ensure_ascii=False) + "\n")

    dev = sum(1 for q in questions if q.split == "dev")
    holdout = len(questions) - dev
    print(f"写入 {out}")
    print(f"共 {len(questions)} 题：dev {dev} / holdout {holdout}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
