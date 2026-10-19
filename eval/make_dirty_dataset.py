"""从干净数据派生一份"真实世界导出"的脏数据（固定种子）。

现实里的 CSV 很少是干净的。这个脚本把同一份订单数据做成一次
"从业务系统导出、被别人用 Excel 另存过" 的样子：

* 金额列变成带 ``¥`` 和千分位的文本
* 3% 的实付金额是空的
* 时间列混用 ``2025-03-04 12:30:00`` 和 ``2025/03/04 12:30``
* 城市名有首尾空格
* 退款列混用 True / 是 / Y / False / 否 / N
* 2.4% 的整行重复

用法::

    python eval/make_dirty_dataset.py

输出 ``eval/datasets/orders_dirty.csv``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_dataset  # noqa: E402

SEED = 20261020
DUPLICATE_ROWS = 120
MISSING_RATE = 0.03

REFUND_WRITINGS = ["True", "是", "Y", "False", "否", "N"]


def _money(value: float) -> str:
    return f"￥{value:,.2f}"


def build() -> pd.DataFrame:
    df = make_dataset.build()
    rng = np.random.default_rng(SEED)

    # ---- 时间：四成用斜杠格式 -------------------------------------------
    iso = df["order_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    slash = df["order_time"].dt.strftime("%Y/%m/%d %H:%M")
    use_slash = rng.random(len(df)) < 0.40
    order_time = iso.where(~use_slash, slash)

    # ---- 城市：首尾空格 --------------------------------------------------
    city = df["city"].astype(str)
    lead = rng.random(len(df)) < 0.25
    trail = (rng.random(len(df)) < 0.10) & ~lead
    city = city.where(~lead, " " + city)
    city = city.where(~trail, city + " ")

    # ---- 金额：文本 + 千分位 + 部分缺失 -----------------------------------
    amount = df["amount"].map(_money)
    discount = df["discount"].map(_money)
    pay_amount = df["pay_amount"].map(_money)
    missing = rng.random(len(df)) < MISSING_RATE
    pay_amount = pay_amount.where(~missing, "")

    # ---- 退款：多种写法 --------------------------------------------------
    refunded = df["refunded"].map({True: "True", False: "False"})
    style = rng.integers(0, 3, size=len(df))
    refunded = refunded.where(
        style == 0,
        df["refunded"].map({True: "是", False: "否"}),
    )
    refunded = refunded.where(
        style != 2,
        df["refunded"].map({True: "Y", False: "N"}),
    )

    dirty = pd.DataFrame(
        {
            "order_id": df["order_id"],
            "user_id": df["user_id"],
            "city": city,
            "category": df["category"],
            "merchant_id": df["merchant_id"],
            "order_time": order_time,
            "amount": amount,
            "discount": discount,
            "pay_amount": pay_amount,
            "is_new_user": df["is_new_user"],
            "refunded": refunded,
        }
    )

    # ---- 整行重复 --------------------------------------------------------
    dup_index = rng.choice(len(dirty), size=DUPLICATE_ROWS, replace=False)
    dirty = pd.concat([dirty, dirty.iloc[dup_index]], ignore_index=True)
    dirty = dirty.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # 让概况里的前几行一定能看到两种时间格式和带 ¥ 的金额
    dirty.loc[0, "order_time"] = iso.iloc[0]
    dirty.loc[1, "order_time"] = slash.iloc[1]
    dirty.loc[2, "order_time"] = iso.iloc[2]
    dirty.loc[3, "order_time"] = slash.iloc[3]
    return dirty


def main() -> int:
    out = HERE / "datasets" / "orders_dirty.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    dirty = build()
    dirty.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"写入 {out}")
    print(f"行数 {len(dirty)}（重复 {DUPLICATE_ROWS} 行），列数 {dirty.shape[1]}")
    print(f"实付金额缺失 {int((dirty['pay_amount'] == '').sum())} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
