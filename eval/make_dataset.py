"""生成评测用的外卖订单数据（固定种子，任何人跑都得到同一份）。

用法::

    python eval/make_dataset.py

输出 ``eval/datasets/orders.csv``，约 5000 行。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261019
ROWS = 5000

CITIES = ["上海", "北京", "杭州", "南京", "合肥", "苏州", "武汉", "成都"]
CITY_WEIGHTS = [0.22, 0.20, 0.15, 0.10, 0.09, 0.09, 0.08, 0.07]

CATEGORIES = ["中式快餐", "奶茶饮品", "西式简餐", "火锅烧烤", "甜点烘焙", "水果生鲜"]
CATEGORY_WEIGHTS = [0.28, 0.24, 0.16, 0.12, 0.11, 0.09]
# 各品类的典型客单价，用来生成金额
CATEGORY_BASE = {
    "中式快餐": 30.0,
    "奶茶饮品": 17.0,
    "西式简餐": 45.0,
    "火锅烧烤": 86.0,
    "甜点烘焙": 27.0,
    "水果生鲜": 52.0,
}

N_USERS = 2200
N_MERCHANTS = 140


def _hour_weights() -> np.ndarray:
    """模拟三餐高峰。"""
    weights = np.full(24, 0.6)
    weights[11:14] = 6.0   # 午饭
    weights[17:21] = 7.0   # 晚饭
    weights[21:23] = 2.5   # 夜宵
    return weights / weights.sum()


def build(rows: int = ROWS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ---- 用户维度 ------------------------------------------------------
    user_ids = np.array([f"U{i:05d}" for i in range(1, N_USERS + 1)])
    user_city = rng.choice(CITIES, size=N_USERS, p=CITY_WEIGHTS)
    # 约 55% 的用户是这段时间里的新用户
    user_is_new = rng.random(N_USERS) < 0.55

    # 下单频次服从重尾分布：少数人点很多次
    popularity = rng.pareto(1.25, size=N_USERS) + 1.0
    popularity = popularity / popularity.sum()
    picked = rng.choice(N_USERS, size=rows, p=popularity)

    # ---- 订单维度 ------------------------------------------------------
    categories = rng.choice(CATEGORIES, size=rows, p=CATEGORY_WEIGHTS)
    base = np.array([CATEGORY_BASE[c] for c in categories])
    amounts = np.round(np.clip(base * rng.lognormal(0.0, 0.38, size=rows), 6, 320), 2)

    # 45% 的订单没有优惠；其余按金额的 5%~35% 打折
    has_discount = rng.random(rows) > 0.45
    discount_rate = rng.uniform(0.05, 0.35, size=rows)
    discounts = np.where(has_discount, np.round(amounts * discount_rate, 2), 0.0)
    pay_amounts = np.round(np.maximum(amounts - discounts, 0.0), 2)

    # 时间：2025 全年，按三餐高峰分布
    day_offsets = rng.integers(0, 365, size=rows)
    order_time = (
        pd.Timestamp("2025-01-01")
        + pd.to_timedelta(day_offsets, unit="D")
        + pd.to_timedelta(rng.choice(24, size=rows, p=_hour_weights()), unit="h")
        + pd.to_timedelta(rng.integers(0, 60, size=rows), unit="m")
    )

    merchants = np.array([f"M{i:03d}" for i in range(1, N_MERCHANTS + 1)])
    merchant_ids = rng.choice(merchants, size=rows)

    # 退款约 2.5%，金额越高越容易退
    refund_prob = np.clip(0.012 + pay_amounts / 9000.0, 0.0, 0.08)
    refunded = rng.random(rows) < refund_prob

    return pd.DataFrame(
        {
            "order_id": [f"O{i:06d}" for i in range(1, rows + 1)],
            "user_id": user_ids[picked],
            "city": user_city[picked],
            "category": categories,
            "merchant_id": merchant_ids,
            "order_time": order_time,
            "amount": amounts,
            "discount": discounts,
            "pay_amount": pay_amounts,
            "is_new_user": user_is_new[picked],
            "refunded": refunded,
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="生成固定种子的外卖订单数据")
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "datasets" / "orders.csv",
    )
    args = parser.parse_args()

    df = build(args.rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")

    print(f"写入 {args.out}")
    print(f"行数 {len(df)}，列数 {df.shape[1]}，时间 {df['order_time'].min()} ~ {df['order_time'].max()}")
    print(f"实付总额 {df['pay_amount'].sum():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
