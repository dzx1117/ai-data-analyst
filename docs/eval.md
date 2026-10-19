# 评测设计

## 为什么要做评测

"能跑通一个 demo"和"知道它有多准"是两回事。
不做评测的话，你无法回答面试官那句最简单的问题：**"正确率多少？"**

这个评测想回答三件事：

1. 完整 Agent 的最终准确率是多少？
2. 其中多少来自"代码执行"，多少来自"自纠错"？
3. 失败的时候，是哪种失败？

## 数据

`eval/make_dataset.py`，`numpy.random.default_rng(20261019)`：

| 列 | 说明 |
|---|---|
| `order_id` | 订单号 |
| `user_id` | 用户（2200 个，下单频次服从重尾分布） |
| `city` | 8 个城市，权重不均 |
| `category` | 6 个品类 |
| `merchant_id` | 140 个商家 |
| `order_time` | 2025 全年，按三餐高峰分布 |
| `amount` / `discount` / `pay_amount` | 原价 / 优惠 / 实付 |
| `is_new_user` | 用户级属性 |
| `refunded` | 约 2.5%，金额越高越容易退 |

固定种子的意义：任何人 clone 后跑出来的数字可以直接对比。
数据只有 5000 行 × 11 列，生成一次不到一秒。

## 题目

63 道，结构见 `build_questions.py`。

| 类别 | 覆盖内容 | 题数 |
|---|---|---|
| 单表聚合 | 求和、均值、最大、计数 | 5 |
| 分组 Top-N | 按城市/品类/商家取第一、前三 | 7 |
| 均值极值 | 客单价最高/最低的城市 | 3 |
| 时间序列 | 最多的月份、最高的一天、周末 vs 工作日 | 3 |
| 条件筛选与比例 | 退款率、新用户占比、金额阈值 | 6 |
| 多步计算 | 复购率（先按用户聚合，再按城市算比例） | 1 |
| 参数化变体 | 具体城市/月份/品类的聚合与交叉分组 | 38 |

`split` 字段把题目分成 `dev`（47 题）和 `holdout`（16 题）。
写 prompt、调参时只看 dev；holdout 用来检查是否过拟合。

### 标准答案从哪来

由 pandas 代码算出来，写进 `questions.jsonl`：

```python
add("q010", "dev", "按实付金额统计，总销售额最高的城市是哪个？",
    "category", str(city_revenue.index[0]))
```

不手敲数字，因为手敲一定会错，而且改了数据集之后无法自动同步。

## 脏数据题集

干净数据上模型几乎一次就能写对，测不出"自纠错"的价值。所以又派生了一份
`orders_dirty.csv`（`make_dirty_dataset.py`，同一份数据、同一个种子）：

| 脏法 | 比例 | 会引发什么 |
|---|---|---|
| 金额变成 `￥1,234.50` 文本 | 全部金额列 | 直接加减/求均值会抛 `TypeError` |
| 实付金额空单元格 | 3% | 需要 `errors="coerce"`，否则转换报错 |
| 时间混用 `2025-03-04 12:30:00` 与 `2025/03/04 12:30` | 40% | `pd.to_datetime` 默认推断会抛 `ValueError` |
| 城市名首尾空格 | 35% | groupby 会把同一城市拆成两组（静默出错） |
| 退款列 `True/是/Y/False/否/N` | 全部 | 直接比较 True 会少算（静默出错） |
| 整行重复 | 2.4% | 所有计数和求和偏大（静默出错） |

17 道题（dev 12 / holdout 5），覆盖去重计数、金额聚合、比例、时间序列、
交叉分组和缺失值计数。**题目只写业务口径**（"按 order_id 去重""缺失不要推算"），
不提示 ￥、混合日期、空格这些技术细节——模型要么从数据概况里发现，
要么从第一次执行的 traceback 里学到。这正是 Agent 循环要解决的问题。

清洗口径固定在 `build_dirty_questions.py` 的 `clean()` 里，标准答案由它算出：

```python
data = df.drop_duplicates(subset=["order_id"], keep="first")
for col in ("amount", "discount", "pay_amount"):
    text = data[col].astype("string")
    for symbol in ("￥", "¥", ","):
        text = text.str.replace(symbol, "", regex=False)
    data[col] = pd.to_numeric(text, errors="coerce")
data["city"] = data["city"].astype("string").str.strip()
data["order_time"] = pd.to_datetime(data["order_time"], format="mixed")
data["refunded"] = data["refunded"].map(lambda v: v in _REFUND_TRUE).astype(bool)
```

### 并列怎么办

生成题集时用临时脚本检查过所有 Top-N 的边界：只有"订单数最多的 3 个商家"这一处
有并列（三个商家都是 49 单），但恰好并列的就是前三名，第四名是 48 单，
所以答案集合仍然唯一。校验时列表按**集合**比对，不关心顺序。

## 评分规则

| answer_type | 规则 | 容差 |
|---|---|---|
| `number` | 取字符串里第一个数字；允许"约 1234.5 元" | 金额 0.1%（≥0.05），计数精确 |
| `ratio` | 百分数；若标准答案 >1 而回答 ≤1，自动 ×100 | ±0.15 个百分点 |
| `category` | 归一化（去空格标点、小写）后相等，或标准答案是回答的子串 | 精确 |
| `list` | 集合比对，分片数不超过期望项 +1 | 精确 |
| `date` / `month` | 归一化为 `YYYY-MM-DD` / `YYYY-MM` | 精确 |
| `bool` | 识别 是/否、true/false | — |

回答里出现"无法回答"一律判错——题集里的题目按设计都能答出来。

## 两条基线

| 基线 | 做法 | 想说明什么 |
|---|---|---|
| `direct` | 一次 LLM 调用，只给数据概况，不给执行能力 | 模型凭记忆能蒙对多少 |
| `single_shot` | 一次写码 + 一次执行 + 一次转述，失败不重试 | 代码执行的贡献 |

`完整 Agent − single_shot` ≈ **自纠错的贡献**。
`single_shot − direct` ≈ **代码执行的贡献**。

## 指标

- **最终准确率**，附 Wilson 95% 置信区间
- **一次通过率**：零执行报错且答对
- **报错后修复率**：有执行报错的题中最终答对的比例
- **平均步数 / 平均执行报错次数**
- **延迟**：均值、中位、P95；并拆成 LLM 时间与执行时间
- **token 消耗**
- **结果分布**：按 `ErrorKind` 互斥统计

### 关于置信区间与多次运行

63 题在 80% 准确率附近的 95% 置信区间约为 ±10 个百分点。
这意味着**两次跑出来的 1~2 个百分点差异是噪声**，不要过度解读。
想收窄到 ±5 个百分点，需要大约 250 题。

17 题的脏数据子集更不稳定：实测同一配置三次运行分别出现过
76.5% / 52.9% / 64.7%。所以 `update_readme.py` 不报"最好的一次"，
而是把同一配置的多次运行**按每次作答合并**：

```
合并准确率 = 各次答对题数之和 / 各次作答次数之和
```

置信区间也按合并后的样本量计算。每次运行的明细仍然列在
`docs/results.md` 里，方便看出波动。

## 复现

```bash
python eval/make_dataset.py
python eval/build_questions.py
python eval/run_eval.py --concurrency 4
python eval/run_eval.py --baseline single_shot --concurrency 4
python eval/run_eval.py --baseline direct --concurrency 4

python eval/make_dirty_dataset.py
python eval/build_dirty_questions.py
python eval/run_eval.py --tag dirty --concurrency 4 \
  --dataset eval/datasets/orders_dirty.csv \
  --questions eval/questions_dirty.jsonl
# 再用 --baseline single_shot / direct 各跑一遍

python eval/update_readme.py
```

结果写到 `eval/results/report_<方案>[_<标签>]_<时间戳>.{json,md}`，
`json` 里保留了每一题的答案、期望值、步数、耗时和终止原因，方便逐题复盘。
`update_readme.py` 会合并同一配置的多次运行，更新 README 和 `docs/results.md`。

## 加一道题

在 `eval/build_questions.py` 的 `build()` 里加一行：

```python
add("q900", "dev", "问题文本", "number",
    round(float(某个计算结果), 2), money_tol(某个计算结果))
```

然后重跑 `build_questions.py`。标准答案会自动重算。
