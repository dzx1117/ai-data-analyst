# 评测结果

> 本页由 `python eval/update_readme.py` 从 `eval/results/` 里的报告生成，请不要手改。同一配置多次运行时按「每次作答」合并统计，下表底部列出每次运行的结果。

## 干净数据

make_dataset.py 生成的 5000 行订单，类型规整、无重复。

- 题数：questions.jsonl 里的题目，每题跑 3 次（共 189 次作答）
- 模型：`deepseek-flash`，步数上限 8
- 最近一次运行：2026-10-19 20:03:37

| 方案 | 准确率 | 答对/作答次数 | 95% CI | 平均步数 | 平均 token | 中位延迟 |
|---|---|---|---|---|---|---|
| 完整 Agent（代码执行 + 自纠错） | **100.0%** | 189/189 | 98.0%–100.0% | 2.05 | 2342.7 | 3.7 s |
| 基线 · 单次执行（不重试） | **99.5%** | 188/189 | 97.1%–99.9% | 1.0 | 2284.9 | 3.4 s |
| 基线 · 直接回答（不执行代码） | **18.0%** | 34/189 | 13.2%–24.1% | 1.0 | 1836.6 | 4.4 s |

### 每次运行的准确率

| 方案 | 各次运行 |
|---|---|
| 完整 Agent（代码执行 + 自纠错） | 100.0%（63/63）、100.0%（63/63）、100.0%（63/63） |
| 基线 · 单次执行（不重试） | 100.0%（63/63）、98.4%（62/63）、100.0%（63/63） |
| 基线 · 直接回答（不执行代码） | 17.5%（11/63）、17.5%（11/63）、19.1%（12/63） |

### 失败分布（合并）

| 类别 | 数量 |
|---|---|
| correct | 189 |

### 分题集（合并）

| 题集 | 答对/作答次数 | 准确率 |
|---|---|---|
| dev | 141/141 | 100.0% |
| holdout | 48/48 | 100.0% |

### 复现

```bash
python eval/make_dataset.py
python eval/build_questions.py
python eval/run_eval.py
python eval/run_eval.py --baseline single_shot
python eval/run_eval.py --baseline direct
```

## 脏数据

同一份数据导出成「Excel 另存过」的样子：金额是文本、时间混格式、城市带空格、退款有六种写法、含重复行。

- 题数：questions_dirty.jsonl 里的题目，每题跑 3 次（共 51 次作答）
- 模型：`deepseek-flash`，步数上限 8
- 最近一次运行：2026-10-19 20:10:19

| 方案 | 准确率 | 答对/作答次数 | 95% CI | 平均步数 | 平均 token | 中位延迟 |
|---|---|---|---|---|---|---|
| 完整 Agent（代码执行 + 自纠错） | **94.1%** | 48/51 | 84.1%–98.0% | 2.72 | 4670.8 | 5.8 s |
| 基线 · 单次执行（不重试） | **64.7%** | 33/51 | 51.0%–76.4% | 1.0 | 4423.1 | 6.2 s |
| 基线 · 直接回答（不执行代码） | **25.5%** | 13/51 | 15.6%–38.9% | 1.0 | 3294.6 | 10.0 s |

### 每次运行的准确率

| 方案 | 各次运行 |
|---|---|
| 完整 Agent（代码执行 + 自纠错） | 88.2%（15/17）、94.1%（16/17）、100.0%（17/17） |
| 基线 · 单次执行（不重试） | 76.5%（13/17）、52.9%（9/17）、64.7%（11/17） |
| 基线 · 直接回答（不执行代码） | 29.4%（5/17）、23.5%（4/17）、23.5%（4/17） |

### 失败分布（合并）

| 类别 | 数量 |
|---|---|
| correct | 48 |
| none | 3 |

### 分题集（合并）

| 题集 | 答对/作答次数 | 准确率 |
|---|---|---|
| dev | 33/36 | 91.7% |
| holdout | 15/15 | 100.0% |

### 复现

```bash
python eval/make_dirty_dataset.py
python eval/build_dirty_questions.py
python eval/run_eval.py --tag dirty \
  --dataset eval/datasets/orders_dirty.csv \
  --questions eval/questions_dirty.jsonl
python eval/run_eval.py --tag dirty --baseline single_shot \
  --dataset eval/datasets/orders_dirty.csv \
  --questions eval/questions_dirty.jsonl
python eval/run_eval.py --tag dirty --baseline direct \
  --dataset eval/datasets/orders_dirty.csv \
  --questions eval/questions_dirty.jsonl
```

## 怎么读这些数字

- **95% 置信区间是 Wilson 区间**，按合并后的作答次数计算。题少的时候区间很宽，不要把小数点后的差异当真。
- **合并多次运行**而不是只报最好的一次：模型输出有随机性，单次 17 题的运行之间可能差 4 道题。
- **direct 基线**只调一次模型、不给执行能力，测的是「能不能凭记忆蒙对」。
- **single_shot 基线**写一次代码、执行一次、转述一次，失败不重试，但允许在转述被拒绝时再问一次（不算重试执行）。
- 干净数据上三条线里代码执行带来的提升最大；脏数据上才能看到「代码报错→看 traceback→改代码」的循环真正起作用。
