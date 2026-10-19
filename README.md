# AI 数据分析 Agent

上传一份 CSV，用中文提问。模型**不猜答案**——它自己写 pandas 代码，在隔离的子进程里执行，读结果，错了就看着 traceback 改代码再试一次，最后给出可校验的数值答案。

> 这个项目的重点不是"接个大模型做个聊天框"，而是**让 agent 的正确率可以被量化**：
> 63 道带标准答案的题目、自动评分、自纠错率的对照实验。

---

## 效果

<!-- RESULTS -->

_还没有评测数据。运行 `python eval/run_eval.py` 后执行 `python eval/update_readme.py` 生成。_

<!-- /RESULTS -->

详细报告见 [`docs/results.md`](docs/results.md)，可随时用 `python eval/run_eval.py` 复现。

---

## 它是怎么工作的

```
                 用户提问 + CSV
                       │
                       ▼
        ┌──────────────────────────────┐
        │  system prompt               │
        │  ├ 数据概况（列名/类型/样例）  │  ← 由 pandas 确定性生成
        │  ├ 输出契约（代码 or 答案）    │
        │  └ 运行环境说明               │
        └──────────────┬───────────────┘
                       ▼
              ┌─────────────────┐
              │   DeepSeek API  │◄──────────────┐
              └────────┬────────┘               │
                       │ reply                  │
                       ▼                        │
              ┌─────────────────┐               │
              │  parser         │               │
              │  代码块？答案？  │               │
              └────┬───────┬────┘               │
          有代码   │       │  有 FINAL_ANSWER   │
                   ▼       ▼                    │
      ┌────────────────┐   └──────────► 输出答案 │
      │  沙箱子进程     │                        │
      │  执行 / 超时    │                        │
      │  捕获输出与图表 │                        │
      └───────┬────────┘                        │
              │ 观察结果（含 traceback）          │
              └─────────────────────────────────┘
```

核心就是 `app/agent.py` 里那个循环：**模型说 → 代码跑 → 结果回灌 → 再说**。
没有 JSON function-calling，没有工具注册表——因为数据分析的动作空间是开放的，
用代码表达比用一堆工具 schema 表达更自然，也更容易复用中间变量。

### 为什么是"代码"而不是"工具调用"

| | 代码块（本项目） | JSON function calling |
|---|---|---|
| 表达能力 | 任意 pandas 操作 | 受限于预定义工具 |
| 多步组合 | 变量天然串联 | 每步都要序列化中间结果 |
| 出错信息 | 完整 traceback，模型能改 | 错误码 + 消息，信息量少 |
| 调试 | 直接看代码就知道在干嘛 | 要还原参数 |
| 安全 | 需要沙箱 | 也需要，但攻击面不同 |

---

## 快速开始

```bash
# 1. 准备环境（国内建议加清华源）
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 配置密钥
copy .env.example .env            # Windows
# cp .env.example .env            # macOS / Linux
# 然后把 DEEPSEEK_API_KEY 填进 .env

# 3. 命令行试用
python -m app.cli ask eval/datasets/orders.csv "哪个城市的总销售额最高？"

# 4. 或者启动网页
python -m app.cli serve
# 打开 http://127.0.0.1:8000
```

`.env` 已被 `.gitignore` 忽略；密钥不会进入仓库，也不会被传给沙箱子进程。

### 跑评测

```bash
python eval/make_dataset.py      # 生成 5000 行外卖订单（固定种子）
python eval/build_questions.py   # 生成 63 道题及标准答案
python eval/run_eval.py          # 完整 Agent
python eval/run_eval.py --baseline direct       # 对照：直接回答
python eval/run_eval.py --baseline single_shot  # 对照：单次执行不重试
```

---

## 评测怎么设计的

**数据**：`make_dataset.py` 用固定随机种子生成 5000 条外卖订单（城市 / 品类 / 金额 / 优惠 / 时间 / 新老用户）。
任何人 clone 下来跑，拿到的都是同一份数据。

**题目**：63 道，覆盖单表聚合、分组 Top-N、时间序列、条件筛选、交叉分组和多步计算。
标准答案由 `build_questions.py` 里的 pandas 代码**算出来**，不是手敲的——手敲一定会错，
而且改了数据集无法自动同步。

题型与校验方式：

| answer_type | 例子 | 校验 |
|---|---|---|
| `number` | 总销售额 | 数值容差（金额按 0.1%，计数要求精确） |
| `ratio` | 退款率 | 百分数，±0.15 个百分点；也接受 `0.016` 这种小数写法 |
| `category` | 销售额最高的城市 | 归一化后相等，允许"最高的城市是上海"这类上下文 |
| `list` | 销售额前 3 的品类 | 集合比对，顺序无关 |
| `date` / `month` | 销售额最高的一天 | 归一化到 `YYYY-MM-DD` / `YYYY-MM` |

**两个对照基线**（没有基线的准确率说明不了任何事）：

- `direct`：只调一次模型，不给执行能力 → 测"模型能不能靠记忆蒙对"
- `single_shot`：一次写码 + 一次执行 + 一次转述，失败不重试 → 隔离"自纠错"的贡献

**指标**：

- **最终准确率**（附 Wilson 95% 置信区间——63 题的区间宽度大约 ±12 个百分点，这是小样本的客观限制）
- **一次通过率**：零执行报错且答对
- **报错后修复率**：出现过执行报错的题里，最终答对的比例
- 平均步数、中位/P95 延迟、LLM 与执行的耗时拆分、平均 token
- 结果分布：`correct` / `max_steps` / `stuck` / `timeout` / `llm_error` …

**留着holdout 集**：63 题里 16 题标成 `holdout`，写 prompt 和调试时不去看它，
用来检查是否对 dev 集过拟合。

---

## 几个刻意的设计

**每个问题一个新沙箱，步骤之间保留状态。**
这是 CodeAgent 的前提——第二步要能用第一步算出的变量。但问题之间必须隔离，
否则第二题会继承第一题的变量，评测就失去意义。

**沙箱不是安全边界。**
它做三件事：子进程 + 硬超时 + 杀整棵进程树（防死循环）、环境变量白名单（密钥不进去）、
socket 替换成抛异常（防误联网）。这能挡住"模型写出事故"，挡不住蓄意逃逸。
真要处理不可信的上传文件，得上容器（`--network none`、非 root、只读根文件系统）。

**答案必须有机器可校验的终止标记。**
`FINAL_ANSWER: <答案>` 是整个系统的契约。没有它，"答错了"和"没答"就无法区分，
评分和 UI 都只能靠猜。

**重复代码三次就判死。**
同样一段代码再跑一遍结果不会变。检测到连续重复时先提示换思路，第三次直接停，
把"卡死"和"步数耗尽"区分开——这两种失败对应的改法完全不同。

**最后一步强制直接回答。**
步数将尽时注入"不要再写代码，直接给答案"的指令，这样能区分"跑完了没答出来"
和"根本想不出来"。

---

## 已知限制

- **不是安全沙箱**。见上。公开部署前必须换成容器后端。
- **单表分析**。目前只加载一份 CSV；多表 join 需要扩展数据注册表。
- **63 道题的置信区间不窄**。±12 个百分点左右，别把小数点后的差异当真。
- **标准答案来自我写的 pandas 代码**。如果参考实现有错，评测也会跟着错——
  好在参考实现很短，可以逐条人工复核。
- **元数据放在 prompt 里**。列很多（>100）的大表会导致 prompt 过长，需要改成两阶段检索。
- **依赖模型的指令遵循能力**。模型如果坚持不写 `FINAL_ANSWER`，会被记为 `no_answer`
  （系统给了一次修复机会）。

---

## 目录结构

```
app/
  agent.py      ★ 主循环：调用模型、抽代码、执行、回灌观察
  sandbox.py    ★ 父进程侧：子进程管理、超时、杀进程树、环境隔离
  worker.py     ★ 子进程侧：长期存活的解释器，执行代码、捕获输出与图表
  parser.py       从回复中抽代码块和 FINAL_ANSWER
  prompts.py      所有提示词
  llm.py          DeepSeek 客户端（OpenAI 兼容）
  profile.py      数据表概况（确定性生成，不进模型）
  schema.py       AgentStep / AgentResult 数据结构
  charts.py       图表产物管理与路径校验
  cli.py          命令行入口
server/
  main.py         FastAPI：上传、提问、取图
  static/index.html  单页界面
eval/
  make_dataset.py     固定种子生成数据
  build_questions.py  题集 + 标准答案
  run_eval.py         评测与报告
  scoring.py          答案归一化与比对
  baselines.py        两条对照基线
tests/              64 个测试，含端到端（不打真实接口）
docs/               架构与评测说明
```

---

## 致谢

这个项目没有 fork 任何仓库，agent 循环、沙箱协议、评测集都是自己写的。
设计上参考了下面几个开源项目的公开思路，只借鉴概念，没有复制代码：

| 项目 | 借鉴了什么 | License |
|---|---|---|
| [smolagents](https://github.com/huggingface/smolagents) | CodeAgent 的"用代码当动作"范式 | Apache-2.0 |
| [PandasAI](https://github.com/sinaptik-ai/pandas-ai) | 自然语言 → DataFrame 操作的交互形态 | MIT |
| [Open Interpreter](https://github.com/OpenInterpreter/open-interpreter) | 本地代码执行的沙箱与轨迹展示 | AGPL-3.0（仅概念参考） |

## License

MIT © 2026 代子贤
