# AI 数据分析 Agent

上传一份表格文件（CSV / Excel / JSON / Parquet / Feather / HTML 表格）或一张图片（截图、照片、扫描件），用中文提问。模型**不猜答案**——它自己写 pandas 代码，在隔离的子进程里执行，读结果，错了就看着 traceback 改代码再试一次，最后给出可校验的数值答案。

> 这个项目的重点不是"接个大模型做个聊天框"，而是**让 agent 的正确率可以被量化**：
> 80 道带标准答案的题目（63 道干净数据 + 17 道脏数据）、三种方案对照、可复现的报告。

---

## 效果

<!-- RESULTS -->

**干净数据**（3 次运行合并，共 189 次作答；模型 `deepseek-flash`，步数上限 8）

> make_dataset.py 生成的 5000 行订单，类型规整、无重复

| 方案 | 准确率 | 答对/作答次数 | 95% CI | 平均步数 | 中位延迟 |
|---|---|---|---|---|---|
| 完整 Agent（代码执行 + 自纠错） | **100.0%** | 189/189 | 98.0%–100.0% | 2.05 | 3.7 s |
| 基线 · 单次执行（不重试） | **99.5%** | 188/189 | 97.1%–99.9% | 1.0 | 3.4 s |
| 基线 · 直接回答（不执行代码） | **18.0%** | 34/189 | 13.2%–24.1% | 1.0 | 4.4 s |

- 分题集（合并）：dev 141/141（100.0%），holdout 48/48（100.0%）。
- 自纠错：没有出现执行报错，自纠错机制未被触发。
- 完整 Agent 相比单次执行：**+0.5 个百分点**。
- 单次执行相比直接回答（即代码执行的贡献）：**+81.5 个百分点**。

**脏数据**（3 次运行合并，共 51 次作答；模型 `deepseek-flash`，步数上限 8）

> 同一份数据导出成「Excel 另存过」的样子：金额是文本、时间混格式、城市带空格、退款有六种写法、含重复行

| 方案 | 准确率 | 答对/作答次数 | 95% CI | 平均步数 | 中位延迟 |
|---|---|---|---|---|---|
| 完整 Agent（代码执行 + 自纠错） | **94.1%** | 48/51 | 84.1%–98.0% | 2.72 | 5.8 s |
| 基线 · 单次执行（不重试） | **64.7%** | 33/51 | 51.0%–76.4% | 1.0 | 6.2 s |
| 基线 · 直接回答（不执行代码） | **25.5%** | 13/51 | 15.6%–38.9% | 1.0 | 10.0 s |

- 分题集（合并）：dev 33/36（91.7%），holdout 15/15（100.0%）。
- 自纠错：4 次作答出现过执行报错，其中 3 次最终答对（修复率 75.0%）。
- 完整 Agent 相比单次执行：**+29.4 个百分点**。
- 单次执行相比直接回答（即代码执行的贡献）：**+39.2 个百分点**。

<!-- /RESULTS -->

**一句话结论**：真正起作用的是**代码执行**——从直接回答到单次执行，干净数据上提升 **81.5 个百分点**。
而**Agent 循环本身**在干净数据上几乎没有增益（+0.5，因为单次执行已经饱和），
到脏数据上才兑现（**+29.4**）。这个对比是故意做的：不把"多跑几步"当成理所当然的收益。

详细报告见 [`docs/results.md`](docs/results.md)，可随时用 `python eval/run_eval.py` 复现。

---

## 它是怎么工作的

```
           用户提问 + 表格文件 / 图片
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

# 3. 命令行试用（换成 .xlsx / .json / .parquet 也一样）
python -m app.cli ask eval/datasets/orders.csv "哪个城市的总销售额最高？"

# 4. 或者启动网页
python -m app.cli serve
# 打开 http://127.0.0.1:8000
```

`.env` 已被 `.gitignore` 忽略；密钥不会进入仓库，也不会被传给沙箱子进程。

### 支持的文件格式

| 类型 | 扩展名 | 读取方式 |
|---|---|---|
| 分隔文本 | `.csv` `.tsv` `.txt` | 自动识别 `,` `\t` `;` `\|`，编码按 UTF-8 → UTF-8-BOM → GB18030 回退 |
| Excel | `.xlsx` `.xlsm` `.xls` | 默认第一个工作表（`load_table(path, sheet=1)` 或工作表名可指定） |
| JSON | `.json` `.jsonl` `.ndjson` | 对象数组；或 `data` / `records` / `rows` / `items` 里的数组；也兼容 JSON Lines |
| 列式 | `.parquet` `.feather` | 直接读取，保留原始类型 |
| HTML | `.html` `.htm` | 取页面里第一张 `<table>` |
| 图片 | `.png` `.jpg` `.jpeg` `.webp` `.bmp` | 先由视觉模型识别：有表格就还原成 CSV 再分析，没有表格就直接回答 |

表格读取逻辑集中在 [`app/loaders.py`](app/loaders.py)，图片处理在 [`app/vision.py`](app/vision.py)：
CLI、Web 上传和沙箱子进程共用同一份实现，所以不会出现"网页能传、命令行不能读"这种不一致。

**图片需要另一个模型。** DeepSeek 的两个模型都是纯文本的，看不了图片，所以图片走独立的
视觉接口。默认接智谱 `GLM-4.6V-Flash`（免费、OpenAI 兼容、支持 base64），在 `.env` 里填：

```bash
VISION_API_KEY=你的智谱密钥      # https://open.bigmodel.cn → API Keys
VISION_BASE_URL=https://open.bigmodel.cn/api/paas/v4
VISION_MODEL=glm-4.6v-flash
VISION_FALLBACK_MODELS=glm-4.1v-thinking-flash   # 429 时自动回退
```

图里**有表格**时，视觉模型只负责把表格转成 CSV，真正的计算仍然由 pandas 完成——
不会出现"模型看着图估一个数"。图里**没有表格**（照片、图表、文档截图）时，
才由视觉模型直接回答。

**边界**：PDF 和 Word 还不支持。它们不是表格文件，需要先做文本/版面抽取
（比如 `pdfplumber`），属于另一条流水线。

> 注意：旧型号 `glm-4v-flash` 只接受图片 URL，不支持 base64，本地文件用不了；
> 默认值因此是支持 base64 的 `glm-4.6v-flash`。

### 跑评测

```bash
python eval/make_dataset.py      # 生成 5000 行外卖订单（固定种子）
python eval/build_questions.py   # 生成 63 道题及标准答案
python eval/run_eval.py          # 完整 Agent
python eval/run_eval.py --baseline direct       # 对照：直接回答
python eval/run_eval.py --baseline single_shot  # 对照：单次执行不重试

# 脏数据（17 题）：金额是文本、时间混格式、有重复行
python eval/make_dirty_dataset.py
python eval/build_dirty_questions.py
python eval/run_eval.py --tag dirty \
  --dataset eval/datasets/orders_dirty.csv \
  --questions eval/questions_dirty.jsonl
python eval/update_readme.py     # 把结果写回 README 和 docs/results.md
```

---

## 评测怎么设计的

**数据**：`make_dataset.py` 用固定随机种子生成 5000 条外卖订单（城市 / 品类 / 金额 / 优惠 / 时间 / 新老用户）。
任何人 clone 下来跑，拿到的都是同一份数据。

**题目**：63 道，覆盖单表聚合、分组 Top-N、时间序列、条件筛选、交叉分组和多步计算。
标准答案由 `build_questions.py` 里的 pandas 代码**算出来**，不是手敲的——手敲一定会错，
而且改了数据集无法自动同步。

**脏数据（17 题）**：`make_dirty_dataset.py` 把同一份数据导出成"被 Excel 另存过"的样子：

- 金额列变成 `￥1,234.50` 这种带货币符号和千分位的**文本**
- 3% 的实付金额是空单元格
- 时间混用 `2025-03-04 12:30:00` 和 `2025/03/04 12:30`
- 25% 的城市名有首尾空格
- 退款列混用 `True / 是 / Y / False / 否 / N`
- 2.4% 的整行重复

题目只说明业务口径（"按 order_id 去重""金额缺失不要推算"），
**不提示技术细节**——模型得自己从数据概况里看出金额是文本、日期有两种格式，
或者从第一次执行的 traceback 里学到。这套题是专门用来触发
"代码报错 → 看 traceback → 改代码"这个循环的。

题型与校验方式：

| answer_type | 例子 | 校验 |
|---|---|---|
| `number` | 总销售额 | 数值容差（金额按 0.1%，计数要求精确） |
| `ratio` | 退款率 | 百分数，±0.15 个百分点；也接受 `0.016` 这种小数写法 |
| `category` | 销售额最高的城市 | 归一化后相等，允许"最高的城市是上海"这类上下文 |
| `list` | 销售额前 3 的品类 | 集合比对，顺序无关 |
| `date` / `month` | 销售额最高的一天 | 归一化到 `YYYY-MM-DD` / `YYYY-MM` |

**两条对照基线**（没有基线的准确率说明不了任何事）：

- `direct`：只调一次模型，不给执行能力 → 测"模型能不能靠记忆蒙对"
- `single_shot`：一次写码 + 一次执行 + 一次转述，失败不重试 → 隔离"自纠错"的贡献

**指标**：

- **最终准确率**（附 Wilson 95% 置信区间；同一配置跑 3 次后按"每次作答"合并，
  避免单次运行的随机波动误导结论）
- **一次通过率**：零执行报错且答对
- **报错后修复率**：出现过执行报错的作答里，最终答对的比例
- 平均步数、中位/P95 延迟、LLM 与执行的耗时拆分、平均 token
- 结果分布：`correct` / `max_steps` / `stuck` / `timeout` / `llm_error` …

**留着 holdout 集**：63 题干净数据里 16 题、17 题脏数据里 5 题标成 `holdout`，
写 prompt 和调试时不去看它，用来检查是否对 dev 集过拟合。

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

**代码执行失败的同一轮里，答案不予采信。**
模型有时会先猜一个数，再写一段会报错的代码。如果照收 `FINAL_ANSWER`，
"蒙对"就会被记成"算对"；这里会把答案丢掉、把 traceback 回灌，让它改完再说。
脏数据评测里这条规则救回过真实错误。

**重复代码三次就判死。**
同样一段代码再跑一遍结果不会变。检测到连续重复时先提示换思路，第三次直接停，
把"卡死"和"步数耗尽"区分开——这两种失败对应的改法完全不同。

**最后一步强制直接回答。**
步数将尽时注入"不要再写代码，直接给答案"的指令，这样能区分"跑完了没答出来"
和"根本想不出来"。

---

## 已知限制

- **不是安全沙箱**。见上。公开部署前必须换成容器后端。
- **单表分析**。每次只加载一份表格文件（支持 CSV / Excel / JSON / Parquet / Feather / HTML 表格）；
  多表 join 需要扩展数据注册表。
- **PDF / Word 不支持**。它们需要先做文本或版面抽取。
- **图片依赖外部视觉模型**。没配 `VISION_API_KEY` 时只能上传表格文件；
  图片识别的准确率取决于图片清晰度和视觉模型本身，表格还原结果会在运行目录里
  留下 `from_image.csv`，可以人工核对。
- **置信区间不窄**。干净数据 63 题约 ±2~4 个百分点（合并 3 次运行后），
  脏数据 17 题仍有 ±10 个百分点左右——不要把小数点后的差异当真。
- **模型输出有随机性**。同一配置的两次运行可能差 4 道题（17 题里），
  所以报告合并 3 次运行，而不是挑最好的一次。
- **标准答案来自我写的 pandas 代码**。如果参考实现有错，评测也会跟着错——
  好在参考实现很短，可以逐条人工复核。
- **脏数据的清洗口径是我定的**。比如"重复行保留第一条""退款包含 是/Y/True"，
  题目里写明了业务口径；换一套口径，标准答案会变。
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
  loaders.py      多格式读取：CSV / Excel / JSON / Parquet / Feather / HTML
  vision.py       图片理解：视觉模型转表格 / 直接回答
  profile.py      数据表概况（确定性生成，不进模型）
  schema.py       AgentStep / AgentResult 数据结构
  charts.py       图表产物管理与路径校验
  cli.py          命令行入口
server/
  main.py         FastAPI：上传、提问、取图
  static/index.html  单页界面
eval/
  make_dataset.py          固定种子生成干净数据
  build_questions.py       63 道题 + 标准答案
  make_dirty_dataset.py    派生脏数据（文本金额 / 混合日期 / 重复行）
  build_dirty_questions.py 17 道题 + 清洗口径
  run_eval.py              评测与报告（支持多数据集、多基线）
  scoring.py               答案归一化与比对
  baselines.py             两条对照基线
  update_readme.py         把报告写回 README 与 docs/results.md
tests/              106 个测试，含端到端（不打真实接口）
docs/               架构、评测设计、结果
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
