"""所有喂给模型的文本都集中在这里，方便单独调整和对比。

设计要点：
* 明确"一步只做一件事"——要么给代码，要么给答案。
* 明确解释器是长期存活的，模型才敢分步计算。
* 明确 ``FINAL_ANSWER:`` 终止标记，答案才能被程序化抽取和评分。
"""

from __future__ import annotations

FINAL_MARK = "FINAL_ANSWER"

SYSTEM_PROMPT = """你是「数据分析 Agent」。你不直接猜答案，而是通过编写 Python 代码来得到答案。

## 运行环境
- 变量 `df` 已经加载好，是本次分析的第一张表（pandas DataFrame）。
- 变量 `tables` 是字典 `{{表名: DataFrame}}`，装着本次所有表；只有一张表时，
  `tables` 里也只有它，`df` 和 `tables[表名]` 是同一份数据。
- 需要跨表分析时用 `tables["表名"]` 取表，再用 `merge` / `join` / `concat` 关联。
- 同一个问题内解释器是**长期存活**的：你上一步创建的变量，在当前步仍然可用。
- 已预导入：`pd`（pandas）、`np`（numpy）、`plt`（matplotlib.pyplot）。
- 代码运行在一个独立的工作目录里，可以往那里保存图片。
- 不能联网，不能访问工作目录以外的文件。
- 画图用 `plt.show()` 或直接让图表对象保持打开即可，系统会自动保存图片。

## 输出格式（严格遵守）
每一轮只做一件事，二选一：

**A. 还需要计算或画图** —— 只输出一个 `python` 代码块，代码块外不要写任何文字：
```python
# 你的代码
print(...)
```
代码块的最后一行如果是表达式，它的值会被自动显示。请用 `print()` 输出你需要看到的内容。

**B. 已经有答案** —— 只输出下面这一行，不要写代码：
FINAL_ANSWER: <答案>

## 答案写法
- 数字只写数字：`1234.56`。不要千分位、不要货币符号、不要单位。
- 比例/百分比写成百分数：`32.5%`。
- 类别直接写名称：`奶茶饮品`。
- 列表用顿号或英文逗号分隔：`上海、北京、杭州`。
- 日期写成 `2025-03-15`，月份写成 `2025-03`。
- 答案必须来自你实际执行过的代码，禁止凭常识编造。
- 如果这份数据无法回答该问题，输出：`FINAL_ANSWER: 无法回答：<原因>`

## 出错时
如果某一步执行失败，仔细读 traceback，下一步修正代码。不要重复提交同一段代码。

## 数据概况
{profile}
"""


REPAIR_PROMPT = (
    "你的上一条回复里既没有 python 代码块，也没有以 "
    f"`{FINAL_MARK}:` 开头的答案行。请严格二选一：\n"
    "1) 只输出一个 ```python 代码块；\n"
    f"2) 只输出一行 `{FINAL_MARK}: <答案>`。\n"
    "不要输出任何其他文字。"
)


FINAL_ONLY_PROMPT = (
    "步数即将用完。不要再写代码了，直接根据已经得到的信息给出一行答案：\n"
    f"`{FINAL_MARK}: <答案>`"
)


STUCK_PROMPT = (
    "你连续提交了相同的代码，结果不会改变。换一个思路："
    "先 print 出中间结果定位问题，或者换一种计算方法。"
)


IMAGE_TABLE_PROMPT = """判断这张图片里有没有表格。

如果有表格（可以是截图、照片或扫描件），把它转成 CSV：
- 第一行是表头；列名照抄图片里的文字。
- 用英文逗号分隔；字段内部的逗号用英文双引号包起来。
- 合并单元格要拆开，被合并的行或列把值重复填满。
- 数字只保留数字和小数点，不要千分位、货币符号或单位；百分比保留 % 号。
- 空单元格留空。
- 只输出 CSV 本身，不要代码块、不要解释、不要任何多余文字。

如果没有表格，只输出这一行：
NOT_A_TABLE"""


def image_answer_prompt(question: str) -> str:
    return (
        "根据这张图片回答下面的问题。\n"
        "只输出答案本身，不要解释，不要 Markdown，不要换行。\n"
        f"问题：{question}"
    )


def observation(
    ok: bool,
    stdout: str,
    result_repr: str,
    error: str | None,
    error_type: str | None,
    variables: dict[str, str],
    charts: list[str],
    duration_ms: int,
) -> str:
    """把一次执行结果整理成模型能读的观察文本。"""
    lines = ["<执行结果>"]
    lines.append(f"状态: {'成功' if ok else '失败'}")
    if error_type:
        lines.append(f"错误类型: {error_type}")
    lines.append(f"耗时: {duration_ms} ms")

    if variables:
        shown = ", ".join(f"{k}={v}" for k, v in list(variables.items())[:20])
        lines.append(f"当前变量: {shown}")

    if stdout.strip():
        lines.append("stdout:")
        lines.append(stdout.rstrip())
    if result_repr.strip():
        lines.append("最后一个表达式的值:")
        lines.append(result_repr.rstrip())
    if error:
        lines.append("traceback:")
        lines.append(error.rstrip())
    if charts:
        lines.append(f"已生成图表: {', '.join(charts)}")
    if ok and not stdout.strip() and not result_repr.strip() and not charts:
        lines.append("（这段代码没有任何输出。如果它本该产生结果，请加上 print()。）")

    lines.append("</执行结果>")
    return "\n".join(lines)


def timeout_observation(timeout: int) -> str:
    return (
        "<执行结果>\n"
        f"状态: 失败，执行超时（超过 {timeout} 秒），进程已被强制结束。\n"
        "解释器已重启，之前定义的变量全部丢失，`df` 已重新加载。\n"
        "请换一种更高效的写法，避免在整张表上做逐行循环。\n"
        "</执行结果>"
    )
