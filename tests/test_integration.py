"""端到端测试：真实沙箱 + 真实数据集 + 脚本化的模型。

不打真实接口，但把"模型写代码 → 沙箱执行 → 抽答案 → 比对"整条链路跑通。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from scoring import check

import make_dataset
from app.agent import DataAnalystAgent
from app.config import load_settings


@pytest.fixture(scope="module")
def orders_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "orders.csv"
    make_dataset.build(rows=800).to_csv(path, index=False, encoding="utf-8-sig")
    return path


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages):
        reply = self.replies.pop(0) if self.replies else "FINAL_ANSWER: 不知道"
        return reply, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "llm_ms": 1}


def test_sum_question_end_to_end(orders_csv):
    import pandas as pd

    frame = pd.read_csv(orders_csv, encoding="utf-8-sig")
    expected = round(float(frame["pay_amount"].sum()), 2)

    llm = ScriptedLLM(
        [
            "```python\nprint(df['pay_amount'].sum())\n```",
            f"FINAL_ANSWER: {expected}",
        ]
    )
    agent = DataAnalystAgent(llm=llm, settings=replace(load_settings(), max_steps=4))
    result = agent.ask("所有订单的实付金额合计是多少？", orders_csv)

    assert result.answer is not None
    assert check(result.answer, expected, "number", 0.01)


def test_self_correction_end_to_end(orders_csv):
    """第一段代码写错列名，第二步根据 traceback 改对。"""
    import pandas as pd

    frame = pd.read_csv(orders_csv, encoding="utf-8-sig")
    expected = str(frame["city"].value_counts().index[0])

    llm = ScriptedLLM(
        [
            "```python\nprint(df['town'].value_counts())\n```",       # KeyError
            "```python\nprint(df['city'].value_counts())\n```",       # 改对了
            f"FINAL_ANSWER: {expected}",
        ]
    )
    agent = DataAnalystAgent(llm=llm, settings=replace(load_settings(), max_steps=4))
    result = agent.ask("订单数最多的城市是哪个？", orders_csv)

    assert result.execution_errors == 1
    assert result.answer is not None
    assert check(result.answer, expected, "category")


def test_chart_is_produced_end_to_end(orders_csv):
    llm = ScriptedLLM(
        [
            "```python\n"
            "df.groupby('city')['pay_amount'].sum().plot(kind='bar')\n"
            "plt.title('各城市销售额')\n"
            "plt.show()\n"
            "```",
            "FINAL_ANSWER: 已生成",
        ]
    )
    agent = DataAnalystAgent(llm=llm, settings=replace(load_settings(), max_steps=3))
    result = agent.ask("画一张各城市销售额的柱状图", orders_csv)

    assert len(result.charts) == 1
    assert (Path(result.run_dir) / result.charts[0]).is_file()
