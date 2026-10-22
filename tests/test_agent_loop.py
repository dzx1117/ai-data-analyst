from dataclasses import replace

import pytest

from app.agent import DataAnalystAgent
from app.config import load_settings
from app.schema import ErrorKind

CODE = "```python\nprint(df['pay_amount'].sum())\n```"
BAD_CODE = "```python\nprint(df['nope'].sum())\n```"
FINAL = "FINAL_ANSWER: 100.0"


class FakeLLM:
    """按脚本逐条返回预设回复，用来测循环而不是测模型。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def chat(self, messages):
        self.seen.append([dict(m) for m in messages])
        reply = self.replies.pop(0) if self.replies else "FINAL_ANSWER: 没想出来"
        return reply, {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "llm_ms": 1,
        }


def make_agent(replies, max_steps=5):
    settings = replace(load_settings(), max_steps=max_steps)
    llm = FakeLLM(replies)
    return DataAnalystAgent(llm=llm, settings=settings), llm


def test_answer_after_one_execution(tiny_csv):
    agent, llm = make_agent([CODE, FINAL])
    result = agent.ask("实付总额是多少？", tiny_csv)

    assert result.answer == "100.0"
    assert result.error_kind is ErrorKind.NONE
    assert len(result.steps) == 2
    assert result.steps[0].result.ok
    assert result.execution_errors == 0
    assert "100.0" in result.steps[0].result.stdout


def test_system_prompt_contains_data_profile(tiny_csv):
    agent, llm = make_agent([FINAL])
    agent.ask("随便问问", tiny_csv)

    system = llm.seen[0][0]["content"]
    assert "pay_amount" in system
    assert "行数: 4" in system


def test_retries_after_error_and_reports_observation(tiny_csv):
    agent, llm = make_agent([BAD_CODE, CODE, FINAL])
    result = agent.ask("实付总额是多少？", tiny_csv)

    assert result.answer == "100.0"
    assert len(result.steps) == 3
    assert result.execution_errors == 1
    # 第二次调用时，traceback 必须已经回灌给模型
    feedback = llm.seen[1][-1]["content"]
    assert "KeyError" in feedback
    assert "失败" in feedback


def test_ignores_answer_given_alongside_failed_code(tiny_csv):
    # 代码报错，同一轮回复里还带了 FINAL_ANSWER —— 不能采信
    agent, llm = make_agent([BAD_CODE + "\n\n" + FINAL, CODE, FINAL])
    result = agent.ask("实付总额是多少？", tiny_csv)

    assert result.answer == "100.0"
    assert len(result.steps) == 3
    assert "不予采信" in llm.seen[1][-1]["content"]


def test_repair_turn_when_no_code_and_no_answer(tiny_csv):
    agent, llm = make_agent(["我先看看这份数据。", FINAL])
    result = agent.ask("实付总额是多少？", tiny_csv)

    assert result.answer == "100.0"
    assert result.steps[0].note == "repair"
    # 第二步收到的是修复指令
    assert "代码块" in llm.seen[1][-1]["content"]


def test_stuck_detection_stops_early(tiny_csv):
    agent, _ = make_agent([BAD_CODE] * 6, max_steps=6)
    result = agent.ask("实付总额是多少？", tiny_csv)

    assert result.answer is None
    assert result.error_kind is ErrorKind.STUCK
    # 第三次看到同一段代码就该停
    assert len(result.steps) == 3


def test_runs_out_of_steps(tiny_csv):
    agent, _ = make_agent([CODE, CODE.replace("pay_amount", "amount"), CODE.replace("pay_amount", "order_id")], max_steps=3)
    result = agent.ask("实付总额是多少？", tiny_csv)

    assert result.answer is None
    assert result.error_kind is ErrorKind.MAX_STEPS


def test_prose_fallback_when_model_never_marks_answer(tiny_csv):
    agent, _ = make_agent([CODE, "实付总额是 100 元。"])
    result = agent.ask("实付总额是多少？", tiny_csv)

    assert result.answer is not None
    assert result.stop_reason == "prose_fallback"


def test_llm_failure_is_recorded(tiny_csv):
    class BrokenLLM:
        def chat(self, messages):
            from app.llm import LLMError

            raise LLMError("network down")

    agent = DataAnalystAgent(llm=BrokenLLM(), settings=load_settings())
    result = agent.ask("任意问题", tiny_csv)

    assert result.answer is None
    assert result.error_kind is ErrorKind.LLM_ERROR


def test_chart_paths_are_collected(tiny_csv):
    code = "```python\nplt.plot([1, 2, 3])\nplt.show()\n```"
    agent, _ = make_agent([code, FINAL])
    result = agent.ask("画个图", tiny_csv)

    assert len(result.charts) == 1
    assert result.charts[0].endswith(".png")


def test_multiple_tables_are_available_by_name(tmp_path):
    orders = tmp_path / "orders.csv"
    orders.write_text("city,pay_amount\n上海,10\n北京,20\n", encoding="utf-8")
    customers = tmp_path / "customers.csv"
    customers.write_text("city,level\n上海,A\n北京,B\n", encoding="utf-8")

    code = "```python\nprint(tables['customers']['level'].tolist())\n```"
    agent, llm = make_agent([code, "FINAL_ANSWER: A、B"])
    result = agent.ask("两张表分别有哪些等级？", [orders, customers])

    assert result.answer == "A、B"
    assert result.steps[0].result.ok, result.steps[0].result.error
    system = llm.seen[0][0]["content"]
    assert "orders" in system and "customers" in system
    assert "tables" in system
