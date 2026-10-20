"""图片理解：表格还原、视觉调用与 Agent 路由。"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agent import DataAnalystAgent
from app.config import load_settings
from app.schema import ErrorKind
from app.vision import (
    VisionClient,
    VisionError,
    first_line,
    table_from_reply,
)

CSV = "city,pay_amount\n上海,10\n北京,20\n上海,30\n"
CODE = "```python\nprint(df['pay_amount'].sum())\n```"
FINAL = "FINAL_ANSWER: 60"


# ---------------------------------------------------------------------------
# 回复解析
# ---------------------------------------------------------------------------
def test_parses_plain_csv():
    frame = table_from_reply(CSV)
    assert frame is not None
    assert list(frame.columns) == ["city", "pay_amount"]
    assert len(frame) == 3


def test_parses_fenced_csv():
    frame = table_from_reply("```csv\n" + CSV + "```")
    assert frame is not None
    assert list(frame.columns) == ["city", "pay_amount"]


def test_parses_csv_with_literal_backslash_n():
    # 视觉模型有时把换行输出成两个字符 "\n"
    frame = table_from_reply("city,sales\\nShanghai,100\\nBeijing,200")
    assert frame is not None
    assert list(frame.columns) == ["city", "sales"]
    assert len(frame) == 2


def test_parses_csv_with_preamble():
    frame = table_from_reply("以下是表格：\n" + CSV)
    assert frame is not None
    assert len(frame) == 3


def test_not_a_table_returns_none():
    assert table_from_reply("NOT_A_TABLE") is None
    assert table_from_reply("```\nnot_a_table\n```") is None


def test_garbage_returns_none():
    assert table_from_reply("这是一张风景照，没有表格。") is None
    assert table_from_reply("") is None


# ---------------------------------------------------------------------------
# 视觉客户端
# ---------------------------------------------------------------------------
class _FakeCompletions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        message = SimpleNamespace(content="城市,销售额\n上海,10\n")
        usage = SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def _vision_settings():
    return replace(
        load_settings(),
        vision_api_key="test-key-" + "x" * 30,
        vision_model="glm-test",
    )


def test_client_sends_base64_data_uri(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)

    completions = _FakeCompletions()
    client = VisionClient(
        _vision_settings(),
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
    )
    text, usage = client.ask("看图", image)

    assert "上海" in text
    assert usage == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}

    kwargs = completions.kwargs
    assert kwargs["model"] == "glm-test"
    content = kwargs["messages"][0]["content"]
    image_part = next(p for p in content if p["type"] == "image_url")
    assert image_part["image_url"]["url"].startswith("data:image/png;base64,")


def test_client_strips_thinking_model_markers(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)

    class Completions:
        def create(self, **kwargs):
            message = SimpleNamespace(content="<|begin_of_box|>上海<|end_of_box|>")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    client = VisionClient(
        _vision_settings(),
        client=SimpleNamespace(chat=SimpleNamespace(completions=Completions())),
    )
    text, _usage = client.ask("看图", image)
    assert text == "上海"


def test_client_extracts_answer_from_thinking_output(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)

    class Completions:
        def create(self, **kwargs):
            message = SimpleNamespace(
                content="<think>先看看标题……</think><answer>智慧医院登录界面</answer>"
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    client = VisionClient(
        _vision_settings(),
        client=SimpleNamespace(chat=SimpleNamespace(completions=Completions())),
    )
    text, _usage = client.ask("看图", image)
    assert text == "智慧医院登录界面"


def test_first_line_ignores_later_self_doubt():
    text = "智慧医院登录界面\n（但可能需要更具体……）\n最终答案是：智慧医院登录界面"
    assert first_line(text) == "智慧医院登录界面"


def test_client_falls_back_when_the_first_model_is_busy(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)

    class Completions:
        def __init__(self):
            self.models = []

        def create(self, **kwargs):
            self.models.append(kwargs["model"])
            if len(self.models) == 1:
                raise RuntimeError("Error code: 429 - 该模型当前访问量过大")
            message = SimpleNamespace(content="回退成功")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    completions = Completions()
    settings = replace(
        _vision_settings(),
        vision_model="primary",
        vision_fallback_models=("backup",),
    )
    client = VisionClient(
        settings,
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
    )
    text, _usage = client.ask("看图", image)
    assert text == "回退成功"
    assert completions.models == ["primary", "backup"]


def test_client_requires_a_key(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    settings = replace(load_settings(), vision_api_key="")
    with pytest.raises(VisionError):
        VisionClient(settings)


def test_client_rejects_oversized_image(tmp_path):
    image = tmp_path / "big.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * (5 * 1024 * 1024))
    client = VisionClient(
        _vision_settings(),
        client=SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())),
    )
    with pytest.raises(VisionError):
        client.ask("看图", image)


# ---------------------------------------------------------------------------
# Agent 路由
# ---------------------------------------------------------------------------
class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages):
        self.seen.append([dict(m) for m in messages])
        reply = self.replies.pop(0) if self.replies else FINAL
        return reply, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


class FakeVision:
    """替代 VisionClient：按顺序返回预设回复，并记录用到的提示词。"""

    replies: list[str] = []
    prompts: list[str] = []

    def __init__(self, settings, client=None):
        pass

    def ask(self, prompt, image_path):
        FakeVision.prompts.append(prompt)
        reply = FakeVision.replies.pop(0) if FakeVision.replies else ""
        return reply, {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "shot.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    return path


@pytest.fixture
def vision_agent(monkeypatch):
    monkeypatch.setattr("app.agent.VisionClient", FakeVision)
    FakeVision.replies = []
    FakeVision.prompts = []
    settings = replace(
        load_settings(),
        vision_api_key="test-key-" + "x" * 30,
        max_steps=5,
    )
    llm = FakeLLM([CODE, FINAL])

    def make(replies):
        FakeVision.replies = list(replies)
        return DataAnalystAgent(llm=llm, settings=settings), llm

    return make


def test_table_image_runs_the_normal_agent(vision_agent, image):
    agent, llm = vision_agent([CSV])
    result = agent.ask_image("实付总额是多少？", image)

    assert result.answer == "60"
    assert result.error_kind is ErrorKind.NONE
    # 视觉识别 + 代码执行两步，token 也都记上了
    assert len(result.steps) == 2
    assert result.steps[0].result.ok
    assert result.usage["total_tokens"] == 7 + 15 * 2
    # 提取出来的表格确实被写进了运行目录
    assert Path(result.run_dir, "from_image.csv").is_file()


def test_non_table_image_is_answered_by_vision(vision_agent, image):
    agent, llm = vision_agent(["NOT_A_TABLE", "这是一张上海外滩的夜景照片。"])
    result = agent.ask_image("这张照片拍的是什么？", image)

    assert result.answer == "这是一张上海外滩的夜景照片。"
    assert result.stop_reason == "vision_answer"
    assert len(result.steps) == 0
    assert len(FakeVision.prompts) == 2
    assert "这张照片拍的是什么？" in FakeVision.prompts[1]


def test_missing_vision_key_is_reported(monkeypatch, image, tmp_path):
    settings = replace(load_settings(), vision_api_key="")
    agent = DataAnalystAgent(llm=FakeLLM([]), settings=settings)

    result = agent.ask_image("多少行？", image)

    assert result.answer is None
    assert result.error_kind is ErrorKind.VISION
    assert "VISION_API_KEY" in result.stop_reason


def test_vision_failure_does_not_crash(monkeypatch, image):
    class BrokenVision:
        def __init__(self, settings, client=None):
            pass

        def ask(self, prompt, image_path):
            raise VisionError("接口挂了")

    monkeypatch.setattr("app.agent.VisionClient", BrokenVision)
    settings = replace(load_settings(), vision_api_key="test-key-" + "x" * 30)
    agent = DataAnalystAgent(llm=FakeLLM([]), settings=settings)

    result = agent.ask_image("多少行？", image)
    assert result.error_kind is ErrorKind.VISION
    assert "接口挂了" in result.stop_reason
