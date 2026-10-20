"""通用对话：模型路由、流式输出、历史组装与会话存储。"""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import server.main as main_module
from app.chat import (
    ChatClient,
    ChatError,
    ConversationNotFound,
    ConversationStore,
    build_messages,
    collapse_repetition,
)
from app.config import load_settings
from app.schema import AgentResult

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def _settings(**overrides):
    base = replace(
        load_settings(),
        api_key="sk-" + "x" * 30,
        model="deepseek-test",
        vision_api_key="vision-" + "x" * 30,
        vision_model="vision-test",
        vision_fallback_models=(),
    )
    return replace(base, **overrides)


class FakeCompletions:
    """模拟 OpenAI SDK 的流式响应。"""

    def __init__(self, parts=("你", "好"), error=None):
        self.parts = list(parts)
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error

        def chunks():
            for part in self.parts:
                delta = SimpleNamespace(content=part)
                yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])
            yield SimpleNamespace(choices=[])  # usage-only chunk

        return chunks()


def _client(completions):
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


# ---------------------------------------------------------------------------
# 模型路由
# ---------------------------------------------------------------------------
def test_text_chat_uses_the_text_model():
    text = FakeCompletions(["你", "好"])
    vision = FakeCompletions(["不该用我"])
    client = ChatClient(
        _settings(), text_client=_client(text), vision_client=_client(vision)
    )

    reply = "".join(
        client.stream(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "你好"},
            ]
        )
    )

    assert reply == "你好"
    assert text.calls[0]["model"] == "deepseek-test"
    assert text.calls[0]["stream"] is True
    assert vision.calls == []


def test_image_message_uses_the_vision_model():
    text = FakeCompletions(["不该用我"])
    vision = FakeCompletions(["紫发少女"])
    client = ChatClient(
        _settings(), text_client=_client(text), vision_client=_client(vision)
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "看图"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
            ],
        }
    ]
    reply = "".join(client.stream(messages))

    assert reply == "紫发少女"
    assert vision.calls[0]["model"] == "vision-test"
    assert text.calls == []


def test_stream_falls_back_when_the_first_model_is_busy():
    class Flaky:
        def __init__(self):
            self.models = []

        def create(self, **kwargs):
            self.models.append(kwargs["model"])
            if len(self.models) == 1:
                raise RuntimeError("Error code: 429 - 访问量过大")

            def chunks():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="回退成功"))]
                )

            return chunks()

    flaky = Flaky()
    settings = _settings(
        vision_model="primary", vision_fallback_models=("backup",)
    )
    client = ChatClient(settings, vision_client=_client(flaky))

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "看图"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
            ],
        }
    ]
    assert "".join(client.stream(messages)) == "回退成功"
    assert flaky.models == ["primary", "backup"]


def test_empty_stream_falls_back_to_the_next_model():
    class Flaky:
        def __init__(self):
            self.models = []

        def create(self, **kwargs):
            self.models.append(kwargs["model"])
            if len(self.models) == 1:
                return iter(())  # 第一个模型什么都没吐
            return iter(
                [
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="有内容"))]
                    )
                ]
            )

    flaky = Flaky()
    settings = _settings(vision_model="primary", vision_fallback_models=("backup",))
    client = ChatClient(settings, vision_client=_client(flaky))

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "看图"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
            ],
        }
    ]
    assert "".join(client.stream(messages)) == "有内容"
    assert flaky.models == ["primary", "backup"]


def test_missing_vision_key_is_reported_before_calling():
    client = ChatClient(_settings(vision_api_key=""))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "看图"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
            ],
        }
    ]
    with pytest.raises(ChatError) as excinfo:
        list(client.stream(messages))
    assert "VISION_API_KEY" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 历史组装
# ---------------------------------------------------------------------------
def test_build_messages_encodes_images_as_data_uri(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(PNG)

    messages = build_messages(
        [{"role": "user", "text": "这是什么？", "images": ["shot.png"]}],
        image_dir=tmp_path,
    )

    content = messages[-1]["content"]
    image_part = next(p for p in content if p["type"] == "image_url")
    assert image_part["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[0]["text"] == "这是什么？"


def test_build_messages_trims_history_to_recent_turns():
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "text": f"消息{i}"}
        for i in range(40)
    ]
    messages = build_messages(history)

    # 1 条 system + 最多 16 条历史，且第一条历史必须是 user
    assert len(messages) <= 17
    assert messages[1]["role"] == "user"


def test_build_messages_limits_images():
    history = [
        {"role": "user", "text": "图1", "images": ["a.png"]},
        {"role": "assistant", "text": "好的"},
        {"role": "user", "text": "图2", "images": ["b.png"]},
        {"role": "assistant", "text": "好的"},
        {"role": "user", "text": "图3", "images": ["c.png"]},
        {"role": "assistant", "text": "好的"},
        {"role": "user", "text": "图4", "images": ["d.png"]},
        {"role": "assistant", "text": "好的"},
        {"role": "user", "text": "图5", "images": ["e.png"]},
    ]
    messages = build_messages(history)
    total = sum(
        1
        for message in messages
        if isinstance(message["content"], list)
        for part in message["content"]
        if part["type"] == "image_url"
    )
    assert total <= 4


# ---------------------------------------------------------------------------
# 重复守卫
# ---------------------------------------------------------------------------
def test_collapse_repetition_keeps_one_copy():
    block = "".join(f"第{i}条细节：这是关于数据的回答。" for i in range(20))
    assert collapse_repetition(block * 3) == block


def test_collapse_repetition_drops_the_interjection_between_copies():
    block = "".join(f"第{i}条细节：这是关于数据的回答。" for i in range(20))
    text = block + "这样更简洁的分点。" + block * 2
    assert collapse_repetition(text) == block


def test_collapse_repetition_leaves_normal_text_alone():
    text = "正常回答第一段。\n\n第二段提到一个重复的说法：仅供参考。仅供参考。"
    assert collapse_repetition(text) == text
    assert collapse_repetition("短回答") == "短回答"


# ---------------------------------------------------------------------------
# 会话存储
# ---------------------------------------------------------------------------
def test_store_roundtrip(tmp_path):
    store = ConversationStore(tmp_path)
    cid = store.create()
    store.append(cid, {"role": "user", "text": "你好"})
    store.append(cid, {"role": "assistant", "text": "你好呀"})

    assert [m["text"] for m in store.load(cid)] == ["你好", "你好呀"]

    name = store.add_image(cid, PNG, ".png")
    assert store.image_path(cid, name).read_bytes() == PNG


def test_store_rejects_unknown_conversation(tmp_path):
    store = ConversationStore(tmp_path)
    with pytest.raises(ConversationNotFound):
        store.load("0" * 32)
    with pytest.raises(ConversationNotFound):
        store.image_path("0" * 32, "a" * 32 + ".png")


# ---------------------------------------------------------------------------
# 服务端
# ---------------------------------------------------------------------------
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main_module, "_UPLOAD_DIR", tmp_path / "datasets")
    monkeypatch.setattr(main_module, "_ASK_DIR", tmp_path / "asks")
    monkeypatch.setattr(main_module, "_CHAT_DIR", tmp_path / "chat")
    return TestClient(main_module.app)


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for frame in body.split("\n\n"):
        lines = [line for line in frame.splitlines() if line.strip()]
        if not lines:
            continue
        event = "message"
        data = []
        for line in lines:
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].strip())
        if data:
            events.append((event, json.loads("\n".join(data))))
    return events


class FakeChatClient:
    """替换真实的 ChatClient，记录它收到的消息。"""

    seen: list[list[dict]] = []

    def __init__(self, settings=None):
        pass

    def stream(self, messages):
        FakeChatClient.seen.append(messages)
        yield "你"
        yield "好"


def test_chat_streams_and_persists(client, monkeypatch):
    FakeChatClient.seen = []
    monkeypatch.setattr(main_module, "ChatClient", FakeChatClient)

    with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    events = parse_sse(body)
    kinds = [event for event, _ in events]
    assert kinds[0] == "meta"
    assert "delta" in kinds
    assert kinds[-1] == "done"
    assert "".join(d["text"] for e, d in events if e == "delta") == "你好"

    conversation_id = events[0][1]["conversation_id"]
    history = client.get(f"/api/chat/{conversation_id}").json()["messages"]
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[1]["text"] == "你好"


def test_chat_with_image_stores_it_and_routes_to_vision(client, monkeypatch):
    FakeChatClient.seen = []
    monkeypatch.setattr(main_module, "ChatClient", FakeChatClient)

    dataset_id = client.post(
        "/api/upload", files={"file": ("shot.png", PNG, "image/png")}
    ).json()["dataset_id"]

    with client.stream(
        "POST",
        "/api/chat",
        json={"message": "这是什么？", "dataset_id": dataset_id},
    ) as resp:
        body = "".join(resp.iter_text())

    events = parse_sse(body)
    assert events[0][1]["route"] == "chat"
    assert events[0][1]["image_urls"]

    messages = FakeChatClient.seen[-1]
    content = messages[-1]["content"]
    assert any(part["type"] == "image_url" for part in content)


def test_table_dataset_routes_to_the_agent(client, monkeypatch):
    questions: list[str] = []

    class FakeAgent:
        def __init__(self, *args, **kwargs):
            pass

        def ask(self, question, data_path, run_dir):
            questions.append(question)
            return AgentResult(
                question=question,
                answer="42",
                run_dir=str(run_dir),
                stop_reason="final_answer",
            )

        def ask_image(self, question, data_path, run_dir):
            raise AssertionError("表格不应该走图片分支")

    monkeypatch.setattr(main_module, "DataAnalystAgent", FakeAgent)

    csv_bytes = "city,sales\n上海,42\n".encode("utf-8")
    dataset_id = client.post(
        "/api/upload", files={"file": ("orders.csv", csv_bytes)}
    ).json()["dataset_id"]

    with client.stream(
        "POST",
        "/api/chat",
        json={"message": "上海的销售额是多少？", "dataset_id": dataset_id},
    ) as resp:
        body = "".join(resp.iter_text())

    events = parse_sse(body)
    assert events[0][1]["route"] == "analysis"
    analysis = next(data for event, data in events if event == "analysis")
    assert analysis["answer"] == "42"
    assert questions == ["上海的销售额是多少？"]


def test_analysis_includes_previous_conversation(client, monkeypatch):
    questions: list[str] = []

    class FakeAgent:
        def __init__(self, *args, **kwargs):
            pass

        def ask(self, question, data_path, run_dir):
            questions.append(question)
            return AgentResult(
                question=question, answer="42", run_dir=str(run_dir)
            )

        def ask_image(self, question, data_path, run_dir):
            raise AssertionError

    monkeypatch.setattr(main_module, "DataAnalystAgent", FakeAgent)
    monkeypatch.setattr(main_module, "ChatClient", FakeChatClient)

    csv_bytes = "city,sales\n上海,42\n".encode("utf-8")
    dataset_id = client.post(
        "/api/upload", files={"file": ("orders.csv", csv_bytes)}
    ).json()["dataset_id"]

    # 先聊一句，再基于表格提问，模型应该能看到上下文
    with client.stream(
        "POST", "/api/chat", json={"message": "记住，我只关心上海"}
    ) as resp:
        first = parse_sse("".join(resp.iter_text()))
    conversation_id = first[0][1]["conversation_id"]

    with client.stream(
        "POST",
        "/api/chat",
        json={
            "conversation_id": conversation_id,
            "message": "销售额是多少？",
            "dataset_id": dataset_id,
        },
    ) as resp:
        body = "".join(resp.iter_text())

    assert any(event == "analysis" for event, _ in parse_sse(body))
    assert "我只关心上海" in questions[-1]
    assert "销售额是多少" in questions[-1]
