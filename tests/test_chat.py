"""通用对话：模型路由、流式输出、历史组装与会话存储。"""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import server.main as main_module
from app.chat import (
    MAX_HISTORY_IMAGES,
    ChatClient,
    ChatError,
    ConversationNotFound,
    ConversationStore,
    build_messages,
    collapse_repetition,
)
from app.config import load_settings
from app.memory import (
    MAX_MEMORY_CHARS,
    MemoryStore,
    explicit_memory,
    extract_memories,
)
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


def test_build_messages_labels_video_frames(tmp_path):
    frames = []
    for index in range(3):
        image = tmp_path / f"f{index}.png"
        image.write_bytes(PNG)
        frames.append(image.name)

    messages = build_messages(
        [
            {
                "role": "user",
                "text": "视频里有什么？",
                "images": frames,
                "dataset": {"filename": "clip.mp4", "kind": "video"},
            }
        ],
        image_dir=tmp_path,
    )

    content = messages[-1]["content"]
    assert sum(1 for part in content if part["type"] == "image_url") == 3
    assert "视频" in content[-1]["text"]
    assert "3 帧" in content[-1]["text"]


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
    assert total <= MAX_HISTORY_IMAGES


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


def test_store_appends_are_serialized_under_concurrency(tmp_path):
    # 并发写同一份 messages.json 时，读改写必须串行，否则会丢消息
    store = ConversationStore(tmp_path)
    cid = store.create()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: store.append(cid, {"role": "user", "text": f"m{i}"}), range(50)))

    texts = [message["text"] for message in store.load(cid)]
    assert len(texts) == 50
    assert set(texts) == {f"m{i}" for i in range(50)}


# ---------------------------------------------------------------------------
# 长期记忆
# ---------------------------------------------------------------------------
def test_extract_memories_removes_the_lines_from_the_reply():
    text = "好的，我记下了。\n\nREMEMBER: 用户是信息管理专业的学生\nREMEMBER：在做医疗系统项目"
    cleaned, facts = extract_memories(text)
    assert cleaned == "好的，我记下了。"
    assert facts == ["用户是信息管理专业的学生", "在做医疗系统项目"]


def test_explicit_memory_only_matches_a_leading_instruction():
    assert explicit_memory("记住：我只关心上海") == "我只关心上海"
    assert explicit_memory("请记住，我在准备实习") == "我在准备实习"
    assert explicit_memory("我记住了这个表格") is None
    assert explicit_memory("记住") is None


def test_memory_store_dedupes_and_deletes(tmp_path):
    store = MemoryStore(tmp_path / "memory.json")
    first = store.add("  用户是  信息管理专业的学生 ")
    assert first["text"] == "用户是 信息管理专业的学生"
    assert store.add("用户是 信息管理专业的学生") is None

    assert [item["text"] for item in store.load()] == ["用户是 信息管理专业的学生"]
    assert store.delete(first["id"]) is True
    assert store.delete(first["id"]) is False
    assert store.load() == []


def test_memory_adds_are_serialized_under_concurrency(tmp_path):
    store = MemoryStore(tmp_path / "memory.json")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: store.add(f"并发事实 {i}"), range(40)))
    assert len(store.load()) == 40


def test_memory_store_refuses_secrets_and_oversized_facts(tmp_path):
    store = MemoryStore(tmp_path / "memory.json")
    assert store.add("我的 API key 是 sk-123") is None
    assert store.add("密码是 123456") is None
    assert store.add("很" * (MAX_MEMORY_CHARS + 1)) is None


def test_memory_render_is_injected_as_a_prompt_block(tmp_path):
    store = MemoryStore(tmp_path / "memory.json")
    assert store.render() == ""
    store.add("用户在做 ai-data-analyst 项目")
    block = store.render()
    assert "## 关于用户的长期记忆" in block
    assert "- 用户在做 ai-data-analyst 项目" in block


# ---------------------------------------------------------------------------
# 服务端
# ---------------------------------------------------------------------------
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main_module, "_UPLOAD_DIR", tmp_path / "datasets")
    monkeypatch.setattr(main_module, "_ASK_DIR", tmp_path / "asks")
    monkeypatch.setattr(main_module, "_CHAT_DIR", tmp_path / "chat")
    monkeypatch.setattr(main_module, "_MEMORY_FILE", tmp_path / "memory.json")
    client = TestClient(main_module.app)
    resp = client.post(
        "/api/login",
        json={
            "username": main_module.settings.app_username,
            "password": main_module.settings.app_password,
        },
    )
    assert resp.status_code == 200
    return client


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
    parts: tuple[str, ...] = ("你", "好")

    def __init__(self, settings=None):
        pass

    def stream(self, messages):
        FakeChatClient.seen.append(messages)
        yield from FakeChatClient.parts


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


# ---------------------------------------------------------------------------
# 长期记忆：服务端
# ---------------------------------------------------------------------------
def test_remember_lines_are_stored_and_hidden_from_the_reply(client, monkeypatch):
    FakeChatClient.seen = []
    monkeypatch.setattr(
        FakeChatClient,
        "parts",
        ("好的，记下了。\n", "REMEMBER: 用户是信息管理专业的学生\n"),
    )
    monkeypatch.setattr(main_module, "ChatClient", FakeChatClient)

    with client.stream(
        "POST", "/api/chat", json={"message": "我是信管的"}
    ) as resp:
        events = parse_sse("".join(resp.iter_text()))

    done = next(data for event, data in events if event == "done")
    assert done["text"] == "好的，记下了。"
    assert done["remembered"] == ["用户是信息管理专业的学生"]

    memories = client.get("/api/memory").json()["memories"]
    assert [item["text"] for item in memories] == ["用户是信息管理专业的学生"]


def test_explicit_remember_is_stored_even_if_the_model_does_not_cooperate(
    client, monkeypatch
):
    FakeChatClient.seen = []
    # 模型又用自己的话重复了一遍；这一轮应该只保留用户明确说的那一条
    monkeypatch.setattr(
        FakeChatClient,
        "parts",
        ("好的。\n", "REMEMBER: 用户是安徽医科大学的学生"),
    )
    monkeypatch.setattr(main_module, "ChatClient", FakeChatClient)

    with client.stream(
        "POST", "/api/chat", json={"message": "记住：我是安徽医科大学的学生"}
    ) as resp:
        events = parse_sse("".join(resp.iter_text()))

    done = next(data for event, data in events if event == "done")
    assert done["remembered"] == ["我是安徽医科大学的学生"]
    memories = client.get("/api/memory").json()["memories"]
    assert [item["text"] for item in memories] == ["我是安徽医科大学的学生"]

    # 这一轮刚写入的记忆不能同时出现在"你之前记住的"里
    system = FakeChatClient.seen[-1][0]["content"]
    assert "我是安徽医科大学的学生" not in system


def test_explicit_secret_is_not_reported_as_saved(client, monkeypatch):
    """说「记住密码…」时既不能落库，也不能告诉用户已记住。"""
    monkeypatch.setattr(FakeChatClient, "parts", ("好的。",))
    monkeypatch.setattr(main_module, "ChatClient", FakeChatClient)

    with client.stream(
        "POST", "/api/chat", json={"message": "记住：我的密码是 abc123"}
    ) as resp:
        events = parse_sse("".join(resp.iter_text()))

    done = next(data for event, data in events if event == "done")
    assert "remembered" not in done
    assert done.get("memory_rejected") is True
    assert client.get("/api/memory").json()["memories"] == []


def test_whitespace_only_message_is_rejected(client):
    resp = client.post("/api/chat", json={"message": "   "})
    assert resp.status_code == 400
    assert "不能为空" in resp.json()["detail"]


def test_saved_memory_is_injected_into_the_system_prompt(client, monkeypatch):
    client.post("/api/memory", json={"text": "用户偏好简洁的回答"})

    FakeChatClient.seen = []
    monkeypatch.setattr(FakeChatClient, "parts", ("好",))
    monkeypatch.setattr(main_module, "ChatClient", FakeChatClient)

    with client.stream("POST", "/api/chat", json={"message": "介绍一下你自己"}) as resp:
        "".join(resp.iter_text())

    system = FakeChatClient.seen[-1][0]
    assert system["role"] == "system"
    assert "用户偏好简洁的回答" in system["content"]


def test_memory_can_be_added_and_deleted_through_the_api(client):
    record = client.post("/api/memory", json={"text": "用户喜欢表格"}).json()
    assert client.get("/api/memory").json()["memories"][0]["id"] == record["id"]

    assert client.delete(f"/api/memory/{record['id']}").status_code == 200
    assert client.get("/api/memory").json()["memories"] == []
    assert client.delete(f"/api/memory/{record['id']}").status_code == 404


# ---------------------------------------------------------------------------
# 视频：抽帧后当作图片送进对话
# ---------------------------------------------------------------------------
def _sample_video(tmp_path, seconds=9):
    import subprocess

    import imageio_ffmpeg

    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={seconds}:size=320x180:rate=15",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def _vision_settings():
    return replace(
        load_settings(),
        vision_api_key="sk-" + "v" * 30,
        vision_base_url="https://example.com/v1",
        vision_model="vision-test",
    )


def test_upload_video_extracts_frames_and_serves_them(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main_module, "settings", _vision_settings())
    video = _sample_video(tmp_path)

    resp = client.post(
        "/api/upload", files={"file": ("clip.mp4", video.read_bytes(), "video/mp4")}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["kind"] == "video"
    assert body["frame_count"] == 8
    assert len(body["frames"]) == 8

    frame = client.get(f"/api/datasets/{body['dataset_id']}/{body['frames'][0]}")
    assert frame.status_code == 200
    assert frame.headers["content-type"] == "image/jpeg"


def test_video_chat_sends_all_frames_to_the_vision_model(
    client, monkeypatch, tmp_path
):
    monkeypatch.setattr(main_module, "settings", _vision_settings())
    video = _sample_video(tmp_path)
    dataset_id = client.post(
        "/api/upload", files={"file": ("clip.mp4", video.read_bytes(), "video/mp4")}
    ).json()["dataset_id"]

    FakeChatClient.seen = []
    monkeypatch.setattr(main_module, "ChatClient", FakeChatClient)

    with client.stream(
        "POST", "/api/chat", json={"message": "视频里有什么？", "dataset_id": dataset_id}
    ) as resp:
        body = "".join(resp.iter_text())

    events = parse_sse(body)
    assert events[0][1]["route"] == "chat"
    assert len(events[0][1]["image_urls"]) == 8

    content = FakeChatClient.seen[-1][-1]["content"]
    assert sum(1 for part in content if part["type"] == "image_url") == 8


def test_video_needs_a_vision_key(client, monkeypatch, tmp_path):
    monkeypatch.setattr(
        main_module,
        "settings",
        replace(load_settings(), vision_api_key=""),
    )
    video = _sample_video(tmp_path)
    dataset_id = client.post(
        "/api/upload", files={"file": ("clip.mp4", video.read_bytes(), "video/mp4")}
    ).json()["dataset_id"]

    resp = client.post(
        "/api/chat", json={"message": "视频里有什么？", "dataset_id": dataset_id}
    )
    assert resp.status_code == 503


def test_ask_rejects_video_dataset(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main_module, "settings", _vision_settings())
    video = _sample_video(tmp_path)
    dataset_id = client.post(
        "/api/upload", files={"file": ("clip.mp4", video.read_bytes(), "video/mp4")}
    ).json()["dataset_id"]

    resp = client.post(
        "/api/ask", json={"dataset_id": dataset_id, "question": "视频里有什么？"}
    )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# 历史会话列表 / 删除
# ---------------------------------------------------------------------------
def test_conversations_can_be_listed_and_deleted(client, monkeypatch):
    FakeChatClient.seen = []
    monkeypatch.setattr(main_module, "ChatClient", FakeChatClient)

    ids = {}
    for title in ("第一个会话", "第二个会话"):
        with client.stream("POST", "/api/chat", json={"message": title}) as resp:
            body = "".join(resp.iter_text())
        ids[title] = parse_sse(body)[0][1]["conversation_id"]

    listed = client.get("/api/conversations").json()["conversations"]
    titles = {item["id"]: item["title"] for item in listed}
    assert titles[ids["第一个会话"]] == "第一个会话"
    assert titles[ids["第二个会话"]] == "第二个会话"
    assert all(item["message_count"] == 2 for item in listed)

    assert client.delete(f"/api/chat/{ids['第二个会话']}").status_code == 200
    remaining = [
        item["id"]
        for item in client.get("/api/conversations").json()["conversations"]
    ]
    assert ids["第二个会话"] not in remaining
    assert ids["第一个会话"] in remaining
    assert client.get(f"/api/chat/{ids['第二个会话']}").status_code == 404
    assert client.delete("/api/chat/not-a-valid-id").status_code == 404
