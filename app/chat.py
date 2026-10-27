"""通用对话：多轮聊天 + 看图，支持流式输出。

和数据分析 Agent 的分工：

* 有表格数据时走 :class:`app.agent.DataAnalystAgent`（写代码、执行、自纠错）。
* 其他情况走这里——文本问题用 DeepSeek，带图片的消息用智谱视觉模型
  （DeepSeek 的两个模型都看不了图）。

会话保存在 ``runs/chat/<conversation_id>/``：``messages.json`` 存文本，
``images/`` 存用户贴过的图片。历史在主进程里重新组装成 data URI 发给模型，
所以刷新页面、重启浏览器之后还能接着聊。
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path

from .config import Settings, load_settings
from .vision import RETRYABLE, VisionError, image_data_uri

# 读改写都是「读整份 JSON → 追加一条 → 整份写回」；两个请求同时进来时
# 后写的那份会覆盖前一份，丢掉消息。进程内串行化就够了（单 uvicorn worker）。
_STORE_LOCK = threading.Lock()

MAX_HISTORY_MESSAGES = 16
# 视频会一次抽 8 帧，上限要跟它对齐，否则只有最后 4 帧能送到视觉模型
MAX_HISTORY_IMAGES = 8
MAX_STORED_TEXT = 8000

CHAT_SYSTEM_PROMPT = """你是「小x数据分析助手」的对话模式，一个可靠的中文助手。

## 回答方式
- 默认用中文；用户用其他语言时跟着切换。
- 可以用 Markdown：小标题、列表、表格、代码块。内容长时先给结论，再展开细节。
- 不确定就直说，不要编造事实、数字或引用。

## 看图时
- 认真观察图片里的文字、界面元素、布局、数字和细节，回答要具体。
- 用户只问“这是什么”时，先用一句话概括，再补充 2-5 条关键细节，
  比如界面上的标题、按钮、数据、时间、账号名等。
- 图片里有表格且用户问的是数值时，照表格里的数字回答；看不清就说看不清。

## 和数据分析模式的关系
- 用户附上表格文件时，系统会用代码执行来算数，数值以执行结果为准。
- 日常问答、看图、解释概念，直接回答即可。

## 长期记忆
- 如果用户告诉你值得长期记住的信息（身份、专业、在做的事、稳定的偏好或习惯），
  在回答的最后另起一行输出：REMEMBER: <一句话概括>
- 一次最多 3 条；没有值得记的就不要输出这一行。
- 不要记录密码、密钥、身份证号等敏感信息。
- 记忆是给以后对话用的：现在不用复述，除非用户问起。"""


class ChatError(RuntimeError):
    """对话模型调用失败。"""


# ---------------------------------------------------------------------------
# 模型客户端
# ---------------------------------------------------------------------------
class ChatClient:
    """按消息内容选择文本模型或视觉模型，并以流的形式吐出文本。"""

    def __init__(
        self,
        settings: Settings | None = None,
        text_client=None,
        vision_client=None,
    ) -> None:
        self.settings = settings or load_settings()
        self._text_client = text_client
        self._vision_client = vision_client

    # -- 惰性创建，避免只聊天时不初始化视觉客户端 -------------------------
    def _text(self):
        if self._text_client is None:
            from openai import OpenAI

            self._text_client = OpenAI(
                api_key=self.settings.api_key,
                base_url=self.settings.base_url,
                timeout=self.settings.request_timeout,
                max_retries=3,
            )
        return self._text_client

    def _vision(self):
        if self._vision_client is None:
            from openai import OpenAI

            self._vision_client = OpenAI(
                api_key=self.settings.vision_api_key,
                base_url=self.settings.vision_base_url,
                timeout=self.settings.request_timeout,
            )
        return self._vision_client

    def _route(self, use_vision: bool):
        if use_vision:
            if not self.settings.has_vision_key:
                raise ChatError(
                    "这条消息包含图片，但服务端没有配置 VISION_API_KEY。"
                    "请在 .env 里填写视觉模型密钥。"
                )
            models = list(
                dict.fromkeys(
                    [self.settings.vision_model,
                     *self.settings.vision_fallback_models]
                )
            )
            return self._vision(), models

        if self.settings.has_api_key:
            return self._text(), [self.settings.model]
        # 只配了视觉密钥时，文本对话也可以借用视觉模型
        if self.settings.has_vision_key:
            return self._vision(), [self.settings.vision_model]
        raise ChatError("服务端没有配置任何模型密钥，无法对话。")

    def stream(self, messages: list[dict]):
        """逐段生成回复文本。调用方负责拼接和落盘。"""
        use_vision = any(
            isinstance(message.get("content"), list) for message in messages
        )
        client, models = self._route(use_vision)

        last_error: Exception | None = None
        for model in models:
            produced = False
            try:
                chunks = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=self.settings.temperature,
                    stream=True,
                )
                for chunk in chunks:
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue  # 有些兼容层会在最后补一个 usage-only chunk
                    delta = getattr(choices[0], "delta", None)
                    text = getattr(delta, "content", None) if delta else None
                    if isinstance(text, list):
                        text = "".join(
                            part.get("text", "")
                            for part in text
                            if isinstance(part, dict)
                        )
                    if text:
                        produced = True
                        yield text
                if produced:
                    return
                # 空回复也换下一个模型，别把空白答案交给用户
                last_error = ChatError("模型返回了空内容")
            except Exception as exc:  # 不把密钥或完整请求带进错误信息
                last_error = exc
                # 已经吐了一部分再换模型会重复输出，直接报错
                if produced:
                    raise ChatError(f"生成中断：{exc}") from exc
                if not any(token in str(exc) for token in RETRYABLE):
                    break

        tried = "、".join(models)
        raise ChatError(f"对话模型调用失败（已尝试 {tried}）：{last_error}") from last_error


def collapse_repetition(text: str, min_block: int = 120) -> str:
    """模型偶尔会把整段答案再重复几遍，检测到就只保留第一份。

    做法：找到开头的重复出现位置，再求两段的最长公共前缀；
    如果剩下的内容大部分就是第一份的副本，就在第一份结束处截断。
    正常的回答不会整段自我重复，所以这个守卫对正常输出没有影响。
    """
    text = text or ""
    size = len(text)
    if size < min_block * 2:
        return text

    probe = min(80, size // 4)
    head = text[:probe]
    second = text.find(head, probe)
    if second < 0:
        return text

    lcp = 0
    limit = min(size - second, second)
    while lcp < limit and text[lcp] == text[second + lcp]:
        lcp += 1

    if lcp < min_block:
        return text
    # 重复块后面至少还要有半份内容，才认定是"整段重复"
    if size - second < lcp * 0.5:
        return text
    return text[:lcp].rstrip()


# ---------------------------------------------------------------------------
# 消息组装
# ---------------------------------------------------------------------------
def _is_image_message(message: dict) -> bool:
    return bool(message.get("images"))


def build_messages(
    history: list[dict],
    system: str = CHAT_SYSTEM_PROMPT,
    image_dir: str | Path | None = None,
) -> list[dict]:
    """把存储的消息整理成 OpenAI 格式，只保留最近若干轮和若干张图。

    图片在存储时只是文件名，这里再编码成 data URI——视觉接口不认本地路径。
    ``image_dir`` 是这些文件名所在的目录。
    """
    recent = history[-MAX_HISTORY_MESSAGES:]
    # 历史被截断后如果从 assistant 开始，部分接口会拒绝，往前挪到 user
    while recent and recent[0].get("role") != "user":
        recent = recent[1:]

    images_left = MAX_HISTORY_IMAGES
    keep: list[dict] = []
    for message in reversed(recent):
        images = list(message.get("images") or [])
        if images:
            if images_left <= 0:
                images = []
            else:
                images = images[-images_left:]
                images_left -= len(images)
        keep.append({**message, "images": images})
    keep.reverse()

    messages: list[dict] = [{"role": "system", "content": system}]
    for message in keep:
        role = message.get("role", "user")
        text = str(message.get("text", ""))[:MAX_STORED_TEXT]
        images = message.get("images") or []
        if role == "user" and images:
            content: list[dict] = [{"type": "text", "text": text}]
            for image in images:
                path = Path(image_dir) / image if image_dir else Path(image)
                try:
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": image_data_uri(path)},
                        }
                    )
                except (OSError, VisionError):
                    # 文件被清理掉了就跳过，不要让整段对话失败
                    continue
            if (
                len(images) > 1
                and (message.get("dataset") or {}).get("kind") == "video"
            ):
                # 告诉模型这是一段视频，不是几张互不相关的图片
                content.append(
                    {
                        "type": "text",
                        "text": (
                            f"以上是按时间顺序从同一个视频里均匀抽取的 "
                            f"{len(images)} 帧画面。"
                        ),
                    }
                )
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": role, "content": text})
    return messages


# ---------------------------------------------------------------------------
# 会话存储
# ---------------------------------------------------------------------------
_CONV_RE = re.compile(r"^[0-9a-f]{32}$")
_IMAGE_RE = re.compile(r"^[0-9a-f]{32}\.(png|jpe?g|webp|bmp)$")
_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


class ConversationNotFound(KeyError):
    """会话不存在。"""


class ConversationStore:
    """把会话存成 ``<root>/<id>/messages.json`` + ``images/``。"""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def create(self, conversation_id: str | None = None) -> str:
        with _STORE_LOCK:
            if conversation_id and self.exists(conversation_id):
                return conversation_id
            cid = conversation_id if self._valid(conversation_id) else uuid.uuid4().hex
            (self.root / cid / "images").mkdir(parents=True, exist_ok=True)
            self._write(cid, [])
            return cid

    def exists(self, conversation_id: str) -> bool:
        return self._valid(conversation_id) and (
            self.root / conversation_id / "messages.json"
        ).is_file()

    def load(self, conversation_id: str) -> list[dict]:
        if not self.exists(conversation_id):
            raise ConversationNotFound(conversation_id)
        try:
            data = json.loads(
                (self.root / conversation_id / "messages.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError):
            return []
        return data if isinstance(data, list) else []

    def append(self, conversation_id: str, message: dict) -> None:
        with _STORE_LOCK:
            messages = self.load(conversation_id)
            messages.append(message)
            self._write(conversation_id, messages)

    def add_image(self, conversation_id: str, data: bytes, suffix: str) -> str:
        suffix = suffix.lower()
        if suffix not in _IMAGE_MIME:
            raise ValueError(f"不支持的图片格式：{suffix}")
        name = uuid.uuid4().hex + suffix
        directory = self.root / conversation_id / "images"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_bytes(data)
        return name

    def image_path(self, conversation_id: str, name: str) -> Path:
        if not self.exists(conversation_id) or not _IMAGE_RE.match(name):
            raise ConversationNotFound(conversation_id)
        path = self.root / conversation_id / "images" / name
        if not path.is_file():
            raise ConversationNotFound(conversation_id)
        return path

    @staticmethod
    def image_mime(name: str) -> str:
        return _IMAGE_MIME.get(Path(name).suffix.lower(), "application/octet-stream")

    # ------------------------------------------------------------------
    @staticmethod
    def _valid(conversation_id: str | None) -> bool:
        return bool(conversation_id and _CONV_RE.match(conversation_id))

    def _write(self, conversation_id: str, messages: list[dict]) -> None:
        directory = self.root / conversation_id
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "messages.json"
        tmp = directory / "messages.json.tmp"
        tmp.write_text(
            json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        tmp.replace(target)
