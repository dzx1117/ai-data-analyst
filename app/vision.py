"""图片理解：把上传的图片变成可分析的数据。

DeepSeek 的两个模型都是纯文本模型，看不了图，所以图片单独走一个
视觉模型（默认智谱 ``glm-4.6v-flash``，免费、OpenAI 兼容、支持 base64）。

处理分两种情况：

* 图里有表格 → 先转成 CSV，再交给原来的代码执行 Agent。
  这样数值仍然是被 pandas **算**出来的，而不是模型看图估的。
* 图里没有表格（照片、图表、文档截图） → 直接把用户问题交给视觉模型回答。

注意：``glm-4v-flash`` 这个旧型号只接受图片 URL，不接受 base64，
本地文件用不了；默认值因此是支持 base64 的 ``glm-4.6v-flash``。
"""

from __future__ import annotations

import base64
import io
import re
from pathlib import Path

import pandas as pd
from openai import OpenAI

from .config import Settings

MAX_IMAGE_BYTES = 5 * 1024 * 1024   # 智谱单图上限约 5 MB

_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

_FENCE_RE = re.compile(r"```[A-Za-z0-9_+\-]*[ \t]*\r?\n(.*?)(?:```|\Z)", re.DOTALL)

# glm-4.1v-thinking 的输出形态：
#   <think>推理过程</think><answer>最终答案</answer>
# 也可能只包 <|begin_of_box|> ... <|end_of_box|>
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]*\|>")

# 免费模型被限流时换下一个，不要直接失败
RETRYABLE = ("429", "500", "502", "503", "访问量过大", "overloaded")

NOT_A_TABLE = "NOT_A_TABLE"


def image_data_uri(path: str | Path) -> str:
    """把本地图片编码成 data URI；格式或大小不合适时抛 VisionError。"""
    path = Path(path)
    mime = _MIME.get(path.suffix.lower())
    if mime is None:
        raise VisionError(f"不支持的图片格式：{path.suffix or '无扩展名'}")

    size = path.stat().st_size
    if size > MAX_IMAGE_BYTES:
        raise VisionError(
            f"图片有 {size / 1024 / 1024:.1f} MB，超过视觉接口的 "
            f"{MAX_IMAGE_BYTES // 1024 // 1024} MB 上限，请压缩后再传。"
        )

    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class VisionError(RuntimeError):
    """视觉模型调用失败。"""


class VisionNotConfigured(VisionError):
    """没有配置 VISION_API_KEY。"""


class VisionClient:
    """对 OpenAI 兼容视觉接口的一层薄封装。"""

    def __init__(self, settings: Settings, client: OpenAI | None = None) -> None:
        if not settings.has_vision_key:
            raise VisionNotConfigured(
                "没有配置 VISION_API_KEY，无法识别图片。"
                "请在 .env 里填写视觉模型密钥（见 .env.example）。"
            )
        self.settings = settings
        self.models = list(
            dict.fromkeys([settings.vision_model, *settings.vision_fallback_models])
        )
        self.model = self.models[0]
        self._client = client or OpenAI(
            api_key=settings.vision_api_key,
            base_url=settings.vision_base_url,
            timeout=settings.request_timeout,
        )

    def ask(self, prompt: str, image_path: str | Path) -> tuple[str, dict]:
        """发一张图 + 一段提示，返回 (文本, token 用量)。"""
        try:
            image_url = image_data_uri(image_path)
        except OSError as exc:
            # 图片可能在上传目录被清理后才被引用；转成 VisionError，
            # 让调用方按“视觉失败”处理，而不是冒出未捕获的 OSError。
            raise VisionError(f"读取图片失败：{exc}") from exc
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        response = None
        last_error: Exception | None = None
        for model in self.models:
            try:
                response = self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0,
                    max_tokens=3000,
                )
                break
            except Exception as exc:  # 不把密钥或完整请求带进错误信息
                last_error = exc
                # 鉴权/参数错误换模型也没用，直接抛
                if not any(token in str(exc) for token in RETRYABLE):
                    break

        if response is None:
            tried = "、".join(self.models)
            raise VisionError(
                f"视觉模型调用失败（已尝试 {tried}）：{last_error}"
            ) from last_error

        choice = response.choices[0]
        message = choice.message
        content = message.content
        if isinstance(content, list):  # 少数兼容层返回分段内容
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        text = clean_reply(content or "")
        if getattr(choice, "finish_reason", None) == "length":
            # 大表格转写很容易撞上 3000 token 上限；静默截断会让 pandas
            # 分析半张表，还不如明确报错。
            raise VisionError(
                "视觉模型输出达到 3000 token 上限，识别结果可能不完整；"
                "请把图片裁小或分块后再试。"
            )

        usage = getattr(response, "usage", None)
        tokens = {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }
        return text, tokens


# ---------------------------------------------------------------------------
# 回复解析
# ---------------------------------------------------------------------------
def clean_reply(text: str) -> str:
    """去掉思考过程与特殊标记，留下答案本体。"""
    answers = _ANSWER_RE.findall(text or "")
    if answers:
        text = answers[-1]
    text = _THINK_RE.sub("", text or "")
    return _SPECIAL_TOKEN_RE.sub("", text).strip()


def first_line(text: str) -> str:
    """取第一段非空文本。思考模型经常先给答案、再自我怀疑。"""
    for line in (text or "").splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def _unfence(text: str) -> str:
    blocks = [body.strip() for body in _FENCE_RE.findall(text or "")]
    return blocks[-1] if blocks else (text or "").strip()


def _parse_csv(text: str) -> pd.DataFrame | None:
    try:
        frame = pd.read_csv(io.StringIO(text), skipinitialspace=True)
    except Exception:
        return None
    if frame.empty and len(frame.columns) == 0:
        return None
    if len(frame.columns) == 0 or len(frame) == 0:
        return None

    # 模型有时会把行号当成第一列
    first = str(frame.columns[0])
    if first.startswith("Unnamed:") or first.strip() in {"", "index"}:
        frame = frame.drop(columns=frame.columns[0])
    if len(frame.columns) == 0:
        return None
    return frame


def table_from_reply(reply: str) -> pd.DataFrame | None:
    """把视觉模型的回复解析成 DataFrame；没有表格时返回 None。"""
    text = _unfence(reply)
    if not text:
        return None
    if NOT_A_TABLE in text.upper():
        return None

    # 模型偶尔把换行输出成字面量 "\n"（两个字符），这里还原
    if "\n" not in text and "\\n" in text:
        text = text.replace("\\r\\n", "\n").replace("\\n", "\n")

    # 模型偶尔会先写一句"以下是表格："再给 CSV：从第一处逗号行开始截取。
    # 没有逗号说明连表头都没有，不当作表格。
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if "," in line), None)
    if start is None:
        return None
    return _parse_csv("\n".join(lines[start:]))
