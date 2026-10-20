"""运行时配置，从项目根目录的 .env 读取。

密钥只存在于 .env（已被 git 忽略）。本模块从不打印密钥，
外部只能通过 ``settings.has_api_key`` 判断是否配置。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


_PLACEHOLDER_KEYS = {
    "sk-your-key-here",
    "your-key-here",
    "your-api-key",
    "changeme",
}


def _str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def _int(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(_str(name, str(default))))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_str(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str
    max_steps: int
    exec_timeout: int
    request_timeout: int
    temperature: float
    runs_dir: Path
    vision_api_key: str
    vision_base_url: str
    vision_model: str
    vision_fallback_models: tuple[str, ...]

    @property
    def has_api_key(self) -> bool:
        """只回答"配没配"，不暴露具体值。

        刚从 .env.example 复制过来、还没填的占位符也算"没配"，
        否则程序会带着 ``sk-your-key-here`` 去请求接口，报一个看不懂的 401。
        """
        key = self.api_key.strip()
        if not key or len(key) < 20:
            return False
        return key.lower() not in _PLACEHOLDER_KEYS

    @property
    def has_vision_key(self) -> bool:
        """图片理解用的是另一个视觉模型，密钥单独配置。"""
        key = self.vision_api_key.strip()
        if not key or len(key) < 20:
            return False
        return key.lower() not in _PLACEHOLDER_KEYS

    @property
    def masked_key(self) -> str:
        """给日志用的占位符，永远不含真实密钥内容。"""
        return "***configured***" if self.has_api_key else "***missing***"


def load_settings() -> Settings:
    return Settings(
        api_key=_str("DEEPSEEK_API_KEY", ""),
        base_url=_str("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        model=_str("DEEPSEEK_MODEL", "deepseek-v4-pro"),
        max_steps=_int("AGENT_MAX_STEPS", 8),
        exec_timeout=_int("AGENT_EXEC_TIMEOUT", 20),
        request_timeout=_int("AGENT_REQUEST_TIMEOUT", 120),
        temperature=_float("AGENT_TEMPERATURE", 0.0),
        runs_dir=Path(_str("AGENT_RUNS_DIR", str(PROJECT_ROOT / "runs"))),
        # 图片理解走单独的视觉模型：DeepSeek 的两个模型都是纯文本的。
        # 默认智谱 GLM-4.6V-Flash（免费、OpenAI 兼容、支持 base64）。
        vision_api_key=_str("VISION_API_KEY", ""),
        vision_base_url=_str(
            "VISION_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"
        ),
        vision_model=_str("VISION_MODEL", "glm-4.6v-flash"),
        # 免费视觉模型经常 429，按顺序回退
        vision_fallback_models=tuple(
            name.strip()
            for name in _str(
                "VISION_FALLBACK_MODELS", "glm-4.1v-thinking-flash"
            ).split(",")
            if name.strip()
        ),
    )


settings = load_settings()
