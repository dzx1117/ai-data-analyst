"""运行时配置，从项目根目录的 .env 读取。

密钥只存在于 .env（已被 git 忽略）。本模块从不打印密钥，
外部只能通过 ``settings.has_api_key`` 判断是否配置。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

# 界面「AI模型配置」保存到这里；启动时覆盖 .env 里的对应项。
# 文件在 runs/ 下，已被 .gitignore 忽略。
OVERRIDE_ENV = {
    "model": "DEEPSEEK_MODEL",
    "temperature": "AGENT_TEMPERATURE",
    "max_steps": "AGENT_MAX_STEPS",
    "vision_model": "VISION_MODEL",
}


def model_settings_path() -> Path:
    runs = Path(os.getenv("AGENT_RUNS_DIR") or (PROJECT_ROOT / "runs"))
    return runs / "model_settings.json"


# 供应商配置：界面里新增/切换的模型服务，启用后覆盖 .env 的对应项。
PROVIDER_ENV = {
    "base_url": "DEEPSEEK_BASE_URL",
    "api_key": "DEEPSEEK_API_KEY",
    "model": "DEEPSEEK_MODEL",
    "vision_base_url": "VISION_BASE_URL",
    "vision_api_key": "VISION_API_KEY",
    "vision_model": "VISION_MODEL",
}


def providers_path() -> Path:
    runs = Path(os.getenv("AGENT_RUNS_DIR") or (PROJECT_ROOT / "runs"))
    return runs / "providers.json"


def load_providers() -> dict:
    try:
        data = json.loads(providers_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"active": "", "providers": []}
    if not isinstance(data, dict):
        return {"active": "", "providers": []}
    providers = data.get("providers")
    if not isinstance(providers, list):
        providers = []
    return {
        "active": str(data.get("active") or ""),
        "providers": [item for item in providers if isinstance(item, dict)],
    }


def active_provider() -> dict | None:
    data = load_providers()
    for provider in data["providers"]:
        if provider.get("id") == data["active"]:
            return provider
    return None


# 记住 .env（以及 model_settings.json）里原本的值。切换/删除供应商时先恢复
# 这份基线，再套用当前供应商；否则上一个供应商的密钥、视觉配置会一直留在
# os.environ 里，删掉的供应商还在被调用。
_ENV_BASELINE: dict[str, str | None] = {}


def _capture_env_baseline() -> None:
    for env in PROVIDER_ENV.values():
        _ENV_BASELINE[env] = os.environ.get(env)


def apply_provider(provider: dict | None) -> None:
    """恢复供应商相关环境变量到 .env 基线，再应用 ``provider``。

    传 ``None``（或空 dict）表示回到 .env 配置，用于删除当前供应商。
    """
    for env in PROVIDER_ENV.values():
        baseline = _ENV_BASELINE.get(env)
        if baseline is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = baseline
    for key, env in PROVIDER_ENV.items():
        value = (provider or {}).get(key)
        if value is not None and str(value).strip():
            os.environ[env] = str(value).strip()


def _apply_saved_overrides() -> None:
    try:
        data = json.loads(model_settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(data, dict):
        return
    for key, env in OVERRIDE_ENV.items():
        value = data.get(key)
        if value is not None and str(value).strip():
            os.environ[env] = str(value)


_apply_saved_overrides()
# 基线要在应用「已保存的供应商」之前抓取，这样删除供应商时能回到 .env 的值。
_capture_env_baseline()

_saved_provider = active_provider()
if _saved_provider is not None:
    apply_provider(_saved_provider)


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
    app_username: str
    app_password: str
    session_secret: str
    session_ttl: int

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
        # 登录：单账号，账号密码来自 .env；没配就用本地 demo 的默认值。
        # 改 APP_PASSWORD 会让所有旧会话失效（没单独配 SESSION_SECRET 时）。
        app_username=_str("APP_USERNAME", "admin"),
        app_password=_str("APP_PASSWORD", "admin123"),
        session_secret=_str("SESSION_SECRET", "") or _str("APP_PASSWORD", "admin123"),
        session_ttl=_int("SESSION_TTL", 8 * 3600),
    )


settings = load_settings()
