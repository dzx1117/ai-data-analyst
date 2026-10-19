"""模型客户端。

DeepSeek 提供 OpenAI 兼容接口，所以直接用 openai SDK 就能接。
这一层很薄，只做三件事：重试、记账（token）、把异常统一成 LLMError。

测试里可以注入任意实现了 ``chat()`` 的对象（见 tests/test_agent_loop.py）。
"""

from __future__ import annotations

import time
from typing import Protocol

from .config import Settings, load_settings


class LLMError(RuntimeError):
    """调用模型失败（网络、鉴权、限流等）。"""


class LLM(Protocol):
    def chat(self, messages: list[dict]) -> tuple[str, dict]:
        """返回 (回复文本, usage 字典)。"""
        ...


class DeepSeekLLM:
    """DeepSeek Chat Completions 客户端。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        if not self.settings.has_api_key:
            raise LLMError(
                "没有找到 DEEPSEEK_API_KEY。请把 .env.example 复制成 .env 并填入密钥。"
            )
        # 延迟导入，让不调用模型的单元测试不必安装 openai
        from openai import OpenAI

        self._client = OpenAI(
            api_key=self.settings.api_key,
            base_url=self.settings.base_url,
            timeout=self.settings.request_timeout,
            max_retries=3,
        )

    def chat(self, messages: list[dict]) -> tuple[str, dict]:
        started = time.perf_counter()
        try:
            resp = self._client.chat.completions.create(
                model=self.settings.model,
                messages=messages,
                temperature=self.settings.temperature,
            )
        except Exception as exc:  # openai 的异常层次较杂，统一收口
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc

        choice = resp.choices[0]
        text = choice.message.content or ""
        usage = {
            "prompt_tokens": getattr(resp.usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(resp.usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(resp.usage, "total_tokens", 0) or 0,
            "llm_ms": int((time.perf_counter() - started) * 1000),
        }
        return text, usage


def describe(settings: Settings) -> str:
    """给启动日志用的一行说明，不含密钥。"""
    return (
        f"model={settings.model} base_url={settings.base_url} "
        f"api_key={settings.masked_key}"
    )
