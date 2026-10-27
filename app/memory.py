"""长期记忆：跨会话保存用户明确提供的事实。

存储是一份本地 JSON（默认 ``runs/memory/memory.json``），没有向量库：

* 写入有两条路：用户在消息里说"记住……"，或者模型在回复末尾输出
  ``REMEMBER: <事实>``（服务端会把这一行从正文里删掉）。
* 读取时把最近若干条拼进 system prompt。事实数量有上限，所以不需要检索。
* 明确不记录密钥、密码一类的敏感信息。

这样做的取舍是"可解释"：用户能在界面上看到记住了什么、随时删掉，
而不是把记忆藏在一个不透明的向量库里。
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

# 和会话文件一样是读改写；两个「记住……」同时到达时不能丢其中一条。
_WRITE_LOCK = threading.Lock()

MAX_MEMORIES = 100
MAX_MEMORY_CHARS = 200
RENDER_LIMIT = 30

_REMEMBER_RE = re.compile(
    r"^[ \t]*REMEMBER[：:][ \t]*(.+?)[ \t]*$", re.MULTILINE | re.IGNORECASE
)
_EXPLICIT_RE = re.compile(r"^[ \t]*(?:请)?记住[：:，,\s]+(.+)$", re.DOTALL)
_SENSITIVE = ("密码", "密钥", "api key", "api_key", "sk-", "身份证")


def _normalize(text: str) -> str:
    return " ".join((text or "").split())


def extract_memories(text: str) -> tuple[str, list[str]]:
    """从模型回复里取出 ``REMEMBER:`` 行，并把它们从正文中删掉。"""
    facts: list[str] = []

    def take(match: re.Match) -> str:
        fact = _normalize(match.group(1))
        if fact:
            facts.append(fact)
        return ""

    cleaned = _REMEMBER_RE.sub(take, text or "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, facts


def explicit_memory(user_text: str) -> str | None:
    """用户直接说"记住：……"时，不依赖模型也能落库。"""
    match = _EXPLICIT_RE.match((user_text or "").strip())
    if not match:
        return None
    fact = _normalize(match.group(1))
    if not (2 <= len(fact) <= MAX_MEMORY_CHARS):
        return None
    return fact


class MemoryStore:
    """一份很小的 JSON 列表，读改写都在这里。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return [item for item in data if isinstance(item, dict) and item.get("text")]

    def add(self, text: str) -> dict | None:
        fact = _normalize(text)
        if not fact or len(fact) > MAX_MEMORY_CHARS:
            return None
        if any(token in fact.lower() for token in _SENSITIVE):
            return None

        with _WRITE_LOCK:
            memories = self.load()
            if any(item["text"] == fact for item in memories):
                return None

            record = {
                "id": uuid.uuid4().hex,
                "text": fact,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            memories.append(record)
            self._write(memories[-MAX_MEMORIES:])
            return record

    def has(self, text: str) -> bool:
        """这条事实是否已经在库里（用于区分“重复”和“被拒绝”）。"""
        fact = _normalize(text)
        return any(item["text"] == fact for item in self.load())

    def delete(self, memory_id: str) -> bool:
        with _WRITE_LOCK:
            memories = self.load()
            kept = [item for item in memories if item.get("id") != memory_id]
            if len(kept) == len(memories):
                return False
            self._write(kept)
            return True

    def render(self, limit: int = RENDER_LIMIT) -> str:
        """拼成一段可直接放进 system prompt 的文字。"""
        memories = self.load()[-limit:]
        if not memories:
            return ""
        lines = "\n".join(f"- {item['text']}" for item in memories)
        return (
            "## 关于用户的长期记忆\n"
            "以下是你之前记住的信息，回答时可以参考，但不要生硬复述；"
            "和当前问题无关就忽略：\n" + lines
        )

    def _write(self, memories: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(memories, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        tmp.replace(self.path)
