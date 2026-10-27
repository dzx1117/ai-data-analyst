"""最小登录：HMAC 签名 Cookie，不引入额外依赖。

会话 token 就是 ``base64(payload).signature``，payload 里带用户名和过期时间；
服务端不需要存会话表。换密钥或改密码后，所有旧 Cookie 自动失效。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import time


class LoginLimiter:
    """按来源限制登录失败次数，避免本地服务被无限试密码。

    只记失败：正常登录不会消耗额度。窗口内的失败次数达到上限后，
    正确的密码也会被暂时拒绝（这是限流应有的行为）。
    """

    def __init__(self, max_failures: int = 8, window: int = 300) -> None:
        self.max_failures = max(1, int(max_failures))
        self.window = max(1, int(window))
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _now(self) -> float:
        return time.monotonic()

    def _recent(self, key: str) -> list[float]:
        now = self._now()
        return [stamp for stamp in self._failures.get(key, []) if now - stamp < self.window]

    def retry_after(self, key: str) -> int:
        """返回需要等待的秒数；0 表示可以尝试。"""
        with self._lock:
            attempts = self._recent(key)
            if attempts:
                self._failures[key] = attempts
            else:
                self._failures.pop(key, None)
            if len(attempts) < self.max_failures:
                return 0
            return max(1, int(self.window - (self._now() - attempts[0])) + 1)

    def record_failure(self, key: str) -> None:
        with self._lock:
            attempts = self._recent(key)
            attempts.append(self._now())
            self._failures[key] = attempts

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)

    def reset_all(self) -> None:
        with self._lock:
            self._failures.clear()


def _sign(body: str, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()


def issue(username: str, secret: str, ttl: int) -> str:
    payload = json.dumps(
        {"u": username, "exp": int(time.time()) + max(60, int(ttl))},
        separators=(",", ":"),
        ensure_ascii=False,
    )
    body = base64.urlsafe_b64encode(payload.encode("utf-8")).rstrip(b"=").decode("ascii")
    return f"{body}.{_sign(body, secret)}"


def verify(token: str, secret: str) -> str | None:
    """校验 token；有效返回用户名，否则返回 None。"""
    if not token or "." not in token:
        return None
    body, signature = token.rsplit(".", 1)
    if not hmac.compare_digest(signature, _sign(body, secret)):
        return None
    try:
        padded = body + "=" * (-len(body) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if int(payload.get("exp", 0)) < int(time.time()):
        return None
    username = str(payload.get("u") or "")
    return username or None
