"""登录 token 的签名与过期。"""

import time

from app.auth import LoginLimiter, issue, verify

NOW = time.time  # 先存下原始函数，避免被 monkeypatch 掉后递归
SECRET = "test-secret"


def test_issue_and_verify_roundtrip():
    token = issue("admin", SECRET, 60)
    assert verify(token, SECRET) == "admin"


def test_rejects_wrong_secret():
    token = issue("admin", SECRET, 60)
    assert verify(token, "another-secret") is None


def test_rejects_tampered_payload():
    token = issue("admin", SECRET, 60)
    body, signature = token.rsplit(".", 1)
    assert verify(body + "x." + signature, SECRET) is None


def test_rejects_expired_token(monkeypatch):
    token = issue("admin", SECRET, 60)
    assert verify(token, SECRET) == "admin"
    monkeypatch.setattr("app.auth.time.time", lambda: NOW() + 120)
    assert verify(token, SECRET) is None


def test_rejects_empty_or_malformed_token():
    assert verify("", SECRET) is None
    assert verify("not-a-token", SECRET) is None


def test_login_limiter_blocks_then_forgets_old_failures(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("app.auth.time.monotonic", lambda: now[0])
    limiter = LoginLimiter(max_failures=3, window=60)

    for _ in range(2):
        limiter.record_failure("ip")
    assert limiter.retry_after("ip") == 0

    limiter.record_failure("ip")
    assert limiter.retry_after("ip") > 0
    assert limiter.retry_after("another-ip") == 0  # 只影响出错的来源

    now[0] += 61
    assert limiter.retry_after("ip") == 0

    limiter.record_failure("ip")
    limiter.reset("ip")
    assert limiter.retry_after("ip") == 0
