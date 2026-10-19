"""答案比对规则。

模型的输出是自然语言，评测必须能把它归一到可比较的形式。
这里的规则宁可宽松一点点（允许"约 1234 元"这种写法），
但在关键处保持严格（数值容差、集合成员），否则数字就没有意义。
"""

from __future__ import annotations

import re

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_DATE_RE = re.compile(r"(\d{4})\s*[-/年.]\s*(\d{1,2})\s*[-/月.]\s*(\d{1,2})")
_MONTH_RE = re.compile(r"(\d{4})\s*[-/年.]\s*(\d{1,2})")
_SPLIT_RE = re.compile(r"[、,，;；/|\n]+")

_PUNCT = " \t\r\n　\"'“”‘’《》()（）【】[]{}·.。,，:：;；!！?？"


def normalize(text: object) -> str:
    return str(text).strip().strip(_PUNCT).lower()


def parse_number(text: str) -> float | None:
    """取字符串里第一个数字。'1,234.5 元' → 1234.5。"""
    cleaned = (
        str(text)
        .replace(",", "")
        .replace("，", "")
        .replace(" ", "")
        .replace("　", "")
    )
    match = _NUMBER_RE.search(cleaned)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def parse_date(text: str) -> str | None:
    match = _DATE_RE.search(str(text))
    if match:
        year, month, day = (int(g) for g in match.groups())
        return f"{year:04d}-{month:02d}-{day:02d}"
    match = _MONTH_RE.search(str(text))
    if match:
        year, month = (int(g) for g in match.groups())
        return f"{year:04d}-{month:02d}"
    return None


def _check_number(answer: str, expected: float, tol: float) -> bool:
    value = parse_number(answer)
    if value is None:
        return False
    # 百分比场景：标准答案是 32.5，模型写了 0.325
    if abs(expected) > 1.0 and abs(value) <= 1.0:
        value *= 100.0
    return abs(value - expected) <= max(tol, abs(expected) * 1e-6)


def _check_list(answer: str, expected: list, tol: float) -> bool:
    expected_norm = [normalize(item) for item in expected if normalize(item)]
    if not expected_norm:
        return False

    tokens = [normalize(t) for t in _SPLIT_RE.split(str(answer)) if normalize(t)]
    joined = normalize(answer)

    # 每一项都必须出现在某个分片（或整句）里
    for item in expected_norm:
        if not any(item in token or token in item for token in tokens) and item not in joined:
            return False

    # 分片数量不该明显多于期望项，防止"把整段话当答案"蒙混过关
    if len(tokens) > len(expected_norm) + 1:
        return False
    return True


def _check_text(answer: str, expected: str) -> bool:
    answer_norm = normalize(answer)
    expected_norm = normalize(expected)
    if not expected_norm:
        return False
    if answer_norm == expected_norm:
        return True
    # "最高的城市是上海。" 这类带上下文的回答也算对
    return expected_norm in answer_norm


def check(
    answer: str | None,
    expected,
    answer_type: str,
    tol: float = 0.0,
) -> bool:
    if answer is None:
        return False
    text = str(answer).strip()
    if not text:
        return False
    # 明确表示无法回答的，一律判错（评测集里的题按设计都能答）
    if "无法回答" in text:
        return False

    if answer_type in {"number", "ratio"}:
        try:
            expected_number = float(expected)
        except (TypeError, ValueError):
            return False
        return _check_number(text, expected_number, float(tol or 0.0))

    if answer_type == "list":
        return _check_list(text, list(expected), tol)

    if answer_type in {"date", "month"}:
        actual = parse_date(text)
        target = parse_date(str(expected))
        return actual is not None and actual == target

    if answer_type == "bool":
        positive = ("是", "对", "true", "yes", "1")
        negative = ("否", "不是", "不对", "false", "no", "0")
        expected_true = bool(expected)
        if any(word in text.lower() for word in negative):
            return not expected_true
        if any(word in text.lower() for word in positive):
            return expected_true
        return False

    # category 及其它字符串类型
    return _check_text(text, str(expected))
