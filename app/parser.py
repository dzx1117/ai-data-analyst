"""从模型回复里抽取代码块和最终答案。

模型的输出不会永远规整，这里把常见变体都吃掉：
* 有/没有语言标注的围栏代码块
* 代码块被截断、没有闭合围栏
* 代码块前后夹着解释文字
* 答案行带了粗体、反引号、中英文冒号
"""

from __future__ import annotations

import re

from .prompts import FINAL_MARK

# ```python\n ... ``` / ```py\n ... ``` / ```\n ... ``` / ~~~python\n ... ~~~
_FENCE_RE = re.compile(
    r"(```|~~~)[ \t]*([A-Za-z0-9_+\-]*)[ \t]*\r?\n(.*?)(?:\1|\Z)",
    re.DOTALL,
)

_PY_LANGS = {"", "python", "py", "python3", "ipython"}

_FINAL_RE = re.compile(rf"{FINAL_MARK}\s*[:：]\s*(.+)")

_WRAPPER_CHARS = " \t\r\n`*\"'“”‘’"


def extract_code(reply: str) -> str | None:
    """取最后一个 python 代码块。

    取最后一个而不是第一个，是因为模型偶尔会先贴一段"旧代码"再给修正版。
    """
    blocks = [
        body.strip()
        for _fence, lang, body in _FENCE_RE.findall(reply or "")
        if lang.strip().lower() in _PY_LANGS and body.strip()
    ]
    if not blocks:
        return None
    return blocks[-1]


def _without_code(reply: str) -> str:
    return _FENCE_RE.sub("", reply or "")


def extract_final(reply: str) -> str | None:
    """取最后一个 ``FINAL_ANSWER:`` 后面的内容。

    只在代码块**之外**找——否则代码里的
    ``print("FINAL_ANSWER: ...")`` 或注释会被误当成最终答案。
    """
    matches = _FINAL_RE.findall(_without_code(reply))
    if not matches:
        return None
    answer = _clean(matches[-1])
    return answer or None


def strip_code(reply: str) -> str:
    """去掉代码块，留下模型的解释性文字（用于展示，不参与判断）。"""
    text = _FINAL_RE.sub("", _without_code(reply))
    return text.strip()


def _clean(text: str) -> str:
    answer = text.strip().strip(_WRAPPER_CHARS).strip()
    # 去掉句末的句号，避免 "32.5%。" 之类的比较失败
    if answer.endswith("。"):
        answer = answer[:-1]
    return answer.strip()
