"""两条对照基线。

没有基线的准确率没有意义 —— 你无法判断高分是来自"代码执行"、
"自纠错"，还是模型本来就把答案背下来了。

* **direct**：只调一次模型，不给任何执行能力。测"凭记忆能蒙对多少"。
* **single_shot**：一次写代码 + 一次执行 + 一次转述，**失败不重试**。
  它和完整 Agent 的差值，就是"多步自纠错"带来的增益。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import prompts                      # noqa: E402
from app.parser import extract_code, extract_final, strip_code  # noqa: E402
from app.sandbox import LocalSandbox, new_run_dir   # noqa: E402

DIRECT_SYSTEM = """你是一个数据分析助手。下面是要分析的数据表概况：

{profile}

请直接回答问题。只输出一行：FINAL_ANSWER: <答案>
数字不要带单位，比例用百分数。"""

TRANSCRIBE_PROMPT = (
    "根据上面的执行结果，直接给出一行答案，不要再写代码：\n"
    "FINAL_ANSWER: <答案>"
)

TRANSCRIBE_RETRY = "只输出一行 FINAL_ANSWER: <答案>，不要写任何代码。"


def _fallback_answer(reply: str) -> str | None:
    final = extract_final(reply)
    if final:
        return final
    # 去掉代码块再兜底：否则模型回一句 "```python" 会被当成答案
    text = strip_code(reply).strip()
    return text.splitlines()[0][:500] if text else None


def run_direct(llm, profile: str, question: str) -> tuple[str | None, int, int]:
    """一次调用，不给执行能力。"""
    messages = [
        {"role": "system", "content": DIRECT_SYSTEM.format(profile=profile)},
        {"role": "user", "content": question},
    ]
    reply, usage = llm.chat(messages)
    return _fallback_answer(reply), int(usage.get("total_tokens", 0)), 0


def run_single_shot(
    llm,
    profile: str,
    question: str,
    data_path: str | Path,
    timeout: float = 20.0,
) -> tuple[str | None, int, int]:
    """一次代码执行，不给第二步机会。

    返回值里带上执行是否失败：基线也需要被公平地记录，
    否则"单次执行 100%"可能掩盖了"其实代码报错了、模型在瞎猜"。
    """
    messages = [
        {"role": "system", "content": prompts.SYSTEM_PROMPT.format(profile=profile)},
        {"role": "user", "content": question},
    ]
    reply, usage1 = llm.chat(messages)
    tokens = int(usage1.get("total_tokens", 0))

    code = extract_code(reply)
    if code is None:
        return _fallback_answer(reply), tokens, 0

    run_dir = new_run_dir("baseline")
    try:
        with LocalSandbox(data_path, run_dir, timeout=timeout) as box:
            result = box.run(code)
    except Exception:
        return None, tokens, 1
    exec_errors = 0 if result.ok else 1

    observation = prompts.observation(
        ok=result.ok,
        stdout=result.stdout,
        result_repr=result.result_repr,
        error=result.error,
        error_type=result.error_type,
        variables=result.variables,
        charts=result.charts,
        duration_ms=result.duration_ms,
    )
    messages.append({"role": "assistant", "content": reply})
    messages.append({"role": "user", "content": observation + "\n\n" + TRANSCRIBE_PROMPT})

    reply2, usage2 = llm.chat(messages)
    tokens += int(usage2.get("total_tokens", 0))
    answer = _fallback_answer(reply2)

    # 模型有时会无视"直接回答"，又写一段代码。再问一次不算"重试执行"，
    # 只是把转述这一步做完整——否则该基线会因为格式问题而不是能力问题丢分。
    if answer is None:
        messages.append({"role": "assistant", "content": reply2})
        messages.append({"role": "user", "content": TRANSCRIBE_RETRY})
        reply3, usage3 = llm.chat(messages)
        tokens += int(usage3.get("total_tokens", 0))
        answer = _fallback_answer(reply3)

    return answer, tokens, exec_errors
