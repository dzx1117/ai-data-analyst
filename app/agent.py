"""Agent 主循环。

    messages = [system, user]
    for step in 1..max_steps:
        reply  ← LLM(messages)
        if reply 有 FINAL_ANSWER: 结束
        code   ← 抽取 ```python 代码块
        result ← sandbox.run(code)
        messages += [reply, 观察结果]      # traceback 也在这里回灌，模型据此自纠错

几个刻意的设计：
* 每个问题一个新沙箱 —— 状态在步骤间保留，但绝不跨题泄漏。
* 同一段代码重复三次就判定卡死，不再浪费时间。
* 最后一步强制模型直接给答案，把"步数用尽"和"答错"区分开。
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from . import prompts
from .config import Settings, load_settings
from .llm import DeepSeekLLM, LLM, LLMError
from .loaders import load_tables
from .parser import extract_code, extract_final, strip_code
from .profile import build_tables_profile
from .sandbox import LocalSandbox, new_run_dir
from .schema import AgentResult, AgentStep, ErrorKind
from .vision import VisionClient, VisionError, first_line, table_from_reply

_WS_RE = re.compile(r"\s+")


class DataAnalystAgent:
    def __init__(self, llm: LLM | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.llm = llm if llm is not None else DeepSeekLLM(self.settings)

    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        data_path: str | Path | list,
        run_dir: str | Path | None = None,
        max_steps: int | None = None,
    ) -> AgentResult:
        """对一份或多份表格提问。

        ``data_path`` 可以是单个文件、一个目录，或 ``(表名, 路径)`` 列表；
        多张表在解释器里以 ``tables`` 字典暴露，``df`` 是第一张表。
        读取逻辑在 :mod:`app.loaders`。
        """
        started = time.perf_counter()
        budget = int(max_steps or self.settings.max_steps)
        run_path = Path(run_dir) if run_dir is not None else new_run_dir("ask")
        run_path.mkdir(parents=True, exist_ok=True)

        result = AgentResult(question=question, answer=None, run_dir=str(run_path))
        result.usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

        try:
            profile = build_tables_profile(load_tables(data_path))
        except Exception as exc:
            result.error_kind = ErrorKind.SANDBOX
            result.stop_reason = f"读取数据失败: {exc}"
            result.total_ms = int((time.perf_counter() - started) * 1000)
            return result

        messages: list[dict] = [
            {"role": "system", "content": prompts.SYSTEM_PROMPT.format(profile=profile)},
            {"role": "user", "content": question.strip()},
        ]

        seen_code: dict[str, int] = {}
        repair_used = False
        answer: str | None = None
        stop_reason = "max_steps"
        error_kind = ErrorKind.MAX_STEPS

        try:
            sandbox = LocalSandbox(data_path, run_path, timeout=self.settings.exec_timeout)
        except Exception as exc:
            result.error_kind = ErrorKind.SANDBOX
            result.stop_reason = f"沙箱启动失败: {exc}"
            result.total_ms = int((time.perf_counter() - started) * 1000)
            return result

        with sandbox:
            for index in range(1, budget + 1):
                if index == budget:
                    messages.append({"role": "user", "content": prompts.FINAL_ONLY_PROMPT})

                llm_started = time.perf_counter()
                try:
                    reply, usage = self.llm.chat(messages)
                except LLMError as exc:
                    result.steps.append(
                        AgentStep(
                            index=index,
                            thought="",
                            note=f"LLM 调用失败: {exc}",
                            llm_ms=int((time.perf_counter() - llm_started) * 1000),
                        )
                    )
                    error_kind = ErrorKind.LLM_ERROR
                    stop_reason = "llm_error"
                    break

                llm_ms = int((time.perf_counter() - llm_started) * 1000)
                self._add_usage(result.usage, usage)

                final = extract_final(reply)
                code = extract_code(reply)
                step = AgentStep(
                    index=index,
                    thought=strip_code(reply),
                    code=code or "",
                    llm_ms=llm_ms,
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                )
                result.steps.append(step)

                # ---- 情况 A：给了代码 -------------------------------------
                if code is not None:
                    key = _WS_RE.sub("", code)
                    prior = seen_code.get(key, 0)
                    if prior >= 2:
                        step.note = "stuck"
                        error_kind = ErrorKind.STUCK
                        stop_reason = "stuck"
                        break

                    execution = sandbox.run(code)
                    step.result = execution
                    result.charts.extend(execution.charts)

                    # 代码执行成功时，同一轮给出的答案才可信。
                    # 执行失败还带 FINAL_ANSWER，多半是模型先猜了一个数，
                    # 采信它等于把"猜对"记成"算对"。
                    if final is not None and execution.ok:
                        answer = final
                        stop_reason = "final_answer"
                        error_kind = ErrorKind.NONE
                        break

                    seen_code[key] = prior + 1

                    observation = prompts.observation(
                        ok=execution.ok,
                        stdout=execution.stdout,
                        result_repr=execution.result_repr,
                        error=execution.error,
                        error_type=execution.error_type,
                        variables=execution.variables,
                        charts=execution.charts,
                        duration_ms=execution.duration_ms,
                    )
                    if execution.restarted:
                        observation += (
                            "\n（注意：解释器刚刚重启过，之前定义的变量已丢失，"
                            "`df` 已重新加载。）"
                        )
                    if final is not None and not execution.ok:
                        observation += (
                            "\n\n（这段代码执行失败了，本轮回复里的 FINAL_ANSWER "
                            "不予采信。请先修正代码，再根据执行结果作答。）"
                        )
                    if prior == 1:
                        observation += "\n\n" + prompts.STUCK_PROMPT

                    messages.append({"role": "assistant", "content": reply})
                    messages.append({"role": "user", "content": observation})
                    continue

                # ---- 情况 B：没给代码 -------------------------------------
                if final is not None:
                    answer = final
                    stop_reason = "final_answer"
                    error_kind = ErrorKind.NONE
                    break

                # 只在"还没跑过任何代码"时才要求重答；
                # 已经算过再开口说话，通常就是在陈述结果了
                has_executed = any(s.result is not None for s in result.steps)
                if not repair_used and not has_executed:
                    repair_used = True
                    step.note = "repair"
                    messages.append({"role": "assistant", "content": reply})
                    messages.append({"role": "user", "content": prompts.REPAIR_PROMPT})
                    continue

                # 兜底：模型用自然语言回答了，但没写标记
                prose = strip_code(reply).strip()
                if prose:
                    answer = prose.splitlines()[0][:500]
                    stop_reason = "prose_fallback"
                    error_kind = ErrorKind.NONE
                else:
                    stop_reason = "no_answer"
                    error_kind = ErrorKind.NO_ANSWER
                break

        result.answer = answer
        result.error_kind = error_kind
        result.stop_reason = stop_reason
        result.total_ms = int((time.perf_counter() - started) * 1000)
        return result

    # ------------------------------------------------------------------
    def ask_image(
        self,
        question: str,
        image_path: str | Path,
        run_dir: str | Path | None = None,
        max_steps: int | None = None,
    ) -> AgentResult:
        """对一张图片提问。

        图里有表格时，先让视觉模型还原成 CSV，再走正常的代码执行流程——
        这样数值仍然是被 pandas 算出来的，而不是视觉模型看图估的。
        图里没有表格（照片、图表、文档截图）时，直接由视觉模型回答。

        视觉模型通过 ``VISION_*`` 单独配置，和 DeepSeek 不是同一个接口。
        """
        started = time.perf_counter()
        run_path = Path(run_dir) if run_dir is not None else new_run_dir("image")
        run_path.mkdir(parents=True, exist_ok=True)

        result = AgentResult(question=question, answer=None, run_dir=str(run_path))
        result.usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

        try:
            vision = VisionClient(self.settings)
            transcript, usage = vision.ask(prompts.IMAGE_TABLE_PROMPT, image_path)
        except VisionError as exc:
            return self._vision_failure(result, str(exc), started)

        self._add_usage(result.usage, usage)

        table = table_from_reply(transcript)
        if table is not None:
            csv_path = run_path / "from_image.csv"
            try:
                table.to_csv(csv_path, index=False, encoding="utf-8-sig")
            except OSError as exc:
                return self._vision_failure(
                    result, f"无法保存识别出的表格：{exc}", started
                )

            analysis = self.ask(question, csv_path, run_path, max_steps)
            # 把视觉识别消耗的 token 也算进这次提问
            self._add_usage(analysis.usage, result.usage)
            return analysis

        # 没有表格：直接让视觉模型回答
        try:
            answer, usage = vision.ask(
                prompts.image_answer_prompt(question), image_path
            )
        except VisionError as exc:
            return self._vision_failure(result, str(exc), started, usage=result.usage)

        self._add_usage(result.usage, usage)
        answer = first_line(answer)
        result.answer = answer or None
        result.error_kind = ErrorKind.NONE if answer else ErrorKind.NO_ANSWER
        result.stop_reason = "vision_answer" if answer else "vision_empty"
        result.total_ms = int((time.perf_counter() - started) * 1000)
        return result

    @staticmethod
    def _vision_failure(
        result: AgentResult,
        reason: str,
        started: float,
        usage: dict | None = None,
    ) -> AgentResult:
        if usage is not None:
            result.usage = usage
        result.error_kind = ErrorKind.VISION
        result.stop_reason = reason
        result.total_ms = int((time.perf_counter() - started) * 1000)
        return result

    # ------------------------------------------------------------------
    @staticmethod
    def _add_usage(total: dict, usage: dict) -> None:
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            total[key] = int(total.get(key, 0)) + int(usage.get(key, 0))
