"""Agent 运行过程中用到的数据结构。

一次 ``ask()`` 产出一个 :class:`AgentResult`，里面按顺序记录每一步
的模型回复、执行的代码、执行结果和耗时。UI、评测、调试都读这个结构。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class ErrorKind(str, Enum):
    """终止原因。评测时的错误分布按这个分类统计。"""

    NONE = "none"              # 答出来了
    NO_ANSWER = "no_answer"    # 走完步数也没给出 FINAL_ANSWER
    PARSE = "parse"            # 模型既没给代码也没给答案
    TIMEOUT = "timeout"        # 某一步执行超时
    STUCK = "stuck"            # 反复提交同一段代码
    MAX_STEPS = "max_steps"    # 步数耗尽
    LLM_ERROR = "llm_error"    # 接口报错
    SANDBOX = "sandbox"        # 沙箱起不来 / 数据读不进来
    VISION = "vision"          # 图片理解失败 / 未配置视觉模型


@dataclass
class StepResult:
    """一段代码在沙箱里跑完的结果。"""

    ok: bool
    stdout: str = ""
    result_repr: str = ""      # 最后一个表达式的 repr
    error: str | None = None   # traceback（已截断）
    error_type: str | None = None
    charts: list[str] = field(default_factory=list)
    variables: dict[str, str] = field(default_factory=dict)
    duration_ms: int = 0
    restarted: bool = False    # 解释器是否因为超时/崩溃被重建过

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AgentStep:
    """Agent 的一步：模型说了什么、跑了什么。"""

    index: int
    thought: str = ""          # 去掉代码块后的模型文本
    code: str = ""
    result: StepResult | None = None
    llm_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    note: str = ""             # 内部标记，如 repair / repeat

    def to_dict(self) -> dict:
        data = asdict(self)
        data["result"] = self.result.to_dict() if self.result else None
        return data


@dataclass
class AgentResult:
    question: str
    answer: str | None
    steps: list[AgentStep] = field(default_factory=list)
    error_kind: ErrorKind = ErrorKind.NONE
    charts: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    total_ms: int = 0
    stop_reason: str = ""
    run_dir: str = ""

    @property
    def succeeded(self) -> bool:
        return self.answer is not None

    @property
    def execution_errors(self) -> int:
        """执行报错的步数 —— 自纠错率的分子来源。"""
        return sum(1 for s in self.steps if s.result is not None and not s.result.ok)

    @property
    def model_calls(self) -> int:
        return sum(1 for s in self.steps if s.llm_ms > 0)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "error_kind": self.error_kind.value,
            "charts": self.charts,
            "usage": self.usage,
            "total_ms": self.total_ms,
            "stop_reason": self.stop_reason,
            "run_dir": self.run_dir,
            "steps": [s.to_dict() for s in self.steps],
        }
