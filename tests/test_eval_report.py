"""评测汇总逻辑的测试（不需要真实模型）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from run_eval import summarize, to_markdown, wilson_interval  # noqa: E402


def make_row(qid, passed, steps=1, errors=0, kind="none", split="dev", ms=1000):
    return {
        "id": qid,
        "split": split,
        "question": "q",
        "answer": "x" if passed else None,
        "expected": "x",
        "passed": passed,
        "steps": steps,
        "exec_errors": errors,
        "error_kind": kind if not passed else "none",
        "stop_reason": "final_answer",
        "wall_ms": ms,
        "llm_ms": ms // 2,
        "exec_ms": ms // 4,
        "tokens": 100,
    }


def test_wilson_interval_shrinks_with_sample_size():
    small = wilson_interval(8, 10)
    large = wilson_interval(80, 100)
    assert (small[1] - small[0]) > (large[1] - large[0])


def test_wilson_interval_is_bounded():
    low, high = wilson_interval(10, 10)
    assert 0.0 <= low <= high <= 1.0
    assert high == 1.0 or high > 0.9


def test_summary_counts_and_rates():
    rows = [
        make_row("a", True),
        make_row("b", True),
        make_row("c", False, steps=4, errors=2, kind="max_steps"),
        make_row("d", False, steps=3, errors=1, kind="stuck"),
    ]
    report = summarize(rows, {"agent": "test", "model": "m", "max_steps": 8, "timestamp": "t"})

    assert report["n"] == 4
    assert report["correct"] == 2
    assert report["accuracy"] == 0.5
    # 两题有执行报错，都没有救回来
    assert report["questions_with_exec_error"] == 2
    assert report["recovery_rate"] == 0.0
    assert report["outcome_counts"]["correct"] == 2
    assert report["outcome_counts"]["max_steps"] == 1


def test_recovery_rate_when_error_is_fixed():
    rows = [
        make_row("a", True, steps=3, errors=1),
        make_row("b", False, steps=2, errors=1, kind="stuck"),
    ]
    report = summarize(rows, {"agent": "test", "model": "m", "max_steps": 8, "timestamp": "t"})
    assert report["questions_with_exec_error"] == 2
    assert report["recovered_after_error"] == 1
    assert report["recovery_rate"] == 0.5


def test_by_split_blocks():
    rows = [make_row("a", True, split="dev"), make_row("b", False, split="holdout")]
    report = summarize(rows, {"agent": "test", "model": "m", "max_steps": 8, "timestamp": "t"})
    assert report["by_split"]["dev"]["n"] == 1
    assert report["by_split"]["dev"]["accuracy"] == 1.0
    assert report["by_split"]["holdout"]["accuracy"] == 0.0


def test_markdown_renders():
    rows = [make_row("a", True)]
    report = summarize(rows, {"agent": "test", "model": "m", "max_steps": 8, "timestamp": "t"})
    text = to_markdown(report)
    assert "评测报告" in text
    assert "100.0%" in text
