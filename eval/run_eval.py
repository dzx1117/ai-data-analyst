"""跑评测，输出准确率报告。

    python eval/run_eval.py                       # 完整 Agent，全部题目
    python eval/run_eval.py --limit 5             # 冒烟测试
    python eval/run_eval.py --baseline direct     # 直接回答基线
    python eval/run_eval.py --split holdout       # 只看留出集
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for path in (str(ROOT), str(HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)

from baselines import run_direct, run_single_shot     # noqa: E402
from scoring import check                             # noqa: E402

from app.agent import DataAnalystAgent                # noqa: E402
from app.config import load_settings                  # noqa: E402
from app.llm import DeepSeekLLM                       # noqa: E402
from app.profile import build_profile, read_csv_flexible  # noqa: E402


# ---------------------------------------------------------------------------
# 统计工具
# ---------------------------------------------------------------------------
def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% 置信区间。小样本下比正态近似可靠得多。"""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * q)))
    return ordered[index]


# ---------------------------------------------------------------------------
# 单题执行
# ---------------------------------------------------------------------------
def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run_agent_question(agent: DataAnalystAgent, question: dict, data_path: Path, max_steps: int) -> dict:
    started = time.perf_counter()
    try:
        result = agent.ask(question["question"], data_path, max_steps=max_steps)
    except Exception:
        return {
            "id": question["id"],
            "split": question["split"],
            "question": question["question"],
            "answer": None,
            "expected": question["expected"],
            "passed": False,
            "steps": 0,
            "exec_errors": 0,
            "error_kind": "exception",
            "stop_reason": traceback.format_exc(limit=3),
            "wall_ms": int((time.perf_counter() - started) * 1000),
            "llm_ms": 0,
            "exec_ms": 0,
            "tokens": 0,
        }

    passed = check(result.answer, question["expected"], question["answer_type"], question.get("tol", 0.0))
    return {
        "id": question["id"],
        "split": question["split"],
        "question": question["question"],
        "answer": result.answer,
        "expected": question["expected"],
        "passed": passed,
        "steps": len(result.steps),
        "exec_errors": result.execution_errors,
        "error_kind": result.error_kind.value,
        "stop_reason": result.stop_reason,
        "wall_ms": result.total_ms,
        "llm_ms": sum(s.llm_ms for s in result.steps),
        "exec_ms": sum(s.result.duration_ms for s in result.steps if s.result),
        "tokens": int(result.usage.get("total_tokens", 0)),
    }


def run_baseline_question(
    kind: str,
    llm,
    profile: str,
    question: dict,
    data_path: Path,
    timeout: float = 20.0,
) -> dict:
    started = time.perf_counter()
    try:
        if kind == "direct":
            answer, tokens, exec_errors = run_direct(llm, profile, question["question"])
        else:
            # 和 Agent 用同一个执行超时，否则基线会靠"跑更久"占便宜
            answer, tokens, exec_errors = run_single_shot(
                llm, profile, question["question"], data_path, timeout=timeout
            )
        error_kind = "none" if answer else "no_answer"
    except Exception as exc:
        answer, tokens, exec_errors, error_kind = None, 0, 0, f"exception: {exc}"

    passed = check(answer, question["expected"], question["answer_type"], question.get("tol", 0.0))
    return {
        "id": question["id"],
        "split": question["split"],
        "question": question["question"],
        "answer": answer,
        "expected": question["expected"],
        "passed": passed,
        "steps": 1,
        "exec_errors": exec_errors,
        "error_kind": error_kind,
        "stop_reason": kind,
        "wall_ms": int((time.perf_counter() - started) * 1000),
        "llm_ms": int((time.perf_counter() - started) * 1000),
        "exec_ms": 0,
        "tokens": tokens,
    }


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def summarize(rows: list[dict], meta: dict) -> dict:
    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    low, high = wilson_interval(passed, total)

    with_errors = [r for r in rows if r["exec_errors"] > 0]
    recovered = [r for r in with_errors if r["passed"]]

    first_pass = sum(1 for r in rows if r["passed"] and r["exec_errors"] == 0)

    error_counts: dict[str, int] = {}
    for row in rows:
        key = row["error_kind"] if not row["passed"] else "correct"
        error_counts[key] = error_counts.get(key, 0) + 1

    wall = [r["wall_ms"] for r in rows]

    def block(subset: list[dict]) -> dict:
        if not subset:
            return {"n": 0, "accuracy": 0.0}
        good = sum(1 for r in subset if r["passed"])
        lo, hi = wilson_interval(good, len(subset))
        return {
            "n": len(subset),
            "correct": good,
            "accuracy": round(good / len(subset), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }

    return {
        "meta": meta,
        "n": total,
        "correct": passed,
        "accuracy": round(passed / total, 4) if total else 0.0,
        "ci95": [round(low, 4), round(high, 4)],
        "first_pass": first_pass,
        "first_pass_rate": round(first_pass / total, 4) if total else 0.0,
        "questions_with_exec_error": len(with_errors),
        "recovered_after_error": len(recovered),
        "recovery_rate": round(len(recovered) / len(with_errors), 4) if with_errors else None,
        "mean_steps": round(sum(r["steps"] for r in rows) / total, 2) if total else 0.0,
        "mean_exec_errors": round(sum(r["exec_errors"] for r in rows) / total, 2) if total else 0.0,
        "latency_ms": {
            "mean": int(sum(wall) / total) if total else 0,
            "median": int(percentile(wall, 0.50)),
            "p95": int(percentile(wall, 0.95)),
        },
        "time_split_ms": {
            "llm_mean": int(sum(r["llm_ms"] for r in rows) / total) if total else 0,
            "exec_mean": int(sum(r["exec_ms"] for r in rows) / total) if total else 0,
        },
        "tokens": {
            "total": sum(r["tokens"] for r in rows),
            "mean": round(sum(r["tokens"] for r in rows) / total, 1) if total else 0,
        },
        "outcome_counts": dict(sorted(error_counts.items(), key=lambda kv: -kv[1])),
        "by_split": {split: block([r for r in rows if r["split"] == split]) for split in ("dev", "holdout")},
    }


def to_markdown(report: dict) -> str:
    meta = report["meta"]
    low, high = report["ci95"]
    lines = [
        f"# 评测报告（{meta['agent']}）",
        "",
        f"- 模型：`{meta['model']}`",
        f"- 时间：{meta['timestamp']}",
        f"- 题目：{report['n']} 道，步数上限 {meta['max_steps']}",
        "",
        "## 总体",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 最终准确率 | **{report['accuracy'] * 100:.1f}%** "
        f"（{report['correct']}/{report['n']}，95% CI {low * 100:.1f}%–{high * 100:.1f}%） |",
        f"| 一次通过率（零执行报错且答对） | {report['first_pass_rate'] * 100:.1f}% |",
        f"| 出现过执行报错的题 | {report['questions_with_exec_error']} |",
        f"| 报错后修复率 | "
        + (f"{report['recovery_rate'] * 100:.1f}%" if report["recovery_rate"] is not None else "—")
        + " |",
        f"| 平均步数 | {report['mean_steps']} |",
        f"| 平均执行报错次数 | {report['mean_exec_errors']} |",
        f"| 延迟 中位 / P95 | {report['latency_ms']['median']} ms / {report['latency_ms']['p95']} ms |",
        f"| 其中 LLM / 执行（均值） | {report['time_split_ms']['llm_mean']} ms / "
        f"{report['time_split_ms']['exec_mean']} ms |",
        f"| 平均 token | {report['tokens']['mean']} |",
        "",
        "## 分题集",
        "",
        "| 题集 | 题数 | 答对 | 准确率 | 95% CI |",
        "|---|---|---|---|---|",
    ]
    for split, stats in report["by_split"].items():
        if stats["n"] == 0:
            continue
        lines.append(
            f"| {split} | {stats['n']} | {stats['correct']} | "
            f"{stats['accuracy'] * 100:.1f}% | "
            f"{stats['ci95'][0] * 100:.1f}%–{stats['ci95'][1] * 100:.1f}% |"
        )

    lines += ["", "## 结果分布", "", "| 类别 | 数量 |", "|---|---|"]
    for kind, count in report["outcome_counts"].items():
        lines.append(f"| {kind} | {count} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    # Windows 控制台默认是 GBK，遇到 ✓ 之类的字符会直接抛 UnicodeEncodeError
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(description="运行数据分析 Agent 评测")
    parser.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    parser.add_argument(
        "--dataset", type=Path, default=HERE / "datasets" / "orders.csv"
    )
    parser.add_argument("--split", choices=["all", "dev", "holdout"], default="all")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题")
    parser.add_argument("--max-steps", type=int, default=0, help="覆盖 AGENT_MAX_STEPS")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--model", default="", help="覆盖 DEEPSEEK_MODEL")
    parser.add_argument(
        "--tag",
        default="clean",
        help="给报告打标签，用来区分不同数据集（如 dirty），不参与评测逻辑",
    )
    parser.add_argument(
        "--baseline",
        choices=["none", "direct", "single_shot"],
        default="none",
        help="改为跑对照基线，而不是完整 Agent",
    )
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()

    if not args.dataset.exists():
        print(f"找不到数据集 {args.dataset}，先生成：python eval/make_dataset.py")
        return 1
    if not args.questions.exists():
        print(f"找不到题集 {args.questions}，先生成：python eval/build_questions.py")
        return 1

    settings = load_settings()
    if not settings.has_api_key:
        print("没有配置 DEEPSEEK_API_KEY，无法调用模型。请先创建 .env。")
        return 1
    if args.model:
        settings = replace(settings, model=args.model)

    max_steps = args.max_steps or settings.max_steps

    questions = load_questions(args.questions)
    if args.split != "all":
        questions = [q for q in questions if q["split"] == args.split]
    if args.limit:
        questions = questions[: args.limit]

    profile = build_profile(read_csv_flexible(args.dataset))
    llm = DeepSeekLLM(settings)

    agent_name = {
        "none": "完整 Agent（代码执行 + 自纠错）",
        "direct": "基线：直接回答（无执行）",
        "single_shot": "基线：单次执行（不重试）",
    }[args.baseline]

    print(
        f"模型 {settings.model}，{agent_name}，{len(questions)} 题，"
        f"并发 {args.concurrency}，数据集 [{args.tag}]"
    )

    started = time.perf_counter()
    rows: list[dict] = []

    def work(question: dict) -> dict:
        if args.baseline == "none":
            # 每题一个 agent 实例（内含独立沙箱），互不影响
            agent = DataAnalystAgent(llm, settings)
            return run_agent_question(agent, question, args.dataset, max_steps)
        return run_baseline_question(
            args.baseline, llm, profile, question, args.dataset, settings.exec_timeout
        )

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futures = {pool.submit(work, q): q for q in questions}
        for done, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            mark = "PASS" if row["passed"] else "FAIL"
            print(
                f"[{done:>3}/{len(questions)}] {mark} {row['id']} "
                f"({row['steps']} 步, {row['wall_ms']} ms) {row['question'][:34]}"
            )

    rows.sort(key=lambda r: r["id"])
    meta = {
        "agent": agent_name,
        "baseline": args.baseline,
        "tag": args.tag,
        "model": settings.model,
        "max_steps": max_steps,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "concurrency": args.concurrency,
        "elapsed_s": round(time.perf_counter() - started, 1),
        "dataset": str(args.dataset),
        "questions": str(args.questions),
    }
    report = summarize(rows, meta)
    report["rows"] = rows

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    suffix = args.baseline if args.baseline != "none" else "agent"
    stem = f"{suffix}_{args.tag}" if args.tag != "clean" else suffix
    json_path = args.out_dir / f"report_{stem}_{stamp}.json"
    md_path = args.out_dir / f"report_{stem}_{stamp}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")

    print()
    print(to_markdown(report))
    print(f"已写入 {json_path}")
    print(f"已写入 {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
