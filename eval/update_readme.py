"""把评测结果写进 README 和 docs/results.md。

同一配置跑过多次时按"每次作答"合并统计——模型输出有随机性，
单次运行的准确率波动可能有好几个百分点，只报一次容易误导。
每次运行的明细会写进 ``docs/results.md``。

表格由真实报告生成，不手敲——这样文档里的数字永远和
``eval/results/`` 里的报告对得上。

    python eval/update_readme.py
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

START = "<!-- RESULTS -->"
END = "<!-- /RESULTS -->"

AGENTS = {
    "none": ("完整 Agent（代码执行 + 自纠错）", 0),
    "single_shot": ("基线 · 单次执行（不重试）", 1),
    "direct": ("基线 · 直接回答（不执行代码）", 2),
}

TAGS = {
    "clean": ("干净数据", "make_dataset.py 生成的 5000 行订单，类型规整、无重复"),
    "dirty": ("脏数据", "同一份数据导出成「Excel 另存过」的样子：金额是文本、时间混格式、"
                       "城市带空格、退款有六种写法、含重复行"),
}


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% 置信区间（与 run_eval.py 里的实现一致）。"""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


# ---------------------------------------------------------------------------
# 读取与合并
# ---------------------------------------------------------------------------
def load_reports(results_dir: Path) -> list[dict]:
    reports: list[dict] = []
    for path in results_dir.glob("report_*.json"):
        try:
            reports.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return reports


def _signature(report: dict) -> tuple:
    meta = report.get("meta", {})
    return (
        report.get("n"),
        meta.get("questions"),
        meta.get("dataset"),
        meta.get("model"),
        meta.get("max_steps"),
    )


def group_runs(reports: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """按 (数据集标记, 方案) 分组，并只保留同题同模型的可比运行。"""
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for report in reports:
        meta = report.get("meta", {})
        grouped[(meta.get("tag", "clean"), meta.get("baseline", "none"))].append(report)

    comparable: dict[tuple[str, str], list[dict]] = {}
    for key, runs in grouped.items():
        runs.sort(key=lambda r: r.get("meta", {}).get("timestamp", ""))
        signature = _signature(runs[-1])
        same = [r for r in runs if _signature(r) == signature]
        # 同一时间戳只保留一条
        seen: set[str] = set()
        unique = []
        for report in same:
            stamp = report.get("meta", {}).get("timestamp", "")
            if stamp not in seen:
                seen.add(stamp)
                unique.append(report)
        comparable[key] = unique
    return comparable


def _rate(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0


def aggregate(runs: list[dict]) -> dict:
    """把多次运行合并成一份"每次作答"口径的报告。"""
    latest = runs[-1]
    total_n = sum(r["n"] for r in runs)
    correct = sum(r["correct"] for r in runs)
    low, high = wilson_interval(correct, total_n)

    def weighted(field: str) -> float:
        return sum(r[field] * r["n"] for r in runs) / total_n if total_n else 0.0

    errors = sum(r["questions_with_exec_error"] for r in runs)
    recovered = sum(r["recovered_after_error"] for r in runs)

    outcomes: dict[str, int] = defaultdict(int)
    for report in runs:
        for kind, count in report["outcome_counts"].items():
            outcomes[kind] += count

    by_split: dict[str, dict] = {}
    for split in ("dev", "holdout"):
        blocks = [r["by_split"].get(split, {}) for r in runs]
        n = sum(b.get("n", 0) for b in blocks)
        good = sum(b.get("correct", 0) for b in blocks)
        if n:
            lo, hi = wilson_interval(good, n)
            by_split[split] = {
                "n": n,
                "correct": good,
                "accuracy": _rate(good, n),
                "ci95": [round(lo, 4), round(hi, 4)],
            }

    return {
        "meta": {**latest["meta"], "runs": len(runs)},
        "n": total_n,
        "correct": correct,
        "accuracy": _rate(correct, total_n),
        "ci95": [round(low, 4), round(high, 4)],
        "first_pass": sum(r["first_pass"] for r in runs),
        "first_pass_rate": _rate(sum(r["first_pass"] for r in runs), total_n),
        "questions_with_exec_error": errors,
        "recovered_after_error": recovered,
        "recovery_rate": _rate(recovered, errors) if errors else None,
        "mean_steps": round(weighted("mean_steps"), 2),
        "mean_exec_errors": round(weighted("mean_exec_errors"), 2),
        "latency_ms": {
            "median": int(sum(r["latency_ms"]["median"] for r in runs) / len(runs)),
            "p95": max(r["latency_ms"]["p95"] for r in runs),
        },
        "time_split_ms": {
            "llm_mean": int(sum(r["time_split_ms"]["llm_mean"] for r in runs) / len(runs)),
            "exec_mean": int(sum(r["time_split_ms"]["exec_mean"] for r in runs) / len(runs)),
        },
        "tokens": {
            "total": sum(r["tokens"]["total"] for r in runs),
            "mean": round(
                sum(r["tokens"]["mean"] * r["n"] for r in runs) / total_n, 1
            ),
        },
        "outcome_counts": dict(sorted(outcomes.items(), key=lambda kv: -kv[1])),
        "by_split": by_split,
        "runs": runs,
    }


def reports_by_dataset(reports_dir: Path) -> dict[tuple[str, str], dict]:
    return {
        key: aggregate(runs)
        for key, runs in group_runs(load_reports(reports_dir)).items()
    }


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------
def _row(label: str, report: dict) -> str:
    low, high = report["ci95"]
    return (
        f"| {label} | **{report['accuracy'] * 100:.1f}%** "
        f"| {report['correct']}/{report['n']} "
        f"| {low * 100:.1f}%–{high * 100:.1f}% "
        f"| {report['mean_steps']} "
        f"| {report['latency_ms']['median'] / 1000:.1f} s |"
    )


def _table(group: dict[str, dict]) -> list[str]:
    order = sorted(group, key=lambda k: AGENTS.get(k, (k, 9))[1])
    lines = [
        "| 方案 | 准确率 | 答对/作答次数 | 95% CI | 平均步数 | 中位延迟 |",
        "|---|---|---|---|---|---|",
    ]
    for kind in order:
        lines.append(_row(AGENTS.get(kind, (kind, 9))[0], group[kind]))
    return lines


def _notes(group: dict[str, dict]) -> list[str]:
    lines: list[str] = []
    main = group.get("none")
    if not main:
        return lines

    dev, hold = main["by_split"].get("dev", {}), main["by_split"].get("holdout", {})
    if dev.get("n") and hold.get("n"):
        lines.append(
            f"分题集（合并）：dev {dev['correct']}/{dev['n']}（{dev['accuracy'] * 100:.1f}%），"
            f"holdout {hold['correct']}/{hold['n']}（{hold['accuracy'] * 100:.1f}%）。"
        )

    if main.get("recovery_rate") is not None:
        lines.append(
            f"自纠错：{main['questions_with_exec_error']} 次作答出现过执行报错，"
            f"其中 {main['recovered_after_error']} 次最终答对"
            f"（修复率 {main['recovery_rate'] * 100:.1f}%）。"
        )
    else:
        lines.append("自纠错：没有出现执行报错，自纠错机制未被触发。")

    if "single_shot" in group:
        delta = (main["accuracy"] - group["single_shot"]["accuracy"]) * 100
        lines.append(f"完整 Agent 相比单次执行：**{delta:+.1f} 个百分点**。")
    if "direct" in group and "single_shot" in group:
        delta = (group["single_shot"]["accuracy"] - group["direct"]["accuracy"]) * 100
        lines.append(f"单次执行相比直接回答（即代码执行的贡献）：**{delta:+.1f} 个百分点**。")
    return lines


def build_block(results: dict[tuple[str, str], dict]) -> str:
    if not results:
        return (
            "_还没有评测数据。运行 `python eval/run_eval.py` 后执行 "
            "`python eval/update_readme.py` 生成。_"
        )

    grouped: dict[str, dict[str, dict]] = {}
    for (tag, kind), report in results.items():
        grouped.setdefault(tag, {})[kind] = report

    lines: list[str] = []
    for tag in ("clean", "dirty"):
        if tag not in grouped:
            continue
        title, description = TAGS.get(tag, (tag, ""))
        group = grouped[tag]
        sample = group[sorted(group, key=lambda k: AGENTS.get(k, (k, 9))[1])[0]]
        runs = sample["meta"]["runs"]
        lines += [
            f"**{title}**（{runs} 次运行合并，共 {sample['n']} 次作答；"
            f"模型 `{sample['meta']['model']}`，步数上限 {sample['meta']['max_steps']}）",
            "",
            f"> {description}",
            "",
        ]
        lines += _table(group)
        notes = _notes(group)
        if notes:
            lines.append("")
            lines += [f"- {note}" for note in notes]
        lines.append("")

    return "\n".join(lines).rstrip()


def build_docs(results: dict[tuple[str, str], dict]) -> str:
    lines = [
        "# 评测结果",
        "",
        "> 本页由 `python eval/update_readme.py` 从 `eval/results/` 里的报告生成，"
        "请不要手改。同一配置多次运行时按「每次作答」合并统计，下表底部列出每次运行的结果。",
        "",
    ]

    if not results:
        lines += ["_还没有评测数据。_", ""]
        return "\n".join(lines)

    for tag in ("clean", "dirty"):
        group = {kind: r for (t, kind), r in results.items() if t == tag}
        if not group:
            continue
        title, description = TAGS.get(tag, (tag, ""))
        sample = group["none"] if "none" in group else next(iter(group.values()))
        meta = sample["meta"]

        lines += [
            f"## {title}",
            "",
            description + "。",
            "",
            f"- 题数：{Path(str(meta.get('questions'))).name} 里的题目，"
            f"每题跑 {meta['runs']} 次（共 {sample['n']} 次作答）",
            f"- 模型：`{meta['model']}`，步数上限 {meta['max_steps']}",
            f"- 最近一次运行：{meta['timestamp']}",
            "",
            "| 方案 | 准确率 | 答对/作答次数 | 95% CI | 平均步数 | 平均 token | 中位延迟 |",
            "|---|---|---|---|---|---|---|",
        ]
        for kind in sorted(group, key=lambda k: AGENTS.get(k, (k, 9))[1]):
            report = group[kind]
            low, high = report["ci95"]
            lines.append(
                f"| {AGENTS.get(kind, (kind, 9))[0]} "
                f"| **{report['accuracy'] * 100:.1f}%** "
                f"| {report['correct']}/{report['n']} "
                f"| {low * 100:.1f}%–{high * 100:.1f}% "
                f"| {report['mean_steps']} "
                f"| {report['tokens']['mean']} "
                f"| {report['latency_ms']['median'] / 1000:.1f} s |"
            )

        lines += ["", "### 每次运行的准确率", "", "| 方案 | 各次运行 |", "|---|---|"]
        for kind in sorted(group, key=lambda k: AGENTS.get(k, (k, 9))[1]):
            detail = "、".join(
                f"{run['accuracy'] * 100:.1f}%（{run['correct']}/{run['n']}）"
                for run in group[kind]["runs"]
            )
            lines.append(f"| {AGENTS.get(kind, (kind, 9))[0]} | {detail} |")

        main = group.get("none")
        if main:
            lines += ["", "### 失败分布（合并）", "", "| 类别 | 数量 |", "|---|---|"]
            for kind, count in main["outcome_counts"].items():
                lines.append(f"| {kind} | {count} |")

            lines += ["", "### 分题集（合并）", "",
                      "| 题集 | 答对/作答次数 | 准确率 |", "|---|---|---|"]
            for split, stats in main["by_split"].items():
                lines.append(
                    f"| {split} | {stats['correct']}/{stats['n']} "
                    f"| {stats['accuracy'] * 100:.1f}% |"
                )

            lines += ["", "### 复现", "", "```bash"]
            if tag == "clean":
                lines += [
                    "python eval/make_dataset.py",
                    "python eval/build_questions.py",
                    "python eval/run_eval.py",
                    "python eval/run_eval.py --baseline single_shot",
                    "python eval/run_eval.py --baseline direct",
                ]
            else:
                lines += [
                    "python eval/make_dirty_dataset.py",
                    "python eval/build_dirty_questions.py",
                    "python eval/run_eval.py --tag dirty \\",
                    "  --dataset eval/datasets/orders_dirty.csv \\",
                    "  --questions eval/questions_dirty.jsonl",
                    "python eval/run_eval.py --tag dirty --baseline single_shot \\",
                    "  --dataset eval/datasets/orders_dirty.csv \\",
                    "  --questions eval/questions_dirty.jsonl",
                    "python eval/run_eval.py --tag dirty --baseline direct \\",
                    "  --dataset eval/datasets/orders_dirty.csv \\",
                    "  --questions eval/questions_dirty.jsonl",
                ]
            lines += ["```", ""]

    lines += [
        "## 怎么读这些数字",
        "",
        "- **95% 置信区间是 Wilson 区间**，按合并后的作答次数计算。题少的时候区间很宽，"
        "不要把小数点后的差异当真。",
        "- **合并多次运行**而不是只报最好的一次：模型输出有随机性，"
        "单次 17 题的运行之间可能差 4 道题。",
        "- **direct 基线**只调一次模型、不给执行能力，测的是「能不能凭记忆蒙对」。",
        "- **single_shot 基线**写一次代码、执行一次、转述一次，失败不重试，"
        "但允许在转述被拒绝时再问一次（不算重试执行）。",
        "- 干净数据上三条线里代码执行带来的提升最大；脏数据上才能看到"
        "「代码报错→看 traceback→改代码」的循环真正起作用。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--docs", type=Path, default=ROOT / "docs" / "results.md")
    args = parser.parse_args()

    results = reports_by_dataset(args.results_dir)
    if not results:
        # 报告是本地生成的、不入库。找不到报告时不要覆盖现有结论。
        print(f"{args.results_dir} 里没有评测报告，未修改任何文件。")
        print("先运行 python eval/run_eval.py（可选 --baseline 与 --tag dirty）。")
        return 1

    block = build_block(results)

    text = args.readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        print(f"README 里找不到 {START} / {END} 标记")
        return 1

    head, rest = text.split(START, 1)
    _middle, tail = rest.split(END, 1)
    args.readme.write_text(f"{head}{START}\n\n{block}\n\n{END}{tail}", encoding="utf-8")

    args.docs.parent.mkdir(parents=True, exist_ok=True)
    args.docs.write_text(build_docs(results), encoding="utf-8")

    print(f"已更新 {args.readme}")
    print(f"已更新 {args.docs}")
    for (tag, kind), report in sorted(results.items()):
        print(f"  {tag:5s} {kind:12s} {report['accuracy'] * 100:5.1f}%  "
              f"({report['correct']}/{report['n']}, {report['meta']['runs']} 次运行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
