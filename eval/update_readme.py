"""把最新一次评测结果写进 README 的 RESULTS 区块。

表格由真实报告生成，不手敲——这样 README 里的数字永远和
``eval/results/`` 里的报告对得上。

    python eval/update_readme.py
"""

from __future__ import annotations

import argparse
import json
import sys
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


def latest_reports(results_dir: Path) -> dict[str, dict]:
    """每种方案取时间最新的那份报告。"""
    best: dict[str, tuple[str, dict]] = {}
    for path in results_dir.glob("report_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        kind = data.get("meta", {}).get("baseline", "none")
        stamp = data.get("meta", {}).get("timestamp", "")
        if kind not in best or stamp > best[kind][0]:
            best[kind] = (stamp, data)
    return {kind: data for kind, (_stamp, data) in best.items()}


def _row(label: str, report: dict) -> str:
    low, high = report["ci95"]
    return (
        f"| {label} | **{report['accuracy'] * 100:.1f}%** "
        f"| {report['correct']}/{report['n']} "
        f"| {low * 100:.1f}%–{high * 100:.1f}% "
        f"| {report['mean_steps']} "
        f"| {report['latency_ms']['median'] / 1000:.1f} s |"
    )


def build_block(reports: dict[str, dict]) -> str:
    if not reports:
        return (
            "_还没有评测数据。运行 `python eval/run_eval.py` 后执行 "
            "`python eval/update_readme.py` 生成。_"
        )

    order = sorted(reports, key=lambda k: AGENTS.get(k, (k, 9))[1])

    lines = [
        f"评测集：{reports[order[0]]['n']} 道题，模型 `{reports[order[0]]['meta']['model']}`，"
        f"步数上限 {reports[order[0]]['meta']['max_steps']}。",
        "",
        "| 方案 | 准确率 | 答对 | 95% CI | 平均步数 | 中位延迟 |",
        "|---|---|---|---|---|---|",
    ]
    for kind in order:
        report = reports[kind]
        lines.append(_row(AGENTS.get(kind, (kind, 9))[0], report))

    main = reports.get("none")
    if main:
        splits = main.get("by_split", {})
        dev, hold = splits.get("dev", {}), splits.get("holdout", {})
        if dev.get("n") and hold.get("n"):
            lines.append("")
            lines.append(
                f"分题集：dev {dev['correct']}/{dev['n']}（{dev['accuracy'] * 100:.1f}%），"
                f"holdout {hold['correct']}/{hold['n']}（{hold['accuracy'] * 100:.1f}%）。"
            )
        if main.get("recovery_rate") is not None:
            lines.append(
                f"自纠错：{main['questions_with_exec_error']} 道题出现过执行报错，"
                f"其中 {main['recovered_after_error']} 道最终答对"
                f"（修复率 {main['recovery_rate'] * 100:.1f}%）。"
            )

        if "single_shot" in reports:
            delta = (main["accuracy"] - reports["single_shot"]["accuracy"]) * 100
            lines.append("")
            lines.append(f"完整 Agent 相比单次执行：**{delta:+.1f} 个百分点**。")
        if "direct" in reports:
            delta = (reports["single_shot"]["accuracy"] - reports["direct"]["accuracy"]) * 100 \
                if "single_shot" in reports else None
            if delta is not None:
                lines.append(f"单次执行相比直接回答（即代码执行的贡献）：**{delta:+.1f} 个百分点**。")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    args = parser.parse_args()

    reports = latest_reports(args.results_dir)
    block = build_block(reports)

    text = args.readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        print(f"README 里找不到 {START} / {END} 标记")
        return 1

    head, rest = text.split(START, 1)
    _middle, tail = rest.split(END, 1)
    args.readme.write_text(f"{head}{START}\n\n{block}\n\n{END}{tail}", encoding="utf-8")

    print(f"已更新 {args.readme}（来源：{', '.join(sorted(reports)) or '无报告'}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
