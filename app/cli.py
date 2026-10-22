"""命令行入口。

    python -m app.cli ask orders.csv "哪个城市销售额最高？"
    python -m app.cli ask orders.xlsx "退款率是多少？"
    python -m app.cli serve --port 8000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent import DataAnalystAgent
from .config import load_settings
from .loaders import describe_formats, is_image, is_supported
from .llm import DeepSeekLLM, describe


def _print_result(result) -> None:
    for step in result.steps:
        status = "—"
        if step.result is not None:
            status = "ok" if step.result.ok else f"失败({step.result.error_type})"
        print(f"\n[步骤 {step.index}] {status}  {step.llm_ms} ms")
        if step.code:
            for line in step.code.splitlines():
                print(f"    │ {line}")
        if step.result is not None:
            if step.result.stdout.strip():
                for line in step.result.stdout.strip().splitlines():
                    print(f"    → {line}")
            if step.result.error:
                tail = step.result.error.strip().splitlines()[-1]
                print(f"    ! {tail}")

    print("\n" + "=" * 60)
    if result.answer is not None:
        print(f"答案: {result.answer}")
    else:
        print(f"没得出答案（{result.error_kind.value}: {result.stop_reason}）")
    print(f"耗时 {result.total_ms} ms，{len(result.steps)} 步，"
          f"{result.usage.get('total_tokens', 0)} tokens")
    if result.charts:
        print("图表:")
        for name in result.charts:
            print(f"  {Path(result.run_dir) / name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ai-data-analyst", description="数据分析 Agent")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="对一份或多份表格文件、或一张图片提问")
    ask.add_argument(
        "data",
        type=Path,
        help=(
            f"数据文件、包含表格文件的目录（{describe_formats()}），或图片（PNG / JPG）"
        ),
    )
    ask.add_argument("question")
    ask.add_argument(
        "--with",
        dest="with_files",
        type=Path,
        action="append",
        default=[],
        metavar="FILE",
        help="再带上一份表格，可重复；多表在代码里通过 tables 字典访问",
    )
    ask.add_argument("--max-steps", type=int, default=0)

    serve = sub.add_parser("serve", help="启动 Web 界面")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    settings = load_settings()

    if args.command == "serve":
        import uvicorn

        print(f"启动服务 {describe(settings)}")
        uvicorn.run("server.main:app", host=args.host, port=args.port, reload=False)
        return 0

    paths = [args.data, *args.with_files]
    for path in paths:
        if not path.exists():
            print(f"找不到文件或目录: {path}")
            return 1
        if path.is_file() and not is_image(path) and not is_supported(path):
            print(
                f"不支持 {path.suffix or '无扩展名'} 文件；"
                f"支持：{describe_formats()}，以及图片 PNG / JPG / WEBP / BMP"
            )
            return 1

    image = len(paths) == 1 and is_image(args.data)
    if not image and any(is_image(path) for path in paths):
        print("图片只能单独提问，不能和表格文件一起传。")
        return 1
    if image and not settings.has_vision_key:
        print("图片需要视觉模型：请在 .env 里配置 VISION_API_KEY。")
        return 1
    if not settings.has_api_key:
        print("没有配置 DEEPSEEK_API_KEY。请把 .env.example 复制成 .env 并填写密钥。")
        return 1

    agent = DataAnalystAgent(DeepSeekLLM(settings), settings)
    runner = agent.ask_image if image else agent.ask
    data = args.data if len(paths) == 1 else paths
    result = runner(args.question, data, max_steps=args.max_steps or None)
    _print_result(result)
    return 0 if result.answer is not None else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
