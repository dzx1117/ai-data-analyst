"""沙箱子进程：一个长期存活的 Python 解释器。

由 :mod:`app.sandbox` 启动，不是给人直接用的。

协议（均为 JSON 行）：
    父 → 子  {"type": "init", "id": 0, "path": "...", "workdir": "...", "nonce": "..."}
              {"type": "run",  "id": 7, "code": "..."}
              {"type": "exit"}
    子 → 父  <nonce>{"type": "ready", ...}
              <nonce>{"type": "run_result", "id": 7, ...}

子进程只有一条 stdout 通道，所以用户代码的 print 会被重定向到内存，
真正的协议行带 nonce 前缀，父进程忽略其余一切。
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import sys
import time
import traceback

MAX_STDOUT = 4000
MAX_TRACEBACK = 2500

# 让 worker 能 import 同目录的 helper（-P 下脚本目录不会自动进 sys.path）
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

_chart_seq = 0
_network_blocked = False


# --------------------------------------------------------------------------
# 环境准备
# --------------------------------------------------------------------------
def _block_network() -> None:
    """把 socket 换成抛异常的函数。

    这不是安全边界（ctypes / _socket 仍可绕过），只防"模型顺手写了个请求"这类事故。
    """
    global _network_blocked
    if _network_blocked:
        return
    import socket

    def _deny(*_args, **_kwargs):
        raise OSError("沙箱内禁止网络访问")

    socket.socket = _deny  # type: ignore[assignment]
    socket.create_connection = _deny  # type: ignore[assignment]
    socket.create_server = _deny  # type: ignore[assignment]
    _network_blocked = True


def _make_namespace(sources: list[tuple[str, str]]) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    # 中文字体：Windows 用 SimHei，Linux 退到 Noto/DejaVu（会显示成方框但不会崩）
    plt.rcParams["font.sans-serif"] = [
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    from loaders import load_tables  # 与 app/loaders.py 同一个实现

    tables = load_tables([(name, path) for name, path in sources])
    if not tables:
        raise ValueError("没有可读取的表格")
    df = next(iter(tables.values()))

    ns: dict = {
        "__name__": "__agent__",
        "__builtins__": __builtins__,
        "df": df,
        "tables": tables,
        "pd": pd,
        "np": np,
        "plt": plt,
    }
    return ns


def _init_sources(message: dict) -> list[tuple[str, str]]:
    """init 消息里的数据来源；兼容旧客户端的 path / csv 字段。"""
    raw = message.get("tables")
    if not raw:
        return [
            (
                str(message.get("name") or "table"),
                message.get("path") or message["csv"],
            )
        ]
    sources: list[tuple[str, str]] = []
    for item in raw:
        if isinstance(item, dict):
            sources.append((str(item.get("name") or "table"), item["path"]))
        else:
            name, path = item
            sources.append((str(name), path))
    return sources


# --------------------------------------------------------------------------
# 执行
# --------------------------------------------------------------------------
def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [省略 {len(text) - limit} 字符] ...\n{text[-half:]}"


def _format_traceback(exc: BaseException) -> str:
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return _truncate(text, MAX_TRACEBACK)


def _save_figures(workdir: str) -> list[str]:
    """把当前所有打开的 matplotlib 图存成 PNG 并关掉。"""
    global _chart_seq
    saved: list[str] = []
    try:
        import matplotlib.pyplot as plt

        numbers = list(plt.get_fignums())
    except Exception:
        return saved

    for number in numbers:
        try:
            fig = plt.figure(number)
            _chart_seq += 1
            name = f"chart_{int(time.time() * 1_000_000) % 10**12}_{_chart_seq}.png"
            fig.savefig(os.path.join(workdir, name), dpi=110, bbox_inches="tight")
            saved.append(name)
        except Exception:
            pass
        finally:
            try:
                plt.close(number)
            except Exception:
                pass
    return saved


def _manifest(ns: dict) -> dict[str, str]:
    """当前命名空间的变量清单，让模型知道上一步留下了什么。"""
    listing: dict[str, str] = {}
    for name, value in ns.items():
        if name.startswith("_") or name in {"pd", "np", "plt"}:
            continue
        try:
            module = type(value).__module__ or ""
            if module.split(".")[0] in {"pandas", "numpy"} and hasattr(value, "shape"):
                listing[name] = f"{type(value).__name__}{tuple(value.shape)}"
            elif isinstance(value, (list, tuple, set, dict)):
                listing[name] = f"{type(value).__name__}(len={len(value)})"
            elif isinstance(value, (str, int, float, bool)) or value is None:
                text = repr(value)
                listing[name] = text if len(text) <= 60 else text[:57] + "..."
            elif module == "builtins":
                listing[name] = type(value).__name__
        except Exception:
            listing[name] = "<?>"
    return listing


def _run(code: str, ns: dict, workdir: str) -> dict:
    _block_network()

    out, err = io.StringIO(), io.StringIO()
    started = time.perf_counter()
    result_repr = ""
    error = None
    error_type = None

    # 用户代码调用 input() 会读到协议管道，必须挡住
    saved_stdin = sys.stdin
    sys.stdin = io.StringIO("")

    try:
        tree = ast.parse(code, filename="<agent>", mode="exec")
        tail = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            tail = ast.Expression(tree.body.pop().value)
            ast.fix_missing_locations(tail)

        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            exec(compile(tree, "<agent>", "exec"), ns)
            if tail is not None:
                value = eval(compile(tail, "<agent>", "eval"), ns)
                if value is not None:
                    result_repr = repr(value)
    except BaseException as exc:  # SystemExit / KeyboardInterrupt 也要接住
        error_type = type(exc).__name__
        error = _format_traceback(exc)
    finally:
        sys.stdin = saved_stdin

    duration_ms = int((time.perf_counter() - started) * 1000)
    charts = _save_figures(workdir)

    stdout = _truncate(out.getvalue(), MAX_STDOUT)
    stderr = _truncate(err.getvalue(), MAX_STDOUT)
    if stderr.strip():
        stdout = (stdout + ("\n" if stdout.strip() else "") + "[stderr]\n" + stderr).strip()

    return {
        "type": "run_result",
        "ok": error is None,
        "stdout": stdout,
        "result_repr": _truncate(result_repr, MAX_STDOUT),
        "error": error,
        "error_type": error_type,
        "charts": charts,
        "variables": _manifest(ns),
        "duration_ms": duration_ms,
    }


# --------------------------------------------------------------------------
# 主循环
# --------------------------------------------------------------------------
def _emit(stream, nonce: str, payload: dict) -> None:
    stream.write(nonce + json.dumps(payload, ensure_ascii=False) + "\n")
    stream.flush()


def main() -> int:
    proto_in = sys.stdin
    proto_out = sys.stdout

    nonce: str | None = None
    ns: dict | None = None
    workdir: str | None = None

    while True:
        line = proto_in.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue

        kind = message.get("type")
        msg_id = message.get("id")

        if kind == "init":
            nonce = message["nonce"]
            workdir = message["workdir"]
            os.makedirs(workdir, exist_ok=True)
            os.chdir(workdir)
            try:
                ns = _make_namespace(_init_sources(message))
            except BaseException as exc:
                _emit(
                    proto_out,
                    nonce,
                    {
                        "type": "ready",
                        "id": msg_id,
                        "ok": False,
                        "error": _format_traceback(exc),
                    },
                )
                continue
            _emit(
                proto_out,
                nonce,
                {
                    "type": "ready",
                    "id": msg_id,
                    "ok": True,
                    "rows": int(len(ns["df"])),
                    "columns": int(ns["df"].shape[1]),
                    "tables": {
                        name: [int(len(frame)), int(frame.shape[1])]
                        for name, frame in ns["tables"].items()
                    },
                },
            )

        elif kind == "run":
            if ns is None or workdir is None or nonce is None:
                if nonce:
                    _emit(
                        proto_out,
                        nonce,
                        {
                            "type": "run_result",
                            "id": msg_id,
                            "ok": False,
                            "stdout": "",
                            "result_repr": "",
                            "error": "解释器未初始化",
                            "error_type": "RuntimeError",
                            "charts": [],
                            "variables": {},
                            "duration_ms": 0,
                        },
                    )
                continue
            result = _run(message.get("code", ""), ns, workdir)
            result["id"] = msg_id
            _emit(proto_out, nonce, result)

        elif kind == "exit":
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())
