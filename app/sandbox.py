"""代码执行沙箱（父进程一侧）。

**这不是安全沙箱。** 它隔离的是"故障"，不是"恶意代码"：
模型写出死循环、`sys.exit()`、联网请求这类良性事故不会拖垮主进程，
但一段蓄意逃逸的代码仍然可以读到文件系统。

隔离手段：
* 独立子进程 + 硬超时，超时后杀掉整棵进程树
* 子进程环境变量白名单（**API Key 不会被传进去**）
* 工作目录指向一次性临时目录
* socket 被替换成抛异常的函数（可绕过，仅防误操作）

真正的安全边界要靠容器（`--network none`、非 root、只读根文件系统）。
README 里对此有限制说明。
"""

from __future__ import annotations

import json
import os
import queue
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from .config import load_settings
from .loaders import resolve_sources
from .schema import StepResult

WORKER_PATH = Path(__file__).resolve().parent / "worker.py"

# 只把 Windows / POSIX 上解释器启动必需的环境变量传给子进程。
# DEEPSEEK_API_KEY 不在其中，也永远不该在。
_ENV_ALLOW = {
    "PATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "COMSPEC",
    "PATHEXT",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "APPDATA",
    "LOCALAPPDATA",
    "HOMEDRIVE",
    "HOMEPATH",
    "PROGRAMDATA",
    "ALLUSERSPROFILE",
    "LD_LIBRARY_PATH",
    "LANG",
    "LC_ALL",
}


def scrubbed_env() -> dict[str, str]:
    env = {k: os.environ[k] for k in _ENV_ALLOW if k in os.environ}
    env.update(
        {
            "MPLBACKEND": "Agg",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return env


def new_run_dir(prefix: str = "run") -> Path:
    """一次性工作目录，放在系统临时目录下（保持 ASCII 路径）。"""
    base = Path(tempfile.gettempdir()) / "ai-data-analyst-runs"
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{prefix}_{uuid.uuid4().hex[:12]}"
    path.mkdir(parents=True, exist_ok=True)
    return path


class LocalSandbox:
    """每个问题一个长期存活的 worker 进程。

    状态（模型上一步定义的变量）在步骤之间保留，这正是 CodeAgent 的前提；
    换问题时必须新开一个实例，否则上一题的数据会污染下一题。
    """

    def __init__(
        self,
        data_path: str | os.PathLike | list,
        workdir: str | os.PathLike,
        timeout: float | None = None,
    ) -> None:
        # 单文件、目录、[(表名, 路径)] 列表都接受，由 loaders 统一展开
        self.sources: list[tuple[str, str]] = [
            (name, os.path.abspath(str(path)))
            for name, path in resolve_sources(data_path)
        ]
        if not self.sources:
            raise ValueError("没有可读取的表格文件")
        self.data_path = self.sources[0][1]
        self.workdir = os.path.abspath(str(workdir))
        self.timeout = float(timeout if timeout is not None else load_settings().exec_timeout)
        self.python = sys.executable

        self._proc: subprocess.Popen | None = None
        self._queue: queue.Queue = queue.Queue()
        self._stderr_lines: deque[str] = deque(maxlen=60)
        self._lock = threading.Lock()
        self._msg_id = 0
        self._nonce = "__RESULT__" + secrets.token_hex(8) + "__"

        self._start()

    # ------------------------------------------------------------------
    # 进程生命周期
    # ------------------------------------------------------------------
    def _start(self) -> None:
        os.makedirs(self.workdir, exist_ok=True)
        self._queue = queue.Queue()
        self._stderr_lines.clear()

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]

        self._proc = subprocess.Popen(
            [self.python, "-u", str(WORKER_PATH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=self.workdir,
            env=scrubbed_env(),
            creationflags=creationflags,
            start_new_session=(os.name != "nt"),
        )

        proc = self._proc
        threading.Thread(target=self._pump_stdout, args=(proc, self._queue), daemon=True).start()
        threading.Thread(target=self._pump_stderr, args=(proc,), daemon=True).start()

        self._msg_id += 1
        try:
            self._send(
                {
                    "type": "init",
                    "id": self._msg_id,
                    "tables": [
                        {"name": name, "path": path} for name, path in self.sources
                    ],
                    "workdir": self.workdir,
                    "nonce": self._nonce,
                }
            )
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(f"无法启动沙箱进程: {exc}") from exc

        status, payload = self._read_until(self._msg_id, self.timeout)
        if status != "ok" or not payload or not payload.get("ok"):
            detail = ""
            if payload:
                detail = payload.get("error", "")
            detail = detail or "\n".join(self._stderr_lines)
            self._kill()
            label = "、".join(name for name, _ in self.sources)
            raise RuntimeError(f"沙箱初始化失败（读取 {label}）：\n{detail}")

    def _pump_stdout(self, proc: subprocess.Popen, q: queue.Queue) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                q.put(line)
        except Exception:
            pass
        finally:
            q.put(None)

    def _pump_stderr(self, proc: subprocess.Popen) -> None:
        try:
            assert proc.stderr is not None
            for line in proc.stderr:
                self._stderr_lines.append(line.rstrip())
        except Exception:
            pass

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _send(self, message: dict) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise BrokenPipeError("沙箱进程不存在")
        self._proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _read_until(self, msg_id: int, timeout: float) -> tuple[str, dict | None]:
        """等待 id 匹配的协议行。返回 (status, payload)，status ∈ ok/timeout/dead。"""
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "timeout", None
            try:
                line = self._queue.get(timeout=remaining)
            except queue.Empty:
                return "timeout", None
            if line is None:
                return "dead", None
            if not line.startswith(self._nonce):
                continue
            try:
                payload = json.loads(line[len(self._nonce) :])
            except json.JSONDecodeError:
                continue
            if payload.get("id") != msg_id:
                continue
            return "ok", payload

    def _kill(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            if os.name == "nt":
                # 只 kill 父进程会留下孙进程占着管道，必须整棵树
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=10,
                )
            else:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass

    def restart(self) -> None:
        """重建解释器（所有变量丢失，df 会重新加载）。"""
        with self._lock:
            self._kill()
            self._start()

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._send({"type": "exit"})
            except Exception:
                pass
        self._kill()

    def __enter__(self) -> "LocalSandbox":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------
    def run(self, code: str) -> StepResult:
        with self._lock:
            restarted = False
            if not self._alive():
                self._start()
                restarted = True

            self._msg_id += 1
            msg_id = self._msg_id
            try:
                self._send({"type": "run", "id": msg_id, "code": code})
            except (BrokenPipeError, OSError):
                self._kill()
                self._start()
                restarted = True
                self._msg_id += 1
                msg_id = self._msg_id
                self._send({"type": "run", "id": msg_id, "code": code})

            status, payload = self._read_until(msg_id, self.timeout)

            if status == "timeout":
                self._kill()
                return StepResult(
                    ok=False,
                    error=(
                        f"执行超时（超过 {self.timeout:g} 秒），进程已被强制结束。"
                        "解释器已重启，之前定义的变量丢失，df 已重新加载。"
                    ),
                    error_type="TimeoutError",
                    duration_ms=int(self.timeout * 1000),
                    restarted=True,
                )

            if status == "dead":
                tail = "\n".join(self._stderr_lines)
                self._kill()
                return StepResult(
                    ok=False,
                    error="解释器进程意外退出。\n" + tail,
                    error_type="WorkerDied",
                    restarted=True,
                )

            assert payload is not None
            return StepResult(
                ok=bool(payload.get("ok")),
                stdout=payload.get("stdout", ""),
                result_repr=payload.get("result_repr", ""),
                error=payload.get("error"),
                error_type=payload.get("error_type"),
                charts=list(payload.get("charts", [])),
                variables=dict(payload.get("variables", {})),
                duration_ms=int(payload.get("duration_ms", 0)),
                restarted=restarted,
            )
