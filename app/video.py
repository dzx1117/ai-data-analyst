"""视频抽帧：把视频均匀切成若干张图片，交给视觉模型阅读。

大模型本身看不了视频，所以这里用 ffmpeg 抽帧，再复用图片理解那条链路。
ffmpeg 由 ``imageio-ffmpeg`` 提供，不需要用户自己装。
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

FRAME_COUNT = 8              # 默认抽 8 帧，兼顾覆盖面和视觉接口成本
MAX_FRAME_WIDTH = 1280       # 太宽没有意义，视觉模型也会压缩
FRAME_QUALITY = 4            # ffmpeg -q:v，2 最好 / 31 最差
EXTRACT_TIMEOUT = 60         # 单帧抽取超时（秒）

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


class VideoError(RuntimeError):
    """视频读取或抽帧失败。"""


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
    except ImportError as exc:  # pragma: no cover - 依赖缺失时给出明确提示
        raise VideoError(
            "没有安装 imageio-ffmpeg，无法处理视频。请先执行 "
            "pip install imageio-ffmpeg。"
        ) from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_duration(path: str | Path) -> float:
    """读取视频时长（秒）。ffmpeg 没有输出文件时返回码是 1，但信息在 stderr。"""
    try:
        proc = subprocess.run(
            [ffmpeg_exe(), "-hide_banner", "-i", str(path)],
            capture_output=True,
            text=True,
            timeout=EXTRACT_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VideoError(f"无法读取视频：{exc}") from exc

    match = _DURATION_RE.search(proc.stderr or "")
    if match is None:
        raise VideoError("无法读取视频时长，文件可能损坏或不是视频。")
    hours, minutes, seconds = match.groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if duration <= 0:
        raise VideoError("视频时长为 0，无法抽帧。")
    return duration


def frame_count_for(duration: float) -> int:
    """短视频少抽几帧，正常视频抽 FRAME_COUNT 帧。"""
    return max(2, min(FRAME_COUNT, int(round(duration))))


def extract_frames(
    path: str | Path,
    out_dir: str | Path,
    count: int | None = None,
) -> tuple[list[Path], float]:
    """按时间均匀抽帧，返回 (帧文件列表, 视频时长)。"""
    source = Path(path)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    duration = probe_duration(source)
    frames = count or frame_count_for(duration)
    exe = ffmpeg_exe()
    files: list[Path] = []

    for index in range(frames):
        # 取每段区间的中点，避开片头和片尾的黑帧
        timestamp = duration * (index + 0.5) / frames
        target = target_dir / f"frame_{index + 1:02d}.jpg"
        cmd = [
            exe,
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-ss", f"{timestamp:.3f}",
            "-i", str(source),
            "-frames:v", "1",
            "-vf", f"scale='min({MAX_FRAME_WIDTH},iw)':-2",
            "-q:v", str(FRAME_QUALITY),
            str(target),
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=EXTRACT_TIMEOUT
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise VideoError(f"抽帧失败：{exc}") from exc
        if target.is_file() and target.stat().st_size > 0:
            files.append(target)
        else:
            detail = (proc.stderr or "").strip().splitlines()
            reason = detail[-1] if detail else f"返回码 {proc.returncode}"
            raise VideoError(f"第 {index + 1} 帧抽取失败：{reason}")

    if not files:
        raise VideoError("没有抽到任何画面，视频可能损坏。")
    return files, duration
