"""Local cel shading for a source section, run separately so OpenCV and PyAV don't load two FFmpegs."""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def ramp(low, high, value):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


# Stable exposure mapping across cuts and dissolves. No per-frame histogram equalization.
CURVE = np.interp(np.arange(256), [0, 10, 19, 38, 60, 90, 120, 160, 210, 255],
                  [0, 5, 13, 34, 70, 112, 150, 187, 225, 255]).astype(np.float32)


def paint(frame: np.ndarray) -> np.ndarray:
    """Flatten color within shapes, soften shade boundaries, ink the dark side of contours."""
    # Preserve faint highlights through a fade. Quantization alone would turn them black early.
    ceiling = int(frame.max())
    if ceiling <= 20:
        return frame
    scale = min(frame.shape[:2]) / 480
    smooth = cv2.bilateralFilter(frame, 7, 34, 3)
    smooth = cv2.bilateralFilter(smooth, 7, 26, 2)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    value = gray.astype(np.float32)
    fine = cv2.GaussianBlur(value, (0, 0), 0.66 * scale)
    broad = cv2.GaussianBlur(value, (0, 0), 2.5 * scale)
    color = smooth.astype(np.float32)
    blue, green, red = cv2.split(color)
    warm = ramp(2, 26, red - blue) * ramp(-1, 15, red - green) * ramp(20, 92, value) * ramp(110, 45, red - green)
    light = cv2.LUT(gray, CURVE) + warm * 24
    level = light / 22
    floor = np.floor(level)
    shade = 0.15 * light + 0.85 * (floor + ramp(0.27, 0.73, level - floor)) * 22
    base = (color - value[..., None]) * 0.94 + shade[..., None]
    base[:, :, 0] += ramp(5, 26, value) * ramp(200, 70, value) * 8
    ink = cv2.GaussianBlur(ramp(3.4, 15, broad - fine) * 0.8, (0, 0), 0.4 * scale)[..., None]
    out = base * (1 - ink) + np.array([23, 13, 11], dtype=np.float32) * ink
    if ceiling < 130:
        out = frame + ramp(20, 130, np.float32(ceiling)) * (out - frame)
    return np.clip(out.round(), 0, 255).astype(np.uint8)


def render(source: Path, start: int, count: int, dest: Path, width: int, height: int, ffmpeg: str) -> None:
    cv2.setNumThreads(1)
    movie = cv2.VideoCapture(str(source))
    # The reference has constant cadence and a short repeated handle before the actual footage.
    for _ in range(start):
        movie.grab()

    def read():
        ok, frame = movie.read()
        if not ok:
            raise RuntimeError("A local frame could not be read.")
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        return frame

    command = [
        ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", "24", "-i", "pipe:0", "-an", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "12",
        "-preset", "fast", "-bf", "0", str(dest),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc, ThreadPoolExecutor(4) as pool:
            for pos in range(0, count, 8):
                batch = [read() for _ in range(min(8, count - pos))]
                for result in pool.map(paint, batch):
                    proc.stdin.write(result.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("The local video could not be encoded.")
    finally:
        movie.release()


if __name__ == "__main__":
    render(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]),
           int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
