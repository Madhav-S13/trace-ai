"""Generate a tiny synthetic test video. No dataset needed.

Frame ``i`` is a solid colour whose blue channel is ``(i * 4) % 256``, so tests can
check which source frame an extracted image came from (MJPG is lossy: use a tolerance).

Manual use:  python tests/synthetic_video.py sample.avi [--frames 90] [--fps 30]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def blue_value(index: int) -> int:
    return (index * 4) % 256


def make_synthetic_video(path, frames: int = 60, fps: float = 30.0, size=(160, 120)) -> Path:
    """Write an MJPG .avi (portable across OpenCV builds). Returns the path."""
    path = Path(path)
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("cv2.VideoWriter could not open; MJPG/AVI unsupported in this build")
    try:
        for i in range(frames):
            img = np.zeros((h, w, 3), dtype=np.uint8)
            img[:, :, 0] = blue_value(i)
            img[:, :, 1] = 255 - blue_value(i)
            img[:, :, 2] = 128
            writer.write(img)
    finally:
        writer.release()
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    print(make_synthetic_video(a.out, a.frames, a.fps))
