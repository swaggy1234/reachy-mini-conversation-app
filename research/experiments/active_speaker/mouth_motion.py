"""Lightweight per-track mouth-motion evidence (supporting only).

Uses the lower third of each face crop (InsightFace/YOLO box). Measures
frame-to-frame intensity change + mouth aspect proxy. Open mouth alone is
never treated as speech — only temporal motion.

MediaPipe Face Landmarker is optional; this default path needs no extra deps.
"""

from __future__ import annotations
from collections import deque, defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass
class MouthSample:
    """One mouth-motion measurement for a track."""

    motion: float  # 0..1
    aspect: float  # height/width of bright mouth band proxy
    conf: float


class MouthMotionTracker:
    """Track per-face lower-face intensity change and mouth-aspect history."""

    def __init__(self, history: int = 12) -> None:
        """Create empty per-track frame, motion and aspect histories of length ``history``."""
        self._prev: dict[int, NDArray[np.uint8]] = {}
        self._motion: dict[int, deque[float]] = defaultdict(lambda: deque(maxlen=history))
        self._aspect: dict[int, deque[float]] = defaultdict(lambda: deque(maxlen=history))

    def update(self, track_id: int, frame_bgr: NDArray[np.uint8], box: list[int]) -> MouthSample | None:
        """Update a track from its lower-face crop and return the windowed motion sample."""
        x, y, w, h = [int(v) for v in box[:4]]
        if w < 12 or h < 12:
            return None
        H, W = frame_bgr.shape[:2]
        x1, y1 = max(0, x), max(0, y + int(h * 0.55))
        x2, y2 = min(W, x + w), min(H, y + h)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        roi = frame_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        gray_s = cv2.resize(gray, (48, 24))

        prev = self._prev.get(track_id)
        self._prev[track_id] = gray_s
        if prev is None or prev.shape != gray_s.shape:
            return MouthSample(0.0, 0.0, 0.2)

        diff = cv2.absdiff(gray_s, prev)
        motion = float(np.mean(diff)) / 255.0
        # Aspect proxy: vertical energy of the darkest central band (lips).
        band = gray_s[8:18, 8:40]
        if band.size == 0:
            aspect = 0.0
        else:
            col = np.mean(band, axis=1)
            thr = float(np.percentile(col, 35))
            open_rows = float(np.sum(col < thr)) / max(1.0, float(col.size))
            aspect = open_rows

        self._motion[track_id].append(motion)
        self._aspect[track_id].append(aspect)
        # Temporal: mean motion over window (opening alone is weak).
        m = float(np.mean(self._motion[track_id]))
        a = float(np.mean(self._aspect[track_id]))
        # Emphasize change, not static open mouth.
        score = min(1.0, m * 4.0)
        return MouthSample(score, a, conf=0.6)

    def scores(self) -> tuple[dict[int, float], dict[int, float]]:
        """Return windowed motion scores and mean aspect per track."""
        motion = {tid: float(np.mean(v)) * 4.0 for tid, v in self._motion.items() if v}
        motion = {k: min(1.0, v) for k, v in motion.items()}
        aspect = {tid: float(np.mean(v)) for tid, v in self._aspect.items() if v}
        return motion, aspect
