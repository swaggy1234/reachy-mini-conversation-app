"""Latest-frame camera / YOLO handoff with monotonic frame IDs.

Keeps acquisition decoupled from inference: a slow YOLO worker never builds a
queue of stale frames, and out-of-order results are rejected by frame ID.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CapturedFrame:
    """One camera image tagged at acquisition time."""

    frame_id: int
    captured_at: float
    image: NDArray[np.uint8]
    head_pose: NDArray[np.float64] | None = None


@dataclass(frozen=True)
class DetectionResult:
    """YOLO boxes tied to the exact frame that was inferred."""

    frame_id: int
    captured_at: float
    inferred_at: float
    boxes: tuple[tuple[int, int, int, int, float], ...]
    head_pose: NDArray[np.float64] | None = None


@dataclass
class OverlayDetections:
    """Last accepted detections for preview / tracking consumers."""

    frame_id: int
    captured_at: float
    boxes: tuple[tuple[int, int, int, int, float], ...] = ()
    tracks_snapshot: tuple[Any, ...] = ()


class LatestFrameSlot:
    """Overwrite-only handoff: capture always wins; YOLO never queues backlog."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: CapturedFrame | None = None
        self._pending_yolo: CapturedFrame | None = None
        self._yolo_busy = False
        self._dropped_while_busy = 0
        self._captures = 0

    def publish(self, frame: CapturedFrame) -> None:
        """Store the newest frame and mark it as the next YOLO candidate."""
        with self._lock:
            self._latest = frame
            self._captures += 1
            if self._pending_yolo is not None:
                # Previous pending frame never inferred — latest-only drop.
                # Count only while inference holds the worker (true backlog).
                if self._yolo_busy:
                    self._dropped_while_busy += 1
            self._pending_yolo = frame

    def latest(self) -> CapturedFrame | None:
        """Return the newest captured frame without consuming the YOLO slot."""
        with self._lock:
            return self._latest

    def take_for_yolo(self) -> CapturedFrame | None:
        """Claim the pending frame for inference, or None if busy / empty."""
        with self._lock:
            if self._yolo_busy:
                return None
            frame = self._pending_yolo
            if frame is None:
                return None
            self._pending_yolo = None
            self._yolo_busy = True
            return frame

    def release_yolo(self) -> None:
        """Allow the next pending frame to be claimed."""
        with self._lock:
            self._yolo_busy = False

    @property
    def yolo_busy(self) -> bool:
        with self._lock:
            return self._yolo_busy

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "captures": self._captures,
                "dropped_while_busy": self._dropped_while_busy,
                "busy": int(self._yolo_busy),
            }


class DetectionSequencer:
    """Accept detection results only in non-decreasing frame-ID order."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_frame_id = 0
        self._rejected = 0
        self._accepted = 0

    def accept(self, result: DetectionResult) -> bool:
        """Return True when this result should update tracking state.

        Duplicate and older frame IDs are rejected so a late worker cannot
        re-publish an obsolete face position as if it were fresh.
        """
        with self._lock:
            if result.frame_id <= self._last_frame_id:
                self._rejected += 1
                return False
            self._last_frame_id = result.frame_id
            self._accepted += 1
            return True

    @property
    def last_frame_id(self) -> int:
        with self._lock:
            return self._last_frame_id

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "last_frame_id": self._last_frame_id,
                "accepted": self._accepted,
                "rejected_out_of_order": self._rejected,
            }


@dataclass
class PipelineMetrics:
    """Lightweight counters flushed about once per second."""

    camera_frames: int = 0
    preview_publishes: int = 0
    yolo_results: int = 0
    yolo_seconds: float = 0.0
    tracking_publishes: int = 0
    stale_overlay_frames: int = 0
    stale_target_transitions: int = 0
    last_frame_age_preview: float = 0.0
    last_frame_age_tracking: float = 0.0
    _window_started: float = field(default_factory=time.monotonic)
    _was_stale_target: bool = False

    def note_stale_target(self, is_stale: bool) -> None:
        if is_stale and not self._was_stale_target:
            self.stale_target_transitions += 1
        self._was_stale_target = is_stale

    def maybe_log(self, logger: Any, extra: dict[str, Any] | None = None) -> None:
        now = time.monotonic()
        elapsed = now - self._window_started
        if elapsed < 1.0:
            return
        payload = {
            "camera_fps": self.camera_frames / elapsed,
            "preview_fps": self.preview_publishes / elapsed,
            "yolo_fps": self.yolo_results / elapsed,
            "yolo_ms_avg": (1000.0 * self.yolo_seconds / self.yolo_results) if self.yolo_results else 0.0,
            "tracking_publish_fps": self.tracking_publishes / elapsed,
            "frame_age_preview_ms": 1000.0 * self.last_frame_age_preview,
            "frame_age_tracking_ms": 1000.0 * self.last_frame_age_tracking,
            "stale_overlay_fps": self.stale_overlay_frames / elapsed,
            "stale_target_transitions": self.stale_target_transitions,
        }
        if extra:
            payload.update(extra)
        logger.info(
            "[Perf] camera=%.1fHz preview=%.1fHz yolo=%.1fHz (%.0fms) track_pub=%.1fHz "
            "age_preview=%.0fms age_track=%.0fms stale_overlay=%.1fHz stale_trans=%d%s",
            payload["camera_fps"],
            payload["preview_fps"],
            payload["yolo_fps"],
            payload["yolo_ms_avg"],
            payload["tracking_publish_fps"],
            payload["frame_age_preview_ms"],
            payload["frame_age_tracking_ms"],
            payload["stale_overlay_fps"],
            payload["stale_target_transitions"],
            "".join(f" {key}={value}" for key, value in (extra or {}).items()),
        )
        self.camera_frames = 0
        self.preview_publishes = 0
        self.yolo_results = 0
        self.yolo_seconds = 0.0
        self.tracking_publishes = 0
        self.stale_overlay_frames = 0
        self.stale_target_transitions = 0
        self._window_started = now
