"""Read-only bridges: production vision + daemon DoA. No new media / motors."""

from __future__ import annotations
import json
import math
import time
import urllib.error
import urllib.request
from typing import Any
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass
class DoASample:
    """One DoA poll result from the daemon."""

    angle_rad: float | None
    speech_detected: bool
    ok: bool
    latency_ms: float
    error: str | None = None
    raw: dict[str, Any] | None = None
    received_mono: float | None = None


@dataclass
class VisionSample:
    """One production-vision frame and overlay fetch result."""

    frame_bgr: NDArray[np.uint8] | None
    overlay: dict[str, Any]
    ok: bool
    latency_ms: float
    error: str | None = None


class DoAClient:
    """Poll Wireless daemon ``/api/state/doa`` (no SDK media session)."""

    def __init__(self, url: str, timeout_s: float = 0.8) -> None:
        """Store the DoA endpoint URL and request timeout."""
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s

    def sample(self) -> DoASample:
        """Fetch and validate one DoA reading; return a failed sample on any error."""
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(self.url, method="GET")
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            ms = (time.perf_counter() - t0) * 1000.0
            if raw is None:
                return DoASample(None, False, False, ms, error="doa_null_audio_not_initialized", raw=None)
            angle = raw.get("angle")
            speech = raw.get("speech_detected")
            if type(angle) not in (int, float) or not 0 <= angle <= math.pi + 1e-6 or type(speech) is not bool:
                return DoASample(None, False, False, ms, error="invalid_doa_payload")
            return DoASample(min(angle, math.pi), speech, True, ms, raw=raw, received_mono=time.monotonic())
        except Exception as exc:  # noqa: BLE001 — surface any transport failure in UI
            ms = (time.perf_counter() - t0) * 1000.0
            return DoASample(None, False, False, ms, error=str(exc))


class ProductionVisionBridge:
    """Reuse production Face Insight frames/tracks (no second WebRTC).

    Requires the production app + ``http://127.0.0.1:8765/`` tab already running.
    Perception rate matches production browser JPEG (~5 Hz) — see README.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout_s: float = 1.0) -> None:
        """Store the production app base URL and request timeout."""
        self.base = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def sample(self) -> VisionSample:
        """Fetch the current overlay and raw frame; return a failed sample on any error."""
        t0 = time.perf_counter()
        try:
            overlay = self._get_json("/overlay.json")
            frame = self._get_jpeg("/raw.jpg")
            ms = (time.perf_counter() - t0) * 1000.0
            return VisionSample(frame, overlay, True, ms)
        except Exception as exc:  # noqa: BLE001
            ms = (time.perf_counter() - t0) * 1000.0
            return VisionSample(None, {}, False, ms, error=str(exc))

    def _get_json(self, path: str) -> dict[str, Any]:
        req = urllib.request.Request(self.base + path, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_jpeg(self, path: str) -> NDArray[np.uint8] | None:
        req = urllib.request.Request(self.base + path, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = resp.read()
        if not data:
            return None
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
