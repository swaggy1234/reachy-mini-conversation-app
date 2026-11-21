"""Browser WebRTC → Int16 PCM bridge for robot mic under ``no_media``.

Phase B: Face Insight keeps the sole H.264 WebRTC peer and optionally
negotiates Opus on that same peer (``offerToReceiveAudio``). The browser
decodes to PCM via AudioWorklet and POSTs Int16 frames to ``/mic_pcm``.
``LocalStream.record_loop`` drains this slot into the existing HF
``handler.receive`` path — no second SDK WebRTC client.

Default: ``REACHY_MINI_ROBOT_AUDIO=off`` (no live mic until explicitly enabled
after an approved restart).
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

RobotAudioMode = Literal["off", "browser"]

TARGET_SAMPLE_RATE = 16000
# Bound memory: ~2 s of mono Int16 @ 16 kHz if a consumer stalls.
_MAX_QUEUED_SAMPLES = TARGET_SAMPLE_RATE * 2
_MAX_POST_BYTES = 64_000  # ~2 s mono int16; reject larger bodies


def robot_audio_mode() -> RobotAudioMode:
    raw = os.environ.get("REACHY_MINI_ROBOT_AUDIO", "off").strip().lower()
    if raw in {"browser", "webrtc_browser", "1", "true", "yes", "on"}:
        return "browser"
    return "off"


def browser_robot_audio_enabled() -> bool:
    return robot_audio_mode() == "browser"


@dataclass(frozen=True)
class AudioChunk:
    sample_rate: int
    samples: NDArray[np.int16]
    received_mono: float
    source: str = "robot_webrtc_opus_browser"


class LatestAudioSlot:
    """Thread-safe bounded PCM queue for browser → asyncio STT handoff."""

    def __init__(self, *, max_queued_samples: int = _MAX_QUEUED_SAMPLES) -> None:
        self._lock = threading.RLock()
        self._chunks: deque[AudioChunk] = deque()
        self._queued_samples = 0
        self._max_queued = max(1600, int(max_queued_samples))
        self._muted = False
        self._connected = False
        self._last_chunk_mono = 0.0
        self._chunks_accepted = 0
        self._chunks_dropped = 0
        self._bytes_accepted = 0
        self._last_error: str | None = None
        self._source_label = "none"

    def set_connected(self, connected: bool, *, source: str = "robot_webrtc_opus_browser") -> None:
        with self._lock:
            self._connected = bool(connected)
            if connected:
                self._source_label = source
                self._last_error = None
            else:
                self._source_label = "disconnected"

    def set_muted(self, muted: bool) -> None:
        """Drop ingest while Reachy is speaking (own-speech / wake-loop guard)."""
        with self._lock:
            self._muted = bool(muted)

    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    def push_int16(
        self,
        payload: bytes,
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        now: float | None = None,
    ) -> bool:
        """Accept raw little-endian Int16 mono PCM. Returns False if rejected."""
        if not payload:
            return False
        if len(payload) > _MAX_POST_BYTES:
            with self._lock:
                self._chunks_dropped += 1
                self._last_error = "payload_too_large"
            return False
        if len(payload) % 2 != 0:
            with self._lock:
                self._chunks_dropped += 1
                self._last_error = "odd_byte_length"
            return False
        rate = int(sample_rate) if sample_rate and sample_rate > 0 else TARGET_SAMPLE_RATE
        samples = np.frombuffer(payload, dtype=np.int16).copy()
        if samples.size == 0:
            return False
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._muted:
                self._chunks_dropped += 1
                return False
            # Drop oldest until there is room (never block video / HTTP).
            while self._queued_samples + samples.size > self._max_queued and self._chunks:
                old = self._chunks.popleft()
                self._queued_samples = max(0, self._queued_samples - int(old.samples.size))
                self._chunks_dropped += 1
            if samples.size > self._max_queued:
                samples = samples[-self._max_queued :]
            chunk = AudioChunk(sample_rate=rate, samples=samples, received_mono=now)
            self._chunks.append(chunk)
            self._queued_samples += int(samples.size)
            self._chunks_accepted += 1
            self._bytes_accepted += int(samples.size) * 2
            self._last_chunk_mono = now
            self._connected = True
            self._source_label = chunk.source
            self._last_error = None
            return True

    def pop(self) -> AudioChunk | None:
        with self._lock:
            if not self._chunks:
                return None
            chunk = self._chunks.popleft()
            self._queued_samples = max(0, self._queued_samples - int(chunk.samples.size))
            return chunk

    def drain(self, *, max_chunks: int = 8) -> list[AudioChunk]:
        out: list[AudioChunk] = []
        for _ in range(max(1, int(max_chunks))):
            chunk = self.pop()
            if chunk is None:
                break
            out.append(chunk)
        return out

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._queued_samples = 0

    def diagnostics(self) -> dict[str, object]:
        with self._lock:
            age_ms = (
                None
                if self._last_chunk_mono <= 0.0
                else int(round(max(0.0, time.monotonic() - self._last_chunk_mono) * 1000.0))
            )
            return {
                "mode": robot_audio_mode(),
                "enabled": browser_robot_audio_enabled(),
                "connected": self._connected,
                "muted": self._muted,
                "source": self._source_label,
                "queued_samples": self._queued_samples,
                "queued_chunks": len(self._chunks),
                "chunks_accepted": self._chunks_accepted,
                "chunks_dropped": self._chunks_dropped,
                "bytes_accepted": self._bytes_accepted,
                "last_chunk_age_ms": age_ms,
                "last_error": self._last_error,
                "sample_rate_target": TARGET_SAMPLE_RATE,
                "note": (
                    "Robot Opus via Face Insight WebRTC peer → AudioWorklet Int16 → /mic_pcm. "
                    "Not laptop microphone. Default OFF until REACHY_MINI_ROBOT_AUDIO=browser."
                ),
            }


_SLOT: LatestAudioSlot | None = None
_SLOT_LOCK = threading.Lock()


def get_browser_audio_slot() -> LatestAudioSlot:
    """Process-local singleton shared by Face Insight POST and LocalStream."""
    global _SLOT
    with _SLOT_LOCK:
        if _SLOT is None:
            _SLOT = LatestAudioSlot()
        return _SLOT


def reset_browser_audio_slot_for_tests() -> None:
    global _SLOT
    with _SLOT_LOCK:
        _SLOT = LatestAudioSlot()
