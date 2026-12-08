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
import math
import time
import threading
from typing import Literal
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


RobotAudioMode = Literal["off", "browser"]
LinkStatus = Literal["CONNECTED", "STALE", "DISCONNECTED"]

TARGET_SAMPLE_RATE = 16000
# Bound memory: ~2 s of mono Int16 @ 16 kHz if a consumer stalls.
_MAX_QUEUED_SAMPLES = TARGET_SAMPLE_RATE * 2
_MAX_POST_BYTES = 64_000  # ~2 s mono int16; reject larger bodies
# Fresh PCM must arrive within this window to stay CONNECTED.
_STALE_AFTER_S = 1.5
_DISCONNECT_AFTER_S = 5.0
_SILENCE_RMS = 0.008  # ~ -42 dBFS; below this counts as silence for HUD


def robot_audio_mode() -> RobotAudioMode:
    """Return the robot-audio source from REACHY_MINI_ROBOT_AUDIO: "browser" or "off"."""
    raw = os.environ.get("REACHY_MINI_ROBOT_AUDIO", "off").strip().lower()
    if raw in {"browser", "webrtc_browser", "1", "true", "yes", "on"}:
        return "browser"
    return "off"


def browser_robot_audio_enabled() -> bool:
    """Return whether robot audio is relayed through the browser WebRTC peer."""
    return robot_audio_mode() == "browser"


def pcm_int16_energy(samples: NDArray[np.int16]) -> dict[str, float | int]:
    """Lightweight waveform telemetry (no raw audio retained)."""
    if samples.size == 0:
        return {
            "rms": 0.0,
            "peak": 0.0,
            "dbfs": -120.0,
            "zero_pct": 100.0,
            "clipped": 0,
            "samples": 0,
            "duration_ms": 0.0,
            "silent": 1,
        }
    flat = np.ascontiguousarray(samples.reshape(-1), dtype=np.int16)
    f = flat.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(np.square(f))))
    peak = float(np.max(np.abs(f)))
    dbfs = float(20.0 * math.log10(rms + 1e-12))
    zero_pct = float(np.mean(flat == 0) * 100.0)
    clipped = int(np.sum(np.abs(flat) >= 32767))
    return {
        "rms": rms,
        "peak": peak,
        "dbfs": dbfs,
        "zero_pct": zero_pct,
        "clipped": clipped,
        "samples": int(flat.size),
        "duration_ms": float(flat.size) * 1000.0 / float(TARGET_SAMPLE_RATE),
        "silent": 1 if rms < _SILENCE_RMS else 0,
    }


def browser_pcm_to_receive_frame(samples: NDArray[np.int16]) -> NDArray[np.int16]:
    """Match HF ``receive`` mono layout: contiguous 1-D Int16."""
    return np.ascontiguousarray(np.asarray(samples, dtype=np.int16).reshape(-1))


@dataclass(frozen=True)
class AudioChunk:
    """One received block of mono int16 robot microphone PCM with its level telemetry."""

    sample_rate: int
    samples: NDArray[np.int16]
    received_mono: float
    source: str = "robot_webrtc_opus_browser"
    rms: float = 0.0
    peak: float = 0.0


class LatestAudioSlot:
    """Thread-safe bounded PCM queue for browser → asyncio STT handoff."""

    def __init__(self, *, max_queued_samples: int = _MAX_QUEUED_SAMPLES) -> None:
        """Create an empty queue bounded to max_queued_samples (at least 1600)."""
        self._lock = threading.RLock()
        self._chunks: deque[AudioChunk] = deque()
        self._queued_samples = 0
        self._max_queued = max(1600, int(max_queued_samples))
        self._muted = False
        self._connected = False
        self._last_chunk_mono = 0.0
        self._chunks_accepted = 0
        self._chunks_dropped = 0
        self._chunks_overwritten = 0
        self._bytes_accepted = 0
        self._last_error: str | None = None
        self._source_label = "none"
        self._last_rms = 0.0
        self._last_peak = 0.0
        self._last_dbfs = -120.0
        self._last_zero_pct = 100.0
        self._last_clipped = 0
        self._last_silent = True
        self._last_capture_rate: int | None = None
        self._packet_times: deque[float] = deque(maxlen=40)
        self._consume_count = 0
        self._consume_samples = 0

    def set_connected(self, connected: bool, *, source: str = "robot_webrtc_opus_browser") -> None:
        """Mark the browser audio link up or down; going down clears the last-chunk age."""
        with self._lock:
            self._connected = bool(connected)
            if connected:
                self._source_label = source
                self._last_error = None
            else:
                self._source_label = "disconnected"
                # Force HUD off immediately (do not keep sticky CONNECTED from old age).
                self._last_chunk_mono = 0.0

    def set_muted(self, muted: bool) -> None:
        """Drop ingest while Reachy is speaking (own-speech / wake-loop guard)."""
        with self._lock:
            self._muted = bool(muted)

    @property
    def muted(self) -> bool:
        """Return whether ingest is currently muted."""
        with self._lock:
            return self._muted

    def link_status(self, *, now: float | None = None) -> LinkStatus:
        """Return CONNECTED only while PCM is fresh; stale age must not look live."""
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            if not self._connected or self._last_chunk_mono <= 0.0:
                return "DISCONNECTED"
            age = max(0.0, now - self._last_chunk_mono)
            if age > _DISCONNECT_AFTER_S:
                return "DISCONNECTED"
            if age > _STALE_AFTER_S:
                return "STALE"
            return "CONNECTED"

    def push_int16(
        self,
        payload: bytes,
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        now: float | None = None,
        capture_rate: int | None = None,
        reported_rms: float | None = None,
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
        energy = pcm_int16_energy(samples)
        # Prefer measured energy; optional browser header is cross-check only.
        rms = float(energy["rms"])
        peak = float(energy["peak"])
        if reported_rms is not None and reported_rms >= 0.0:
            # Keep server-measured RMS as source of truth for STT path.
            pass
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._muted:
                self._chunks_dropped += 1
                return False
            overwritten = 0
            while self._queued_samples + samples.size > self._max_queued and self._chunks:
                old = self._chunks.popleft()
                self._queued_samples = max(0, self._queued_samples - int(old.samples.size))
                self._chunks_dropped += 1
                overwritten += 1
            if samples.size > self._max_queued:
                samples = samples[-self._max_queued :]
            chunk = AudioChunk(
                sample_rate=rate,
                samples=samples,
                received_mono=now,
                rms=rms,
                peak=peak,
            )
            self._chunks.append(chunk)
            self._queued_samples += int(samples.size)
            self._chunks_accepted += 1
            self._chunks_overwritten += overwritten
            self._bytes_accepted += int(samples.size) * 2
            self._last_chunk_mono = now
            self._connected = True
            self._source_label = chunk.source
            self._last_error = None
            self._last_rms = rms
            self._last_peak = peak
            self._last_dbfs = float(energy["dbfs"])
            self._last_zero_pct = float(energy["zero_pct"])
            self._last_clipped = int(energy["clipped"])
            self._last_silent = bool(energy["silent"])
            if capture_rate and capture_rate > 0:
                self._last_capture_rate = int(capture_rate)
            self._packet_times.append(now)
            return True

    def pop(self) -> AudioChunk | None:
        """Remove and return the oldest queued chunk, or None when empty."""
        with self._lock:
            if not self._chunks:
                return None
            chunk = self._chunks.popleft()
            self._queued_samples = max(0, self._queued_samples - int(chunk.samples.size))
            self._consume_count += 1
            self._consume_samples += int(chunk.samples.size)
            return chunk

    def drain(self, *, max_chunks: int = 8) -> list[AudioChunk]:
        """Pop up to max_chunks (at least one) queued chunks, oldest first."""
        out: list[AudioChunk] = []
        for _ in range(max(1, int(max_chunks))):
            chunk = self.pop()
            if chunk is None:
                break
            out.append(chunk)
        return out

    def clear(self) -> None:
        """Discard every queued chunk."""
        with self._lock:
            self._chunks.clear()
            self._queued_samples = 0

    def diagnostics(self) -> dict[str, object]:
        """Return link, queue, rate and level counters for the HUD."""
        with self._lock:
            now = time.monotonic()
            age_ms = (
                None if self._last_chunk_mono <= 0.0 else int(round(max(0.0, now - self._last_chunk_mono) * 1000.0))
            )
            link = self.link_status(now=now)
            # Packet rate from recent accept timestamps.
            rate_hz = 0.0
            if len(self._packet_times) >= 2:
                span = self._packet_times[-1] - self._packet_times[0]
                if span > 1e-3:
                    rate_hz = (len(self._packet_times) - 1) / span
            return {
                "mode": robot_audio_mode(),
                "enabled": browser_robot_audio_enabled(),
                "connected": link == "CONNECTED",
                "link_status": link,
                "muted": self._muted,
                "source": self._source_label,
                "queued_samples": self._queued_samples,
                "queued_chunks": len(self._chunks),
                "chunks_accepted": self._chunks_accepted,
                "chunks_dropped": self._chunks_dropped,
                "chunks_overwritten": self._chunks_overwritten,
                "chunks_consumed": self._consume_count,
                "samples_consumed": self._consume_samples,
                "bytes_accepted": self._bytes_accepted,
                "last_chunk_age_ms": age_ms,
                "last_error": self._last_error,
                "sample_rate_target": TARGET_SAMPLE_RATE,
                "capture_rate_hz": self._last_capture_rate,
                "stt_input_rate_hz": TARGET_SAMPLE_RATE,
                "packet_rate_hz": round(rate_hz, 2),
                "rms": round(self._last_rms, 5),
                "peak": round(self._last_peak, 5),
                "dbfs": round(self._last_dbfs, 1),
                "zero_pct": round(self._last_zero_pct, 1),
                "clipped": self._last_clipped,
                "silent": self._last_silent,
                "speech_activity": (not self._last_silent) and link == "CONNECTED",
                "note": (
                    "Robot Opus via Face Insight WebRTC peer → AudioWorklet Int16 → /mic_pcm. "
                    "Not laptop microphone. Default OFF until REACHY_MINI_ROBOT_AUDIO=browser. "
                    "link_status uses PCM age (STALE/DISCONNECTED), not a sticky connected bit."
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
    """Replace the process-wide slot with a fresh one (tests only)."""
    global _SLOT
    with _SLOT_LOCK:
        _SLOT = LatestAudioSlot()
