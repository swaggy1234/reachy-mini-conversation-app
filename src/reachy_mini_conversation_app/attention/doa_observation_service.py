"""Shared DoA observation service (Phase A).

One HTTP poller per process for ``GET /api/state/doa``. Vision, motors, and
conversation must never block on this path.

Coordinate frame (daemon / ReSpeaker, head-relative):
  ``0 ≈ left … π/2 ≈ front … π ≈ right``.

Does not command motors. Does not open camera/WebRTC. Does not treat DoA as
verified speaker identity.
"""

from __future__ import annotations
import os
import json
import math
import time
import threading
import http.client
import urllib.error
import urllib.request
from typing import TYPE_CHECKING, Any, Literal, cast
from dataclasses import dataclass
from urllib.parse import urlsplit
from urllib.request import Request


if TYPE_CHECKING:
    from reachy_mini_conversation_app.active_speaker_doa import DoAHint


DoAStatus = Literal["LIVE", "STALE", "UNAVAILABLE"]
COORDINATE_FRAME = "robot_head_relative_respeaker"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class DoAObservation:
    """One DoA cache view for consumers (thread-safe snapshot)."""

    angle_rad: float | None
    coordinate_frame: str
    speech_detected: bool
    source_timestamp: float | None
    received_mono: float
    age_s: float
    status: DoAStatus
    last_error: str | None
    latency_ms: float
    last_known_angle_rad: float | None
    last_speech_angle_rad: float | None = None
    poll_success_count: int = 0
    poll_failure_count: int = 0
    poll_timeout_count: int = 0
    in_flight: bool = False
    polling: bool = False

    def diagnostics(self) -> dict[str, object]:
        """JSON-friendly diagnostics for Face Insight / dashboard."""
        from reachy_mini_conversation_app.attention.doa_geometry import (
            doa_bin,
            doa_degrees,
            proposed_gaze_payload,
        )

        total = self.poll_success_count + self.poll_failure_count
        timeout_rate = round(self.poll_timeout_count / total, 3) if total else 0.0
        live = self.status == "LIVE"
        speech = bool(self.speech_detected) if live else False
        fresh = self.angle_rad if live else None
        deg = doa_degrees(fresh)
        # Historical only — never treat as current speech when quiet/stale.
        last_speech = self.last_speech_angle_rad
        gaze = proposed_gaze_payload(
            angle_rad=fresh,
            speech_detected=speech,
            status=self.status,
            head_pose_4x4=None,
        )
        return {
            "status": self.status,
            "speech_detected": speech,
            "fresh_angle_rad": fresh,
            "fresh_angle_deg": deg,
            "direction_bin": doa_bin(fresh) if live else "?",
            "last_known_angle_rad": self.last_known_angle_rad,
            "last_known_angle_deg": doa_degrees(self.last_known_angle_rad),
            "last_speech_angle_rad": last_speech,
            "last_speech_angle_deg": doa_degrees(last_speech),
            "last_speech_is_current": bool(speech and fresh is not None),
            "coordinate_frame": self.coordinate_frame,
            "convention": "0=left, pi/2=front, pi=right (SDK /api/state/doa)",
            "localization_confidence": None,  # not exposed by daemon DoAInfo
            "localization_algorithm": (
                "XMOS XVF3800 on-chip adaptive beamforming / beam selection; host reads DOA_VALUE_RADIANS"
            ),
            "observation_age_s": round(self.age_s, 3),
            "observation_age_ms": int(round(self.age_s * 1000.0)),
            "poll_latency_ms": round(self.latency_ms, 1),
            "poll_success_count": self.poll_success_count,
            "poll_failure_count": self.poll_failure_count,
            "poll_timeout_count": self.poll_timeout_count,
            "timeout_rate": timeout_rate,
            "polling": self.polling,
            "in_flight": self.in_flight,
            "last_error": self.last_error,
            "source_timestamp": self.source_timestamp,
            "proposed_gaze": gaze,
            "source_label": "Robot microphone array (ReSpeaker / XVF3800)",
        }


@dataclass
class _DoACache:
    angle_rad: float | None = None
    speech_detected: bool = False
    source_timestamp: float | None = None
    received_mono: float = 0.0
    latency_ms: float = 0.0
    last_error: str | None = None
    last_ok: bool = False
    last_known_angle_rad: float | None = None
    last_speech_angle_rad: float | None = None
    success_count: int = 0
    failure_count: int = 0
    timeout_count: int = 0


class SharedDoAService:
    """Process-local shared DoA poller with a thread-safe latest-observation cache."""

    def __init__(
        self,
        url: str,
        *,
        poll_hz: float | None = None,
        timeout_s: float | None = None,
        stale_after_s: float | None = None,
    ) -> None:
        """Configure polling of ``url``; unset rates/timeouts fall back to env vars, then defaults, with floors."""
        self.url = url.rstrip("/")
        # Default 4 Hz: synthetic short-phrase study showed 2 Hz misses ~60% of
        # 0.25s bursts ("Hi"); 4 Hz caught all trials with ~100 ms p90 latency.
        hz = max(0.5, float(poll_hz if poll_hz is not None else _env_float("REACHY_MINI_DOA_POLL_HZ", 4.0)))
        self.interval_s = 1.0 / hz
        self.timeout_s = max(
            0.2,
            float(timeout_s if timeout_s is not None else _env_float("REACHY_MINI_DOA_HTTP_TIMEOUT_S", 0.8)),
        )
        self.stale_after_s = max(
            0.3,
            float(stale_after_s if stale_after_s is not None else _env_float("REACHY_MINI_DOA_STALE_AFTER_S", 1.5)),
        )
        self._lock = threading.RLock()
        self._cache = _DoACache()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._refs = 0
        self._in_flight = False
        self._backoff_s = 0.0
        self._opener = urllib.request.build_opener()
        # One kept-alive connection: opening a new TCP connection per poll stalled ~10% of reads for
        # 1-3 s on the robot's Wi-Fi (connection-setup retries), starving wake-direction history.
        self._conn: http.client.HTTPConnection | None = None

    @property
    def is_running(self) -> bool:
        """Return True while the poller thread is alive."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def acquire(self) -> None:
        """Increment consumer refcount and ensure the poller thread is running."""
        with self._lock:
            self._refs += 1
            if self._thread is None or not self._thread.is_alive():
                self._stop.clear()
                self._thread = threading.Thread(
                    target=self._loop,
                    name="shared-doa-poller",
                    daemon=True,
                )
                self._thread.start()

    def release(self) -> None:
        """Decrement refcount; stop the poller when the last consumer leaves."""
        with self._lock:
            self._refs = max(0, self._refs - 1)
            if self._refs > 0:
                return
            self._stop.set()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        with self._lock:
            if self._refs == 0:
                self._thread = None

    def snapshot(self, *, now: float | None = None) -> DoAObservation:
        """Return a freshness-evaluated observation (monotonic age)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            cache = self._cache
            age = 0.0 if cache.received_mono <= 0.0 else max(0.0, now - cache.received_mono)
            if not cache.last_ok and cache.received_mono <= 0.0:
                status: DoAStatus = "UNAVAILABLE"
            elif not cache.last_ok:
                status = "UNAVAILABLE"
            elif age > self.stale_after_s:
                status = "STALE"
            else:
                status = "LIVE"
            # Fresh speech/angle only when LIVE. Last-known angle is diagnostic only.
            live = status == "LIVE"
            return DoAObservation(
                angle_rad=cache.angle_rad if live else None,
                coordinate_frame=COORDINATE_FRAME,
                speech_detected=bool(cache.speech_detected) if live else False,
                source_timestamp=cache.source_timestamp if live else None,
                received_mono=cache.received_mono,
                age_s=age,
                status=status,
                last_error=cache.last_error,
                latency_ms=cache.latency_ms,
                last_known_angle_rad=cache.last_known_angle_rad,
                last_speech_angle_rad=cache.last_speech_angle_rad,
                poll_success_count=cache.success_count,
                poll_failure_count=cache.failure_count,
                poll_timeout_count=cache.timeout_count,
                in_flight=self._in_flight,
                polling=self.is_running,
            )

    def inject_for_tests(
        self,
        *,
        angle_rad: float | None,
        speech_detected: bool,
        ok: bool = True,
        error: str | None = None,
        latency_ms: float = 1.0,
        received_mono: float | None = None,
        source_timestamp: float | None = None,
    ) -> None:
        """Test-only cache write (no network)."""
        with self._lock:
            now = time.monotonic() if received_mono is None else received_mono
            self._cache.last_ok = ok
            self._cache.received_mono = now
            self._cache.latency_ms = latency_ms
            self._cache.last_error = error
            self._cache.source_timestamp = source_timestamp
            if ok:
                self._cache.angle_rad = angle_rad
                self._cache.speech_detected = bool(speech_detected)
                if angle_rad is not None:
                    self._cache.last_known_angle_rad = angle_rad
                    if speech_detected:
                        self._cache.last_speech_angle_rad = angle_rad
                self._cache.success_count += 1
                self._backoff_s = 0.0
                try:
                    from reachy_mini_conversation_app.attention.doa_history import (
                        get_doa_history,
                    )

                    get_doa_history().push(
                        angle_rad=angle_rad,
                        speech_detected=bool(speech_detected),
                        status="LIVE",
                        mono_ts=now,
                    )
                except Exception:
                    pass
            else:
                self._cache.speech_detected = False
                self._cache.failure_count += 1

    def _loop(self) -> None:
        next_poll = time.monotonic() + self.interval_s
        while not self._stop.is_set():
            wait_s = max(0.0, next_poll - time.monotonic())
            with self._lock:
                if self._backoff_s > 0:
                    wait_s = max(wait_s, self._backoff_s)
            if self._stop.wait(wait_s):
                break
            next_poll = time.monotonic() + self.interval_s
            self._poll_once()

    def _poll_once(self) -> None:
        with self._lock:
            if self._in_flight:
                return
            self._in_flight = True
        t0 = time.perf_counter()
        error: str | None = None
        timed_out = False
        payload: dict[str, Any] | None = None
        try:
            raw = json.loads(self._fetch().decode("utf-8"))
            if isinstance(raw, dict):
                payload = raw
            else:
                error = "doa_null"
        except TimeoutError as exc:
            timed_out = True
            error = str(exc) or "timeout"
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", None)
            if isinstance(reason, TimeoutError) or "timed out" in str(exc).lower():
                timed_out = True
            error = str(exc)
        except Exception as exc:  # noqa: BLE001 — isolate DoA faults
            error = str(exc)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        now = time.monotonic()
        with self._lock:
            self._in_flight = False
            cache = self._cache
            cache.latency_ms = latency_ms
            if payload is not None and error is None:
                angle = payload.get("angle")
                try:
                    angle_f = float(angle) if angle is not None else None
                except (TypeError, ValueError):
                    angle_f = None
                    error = "doa_bad_angle"
                if angle_f is None or not 0 <= angle_f <= math.pi + 1e-6 or isinstance(angle, bool):
                    error = "doa_bad_angle"
                if type(payload.get("speech_detected")) is not bool:
                    error = "doa_bad_speech_flag"
                if error is None:
                    angle_f = min(math.pi, cast(float, angle_f))
                    speech = payload["speech_detected"]
                    # Daemon does not currently expose a source timestamp.
                    source_ts = payload.get("timestamp")
                    try:
                        source_ts_f = float(source_ts) if source_ts is not None else None
                    except (TypeError, ValueError):
                        source_ts_f = None
                    cache.angle_rad = angle_f
                    cache.speech_detected = speech
                    cache.source_timestamp = source_ts_f
                    cache.received_mono = now
                    cache.last_ok = True
                    cache.last_error = None
                    if angle_f is not None:
                        cache.last_known_angle_rad = angle_f
                        if speech:
                            cache.last_speech_angle_rad = angle_f
                    cache.success_count += 1
                    self._backoff_s = 0.0
                    # Ring buffer for delayed transcript ↔ speech-interval correlation.
                    try:
                        from reachy_mini_conversation_app.attention.doa_history import (
                            get_doa_history,
                        )

                        get_doa_history().push(
                            angle_rad=angle_f,
                            speech_detected=speech,
                            status="LIVE",
                            mono_ts=now,
                        )
                    except Exception:
                        pass
                    return
            cache.speech_detected = False
            cache.last_ok = False
            cache.received_mono = now
            cache.last_error = error or "doa_error"
            cache.failure_count += 1
            if timed_out:
                cache.timeout_count += 1
            try:
                from reachy_mini_conversation_app.attention.doa_history import get_doa_history

                get_doa_history().push(
                    angle_rad=cache.angle_rad,
                    speech_detected=False,
                    status="UNAVAILABLE",
                    mono_ts=now,
                )
            except Exception:
                pass
            # A timeout is a transient Wi-Fi stall: retry at the normal pace on a fresh connection so a
            # single hiccup does not blank a whole wake phrase. Other failures back off (caps at 5s).
            if timed_out:
                self._backoff_s = 0.0
            else:
                self._backoff_s = min(5.0, max(self.interval_s, (self._backoff_s or self.interval_s) * 2.0))

    def _fetch(self) -> bytes:
        parts = urlsplit(self.url)
        if parts.scheme != "http" or not parts.hostname:
            req = Request(self.url, method="GET")
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                return cast(bytes, resp.read())
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        try:
            if self._conn is None:
                self._conn = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=self.timeout_s)
            self._conn.request("GET", path)
            resp = self._conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                raise urllib.error.URLError(f"HTTP {resp.status}")
            return body
        except Exception:
            if self._conn is not None:
                self._conn.close()
            self._conn = None
            raise


_SERVICES: dict[str, SharedDoAService] = {}
_SERVICES_LOCK = threading.Lock()


def get_shared_doa_service(url: str, **kwargs: object) -> SharedDoAService:
    """Return the process-local shared service for ``url``."""
    key = url.rstrip("/")
    with _SERVICES_LOCK:
        service = _SERVICES.get(key)
        if service is None:
            service = SharedDoAService(key, **kwargs)  # type: ignore[arg-type]
            _SERVICES[key] = service
        return service


def reset_shared_doa_services_for_tests() -> None:
    """Stop and clear all shared services (tests only)."""
    with _SERVICES_LOCK:
        services = list(_SERVICES.values())
        _SERVICES.clear()
    for service in services:
        with service._lock:
            service._refs = 0
            service._stop.set()
        thread = service._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        service._thread = None


def observation_to_hint(obs: DoAObservation) -> DoAHint:
    """Map a shared observation to the legacy ``DoAHint`` shape."""
    from reachy_mini_conversation_app.active_speaker_doa import DoAHint

    live = obs.status == "LIVE"
    return DoAHint(
        angle_rad=obs.angle_rad if live else None,
        speech_detected=bool(obs.speech_detected) if live else False,
        ok=live,
        latency_ms=obs.latency_ms,
        error=None if live else (obs.last_error or obs.status),
        updated_at=obs.received_mono,
    )
