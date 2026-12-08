"""Latest-frame camera / YOLO handoff with monotonic frame IDs.

Keeps acquisition decoupled from inference: a slow YOLO worker never builds a
queue of stale frames, and out-of-order results are rejected by frame ID.
"""

from __future__ import annotations
import os
import time
import logging
import threading
from typing import TYPE_CHECKING, Any
from dataclasses import field, dataclass
from urllib.parse import urlparse

import numpy as np
from numpy.typing import NDArray


if TYPE_CHECKING:
    from reachy_mini_conversation_app.active_speaker_doa import FuseResult


logger = logging.getLogger(__name__)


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
class PersonTrack:
    """One anonymous face track (physical continuity only — names live in IdentityManager)."""

    id: int
    bounding_box: tuple[int, int, int, int]
    raw_center: tuple[float, float]
    smoothed_center: tuple[float, float]
    confidence: float | None
    first_seen: float
    last_seen: float
    track_age: float
    missed_frames: int
    visible: bool
    state: str
    identity_name: str | None = None
    identity_id: int | None = None
    identity_similarity: float | None = None
    identity_seen_at: float = 0.0
    appearance_generation: int = 0
    # Constant-velocity estimate (px/s) for association prediction.
    velocity: tuple[float, float] = (0.0, 0.0)
    # Consecutive matched detections; hide from overlay until confirmed.
    hits: int = 1
    provisional: bool = True
    # InsightFace 5-point landmarks in full-frame coords (eyes / nose / mouth).
    landmarks: list[list[float]] | None = None


@dataclass
class OverlayDetections:
    """Last accepted detections for preview / tracking consumers."""

    frame_id: int
    captured_at: float
    boxes: tuple[tuple[int, int, int, int, float], ...] = ()
    tracks_snapshot: tuple[Any, ...] = ()
    speaker: FuseResult | None = None
    multiparty: dict[str, object] | None = None


class LatestFrameSlot:
    """Overwrite-only handoff: capture always wins; YOLO never queues backlog."""

    def __init__(self) -> None:
        """Start with no frame stored and YOLO idle."""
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
        """Return whether a frame is currently claimed by YOLO."""
        with self._lock:
            return self._yolo_busy

    def stats(self) -> dict[str, int]:
        """Return capture, busy-drop and YOLO-busy counters."""
        with self._lock:
            return {
                "captures": self._captures,
                "dropped_while_busy": self._dropped_while_busy,
                "busy": int(self._yolo_busy),
            }


class DetectionSequencer:
    """Accept detection results only in non-decreasing frame-ID order."""

    def __init__(self) -> None:
        """Start with no frame accepted yet."""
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
        """Return the newest accepted frame ID."""
        with self._lock:
            return self._last_frame_id

    def stats(self) -> dict[str, int]:
        """Return the last frame ID and accepted/out-of-order counts."""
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
        """Count transitions into a stale motor target."""
        if is_stale and not self._was_stale_target:
            self.stale_target_transitions += 1
        self._was_stale_target = is_stale

    def maybe_log(self, logger: Any, extra: dict[str, Any] | None = None) -> None:
        """Log per-second pipeline rates once a second has elapsed, then reset the window."""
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


def _webrtc_signalling_host(media: Any) -> str:
    host = os.environ.get("REACHY_MINI_CAMERA_HOST", "").strip()
    if host:
        return host
    for raw in (
        getattr(media, "_daemon_url", ""),
        getattr(getattr(media, "camera", None), "daemon_url", ""),
    ):
        if not raw:
            continue
        parsed = urlparse(str(raw))
        if parsed.hostname:
            return parsed.hostname
    return ""


def request_sdk_video_keyframe(camera: Any) -> bool:
    """Request a keyframe on the existing receive branch without resetting the peer."""
    pipeline = getattr(camera, "_pipeline_record", None)
    if pipeline is None:
        return False
    try:
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo

        elements = pipeline.iterate_recurse()
        while True:
            status, element = elements.next()
            if status != Gst.IteratorResult.OK:
                return False
            factory = element.get_factory()
            if factory is None or factory.get_name() != "rtph264depay":
                continue
            sink = element.get_static_pad("sink")
            if sink is not None and sink.is_linked():
                return bool(
                    sink.push_event(GstVideo.video_event_new_upstream_force_key_unit(Gst.CLOCK_TIME_NONE, True, 0))
                )
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError):
        logger.debug("SDK video keyframe request unavailable", exc_info=True)
        return False


def _shutdown_webrtc_client(camera: Any) -> None:
    """Stop pipeline + GLib loop so hard reconnect does not leak peer sessions."""
    if camera is None:
        return
    close = getattr(camera, "close", None)
    if callable(close):
        close()
    bus = getattr(camera, "_bus_record", None)
    if bus is not None:
        bus.remove_watch()
    loop = getattr(camera, "_loop", None)
    if loop is not None:
        loop.quit()
    thread = getattr(camera, "_thread_bus_calls", None)
    if isinstance(thread, threading.Thread):
        thread.join(timeout=1.0)
        if thread.is_alive():
            raise RuntimeError("Previous SDK media loop did not exit")


def _webrtc_latency_ms() -> int:
    try:
        return max(10, int(os.getenv("REACHY_MINI_WEBRTC_LATENCY_MS", "200")))
    except ValueError:
        return 200


def configure_jitter_buffer(camera: Any) -> bool:
    """Give the WebRTC jitter buffer room for Wi-Fi jitter.

    SDK 1.11 sets ``webrtcbin.latency = 10`` ms on every pad. Over Wi-Fi, RTP packets later than that are
    discarded as late (not counted as lost), the H.264 decoder loses its reference and emits nothing until
    the next keyframe: multi-second video freezes while packets keep arriving with zero loss. A 200 ms
    buffer (the GStreamer default) absorbs that jitter. Re-applied after the SDK's own per-pad setting.
    """
    latency = _webrtc_latency_ms()
    original = getattr(camera, "_configure_webrtcbin", None)
    if callable(original) and not getattr(original, "_jitter_wrapped", False):

        def configure(webrtcsrc: Any) -> None:
            original(webrtcsrc)
            bin_ = getattr(camera, "_webrtcbin", None)
            if bin_ is not None:
                bin_.set_property("latency", latency)

        configure._jitter_wrapped = True  # type: ignore[attr-defined]
        camera._configure_webrtcbin = configure
    webrtcbin = getattr(camera, "_webrtcbin", None)
    if webrtcbin is None:
        return False
    webrtcbin.set_property("latency", latency)
    logger.info("WebRTC jitter buffer latency set to %d ms (SDK default 10 ms drops late Wi-Fi packets)", latency)
    return True


def configure_latest_frame_video(camera: Any) -> bool:
    """Make the SDK WebRTC video branch deliver only the newest frame.

    SDK 1.11 builds ``queue → videoconvert → videoscale → videorate → appsink`` with a default
    (non-leaky, ~1 s) queue and a clock-synchronised appsink. After a stall the backlog then plays out
    in real time, so frames arrive late. A one-buffer leaky queue and ``sync=False`` drop stale frames.
    """
    appsink = getattr(camera, "_appsink_video", None)
    pipeline = getattr(camera, "_pipeline_record", None)
    if appsink is None or pipeline is None:
        return False
    appsink.set_property("sync", False)
    configure_jitter_buffer(camera)

    def latest_only(element: Any) -> None:
        factory = element.get_factory() if hasattr(element, "get_factory") else None
        # Only the SDK's unnamed video queue ("queueN"); never the named audio send queues.
        if factory is not None and factory.get_name() == "queue" and element.get_name().startswith("queue"):
            element.set_property("leaky", 2)  # Downstream: drop the oldest buffer.
            element.set_property("max-size-buffers", 1)
            element.set_property("max-size-bytes", 0)
            element.set_property("max-size-time", 0)

    # The SDK adds the video queue directly to this pipeline when the WebRTC pad appears.
    for element in list(getattr(pipeline, "children", []) or []):
        latest_only(element)
    pipeline.connect("element-added", lambda _bin, element: latest_only(element))
    logger.info("SDK video branch set to latest-frame delivery (leaky 1-buffer queue, appsink sync=False)")
    return True


def recover_sdk_webrtc(media: Any) -> bool:
    """Rebuild the existing SDK media session after the acquisition watchdog allows it.

    SDK 1.11 has no public in-place peer reinitialization API. Keep its
    existing compatibility path here, alongside the camera boundary.
    """
    host = _webrtc_signalling_host(media)
    camera = getattr(media, "camera", None)
    if not host or not hasattr(media, "_init_webrtc"):
        if camera is None or not hasattr(camera, "close") or not hasattr(camera, "open"):
            return False
        logger.warning("WebRTC camera fallback restart (pipeline NULL → PLAYING)")
        camera.close()
        camera.open()
        return True
    daemon_url = getattr(media, "_daemon_url", "") or f"http://{host}:8000"
    logger.warning("WebRTC camera hard reconnect via signalling host %s", host)
    # Keep the daemon-detected specs across attempts: a failed attempt leaves media.camera None, and the SDK
    # would otherwise fall back to the Lite camera intrinsics on the retry.
    camera_specs = getattr(camera, "camera_specs", None) or getattr(media, "_recovery_camera_specs", None)
    if camera_specs is not None:
        media._recovery_camera_specs = camera_specs
    # Retain the handles if close raises, so a failed shutdown cannot open a second peer.
    _shutdown_webrtc_client(camera)
    media.camera = None
    media.audio = None
    try:
        media._init_webrtc("INFO", host, 8443, camera_specs, daemon_url)
    except Exception:
        # The SDK publishes both handles before opening the pipeline. Close a
        # partially opened replacement before another attempt can construct one.
        _shutdown_webrtc_client(getattr(media, "camera", None))
        media.camera = None
        media.audio = None
        raise
    configure_latest_frame_video(getattr(media, "camera", None))
    # Conversation audio shares this WebRTC client — resume after renegotiation.
    for method_name in ("start_recording", "start_playing"):
        method = getattr(media, method_name, None)
        if callable(method):
            try:
                method()
            except Exception:
                logger.warning("%s after camera recover failed", method_name, exc_info=True)
    return True
