"""Read-only sampling of the SDK's existing GStreamer WebRTC peer."""

import os
import re
import time
import threading
from typing import Any
from collections import deque
from collections.abc import Iterable


def _fields(structure: Any) -> dict[str, Any]:
    """Return a GStreamer structure's fields as a name-to-value dict."""
    return {
        structure.nth_field_name(i): structure.get_value(structure.nth_field_name(i))
        for i in range(structure.n_fields())
    }


def _enum(value: Any) -> Any:
    """Return a GLib enum's short nick, the value itself if it has none, or None."""
    return getattr(value, "value_nick", value) if value is not None else None


def h264_nal_types(data: bytes, length_size: int | None) -> set[int]:
    """Read NAL headers from a complete AVC or Annex B access unit."""
    if length_size is None:
        return {match.group(1)[0] & 31 for match in re.finditer(b"\x00\x00(?:\x00)?\x01(.)", data, re.S)}
    types: set[int] = set()
    at = 0
    while at + length_size < len(data):
        size = int.from_bytes(data[at : at + length_size], "big")
        at += length_size
        if not 0 < size <= len(data) - at:
            return set()
        types.add(data[at] & 31)
        at += size
    return types if at == len(data) else set()


def read_stats(reply: Any) -> dict[str, dict[str, dict[str, Any]]]:
    """Keep numeric counters per RTP stream. Missing fields stay unavailable."""
    rows: dict[Any, dict[str, Any]] = {
        key: _fields(value) for key, value in _fields(reply).items() if hasattr(value, "n_fields")
    }
    video: dict[str, dict[str, Any]]
    audio: dict[str, dict[str, Any]]
    candidates: dict[str, dict[str, Any]]
    video, audio, candidates = {}, {}, {}
    selected = {
        row.get("selected-candidate-pair-id") for row in rows.values() if _enum(row.get("type")) == "transport"
    }
    target: dict[str, dict[str, Any]]
    fields: tuple[str, ...]
    for key, row in rows.items():
        kind = _enum(row.get("kind")) or _enum(row.get("media-type"))
        if not kind:
            mime = rows.get(row.get("codec-id"), {}).get("mime-type") or ""
            kind = mime.lower().partition("/")[0]
        role = _enum(row.get("type"))
        if role == "inbound-rtp" and kind == "video":
            target, fields = (
                video,
                (
                    "packets-received",
                    "bytes-received",
                    "packets-lost",
                    "jitter",
                    "frames-received",
                    "frames-decoded",
                    "frames-dropped",
                    "total-decode-time",
                ),
            )
        elif role == "outbound-rtp" and kind == "audio":
            target, fields = audio, ("packets-sent", "bytes-sent")
        elif role == "candidate-pair" and (key in selected or row.get("id") in selected - {None}):
            target, fields = candidates, ("current-round-trip-time",)
        else:
            continue
        target[key] = {field: row.get(field) for field in fields}
    remote_audio = {
        key: {field: row.get(field) for field in ("packets-received", "packets-lost", "round-trip-time")}
        for key, row in rows.items()
        if _enum(row.get("type")) == "remote-inbound-rtp" and row.get("local-id") in audio
    }
    return {
        "video_inbound": video,
        "audio_outbound": audio,
        "remote_audio_inbound": remote_audio,
        "selected_candidates": candidates,
    }


class VideoBoundaries:
    """Observe existing video pads without consuming samples or changing flow."""

    def __init__(self) -> None:
        """Start with no monitored pipeline."""
        self.pipeline: Any = None
        self.pads: dict[str, tuple[Any, Any, dict[str, Any]]] = {}
        self.queues: dict[str, Any] = {}
        self.elements: dict[str, Any] = {}
        self.messages: deque[tuple[float, Any, Any, Any]] = deque(maxlen=8)
        self.bus_watch: tuple[Any, Any] | None = None

    def close(self) -> None:
        """Remove probes and release the observed pipeline."""
        if self.bus_watch is not None:
            bus, handler = self.bus_watch
            bus.disconnect(handler)
            bus.disable_sync_message_emission()
            self.bus_watch = None
        for pad, probe_id, _counter in self.pads.values():
            pad.remove_probe(probe_id)
        self.pipeline = None
        self.pads.clear()
        self.queues.clear()
        self.elements.clear()
        self.messages.clear()

    def sample(self, camera: Any, gst: Any, rtp: Any) -> dict[str, Any]:
        """Snapshot video delivery counters on the current SDK pipeline."""
        pipeline: Any = getattr(camera, "_pipeline_record", None)
        if pipeline is None:
            return {}
        if pipeline is not self.pipeline:
            self.close()
            self.pipeline = pipeline
            bus = pipeline.get_bus()
            if bus is not None:

                def observe_message(_bus: Any, message: Any) -> None:
                    if message.type in {gst.MessageType.WARNING, gst.MessageType.ERROR}:
                        error, debug = (
                            message.parse_error() if message.type == gst.MessageType.ERROR else message.parse_warning()
                        )
                        self.messages.append((time.monotonic(), message.src.get_name(), str(error), str(debug)[:240]))
                    elif message.type == gst.MessageType.STATE_CHANGED and message.src == pipeline:
                        old, new, _pending = message.parse_state_changed()
                        self.messages.append((time.monotonic(), "pipeline", _enum(old), _enum(new)))

                # Observe messages before dispatch without consuming the SDK's bus watch.
                bus.enable_sync_message_emission()
                self.bus_watch = bus, bus.connect("sync-message", observe_message)
        iterator = pipeline.iterate_recurse()
        video_jitter: dict[str, dict[str, Any]] = {}
        video_rate: dict[str, dict[str, Any]] = {}
        while True:
            status, element = iterator.next()
            if status != gst.IteratorResult.OK:
                break
            factory = element.get_factory()
            if factory is None:
                continue
            kind = factory.get_name()
            if kind in {"rtpjitterbuffer", "videorate"}:
                src = element.get_static_pad("src")
                caps = src.get_current_caps() if src is not None else None
                media = caps.get_structure(0) if caps is not None and caps.get_size() else None
                if kind == "rtpjitterbuffer" and media is not None and media.get_value("media") == "video":
                    stats = element.get_property("stats")
                    video_jitter[element.get_path_string()] = {
                        "latency_ms": element.get_property("latency"),
                        **{
                            key: stats.get_value(key)
                            for key in ("num-pushed", "num-lost", "num-late", "num-duplicates")
                        },
                    }
                if kind == "videorate" and media is not None and media.get_name().startswith("video/"):
                    video_rate[element.get_path_string()] = {
                        key: element.get_property(key) for key in ("in", "out", "duplicate", "drop")
                    }
            klass = factory.get_metadata("klass") or ""
            if "Video" not in klass and kind not in {
                "queue",
                "queue2",
                "rtph264depay",
                "h264parse",
                "h265parse",
                "appsink",
                "videorate",
            }:
                continue
            for name in ("sink", "src"):
                pad = element.get_static_pad(name)
                caps = pad.get_current_caps() if pad is not None else None
                fields: Any = caps.get_structure(0) if caps is not None and caps.get_size() else None
                caps_name = fields.get_name() if fields is not None else ""
                video_rtp = caps_name == "application/x-rtp" and fields.get_value("media") == "video"
                if not (caps_name.startswith("video/") or video_rtp):
                    continue
                key = f"{element.get_path_string()}:{name}"
                if key in self.pads:
                    continue
                counter: dict[str, Any] = {"buffers": 0, "last_mono": None, "pts_ns": None}
                observe_key_requests = kind == "rtph264depay" and name == "src"
                if observe_key_requests:
                    for prop in ("request-keyframe", "wait-for-keyframe"):
                        counter[prop] = element.get_property(prop) if element.find_property(prop) else None
                inspect_au = kind == "h264parse" and name == "src" and fields.get_value("alignment") == "au"
                length_size: int | None = None
                if inspect_au:
                    stream_format = fields.get_value("stream-format")
                    codec = fields.get_value("codec_data") if fields.has_field("codec_data") else None
                    counter.update(stream_format=stream_format, codec_data=codec is not None)
                    if stream_format in {"avc", "avc3"} and codec is not None and codec.get_size() >= 5:
                        length_size = (codec.extract_dup(4, 1)[0] & 3) + 1
                    elif stream_format != "byte-stream":
                        inspect_au = False
                    if inspect_au:
                        counter.update(idr=0, sps=0, pps=0)

                def observe_buffer(
                    _pad: Any,
                    info: Any,
                    counts: dict[str, Any] = counter,
                    is_rtp: bool = video_rtp,
                    au: bool = inspect_au,
                    prefix: int | None = length_size,
                ) -> Any:
                    if info.type & gst.PadProbeType.EVENT_UPSTREAM:
                        event = info.get_event()
                        structure = event.get_structure() if event is not None else None
                        if structure is not None and structure.get_name() == "GstForceKeyUnit":
                            counts["key_requests"] = counts.get("key_requests", 0) + 1
                            counts["last_key_request_mono"] = time.monotonic()
                        return gst.PadProbeReturn.OK
                    buffers: Iterable[Any]
                    if info.type & gst.PadProbeType.BUFFER_LIST:
                        listing = info.get_buffer_list()
                        buffers = (listing.get(index) for index in range(listing.length())) if listing else ()
                    else:
                        buffers = (info.get_buffer(),)
                    for buffer in buffers:
                        if buffer is None:
                            continue
                        counts["buffers"] += 1
                        counts["last_mono"] = time.monotonic()
                        counts["pts_ns"] = buffer.pts if buffer.pts != gst.CLOCK_TIME_NONE else None
                        for flag, label in (
                            (gst.BufferFlags.DISCONT, "discont"),
                            (gst.BufferFlags.CORRUPTED, "corrupted"),
                        ):
                            if buffer.has_flags(flag):
                                counts[label] = counts.get(label, 0) + 1
                        if is_rtp:
                            ok, packet = rtp.RTPBuffer.map(buffer, gst.MapFlags.READ)
                            if ok:
                                try:
                                    seq, ssrc = packet.get_seq(), packet.get_ssrc()
                                    if counts.get("rtp_ssrc") == ssrc:
                                        if (seq - counts["rtp_seq"]) & 0xFFFF != 1:
                                            counts["rtp_sequence_breaks"] = counts.get("rtp_sequence_breaks", 0) + 1
                                    counts.update(rtp_seq=seq, rtp_ssrc=ssrc, rtp_timestamp=packet.get_timestamp())
                                finally:
                                    packet.unmap()
                        if au and not buffer.has_flags(gst.BufferFlags.DELTA_UNIT):
                            ok, mapped = buffer.map(gst.MapFlags.READ)
                            if ok:
                                try:
                                    types = h264_nal_types(mapped.data, prefix)
                                    for kind_id, label in ((5, "idr"), (7, "sps"), (8, "pps")):
                                        if kind_id in types:
                                            counts[label] += 1
                                            counts[f"last_{label}_mono"] = counts["last_mono"]
                                finally:
                                    buffer.unmap(mapped)
                    return gst.PadProbeReturn.OK

                mask = gst.PadProbeType.BUFFER | gst.PadProbeType.BUFFER_LIST
                if observe_key_requests:
                    mask |= gst.PadProbeType.EVENT_UPSTREAM
                probe_id = pad.add_probe(mask, observe_buffer)
                self.pads[key] = pad, probe_id, counter
                self.elements[element.get_path_string()] = element
                if kind in {"queue", "queue2"}:
                    self.queues[element.get_path_string()] = element
        return {
            "pads": {key: dict(counter) for key, (_pad, _id, counter) in self.pads.items()},
            "video_jitter": video_jitter,
            "video_rate": video_rate,
            "queue_buffers": {
                name: element.get_property("current-level-buffers") for name, element in self.queues.items()
            },
            "bus": list(self.messages.copy()),
            "pipeline_state": _enum(pipeline.current_state),
            "element_states": {name: _enum(element.current_state) for name, element in self.elements.items()},
            "process_cpu_s": time.process_time(),
        }


class PeerHealth:
    """Sample at most once a second, without waiting on the camera or GLib thread."""

    def __init__(self) -> None:
        """Initialize the bounded receiver history."""
        self._lock = threading.Lock()
        self._peer: Any = None
        self._requested = float("-inf")
        self._samples: deque[dict[str, Any]] = deque(maxlen=4)
        self._state: dict[str, Any] = {}
        self.video = VideoBoundaries() if os.getenv("REACHY_MINI_TRACE_VIDEO") == "1" else None

    def sample(self, camera: Any, now: float, frame_id: Any, last_frame_at: Any) -> None:
        """Request current WebRTC stats without blocking the camera reader."""
        peer = getattr(camera, "_webrtcbin", None)
        if peer is self._peer and now - self._requested < 1.0:
            return
        with self._lock:
            if peer is not self._peer:
                self._samples.clear()
            self._peer, self._requested = peer, now
            self._state = {"sample_mono": now, "sdk_frame_id": frame_id, "sdk_last_frame_mono": last_frame_at}
            state = self._state
        if peer is None:
            return
        try:
            import gi

            gi.require_version("Gst", "1.0")
            from gi.repository import Gst

            if not Gst.is_initialized():
                return

            for name in ("connection-state", "ice-connection-state"):
                state[name] = _enum(peer.get_property(name))
            if self.video is not None:
                try:
                    gi.require_version("GstRtp", "1.0")
                    from gi.repository import GstRtp

                    state["video_boundaries"] = self.video.sample(camera, Gst, GstRtp)
                except (AttributeError, TypeError, ValueError, RuntimeError):
                    state["video_boundaries"] = None
            sink = getattr(camera, "_appsink_video", None)
            try:
                if sink is not None and sink.find_property("stats") is not None:
                    counters = _fields(sink.get_property("stats"))
                    state["video_appsink_rendered"] = counters.get("rendered")
                    state["video_appsink_dropped"] = counters.get("dropped")
            except (AttributeError, TypeError, ValueError, RuntimeError):
                pass

            def done(promise: Any, *_args: Any) -> None:
                try:
                    reply = promise.get_reply()
                    if reply is None:
                        return
                    counters = read_stats(reply)
                except (AttributeError, TypeError, ValueError, RuntimeError):
                    return
                with self._lock:
                    if peer is self._peer and now == self._requested:
                        self._samples.append({**state, **counters})

            promise = Gst.Promise.new_with_change_func(done, None, None)
            peer.emit("get-stats", None, promise)
        except (AttributeError, ImportError, TypeError, ValueError, RuntimeError):
            # SDK/GStreamer versions can omit the peer or individual metrics.
            return

    def snapshot(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Copy the current state and recent completed stats samples."""
        with self._lock:
            return dict(self._state), list(self._samples)

    def close(self) -> None:
        """Detach diagnostic state and probes before its media peer is closed."""
        with self._lock:
            self._peer = None
            self._samples.clear()
            self._state = {}
        if self.video is not None:
            self.video.close()

    def outgoing_audio_active(self, now: float) -> bool:
        """Check recent peer stats for ongoing outgoing audio."""
        state, samples = self.snapshot()
        if (
            state.get("connection-state") != "connected"
            or state.get("ice-connection-state") not in {"connected", "completed"}
            or len(samples) < 2
        ):
            return False
        before, after = samples[-2:]
        if now - after["sample_mono"] > 2.0 or after["sample_mono"] - before["sample_mono"] > 2.5:
            return False
        return any(
            isinstance(row.get("packets-sent"), int)
            and isinstance(previous.get("packets-sent"), int)
            and row["packets-sent"] > previous["packets-sent"]
            for stream, row in after["audio_outbound"].items()
            if (previous := before["audio_outbound"].get(stream)) is not None
        )

    def incoming_video_active(self, now: float) -> bool:
        """Check whether the connected peer still receives packets during a frame gap."""
        state, samples = self.snapshot()
        if (
            state.get("connection-state") != "connected"
            or state.get("ice-connection-state") not in {"connected", "completed"}
            or len(samples) < 2
        ):
            return False
        before, after = samples[-2:]
        if now - after["sample_mono"] > 2.0 or after["sample_mono"] - before["sample_mono"] > 2.5:
            return False
        return any(
            isinstance(row.get("packets-received"), int)
            and isinstance(previous.get("packets-received"), int)
            and row["packets-received"] > previous["packets-received"]
            for stream, row in after["video_inbound"].items()
            if (previous := before["video_inbound"].get(stream)) is not None
        )
